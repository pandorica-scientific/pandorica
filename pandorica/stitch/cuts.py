# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The cuts of a section stack: each placed and joined on its own, and the sections' poses.

A cut lies between section ``k`` (its top face) and section ``k + 1`` (its bottom face). For each
one :func:`stitch_sections` takes the microtubule ends at the two faces and, when there are any,
the two face pictures; places the upper section (:mod:`.matching.placement`); and decides which
microtubules continue (:mod:`.matching.joins`). The cuts do not influence each other, so they run
side by side. The poses are then chained from section 0.

**Convention:** the sections are flipped the right way up: Z increases through the stack, and a
section's top face (high Z) meets the bottom face (low Z) of the next.

Everything later steps want to know about a cut is in its :class:`CutResult`: the image fill,
the export, the record, the report and the case bundle all read it.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from pandorica.stitch.matching.joins import MIN_FRAME_JOINS, JoinWarp, SeamLaw, decide
from pandorica.stitch.matching.mt_endpoints import FaceEnds, face_endpoints
from pandorica.stitch.matching.placement import Placement, place
from pandorica.stitch.parallel import CutPool, cut_pool
from pandorica.stitch.transform.solver import IDENTITY, Pose, compose_poses, pose_from_matrix


class Join(NamedTuple):
    """One microtubule across a cut: a piece of the lower section and one of the upper, each with
    the end that lies at the cut (0 the piece's first point, 1 its last)."""

    lower: int
    lower_end: int
    upper: int
    upper_end: int


@dataclass(frozen=True)
class PossibleJoin:
    """A join that may be right: its level (3 best, 1 weakest) and why it is not sure."""

    join: Join
    level: int
    reason: str


@dataclass(frozen=True, eq=False)
class CutResult:
    """
    One cut.

    :param placement: how the upper section was placed, and how well (:class:`.Placement`).
    :param pose: upper section → lower section (Å): the placement's, moved by the plain part of
        the sure joins' warp; only its rotation and shift where the section is not placed.
    :param sure: the joins that are drawn and that alone shaped the warp.
    :param possible: the joins that are only labelled.
    :param warp: what brings the placed upper section onto the lower one.
    :param law: the step between the two ends of a microtubule at this cut.
    :param spread: how far off a right partner lies at its face (Å), ``None`` without candidates.
    :param ends: how many microtubule ends the lower and the upper face have.
    """

    placement: Placement
    pose: Pose
    sure: list[Join]
    possible: list[PossibleJoin]
    warp: JoinWarp
    law: SeamLaw
    spread: float | None
    ends: tuple[int, int]

    @property
    def placed(self) -> bool:
        return self.placement.placed

    @property
    def chained(self) -> bool:
        """Whether microtubules are drawn across the cut."""
        return self.placed and bool(self.sure)

    @property
    def few(self) -> bool:
        """Placed, with too few sure joins for a warp: worth a look."""
        return self.placed and len(self.sure) < MIN_FRAME_JOINS


@dataclass(frozen=True, eq=False)
class Stitch:
    """The absolute pose of every section (section 0 stays) and every cut."""

    poses: list[Pose]
    cuts: list[CutResult]


def _turn_and_shift_of(pose: Pose, at: np.ndarray) -> Pose:
    """The rotation and shift nearest to ``pose``: the same place for the middle of ``at``."""
    U, _, Vt = np.linalg.svd(pose.matrix)
    turn = U @ np.diag([1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    middle = at.mean(0, keepdims=True) if len(at) else np.zeros((1, 2))
    return pose_from_matrix(turn, (pose.apply(middle) - middle @ turn.T)[0])


def _stitch_cut(lower_graph, upper_graph, fixed, moving, px: float) -> CutResult:
    """One cut, from the two sections' graphs and face pictures (or ``None``)."""
    lower = face_endpoints(lower_graph, "top")
    upper = face_endpoints(upper_graph, "bottom")
    return join_cut(lower, upper, place(lower, upper, fixed, moving, px))


def join_cut(lower: FaceEnds, upper: FaceEnds, found: Placement) -> CutResult:
    """
    One cut whose upper section ``found`` places on the lower one.

    The pose takes over whatever the warp has of a plain rotation, shift and stretch: the export
    splits a warp between the two faces, so what a pose can do would shear the sections.
    """
    ends = (len(lower), len(upper))
    if not found.placed:
        pose = _turn_and_shift_of(found.pose, upper.xy)
        law = SeamLaw(found.seam_height)
        return CutResult(found, pose, [], [], JoinWarp(), law, None, ends)
    placed = upper.moved(found.pose)
    joins = decide(lower, placed, found.seam_height)
    pose, warp = found.pose, joins.warp
    if not warp.is_identity:
        plain, warp = warp.split(placed.xy[joins.sure[:, 1]])
        pose = compose_poses(plain, pose)

    def named(i: int, j: int) -> Join:
        return Join(int(lower.ids[i]), int(lower.end[i]), int(upper.ids[j]), int(upper.end[j]))

    return CutResult(
        placement=found,
        pose=pose,
        sure=[named(i, j) for i, j in joins.sure],
        possible=[PossibleJoin(named(p.lower, p.upper), p.level, p.reason) for p in joins.possible],
        warp=warp,
        law=joins.law,
        spread=joins.spread,
        ends=ends,
    )


def number_possible(cuts: Sequence[CutResult]) -> list[list[int]]:
    """The number of every possible join, 1, 2, 3 … over the whole stack: per cut, in order."""
    numbers, last = [], 0
    for cut in cuts:
        numbers.append(list(range(last + 1, last + 1 + len(cut.possible))))
        last += len(cut.possible)
    return numbers


def stitch_sections(
    coords_list: Sequence[np.ndarray],
    faces: Sequence[tuple] | None = None,
    *,
    section_names: Sequence[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
    pool: CutPool | None = None,
) -> Stitch:
    """
    Place the sections of a stack on each other and join their microtubules.

    :param coords_list: per section its graph ``[N, 4]`` (``[id, x, y, z]``, rows of one id in
        path order), in stack order.
    :param faces: per section ``(top picture, bottom picture, pixel size)`` as
        :func:`.image_warp.read_faces` gives them; ``None`` (or ``None`` pictures) places by the
        microtubule ends alone.
    :param section_names: names the cut in the error of one that fails (``"a->b"``).
    :param progress: called as ``progress(k, n)`` when cut ``k`` of ``n`` is done; with several
        workers in any order.
    :param workers: processes that take the cuts side by side; the result is the same.
    :param pool: a pool already open (it overrides ``workers``).
    """
    n = len(coords_list)
    if section_names is not None and len(section_names) != n:
        raise ValueError(f"{len(section_names)} section names for {n} sections")
    names = section_names or range(n)
    tasks = []
    for k in range(n - 1):
        fixed, _, px = faces[k] if faces is not None else (None, None, 1.0)
        moving = faces[k + 1][1] if faces is not None else None
        tasks.append((coords_list[k], coords_list[k + 1], fixed, moving, px))
    with nullcontext(pool) if pool is not None else cut_pool(workers) as pool:
        cuts = pool.map(
            _stitch_cut,
            tasks,
            labels=[f"{names[k]}->{names[k + 1]}" for k in range(n - 1)],
            done=None if progress is None else lambda k: progress(k, n - 1),
        )
    poses = [IDENTITY] if n else []
    for cut in cuts:
        poses.append(compose_poses(poses[-1], cut.pose))
    return Stitch(poses, cuts)
