# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Chains: the pieces of one microtubule in several sections, as one filament.

The joins of the cuts (:class:`~pandorica.stitch.cuts.Join`) name a piece of the lower section, a
piece of the upper one, and the end of each that lies at the cut. :func:`chain_filaments` gives
every piece the id of its chain, :func:`pieces_to_turn` and :func:`path_order` put the
pieces of a chain in one direction, so that each runs from the end joined below to the end joined
above, and :func:`compute_chain_labels` measures the chains for the graph's label fields.

An end is in at most one join, so a chain is a line, never a tree.
"""

from collections.abc import Iterable, Sequence

import numpy as np

_Node = tuple[int, int]


def chain_filaments(
    sections_mt_ids: Sequence[Iterable[int]],
    joins: Sequence[Iterable[tuple[int, int, int, int]]],
) -> dict[_Node, int]:
    """
    The chain id of every piece.

    :param sections_mt_ids: per section the ids of its pieces.
    :param joins: per cut its joins ``(lower, lower_end, upper, upper_end)``; none at a cut that
        is not to be chained. A join of a piece that is not in its section is left out.
    :return: ``{(section, piece): chain id}``, the ids ``0, 1, 2 …`` in the order of the chains'
        lowest pieces by section and id, so the same input always gives the same ids.
    """
    ids = [{int(i) for i in section} for section in sections_mt_ids]
    if len(joins) != max(0, len(ids) - 1):
        raise ValueError(f"joins of {len(joins)} cuts for {len(ids)} sections")
    id_map: dict[_Node, int] = {}
    below: dict[int, int] = {}  # the piece each piece of this section goes on from
    n = 0
    for k, section in enumerate(ids):
        for piece in sorted(section):
            if piece in below:
                id_map[(k, piece)] = id_map[(k - 1, below[piece])]
            else:
                id_map[(k, piece)] = n
                n += 1
        if k < len(joins):
            of_cut = ((int(lower), int(upper)) for lower, _, upper, _ in joins[k])
            below = {u: low for low, u in of_cut if low in section and u in ids[k + 1]}
    return id_map


def pieces_to_turn(joins: Sequence[Iterable[tuple[int, int, int, int]]]) -> set[_Node]:
    """The pieces ``(section, piece)`` whose points must run the other way for their chain to
    run up through the stack: those joined below by their last point, or above by their first."""
    turn = set()
    for k, of_cut in enumerate(joins):
        for lower, lower_end, upper, upper_end in of_cut:
            if lower_end == 0:
                turn.add((k, int(lower)))
            if upper_end == 1:
                turn.add((k + 1, int(upper)))
    return turn


def path_order(chain: np.ndarray, section: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """
    The order of the graph's rows that puts every piece in the direction of its chain.

    :param chain: ``[N]``, the chain id of each row: the rows of a chain together, its pieces in
        section order, the rows of a piece in path order. (Not in order of Z: a microtubule
        bends, and sorting by Z would make zigzags of it.)
    :param section: ``[N]``, the section of each row.
    :param turn: ``[N]`` bool, whether the row's piece is to be turned (:func:`pieces_to_turn`).
    :return: ``[N]``, row indices.
    """
    n = len(chain)
    order = np.arange(n)
    new = np.flatnonzero((np.diff(chain) != 0) | (np.diff(section) != 0)) + 1
    for start, end in zip(np.r_[0, new], np.r_[new, n], strict=True):
        if end > start and turn[start]:
            order[start:end] = order[start:end][::-1]
    return order


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between two directions (0 to 180°); 0 where one has no length."""
    length = float(np.linalg.norm(a) * np.linalg.norm(b))
    if length < 1e-8:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / length, -1.0, 1.0))))


def compute_chain_labels(
    coords: np.ndarray, section_idx: np.ndarray, local_window: int = 5
) -> dict[str, np.ndarray]:
    """
    Label values of the chains, per point and per chain.

    A joint is where a chain passes from one section to another. Its angles are taken in 3D
    between the direction before it and the direction after it (0° runs on straight, 180° folds
    back): *local*, over up to ``local_window`` points on each side, and *overall*, over the
    whole pieces. The step between the two joined tips is not a direction: it crosses the height
    missing at the seam, which the stacked sections do not show, so it would read as a bend.

    :param coords: ``[N, ≥4]``, columns ``[chain id, x, y, z, …]``, oriented chains.
    :param section_idx: ``[N]``, the section of each row.
    :return: per point ``point_section_idx``, ``point_at_joint`` (1 at the two points of a
        joint), ``point_joint_angle_deg`` and ``point_joint_overall_deg`` (0 elsewhere); per
        chain, in the order they appear, ``edge_chain_length`` (sections it spans),
        ``edge_n_joints``, ``edge_max_joint_angle_deg`` and ``edge_max_joint_overall_deg``.
    """
    n = len(coords)
    chain = coords[:, 0].astype(np.int64) if n else np.empty(0, np.int64)
    section = np.asarray(section_idx).astype(np.int64)
    new_chain = np.flatnonzero(np.diff(chain) != 0) + 1
    new_piece = np.flatnonzero((np.diff(chain) != 0) | (np.diff(section) != 0)) + 1
    bounds = np.r_[0, new_piece, n] if n else np.zeros(1, np.int64)
    n_chains = len(new_chain) + 1 if n else 0
    of_piece = np.searchsorted(new_chain, bounds[:-1], side="right")
    at_joint = np.zeros(n, np.int32)
    angles = np.zeros((2, n), np.float32)
    worst = np.zeros((2, n_chains), np.float32)
    xyz = coords[:, 1:4]
    for p in np.flatnonzero(of_piece[1:] == of_piece[:-1]):
        before, joint, after = bounds[p], bounds[p + 1], bounds[p + 2]
        if joint - before >= 2 and after - joint >= 2:
            near = max(before, joint - local_window), min(after, joint + local_window) - 1
            found = (
                _angle_deg(xyz[joint - 1] - xyz[near[0]], xyz[near[1]] - xyz[joint]),
                _angle_deg(xyz[joint - 1] - xyz[before], xyz[after - 1] - xyz[joint]),
            )
        else:
            found = (0.0, 0.0)
        at_joint[[joint - 1, joint]] = 1
        for kind, angle in enumerate(found):
            angles[kind, [joint - 1, joint]] = angle
            worst[kind, of_piece[p]] = max(worst[kind, of_piece[p]], angle)
    pieces = np.bincount(of_piece, minlength=n_chains).astype(np.int32)
    return {
        "point_section_idx": section.astype(np.int32),
        "point_at_joint": at_joint,
        "point_joint_angle_deg": angles[0],
        "point_joint_overall_deg": angles[1],
        "edge_chain_length": pieces,
        "edge_n_joints": pieces - 1,
        "edge_max_joint_angle_deg": worst[0],
        "edge_max_joint_overall_deg": worst[1],
    }
