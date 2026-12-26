# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The export's share hooks: the box planner, the size limit, the taps and the geometry."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pandorica.io._raw import KeptCrops
from pandorica.io.amira import read_spatial_graph
from pandorica.io.mrc import LazyMrcVolume
from pandorica.io.volume import recording
from pandorica.share import capture as cp
from pandorica.share._demo import demo_joins, demo_poses, make_demo_stack
from pandorica.share.bundle import Bundle, BundleWriter
from pandorica.share.capture import (
    ExportGeometry,
    FullTap,
    PlannedBox,
    QuarterTap,
    ReadRecorder,
    ShareHooks,
    SharePlan,
    apply_budget,
    end_boxes,
    find_seams,
    seam_end_boxes,
    source_footprint,
)
from pandorica.share.errors import MissingBundleData
from pandorica.share.terms import Consent, terms_text
from pandorica.stitch import stitch as st
from pandorica.stitch.dataset import graph_output_format, load_dataset
from pandorica.stitch.refine.settings import RefineSettings
from pandorica.stitch.transform.solver import IDENTITY, invert_pose, make_pose
from tests.cut_maker import make_result
from tests.share_helpers import demo_cuts, small_stack
from tests.test_export_inverse import _Field

CONSENT = Consent(terms_version=1, answer="yes", agreed_at="2026-12-14T10:00:00")
PX = 25.0
CHUNK = np.array([16, 64, 64])
LEFT_OUT = "the case bundle was left out: RuntimeError: no bundle today"


def _geometry(frames, n_slices=(8, 8), hw=(60, 70), hc=80, wc=90, fields=None, downscale=1):
    n = len(frames)
    return ExportGeometry(
        px=PX,
        downscale=downscale,
        hc=hc,
        wc=wc,
        offset=(5.0, 3.0),
        n_slices=list(n_slices),
        section_hw=[tuple(hw)] * n,
        frames=list(frames),
        coarse_px=8,
        fields=list(fields) if fields is not None else [None] * (n - 1),
        dtype="|u1",
        device="cpu",
        z_origin=[0.0] * n,
        names=[f"s{i}" for i in range(n)],
    )


def _session(tmp_path, section_of_path=None):
    writer = BundleWriter(tmp_path / "case.zip", CONSENT)
    warnings: list[str] = []
    recorder = ReadRecorder(writer, section_of_path or {}, warn=warnings.append)
    return ShareHooks(writer, recorder), warnings


# --------------------------------------------------------------------------- #
# The boxes
# --------------------------------------------------------------------------- #
def test_end_boxes_reach_from_each_end_to_its_nearer_face_plus_ten_slices():
    coords = np.array(
        [
            [0, 1000.0, 2000.0, 100.0],  # slice 4: nearer the low face
            [0, 1010.0, 2000.0, 500.0],
            [0, 1020.0, 2000.0, 900.0],  # slice 36: nearer the high face (slice 47)
            [1, 3000.0, 500.0, 1150.0],
            [1, 3000.0, 500.0, 1000.0],
        ]
    )
    boxes = [(tuple(lo), tuple(hi)) for lo, hi in end_boxes(coords, 0.0, 1175.0, PX, (0, 0, 0))]
    # z from the face to 10 slices past the end; y and x ±500 Å (20 voxels) around it
    assert boxes == [
        ((0, 60, 20), (15, 101, 61)),
        ((26, 60, 20), (48, 101, 62)),
        ((36, 0, 100), (48, 41, 141)),
        ((30, 0, 100), (48, 41, 141)),
    ]
    # the volume's origin moves the voxels; the faces are given in the graph's frame
    moved = end_boxes(coords + np.array([0, 0, 0, 500.0]), 500.0, 1675.0, PX, (0.0, 0.0, 500.0))
    assert [(tuple(lo), tuple(hi)) for lo, hi in moved] == boxes


def _rows(*chains):
    rows, secs = [], []
    for cid, x, y, points in chains:
        for z, sec in points:
            rows.append([cid, x, y, z])
            secs.append(sec)
    return np.array(rows, dtype=float), np.array(secs)


def test_seam_end_boxes_lie_around_the_free_ends_near_a_seam():
    rows, secs = _rows(
        # crosses the seam: its points beside the seam are not ends, its ends lie 1200 Å away
        (0, 1000.0, 1000.0, [(0, 0), (400, 0), (800, 0), (1175, 0), (1225, 1), (2400, 1)]),
        (1, 3000.0, 1000.0, [(0, 0), (400, 0), (900, 0)]),  # an end 300 Å below the seam
        (2, 5000.0, 2000.0, [(1300, 1), (2400, 1), (2700, 1)]),  # 100 Å above; and 1500 Å
        (3, 500.0, 500.0, [(1190, 0)]),  # one point: the writer drops it, it is no end
    )
    seams = find_seams(rows, secs)
    assert seams == [(1200.0, 0, 1)]  # midway between 1175 and 1225
    exact = seam_end_boxes(rows, [1200.0], PX, widen_A=0.0)
    # centre rounded, ±1000 Å across, ±1500 Å in depth, hi + 1
    assert [(tuple(lo), tuple(hi)) for lo, hi in exact] == [
        ((-24, 0, 80), (97, 81, 161)),
        ((-8, 40, 160), (113, 121, 241)),
    ]
    widened = seam_end_boxes(rows, [1200.0], PX)  # +250 Å for the seam smoothing
    assert [(tuple(lo), tuple(hi)) for lo, hi in widened] == [
        ((-34, -10, 70), (107, 91, 171)),
        ((-18, 30, 150), (123, 131, 251)),
    ]
    by_seam = seam_end_boxes(rows, [1200.0], PX, by_seam=True)
    assert list(by_seam) == [0] and len(by_seam[0]) == 2


def _sampled(geometry, grid, i, lo, hi):
    """Every source pixel the export's bilinear sampling reads for the canvas box, in
    section ``i``'s frame: rows and columns (floor and floor + 1), inside the section."""
    nz = geometry.n_slices[i]
    z0 = sum(geometry.n_slices[:i])
    f = geometry.fields
    bottom = 0.5 * f[i - 1] if i >= 1 and f[i - 1] is not None else None
    top = -0.5 * f[i] if i < len(f) and f[i] is not None else None
    inverse = st._SliceInverse(grid, bottom, top, nz)
    hc, wc = geometry.hc, geometry.wc
    yy, xx = np.mgrid[0:hc, 0:wc]
    pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    inside = (yy.ravel() >= lo[1]) & (yy.ravel() < hi[1]) & (xx.ravel() >= lo[2])
    inside &= xx.ravel() < hi[2]
    h, w = geometry.section_hw[i]
    rows, cols = [], []
    for k in range(nz):
        e = inverse(k)  # in order: each slice starts from the previous one, as the export's
        if not lo[0] <= z0 + k < hi[0]:
            continue
        q = pts if e is None else pts - grid.upsample(e)
        src = geometry.inverses[i].apply(q[inside])
        r, c = np.floor(src[:, 1]).astype(int), np.floor(src[:, 0]).astype(int)
        keep = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        rows += [r[keep], np.minimum(r[keep] + 1, h - 1)]
        cols += [c[keep], np.minimum(c[keep] + 1, w - 1)]
    return np.concatenate(rows), np.concatenate(cols)


def test_a_footprint_follows_the_frame_pose_and_widens_by_the_warp():
    shift = IDENTITY.shifted(5.0, 3.0)
    turn = make_pose(12.0, 0.0, 0.0).shifted(20.0, -4.0)
    lo, hi = (5, 20, 25), (13, 34, 41)  # slices 5-7 of section 0 and 0-4 of section 1
    plain = cp.source_footprint(_geometry([shift, turn]), lo, hi)
    assert [i for i, _, _ in plain] == [0, 1]
    # through the inverse pose: the canvas box less the shift (5, 3), 2 voxels to spare
    assert plain[0] == (0, (5, 15, 18), (8, 33, 38))
    assert plain[1][1][0] == 0 and plain[1][2][0] == 5

    grid = st._CanvasGrid((80, 90), 8)
    field = grid.field(
        _Field(
            lambda xy: np.column_stack(
                [3.0 + 2.0 * np.sin(xy[:, 1] / 9.0), -2.5 + np.cos(xy[:, 0] / 11.0)]
            )
        )
    )
    warped = _geometry([shift, turn], fields=[field])
    got = source_footprint(warped, lo, hi)
    for (i, flo, fhi), (_, plo, phi) in zip(got, plain, strict=True):
        assert flo[1] < plo[1] or fhi[1] > phi[1]  # wider by the warp
        rows, cols = _sampled(warped, grid, i, lo, hi)
        assert rows.min() >= flo[1] and rows.max() < fhi[1], i
        assert cols.min() >= flo[2] and cols.max() < fhi[2], i
    # a box beside the canvas, or between no slices, maps to nothing
    assert source_footprint(warped, (0, 90, 95), (4, 99, 99)) == []
    assert source_footprint(warped, (16, 20, 25), (20, 34, 41)) == []


def test_an_end_with_a_possible_join_has_a_box_of_its_own_kind(tmp_path):
    """The bundle tells the ends that may have a partner from those that have none, so that a
    size limit drops the others first."""
    rows, secs = _rows(
        (0, 700.0, 700.0, [(0, 0), (175, 0)]),  # its upper end has a possible join
        (1, 1500.0, 700.0, [(0, 0), (175, 0)]),
        (2, 700.0, 700.0, [(200, 1), (375, 1)]),  # and this one's lower end is its partner
    )
    possible = np.array([False, True, False, False, True, False])
    geometry = _geometry([IDENTITY] * 2)
    hooks, _ = _session(tmp_path)
    hooks.plan(rows, secs, geometry, [], possible_ends=possible)
    seam = lambda xyz: seam_end_boxes(  # noqa: E731 - the crop around one end
        np.array([[9, *xyz], [9, 0, 0, 1e6]], float), [187.5], PX
    )
    want = {3: [], 2: []}
    for r, maybe in zip(rows, possible, strict=True):
        ((lo, hi),) = seam(r[1:])
        want[3 if maybe else 2] += source_footprint(geometry, lo, hi)
    for kind, boxes in want.items():
        got = [(b.section, b.lo, b.hi) for b in hooks.planned.boxes if b.kind == kind]
        assert sorted(got) == sorted(boxes) and got, kind
    hooks.writer.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        assert b.manifest["full_boxes"] == {
            "every_end": 0,
            "seam_ends": len(want[2]),
            "possible_ends": len(want[3]),
            "density": 0,
        }


# --------------------------------------------------------------------------- #
# The size limit
# --------------------------------------------------------------------------- #
def _box(kind, group, section, chunk, label):
    lo = (chunk[0] * 16, chunk[1] * 64, chunk[2] * 64)
    return PlannedBox(kind, group, section, lo, (lo[0] + 16, lo[1] + 64, lo[2] + 64), label)


def _plan():
    shape = (64, 256, 256)
    boxes = [_box(1, 0, 0, (0, 0, i), "s0") for i in range(3)]
    boxes += [_box(1, 1, 1, (0, 0, 0), "s1")]
    cut0, cut1 = "the cut between s0 and s1", "the cut between s1 and s2"
    boxes += [_box(2, 0, 0, (1, 0, 0), cut0), _box(2, 0, 1, (1, 0, 0), cut0)]
    boxes += [_box(2, 1, 1, (2, 0, 0), cut1)]
    boxes += [_box(3, 0, 0, (1, 1, 0), cut0), _box(3, 1, 1, (2, 1, 0), cut1)]
    boxes += [_box(4, 0, 0, (3, 0, 0), ""), _box(4, 0, 1, (3, 0, 0), "")]
    return SharePlan(
        names=["s0", "s1"],
        shapes=[shape, shape],
        quarter_shapes=[(1, 64, 64)] * 2,
        itemsize=1,
        boxes=boxes,
        quarter=True,
    )


def test_the_boxes_never_hold_more_of_the_volume_than_the_terms_say(monkeypatch, real_boxes_share):
    assert real_boxes_share == 0.5 and "up to about half of your volume" in terms_text()
    monkeypatch.setattr(cp, "BOXES_SHARE", real_boxes_share)
    plan = _plan()  # 11 chunks of the two volumes' 128
    same, notes = cp.keep_to_share(plan)
    assert notes == [] and same == plan

    ends = [_box(1, 0, 0, (z, y, x), "s0") for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)]
    dense = replace(plan, shapes=[(64, 128, 192), (64, 128, 64)], boxes=ends + plan.boxes[3:])
    kept, notes = cp.keep_to_share(dense)  # 18 chunks of 32; the most crowded section's go
    volume = sum(int(np.prod(s)) for s in dense.shapes)
    assert kept.full_bytes() <= volume / 2 < dense.full_bytes()
    assert kept.quarter and [b for b in dense.boxes if b not in kept.boxes] == ends
    assert notes == [
        "every-end boxes of s0 left out: the full-resolution boxes would hold more than 50% of "
        "the volume"
    ]


def test_the_budget_drops_end_boxes_then_seam_boxes_then_density_then_quarter_with_notes():
    plan = _plan()
    chunk = 16 * 64 * 64
    assert plan.full_bytes() == 11 * chunk
    assert plan.quarter_bytes() == 2 * 256 * 256  # whole (1, 256, 256) chunks
    total = plan.nbytes()

    same, notes = apply_budget(plan, 0, total)
    assert notes == [] and same.boxes == plan.boxes and same.quarter

    # just over: the every-end boxes of the most crowded section go first
    one, notes = apply_budget(plan, 0, total - 1)
    assert [b.label for b in one.boxes if b.kind == 1] == ["s1"]
    assert len(notes) == 1 and notes[0].startswith("every-end boxes of s0 left out:")

    # nothing fits: every piece goes, in the spec's order (the ends with a possible join after
    # those without a join), and the bundle stays too large
    none, notes = apply_budget(plan, 100, 99)
    assert none.boxes == [] and not none.quarter and none.nbytes() == 0
    assert [n.split(" left out")[0] for n in notes[:8]] == [
        "every-end boxes of s0",
        "every-end boxes of s1",
        "boxes of the ends without a join at the cut between s1 and s2",
        "boxes of the ends without a join at the cut between s0 and s1",
        "boxes of the ends with a possible join at the cut between s1 and s2",
        "boxes of the ends with a possible join at the cut between s0 and s1",
        "density footprints",
        "quarter",
    ]
    assert "budget of 0 GB" in notes[0]
    assert "10 GB a file" in notes[8]

    # fixed bytes count too: with them the last cut's ends without a join also go
    some, notes = apply_budget(plan, total - 8 * chunk, total)
    assert {b.kind for b in some.boxes} == {2, 3, 4} and some.quarter
    assert [b.group for b in some.boxes if b.kind == 2] == [0, 0]
    assert len(notes) == 3

    # room for less: every end without a join goes before one with a possible join does
    some, notes = apply_budget(plan, total - 6 * chunk, total)
    assert {b.kind for b in some.boxes} == {3, 4} and len(notes) == 4
    assert [b.group for b in some.boxes if b.kind == 3] == [0, 1]


def _budget_by_hand(plan, fixed_bytes, budget):
    """The budget as the design states it, the whole plan measured anew after every drop."""
    reason = f"the bundle would pass its budget of {cp._gb(budget)} GB"
    crowd: dict = {}
    for b in plan.boxes:
        if b.kind == 1:
            crowd[b.group] = crowd.get(b.group, 0) + 1
    steps = [(1, g) for g in sorted(crowd, key=lambda g: (-crowd[g], g))]
    for k in (2, 3):
        steps += [(k, g) for g in sorted({b.group for b in plan.boxes if b.kind == k})[::-1]]
    steps += [(4, None)] if any(b.kind == 4 for b in plan.boxes) else []
    steps += [("quarter", None)] if plan.quarter else []
    notes = []
    for kind, group in steps:
        if fixed_bytes + plan.nbytes() <= budget:
            break
        if kind == "quarter":
            plan = SharePlan(**{**vars(plan), "quarter": False})
            notes.append(f"quarter left out: {reason}")
            continue
        out = [b for b in plan.boxes if b.kind == kind and (group is None or b.group == group)]
        plan = SharePlan(**{**vars(plan), "boxes": [b for b in plan.boxes if b not in out]})
        notes.append(cp._DROPPED[kind].format(label=out[0].label, reason=reason))
    total = fixed_bytes + plan.nbytes()
    if total > budget:
        notes.append(
            f"the bundle is about {cp._gb(total)} GB, more than its budget of "
            f"{cp._gb(budget)} GB; the upload form takes at most {cp.FORM_LIMIT_GB} GB a file"
        )
    return plan, notes


def _crowded_plan(rng) -> SharePlan:
    """Boxes of every kind over a few sections, overlapping within and across their groups."""
    shapes = [(64, 256, 256)] * 3
    boxes = []
    for _ in range(int(rng.integers(5, 40))):
        kind = int(rng.integers(1, 5))
        section = int(rng.integers(0, 3))
        group = section if kind == 1 else int(rng.integers(0, 2)) if kind in (2, 3) else 0
        lo = rng.integers(-8, [60, 250, 250])
        hi = lo + rng.integers(1, [40, 160, 160])
        label = {1: f"s{section}", 2: f"cut {group}", 3: f"cut {group}", 4: ""}[kind]
        boxes.append(PlannedBox(kind, group, section, tuple(lo), tuple(hi), label))
    return SharePlan(
        names=["s0", "s1", "s2"],
        shapes=shapes,
        quarter_shapes=[(16, 64, 64)] * 3,
        itemsize=1,
        boxes=boxes,
        quarter=bool(rng.integers(0, 2)),
    )


def test_the_budget_keeps_and_notes_what_measuring_anew_each_step_would():
    rng = np.random.default_rng(15)
    for _ in range(40):
        plan = _crowded_plan(rng)
        total = plan.nbytes()
        for budget in {0, total // 4, total // 2, total - 1, total, total + 1}:
            got, notes = apply_budget(plan, 1000, budget)
            want, want_notes = _budget_by_hand(plan, 1000, budget)
            assert got.boxes == want.boxes and got.quarter == want.quarter
            assert notes == want_notes and got.nbytes() == want.nbytes()


def test_the_budget_measures_each_box_s_chunks_once(monkeypatch):
    plan = _crowded_plan(np.random.default_rng(4))
    calls = []
    real = cp._box_chunks
    monkeypatch.setattr(cp, "_box_chunks", lambda p, b: calls.append(b) or real(p, b))
    for budget in (0, plan.nbytes() // 2):  # every step taken; some
        calls.clear()
        apply_budget(plan, 0, budget)
        assert len(calls) == len(plan.boxes)


def _free(monkeypatch, free):
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(total=free, used=0, free=free)
    )


_ONE_MT = np.array([[0, 500.0, 400.0, 0.0], [0, 500.0, 400.0, 175.0]])
_QUARTER = 2 * 2 * 256 * 256  # two sections of (2, 15, 18) quarter voxels, in whole chunks
_VOLUME = 16 * 80 * 90  # the stitched volume of _geometry, uint8


def _plan_with_free(tmp_path, monkeypatch, free, geometry=None, density_boxes=()):
    hooks, warnings = _session(tmp_path)
    _free(monkeypatch, free)
    geometry = geometry or _geometry([IDENTITY.shifted(5.0, 3.0)] * 2)
    rows = np.zeros((0, 4))
    hooks.plan(rows, np.zeros(0, dtype=np.int64), geometry, list(density_boxes), [_ONE_MT] * 2)
    return hooks, warnings


def _notes(hooks, tmp_path):
    hooks.writer.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        return b.manifest["notes"]


def test_too_little_free_space_drops_pieces_with_a_note(tmp_path, monkeypatch):
    # room for the volume still to be written, the quarter and the spare, not the boxes
    free = cp.FREE_SPACE_SPARE_BYTES + _VOLUME + _QUARTER + 10
    hooks, warnings = _plan_with_free(tmp_path, monkeypatch, free)
    assert hooks.enabled
    assert hooks.planned.quarter and not hooks.planned.boxes
    assert [type(t).__name__ for t in hooks.recorder.taps] == ["QuarterTap"]
    assert len(warnings) == 2
    assert all("left out" in w and "free on the output drive" in w for w in warnings)
    notes = _notes(hooks, tmp_path)
    assert any(n.startswith("every-end boxes of s0 left out") for n in notes)
    assert any(n.startswith("every-end boxes of s1 left out") for n in notes)


def test_the_free_space_must_hold_the_stitched_volume_still_to_be_written(tmp_path, monkeypatch):
    # the bundle and the spare fit, but not with the volume: the bundle gives way
    free = cp.FREE_SPACE_SPARE_BYTES + _QUARTER + 10
    hooks, warnings = _plan_with_free(tmp_path, monkeypatch, free)
    assert hooks.enabled
    assert not hooks.planned.quarter and not hooks.planned.boxes
    assert hooks.recorder.taps == []
    assert len(warnings) == 3
    assert all("stitched volume" in w and "free on the output drive" in w for w in warnings)
    assert warnings[-1].startswith("quarter left out")
    assert any(n.startswith("quarter left out") for n in _notes(hooks, tmp_path))


def test_when_the_volume_alone_does_not_fit_only_what_cannot_be_dropped_is_kept(
    tmp_path, monkeypatch
):
    big = _geometry([IDENTITY.shifted(5.0, 3.0)] * 2, hc=20_000, wc=20_000)  # 6.4 GB
    density = [((0, 0, 0), (2, 3, 4))]
    hooks, warnings = _plan_with_free(tmp_path, monkeypatch, 3_000_000_000, big, density)
    assert hooks.enabled
    assert not hooks.planned.quarter and not hooks.planned.boxes
    assert hooks.recorder.taps == []
    assert len(warnings) == 1
    assert "every image piece left out" in warnings[0]
    assert "stitched volume" in warnings[0] and "6.4 GB" in warnings[0]
    hooks.keep_density(np.array([0, 0, 0]), np.zeros((2, 3, 4), np.uint8))  # still kept
    assert warnings[0] in _notes(hooks, tmp_path)


@pytest.mark.parametrize("big", [False, True], ids=["volume fits", "volume does not fit"])
def test_no_room_even_for_what_cannot_be_dropped_turns_sharing_off(tmp_path, monkeypatch, big):
    geometry = _geometry([IDENTITY.shifted(5.0, 3.0)] * 2, hc=20_000 if big else 80)
    free = _VOLUME + 10 if not big else 500_000_000  # under the 1 GB spare either way
    hooks, warnings = _plan_with_free(tmp_path, monkeypatch, free, geometry)
    assert not hooks.enabled and hooks.warned
    assert len(warnings) == 1
    assert warnings[0].startswith("the case bundle was left out: OSError: only ")
    assert "free on the output drive" in warnings[0]
    assert hooks.recorder.taps == []
    assert not list(tmp_path.glob("case.zip*"))


# --------------------------------------------------------------------------- #
# The density blocks, the taps
# --------------------------------------------------------------------------- #
def test_a_block_read_twice_is_stored_once_by_its_clipped_box(tmp_path):
    hooks, _ = _session(tmp_path)
    block = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    hooks.keep_density(np.array([0, 5, 7]), block)
    hooks.keep_density(np.array([0, 5, 7]), block.copy())  # read back, or asked as another box
    hooks.keep_density(np.array([1, 5, 7]), block[:1])
    hooks.writer.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        listed = b.manifest["density_blocks"]
        assert [(d["lo"], d["shape"]) for d in listed] == [
            ([0, 5, 7], [2, 3, 4]),
            ([1, 5, 7], [1, 3, 4]),
        ]
        got = np.load(io.BytesIO(b.read_bytes(listed[0]["name"])), allow_pickle=False)
        assert np.array_equal(got, block) and got.dtype == block.dtype
        assert b.manifest["size_by_kind"]["density"] > 0


def _block_means(vol, f):
    """The mean of every ``f`` x ``f`` x ``f`` block, of what lies inside at the edges."""
    grid = tuple(-(-n // f) for n in vol.shape)
    values, counts = np.zeros([g * f for g in grid]), np.zeros([g * f for g in grid])
    inside = tuple(slice(0, n) for n in vol.shape)
    values[inside], counts[inside] = vol, 1.0

    def sums(a):
        return a.reshape(grid[0], f, grid[1], f, grid[2], f).sum(axis=(1, 3, 5))

    return sums(values) / sums(counts)


def _quarter(tmp_path, vol, downscale=1, step=1):
    tmp_path.mkdir(parents=True, exist_ok=True)
    writer = BundleWriter(tmp_path / f"q{downscale}.zip", CONSENT)
    tap = QuarterTap(writer, {"s1": (vol.shape, vol.dtype)}, downscale=downscale)
    for k in range(0, len(vol), step):
        tap.planes("s1", downscale, range(k, min(k + step, len(vol))), vol[k : k + step])
    tap.finish()
    writer.finish("finished")
    with Bundle(tmp_path / f"q{downscale}.zip") as b:
        arr = b.array("volumes/s1/quarter")
        return arr.read((0, 0, 0), arr.shape), arr


def test_the_quarter_tap_averages_four_by_four_by_four_and_rounds(tmp_path):
    vol = np.random.default_rng(1).integers(0, 256, (9, 10, 13)).astype(np.uint8)
    got, arr = _quarter(tmp_path, vol, step=2)  # planes two at a time, as the GPU path reads
    assert arr.shape == (3, 3, 4) and arr.chunks == (1, 256, 256)
    assert arr.attrs["kind"] == "quarter"
    want = np.rint(_block_means(vol.astype(float), 4)).astype(np.uint8)  # edges: what is there
    assert np.array_equal(got, want)

    # rounding back to the type: a mean of 2.25 gives 2, one of 2.75 gives 3
    two = np.full((4, 4, 8), 2, dtype=np.uint16)
    two[:1, :, :4] = 3  # 16 of 64 voxels
    two[:3, :, 4:] = 3  # 48 of 64
    got, _ = _quarter(tmp_path / "r", two)
    assert got.tolist() == [[[2, 3]]]

    # decimated planes (--downscale 2) are averaged to the same quarter grid
    planes = vol[::2, ::2, ::2]
    got, arr = _quarter(tmp_path / "d", planes, downscale=2)
    assert arr.shape == (3, 3, 4) and arr.attrs["from_downscale"] == 2
    assert np.array_equal(got, np.rint(_block_means(planes.astype(float), 2)).astype(np.uint8))


def test_the_quarter_tap_refuses_a_skipped_plane(tmp_path):
    writer = BundleWriter(tmp_path / "q.zip", CONSENT)
    tap = QuarterTap(writer, {"s1": ((9, 10, 13), np.uint8)})
    tap.planes("s1", 1, range(1), np.zeros((1, 10, 13), np.uint8))
    with pytest.raises(ValueError, match=r"slice 2.*slice 1"):
        tap.planes("s1", 1, range(2, 3), np.zeros((1, 10, 13), np.uint8))
    writer.abort()


def test_the_full_tap_writes_each_planned_chunk_once_when_its_last_slice_passed(tmp_path):
    vol = np.random.default_rng(2).integers(0, 65535, (40, 100, 130)).astype(np.uint16)
    planned = {(0, 0, 0), (0, 1, 2), (2, 1, 1)}
    writer = BundleWriter(tmp_path / "f.zip", CONSENT)
    tap = FullTap(writer, {"s1": planned}, {"s1": vol.shape}, vol.dtype)
    for k in range(15):
        tap.planes("s1", 1, range(k, k + 1), vol[k : k + 1])
    arr = tap.arrays["s1"]
    assert arr.chunks_written == 0
    tap.planes("s1", 1, range(15, 16), vol[15:16])  # the last slice of chunk row 0
    assert arr.chunks_written == 2
    tap.planes("s1", 1, range(16, 40), vol[16:40])  # several at once: the GPU path
    assert arr.chunks_written == 3  # the partial last row, at the section's last slice
    assert tap.held_bytes == 0
    tap.finish()
    writer.finish("finished")
    with Bundle(tmp_path / "f.zip") as b:
        full = b.array("volumes/s1/full")
        assert full.shape == vol.shape and full.chunks == (16, 64, 64)
        assert full.attrs["kind"] == "full"
        for iz, iy, ix in planned:
            lo = np.array([iz * 16, iy * 64, ix * 64])
            hi = np.minimum(lo + CHUNK, vol.shape)
            assert np.array_equal(
                full.read(lo, hi), vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
            )
        assert not full.has_chunk((1, 0, 0))
    with zipfile.ZipFile(tmp_path / "f.zip") as zf:
        edge = np.frombuffer(zf.read("volumes/s1/full/2.1.1"), "<u2").reshape(16, 64, 64)
    assert not edge[8:].any() and not edge[:, 36:].any()  # padded with 0 past the edges
    assert np.array_equal(edge[:8, :36], vol[32:40, 64:100, 64:128])


# --------------------------------------------------------------------------- #
# Through the export
# --------------------------------------------------------------------------- #
def _w0(xy):
    return np.column_stack([40.0 * np.sin(xy[:, 1] / 1500.0), 30.0 * np.cos(xy[:, 0] / 1800.0)])


def _w1(xy):
    return np.column_stack([-30.0 * np.cos(xy[:, 1] / 1300.0), 35.0 * np.sin(xy[:, 0] / 1700.0)])


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """The session's 256 px demo stack, read only (``tests/share_helpers.py``)."""
    return small_stack(tmp_path_factory)


def _faces_ncc(vols, poses, k, j, shift_px=0):
    """The correlation, away from the tubes, of section ``k``'s top face and section ``j``'s
    bottom face read at the same points of the specimen (through the true poses); with
    ``shift_px`` the second face is read that far off in x (a wrong pose)."""
    from scipy.ndimage import map_coordinates

    n = vols[k].shape[1]
    yy, xx = np.mgrid[0:n, 0:n].astype(float) * PX
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    pj = poses[j].inverse().apply(poses[k].apply(xy)) / PX
    pj[:, 0] += shift_px
    inside = ((pj >= 1) & (pj <= n - 2)).all(axis=1)
    top = vols[k][-3:].mean(axis=0).ravel()
    bottom = map_coordinates(vols[j][:3].mean(axis=0), [pj[:, 1], pj[:, 0]], order=1)
    # the background only: the tubes continue in any stack
    m = inside & (top > 170) & (bottom > 170)
    a, b = top[m] - top[m].mean(), bottom[m] - bottom[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_the_demo_stack_is_one_specimen_cut_into_sections(tmp_path, demo):
    vols = [np.asarray(LazyMrcVolume(str(demo / f"sec0{k}.mrc")), float) for k in (1, 2, 3)]
    assert all(v.shape == (48, 256, 256) for v in vols)
    poses = demo_poses()
    # each face continues the one below it under the true pose, and under no other
    assert all(_faces_ncc(vols, poses, k, k + 1) > 0.6 for k in (0, 1))
    assert _faces_ncc(vols, poses, 0, 1, shift_px=40) < 0.2
    assert _faces_ncc(vols, poses, 0, 2) < 0.3  # 1200 Å apart: little left in common
    # the graphs trace the tubes in each section's own frame: every point on a lumen, darker
    # than the background; the gap microtubule is left out of the middle section's graph only
    from pandorica.io.amira import read_segmented_points
    from pandorica.share._demo import gap_mt

    for k, v in enumerate(vols):
        rows = read_segmented_points(str(demo / f"sec0{k + 1}_spatialGraph.am"))
        zyx = np.rint(rows[:, [3, 2, 1]] / PX).astype(int)
        assert np.median(v[zyx[:, 0], zyx[:, 1], zyx[:, 2]]) < np.median(v) - 30
        ids = set(range(24)) - ({gap_mt()} if k == 1 else set())
        assert set(np.unique(rows[:, 0]).astype(int)) == ids
    # the true joins name the ends that meet at the cut
    ends = []
    for k in range(3):
        c = read_segmented_points(str(demo / f"sec0{k + 1}_spatialGraph.am"))
        pieces = {int(m): c[c[:, 0] == m, 1:3] for m in np.unique(c[:, 0])}
        ends.append({m: poses[k].apply(xy[[0, -1]]) for m, xy in pieces.items()})
    for k, joins in enumerate(demo_joins()):
        assert len(joins) == 23
        for lower, lower_end, upper, upper_end in joins:
            step = ends[k][lower][lower_end] - ends[k + 1][upper][upper_end]
            assert np.linalg.norm(step) < 5.0  # the slope over the 25 Å between the two points
    # the same seed, the same files
    again = make_demo_stack(tmp_path / "again", "mrc")
    assert sorted(p.name for p in again.iterdir()) == sorted(p.name for p in demo.iterdir())
    assert all((again / p.name).read_bytes() == p.read_bytes() for p in demo.iterdir())


def _export(folder, out, share=None, **kw):
    ds = load_dataset(str(folder))
    kwargs = {
        "cuts": demo_cuts([_Field(_w0), _Field(_w1)]),
        "refine": RefineSettings(),
        "use_gpu": False,
        **kw,
    }
    if share is None:
        return st.export_stitched(ds, demo_poses(), str(out), **kwargs)
    with recording(share.recorder):
        return st.export_stitched(ds, demo_poses(), str(out), share=share, **kwargs)


def _demo_session(tmp_path, folder):
    ds = load_dataset(str(folder))
    return _session(tmp_path, {s.image_path: s.name for s in ds.sections})


@pytest.fixture(scope="module")
def plain(tmp_path_factory, demo):
    return _export(demo, tmp_path_factory.mktemp("plain") / "out")


def _same_outputs(a, b):
    assert set(a) == set(b)
    for key in ("volume", "graph", "removed", "record"):
        if key in a:
            assert Path(a[key]).read_bytes() == Path(b[key]).read_bytes(), key


def test_the_export_writes_the_same_bytes_with_and_without_share(tmp_path, demo, plain):
    hooks, warnings = _demo_session(tmp_path, demo)
    got = _export(demo, tmp_path / "out", share=hooks)
    _same_outputs(plain, got)
    assert hooks.enabled and warnings == []
    assert {b.kind for b in hooks.planned.boxes} == {1, 2, 4}  # every join of the demo is sure
    hooks.writer.finish("finished")

    with Bundle(tmp_path / "case.zip") as b:
        arrays = {a["name"]: a for a in b.manifest["arrays"]}
        assert not any("read_d" in name for name in arrays)  # the export reads no image steps
        for k in (1, 2, 3):
            assert f"volumes/sec0{k}/quarter" in arrays and f"volumes/sec0{k}/full" in arrays
        assert {"geometry/export.json", "geometry/fields.npz"} <= set(b.names())
        assert b.manifest["density_blocks"]  # the blocks the clean-up's density step read
        for name in ("quarter", "full", "density", "geometry"):
            assert b.manifest["size_by_kind"][name] > 0, name

        vol = np.asarray(LazyMrcVolume(str(demo / "sec02.mrc")))
        quarter = b.array("volumes/sec02/quarter")
        got_q = quarter.read((0, 0, 0), quarter.shape)
        assert np.array_equal(got_q, np.rint(_block_means(vol.astype(float), 4)).astype(np.uint8))
        full = b.array("volumes/sec02/full")
        n_chunks = 0
        for iz in range(full.grid[0]):
            for iy in range(full.grid[1]):
                for ix in range(full.grid[2]):
                    if not full.has_chunk((iz, iy, ix)):
                        continue
                    lo = np.array([iz * 16, iy * 64, ix * 64])
                    hi = np.minimum(lo + CHUNK, vol.shape)
                    want = vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
                    assert np.array_equal(full.read(lo, hi), want)
                    n_chunks += 1
        assert 0 < n_chunks == arrays["volumes/sec02/full"]["chunks_written"]
        for d in b.manifest["density_blocks"]:
            block = np.load(io.BytesIO(b.read_bytes(d["name"])), allow_pickle=False)
            assert list(block.shape) == d["shape"]

        geometry = ExportGeometry.load(b)
    assert geometry.n_slices == [48, 48, 48] and geometry.downscale == 1
    assert geometry.dtype == "|u1" and geometry.device == "cpu"
    assert geometry.names == ["sec01", "sec02", "sec03"]
    poses_px = [st.pose_to_pixel(p, PX) for p in demo_poses()]
    hc, wc, offset = st._corner_bbox(poses_px, [(256, 256)] * len(poses_px))
    assert (geometry.hc, geometry.wc) == (hc, wc) and list(geometry.offset) == list(offset)
    for k, pose in enumerate(poses_px):
        frame = pose.shifted(float(offset[0]), float(offset[1]))
        assert geometry.frames[k] == frame and geometry.inverses[k] == invert_pose(frame)
    grid = st._CanvasGrid((hc, wc), 8)
    for k, w in enumerate((_w0, _w1)):
        want = grid.field(st.FramedWarp(st._SumWarp([_Field(w)]), geometry.frames[k], PX))
        assert np.array_equal(geometry.fields[k], want)


@pytest.mark.parametrize("where", ["plan", "tap", "density", "export phase"])
def test_a_failing_share_hook_turns_sharing_off_with_one_warning(
    tmp_path, demo, plain, monkeypatch, where
):
    def boom(*args, **kwargs):
        raise RuntimeError("no bundle today")

    target = {
        "plan": (ShareHooks, "plan"),
        "tap": (QuarterTap, "planes"),
        "density": (ShareHooks, "keep_density"),
        "export phase": (ShareHooks, "reading_export"),
    }[where]
    monkeypatch.setattr(*target, boom)
    hooks, warnings = _demo_session(tmp_path, demo)
    got = _export(demo, tmp_path / "out", share=hooks)
    _same_outputs(plain, got)
    assert warnings == [LEFT_OUT]
    assert not hooks.enabled and hooks.warned
    assert not list(tmp_path.glob("case.zip*"))  # the partial bundle is removed


def test_a_run_without_a_volume_never_plans(tmp_path, demo, monkeypatch):
    calls = []
    monkeypatch.setattr(ShareHooks, "plan", lambda self, *a, **k: calls.append(a))
    hooks, warnings = _demo_session(tmp_path, demo)
    _export(demo, tmp_path / "out", share=hooks, write_volume=False)
    assert calls == [] and hooks.enabled and warnings == []
    hooks.writer.abort()


def _geometry_bundle(tmp_path, change=None, fields=None) -> Path:
    """A bundle holding only a two-section geometry, ``change(d)`` applied to its
    ``export.json`` and ``fields`` (name: array) as its ``fields.npz``."""
    d = _geometry([IDENTITY, IDENTITY]).to_dict()
    if change is not None:
        change(d)
    buf = io.BytesIO()
    np.savez(buf, **(fields or {}))
    path = tmp_path / "geometry.zip"
    w = BundleWriter(path, CONSENT)
    w.add_bytes(cp.GEOMETRY_JSON, json.dumps(d).encode())
    w.add_bytes(cp.GEOMETRY_FIELDS, buf.getvalue())
    w.finish("finished")
    return path


def _set(key, value):
    return lambda d: d.update({key: value})


@pytest.mark.parametrize(
    "change, words",
    [
        (_set("hc", 0), "hc"),
        (_set("wc", -90), "wc"),
        (_set("coarse_px", -1), "coarse_px"),
        (_set("downscale", 0), "downscale"),
        (_set("n_slices", [8, -1]), "n_slices"),
        (_set("section_hw", [[60, 70], [-1, 70]]), "section_hw"),
    ],
)
def test_a_crafted_geometry_is_refused_in_plain_words(tmp_path, change, words):
    with Bundle(_geometry_bundle(tmp_path, change)) as b, pytest.raises(ValueError, match=words):
        ExportGeometry.load(b)


def test_a_geometry_at_coarse_px_zero_loads(tmp_path):
    """``--warp-coarse-px 0`` (the warp at every pixel) is a run's own setting."""
    with Bundle(_geometry_bundle(tmp_path, _set("coarse_px", 0))) as b:
        assert ExportGeometry.load(b).coarse_px == 0


def test_a_geometry_whose_fields_file_lacks_a_listed_field_is_refused(tmp_path):
    bundle = _geometry_bundle(tmp_path, _set("fields", [True]))
    with Bundle(bundle) as b, pytest.raises(MissingBundleData, match="field_0"):
        ExportGeometry.load(b)


def test_kept_crops_report_every_block_to_on_crop(tmp_path):
    from tests.test_kept_crops import SHAPE, _volume, _write

    seen = []

    def on_crop(lo, block):
        assert not block.flags.writeable  # a view the bundle cannot change
        seen.append((np.array(lo), np.array(block)))

    path = tmp_path / "v.am"
    vol = _volume(np.uint8)
    kept = KeptCrops(SHAPE, np.uint8, str(path), on_crop=on_crop)
    inside, across = ((1, 2, 3), (4, 6, 8)), ((-2, 1, 1), (3, 5, 5))
    kept.keep([(np.array(lo), np.array(hi)) for lo, hi in (inside, across)])
    _write("amira", path, vol, kept=kept)
    other = ((0, 0, 0), (3, 3, 3))  # not kept: read back from the file
    answers = [kept.crop(*box) for box in (inside, across, other)]
    assert kept.read_back == 1
    assert len(seen) == 3
    for (block, lo), (lo_seen, block_seen) in zip(answers, seen, strict=True):
        assert np.array_equal(lo, lo_seen) and np.array_equal(block, block_seen)
    assert list(seen[1][0]) == [0, 1, 1]  # keyed by the clipped box


def test_watch_volume_uses_the_crops_it_is_given():
    from pandorica.stitch.refine import end as en
    from tests.test_refine_density import S, _stack_rows

    merged, rows, faces, chained = _stack_rows(3)
    run = en.prepare_merged(merged, rows, faces, chained, S, 1e9)

    class Crops:
        shape, dtype, read_back = (150, 40, 80), np.dtype(np.uint8), 0

        def keep(self, boxes):
            self.kept = list(boxes)

    crops = Crops()
    assert (
        run.watch_volume("v.am", (150, 40, 80), np.uint8, 25.0, 1, [True] * 3, crops=crops) is crops
    )
    assert crops.kept and all(a is b for a, b in zip(crops.kept, run.density_boxes, strict=True))


def test_an_imod_stack_gets_an_amira_copy_with_section_idx(tmp_path):
    from tests.test_export_formats import _mrc_stack

    folder = tmp_path / "in"
    folder.mkdir()
    _mrc_stack(folder, "u1", n=2)
    chain = {"cuts": [make_result([(0, 1, 0, 0)], [((1, 1, 1, 0), 2, "x")])]}
    plain = st.export_stitched(
        load_dataset(str(folder)), [IDENTITY] * 2, str(tmp_path / "a"), use_gpu=False, **chain
    )
    ds = load_dataset(str(folder))
    assert graph_output_format(ds) == "imod"
    hooks, warnings = _session(tmp_path, {s.image_path: s.name for s in ds.sections})
    with recording(hooks.recorder):
        got = st.export_stitched(
            ds, [IDENTITY] * 2, str(tmp_path / "b"), use_gpu=False, share=hooks, **chain
        )
    assert got["graph"].endswith("stitched_model.mod")
    _same_outputs(plain, got)
    assert warnings == []
    hooks.writer.finish("finished")
    with Bundle(tmp_path / "case.zip") as b:
        copy = b.read_bytes("run/stitched_spatialGraph.am")
    assert b"        Possible_level_2 {" in copy
    (tmp_path / "copy.am").write_bytes(copy)
    graph = read_spatial_graph(str(tmp_path / "copy.am"))
    assert set(graph.point_int_fields["SectionIdx"].tolist()) == {0, 1}
    # both sections' rows, as the model holds them, and the two ends of the possible join
    assert len(graph.point_coordinates) == 12
    assert graph.edge_int_fields["Joins"].tolist() == [0, 0, 0, 2]
