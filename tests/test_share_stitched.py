# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The stitched-box builder (``pandorica.share.stitched``): a box of the stitched volume,
rendered from full-resolution section boxes (the section volumes, or a bundle's ``full``
arrays), equals what the export wrote on the processor, bit for bit. What the source lacks
raises, or is blacked out and marked in lenient mode. A replay rebuilds the density blocks a
bundle lacks, and every block when it places the sections otherwise, as its own export would
write them."""

from __future__ import annotations

import io
import json
import re
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from pandorica.io.mrc import LazyMrcVolume
from pandorica.io.volume import recording
from pandorica.share._demo import demo_id_pairs, demo_poses
from pandorica.share.bundle import Bundle, BundleWriter
from pandorica.share.capture import ExportGeometry, ReadRecorder, ShareHooks
from pandorica.share.errors import MissingBundleData
from pandorica.share.replay import replay
from pandorica.share import stitched as stitched_module
from pandorica.share.stitched import StitchedView, bundle_source, volume_source
from pandorica.share.terms import Consent
from pandorica.stitch import stitch as st
from pandorica.stitch.cli import _linear_algebra
from pandorica.stitch.dataset import load_dataset
from pandorica.stitch.refine.settings import RefineSettings
from tests.share_helpers import run_case, small_bundle_copy, small_stack
from tests.share_helpers import small_case as session_small_case
from tests.test_export_inverse import _Field
from tests.test_share_replay import _rewrite, _shift_second_section

CONSENT = Consent(terms_version=1, answer="yes", agreed_at="2026-12-14T10:00:00")
SECTIONS = ("sec01", "sec02", "sec03")


def _quiet(line: str) -> None:
    """A log that keeps the terminal clean."""


def _w0(xy):  # the first cut's microtubule warp (Å)
    return np.column_stack([40.0 * np.sin(xy[:, 1] / 1500.0), 30.0 * np.cos(xy[:, 0] / 1800.0)])


def _w1(xy):  # the second cut's
    return np.column_stack([-30.0 * np.cos(xy[:, 1] / 1300.0), 35.0 * np.sin(xy[:, 0] / 1700.0)])


def _i0(xy):  # the first cut's image warp, added to its microtubule warp
    return np.column_stack([12.0 * np.cos(xy[:, 0] / 900.0), -9.0 * np.sin(xy[:, 1] / 1100.0)])


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The 256 px demo stack exported on the processor to MRC with a microtubule warp on both
    cuts and an image warp on the first (so the middle section carries both), with sharing:
    the written stitched volume, the export's geometry, the bundle and the section volumes."""
    return _export_demo(tmp_path_factory.mktemp("stitched"), small_stack(tmp_path_factory))


def _export_demo(tmp: Path, folder: Path, **kw) -> SimpleNamespace:
    """:func:`exported`'s case of the demo stack ``folder`` (read only) in ``tmp``; ``kw``
    goes to ``export_stitched``."""
    ds = load_dataset(str(folder))
    writer = BundleWriter(tmp / "case.zip", CONSENT)
    warnings: list[str] = []
    recorder = ReadRecorder(
        writer, {s.image_path: s.name for s in ds.sections}, warn=warnings.append
    )
    hooks = ShareHooks(writer, recorder)
    with recording(recorder):
        written = st.export_stitched(
            ds,
            demo_poses(),
            str(tmp / "out"),
            warps=[_Field(_w0), _Field(_w1)],
            image_warps=[_Field(_i0), None],
            interface_id_pairs=demo_id_pairs(),
            interface_accepted=[True, True],
            refine=RefineSettings(),
            use_gpu=False,
            share=hooks,
            **kw,
        )
    assert hooks.enabled and warnings == []
    writer.finish("finished")
    with Bundle(tmp / "case.zip") as b:
        geometry = ExportGeometry.load(b)
    # the case is what the test says: both cuts warp the volume, by several pixels
    assert all(f is not None and np.abs(f).max() > 1.0 for f in geometry.fields)
    assert geometry.device == "cpu" and geometry.dtype == "|u1"
    return SimpleNamespace(
        geometry=geometry,
        stitched=np.asarray(LazyMrcVolume(written["volume"])),
        bundle=tmp / "case.zip",
        sections=[LazyMrcVolume(str(folder / f"{name}.mrc")) for name in SECTIONS],
        folder=folder,
    )


def _boxes(g) -> list[tuple[tuple, tuple]]:
    """Ten boxes of the stitched volume ``[lo, hi)``: across both seams, at the canvas' corners
    (where some sections have no voxel) and edges, a row and a column across the canvas, every
    slice of a thin pillar, one voxel. Their order makes the builder go back to earlier slices
    of a section, so it resumes from the fields it kept."""
    Z, H, W = g.full_z, g.hc, g.wc
    s1, s2 = g.z0[1], g.z0[2]
    return [
        ((s1 - 8, 100, 90), (s1 + 8, 164, 170)),  # across the first seam
        ((s2 - 8, 30, W - 120), (s2 + 8, 110, W - 40)),  # across the second seam
        ((0, 0, 0), (6, 40, 40)),  # the canvas' first corner
        ((Z - 5, H - 37, W - 29), (Z, H, W)),  # the far corner, the last slices
        ((0, H // 2, W // 2), (Z, H // 2 + 3, W // 2 + 5)),  # every slice: both seams
        ((70, 0, 0), (71, 1, W)),  # one row along the canvas' edge, mid-section
        ((23, 0, 117), (61, H, 118)),  # one column across the canvas and the first seam
        ((s2 - 1, 120, 140), (s2, 121, 141)),  # one voxel: the middle section's last slice
        ((60, 7, 3), (80, 90, 70)),  # the middle section near the canvas' edge
        ((100, H - 60, 0), (Z, H, 60)),  # the last section, a corner beyond its frame
    ]


def _cut(vol, lo, hi):
    return vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]


def _differ(got, want) -> str:
    bad = got != want
    return f"{int(bad.sum())} of {bad.size} voxels differ, first at {np.argwhere(bad)[:1]}"


# --------------------------------------------------------------------------- #
# How exact: numpy's linear-algebra library
# --------------------------------------------------------------------------- #
MEASURED_ON = "accelerate"  # the library the builder was measured bit-exact with (macOS)


def _library() -> str:
    """numpy's linear-algebra library, as a run's manifest names it (``accelerate``,
    ``openblas`` ...)."""
    return _linear_algebra()["name"]


class _Like:
    """
    Compares rendered blocks with what the export wrote. With the linear-algebra library the
    builder was measured on (:data:`MEASURED_ON`) each block must be the export's to the bit.
    With another, the pose's matrix product may round a window's sampling coordinates
    otherwise than the whole canvas' in their last bit (``_window_coords`` in
    ``pandorica/stitch/stitch.py``), so rare voxels may differ: each by at most one grey level,
    and in at most :data:`BOUND` of all the voxels one test compares (:meth:`check`).
    """

    BOUND = 0.001  # 0.1 %

    def __init__(self):
        self.library = _library()
        self.exact = self.library == MEASURED_ON
        self.voxels = self.differ = 0

    def __call__(self, got, want, what=None) -> None:
        got, want = np.asarray(got), np.asarray(want)
        assert got.shape == want.shape, (what, got.shape, want.shape)
        if self.exact:
            assert np.array_equal(got, want), (what, _differ(got, want))
            return
        step = np.abs(got.astype(np.float64) - want.astype(np.float64))
        assert step.max(initial=0.0) <= 1.0, (what, self.library, _differ(got, want))
        self.voxels += got.size
        self.differ += int(np.count_nonzero(step))

    def check(self) -> None:
        assert (
            self.differ <= self.BOUND * self.voxels
        ), f"{self.differ} of {self.voxels} voxels differ by one grey level with {self.library}"


@contextmanager
def _like():
    """A :class:`_Like`, its bound checked when the block ends."""
    like = _Like()
    yield like
    like.check()


def _joins_per_cut(record) -> list:
    """A stitch record's joins, cut by cut: ``[(label, joins)]``."""
    r = json.loads(Path(record).read_text())
    return [(it["label"], sorted(map(tuple, it["joins"]))) for it in r["interfaces"]]


# --------------------------------------------------------------------------- #
# As the export writes it
# --------------------------------------------------------------------------- #
def test_a_rendered_box_equals_the_written_volume(exported, monkeypatch):
    """To the bit with the library the builder was measured on; else within :class:`_Like`'s
    bound."""
    g, stitched = exported.geometry, exported.stitched
    boxes = _boxes(g)
    view = StitchedView(g, volume_source(exported.sections))
    with _like() as like:
        for lo, hi in boxes:
            got, want = view.render(lo, hi), _cut(stitched, lo, hi)
            assert got.dtype == want.dtype, (lo, hi)
            like(got, want, (lo, hi))
        # not an empty case: the boxes hold the image and the black beyond the sections' frames
        corner = _cut(stitched, *boxes[2])
        assert corner.any() and not corner.all()

        # the same from arrays, in another order (a new builder starts each section afresh)
        arrays = StitchedView(g, volume_source([np.asarray(v) for v in exported.sections]))
        for lo, hi in boxes[::-1][:4]:
            like(arrays.render(lo, hi), _cut(stitched, lo, hi), (lo, hi))

        # and from the bundle's full-resolution boxes: each block the density step read lies
        # in the bundle's footprint of it, and renders as the export wrote it (the bundle
        # holds it)
        with Bundle(exported.bundle) as b:
            view = StitchedView(g, bundle_source(b))
            blocks = b.manifest["density_blocks"]
            assert blocks
            for d in blocks:
                lo = tuple(d["lo"])
                hi = tuple(a + n for a, n in zip(lo, d["shape"], strict=True))
                kept = np.load(io.BytesIO(b.read_bytes(d["name"])), allow_pickle=False)
                assert np.array_equal(kept, _cut(stitched, lo, hi)), (lo, hi)
                like(view.render(lo, hi), kept, (lo, hi))

        # with room for four fields a section: fields kept, dropped and resumed alike
        monkeypatch.setattr(stitched_module, "FIELD_CACHE_BYTES", 4 * _field_bytes(g))
        tight = StitchedView(g, volume_source(exported.sections))
        for lo, hi in boxes + boxes[::-1]:
            like(tight.render(lo, hi), _cut(stitched, lo, hi), (lo, hi))
        assert all(f.held <= 4 * _field_bytes(g) for f in tight._inverses.values())


def test_a_geometry_at_coarse_px_zero_loads_and_renders_as_its_export_writes_it(
    tmp_path, tmp_path_factory
):
    """``--warp-coarse-px 0`` (the warp at every pixel, no division by the spacing): the
    bundle's geometry loads, and boxes render from the bundle and from the volumes as the
    export wrote them."""
    case = _export_demo(tmp_path, small_stack(tmp_path_factory), warp_coarse_px=0)
    g, stitched = case.geometry, case.stitched
    assert g.coarse_px == 0 and g.grid().shape == (g.hc, g.wc)  # a node on every pixel
    assert all(f.shape == (g.hc, g.wc, 2) for f in g.fields)
    with _like() as like:
        view = StitchedView(g, volume_source(case.sections))
        for lo, hi in _boxes(g)[:3]:
            like(view.render(lo, hi), _cut(stitched, lo, hi), (lo, hi))
        with Bundle(case.bundle) as b:
            view = StitchedView(ExportGeometry.load(b), bundle_source(b))
            blocks = b.manifest["density_blocks"]
            assert blocks
            for d in blocks[:3]:
                lo = tuple(d["lo"])
                hi = tuple(a + n for a, n in zip(lo, d["shape"], strict=True))
                like(view.render(lo, hi), _cut(stitched, lo, hi), (lo, hi))


def test_a_window_samples_where_the_whole_canvas_samples(exported):
    """The window's sampling coordinates are the whole canvas' to the bit: the pose's matrix
    product may not round differently on a smaller array. Measured with one linear-algebra
    library; another may round otherwise (``_window_coords``)."""
    library = _library()
    if library != MEASURED_ON:
        pytest.skip(
            f"numpy's linear-algebra library here is {library}: a window's coordinates were "
            f"measured equal to the whole canvas' to the bit only with {MEASURED_ON}"
        )
    g = exported.geometry
    grid = g.grid()
    hc, wc = g.hc, g.wc
    out_pts = np.empty((hc * wc, 2), dtype=np.float32)  # as the export makes them
    out_pts[:, 0] = np.tile(np.arange(wc, dtype=np.float32), hc)
    out_pts[:, 1] = np.repeat(np.arange(hc, dtype=np.float32), wc)
    i = 1  # the middle section: both faces warped
    n = g.n_slices[i]
    sequence = st._SliceInverse(grid, 0.5 * g.fields[i - 1], -0.5 * g.fields[i], n)
    fields = [sequence(k) for k in range(n)]
    windows = [
        (0, 64, 0, 64),
        (17, 81, 33, 97),
        (hc - 5, hc, wc - 64, wc),
        (100, 101, 0, wc),
        (0, hc, 200, 201),
        (3, 4, 5, 6),
        (0, hc, 0, wc),
    ]
    for k in (0, 7, 31, n - 1):
        whole = st._window_coords(g.inverses[i], out_pts, grid, fields[k])
        for y0, y1, x0, x1 in windows:
            window = (y0, y1, x0, x1)
            got = st._window_coords(
                g.inverses[i], st._window_points(window), grid, fields[k], window
            )
            at = (np.arange(y0, y1)[:, None] * wc + np.arange(x0, x1)[None, :]).ravel()
            assert np.array_equal(got, whole[:, at]), (k, window)
    # a canvas so small that the whole canvas' product rounds its last row otherwise (an odd
    # number of pixels, under a thousand): its windows come from the whole canvas
    small = st._CanvasGrid((31, 33), 8)
    rng = np.random.default_rng(7)
    field = rng.normal(0.0, 1.5, (*small.shape, 2))
    small_pts = st._window_points((0, 31, 0, 33))
    whole = st._window_coords(g.inverses[i], small_pts, small, field)
    for y0, y1, x0, x1 in ((30, 31, 0, 33), (0, 31, 32, 33), (29, 31, 30, 33), (4, 9, 3, 8)):
        window = (y0, y1, x0, x1)
        got = st._window_coords(g.inverses[i], st._window_points(window), small, field, window)
        at = (np.arange(y0, y1)[:, None] * 33 + np.arange(x0, x1)[None, :]).ravel()
        assert np.array_equal(got, whole[:, at]), window


def test_a_field_resumed_from_a_kept_slice_is_the_exports_own(exported):
    """Stepping on from a kept slice's inverse field gives the export's field of every later
    slice (the same steps on the same arrays: on any library)."""
    g = exported.geometry
    grid = g.grid()
    i = 1  # the middle section: both faces warped
    n = g.n_slices[i]
    sequence = st._SliceInverse(grid, 0.5 * g.fields[i - 1], -0.5 * g.fields[i], n)
    fields = [sequence(k) for k in range(n)]
    for j, k in ((0, 5), (16, 31), (32, n - 1), (n - 2, n - 1)):
        resumed = st._SliceInverse(grid, 0.5 * g.fields[i - 1], -0.5 * g.fields[i], n)
        resumed.resume(j, fields[j])
        for s in range(j + 1, k + 1):
            e = resumed(s)
        assert np.array_equal(e, fields[k]), (j, k)


def test_scipy_samples_nothing_beyond_the_input():
    """scipy's ``mode="constant"`` reads nothing beyond the input: a sample outside
    ``[0, n - 1]`` on any axis is the constant, one at the edge itself is the edge voxel (what
    the builder's source boxes rely on)."""
    a = np.arange(1.0, 13.0).reshape(3, 4)
    rows = [1.0] * 8
    cols = [-1e-9, -0.0, 0.0, 3.0, 3.0 + 1e-12, -0.5, 3.5, 1.25]
    got = map_coordinates(a, [rows, cols], order=1, mode="constant", cval=0.0)
    assert got.tolist() == [0.0, 5.0, 5.0, 8.0, 0.0, 0.0, 0.0, 6.25]


def test_two_threads_render_at_once(exported):
    g, stitched = exported.geometry, exported.stitched
    boxes = _boxes(g)
    one = StitchedView(g, volume_source(exported.sections))
    alone = {box: one.render(*box) for box in boxes}  # one thread, in order
    view = StitchedView(g, volume_source(exported.sections))
    got: dict = {}

    def work(name, order):
        for box in order:
            got[name, box] = view.render(*box)

    threads = [
        threading.Thread(target=work, args=(0, boxes)),
        threading.Thread(target=work, args=(1, boxes[::-1])),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == 2 * len(boxes)
    for (_, box), block in got.items():
        assert np.array_equal(block, alone[box]), box  # what one thread renders, to the bit
    with _like() as like:
        for (lo, hi), block in alone.items():
            like(block, _cut(stitched, lo, hi), (lo, hi))


# --------------------------------------------------------------------------- #
# The slices' fields it keeps
# --------------------------------------------------------------------------- #
def _count_inversions(monkeypatch) -> list:
    """Every slice any warm-started sequence computes from here on (its index)."""
    calls: list = []
    real = st._SliceInverse.__call__

    def counted(self, k):
        calls.append(k)
        return real(self, k)

    monkeypatch.setattr(st._SliceInverse, "__call__", counted)
    return calls


def _field_bytes(g) -> int:
    """One slice's inverse node field, in bytes (``float64``, two per node)."""
    ny, nx = g.grid().shape
    return ny * nx * 2 * 8


def test_a_second_crop_over_the_same_slices_inverts_no_slice_again(exported, monkeypatch):
    g, stitched = exported.geometry, exported.stitched
    calls = _count_inversions(monkeypatch)
    view = StitchedView(g, volume_source(exported.sections))
    lo, hi = (g.z0[1] - 21, 40, 50), (g.z0[2] + 13, 120, 150)  # across both seams
    first = view.render(lo, hi)
    assert calls, "no slice was inverted"
    done = len(calls)
    # a neighbouring crop over the same slices, the same crop again, one over fewer of them
    # from part-way up: every field is kept, none is computed again
    for box in (
        ((lo[0], 130, 20), (hi[0], 200, 90)),
        (lo, hi),
        ((lo[0] + 7, 0, 0), (hi[0] - 3, 10, 10)),
    ):
        block = view.render(*box)
        assert len(calls) == done, (box, calls[done:])
    assert np.array_equal(block, view.render((lo[0] + 7, 0, 0), (hi[0] - 3, 10, 10)))
    with _like() as like:
        like(first, _cut(stitched, lo, hi), (lo, hi))
    for i, fields in view._inverses.items():
        assert fields.held <= stitched_module.FIELD_CACHE_BYTES, i


def test_a_budget_too_small_for_one_slice_keeps_every_16th_as_before(exported, monkeypatch):
    g = exported.geometry
    box = ((0, 100, 90), (g.full_z, 140, 170))  # every slice of every section
    want = StitchedView(g, volume_source(exported.sections)).render(*box)
    monkeypatch.setattr(stitched_module, "FIELD_CACHE_BYTES", _field_bytes(g) - 1)
    calls = _count_inversions(monkeypatch)
    view = StitchedView(g, volume_source(exported.sections))
    assert np.array_equal(view.render(*box), want)  # the same bits, whatever it keeps
    for i, n in enumerate(g.n_slices):
        fields = view._inverses[i]
        assert sorted(fields.kept) == list(range(0, n, stitched_module.KEEP_EVERY)), i
    # so a second crop over the same slices goes back to the nearest kept slice, as before
    done = len(calls)
    assert np.array_equal(view.render(*box), want)
    assert len(calls) > done


def test_crops_over_more_slices_than_the_budget_holds_recompute_only_the_rest(
    exported, monkeypatch
):
    """A crop asks its slices in order. Over the budget, a section drops none the crop still
    asks for (dropping the least recently used would drop, each time, the very slices the
    next crop asks next): each later crop computes only the slices that do not fit."""
    g = exported.geometry
    monkeypatch.setattr(stitched_module, "FIELD_CACHE_BYTES", 40 * _field_bytes(g))
    calls = _count_inversions(monkeypatch)
    view = StitchedView(g, volume_source(exported.sections))
    i, n = 1, g.n_slices[1]
    assert n == 48
    box = ((g.z0[i], 20, 30), (g.z0[i] + n, 40, 60))  # every slice of the middle section
    counts = []
    for _ in range(3):
        done = len(calls)
        view.render(*box)
        counts.append(len(calls) - done)
    assert counts == [48, 8, 8]
    assert sorted(view._inverses[i].kept) == list(range(40))


def test_over_the_budget_it_drops_first_what_the_crop_does_not_ask_for(exported, monkeypatch):
    g = exported.geometry
    one = _field_bytes(g)
    monkeypatch.setattr(stitched_module, "FIELD_CACHE_BYTES", 5 * one)
    calls = _count_inversions(monkeypatch)
    view = StitchedView(g, volume_source(exported.sections))
    i, n = 1, g.n_slices[1]
    z0 = g.z0[i]
    view.render((z0, 20, 30), (z0 + n, 40, 60))  # the middle section, in order
    fields = view._inverses[i]
    # every 16th, and the first two others (room for five): the crop asked for all of them
    assert sorted(fields.kept) == [0, 1, 2, 16, 32] and fields.held == 5 * one
    # slices 40-42, from slice 32 on: the slices this crop does not ask for go first, the
    # least recently used first; once none is left, a new slice is not kept
    done = len(calls)
    view.render((z0 + 40, 20, 30), (z0 + 43, 40, 60))
    assert calls[done:] == list(range(33, 43))
    assert sorted(fields.kept) == [0, 16, 32, 40, 41] and fields.held == 5 * one
    # what it keeps, and the last slice computed, it serves: no slice computed again
    done = len(calls)
    view.render((z0 + 40, 0, 0), (z0 + 43, 5, 5))
    view.render((z0 + 32, 0, 0), (z0 + 33, 5, 5))
    assert len(calls) == done


# --------------------------------------------------------------------------- #
# What the source lacks
# --------------------------------------------------------------------------- #
def _masked(source, section: int, x_from: int):
    """``source`` lacking the voxels of section ``section`` from column ``x_from`` on."""

    def masked(i, lo, hi, lenient):
        data, cover = source(i, lo, hi, lenient)
        cols = np.arange(lo[2], hi[2]) >= x_from
        if i != section or not cols.any():
            return data, cover
        if not lenient:
            raise MissingBundleData("masked", SECTIONS[i])
        data = np.array(data)
        data[..., cols] = 0
        cover = np.ones(data.shape, bool) if cover is None else np.array(cover)
        cover[..., cols] = False
        return data, cover

    return masked


def _lacking(g, i: int, k: int, x_from: int) -> np.ndarray:
    """``[hc, wc]``: the canvas pixels of slice ``k`` of section ``i`` whose sample reads a
    voxel from column ``x_from`` on (a sample inside the section reads ``floor`` and
    ``floor + 1`` of each axis; one outside it reads nothing)."""
    grid = g.grid()
    out_pts = np.empty((g.hc * g.wc, 2), dtype=np.float32)
    out_pts[:, 0] = np.tile(np.arange(g.wc, dtype=np.float32), g.hc)
    out_pts[:, 1] = np.repeat(np.arange(g.hc, dtype=np.float32), g.wc)
    f = g.fields
    bottom = 0.5 * f[i - 1] if i > 0 and f[i - 1] is not None else None
    top = -0.5 * f[i] if i < len(f) and f[i] is not None else None
    sequence = st._SliceInverse(grid, bottom, top, g.n_slices[i])
    for s in range(k + 1):
        e = sequence(s)
    r, c = st._window_coords(g.inverses[i], out_pts, grid, e)
    h, w = g.section_hw[i]
    inside = (r >= 0) & (r <= h - 1) & (c >= 0) & (c <= w - 1)
    last_col = np.minimum(np.floor(c) + 1, w - 1)
    return (inside & (last_col >= x_from)).reshape(g.hc, g.wc)


HOLE_X = 128  # the holed bundle lacks the middle section's columns from here on


@pytest.fixture(scope="module")
def holed(exported, tmp_path_factory) -> Path:
    """A copy of the bundle without the middle section's full-resolution chunks from column
    :data:`HOLE_X` on (chunks 64 wide: from the third on)."""
    with Bundle(exported.bundle) as b:
        names = b._zf.namelist()
    pattern = re.compile(r"volumes/sec02/full/(\d+)\.(\d+)\.(\d+)")
    hole = {n for n in names if (m := pattern.fullmatch(n)) and int(m[3]) * 64 >= HOLE_X}
    assert hole and any(pattern.fullmatch(n) and n not in hole for n in names)
    return _rewrite(exported.bundle, tmp_path_factory.mktemp("holed") / "holed.zip", drop=hole)


def test_lenient_rendering_blacks_out_what_the_source_lacks(exported, holed):
    g, stitched = exported.geometry, exported.stitched
    view = StitchedView(g, _masked(volume_source(exported.sections), 1, HOLE_X))
    lo, hi = (40, 0, 0), (100, g.hc, g.wc)  # all three sections; the corners lie beyond them
    block, cover = view.render(lo, hi, lenient=True)
    want = _cut(stitched, lo, hi)
    assert block.shape == cover.shape == want.shape and cover.dtype == bool
    assert not block[~cover].any()
    z = np.arange(lo[0], hi[0])
    middle = (z >= g.z0[1]) & (z < g.z0[2])
    assert cover[~middle].all()  # the other sections lack nothing
    with _like() as like:
        like(block[cover], want[cover], "covered")
        # exactly the voxels sampled from the lacking columns are blacked out and marked (with
        # another library, a sample on a voxel's edge may fall on its other side); a voxel
        # beyond every section's frame lacks nothing
        for k in (0, 20, 47):
            marked, lacking = ~cover[g.z0[1] + k - lo[0]], _lacking(g, 1, k, HOLE_X)
            if like.exact:
                assert np.array_equal(marked, lacking), k
            else:
                assert np.count_nonzero(marked != lacking) <= like.BOUND * marked.size, k
    assert (~cover).any() and want[~cover].any()  # what was blacked out held an image
    assert want[cover & middle[:, None, None]].any()  # and the middle section's rest shows

    # from a bundle lacking the same columns: the same block, the same coverage
    with Bundle(holed) as b:
        got, got_cover = StitchedView(g, bundle_source(b)).render(lo, hi, lenient=True)
    assert np.array_equal(got_cover, cover) and np.array_equal(got, block)


def test_missing_source_data_raises(exported, holed, tmp_path):
    g, stitched = exported.geometry, exported.stitched
    lo, hi = (70, 0, 0), (71, g.hc, g.wc)
    with Bundle(holed) as b:
        view = StitchedView(g, bundle_source(b))
        with pytest.raises(MissingBundleData) as info:
            view.render(lo, hi)
        # a box whose samples read only what the bundle holds renders
        left = ((60, 20, 10), (80, 200, 90))
        with _like() as like:
            like(view.render(*left), _cut(stitched, *left), left)
    assert info.value.section == "sec02"
    message = str(info.value)
    assert message.startswith(
        "the box z 70-70, y 0-272, x 0-271 of the stitched volume is made from voxels of the "
        "section that are not in the bundle's full-resolution boxes, among z 22-22, y "
    ), message
    assert message.endswith(" (section sec02)"), message
    among = re.search(r"among z 22-22, y (\d+)-(\d+), x (\d+)-(\d+)", message)
    assert among and int(among[4]) >= HOLE_X  # it names voxels of the hole
    # the same from a source that lacks the same voxels
    masked = StitchedView(g, _masked(volume_source(exported.sections), 1, HOLE_X))
    with pytest.raises(MissingBundleData, match=r"not in the source, among .* \(section sec02\)"):
        masked.render(lo, hi)

    # a bundle without any full-resolution box (made at --downscale 2, say)
    with Bundle(exported.bundle) as b:
        full = [n for n in b._zf.namelist() if re.fullmatch(r"volumes/sec\d\d/full/.*", n)]

    def without_full(m):
        m["arrays"] = [a for a in m["arrays"] if not a["name"].endswith("/full")]
        m["entries"] = [e for e in m["entries"] if e not in full]

    bare = _rewrite(exported.bundle, tmp_path / "bare.zip", drop=set(full), manifest=without_full)
    with Bundle(bare) as b:
        view = StitchedView(g, bundle_source(b))
        with pytest.raises(MissingBundleData, match="full-resolution") as info:
            view.render(lo, hi)
        assert info.value.section == "sec02"
        block, cover = view.render(lo, hi, lenient=True)
        assert not block.any() and cover.any() and not cover.all()  # only beyond the frame
        # a box of the stitched volume beyond every section's frame needs nothing
        assert not view.render((0, 0, 0), (1, 2, 2)).any()

    # full-resolution boxes do not serve a volume made of decimated sections
    coarse = replace(g, downscale=2)
    with Bundle(exported.bundle) as b:
        view = StitchedView(coarse, bundle_source(b))
        with pytest.raises(MissingBundleData, match="at downscale 1: they do not serve a stitched"):
            view.render(lo, hi)
        block, cover = view.render(lo, hi, lenient=True)
        assert not block.any() and cover.any() and not cover.all()  # only beyond the frame

    # a box outside the stitched volume is refused
    view = StitchedView(g, volume_source(exported.sections))
    with pytest.raises(ValueError, match="inside the stitched volume"):
        view.render((0, 0, 0), (1, g.hc + 1, 1))


# --------------------------------------------------------------------------- #
# Through a replay
# --------------------------------------------------------------------------- #
@pytest.fixture
def small_case(tmp_path_factory) -> SimpleNamespace:
    """The session's run of the 256 px demo stack with sharing, by ``run_stitch`` on the
    processor (``tests/share_helpers.py``): its input and output folders (read only) and a
    copy of its bundle."""
    case = session_small_case(tmp_path_factory)
    bundle = small_bundle_copy(tmp_path_factory)
    return SimpleNamespace(folder=case.folder, out=case.out, bundle=bundle)


def _spy(monkeypatch) -> list:
    """Every box any builder renders from here on: ``(lo, hi, block)``."""
    rendered: list = []
    real = StitchedView.render

    def render(self, lo, hi, lenient=False):
        got = real(self, lo, hi, lenient)
        box = (tuple(int(v) for v in lo), tuple(int(v) for v in hi))
        rendered.append((*box, np.array(got)))
        return got

    monkeypatch.setattr(StitchedView, "render", render)
    return rendered


def test_a_replay_rebuilds_a_density_block_the_bundle_lacks(tmp_path, small_case, monkeypatch):
    with Bundle(small_case.bundle) as b:
        block = b.manifest["density_blocks"][0]
        kept = np.load(io.BytesIO(b.read_bytes(block["name"])), allow_pickle=False)
    lo = tuple(block["lo"])
    hi = tuple(a + n for a, n in zip(lo, block["shape"], strict=True))

    def without(m):
        m["density_blocks"] = [d for d in m["density_blocks"] if d["name"] != block["name"]]
        m["entries"].remove(block["name"])

    lacking = _rewrite(
        small_case.bundle, tmp_path / "lacking.zip", drop={block["name"]}, manifest=without
    )
    rendered = _spy(monkeypatch)
    result = replay(lacking, tmp_path / "out", log=_quiet)
    assert rendered and {(a, b) for a, b, _ in rendered} == {(lo, hi)}
    with _like() as like:
        for _, _, got in rendered:
            like(got, kept, (lo, hi))
    if like.exact:
        assert result["comparison"].same, result["comparison"].lines
    else:  # a voxel a grey level off may move a density a hair: the joins must not move
        out = Path(result["check"]).parent
        record = "stitch_record.json"
        assert _joins_per_cut(out / record) == _joins_per_cut(small_case.out / record)


def test_a_replay_placing_a_section_elsewhere_rebuilds_each_block_as_its_export_writes_it(
    tmp_path, small_case, monkeypatch
):
    # the second section a fifth of a pixel further along x: the bundle's blocks do not apply
    _shift_second_section(monkeypatch, 5.0)
    moved = run_case(small_case.folder, tmp_path / "moved")  # writes the volume so placed
    rendered = _spy(monkeypatch)
    result = replay(small_case.bundle, tmp_path / "out", log=_quiet)
    assert rendered, "no block was rebuilt"
    stitched = np.asarray(LazyMrcVolume(str(moved.out / "stitched_volume.mrc")))
    with _like() as like:
        for lo, hi, got in rendered:
            like(got, _cut(stitched, lo, hi), (lo, hi))
    # so the replay gives what the run with the section so placed gave: to the byte with the
    # library the builder was measured on, else the same joins in every cut
    out = Path(result["check"]).parent
    if like.exact:
        for name in ("stitched_spatialGraph.am", "stitch_record.json"):
            assert (out / name).read_bytes() == (moved.out / name).read_bytes(), name
    else:
        record = "stitch_record.json"
        assert _joins_per_cut(out / record) == _joins_per_cut(moved.out / record)


def test_a_replay_the_bundles_blocks_serve_never_makes_the_builders_source(
    exported, tmp_path, small_case, monkeypatch
):
    """The builder's source is made on its first render: a replay whose density blocks the
    bundle serves whole reads nothing of its full-resolution boxes, so it cannot fail on
    them."""
    import pandorica.share.stitched as stitched_module

    def refuse(bundle):
        raise AssertionError("the builder's source was made")

    monkeypatch.setattr(stitched_module, "bundle_source", refuse)
    rendered = _spy(monkeypatch)
    result = replay(small_case.bundle, tmp_path / "out", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    assert rendered == []

    # a view given a way to make its source makes it once, on its first render
    made = []

    def make():
        made.append(1)
        return volume_source(exported.sections)

    view = StitchedView(exported.geometry, make_source=make)
    assert made == []
    view.render((60, 20, 10), (61, 30, 20))
    view.render((70, 20, 10), (71, 30, 20))
    assert made == [1]
    with pytest.raises(ValueError, match="a source, or a way to make one"):
        StitchedView(exported.geometry)


# --------------------------------------------------------------------------- #
# With another linear-algebra library
# --------------------------------------------------------------------------- #
def test_with_another_linear_algebra_library_the_tests_check_the_documented_bound(
    exported, monkeypatch
):
    """Where the builder's exactness was not measured, the coordinate test is skipped naming
    the library, and a voxel may differ by one grey level in at most 0.1 % of the voxels."""
    here = sys.modules[__name__]
    monkeypatch.setattr(here, "_library", lambda: "openblas")
    with pytest.raises(pytest.skip.Exception, match="library here is openblas"):
        test_a_window_samples_where_the_whole_canvas_samples(exported)

    want = np.full((10, 100, 100), 7, np.uint8)
    near = want.copy()
    near[0, 0, :50] += 1  # 50 of 100 000 voxels a grey level up: 0.05 %
    with _like() as like:
        assert not like.exact
        like(near, want)
    far = want.copy()
    far[3, 4, 5] -= 2  # one voxel two grey levels down
    with pytest.raises(AssertionError, match="openblas"), _like() as like:
        like(far, want)
    many = want.copy()
    many[0, :2] += 1  # 200 voxels: 0.2 %
    with pytest.raises(AssertionError, match="200 of 100000 voxels differ"), _like() as like:
        like(many, want)

    # with the library the builder was measured on, the same grey level fails
    monkeypatch.setattr(here, "_library", lambda: MEASURED_ON)
    with pytest.raises(AssertionError), _like() as like:
        like(near, want)


@pytest.mark.skipif(
    _library() != MEASURED_ON,
    reason=f"numpy's linear-algebra library here is not {MEASURED_ON}: the replay tests above "
    "already ran their tolerant branch",
)
def test_with_another_linear_algebra_library_a_replay_is_checked_by_its_joins(
    tmp_path, small_case, monkeypatch
):
    """The replays through the builder, run here in their exact branch, run their tolerant
    branch too: a replay is checked by its joins in each cut. Only where the library is the
    one the builder was measured on: elsewhere the tests ran that branch themselves."""
    here = sys.modules[__name__]
    monkeypatch.setattr(here, "_library", lambda: "openblas")
    checked: list = []
    real = here._joins_per_cut
    monkeypatch.setattr(here, "_joins_per_cut", lambda p: checked.append(p) or real(p))
    lacks = test_a_replay_rebuilds_a_density_block_the_bundle_lacks
    moved = test_a_replay_placing_a_section_elsewhere_rebuilds_each_block_as_its_export_writes_it
    for test, folder in ((lacks, "lacks"), (moved, "moved")):  # in this order: moved shifts
        (tmp_path / folder).mkdir()
        test(tmp_path / folder, small_case, monkeypatch)
    assert len(checked) == 4
