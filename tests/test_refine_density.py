# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Tests for the density method of the clean-up: templates, scores, re-centring (1.14.0)."""

import functools
import json
import re
from pathlib import Path

import numpy as np
import pytest

from pandorica.share.errors import MissingBundleData
from pandorica.stitch.refine import density as dn
from pandorica.stitch.refine.settings import RefineSettings
from tests.cut_maker import make_result
from tests.density_helpers import VOXEL_A, ArrayVolume, line, tube_volume

S = RefineSettings()
# One tube along X in a 64 x 96 x 128 volume of 25 Å voxels (room for a line 600 Å off it).
Y0, Z0 = 32 * VOXEL_A, 32 * VOXEL_A
A, B = (200.0, Y0, Z0), (3000.0, Y0, Z0)


@pytest.fixture(scope="module")
def probe():
    vol = ArrayVolume(tube_volume(shape=(64, 96, 128), tubes=[(A, B)]))
    return dn.Probe(vol, origin_xyz=(0.0, 0.0, 0.0), voxel_A=VOXEL_A, s=S)


@pytest.fixture(scope="module")
def templates(probe):
    return dn.build_templates(probe, [line((300.0, Y0, Z0), (2900.0, Y0, Z0))], S)


def test_frame_is_orthonormal_with_v_upwards():
    for d in ([1, 0, 0], [0.3, -0.4, 0.2], [0, 0, 1], [0.01, 0, -1]):
        dd, u, v = dn.frame(np.asarray(d, float))
        m = np.stack([dd, u, v])
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-9)
        assert v[2] >= 0.0


def test_templates_come_from_the_traced_runs(templates):
    assert templates.counts["flat"] >= S.density_min_windows
    assert templates.counts["steep"] == 0  # the one run is flat: steep borrows flat's
    t = templates.flat
    c = t.shape[0] // 2
    wall = round(112.0 / VOXEL_A)
    assert t[c, c] > t[c + wall, c]  # lumen lighter than the wall
    assert t[0, 0] > t[c + wall, c]  # background lighter than the wall
    assert np.array_equal(templates.steep, templates.flat)


def test_no_templates_without_long_traced_runs(probe):
    assert dn.build_templates(probe, [line((300.0, Y0, Z0), (900.0, Y0, Z0))], S) is None


def test_a_step_along_the_tube_scores_high(probe, templates):
    r = dn.score_step(probe, templates, np.array([600.0, Y0, Z0]), np.array([2600.0, Y0, Z0]), S)
    assert r.straight >= 0.5
    assert r.recentred >= r.straight
    assert r.slabs == 20


def test_a_step_off_any_tube_scores_low(probe, templates):
    off = np.array([0.0, 600.0, 0.0])
    p0, p1 = np.array([600.0, Y0, Z0]) + off, np.array([2600.0, Y0, Z0]) + off
    r = dn.score_step(probe, templates, p0, p1, S)
    assert r.recentred < S.gap_density_min


def test_recentring_brings_a_step_onto_the_tube(probe, templates):
    off = np.array([0.0, 60.0, 0.0])
    p0, p1 = np.array([600.0, Y0, Z0]) + off, np.array([2600.0, Y0, Z0]) + off
    r = dn.score_step(probe, templates, p0, p1, S)
    dist = np.hypot(r.points[:, 1] - Y0, r.points[:, 2] - Z0)
    assert np.median(dist) <= VOXEL_A
    assert r.recentred > r.straight
    # path order: from p0 to p1
    assert np.all(np.diff(r.points[:, 0]) > 0)


def test_shifts_keep_the_search_and_jump_limits(probe, templates):
    off = np.array([0.0, 90.0, -60.0])
    p0, p1 = np.array([600.0, Y0, Z0]) + off, np.array([2600.0, Y0, Z0]) + off
    r = dn.score_step(probe, templates, p0, p1, S)
    reach = probe.search_vox * VOXEL_A
    assert np.all(np.abs(r.offsets_A) <= reach + 1e-9)
    steps = np.abs(np.diff(r.offsets_A, axis=0)) / VOXEL_A
    assert np.all(steps <= S.density_max_jump_vox + 1e-9)
    # The path starts and ends on the traced ends: half a slab step from them, the first
    # and last slabs are off the step by at most half the jump limit.
    end = np.ceil(S.density_max_jump_vox / 2) * VOXEL_A
    assert np.all(np.abs(r.offsets_A[[0, -1]]) <= end + 1e-9)


@pytest.mark.parametrize("voxel_A, search", [(25.7, 4), (23.2, 4), (46.4, 2), (92.8, 1)])
def test_the_search_reach_is_the_search_distance_in_voxels(voxel_A, search):
    p = dn.Probe(ArrayVolume(np.zeros((4, 4, 4))), (0.0, 0.0, 0.0), voxel_A, S)
    assert p.search_vox == search
    assert p.template_vox == round(S.density_template_half_A / voxel_A)
    assert p.half_A == pytest.approx((p.template_vox + search) * voxel_A)


def test_a_step_outside_the_volume_is_not_measured(probe, templates):
    p0, p1 = np.array([-5000.0, -5000.0, Z0]), np.array([-3000.0, -5000.0, Z0])
    assert dn.score_step(probe, templates, p0, p1, S) is None


def test_the_same_input_gives_the_same_output(probe, templates):
    # The fixture's templates are the first build from this run, the second is built here.
    run = [line((300.0, Y0, Z0), (2900.0, Y0, Z0))]
    t1, t2 = templates, dn.build_templates(probe, run, S)
    assert np.array_equal(t1.flat, t2.flat)
    p0, p1 = np.array([600.0, Y0 + 40, Z0]), np.array([2600.0, Y0 + 40, Z0])
    r1, r2 = dn.score_step(probe, t1, p0, p1, S), dn.score_step(probe, t2, p0, p1, S)
    assert np.array_equal(r1.points, r2.points) and r1.recentred == r2.recentred


# --------------------------------------------------------------------------- #
# The density step of the end steps, on a stack of sections 1200 Å deep
# --------------------------------------------------------------------------- #
from pandorica.stitch.refine import end as en  # noqa: E402
from tests.density_helpers import column  # noqa: E402
from tests.test_refine_end import _refine_merged  # noqa: E402

T = 1200.0  # section depth
XA, XB, YC = 500.0, 1500.0, 500.0  # microtubule A (joined across gaps) and B (traced)


def _stack_volume(n_sec, a_in_gap_x=None):
    """A volume of ``n_sec`` sections: B runs through all of them at ``XB``; A runs through
    the even sections at ``XA`` and, when ``a_in_gap_x`` is given, through the odd ones at
    that x (untraced there)."""
    return ArrayVolume(_stack_data(n_sec, a_in_gap_x))


@functools.cache
def _stack_data(n_sec, a_in_gap_x):
    """The data of :func:`_stack_volume`, built once per arguments and read-only: the tests
    share it (the volume's crops are copies)."""
    nz = int(n_sec * T / VOXEL_A) + 4
    tubes = [((XB, YC, 0.0), (XB, YC, n_sec * T))]
    for k in range(n_sec):
        if k % 2 == 0:
            tubes.append(((XA, YC, k * T), (XA, YC, (k + 1) * T)))
        elif a_in_gap_x is not None:
            tubes.append(((a_in_gap_x, YC, k * T), (a_in_gap_x, YC, (k + 1) * T)))
    data = tube_volume(shape=(nz, 40, 80), tubes=tubes)
    data.flags.writeable = False
    return data


def _stack_rows(n_sec):
    """Merged rows: A's pieces in the even sections as separate chains (ids 0, 1, ...), B as
    one chain with a piece in every section (the last id)."""
    blocks, sec, piece = [], [], []
    evens = list(range(0, n_sec, 2))
    for cid, k in enumerate(evens):
        p = column(XA, YC, k * T, (k + 1) * T)
        blocks.append(np.column_stack([np.full(len(p), cid), p]))
        sec += [k] * len(p)
        piece += [0] * len(p)
    b = len(evens)
    for k in range(n_sec):
        p = column(XB, YC, k * T, (k + 1) * T)[1:]
        blocks.append(np.column_stack([np.full(len(p), b), p]))
        sec += [k] * len(p)
        piece += [1] * len(p)
    merged = np.vstack(blocks)
    n = len(merged)
    rows = en.RowInfo(
        section=np.asarray(sec), piece=np.asarray(piece), row=np.arange(n), flags=np.zeros(n, int)
    )
    faces = {k: (k * T, (k + 1) * T) for k in range(n_sec)}
    return merged, rows, faces, [True] * (n_sec - 1)


def _run(n_sec, volume, density=True):
    merged, rows, faces, sure_cuts = _stack_rows(n_sec)
    probe = dn.Probe(volume, (0.0, 0.0, 0.0), VOXEL_A, S) if density else None
    return _refine_merged(merged, rows, faces, sure_cuts, S, 1e9, density=probe)


@pytest.fixture(scope="module")
def bent():
    """A is traced in sections 0 and 2 and runs 60 Å aside through the untraced section 1."""
    return _run(3, _stack_volume(3, a_in_gap_x=XA + 60.0))


def test_a_gap_join_on_visible_density_is_drawn_along_it(bent):
    out, info, report, _ = bent
    assert report.gap_joins == [[0, 0, 1, 2, 0, 0]]
    a = out[:, 0] == 0
    sec, flags, piece = info.section[a], info.flags[a], info.piece[a]
    path = (flags & en.FLAG_GAP_PATH) != 0
    assert path.sum() == 12  # one row per 100 Å slab of the 1200 Å step
    at = np.flatnonzero(path)
    joined = np.flatnonzero(flags & en.FLAG_GAP_JOIN)
    assert joined.tolist() == [at[0] - 1, at[-1] + 1]  # between the two joined rows
    assert np.all(np.diff(at) == 1)
    assert set(sec[path].tolist()) == {1} and set(piece[path].tolist()) == {-1}
    assert set(info.row[a][path].tolist()) == {-1}
    z = out[a, 3]
    assert np.all(np.diff(z) > 0)  # one run up through the stack
    assert abs(np.median(out[a, 1][path]) - (XA + 60.0)) <= VOXEL_A
    g = report.gap_density
    assert len(g) == 1 and g[0]["join"] == [0, 0, 1, 2, 0, 0]
    assert g[0]["moved"] and not g[0]["weak"] and g[0]["slabs"] == 12
    assert 0 <= g[0]["edge_slabs"] <= 12
    assert g[0]["recentred"] >= S.gap_density_min
    assert g[0]["median_shift_A"] == pytest.approx(60.0, abs=VOXEL_A)
    assert report.density["templates"]["steep"] >= S.density_min_windows
    assert report.density["voxel_A"] == VOXEL_A


@pytest.fixture(scope="module")
def weak():
    """A is traced in sections 0 and 2 and has no density in section 1."""
    return _run(3, _stack_volume(3, a_in_gap_x=None))


def test_a_gap_join_with_no_visible_density_stays_straight_and_is_flagged(weak):
    out, info, report, _ = weak
    a = out[:, 0] == 0
    flags = info.flags[a]
    assert not np.any(flags & en.FLAG_GAP_PATH)
    weak = np.flatnonzero(flags & en.FLAG_GAP_WEAK)
    assert weak.tolist() == np.flatnonzero(flags & en.FLAG_GAP_JOIN).tolist()
    assert len(weak) == 2
    g = report.gap_density[0]
    assert g["weak"] and not g["moved"] and g["recentred"] < S.gap_density_min


def test_without_a_volume_the_end_steps_are_as_before():
    merged, rows, faces, sure_cuts = _stack_rows(3)
    out, _, report, _ = _refine_merged(merged, rows, faces, sure_cuts, S, 1e9)
    assert report.gap_joins == [[0, 0, 1, 2, 0, 0]]
    assert len(out) == len(merged) and report.gap_density == []
    assert report.density == {"skipped": "no volume"}
    _, _, report2, _ = _refine_merged(
        merged, rows, faces, sure_cuts, S, 1e9, density_skipped="no volume written"
    )
    assert report2.density == {"skipped": "no volume written"}


def test_traced_rows_are_the_same_with_and_without_the_density_step():
    # The density step runs after smoothing: only the inserted rows are new.
    merged, rows, faces, sure_cuts = _stack_rows(3)
    merged = merged.copy()
    merged[::7, 1] += 40.0  # jerks for the smoothing to take out
    probe = dn.Probe(_stack_volume(3, a_in_gap_x=XA + 60.0), (0.0, 0.0, 0.0), VOXEL_A, S)
    out0, info0, rep0, _ = _refine_merged(merged, rows, faces, sure_cuts, S, None)
    out1, info1, rep1, _ = _refine_merged(merged, rows, faces, sure_cuts, S, None, density=probe)
    assert rep0.smoothed_points > 0 and rep1.smoothed_points == rep0.smoothed_points
    traced = (info1.flags & en.FLAG_GAP_PATH) == 0
    assert np.array_equal(out1[traced], out0)
    assert np.array_equal(info1.flags[traced] & ~en.FLAG_GAP_WEAK, info0.flags)


def test_a_join_whose_sections_were_not_all_imaged_is_not_measured():
    probe = dn.Probe(_stack_volume(3, a_in_gap_x=XA), (0.0, 0.0, 0.0), VOXEL_A, S, sections={0, 2})
    merged, rows, faces, sure_cuts = _stack_rows(3)
    _, info, report, _ = _refine_merged(merged, rows, faces, sure_cuts, S, 1e9, density=probe)
    assert report.gap_density == [{"join": [0, 0, 1, 2, 0, 0], "measured": False}]
    assert not np.any(info.flags & (en.FLAG_GAP_PATH | en.FLAG_GAP_WEAK))


def test_a_step_outside_the_volume_is_left_as_it_is():
    # The volume holds only the first section: the step lies past its top face.
    vol = _stack_volume(3, a_in_gap_x=XA)
    vol = ArrayVolume(vol.data[: int(T / VOXEL_A)])
    _, info, report, _ = _run(3, vol)
    assert report.gap_density == [{"join": [0, 0, 1, 2, 0, 0], "measured": False}]
    assert not np.any(info.flags & (en.FLAG_GAP_PATH | en.FLAG_GAP_WEAK))


class _Failing(ArrayVolume):
    """A volume whose ``at``-th read raises ``error``; ``reads`` counts them."""

    def __init__(self, data, error=None, at=None):
        super().__init__(data)
        self.error, self.at, self.reads = error, at, 0

    def crop(self, lo_zyx, hi_zyx):
        self.reads += 1
        if self.error is not None and self.reads == self.at:
            raise self.error
        return super().crop(lo_zyx, hi_zyx)


def test_a_block_a_case_bundle_lacks_is_not_measured_and_a_read_error_raises():
    # The templates' blocks are read first, the join's last. A replay's volume is the bundle's:
    # it holds what the bundle's own run read, and that run may have made other joins.
    data = _stack_volume(3, a_in_gap_x=XA + 60.0).data
    whole = _Failing(data)
    _run(3, whole)
    last = whole.reads
    assert last > 2 * S.density_min_windows

    lacks = MissingBundleData("the bundle lacks the block")
    _, info, report, _ = _run(3, _Failing(data, lacks, at=last))
    assert report.gap_density == [{"join": [0, 0, 1, 2, 0, 0], "measured": False}]
    assert report.density["templates"]["steep"] >= S.density_min_windows
    assert not np.any(info.flags & (en.FLAG_GAP_PATH | en.FLAG_GAP_WEAK))

    _, info, report, _ = _run(3, _Failing(data, lacks, at=3))
    assert report.density == {"skipped": "the case bundle lacks blocks the templates need"}
    assert report.gap_joins == [[0, 0, 1, 2, 0, 0]] and report.gap_density == []
    assert not np.any(info.flags & (en.FLAG_GAP_PATH | en.FLAG_GAP_WEAK))

    # a real volume that cannot be read stops the run, wherever it happens
    for at in (3, last):
        for error in (OSError("the drive went away"), IndexError("out of the file")):
            with pytest.raises(type(error), match=str(error)):
                _run(3, _Failing(data, error, at=at))


def test_two_gap_joins_on_one_chain_are_both_drawn():
    out, info, report, _ = _run(5, _stack_volume(5, a_in_gap_x=XA + 40.0))
    assert len(report.gap_joins) == 2
    a = out[:, 0] == 0
    path = (info.flags[a] & en.FLAG_GAP_PATH) != 0
    assert sorted(set(info.section[a][path].tolist())) == [1, 3]
    assert np.all(np.diff(out[a, 3]) > 0)
    point, edge = en.refine_fields(out, info)
    first = np.r_[True, out[1:, 0] != out[:-1, 0]]
    chain_of_a = int(np.cumsum(first)[np.flatnonzero(a)[0]] - 1)
    assert edge["GapJoins"][chain_of_a] == 2 and edge["WeakGapJoins"][chain_of_a] == 0
    rj = point["RefineJoin"][a]
    assert int((rj == 4).sum()) == int(path.sum()) and int((rj == 2).sum()) == 4
    assert set(point["PieceId"][a][path].tolist()) == {-1}


def test_fields_of_a_weak_join(weak):
    out, info, _, _ = weak
    point, edge = en.refine_fields(out, info)
    assert int((point["RefineJoin"] == 3).sum()) == 2
    assert not np.any(point["RefineJoin"] == 4)
    assert edge["GapJoins"].tolist() == [1, 0] and edge["WeakGapJoins"].tolist() == [1, 0]


def test_rows_go_in_between_in_the_chain_s_own_order():
    # A chain that runs down the stack: its joined rows come high first. The inserted rows
    # follow the chain's order, so they run down too.
    probe = dn.Probe(_stack_volume(3, a_in_gap_x=XA + 60.0), (0.0, 0.0, 0.0), VOXEL_A, S)
    hi = column(XA, YC, 2 * T, 3 * T)[::-1]
    lo = column(XA, YC, 0.0, T)[::-1]
    b = column(XB, YC, 0.0, 3 * T)
    xyz = np.vstack([hi, lo, b])
    n_hi, n_lo = len(hi), len(lo)
    rows = en.RowInfo(
        section=np.r_[np.full(n_hi, 2), np.zeros(n_lo), (b[:, 2] // T).clip(0, 2)].astype(int),
        piece=np.r_[np.zeros(n_hi + n_lo), np.ones(len(b))].astype(int),
        row=np.arange(len(xyz)),
        flags=np.zeros(len(xyz), dtype=int),
    )
    ids = np.r_[np.zeros(n_hi + n_lo), np.ones(len(b))].astype(int)
    chains = en._Chains(xyz, rows, ids)
    ia, ib = n_hi, n_hi - 1  # the low piece's top row and the high piece's bottom row
    rows.flags[[ia, ib]] |= en.FLAG_GAP_JOIN
    report = en.EndReport(gap_joins=[[0, 0, 1, 2, 0, 0]])
    en._density_at_gap_joins(chains, [(report.gap_joins[0], ia, ib)], probe, S, report)
    z = chains.xyz[chains.of[0], 2]
    assert np.all(np.diff(z) < 0)
    assert int((chains.rows.flags[chains.of[0]] & en.FLAG_GAP_PATH != 0).sum()) == 12


# --------------------------------------------------------------------------- #
# The export: the stitched volume it writes is the one measured
# --------------------------------------------------------------------------- #
# Eight microtubules traced in every section and joined at every cut, by piece id, B first: with
# fewer sure joins no chain is joined across a missing section.
THROUGH = {1: XB, **{pid: 1300.0 + 400.0 * pid for pid in range(2, 9)}}
SURE = [(pid, 1, pid, 0) for pid in THROUGH]
YX = (40, 190)  # the sections' rows and columns


def _traced(top, with_a):
    """A section's rows: the pieces of :data:`THROUGH` and, ``with_a``, A as piece 0."""
    at = {0: XA, **THROUGH} if with_a else THROUGH
    tracks = {pid: column(x, YC, 0.0, top) for pid, x in at.items()}
    return np.vstack([np.column_stack([np.full(len(p), i), p]) for i, p in tracks.items()])


def _volume_stack(tmp_path, monkeypatch):
    """Three sections 1200 Å deep with in-memory volumes: B and seven more traced in each and
    joined at both cuts; A traced in sections 0 and 2 and imaged, untraced, 60 Å aside in
    section 1."""
    from pandorica.stitch.dataset import Dataset, Section

    monkeypatch.setattr(Section, "drop_volume", lambda self: None)
    nz = int(T / VOXEL_A)
    top = (nz - 1) * VOXEL_A
    sections = []
    for k in range(3):
        xa = XA if k != 1 else XA + 60.0
        tubes = [((x, YC, -100.0), (x, YC, T + 100.0)) for x in (xa, *THROUGH.values())]
        vol = tube_volume(shape=(nz, *YX), tubes=tubes, seed=k)
        s = Section(
            name=f"s{k}",
            index=k,
            image_path="mem",
            coord_path=None,
            coords=_traced(top, with_a=k != 1),
            pixel_size=VOXEL_A,
        )
        s._volume = vol
        sections.append(s)
    return Dataset(folder=str(tmp_path), sections=sections)


def _export_stack(tmp_path, monkeypatch, **kw):
    from pandorica.stitch import score as sc
    from pandorica.stitch.stitch import export_stitched
    from pandorica.stitch.transform.solver import make_pose

    ds = _volume_stack(tmp_path, monkeypatch)
    out = tmp_path / "out"
    written = export_stitched(
        ds,
        [make_pose(0.0, 0.0, 0.0, 1.0)] * 3,
        str(out),
        cuts=[make_result(SURE)] * 2,
        refine=S,
        **kw,
    )
    return written, sc.load_record(str(out))["refine"]["end"]


def _progress_into(ticks):
    """A progress callback that keeps each message with its fraction (to two places)."""

    def progress(message, fraction):
        ticks.append((message, round(fraction, 2)))

    return progress


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The export of :func:`_volume_stack` with its volume, written once: what it returns, its
    record's end steps, every volume file it opened and its progress. The tests only read it."""
    ticks = []
    with pytest.MonkeyPatch.context() as mp:
        opened = _watch_opened(mp)
        written, end = _export_stack(
            tmp_path_factory.mktemp("export"), mp, write_volume=True, progress=_progress_into(ticks)
        )
    return written, end, opened, ticks


def test_the_export_draws_a_gap_join_along_the_volume_it_wrote(exported):
    from pandorica.io.amira import read_spatial_graph

    written, end, _, _ = exported
    assert end["gap_joins"] == [[0, 0, 1, 2, 0, 0]]
    assert end["density"]["volume"] == "stitched_volume.am"
    assert end["density"]["voxel_A"] == pytest.approx(VOXEL_A)
    assert end["density"]["templates"]["steep"] >= S.density_min_windows
    (g,) = end["gap_density"]
    assert g["moved"] and not g["weak"] and g["median_shift_A"] == pytest.approx(60, abs=VOXEL_A)
    graph = read_spatial_graph(written["graph"])
    rj = graph.point_int_fields["RefineJoin"]
    assert int((rj == 4).sum()) == g["slabs"] and int((rj == 2).sum()) == 2
    assert set(graph.point_int_fields["PieceId"][rj == 4].tolist()) == {-1}
    assert set(graph.point_int_fields["SectionIdx"][rj == 4].tolist()) == {1}
    assert graph.edge_int_fields["GapJoins"].tolist().count(1) == 1
    log = Path(written["log"]).read_text()
    assert "refine density: gap joins 1 drawn along the microtubule" in log
    assert "0 with no microtubule seen (RefineJoin 3), 0 not measured" in log
    assert re.search(r"voxel 25\.0 Å, in \d+\.\d s", log)
    assert "seconds" not in json.dumps(end)  # the record stays the same from run to run


def test_without_a_written_volume_the_density_step_is_skipped(tmp_path, monkeypatch):
    ticks = []
    written, end = _export_stack(
        tmp_path, monkeypatch, write_volume=False, progress=_progress_into(ticks)
    )
    assert end["density"] == {"skipped": "no volume written"}
    assert end["gap_density"] == []
    assert "refine density: skipped (no volume written)" in Path(written["log"]).read_text()
    # With no volume to warp, the progress goes from the merge straight to the graph.
    assert ticks == [("merging microtubules", 0.0), ("writing the graph", 0.95), ("done", 1.0)]


def test_a_decimated_volume_is_not_measured(tmp_path, monkeypatch):
    _, end = _export_stack(tmp_path, monkeypatch, write_volume=True, downscale=2)
    assert end["density"] == {"skipped": "downscale 2: measured at full resolution only"}


def test_template_runs_leave_out_rows_the_density_step_added():
    # A chain whose first run is traced and whose second run was added (piece -1).
    xyz = np.vstack([column(XA, YC, 0.0, T), column(XA, YC, T, 2 * T)[1:]])
    n1 = len(column(XA, YC, 0.0, T))
    rows = en.RowInfo(
        section=np.r_[np.zeros(n1), np.ones(len(xyz) - n1)].astype(int),
        piece=np.r_[np.zeros(n1), np.full(len(xyz) - n1, -1)].astype(int),
        row=np.arange(len(xyz)),
        flags=np.zeros(len(xyz), dtype=int),
    )
    runs = en._traced_runs(en._Chains(xyz, rows, np.zeros(len(xyz), dtype=int)))
    assert len(runs) == 1 and len(runs[0]) == n1
    # ... and the other way round: an added run first, then traced rows (the traced row left
    # alone in section 0 is no run).
    rows2 = en.RowInfo(rows.section, rows.piece[::-1].copy(), rows.row, rows.flags)
    runs2 = en._traced_runs(en._Chains(xyz, rows2, np.zeros(len(xyz), dtype=int)))
    assert len(runs2) == 1 and np.array_equal(runs2[0], xyz[n1:])


class _CountingVolume(ArrayVolume):
    """An :class:`ArrayVolume` that keeps the boxes it was asked to crop."""

    def __init__(self, data):
        super().__init__(data)
        self.boxes = []

    def crop(self, lo_zyx, hi_zyx):
        self.boxes.append((np.asarray(lo_zyx).copy(), np.asarray(hi_zyx).copy()))
        return super().crop(lo_zyx, hi_zyx)


class _WholeVolume(ArrayVolume):
    """An :class:`ArrayVolume` that returns all of itself for any crop: nothing is cut off."""

    def crop(self, lo_zyx, hi_zyx):
        return self.data.copy(), np.zeros(3, dtype=np.int64)


def test_cropping_does_not_change_a_steep_diagonal_template():
    # A steep run heading diagonally (|d_z| 0.975): the square cross-section's corners reach
    # about 1.4 times its half width along X and Y. Inside the data no sample may be lost.
    d = np.array([0.1573, 0.1573, 0.975])
    a = np.array([700.0, 700.0, 450.0])
    run = line(a, a + 1600.0 * d / np.linalg.norm(d))
    data = tube_volume(shape=(100, 64, 64), tubes=[(a, a + 1600.0 * d)])
    got = [
        dn.build_templates(dn.Probe(cls(data), (0.0, 0.0, 0.0), VOXEL_A, S), [run], S)
        for cls in (ArrayVolume, _WholeVolume)
    ]
    assert got[0].counts == got[1].counts
    assert np.allclose(got[0].steep, got[1].steep, atol=1e-6)


def test_cropping_does_not_change_a_steep_diagonal_step(templates):
    d = np.array([0.1573, 0.1573, 0.975])
    p0 = np.array([700.0, 700.0, 450.0])
    p1 = p0 + 1200.0 * d / np.linalg.norm(d)
    data = tube_volume(shape=(100, 64, 64), tubes=[(p0, p1)])
    got = [
        dn.score_step(dn.Probe(cls(data), (0.0, 0.0, 0.0), VOXEL_A, S), templates, p0, p1, S)
        for cls in (ArrayVolume, _WholeVolume)
    ]
    assert got[0].slabs == got[1].slabs
    assert np.allclose(got[0].points, got[1].points)
    assert got[0].recentred == pytest.approx(got[1].recentred, abs=1e-9)


def test_a_steep_window_reads_only_the_slices_its_samples_touch():
    vol = _CountingVolume(tube_volume(shape=(100, 48, 48), tubes=[]))
    probe = dn.Probe(vol, origin_xyz=(0.0, 0.0, 0.0), voxel_A=VOXEL_A, s=S)
    dn.build_templates(probe, [column(600.0, 600.0, 300.0, 2200.0)], S)
    window_vox = S.density_window_len_A / VOXEL_A
    assert vol.boxes and max(int(hi[0] - lo[0]) for lo, hi in vol.boxes) <= window_vox + 4


def test_a_steep_step_reads_only_the_slices_its_samples_touch(templates):
    vol = _CountingVolume(tube_volume(shape=(100, 48, 48), tubes=[]))
    probe = dn.Probe(vol, origin_xyz=(0.0, 0.0, 0.0), voxel_A=VOXEL_A, s=S)
    dn.score_step(
        probe, templates, np.array([600.0, 600.0, 500.0]), np.array([600.0, 600.0, 1700.0]), S
    )
    reach_vox = (1200.0 + 2 * S.density_slab_half_A) / VOXEL_A
    ((lo, hi),) = vol.boxes
    assert int(hi[0] - lo[0]) <= reach_vox + 4


# --------------------------------------------------------------------------- #
# The crops the step reads, listed before the volume exists (kept while it is written)
# --------------------------------------------------------------------------- #
from dataclasses import replace  # noqa: E402

# A flat tube along X and a steep one along Z in one volume of 100 x 64 x 128 voxels.
FLAT = ((200.0, 800.0, 600.0), (3000.0, 800.0, 600.0))
STEEP = ((1600.0, 800.0, 1150.0), (1600.0, 800.0, 2550.0))
RUNS = [line((300.0, 800.0, 600.0), (2900.0, 800.0, 600.0)), column(1600.0, 800.0, 1250.0, 2450.0)]
STEPS = [
    (np.array([600.0, 840.0, 600.0]), np.array([2600.0, 840.0, 600.0])),
    (np.array([1600.0, 800.0, 1300.0]), np.array([1640.0, 800.0, 2400.0])),
    (np.array([900.0, 600.0, 300.0]), np.array([1500.0, 900.0, 1000.0])),
]


@functools.cache
def _flat_and_steep():
    """The volume with both tubes, built once and read-only: the tests share it."""
    data = tube_volume(shape=(100, 64, 128), tubes=[FLAT, STEEP])
    data.flags.writeable = False
    return data


def _key(lo, hi):
    return tuple(int(v) for v in np.r_[lo, hi])


def _not_listed(boxes, crops):
    listed = {_key(lo, hi) for lo, hi in crops}
    return [_key(lo, hi) for lo, hi in boxes if _key(lo, hi) not in listed]


def _read_by_the_step(vol, runs, steps, s=S):
    probe = dn.Probe(vol, (0.0, 0.0, 0.0), VOXEL_A, s)
    crops = dn.density_crops(probe, runs, steps, s)
    tpl = dn.build_templates(probe, runs, s)
    for p0, p1 in steps:
        dn.score_step(probe, tpl, p0, p1, s)
    return crops, tpl


def test_the_density_crops_hold_every_crop_the_step_reads():
    vol = _CountingVolume(_flat_and_steep())
    crops, tpl = _read_by_the_step(vol, RUNS, STEPS)
    assert tpl.counts == {"flat": S.density_windows, "steep": S.density_windows}
    assert len(vol.boxes) > 2 * S.density_windows and not _not_listed(vol.boxes, crops)


def test_spare_windows_cover_windows_lost_to_empty_data():
    data = _flat_and_steep().copy()
    # Padding beside the flat tube from x = 2000 Å on: a fifth of the cross-section of a flat
    # window that lies wholly there is empty, so that window is not used and another drawn.
    data[:, : int(560 / VOXEL_A), int(2000 / VOXEL_A) :] = 0
    vol = _CountingVolume(data)
    crops, tpl = _read_by_the_step(vol, RUNS, STEPS)
    windows = len(vol.boxes) - len(STEPS)
    assert tpl.counts["flat"] == S.density_windows and windows > 2 * S.density_windows
    assert not _not_listed(vol.boxes, crops)


def test_the_window_list_does_not_depend_on_the_image():
    a, b = (
        dn.Probe(ArrayVolume(data), (0.0,) * 3, VOXEL_A, S)
        for data in (_flat_and_steep(), tube_volume(shape=(100, 64, 128), tubes=[]))
    )
    wa, wb = list(dn.template_windows(a, RUNS, S)), list(dn.template_windows(b, RUNS, S))
    assert len(wa) == len(wb) > 0
    for (ka, *xa), (kb, *xb) in zip(wa, wb, strict=True):
        assert ka == kb and all(np.array_equal(p, q) for p, q in zip(xa, xb, strict=True))


def test_the_window_list_stops_at_the_draw_limit():
    s = replace(S, density_max_draws=30)
    vol = _CountingVolume(tube_volume(shape=(100, 64, 128), tubes=[FLAT]))
    probe = dn.Probe(vol, (0.0, 0.0, 0.0), VOXEL_A, s)
    assert len(list(dn.template_windows(probe, RUNS[:1], s))) == 30  # flat only, all drawn
    crops, tpl = _read_by_the_step(vol, RUNS[:1], [], s)
    assert tpl.counts == {"flat": 30, "steep": 0} and len(crops) == 30
    assert not _not_listed(vol.boxes, crops)


def test_the_joins_come_before_the_spare_windows():
    probe = dn.Probe(ArrayVolume(_flat_and_steep()), (0.0,) * 3, VOXEL_A, S)
    crops = dn.density_crops(probe, RUNS, STEPS, S)
    n = 2 * S.density_windows
    assert [_key(*c) for c in crops[n : n + len(STEPS)]] == [
        _key(*dn.step_box(probe, p0, p1, S)) for p0, p1 in STEPS
    ]
    assert len(crops) == n + len(STEPS) + 2 * (
        int(np.ceil(1.5 * S.density_windows)) - S.density_windows
    )


def test_the_end_steps_list_every_crop_their_density_step_reads(bent):
    merged, rows, faces, sure_cuts = _stack_rows(3)
    data = _stack_volume(3, a_in_gap_x=XA + 60.0).data
    vol = _CountingVolume(data)
    run = en.prepare_merged(merged, rows, faces, sure_cuts, S, 1e9)
    crops = run.density_crops(dn.Probe(vol, (0.0, 0.0, 0.0), VOXEL_A, S))
    out, info, report, removed = run.finish(dn.Probe(vol, (0.0, 0.0, 0.0), VOXEL_A, S))
    assert report.gap_density and report.gap_density[0]["moved"]
    assert vol.boxes and not _not_listed(vol.boxes, crops)
    ref = bent  # the same end steps in one call, on the same rows and volume
    assert np.array_equal(out, ref[0]) and np.array_equal(info.flags, ref[1].flags)
    assert report.to_dict() == ref[2].to_dict() and len(removed) == len(ref[3])


def test_no_crops_without_a_join_across_a_missing_section():
    merged, rows, faces, sure_cuts = _stack_rows(2)  # A in section 0 only: nothing to join
    run = en.prepare_merged(merged, rows, faces, sure_cuts, S, 1e9)
    probe = dn.Probe(_stack_volume(2), (0.0, 0.0, 0.0), VOXEL_A, S)
    assert run.density_crops(probe) == []


# --------------------------------------------------------------------------- #
# The export keeps the step's crops while it writes the volume: nothing is read back
# --------------------------------------------------------------------------- #
def _watch_opened(monkeypatch):
    """Record every path ``pandorica.io.volume.open_volume_file`` opens."""
    import pandorica.io.volume as pv

    opened, real = [], pv.open_volume_file

    def watched(path, *args, **kw):
        opened.append(str(path))
        return real(path, *args, **kw)

    monkeypatch.setattr(pv, "open_volume_file", watched)
    return opened


def _keep_nothing(monkeypatch):
    from pandorica.io import _raw

    monkeypatch.setattr(_raw.KeptCrops, "keep", lambda self, boxes: None)


def _same_export(a, b):
    from pandorica.stitch import score as sc

    assert Path(a["graph"]).read_bytes() == Path(b["graph"]).read_bytes()
    assert Path(a["volume"]).read_bytes() == Path(b["volume"]).read_bytes()
    ra, rb = (sc.load_record(str(Path(w["record"]).parent)) for w in (a, b))
    assert ra["refine"] == rb["refine"]


def test_the_export_reads_nothing_back_for_the_density_step(exported):
    written, end, opened, _ = exported
    assert written["volume"] not in opened
    (g,) = end["gap_density"]
    assert g["moved"] and g["median_shift_A"] == pytest.approx(60, abs=VOXEL_A)
    assert "read back" not in Path(written["log"]).read_text()


def test_the_export_is_the_same_when_every_crop_is_read_back(exported, tmp_path, monkeypatch):
    a = exported[0]
    _keep_nothing(monkeypatch)
    b, _ = _export_stack(tmp_path, monkeypatch, write_volume=True)
    _same_export(a, b)
    m = re.search(r", (\d+) crops read back from the file", Path(b["log"]).read_text())
    assert m and int(m.group(1)) >= 1


def test_the_log_lists_the_volume_before_the_graph(exported):
    log = Path(exported[0]["log"]).read_text()
    assert 0 <= log.index("stitched volume:") < log.index("merged graph:")


def test_the_export_s_progress_merges_before_it_warps(exported):
    assert exported[3] == [
        ("merging microtubules", 0.0),
        ("warping s0", 0.0),
        ("warping s1", 0.33),
        ("warping s2", 0.67),
        ("writing volume", 0.9),
        ("writing the graph", 0.95),
        ("done", 1.0),
    ]


def test_an_mrc_export_reads_nothing_back(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pandorica.stitch.dataset.stack_volume_type", lambda ds: ("mrc", np.dtype(np.uint8))
    )
    opened = _watch_opened(monkeypatch)
    with pytest.warns(UserWarning):  # the small test volume is taller than it is wide
        a, end = _export_stack(tmp_path / "a", monkeypatch, write_volume=True)
        assert a["volume"].endswith("stitched_volume.mrc") and a["volume"] not in opened
        assert end["gap_density"][0]["moved"]
        _keep_nothing(monkeypatch)
        b, _ = _export_stack(tmp_path / "b", monkeypatch, write_volume=True)
    _same_export(a, b)


def _four_section_stack(tmp_path, monkeypatch):
    """Four sections 1200 Å deep: B and seven more traced in each, A in all but section 1,
    which has no volume (only its traced rows)."""
    from pandorica.stitch.dataset import Dataset, Section

    monkeypatch.setattr(Section, "drop_volume", lambda self: None)
    nz = int(T / VOXEL_A)
    top = (nz - 1) * VOXEL_A
    tubes = [((x, YC, -100.0), (x, YC, T + 100.0)) for x in (XA, *THROUGH.values())]
    sections = []
    for k in range(4):
        s = Section(
            name=f"s{k}",
            index=k,
            image_path=None if k == 1 else "mem",
            coord_path=None,
            coords=_traced(top, with_a=k != 1),
            pixel_size=VOXEL_A,
        )
        if k != 1:
            s._volume = tube_volume(shape=(nz, *YX), tubes=tubes, seed=k)
        sections.append(s)
    return Dataset(folder=str(tmp_path), sections=sections), nz, top


def test_a_section_without_a_volume_is_placed_as_before(tmp_path, monkeypatch):
    # A guard: the export placed these rows so before it kept crops, and must go on doing so.
    # Section 1 has no volume: it adds no slices and is not on slices, so its rows are blended
    # between the two cuts' warps over their own Z range (and the join across it, a few voxels
    # long here, is not measured).
    from pandorica.io.amira import read_spatial_graph
    from pandorica.stitch import score as sc
    from pandorica.stitch.stitch import export_stitched
    from pandorica.stitch.transform.solver import make_pose
    from tests.test_export_inverse import _Field

    def w0(xy):
        return np.column_stack([3.0 * np.sin(xy[:, 1] / 700.0), 2.0 * np.cos(xy[:, 0] / 900.0)])

    def w1(xy):
        return np.column_stack([-2.0 * np.cos(xy[:, 1] / 500.0), 1.5 * np.sin(xy[:, 0] / 800.0)])

    ds, nz, top = _four_section_stack(tmp_path, monkeypatch)
    written = export_stitched(
        ds,
        [make_pose(0.0, 0.0, 0.0, 1.0)] * 4,
        str(tmp_path / "out"),
        cuts=[make_result(SURE)] * 3,
        image_warps=[_Field(w0), _Field(w1), None],
        refine=S,
        write_volume=True,
    )
    assert f"stitched volume: {(3 * nz, *YX)}" in Path(written["log"]).read_text()
    end = sc.load_record(str(tmp_path / "out"))["refine"]["end"]
    assert end["gap_density"] == [{"join": [0, 0, 1, 2, 0, 0], "measured": False}]
    g = read_spatial_graph(written["graph"])
    sec = g.point_int_fields["SectionIdx"]
    traced = (g.point_int_fields["Smoothed"] == 0) & (g.point_int_fields["PieceId"] >= 0)
    # Slices below each section: section 1 adds none, so 2 sits on 0's and 3 on 0's and 2's.
    below = {0: 0, 1: nz, 2: nz, 3: 2 * nz}
    z_traced = np.unique(column(XB, YC, 0.0, top)[:, 2])
    for k, n in below.items():
        z = g.point_coordinates[traced & (sec == k), 2] - n * VOXEL_A
        assert len(z) and np.all(np.min(np.abs(z[:, None] - z_traced[None]), axis=1) < 1e-3), k
    # Section 1 (B, at XB, YC): +½ of cut 0's warp at its lowest row, −½ of cut 1's at
    # its highest, linear in Z between them.
    pts = g.point_coordinates[traced & (sec == 1) & (g.point_int_fields["PieceId"] == 1)]
    alpha = 1.0 - (pts[:, 2] - below[1] * VOXEL_A) / top
    xy = np.array([[XB, YC]])
    want = xy + alpha[:, None] * 0.5 * w0(xy) - (1.0 - alpha)[:, None] * 0.5 * w1(xy)
    assert np.allclose(pts[:, :2], want, atol=1e-3)
