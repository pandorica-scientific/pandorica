# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Scoring a stitch against a curated ground truth (``pandorica score``)."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica.cli import main
from pandorica.io.amira import read_serial_section_stack, read_spatial_graph
from pandorica.stitch import score as sc
from pandorica.stitch.dataset import Dataset, Section, load_dataset
from pandorica.stitch.matching.joins import SeamLaw
from pandorica.stitch.stitch import export_stitched
from pandorica.stitch.transform.solver import make_pose
from tests.cut_maker import make_result

# Three sections, two interfaces, written the way Amira's Serial Section Aligner saves a
# stack. Interface 0: two matches (one manual, one automatic); section 1's edge 1, end 0
# is marked unmatched with the "forbidden" bit (0x8000) set. Interface 1: one match.
_STACK = """# AmiraMesh 3D ASCII 2.0


define SECTIONS 3
define SECTION_CHANGES 2
define LANDMARKS 0
define MATCHINGS 3
define MICROTUBULE_ENDS 18

Parameters {
    ContentType "HxSerialSectionStack"
}

SECTIONS { float[6] ImageBoxes } @1
SECTIONS { int[3] ImageDimensions } @2
SECTION_CHANGES { int Landmarks } @3
SECTION_CHANGES { int Matchings } @4
SECTION_CHANGES { int[2] MicrotubuleEnds } @5
LANDMARKS { float[4] Coordinates } @6
LANDMARKS { int Types } @7
MATCHINGS { int[4] Matches } @8
MATCHINGS { float[3] Colors } @9
MATCHINGS { int Types } @10
MICROTUBULE_ENDS { int States } @11

# Data section follows
@1
0 1 0 1 0 1
0 1 0 1 1 2
0 1 0 1 2 3

@2
10 10 10
10 10 10
10 10 10

@3
0
0

@4
2
1

@5
4 6
6 2

@6

@7

@8
0 1 2 0
1 1 0 0
0 1 0 0

@9
1 0 0
0 1 0
0 0 1

@10
0
1
0

@11
0
1
0
1
1
0
32770
0
1
0
0
1
0
0
0
0
1
0
"""


@pytest.fixture
def stack_path(tmp_path):
    p = tmp_path / "SerialSectionStack.am"
    p.write_text(_STACK, encoding="iso-8859-1")
    return str(p)


def test_read_serial_section_stack_splits_per_interface(stack_path):
    st = read_serial_section_stack(stack_path)
    assert [m.tolist() for m in st.matches] == [[[0, 1, 2, 0], [1, 1, 0, 0]], [[0, 1, 0, 0]]]
    assert [t.tolist() for t in st.match_types] == [[0, 1], [0]]
    (a0, b0), (a1, b1) = st.end_states
    assert a0.tolist() == [0, 1, 0, 1] and b0.tolist() == [1, 0, 2, 0, 1, 0]  # 0x8002 -> 2
    assert len(a1) == 6 and b1.tolist() == [1, 0]


def test_truth_from_stack_has_joins_and_unmatched_ends(stack_path):
    truth = sc.load_truth(stack_path)
    assert truth.joins == {(0, 0, 1, 2, 0), (0, 1, 1, 0, 0), (1, 0, 1, 0, 0)}
    # side 1 of interface 0, state index 2 -> edge 1, end 0
    assert truth.unmatched_ends == {(0, 1, 1, 0)}


def test_temporary_stack_matches_are_unsure_not_truth(tmp_path):
    # Amira match type 2 is "temporary": not confirmed by the curator, so not a truth join.
    p = tmp_path / "SerialSectionStack.am"
    p.write_text(_STACK.replace("@10\n0\n1\n0\n", "@10\n0\n2\n0\n"), encoding="iso-8859-1")
    truth = sc.load_truth(str(p))
    assert truth.joins == {(0, 0, 1, 2, 0), (1, 0, 1, 0, 0)}
    assert truth.unsure == {(0, 1, 1, 0, 0)}


def test_truth_json_round_trip(tmp_path):
    truth = sc.Truth(
        joins={(0, 3, 1, 4, 0)},
        unmatched_ends={(0, 0, 5, 1)},
        ignore={(1, 7)},
        unsure={(1, 2, 0, 3, 1)},
        poses={"a->b": {"angle": 2.0, "tx": 1.0, "ty": -1.0, "cx": 5.0, "cy": 6.0}},
        sections=["a", "b"],
    )
    path = str(tmp_path / "truth.json")
    sc.save_truth(truth, path)
    assert sc.load_truth(path) == truth


def test_every_category_is_counted_once():
    truth = sc.Truth(
        joins={(0, 1, 1, 2, 0), (0, 3, 1, 4, 0), (1, 5, 0, 6, 1)},
        unmatched_ends={(0, 0, 8, 1)},
        ignore={(1, 9)},
    )
    predicted = [
        (0, 1, 1, 2, 0),  # correct
        (0, 3, 1, 7, 0),  # wrong partner: (0, side 0, edge 3, end 1) belongs to another join
        (0, 8, 1, 10, 0),  # unmatched end
        (0, 11, 1, 9, 0),  # ignored: section 1, edge 9
        (0, 12, 1, 13, 0),  # no evidence
    ]
    r = sc.score_joins(predicted, truth)
    assert {c: r[c] for c in sc.CATEGORIES} == {
        "correct": 1,
        "ignored": 1,
        "wrong_partner": 1,
        "unmatched_end": 1,
        "no_evidence": 1,
    }
    assert r["missed"] == 2
    assert r["recall"] == pytest.approx(1 / 3) and r["precision"] == pytest.approx(1 / 5)
    assert r["f1"] == pytest.approx(2 * (1 / 3) * (1 / 5) / (1 / 3 + 1 / 5))
    assert r["interfaces"] == [
        {"interface": 0, "predicted": 5, "correct": 1, "truth": 2},
        {"interface": 1, "predicted": 0, "correct": 0, "truth": 1},
    ]


def test_unsure_joins_are_left_out_of_the_score():
    truth = sc.Truth(joins={(0, 1, 1, 2, 0)}, unsure={(0, 3, 1, 4, 0)})
    r = sc.score_joins([(0, 1, 1, 2, 0), (0, 3, 1, 4, 0)], truth)
    assert (r["predicted"], r["unsure"], r["correct"], r["no_evidence"]) == (1, 1, 1, 0)
    assert r["precision"] == pytest.approx(1.0)


def test_empty_prediction_scores_zero():
    r = sc.score_joins([], sc.Truth(joins={(0, 1, 1, 2, 0)}))
    assert (r["recall"], r["precision"], r["f1"], r["missed"]) == (0.0, 0.0, 0.0, 1)


def _piece(mt_id, x, y, z0, z1, n=8):
    """A straight microtubule piece from z0 to z1 (path order: z0 first)."""
    z = np.linspace(z0, z1, n)
    return np.column_stack([np.full(n, mt_id), np.full(n, x), np.full(n, y), z])


def _two_sections(tmp_path):
    # Section 0: edge 0 runs up (its last point is at the top face), edge 1 runs down
    # (its first point is at the top face). Section 1: edge 0 runs up (first point at
    # the bottom face), edge 1 runs down (last point at the bottom face).
    s0 = np.vstack([_piece(0, 100.0, 100.0, 0.0, 1000.0), _piece(1, 900.0, 300.0, 1000.0, 0.0)])
    s1 = np.vstack(
        [_piece(0, 100.0, 100.0, 1100.0, 2100.0), _piece(1, 900.0, 300.0, 2100.0, 1100.0)]
    )
    secs = [
        Section(name=f"sec{i}", index=i, image_path=None, coord_path=None, coords=c, pixel_size=1.0)
        for i, c in enumerate((s0, s1))
    ]
    return Dataset(folder=str(tmp_path), sections=secs)


# The two joins of _two_sections, as (lower piece, its end, upper piece, its end).
BOTH = [(0, 1, 0, 0), (1, 0, 1, 1)]


def test_export_writes_record_with_edge_ends(tmp_path):
    ds = _two_sections(tmp_path)
    poses = [make_pose(0.0, 0.0, 0.0), make_pose(3.0, 10.0, -5.0)]
    written = export_stitched(
        ds,
        poses,
        str(tmp_path / "out"),
        write_volume=False,
        cuts=[make_result(BOTH)],
    )
    record = sc.load_record(str(tmp_path / "out"))
    assert written["record"].endswith("stitch_record.json")
    assert record["sections"] == ["sec0", "sec1"]
    assert record["interfaces"][0]["label"] == "sec0->sec1"
    assert record["interfaces"][0]["chained"] is True
    assert sorted(record["interfaces"][0]["joins"]) == [[0, 1, 0, 0], [1, 0, 1, 1]]
    assert sc.record_joins(record) == {(0, 0, 1, 0, 0), (0, 1, 0, 1, 1)}
    assert record["poses"][1]["Angle"] == pytest.approx(3.0)


def test_record_keeps_each_cut_its_own_facts_and_the_scorer_reads_them(tmp_path):
    # Three sections; the second cut is placed and has a possible join, so it is not chained.
    cs = [
        np.vstack([_piece(0, 100.0, 100.0, z, z + 1000.0), _piece(1, 900.0, 300.0, z + 1000.0, z)])
        for z in (0.0, 1100.0, 2200.0)
    ]
    secs = [
        Section(name=f"sec{i}", index=i, image_path=None, coord_path=None, coords=c, pixel_size=1.0)
        for i, c in enumerate(cs)
    ]
    laws = [SeamLaw(np.float32(250.0), 0.5), SeamLaw(-40.0, 1.25)]
    cuts = [make_result(BOTH), make_result([], [(BOTH[0], 2, "x")])]
    export_stitched(
        Dataset(folder=str(tmp_path), sections=secs),
        [make_pose()] * 3,
        str(tmp_path / "out"),
        write_volume=False,
        cuts=[replace(cut, law=law) for cut, law in zip(cuts, laws, strict=True)],
    )
    record = sc.load_record(str(tmp_path / "out"))
    got = record["interfaces"]
    assert [(it["placed"], it["chained"]) for it in got] == [(True, True), (True, False)]
    assert [it["seam"] for it in got] == [{"g_A": 250.0, "b": 0.5}, {"g_A": -40.0, "b": 1.25}]
    assert sc.record_possible_joins(record) == {(1, *BOTH[0])}
    truth = sc.Truth(joins={(0, *BOTH[0]), (0, *BOTH[1]), (1, *BOTH[0])})
    result = sc.score(record, truth)
    assert (result["correct"], result["missed"]) == (2, 1)
    assert result["possible"]["correct"] == 1 and result["with_possible"]["missed"] == 0


def test_a_record_with_one_group_of_joins_is_read_as_before():
    # A record from before 1.20.0 has no "possible".
    record = {
        "sections": ["a", "b"],
        "poses": [make_pose()] * 2,
        "interfaces": [{"label": "a->b", "chained": True, "joins": [[0, 1, 0, 0]]}],
    }
    result = sc.score(record, sc.Truth(joins={(0, 0, 1, 0, 0)}))
    assert result["correct"] == 1 and result["f1"] == pytest.approx(1.0)
    assert result["possible"] is None and result["with_possible"] is None


def test_export_rejects_cuts_that_do_not_fit_the_sections(tmp_path):
    ds = _two_sections(tmp_path)
    with pytest.raises(AssertionError, match="2 cuts for 2 sections"):
        export_stitched(
            ds,
            [make_pose(), make_pose()],
            str(tmp_path / "out"),
            write_volume=False,
            cuts=[make_result()] * 2,
        )


def test_export_writes_a_binary_graph_with_its_labels(tmp_path):
    ds = _two_sections(tmp_path)
    written = export_stitched(
        ds,
        [make_pose(), make_pose(3.0, 10.0, -5.0)],
        str(tmp_path / "out"),
        write_volume=False,
        cuts=[make_result(BOTH)],
    )
    with open(written["graph"], "rb") as f:
        assert f.readline().startswith(b"# AmiraMesh BINARY-LITTLE-ENDIAN")
    g = read_spatial_graph(written["graph"])
    assert {"SectionIdx", "AtJoint"} <= set(g.point_int_fields)
    assert {"ChainLength", "NJoints"} <= set(g.edge_int_fields)


def test_a_cut_that_is_not_placed_records_no_joins(tmp_path):
    ds = _two_sections(tmp_path)
    export_stitched(
        ds,
        [make_pose(), make_pose()],
        str(tmp_path / "out"),
        write_volume=False,
        cuts=[make_result(placed=False)],
    )
    it = sc.load_record(str(tmp_path / "out"))["interfaces"][0]
    assert it["placed"] is False and it["chained"] is False and it["joins"] == []


def test_without_cuts_an_interface_has_no_joins(tmp_path):
    out = str(tmp_path / "out")
    export_stitched(_two_sections(tmp_path), [make_pose()] * 2, out, write_volume=False)
    record = sc.load_record(out)
    assert record["interfaces"] == [{"label": "sec0->sec1", "chained": False, "joins": []}]
    assert sc.record_possible_joins(record) is None


def test_pose_error_is_zero_for_the_recorded_pose_and_grows_with_offset(tmp_path):
    ds = _two_sections(tmp_path)
    truth = {"sec0->sec1": {"angle": 0.0, "tx": 30.0, "ty": 40.0, "cx": 500.0, "cy": 200.0}}
    exact = [make_pose(), make_pose(0.0, 30.0, 40.0)]
    off = [make_pose(), make_pose(0.0, 30.0, 40.0 + 120.0)]
    labels = ["sec0->sec1"]
    assert sc.pose_errors(exact, truth, ds.coords_list(), labels)["sec0->sec1"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert sc.pose_errors(off, truth, ds.coords_list(), labels)["sec0->sec1"] == pytest.approx(
        120.0
    )


def test_pose_error_rotates_about_the_recorded_centre(tmp_path):
    # The recorder rotated about (0, 0). Section 1's bottom-face ends have their centroid at
    # (500, 200); rotating about that point instead would put this pose 279 Å off.
    ds = _two_sections(tmp_path)
    truth = {"sec0->sec1": {"angle": 30.0, "tx": 10.0, "ty": 0.0, "cx": 0.0, "cy": 0.0}}
    poses = [make_pose(), make_pose(30.0, 10.0, 0.0)]
    rms = sc.pose_errors(poses, truth, ds.coords_list(), ["sec0->sec1"])["sec0->sec1"]
    assert rms == pytest.approx(0.0, abs=1e-9)


def test_pose_without_a_centre_is_refused(tmp_path):
    ds = _two_sections(tmp_path)
    truth = {"sec0->sec1": {"angle": 30.0, "tx": 10.0, "ty": 0.0}}
    with pytest.raises(ValueError, match=r"sec0->sec1.*\(cx, cy\)"):
        sc.pose_errors([make_pose(), make_pose()], truth, ds.coords_list(), ["sec0->sec1"])


def test_score_rejects_a_dataset_that_does_not_match_the_record(tmp_path):
    ds = _two_sections(tmp_path)
    record = {
        "sections": ["other0", "other1"],
        "poses": [make_pose(), make_pose()],
        "interfaces": [{"label": "other0->other1", "chained": False, "joins": []}],
    }
    truth = sc.Truth(joins=set(), poses={"other0->other1": {"angle": 0.0, "tx": 0.0, "ty": 0.0}})
    with pytest.raises(ValueError, match="do not match"):
        sc.score(record, truth, ds)


def test_cli_scores_an_output_folder(tmp_path):
    ds = _two_sections(tmp_path)
    out = str(tmp_path / "out")
    export_stitched(
        ds,
        [make_pose(), make_pose(0.0, 30.0, 40.0)],
        out,
        write_volume=False,
        cuts=[make_result(BOTH)],
    )
    truth = sc.Truth(joins={(0, 0, 1, 0, 0), (0, 1, 0, 0, 0)})
    tpath = str(tmp_path / "truth.json")
    sc.save_truth(truth, tpath)

    res = CliRunner().invoke(main, ["score", out, tpath, "--json"])
    assert res.exit_code == 0, res.output
    r = json.loads(res.output)
    assert (r["correct"], r["wrong_partner"], r["predicted"], r["truth"]) == (1, 1, 2, 2)
    assert r["pose_rms_A"] == {}

    res = CliRunner().invoke(main, ["score", out, tpath])
    assert res.exit_code == 0, res.output
    assert "F1 0.500" in res.output and "sec0->sec1" in res.output


def test_cli_scores_the_possible_joins_beside_the_sure_ones(tmp_path):
    out, tpath = str(tmp_path / "out"), str(tmp_path / "truth.json")
    export_stitched(
        _two_sections(tmp_path),
        [make_pose()] * 2,
        out,
        write_volume=False,
        cuts=[make_result(BOTH[:1], [(BOTH[1], 3, "x")])],
    )
    sc.save_truth(sc.Truth(joins={(0, *j) for j in BOTH}), tpath)
    res = CliRunner().invoke(main, ["score", out, tpath])
    assert res.exit_code == 0, res.output
    said = " ".join(res.output.split())
    assert "recall 0.500 precision 1.000" in said  # the sure ones alone
    assert "possible joins 1 predicted · 1 correct" in said
    assert "with them recall 1.000, precision 1.000" in said


def test_score_with_dataset_reports_pose_rms(tmp_path):
    ds = _two_sections(tmp_path)
    out = str(tmp_path / "out")
    export_stitched(
        ds,
        [make_pose(), make_pose(0.0, 30.0, 100.0)],
        out,
        write_volume=False,
        cuts=[make_result(BOTH[:1])],
    )
    truth = sc.Truth(
        joins={(0, 0, 1, 0, 0)},
        poses={"sec0->sec1": {"angle": 0.0, "tx": 30.0, "ty": 40.0, "cx": 500.0, "cy": 200.0}},
    )
    r = sc.score(sc.load_record(out), truth, ds)
    assert r["f1"] == pytest.approx(1.0)
    assert r["pose_rms_A"] == {"sec0->sec1": pytest.approx(60.0)}


def test_cli_lists_an_interface_without_joins(tmp_path, monkeypatch):
    # A cut that is not placed has no joins; its pose error must still be shown.
    ds = _two_sections(tmp_path)
    out = str(tmp_path / "out")
    export_stitched(
        ds,
        [make_pose(), make_pose(0.0, 30.0, 100.0)],
        out,
        write_volume=False,
        cuts=[make_result(placed=False)],
    )
    tpath = str(tmp_path / "truth.json")
    sc.save_truth(
        sc.Truth(
            joins=set(),
            poses={"sec0->sec1": {"angle": 0.0, "tx": 30.0, "ty": 40.0, "cx": 0.0, "cy": 0.0}},
        ),
        tpath,
    )
    monkeypatch.setattr("pandorica.stitch.dataset.load_dataset", lambda folder, **kw: ds)
    res = CliRunner().invoke(main, ["score", out, tpath, "--data", str(tmp_path)])
    assert res.exit_code == 0, res.output
    row = next(line for line in res.output.splitlines() if line.startswith("sec0->sec1"))
    assert row.split() == ["sec0->sec1", "0", "0", "0", "60"]


def test_record_carries_the_loading_options(tmp_path):
    ds = _two_sections(tmp_path)
    ds.load_options = {"pixel_size": None, "force_pixel_size": 12.0, "imod_objects": [1, 3]}
    export_stitched(ds, [make_pose(), make_pose()], str(tmp_path / "out"), write_volume=False)
    assert sc.load_record(str(tmp_path / "out"))["load_options"] == ds.load_options


def test_load_dataset_records_its_options(tmp_path):
    import cv2

    assert cv2.imwritemulti(str(tmp_path / "sec01.tif"), [np.zeros((8, 8), np.uint8)] * 3)
    ds = load_dataset(str(tmp_path), pixel_size=9.0)
    assert ds.load_options == {"pixel_size": 9.0, "force_pixel_size": None, "imod_objects": None}
    assert Dataset(folder=".", sections=[]).load_options == {
        "pixel_size": None,
        "force_pixel_size": None,
        "imod_objects": None,
    }


def _scored_output(tmp_path, load_options):
    """A stitch output of two sections, its record given ``load_options`` (or none)."""
    ds = _two_sections(tmp_path)
    out = str(tmp_path / "out")
    export_stitched(
        ds,
        [make_pose(), make_pose(0.0, 30.0, 100.0)],
        out,
        write_volume=False,
        cuts=[make_result(BOTH[:1])],
    )
    path = os.path.join(out, "stitch_record.json")
    with open(path) as f:
        record = json.load(f)
    if load_options is None:
        record.pop("load_options", None)
    else:
        record["load_options"] = load_options
    with open(path, "w") as f:
        json.dump(record, f)
    tpath = str(tmp_path / "truth.json")
    sc.save_truth(sc.Truth(joins={(0, 0, 1, 0, 0)}, poses={}), tpath)
    return ds, out, tpath


def test_cli_score_reloads_with_the_recorded_options(tmp_path, monkeypatch):
    opts = {"pixel_size": 9.0, "force_pixel_size": None, "imod_objects": [2]}
    ds, out, tpath = _scored_output(tmp_path, opts)
    got = {}
    monkeypatch.setattr(
        "pandorica.stitch.dataset.load_dataset", lambda folder, **kw: got.update(kw) or ds
    )
    res = CliRunner().invoke(main, ["score", out, tpath, "--data", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert got == {"pixel_size": 9.0, "imod_objects": (2,)}
    assert "--pixel-size 9" in res.output and "--imod-objects 2" in res.output
    res = CliRunner().invoke(main, ["score", out, tpath, "--data", str(tmp_path), "--json"])
    assert json.loads(res.output)["load_options"] == opts


def test_cli_score_reloads_an_old_record_as_before(tmp_path, monkeypatch):
    ds, out, tpath = _scored_output(tmp_path, None)
    got = {}
    monkeypatch.setattr(
        "pandorica.stitch.dataset.load_dataset", lambda folder, **kw: got.update(kw) or ds
    )
    res = CliRunner().invoke(main, ["score", out, tpath, "--data", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert got == {} and "reloaded with" not in res.output


def test_score_rejects_a_truth_for_other_sections(tmp_path):
    record = {
        "sections": ["sec0", "sec1"],
        "poses": [make_pose()] * 2,
        "interfaces": [{"label": "sec0->sec1", "chained": True, "joins": []}],
    }
    with pytest.raises(ValueError, match="truth sections"):
        sc.score(record, sc.Truth(joins=set(), sections=["sec1", "sec2"]))
    with pytest.raises(ValueError, match="interface 3"):
        sc.score(record, sc.Truth(joins={(3, 0, 1, 0, 0)}))


def test_cli_reports_a_missing_record_without_a_traceback(tmp_path):
    tpath = str(tmp_path / "truth.json")
    sc.save_truth(sc.Truth(joins=set()), tpath)
    res = CliRunner().invoke(main, ["score", str(tmp_path), tpath])
    assert res.exit_code == 1
    assert "stitch_record.json" in res.output and "Traceback" not in res.output
