# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The run report page: its verdict, its parts, and what it does with odd input."""

import os
import re
import time
from importlib import resources

import numpy as np
import pytest

from pandorica.stitch.report import render, view
from pandorica.stitch.report.journal import RunJournal
from pandorica.stitch.report.resources import ResourceMonitor
from pandorica.stitch.report.seams import SeamKeeper

NAMES = ["sec09", "sec10", "sec11", "sec12", "sec13"]


def _cut(k, chained=True, match=0.65, flagged=False, warp_ok=True):
    return {
        "label": f"{NAMES[k]} → {NAMES[k + 1]}",
        "chained": chained,
        "match": match,
        "warp_ok": warp_ok,
        "rotation_deg": 1.5,
        "image_flagged": flagged,
        "pairs": 30,
        "reasons": "",
    }


def _journal(cuts=None, mode="MT-based", names=NAMES):
    j = RunJournal(terminal=lambda line: None)
    j.facts.update(
        stack="C.elegans_FemalePN",
        mode=mode,
        sections=[{"name": n, "mts": 100, "describe": "Amira"} for n in names],
        cuts=cuts if cuts is not None else [_cut(k) for k in range(len(names) - 1)],
        settings=[("input_dir", "/data/in"), ("method", "ncc")],
        environment=[("pandorica", "1.14.1")],
        poses=[{"name": n, "angle": 0.0, "tx": 0.0, "ty": 0.0, "scale": 1.0} for n in names],
    )
    with j.step("load", "Loading the sections"):
        pass
    return j


def _record(weak=0, drawn=0, refused_at=None, names=NAMES):
    gaps = [
        {"join": [0, 9 + i, 1, 2, 72, 0], "moved": False, "weak": True, "recentred": 0.16}
        for i in range(weak)
    ] + [{"join": [1, 3, 1, 3, 5, 0], "moved": True, "weak": False} for _ in range(drawn)]
    interfaces = []
    for k in range(len(names) - 1):
        entry = {
            "label": f"{names[k]}->{names[k + 1]}",
            "chained": True,
            "joins": [[1, 1, 2, 0]] * 3,
        }
        if refused_at == k:
            entry["guard"] = {"swapped": [], "reassigned": [], "refused": [[[67, 0], [85, 0]]]}
        interfaces.append(entry)
    return {
        "sections": list(names),
        "interfaces": interfaces,
        "refine": {
            "settings": {"gap_density_min": 0.3},
            "start": {"copies": [], "short": [], "overlaps": [], "break_joins": [],
                      "smoothed_points": 66, "threshold_A": 30.0},
            "end": {"break_joins": [[0, 1, 0, 2, 1]] * 2, "gap_joins": [[0]] * (weak + drawn),
                    "gap_density": gaps, "short": [], "overlaps": [], "smoothed_points": 445},
        },
    }  # fmt: skip


def _keeper(names=NAMES):
    k = SeamKeeper(names)
    rows, sec = [], []
    for f in range(3):  # three filaments through every section
        for s in range(len(names)):
            rows += [[f, 100.0 * f, 50.0, 1000.0 * s], [f, 100.0 * f, 50.0, 1000.0 * s + 900]]
            sec += [s, s]
    k.keep_graph(np.array(rows), np.array(sec), np.ones(len(rows), bool), [np.array([2])])
    return k


def _page(j, **kw):
    return render.render_page(view.build_view(j, **kw))


def _cut_marks(built) -> list[bool]:
    """Whether each cut has the good mark in the figure of the stack."""

    def rows(x):
        if isinstance(x, dict):
            if x.get("kind") == "cut":
                yield x["good"]
            for v in x.values():
                yield from rows(v)
        elif isinstance(x, list):
            for v in x:
                yield from rows(v)

    return list(rows(built))


def test_a_finished_run_shows_its_verdict_and_counts():
    j = _journal()
    j.finish()
    html = _page(j, seams=_keeper(), record=_record(weak=4, drawn=4, refused_at=3))
    assert "All 4 cuts joined." in html
    assert "2 things to check. 1 more the run checked itself." in html
    assert "4 joins across a skipped section show no microtubule in the image" in html
    assert "Match (needs 0.30)" in html
    assert "sec09 #9 → sec11 #72" in html
    assert "sec12 → sec13: 1 join refused by the crossing guard" in html
    assert "The run took" in html and "Page last updated at" in html
    assert 'http-equiv="refresh"' not in html
    assert "Microtubules per section" in html


def test_a_flagged_rotation_the_microtubules_confirmed_is_checked_not_to_check():
    cuts = [_cut(0, flagged=True, match=0.6), _cut(1, flagged=True, match=0.73)]
    j = _journal(cuts=cuts, names=NAMES[:3])
    v = view.build_view(j)
    assert v["verdict"]["to_check"] == []
    (item,) = v["verdict"]["checked"]
    assert item["bold"] == "Rotation at 2 cuts"
    assert "60–73% of ends matched" in item["rest"]


@pytest.mark.parametrize(
    "rescue, bold, rest",
    [
        (
            {"source": "MT", "shift_um": None},
            "sec10 → sec11 turned by -0.7°",
            "the microtubules' rotation matched 84%",
        ),
        (
            {"source": "image + shift", "shift_um": 2.3},
            "sec10 → sec11 shifted by 2.3 µm",
            "the shift where most microtubule ends meet joined 84%",
        ),
        (
            {"source": "MT + shift", "shift_um": 1.1},
            "sec10 → sec11 turned by -0.7° and shifted by 1.1 µm",
            "the microtubules' rotation, with the shift where most ends meet, joined 84%",
        ),
    ],
)
def test_a_pose_rescue_is_checked(rescue, bold, rest):
    j = _journal(names=NAMES[:3])
    j.facts["rescues"] = [
        {
            "label": "sec10 → sec11",
            "image_deg": -131.5,
            "image_match": 0.13,
            "mt_deg": -0.7,
            "mt_match": 0.84,
            **rescue,
        }
    ]
    (item,) = view.build_view(j)["verdict"]["checked"]
    assert item["bold"] == bold
    assert rest in item["rest"]


def test_a_softened_warp_is_checked():
    cuts = [{**_cut(0), "warp_softened": 3}, _cut(1)]
    (item,) = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))["verdict"]["checked"]
    assert item["bold"].endswith("warp softened")
    assert "following 3 joins less closely" in item["rest"]


def test_a_cut_with_few_ends_joined_is_to_check():
    cuts = [_cut(0), {**_cut(1, match=0.22), "pairs": 64, "weak_from": 145}]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))["verdict"]
    assert v["headline"] == "All 2 cuts joined."
    (item,) = v["to_check"]
    assert item["what"] == "sec10 → sec11: few ends joined"
    assert item["where"].startswith(
        "22% of microtubule ends matched. Only the surest 64 of its 145"
    )


def test_a_cut_with_few_ends_joined_is_not_called_confirmed_or_good():
    cuts = [_cut(0), {**_cut(1, match=0.12, flagged=True), "pairs": 14, "weak_from": 20}]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]), seams=_keeper(NAMES[:3]))
    assert v["verdict"]["checked"] == []  # 12% of the ends confirm no rotation
    assert _cut_marks(v) == [True, False]


def test_what_was_done_to_a_placement_is_listed():
    j = _journal(cuts=[_cut(0), _cut(1)], names=NAMES[:3])
    at = "sec09 → sec10"
    j.facts["scale_gates"] = [{"label": at, "det": 1.0, "match_full": 0.34, "match_without": 0.55}]
    j.facts["refits"] = [{"label": at, "before": 0.37, "after": 0.47}]
    stretch, refit = view.build_view(j)["verdict"]["checked"]
    assert stretch["bold"].endswith("stretch dropped") and "(34% with it, 55%" in stretch["rest"]
    assert refit["bold"].endswith("placement refitted") and "joined 47%" in refit["rest"]


def test_a_cut_not_joined_is_to_check():
    cuts = [_cut(0), _cut(1, chained=False, match=0.12)]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))
    assert v["verdict"]["headline"] == "1 of 2 cuts joined."
    assert v["verdict"]["to_check"][0]["what"] == "sec10 → sec11 was not joined"
    assert "12% of microtubule ends matched" in v["verdict"]["to_check"][0]["where"]


def test_an_image_only_run_says_cuts_aligned_from_the_images():
    cuts = [_cut(k, chained=None, match=None, warp_ok=None) for k in range(2)]
    cuts[1]["image_flagged"] = True
    j = _journal(cuts=cuts, mode="image-only", names=NAMES[:3])
    html = _page(j, seams=_keeper(NAMES[:3]))
    assert "2 cuts aligned from the images." in html
    assert "sec10 → sec11: the rotation comes from the images alone" in html
    assert "Microtubules per section" not in html  # no graph to count in an image-only run


def test_a_running_page_refreshes_names_the_step_and_its_update_time():
    j = _journal()
    j.begin("image-fill", "Image fill")
    html = _page(j)
    assert '<meta http-equiv="refresh" content="15">' in html
    assert "Running: Image fill, since" in html
    assert re.search(r"Page last updated at \d\d:\d\d:\d\d\.", html)
    assert "The run took" not in html


def test_a_failed_page_says_where_it_stopped_and_lists_only_this_run_s_files(tmp_path):
    old = tmp_path / "stitched_volume.am"
    old.write_bytes(b"old")
    past = time.time() - 3600
    os.utime(old, (past, past))
    (tmp_path / "stitch_log.txt").write_text("old log")
    j = _journal()
    j.open(str(tmp_path))
    (tmp_path / "stitch_record.json").write_text("{}")
    try:
        with j.step("export", "Export"):
            j.begin("warp-volume", "Warping the sections and writing the volume", sub=True)
            raise ValueError("disk full")
    except ValueError as e:
        j.fail(e)
    v = view.build_view(j)
    html = render.render_page(v)
    assert (
        "Did not finish: stopped during export (Warping the sections and writing the volume)."
        in html
    )
    assert "ValueError: disk full" in html
    names = [r["name"] for r in v["files"]["rows"]]
    assert names == ["stitch_record.json", "stitch_log.txt"]
    assert "stitched_volume.am" in v["files"]["note"]
    assert "stitch_log.previous.txt" in v["files"]["note"]
    j.close()


def test_names_are_escaped_and_json_cannot_close_its_script():
    names = ["<b>a&b</b>", "x</script><script>alert(1)</script>"]
    j = _journal(cuts=[_cut(0)], names=names)
    j.facts["cuts"][0]["label"] = f"{names[0]} → {names[1]}"
    k = SeamKeeper(names)
    rows = np.array(
        [[0, 0.0, 0.0, 0.0], [0, 0.0, 0.0, 900.0], [0, 5.0, 0.0, 1100.0], [0, 5.0, 0.0, 2000.0]]
    )
    sec = np.array([0, 0, 1, 1])
    k.keep_joins(rows, sec, [1000.0])
    k.keep_graph(rows, sec, np.ones(4, bool), [])
    html = _page(j, seams=k)
    assert "<b>a&b</b>" not in html and "&lt;b&gt;a&amp;b&lt;/b&gt;" in html
    assert "alert(1)</script>" not in html
    assert html.count("</script>") == html.count("<script")


def test_a_page_without_seams_or_resources_has_no_such_sections():
    html = _page(_journal())
    assert 'id="seams"' not in html and 'id="resources"' not in html
    assert 'id="seam-data"' not in html and 'id="res-data"' not in html


def test_a_page_with_resources_has_its_chart_data():
    j = _journal()
    mon = ResourceMonitor(interval=0.01, origin=j.origin, clock=j.clock)
    mon.start()
    with j.step("export", "Export"):
        time.sleep(0.1)
    mon.stop()
    j.finish()
    v = view.build_view(j, monitor=mon)
    assert v["resources"]["data"]["steps"][-1]["name"] == "Export"
    assert [k for k, _, _ in v["resources"]["summary"]] == [
        "Memory",
        "Processor",
        "Graphics card",
        "Disk",
    ]
    html = render.render_page(v)
    assert 'id="res-data"' in html and "Per step" in html


def test_one_section_has_no_cuts_or_seams():
    j = _journal(cuts=[], names=NAMES[:1])
    v = view.build_view(j, seams=SeamKeeper(NAMES[:1]))
    assert v["verdict"]["headline"] == "One section: nothing to join."
    assert v["cuts"] == [] and v["seams"] is None
    render.render_page(v)


def test_every_number_in_the_graph_section_comes_from_the_keeper():
    v = view.build_view(_journal(), seams=_keeper(), record=_record(weak=1, drawn=2))
    g = v["graph"]
    assert g["lead"] == (
        "3 filaments and 30 points. 3 filaments are joined across at least one cut; "
        "3 run through all 5 sections."
    )
    assert g["before"] == [
        "66 points smoothed (jerks over 30 Å)",
        "Nothing removed: no copies, very short pieces or pieces lying on another",
    ]
    assert g["after"] == [
        "2 tracing breaks joined",
        "3 joins across a skipped section: 2 drawn along the microtubule, "
        "1 left straight and marked",
        "445 points smoothed near the joints",
        "No short or overlapping chains removed",
    ]


def test_the_page_is_written_whole(tmp_path):
    path = tmp_path / "stitch_report.html"
    render.write_page(str(path), view.build_view(_journal()))
    assert path.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stitch_report.html"]


@pytest.mark.parametrize("seconds, text", [(4.2, "4.2 s"), (47, "47 s"), (227.1, "3 min 47 s")])
def test_durations_read_naturally(seconds, text):
    assert view.duration(seconds) == text


# ------------------------------------------------------------------ final review fixes
def test_the_page_gets_the_permissions_of_any_new_file(tmp_path):
    j = _journal()
    j.finish()
    path = tmp_path / "stitch_report.html"
    render.write_page(str(path), view.build_view(j))
    (tmp_path / "other.txt").write_text("x")
    assert (path.stat().st_mode & 0o777) == ((tmp_path / "other.txt").stat().st_mode & 0o777)


def test_section_names_never_reach_inner_html_unescaped():
    src = resources.files("pandorica.stitch.report").joinpath("template.html").read_text("utf-8")
    for block in re.findall(r"innerHTML\s*=\s*`(.*?)`;", src, flags=re.S):
        for name in ("s.label", "s.lower", "s.upper"):
            assert "${" + name + "}" not in block, name


def test_a_failure_after_the_last_step_is_placed_after_it():
    j = _journal()
    j.fail(OSError("disk full"))
    html = _page(j)
    assert "Did not finish: stopped after loading the sections." in html


@pytest.mark.parametrize("seconds", [45.0, 610.0, 7300.0, 30000.0])
def test_the_chart_s_time_axis_has_at_most_nine_labels(seconds):
    ticks = view.time_ticks(seconds)
    assert 2 <= len(ticks) <= 9
    assert ticks[0] == {"t": 0.0, "label": "0:00:00" if seconds >= 3600 else "0:00"}
    assert ticks[-1]["t"] <= seconds
    if seconds >= 3600:
        assert ticks[1]["label"].count(":") == 2  # hours shown as H:MM:SS


def test_a_seam_keeper_that_failed_shows_no_bars_and_no_graph_numbers():
    j = _journal()
    j.finish()
    k = _keeper()
    assert view.build_view(j, seams=k)["stack"] is not None  # with a working keeper
    k.enabled = False
    v = view.build_view(j, seams=k)
    assert (v["seams"], v["stack"], v["graph"]) == (None, None, None)


def test_a_warp_the_image_check_refused_is_checked():
    check = {"pose": 0.081, "warp": 0.055, "kept": False}
    cuts = [{**_cut(0, warp_ok=False), "warp_check": check}, _cut(1)]
    j = _journal(cuts=cuts, names=NAMES[:3])
    (item,) = view.build_view(j)["verdict"]["checked"]
    assert item["bold"].endswith("warp left out")
    assert "agreed better with the rotation and shift alone (0.081 against 0.055" in item["rest"]
    rows = view._cut_rows(j, None)
    assert rows[0]["warp"] == "left out: faces agree better without it"
    assert rows[1]["warp"] == "applied"


def test_the_fill_line_names_cuts_that_keep_the_rotation_and_shift():
    check = {"pose": 0.081, "warp": 0.055, "noise": 0.004, "kept": False}
    cuts = [{**_cut(0, warp_ok=False), "warp_check": check}, _cut(1)]
    j = _journal(cuts=cuts, names=NAMES[:3])
    j.facts["image_fill"] = {"outcomes": ["not shown to help", "filled"]}
    items = view.build_view(j)["verdict"]["checked"]
    (fill,) = [i for i in items if i["bold"] == "Image fill"]
    assert fill["rest"] == (
        " used at 1 of 2 cuts; at the other 1 the volume follows the microtubule warp, or the "
        "rotation and shift alone at 1 of them (1 not shown to help)."
    )
