# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The run report page: its verdict, its parts, and what it does with odd input."""

import inspect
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


def _cut(k, sure=30, possible=4, placed=True):
    sure, possible = (sure, possible) if placed else (0, 0)
    return {
        "label": f"{NAMES[k]} → {NAMES[k + 1]}",
        "placed": placed,
        "chained": placed and sure > 0,
        "few": placed and sure < 8,
        "sure": sure,
        "possible": possible,
        "ends": [60, 58],
        "rotation_deg": 1.5,
        "image_flagged": False,
    }


def _image_cut(k, flagged=False):
    return {
        "label": f"{NAMES[k]} → {NAMES[k + 1]}",
        "placed": None,
        "chained": None,
        "rotation_deg": 1.5,
        "image_flagged": flagged,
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


def _record(weak=0, drawn=0, names=NAMES, cuts=None, lost=()):
    gaps = [
        {"join": [0, 9 + i, 1, 2, 72, 0], "moved": False, "weak": True, "recentred": 0.16}
        for i in range(weak)
    ] + [{"join": [1, 3, 1, 3, 5, 0], "moved": True, "weak": False} for _ in range(drawn)]
    cuts = [_cut(k) for k in range(len(names) - 1)] if cuts is None else cuts
    maybe = {"number": 1, "join": [7, 1, 9, 0], "level": 2, "reason": "x"}
    interfaces = [
        {
            "label": c["label"].replace(" → ", "->"),
            "placed": c["placed"],
            "chained": c["chained"],
            "joins": [[1, 1, 2, 0]] * c["sure"],
            "possible": [maybe] * c["possible"],
            "seam": {"g_A": 120.0, "b": 1.0},
        }
        for c in cuts
    ]
    return {
        "sections": list(names),
        "interfaces": interfaces,
        "refine": {
            "settings": {"gap_density_min": 0.3},
            "start": {"copies": [], "short": [], "overlaps": [], "break_joins": [],
                      "smoothed_points": 66, "threshold_A": 30.0},
            "end": {"break_joins": [[0, 1, 0, 2, 1]] * 2, "gap_joins": [[0]] * (weak + drawn),
                    "gap_density": gaps, "short": [], "overlaps": [], "smoothed_points": 445,
                    "removed_joins": [], "removed_possible": list(lost)},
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


def _cut_marks(built) -> list[dict]:
    """The rows of the cuts in the figure of the stack."""
    return [row for row in built["stack"]["rows"] if row["kind"] == "cut"]


def _text(html) -> str:
    """The page's words: no tags, styles or scripts, single spaces."""
    html = re.sub(r"<(style|script)\b.*?</\1>", " ", html, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", html))


def test_a_finished_run_shows_its_verdict_and_counts():
    j = _journal()
    j.finish()
    html = _page(j, seams=_keeper(), record=_record(weak=4, drawn=4))
    assert "All 4 cuts joined." in html
    assert "1 thing to check. 2 more the run checked itself." in html
    assert "4 joins across a skipped section show no microtubule in the image" in html
    assert "Match (needs 0.30)" in html
    assert "sec09 #9 → sec11 #72" in html
    assert "The run took" in html and "Page last updated at" in html
    assert 'http-equiv="refresh"' not in html
    assert "Microtubules per section" in html


def test_a_cut_not_placed_comes_first_and_is_never_called_placed():
    cuts = [_cut(0, sure=3), _cut(1), _cut(2, placed=False)]
    j = _journal(cuts=cuts, names=NAMES[:4])
    j.warn("something else")
    j.facts["image_fill"] = {"outcomes": ["filled", "filled", "section not placed"]}
    rec = _record(weak=1, names=NAMES[:4], cuts=cuts)
    v = view.build_view(j, seams=_keeper(NAMES[:4]), record=rec)
    assert v["verdict"]["headline"] == "2 of 3 cuts joined."
    first, second, *_ = v["verdict"]["to_check"]
    assert first["what"] == "sec11 → sec12: the section could not be placed"
    assert first["where"] == (
        "Neither the microtubule ends nor the images, where there are any, show where it lies. "
        "Its position, and that of every section above it, is a guess, and no microtubule is "
        "joined across the cut."
    )
    assert second["what"] == "sec09 → sec10: few sure joins"
    assert v["cuts"][2]["state"]["text"] == "NOT PLACED"
    assert v["cuts"][2]["rotation"] == "+1.5° (a guess)"
    # Every place that names this cut says it was not placed, and none that it was.
    text = _text(render.render_page(v))
    assert text.count("sec11 → sec12") == 2  # the verdict and the table of the cuts
    for said in re.findall(r"sec11 → sec12.{0,60}", text):
        assert "could not be placed" in said or "NOT PLACED" in said
    assert "aligned" not in text


def test_a_cut_with_few_sure_joins_is_to_check_with_its_numbers():
    cuts = [_cut(0), _cut(1, sure=5, possible=12)]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))["verdict"]
    assert v["headline"] == "All 2 cuts joined."
    (item,) = v["to_check"]
    assert item["what"] == "sec10 → sec11: few sure joins"
    assert item["where"] == "5 sure joins and 12 possible. Look at this seam."
    assert "fewer than 8" in item["why"]


def test_a_placed_cut_without_a_sure_join_is_to_check():
    cuts = [_cut(0), _cut(1, sure=0, possible=1)]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))
    assert v["verdict"]["headline"] == "1 of 2 cuts joined."
    (item,) = v["verdict"]["to_check"]
    assert item["what"] == "sec10 → sec11: no sure join"
    assert item["where"].startswith("1 possible join, and no microtubule is joined across the cut.")
    assert v["cuts"][1]["state"]["text"] == "not joined"


def test_possible_joins_are_one_line_of_the_run_s_own_checks(tmp_path):
    cuts = [_cut(0, possible=4), _cut(1, possible=9)]
    j = _journal(cuts=cuts, names=NAMES[:3])
    j.open(str(tmp_path))
    v = view.build_view(j, record=_record(names=NAMES[:3], cuts=cuts))["verdict"]
    assert v["to_check"] == []
    (item,) = v["checked"]
    assert item["bold"] == "13 possible joins"
    assert item["rest"] == (
        ". Each may be right, but is not sure, and does not shape the stitch. All are listed in "
        "the record."
    )
    (tmp_path / "stitched_spatialGraph.am").write_text("graph")
    # The same words for the page and for the terminal's Result panel.
    record = _record(names=NAMES[:3], cuts=cuts)
    for v in (view.build_view(j, record=record)["verdict"], view.verdict(j, record)):
        assert v["checked"][0]["rest"].endswith(
            "In the graph each is a segment of its own, by level in the label group Joins."
        )
    j.close()


def test_a_run_without_possible_joins_does_not_mention_them():
    cuts = [_cut(0, possible=0), _cut(1, possible=0)]
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]))["verdict"]
    assert v["checked"] == [] and v["sub"] == "Nothing to check."


def test_the_table_of_the_cuts_has_sure_and_possible_joins_and_a_state():
    cuts = [_cut(0), _cut(1, sure=5, possible=12), _cut(2, sure=0), _cut(3, placed=False)]
    v = view.build_view(_journal(cuts=cuts))
    assert [(c["sure"], c["possible"], c["state"]["text"]) for c in v["cuts"]] == [
        (30, 4, "joined"),
        (5, 12, "few sure joins"),
        (0, 4, "not joined"),
        (0, 0, "NOT PLACED"),
    ]
    html = render.render_page(v)
    (table,) = re.findall(r'aria-labelledby="cuts".*?</table>', html, flags=re.S)
    assert re.findall(r"<th scope=\"col\"[^>]*>(.*?)</th>", table) == [
        "Cut",
        "Sure joins",
        "Possible joins",
        "State",
        "Rotation",
        "Image fill",
    ]
    # Each state has its own mark and words, not a colour alone.
    states = re.findall(
        r'<span class="st st-(\w+)"><span aria-hidden="true">(.)</span> (.*?)<', table
    )
    assert states == [
        ("good", "✓", "joined"),
        ("check", "!", "few sure joins"),
        ("check", "!", "not joined"),
        ("bad", "✗", "NOT PLACED"),
    ]


def test_the_counts_are_the_record_s_once_there_is_one():
    """The end clean-up takes joins out with the chains it removes."""
    cuts = [_cut(0, sure=30, possible=4)]
    left = [_cut(0, sure=28, possible=3)]
    lost = [[4, 0, 7, 1, 9, 0]]
    v = view.build_view(
        _journal(cuts=cuts, names=NAMES[:2]),
        seams=_keeper(NAMES[:2]),
        record=_record(names=NAMES[:2], cuts=left, lost=lost),
    )
    assert (v["cuts"][0]["sure"], v["cuts"][0]["possible"]) == (28, 3)
    assert v["verdict"]["checked"][0]["bold"] == "3 possible joins"
    assert _cut_marks(v)[0]["text"] == "28 sure joins, 3 possible"
    assert "1 possible join dropped: an end was on a removed chain" in v["graph"]["after"]


def test_the_figure_of_the_stack_marks_only_a_well_joined_cut_as_good():
    cuts = [_cut(0), _cut(1, sure=5), _cut(2, sure=0), _cut(3, placed=False)]
    v = view.build_view(_journal(cuts=cuts), seams=_keeper())
    assert [(c["state"]["tone"], c["state"]["text"], c["text"]) for c in _cut_marks(v)] == [
        ("good", "joined", "30 sure joins, 4 possible"),
        ("check", "few sure joins", "5 sure joins, 4 possible"),
        ("check", "not joined", "0 sure joins, 4 possible"),
        ("bad", "NOT PLACED", "its position is a guess"),
    ]
    assert "✗</span> NOT PLACED</span> its position is a guess" in render.render_page(v)


def test_nothing_of_the_old_joins_is_left_on_the_page():
    cuts = [_cut(0), _cut(1, sure=5), _cut(2, sure=0), _cut(3, placed=False)]
    j = _journal(cuts=cuts)
    j.facts["image_fill"] = {"outcomes": ["filled"] * 3 + ["section not placed"]}
    text = _text(_page(j, seams=_keeper(), record=_record(cuts=cuts))).lower()
    for gone in (
        "matched",
        "guard",
        "rescue",
        "refitted",
        "softened",
        "left out",
        "stretch dropped",
    ):
        assert gone not in text, gone


def test_an_image_only_run_says_cuts_aligned_from_the_images():
    cuts = [_image_cut(0), _image_cut(1, flagged=True)]
    j = _journal(cuts=cuts, mode="image-only", names=NAMES[:3])
    j.facts["image_fill"] = {"outcomes": ["filled", "too few matches"]}
    html = _text(_page(j, seams=_keeper(NAMES[:3])))
    assert "2 cuts aligned from the images." in html
    assert "sec10 → sec11: the rotation comes from the images alone" in html
    assert "at the other 1 the volume follows the rotation and shift (1 too few matches)" in html
    assert "Microtubules per section" not in html  # no graph to count in an image-only run
    assert "joins" not in html and "NOT PLACED" not in html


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
    j = _journal(cuts=[_cut(0, placed=False)], names=names)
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


def _fill_line(cuts, outcomes) -> str:
    j = _journal(cuts=cuts, names=NAMES[: len(cuts) + 1])
    j.facts["image_fill"] = {"outcomes": outcomes}
    (line,) = [i for i in view.build_view(j)["verdict"]["checked"] if i["bold"] == "Image fill"]
    return line["rest"]


def test_the_fill_line_says_what_the_volume_follows_elsewhere():
    cuts = [_cut(0), _cut(1), _cut(2, sure=3), _cut(3, placed=False)]
    outcomes = ["filled", "not shown to help", "too few matches", "section not placed"]
    assert _fill_line(cuts, outcomes) == (
        " used at 1 of 4 cuts, and not tried at 1 where the section could not be placed; at the "
        "other 2 the volume follows the warp of the sure joins, or the rotation, shift and stretch "
        "alone at 1 of them (1 not shown to help, 1 too few matches)."
    )
    assert _fill_line(cuts[2:3], outcomes[2:3]) == (
        " used at 0 of 1 cuts; at the other 1 the volume follows the rotation, shift and stretch "
        "alone (1 too few matches)."
    )
    assert _fill_line(cuts[:1], outcomes[:1]) == " used at 1 of 1 cuts."


@pytest.mark.parametrize("possible, more", [(0, ""), (1, ", and 1 possible join")])
def test_the_line_of_the_graph_counts_its_possible_joins(tmp_path, monkeypatch, possible, more):
    (tmp_path / "stitched_spatialGraph.am").write_text("graph")
    j, k = _journal(), _keeper()
    j.open(str(tmp_path))
    monkeypatch.setattr(
        k, "graph_numbers", lambda: _keeper().graph_numbers() | {"possible": possible}
    )
    rows = view.build_view(j, seams=k)["files"]["rows"]
    (about,) = [r["about"] for r in rows if r["name"] == "stitched_spatialGraph.am"]
    assert about == "3 filaments, 30 points" + more
    j.close()


def test_an_earlier_run_s_graph_shows_no_possible_join_of_this_run(tmp_path):
    old = tmp_path / "stitched_spatialGraph.am"
    old.write_text("graph")
    os.utime(old, (time.time() - 3600,) * 2)
    j = _journal()
    j.open(str(tmp_path))
    v = view.build_view(j, record=_record())
    assert "stitched_spatialGraph.am" in v["files"]["note"]
    assert "In the graph" not in v["verdict"]["checked"][0]["rest"]
    j.close()


def test_every_step_of_a_run_has_a_short_name_for_the_chart():
    from pandorica.stitch import cli

    begun = set(re.findall(r'journal\.begin\(\s*"([\w-]+)"', inspect.getsource(cli)))
    begun |= {key for _, key, _ in cli._EXPORT_PARTS if key}
    assert {"faces", "cuts", "image-only", "image-fill"} <= begun
    assert begun - set(view.SHORT) == {"export-start"}
    assert set(view.SHORT) <= begun


def test_the_seam_pictures_say_which_section_was_not_placed():
    cuts = [_cut(0, sure=3), _cut(1, placed=False)]
    k = _keeper(NAMES[:3])
    k.set_cuts([950.0, 1950.0])
    v = view.build_view(_journal(cuts=cuts, names=NAMES[:3]), seams=k)
    assert [s["state"]["text"] for s in v["seams"]["seams"]] == ["few sure joins", "NOT PLACED"]
    assert view.build_view(_journal(cuts=None), seams=_keeper())["seams"] is not None


def test_the_seam_pictures_have_a_mark_of_their_own_for_possible_joins():
    k = _keeper(NAMES[:3])
    k.set_cuts([950.0, 1950.0])
    html = _page(_journal(names=NAMES[:3]), seams=k)
    legend = re.search(r"<legend>Marks</legend>.*?</fieldset>", html, flags=re.S)[0]
    names = [w.strip() for w in re.findall(r"</svg>(.*?)</label>", legend)]
    assert names == ["Sure joins", "Possible joins", "Free ends"]
    # Each has its own shape: a line with dots, a dashed line with diamonds, open circles.
    marks = re.findall(r"<svg.*?</svg>", legend)
    assert ["<path" in m for m in marks] == [False, True, False]
    assert "Dashed lines with diamonds are the possible joins" in html
    assert '"possible":' in re.search(r'id="seam-data">(.*?)</script>', html, flags=re.S)[1]
    assert "for (const [x1, y1, x2, y2, dist, number, level] of s.possible)" in html
