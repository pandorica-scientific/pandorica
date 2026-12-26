# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``pandorica bench``: every bundle of a folder replayed, per cut what changed, scored against a
truth file when one lies next to the bundle, a bundle lacking data reported and passed over.

The tests that only read a default bench read one real bench of one folder (:func:`benched`);
the earlier bench, the command and the hidden files' command run benches of their own."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.io import volume
from pandorica.share.bench import bench
from pandorica.share.bundle import Bundle
from pandorica.stitch.score import Truth, record_joins, save_truth
from tests.share_helpers import demo_joins, doubled_case, small_bundle_copy
from tests.test_share_replay import _drop_plane, _older

WIDE = {"COLUMNS": "200"}


def _quiet(line: str) -> None:
    """A log that keeps the terminal clean."""


@pytest.fixture(autouse=True)
def _nothing_left_installed():
    yield
    assert volume._overlay is None, "the bundle overlay was left installed"
    assert volume._recorder is None, "the read recorder was left installed"


@pytest.fixture(scope="module")
def small_bundle(tmp_path_factory) -> Path:
    """A copy of the session's bundle of the 256 px demo stack (``tests/share_helpers.py``):
    every test copies it again or reads it."""
    return small_bundle_copy(tmp_path_factory)


def _truth_of(bundle, path: Path) -> Truth:
    """A truth file made from the bundle's own joins."""
    with Bundle(bundle) as b:
        joins = sorted(record_joins(json.loads(b.read_bytes("run/stitch_record.json"))))
    truth = Truth(joins=set(joins))
    save_truth(truth, str(path))
    return truth


def _folder(tmp_path, small_bundle, *names) -> Path:
    folder = tmp_path / "bundles"
    folder.mkdir()
    for name in names:
        shutil.copy2(small_bundle, folder / name)
    return folder


def _pinned_truth(bundle) -> tuple[Truth, int, int]:
    """Cut 0: one truth join left out and its end marked unmatched (a false join, precision
    17/18); cut 1: one truth join no run makes (recall 19/20). The truth and the joins the
    bundle's run made at each cut."""
    with Bundle(bundle) as b:
        joins = record_joins(json.loads(b.read_bytes("run/stitch_record.json")))
    cut0 = sorted(j for j in joins if j[0] == 0)
    cut1 = sorted(j for j in joins if j[0] == 1)
    gone = cut0[0]
    truth = Truth(
        joins=set(cut0[1:]) | set(cut1) | {(1, 98, 0, 99, 1)},
        unmatched_ends={(0, 0, gone[1], gone[2])},
    )
    return truth, len(cut0), len(cut1)


@pytest.fixture(scope="module")
def benched(tmp_path_factory, small_bundle):
    """One real bench of a folder holding the bundle as ``alpha`` with the pinned truth file
    (:func:`_pinned_truth`) and as ``beta`` without one, a copy lacking a plane the replay
    reads, a file that is not a ZIP, a text file and macOS ``._`` twins:
    ``(result, folder, truth)``. Read only; a test copies the result before changing it."""
    folder = _folder(tmp_path_factory.mktemp("benched"), small_bundle, "alpha.zip", "beta.zip")
    truth, _, _ = _pinned_truth(small_bundle)
    save_truth(truth, str(folder / "alpha.truth.json"))
    _drop_plane(small_bundle, folder / "lacking.zip")
    (folder / "broken.zip").write_bytes(b"this is not a zip file")
    (folder / "notes.txt").write_text("not a bundle")
    (folder / "._alpha.zip").write_bytes(b"\x00\x05\x16\x07junk")
    (folder / "._alpha.truth.json").write_bytes(b"\x00\x05\x16\x07junk")
    return bench(folder, log=_quiet), folder, truth


def _by_name(benched) -> dict:
    """The shared bench's bundles by name, copied."""
    return {b["name"]: b for b in copy.deepcopy(benched[0]["bundles"])}


def test_the_bench_replays_every_bundle_and_reports_per_cut(benched):
    result, folder, _ = benched
    out = Path(result["out"])
    assert out.parent == folder and out.name.startswith("bench_")
    # every *.zip in name order; the text file and the ._ twins are not bundles
    assert [b["name"] for b in result["bundles"]] == ["alpha", "beta", "broken", "lacking"]
    by = _by_name(benched)
    for b in (by["alpha"], by["beta"]):
        assert b["status"] == "ok", b
        assert (out / b["name"] / "stitch_record.json").is_file()
        assert [c["label"] for c in b["cuts"]] == ["sec01->sec02", "sec02->sec03"]
        for c in b["cuts"]:
            assert c["before"] == c["now"] and c["added"] == [] and c["removed"] == []
        assert b["comparison"]["same"] is True
        assert b["record"]["interfaces"]
    assert by["beta"]["score"] is None  # no truth file beside it
    on_disk = json.loads((out / "bench.json").read_text())
    assert [b["name"] for b in on_disk["bundles"]] == ["alpha", "beta", "broken", "lacking"]
    assert on_disk["bundles"][0]["record"] == result["bundles"][0]["record"]


def test_a_truth_file_next_to_a_bundle_is_scored_before_and_now(benched):
    truth = benched[2]
    b = _by_name(benched)["alpha"]
    assert b["status"] == "ok", b
    before, now = b["score"]["before"], b["score"]["now"]
    assert before["truth"] == now["truth"] == len(truth.joins)
    for key in ("recall", "precision", "f1"):
        assert before[key] == pytest.approx(now[key])
    assert 0 < now["recall"] < 1 or now["precision"] < 1
    for c in b["cuts"]:
        assert set(c["score"]) == {"before", "now"}
        assert {"recall", "precision", "f1"} <= set(c["score"]["now"])


def test_a_bundle_lacking_data_is_reported_and_the_bench_goes_on(benched):
    result = benched[0]
    by = _by_name(benched)
    assert by["alpha"]["status"] == by["beta"]["status"] == "ok"
    assert by["lacking"]["status"] == "needs data"
    assert by["lacking"]["message"].startswith("needs data the bundle does not hold: ")
    assert "sec02" in by["lacking"]["message"]
    assert by["broken"]["status"] == "error" and "BadZipFile" in by["broken"]["message"]
    assert "cuts" not in by["lacking"] or by["lacking"]["cuts"] == []
    assert json.loads((Path(result["out"]) / "bench.json").read_text())["bundles"]


def test_against_takes_the_before_columns_from_an_earlier_bench(tmp_path, small_bundle, benched):
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    _truth_of(small_bundle, folder / "alpha.truth.json")
    # an earlier run that lacked one join of the first cut: the shared bench's alpha, whose
    # record is the replay of the same bundle, read from its bench.json
    earlier = json.loads((Path(benched[0]["out"]) / "bench.json").read_text())
    record = earlier["bundles"][0]["record"]
    gone = record["interfaces"][0]["joins"].pop()
    (tmp_path / "earlier").mkdir()
    (tmp_path / "earlier" / "bench.json").write_text(json.dumps(earlier))
    result = bench(folder, out=tmp_path / "second", against=tmp_path / "earlier", log=_quiet)
    (b,) = result["bundles"]
    cut = b["cuts"][0]
    assert cut["before"] == cut["now"] - 1 and cut["added"] == [[0, *gone]]
    assert b["score"]["before"]["recall"] < b["score"]["now"]["recall"]
    assert result["against"] == str(tmp_path / "earlier")
    # an earlier bench that is not there is refused
    with pytest.raises(ValueError, match=r"bench\.json"):
        bench(folder, out=tmp_path / "third", against=tmp_path / "nowhere", log=_quiet)


def test_the_bench_command_prints_a_table_and_json(tmp_path, small_bundle):
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    _truth_of(small_bundle, folder / "alpha.truth.json")
    _drop_plane(small_bundle, folder / "lacking.zip")
    res = CliRunner().invoke(
        cli.main, ["bench", str(folder), "--out", str(tmp_path / "o")], env=WIDE
    )
    assert res.exit_code == 0, res.output
    assert "alpha" in res.output and "sec01->sec02" in res.output
    assert "needs data the bundle does not hold" in res.output
    res = CliRunner().invoke(
        cli.main, ["bench", str(folder), "--out", str(tmp_path / "j"), "--json"], env=WIDE
    )
    assert res.exit_code == 0, res.output
    assert [b["name"] for b in json.loads(res.output)["bundles"]] == ["alpha", "lacking"]
    empty = tmp_path / "empty"
    empty.mkdir()
    res = CliRunner().invoke(cli.main, ["bench", str(empty)], env=WIDE)
    assert res.exit_code == 1 and "no case bundles" in res.output


def test_the_scores_are_pinned_per_cut(benched, small_bundle):
    """With :func:`_pinned_truth`: cut 0's unmatched end must not touch cut 1."""
    _, n0, n1 = _pinned_truth(small_bundle)
    b = _by_name(benched)["alpha"]
    for when in ("before", "now"):
        s0, s1 = (c["score"][when] for c in b["cuts"])
        assert s0["recall"] == 1.0 and s0["precision"] == pytest.approx((n0 - 1) / n0)
        assert s1["recall"] == pytest.approx(n1 / (n1 + 1)) and s1["precision"] == 1.0


def test_the_table_fits_eighty_columns_with_no_ambiguous_header(benched, small_bundle):
    import io

    from rich.console import Console

    buf = io.StringIO()
    cli._print_bench(Console(file=buf, width=80, highlight=False), copy.deepcopy(benched[0]))
    text = buf.getvalue()
    lines = text.splitlines()
    assert all(len(line) <= 80 for line in lines), text
    for header in ("cut", "sure", "new", "now", "gone", "possible", "recall", "precision", "F1"):
        assert header in text
    # "now" stands over "sure" and "possible" only, never alone over a column
    (above,) = {re.sub(r"\s+", " ", x) for x in lines if re.search(r"\bnow\b.*\bnow\b", x)}
    assert above == "┃ ┃ sure ┃ ┃ now ┃ now ┃ ┃ possible ┃"
    # alpha's 3 rows x 3 scores (beta has no truth file)
    assert len(re.findall(r"\b\d\.\d{3} → \d\.\d{3}\b", text)) == 9
    with Bundle(small_bundle) as b:  # the joins the bundle's run made at its first cut
        n = len(json.loads(b.read_bytes("run/stitch_record.json"))["interfaces"][0]["joins"])
    assert f"{n} → {n}" in text
    # the lacking bundle is a line of its own, not a row of empty cells
    (line,) = [x for x in lines if x.startswith("lacking:")]
    assert "needs data the bundle does not hold" in line


def test_hidden_files_are_not_bundles(tmp_path, benched):
    """macOS writes ``._<name>.zip`` twins on exFAT drives: junk bytes, never a bundle."""
    _, folder, _ = benched
    assert (folder / "._alpha.zip").is_file() and (folder / "._alpha.truth.json").is_file()
    by = _by_name(benched)
    assert "._alpha" not in by  # the bundles are alpha, beta, broken and lacking
    assert by["alpha"]["status"] == "ok" and by["alpha"]["notes"] == []  # its truth file read
    only_junk = tmp_path / "junk"
    only_junk.mkdir()
    (only_junk / "._x.zip").write_bytes(b"junk")
    res = CliRunner().invoke(cli.main, ["bench", str(only_junk)], env=WIDE)
    assert res.exit_code == 1 and "no case bundles" in res.output


def test_sure_and_possible_joins_are_counted_and_scored_apart(tmp_path, tmp_path_factory):
    """Two microtubules of the stack have only a possible join at each cut. The bundle as this
    version made it, and as 1.19.0 would have, with those joins among its one group."""
    import io

    from rich.console import Console

    folder = tmp_path / "bundles"
    folder.mkdir()
    bundle = doubled_case(tmp_path_factory).bundle
    shutil.copy2(bundle, folder / "new.zip")

    def one_group(record):
        for it, joins in zip(record["interfaces"], demo_joins(), strict=True):
            it["joins"] = [list(j) for j in joins]

    _older(bundle, folder / "old.zip", one_group)
    truth = Truth(joins={(k, *j) for k, joins in enumerate(demo_joins()) for j in joins})
    for name in ("new", "old"):
        save_truth(truth, str(folder / f"{name}.truth.json"))
    result = bench(folder, log=_quiet)
    new, old = result["bundles"]

    for b, before in ((new, 21), (old, 23)):
        assert b["status"] == "ok", b
        for cut in b["cuts"]:
            assert (cut["before"], cut["kept"], cut["now"]) == (before, 21, 21)
            assert cut["added"] == cut["removed"] == [] and cut["possible_now"] == 2
    assert [c["possible_before"] for c in new["cuts"]] == [2, 2]
    assert [c["possible_before"] for c in old["cuts"]] == [None, None]
    assert old["cuts"][1]["to_possible"] == [[1, 2, 1, 2, 0], [1, 3, 1, 3, 0]]

    now = old["score"]["now"]
    assert (now["correct"], now["predicted"], now["precision"]) == (42, 42, 1.0)
    assert now["recall"] == pytest.approx(42 / 46)
    assert (now["possible"]["correct"], now["possible"]["predicted"]) == (4, 4)
    assert now["with_possible"]["recall"] == 1.0
    was = old["score"]["before"]
    assert was["recall"] == 1.0 and was["possible"] is None and was["with_possible"] is None
    assert old["cuts"][0]["score"]["now"]["possible"]["correct"] == 2

    # the table, and the one note on the settings the older version had
    buf = io.StringIO()
    cli._print_bench(Console(file=buf, width=80, highlight=False), result)
    text = buf.getvalue()
    rows = [re.sub(r"[│\s]+", " ", x).strip() for x in text.splitlines()]
    assert rows.count("sec01->sec02 21 → 21 0 0 0 0 2 → 2") == 1  # new
    assert rows.count("sec01->sec02 23 → 21 0 0 2 0 – → 2") == 1  # old
    assert rows.count("all cuts 1.000 → 0.913 1.000 → 1.000 1.000 → 0.955 – → 4/4") == 1
    assert text.count("settings this pandorica no longer has, ignored:") == 1
    assert "old: settings this pandorica no longer has, ignored:" in text
