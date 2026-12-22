# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``pandorica bench``: every bundle of a folder replayed, per cut what changed, scored against a
truth file when one lies next to the bundle, a bundle lacking data reported and passed over."""

from __future__ import annotations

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
from tests.share_helpers import make_demo_stack, run_case
from tests.test_share_replay import _drop_plane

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
    """A bundle of the 256 px demo stack."""
    stack = make_demo_stack(tmp_path_factory.mktemp("small") / "in", "mrc")
    return run_case(stack, stack.parent / "out", share=True).bundle


def _truth_of(bundle, path: Path, drop: int = 0, extra: bool = False) -> Truth:
    """A truth file made from the bundle's own joins: ``drop`` of them left out (missed), and
    with ``extra`` one more join no run makes."""
    with Bundle(bundle) as b:
        joins = sorted(record_joins(json.loads(b.read_bytes("run/stitch_record.json"))))
    joins = joins[drop:]
    if extra:
        joins.append((0, 98, 0, 99, 1))
    truth = Truth(joins=set(joins))
    save_truth(truth, str(path))
    return truth


def _folder(tmp_path, small_bundle, *names) -> Path:
    folder = tmp_path / "bundles"
    folder.mkdir()
    for name in names:
        shutil.copy2(small_bundle, folder / name)
    return folder


def test_the_bench_replays_every_bundle_and_reports_per_cut(tmp_path, small_bundle):
    folder = _folder(tmp_path, small_bundle, "alpha.zip", "beta.zip")
    (folder / "notes.txt").write_text("not a bundle")
    result = bench(folder, log=_quiet)
    out = Path(result["out"])
    assert out.parent == folder and out.name.startswith("bench_")
    assert [b["name"] for b in result["bundles"]] == ["alpha", "beta"]
    for b in result["bundles"]:
        assert b["status"] == "ok", b
        assert (out / b["name"] / "stitch_record.json").is_file()
        assert [c["label"] for c in b["cuts"]] == ["sec01->sec02", "sec02->sec03"]
        for c in b["cuts"]:
            assert c["before"] == c["now"] and c["added"] == [] and c["removed"] == []
        assert b["score"] is None
        assert b["comparison"]["same"] is True
        assert b["record"]["interfaces"]
    on_disk = json.loads((out / "bench.json").read_text())
    assert [b["name"] for b in on_disk["bundles"]] == ["alpha", "beta"]
    assert on_disk["bundles"][0]["record"] == result["bundles"][0]["record"]


def test_a_truth_file_next_to_a_bundle_is_scored_before_and_now(tmp_path, small_bundle):
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    truth = _truth_of(small_bundle, folder / "alpha.truth.json", drop=1, extra=True)
    result = bench(folder, log=_quiet)
    (b,) = result["bundles"]
    assert b["status"] == "ok", b
    before, now = b["score"]["before"], b["score"]["now"]
    assert before["truth"] == now["truth"] == len(truth.joins)
    for key in ("recall", "precision", "f1"):
        assert before[key] == pytest.approx(now[key])
    assert 0 < now["recall"] < 1 or now["precision"] < 1
    for c in b["cuts"]:
        assert set(c["score"]) == {"before", "now"}
        assert {"recall", "precision", "f1"} <= set(c["score"]["now"])


def test_a_bundle_lacking_data_is_reported_and_the_bench_goes_on(tmp_path, small_bundle):
    folder = _folder(tmp_path, small_bundle, "good.zip")
    _drop_plane(small_bundle, folder / "lacking.zip")
    (folder / "broken.zip").write_bytes(b"this is not a zip file")
    result = bench(folder, log=_quiet)
    by = {b["name"]: b for b in result["bundles"]}
    assert by["good"]["status"] == "ok"
    assert by["lacking"]["status"] == "needs data"
    assert by["lacking"]["message"].startswith("needs data the bundle does not hold: ")
    assert "sec02" in by["lacking"]["message"]
    assert by["broken"]["status"] == "error" and "BadZipFile" in by["broken"]["message"]
    assert "cuts" not in by["lacking"] or by["lacking"]["cuts"] == []
    assert json.loads((Path(result["out"]) / "bench.json").read_text())["bundles"]


def test_against_takes_the_before_columns_from_an_earlier_bench(tmp_path, small_bundle):
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    _truth_of(small_bundle, folder / "alpha.truth.json")
    first = bench(folder, out=tmp_path / "first", log=_quiet)
    # an earlier run that lacked one join of the first cut
    earlier = json.loads((Path(first["out"]) / "bench.json").read_text())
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


def test_the_scores_are_pinned_per_cut(tmp_path, small_bundle):
    """Cut 0: one truth join left out and its end marked unmatched (a false join, precision
    17/18); cut 1: one truth join no run makes (recall 19/20). Cut 0's unmatched end must not
    touch cut 1."""
    with Bundle(small_bundle) as b:
        joins = record_joins(json.loads(b.read_bytes("run/stitch_record.json")))
    cut0 = sorted(j for j in joins if j[0] == 0)
    cut1 = sorted(j for j in joins if j[0] == 1)
    gone = cut0[0]
    truth = Truth(
        joins=set(cut0[1:]) | set(cut1) | {(1, 98, 0, 99, 1)},
        unmatched_ends={(0, 0, gone[1], gone[2])},
    )
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    save_truth(truth, str(folder / "alpha.truth.json"))
    (b,) = bench(folder, log=_quiet)["bundles"]
    n0, n1 = len(cut0), len(cut1)
    for when in ("before", "now"):
        s0, s1 = (c["score"][when] for c in b["cuts"])
        assert s0["recall"] == 1.0 and s0["precision"] == pytest.approx((n0 - 1) / n0)
        assert s1["recall"] == pytest.approx(n1 / (n1 + 1)) and s1["precision"] == 1.0


def test_the_table_fits_eighty_columns_with_no_ambiguous_header(tmp_path, small_bundle):
    import io

    from rich.console import Console

    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    _truth_of(small_bundle, folder / "alpha.truth.json", drop=1)
    _drop_plane(small_bundle, folder / "lacking.zip")
    result = bench(folder, log=_quiet)
    buf = io.StringIO()
    cli._print_bench(Console(file=buf, width=80, highlight=False), result)
    text = buf.getvalue()
    lines = text.splitlines()
    assert all(len(line) <= 80 for line in lines), text
    for header in ("cut", "joins", "added", "removed", "recall", "precision", "F1"):
        assert header in text
    assert "now" not in text.replace("before → now", "")  # no column headed "now"
    assert len(re.findall(r"\b\d\.\d{3} → \d\.\d{3}\b", text)) == 9  # 3 rows x 3 scores
    with Bundle(small_bundle) as b:  # the joins the bundle's run made at its first cut
        n = len(json.loads(b.read_bytes("run/stitch_record.json"))["interfaces"][0]["joins"])
    assert f"{n} → {n}" in text
    # the lacking bundle is a line of its own, not a row of empty cells
    (line,) = [x for x in lines if x.startswith("lacking:")]
    assert "needs data the bundle does not hold" in line


def test_hidden_files_are_not_bundles(tmp_path, small_bundle):
    """macOS writes ``._<name>.zip`` twins on exFAT drives: junk bytes, never a bundle."""
    folder = _folder(tmp_path, small_bundle, "alpha.zip")
    (folder / "._alpha.zip").write_bytes(b"\x00\x05\x16\x07junk")
    (folder / "._alpha.truth.json").write_bytes(b"\x00\x05\x16\x07junk")
    result = bench(folder, log=_quiet)
    assert [b["name"] for b in result["bundles"]] == ["alpha"]
    assert result["bundles"][0]["status"] == "ok" and result["bundles"][0]["notes"] == []
    (folder / "alpha.truth.json").unlink(missing_ok=True)
    only_junk = tmp_path / "junk"
    only_junk.mkdir()
    (only_junk / "._x.zip").write_bytes(b"junk")
    res = CliRunner().invoke(cli.main, ["bench", str(only_junk)], env=WIDE)
    assert res.exit_code == 1 and "no case bundles" in res.output
