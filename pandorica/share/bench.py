# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
``pandorica bench``: every case bundle of a folder replayed with the current code.

Per bundle and cut: the sure and the possible joins before and now, what became of each, and,
when a truth file ``<bundle stem>.truth.json`` lies next to the bundle, recall, precision and F1
of the sure joins before and now, with the same of the possible joins beside them. "Before" is
the bundle's own record, or that of an earlier bench (``against``) so that a change the machine
made is not blamed on the code. A bundle that needs data it does not hold is reported as such,
and so is a bundle that fails otherwise; the bench goes on.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path

from pandorica.share.bundle import Bundle
from pandorica.share.errors import MissingBundleData
from pandorica.share.replay import cut_joins, join_changes, replay

BENCH_JSON = "bench.json"
NEEDS_DATA = "needs data the bundle does not hold: "


def list_bundles(folder) -> list[Path]:
    """The ``*.zip`` files of ``folder``, sorted; a name starting with a dot (the ``._`` twins
    macOS writes beside every file on exFAT and network drives) is not a bundle."""
    return sorted(
        p for p in Path(folder).glob("*.zip") if p.is_file() and not p.name.startswith(".")
    )


def _quiet(line: str) -> None:
    """The replays' own lines are not shown: the bench has its own."""


def _cut_joins(record: dict) -> dict[str, tuple[set, set | None]]:
    """A record's cuts by label: the sure and the possible joins (:func:`.replay.cut_joins`), a
    join as the score reads it."""

    def named(k: int, joins: set | None) -> set | None:
        return None if joins is None else {(k, *j) for j in joins}

    return {
        label: (named(k, sure), named(k, possible))
        for k, (label, sure, possible) in enumerate(cut_joins(record))
    }


def _scores(sure: set, possible: set | None, truth) -> dict:
    """Recall, precision and F1 of the sure joins against ``truth`` and the counts they rest on;
    ``"possible"`` and ``"with_possible"`` are the same of the possible joins alone and of both
    groups together, ``None`` for a record with one group."""
    from pandorica.stitch.score import score_joins

    def facts(joins: set | None) -> dict | None:
        if joins is None:
            return None
        s = score_joins(joins, truth)
        return {k: s[k] for k in ("predicted", "truth", "correct", "recall", "precision", "f1")}

    both = None if possible is None else sure | possible
    return {**facts(sure), "possible": facts(possible), "with_possible": facts(both)}


def _all_cuts(cuts: dict[str, tuple[set, set | None]]) -> tuple[set, set | None]:
    """The joins of :func:`_cut_joins`' cuts together."""
    known = [possible for _, possible in cuts.values() if possible is not None]
    return (
        set().union(*(sure for sure, _ in cuts.values())),
        set().union(*known) if known else None,
    )


def _of_cut(truth, k: int):
    """``truth`` restricted to the joins and marks of cut ``k``."""
    return dataclasses.replace(
        truth,
        joins={j for j in truth.joins if j[0] == k},
        unsure={j for j in truth.unsure if j[0] == k},
        unmatched_ends={e for e in truth.unmatched_ends if e[0] == k},
        ignore=set(truth.ignore),
    )


def _earlier(against) -> dict[str, dict]:
    """The earlier bench's records by bundle name."""
    path = Path(against)
    if path.is_dir():
        path = path / BENCH_JSON
    if not path.is_file():
        raise ValueError(f"no {BENCH_JSON} at {against}: --against takes an earlier bench")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {b["name"]: b["record"] for b in data.get("bundles", []) if b.get("record")}


def _one(path: Path, out: Path, earlier: dict | None) -> dict:
    """One bundle replayed and compared; raises what the replay raises."""
    from pandorica.stitch.score import load_truth

    entry: dict = {"name": path.stem, "bundle": str(path), "status": "ok", "notes": []}
    result = replay(path, out, log=_quiet)
    comparison = result["comparison"]
    with open(result["record"], encoding="utf-8") as f:
        now = json.load(f)
    if earlier is not None and path.stem in earlier:
        before, source = earlier[path.stem], "against"
    else:
        with Bundle(path) as b:
            before, source = json.loads(b.read_bytes("run/stitch_record.json")), "bundle"
        if earlier is not None:
            entry["notes"].append("not in the earlier bench: before is the bundle's own result")
    entry["before_from"] = source
    entry["comparison"] = comparison.to_dict()
    entry["check"] = result["check"]
    entry["record"] = now
    entry["notes"] += comparison.notes
    before_cuts, now_cuts = _cut_joins(before), _cut_joins(now)
    truth = None
    truth_path = path.with_name(f"{path.stem}.truth.json")
    if truth_path.is_file():
        try:
            truth = load_truth(str(truth_path))
        except Exception as e:  # noqa: BLE001 - a truth file we cannot read is a note
            entry["notes"].append(f"truth file not read: {type(e).__name__}: {e}")
    poses = {c["label"]: c for c in comparison.cuts}
    cuts = []
    for k, (label, joins) in enumerate(now_cuts.items()):
        was = before_cuts.get(label)
        if was is None:
            entry["notes"].append(f"the cut {label} is not in the earlier record")
            continue
        cut = {
            "label": label,
            **join_changes(was, joins),
            "pose_A": poses.get(label, {}).get("pose_A"),
            "pose_deg": poses.get(label, {}).get("pose_deg"),
        }
        if truth is not None:
            t = _of_cut(truth, k)
            cut["score"] = {"before": _scores(*was, t), "now": _scores(*joins, t)}
        cuts.append(cut)
    entry["cuts"] = cuts
    if truth is not None:
        entry["score"] = {
            "before": _scores(*_all_cuts(before_cuts), truth),
            "now": _scores(*_all_cuts(now_cuts), truth),
        }
    else:
        entry["score"] = None
    return entry


def bench(folder, out=None, against=None, log=print) -> dict:
    """
    Replay every ``*.zip`` case bundle of ``folder`` and report what changed.

    :param folder: the folder of bundles; ``<stem>.truth.json`` beside one is its truth.
    :param out: where the replays go, one folder per bundle, and ``bench.json``
        (default ``folder/bench_<version>_<date>_<time>``).
    :param against: an earlier bench (its folder or ``bench.json``): its records are the
        "before" instead of the bundles' own.
    :param log: receives one line per bundle.
    :return: ``{"out", "version", "against", "bundles": [...]}``; a bundle is ``{"name",
        "bundle", "status" (ok, needs data or error), "message" (when it is not ok), "cuts"
        (each what :func:`.replay.join_changes` says, the cut's index in front of every join),
        "score" (before and now, or ``None`` without a truth file), "comparison", "record",
        "notes"}``.
    :raises ValueError: ``against`` holds no ``bench.json``.
    """
    from pandorica import __version__

    folder = Path(folder)
    earlier = None if against is None else _earlier(against)
    bundles = list_bundles(folder)
    if out is None:
        out = folder / f"bench_{__version__}_{datetime.now():%Y-%m-%d_%H%M}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for path in bundles:
        log(f"bench: {path.name}")
        try:
            entry = _one(path, out / path.stem, earlier)
        except MissingBundleData as e:
            entry = {"name": path.stem, "bundle": str(path), "status": "needs data"}
            entry["message"] = NEEDS_DATA + str(e)
        except Exception as e:  # noqa: BLE001 - a broken or crafted bundle must not stop the rest
            entry = {"name": path.stem, "bundle": str(path), "status": "error"}
            entry["message"] = f"{type(e).__name__}: {e}"
        if entry["status"] != "ok":
            entry.update(cuts=[], score=None, notes=[])
            log(f"bench: {path.name}: {entry['message']}")
        results.append(entry)
    result = {
        "out": str(out),
        "version": __version__,
        "against": None if against is None else str(against),
        "bundles": results,
    }
    with open(out / BENCH_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return result
