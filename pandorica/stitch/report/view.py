# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The run report page's content: every sentence and number the template shows.

:func:`build_view` reads the run's journal (steps, warnings, the facts ``run_stitch`` noted), the
resource monitor, the seam keeper and the record, and returns plain data; the template only lays
it out. A part whose source is missing (a run that stopped early, a run without a graph) is left
out of the view, and so of the page.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence

from pandorica._version import version

GB = float(1 << 30)
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
# Files a stitch run writes into its output folder, in the order the page lists them.
OUTPUT_FILES = (
    ("stitched_volume.am", "Stitched volume"),
    ("stitched_volume.mrc", "Stitched volume"),
    ("stitched_spatialGraph.am", "Stitched graph"),
    ("stitched_model.mod", "Stitched model"),
    ("stitched_spatialGraph_removed.am", "Removed tracks"),
    ("stitch_record.json", "Record"),
    ("stitch_log.txt", "Log"),
    ("stitch_report.html", "This page"),
)
# Short names of the steps for the resource chart's bands.
SHORT = {
    "load": "Load",
    "clean-start": "Clean-up",
    "image-poses": "Rotation and shift",
    "mt-warp": "Warp",
    "mt-poses": "Poses",
    "image-only": "Rotation and shift",
    "image-fill": "Fill",
    "export": "Export",
    "merge": "Merge",
    "warp-volume": "Warping the sections, writing the volume",
    "finish-volume": "Finish",
    "graph": "Graph",
    "report": "Report",
}


# --------------------------------------------------------------------------------------------- #
# words and numbers
# --------------------------------------------------------------------------------------------- #
def plural(n: int, one: str, many: str | None = None) -> str:
    """``"1 cut"``, ``"2 cuts"``."""
    return f"{n:,} {one if n == 1 else (many or one + 's')}"


def duration(seconds: float) -> str:
    """``"47 s"``, ``"3 min 47 s"``, ``"1 h 2 min"``."""
    s = max(float(seconds), 0.0)
    if s < 60:
        return f"{s:.1f} s" if s < 10 else f"{s:.0f} s"
    if s < 3600:
        return f"{int(s // 60)} min {round(s % 60):d} s"
    return f"{int(s // 3600)} h {round(s % 3600 / 60):d} min"


def size(n_bytes: float) -> str:
    """``"9.1 GB"`` (1 GB = 2³⁰ bytes, as the operating system counts)."""
    n = float(n_bytes)
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"  # pragma: no cover


def day_and_time(epoch: float) -> str:
    t = time.localtime(epoch)
    return f"{t.tm_mday} {_MONTHS[t.tm_mon - 1]} {t.tm_year} at {t.tm_hour:02d}:{t.tm_min:02d}"


def clock(epoch: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(epoch))


# Steps between the time labels of the resource chart (seconds).
_TICK_STEPS = (10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 21600, 43200)


def time_ticks(seconds: float, most: int = 8) -> list[dict]:
    """The resource chart's time labels: from 0 every whole step, the smallest step that gives
    at most ``most`` steps; ``M:SS``, or ``H:MM:SS`` for a run of an hour or more."""
    total = max(float(seconds), 1.0)
    step = next((s for s in _TICK_STEPS if total / s <= most), _TICK_STEPS[-1])

    def label(t: float) -> str:
        t = round(t)
        if total >= 3600:
            return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
        return f"{t // 60}:{t % 60:02d}"

    return [{"t": float(t), "label": label(t)} for t in range(0, int(total) + 1, step)]


def _join_words(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _pct(frac: float | None) -> int | None:
    return None if frac is None else round(100 * float(frac))


# --------------------------------------------------------------------------------------------- #
# parts of the page
# --------------------------------------------------------------------------------------------- #
def _guard_counts(entry: dict | None) -> dict[str, int]:
    guard = (entry or {}).get("guard") or {}
    return {k: len(guard.get(k, [])) for k in ("swapped", "reassigned", "refused")}


def _guard_text(counts: dict[str, int]) -> str:
    bits = [
        plural(counts["refused"], "join") + " refused" if counts["refused"] else "",
        plural(counts["swapped"], "pair") + " swapped" if counts["swapped"] else "",
        plural(counts["reassigned"], "join") + " moved" if counts["reassigned"] else "",
    ]
    bits = [b for b in bits if b]
    return ", ".join(bits) if bits else "nothing to do"


def _gap_joins(record: dict | None, names: Sequence[str]) -> tuple[list[dict], int, int, float]:
    """The joins across a missing section: the weak ones (no microtubule seen), how many were
    drawn along the image, how many were not measured, and the match they needed."""
    end = ((record or {}).get("refine") or {}).get("end") or {}
    need = float(((record or {}).get("refine") or {}).get("settings", {}).get("gap_density_min", 0))
    weak, drawn, unmeasured = [], 0, 0
    for g in end.get("gap_density", []) or []:
        if not g.get("measured", True):
            unmeasured += 1
            continue
        if g.get("moved"):
            drawn += 1
            continue
        a, id_a, _, b, id_b, _ = g["join"]
        skipped = [names[k] for k in range(a + 1, b) if 0 <= k < len(names)]
        weak.append(
            {
                "join": f"{names[a]} #{id_a} → {names[b]} #{id_b}",
                "across": ", ".join(skipped),
                "match": f"{float(g.get('recentred', 0.0)):.2f}",
            }
        )
    return weak, drawn, unmeasured, need


def _verdict(journal, record: dict | None) -> dict | None:
    f = journal.facts
    cuts = f.get("cuts")
    names = [s["name"] for s in f.get("sections", [])]
    if cuts is None:
        return None
    n = len(cuts)
    to_check: list[dict] = []
    checked: list[dict] = []
    image_only = f.get("mode") == "image-only"
    rec_cuts = (record or {}).get("interfaces") or [None] * n

    if n == 0:
        headline = "One section: nothing to join."
    elif image_only:
        headline = f"{plural(n, 'cut')} aligned from the images."
    else:
        joined = sum(1 for c in cuts if c.get("chained"))
        headline = (
            f"All {plural(n, 'cut')} joined." if joined == n else f"{joined} of {n} cuts joined."
        )

    # Cuts not joined (MT-based), and rotations the image step was unsure of.
    confirmed = []
    for c in cuts:
        if image_only:
            if c.get("image_flagged"):
                to_check.append(
                    {
                        "what": f"{c['label']}: the rotation comes from the images alone",
                        "where": "The image step was unsure of its direction, and there are no "
                        "microtubules to confirm it. Look at this seam.",
                    }
                )
            continue
        if not c.get("chained"):
            why = c.get("reasons") or "too few microtubule ends matched"
            extra = (
                " The image step was unsure of the rotation here too."
                if c.get("image_flagged")
                else ""
            )
            to_check.append(
                {
                    "what": f"{c['label']} was not joined",
                    "where": f"{_pct(c.get('match')) or 0}% of microtubule ends matched; {why}."
                    + extra,
                    "why": "Its microtubules stay separate in the graph. The sections are still "
                    "placed by the rotation and shift; look at this seam.",
                }
            )
            continue
        if c.get("weak_from"):
            to_check.append(
                {
                    "what": f"{c['label']}: few ends joined",
                    "where": f"{_pct(c.get('match')) or 0}% of microtubule ends matched. Only the "
                    f"surest {c.get('pairs') or 0} of its {c['weak_from']} joins were kept. Look "
                    "at them in Amira.",
                    "why": "So few matching ends can be real: few microtubules cross here. The "
                    "placement is very likely right, as a wrong one joins under 10%. But a join "
                    "is wrong more often at such a cut: about 1 in 10 of those kept.",
                }
            )
        elif c.get("image_flagged"):
            confirmed.append(c)
    if confirmed:
        lo = min(_pct(c.get("match")) or 0 for c in confirmed)
        hi = max(_pct(c.get("match")) or 0 for c in confirmed)
        span = f"{lo}%" if lo == hi else f"{lo}–{hi}%"
        where = _join_words([c["label"] for c in confirmed])
        checked.append(
            {
                "bold": f"Rotation at {plural(len(confirmed), 'cut')}",
                "rest": f" ({where}): the image step was unsure of its direction; the "
                f"microtubules confirmed it, {span} of ends matched.",
            }
        )

    # Joins across a missing section.
    weak, drawn, unmeasured, need = _gap_joins(record, names)
    if weak:
        to_check.append(
            {
                "what": f"{plural(len(weak), 'join')} across a skipped section "
                f"{'shows' if len(weak) == 1 else 'show'} no microtubule in the image",
                "where": "Marked RefineJoin 3 in the graph. Look at them in Amira:",
                "table": {
                    "head": ["Join", "Across", f"Match (needs {need:.2f})"],
                    "rows": [[w["join"], w["across"], w["match"]] for w in weak],
                    "num": [False, False, True],
                },
                "why": "Each joins a microtubule that ends in one section to one that starts "
                "two sections later, with nothing traced in between. Along the straight line "
                "between them the image did not show a microtubule, so the line was left "
                "straight. The join may still be right: the microtubule can be faint or hidden "
                "there.",
            }
        )
    if drawn:
        checked.append(
            {
                "bold": f"{plural(drawn, 'join')} across a skipped section",
                "rest": " drawn along the microtubule in the image.",
            }
        )
    if unmeasured:
        checked.append(
            {
                "bold": f"{plural(unmeasured, 'join')} across a skipped section",
                "rest": " left straight: the image there could not be measured.",
            }
        )

    # The crossing guard.
    for c, rec in zip(cuts, rec_cuts, strict=False):
        counts = _guard_counts(rec)
        if counts["refused"]:
            to_check.append(
                {
                    "what": f"{c['label']}: {plural(counts['refused'], 'join')} refused by the "
                    "crossing guard",
                    "where": "Both ends were left free. The record names them.",
                    "why": "Joined, the two microtubules would have crossed a parallel "
                    "neighbour, which real microtubules do not do. One of the two pairings is "
                    "wrong, and the guard could not tell which, so it joined neither.",
                }
            )
        if counts["swapped"] or counts["reassigned"]:
            checked.append(
                {
                    "bold": f"{c['label']}: crossing guard",
                    "rest": f" {_guard_text({**counts, 'refused': 0})}, so no two joins cross.",
                }
            )

    # Pose rescues, scale gates, warps kept off.
    checked += [_rescue_item(r) for r in f.get("rescues", [])]
    checked += [
        {
            "bold": f"{g['label']}: stretch dropped",
            "rest": f": the microtubules matched better without the image step's stretch "
            f"({_pct(g['match_full'])}% with it, {_pct(g['match_without'])}% without).",
        }
        for g in f.get("scale_gates", [])
    ]
    checked += [
        {
            "bold": f"{r['label']}: placement refitted",
            "rest": f": fitted again on its own joins, the cut joined {_pct(r['after'])}% of its "
            f"microtubule ends ({_pct(r['before'])}% before).",
        }
        for r in f.get("refits", [])
    ]
    checked += [
        {
            "bold": f"{c['label']}: warp softened",
            "rest": f": it passed the twist check after following {c['warp_softened']} "
            f"join{'' if c['warp_softened'] == 1 else 's'} less closely; those joins stay "
            "joined.",
        }
        for c in cuts
        if c.get("warp_softened")
    ]
    checked += [
        {
            "bold": f"{c['label']}: warp left out",
            "rest": ": it was too twisty to apply to the volume; the volume keeps the "
            "rotation and shift there.",
        }
        for c in cuts
        if c.get("chained") and c.get("warp_ok") is False and not c.get("warp_check")
    ]
    checked += [
        {
            "bold": f"{c['label']}: warp left out",
            "rest": f": the faces agreed better with the rotation and shift alone "
            f"({c['warp_check']['pose']:.3f} against {c['warp_check']['warp']:.3f} with the "
            "warp), so the volume and the graph keep the rotation and shift there"
            + ("; its joins stay joined." if c.get("chained") else "."),
        }
        for c in cuts
        if c.get("warp_check") and not c["warp_check"].get("kept", True)
    ]

    # The image fill.
    fill = f.get("image_fill") or {}
    outcomes = fill.get("outcomes")
    if outcomes:
        used = sum(1 for o in outcomes if o == "filled")
        others: dict[str, int] = {}
        for o in outcomes:
            if o and o != "filled":
                others[o] = others.get(o, 0) + 1
        rest = f" used at {used} of {len(outcomes)} cuts"
        if others:
            parts = ", ".join(f"{v} {k}" for k, v in others.items())
            follow = "the rotation and shift" if image_only else "the microtubule warp"
            # cuts not filled without an applied microtubule warp keep the rotation and shift
            bare = sum(
                1
                for o, c in zip(outcomes, cuts, strict=False)
                if o != "filled" and c.get("warp_ok") is False
            )
            if bare and not image_only:
                follow += f", or the rotation and shift alone at {bare} of them"
            rest += f"; at the other {len(outcomes) - used} the volume follows {follow} ({parts})"
        checked.append({"bold": "Image fill", "rest": rest + "."})

    # Every warning the run wrote.
    to_check += [{"what": w, "where": "", "warning": True} for w in journal.warnings]

    # Every item has every field the page reads.
    to_check = [{"where": "", "table": None, "why": None, "warning": False, **i} for i in to_check]
    nc, nk = len(to_check), len(checked)
    if nc:
        sub = f"{plural(nc, 'thing')} to check."
        if nk:
            sub += f" {nk} more the run checked itself."
    else:
        sub = "Nothing to check." + (
            f" {plural(nk, 'thing')} the run checked itself." if nk else ""
        )
    return {"headline": headline, "sub": sub, "to_check": to_check, "checked": checked}


def _rescue_item(r: dict) -> dict:
    """One pose rescue in the run's own checks."""
    source, shift = r["source"], r["shift_um"]
    if shift is None:
        return {
            "bold": f"{r['label']} turned by {r['mt_deg']:+.1f}°",
            "rest": f": the image step's {r['image_deg']:+.1f}° matched "
            f"{_pct(r['image_match'])}% of ends; the microtubules' rotation matched "
            f"{_pct(r['mt_match'])}%, so it was used.",
        }
    if source == "image + shift":
        bold = f"{r['label']} shifted by {shift:.1f} µm"
        what = "the shift where most microtubule ends meet"
    else:
        bold = f"{r['label']} turned by {r['mt_deg']:+.1f}° and shifted by {shift:.1f} µm"
        what = "the microtubules' rotation, with the shift where most ends meet,"
    return {
        "bold": bold,
        "rest": f": the image step's pose joined {_pct(r['image_match'])}% of ends; {what} "
        f"joined {_pct(r['mt_match'])}%, so it was used.",
    }


def _stack(journal, seams, record: dict | None) -> dict | None:
    f = journal.facts
    counts = None if seams is None else seams.section_counts()
    sections = f.get("sections")
    if not counts or not sections or f.get("mode") == "image-only":
        return None
    cuts = f.get("cuts") or []
    rec_cuts = (record or {}).get("interfaces") or []
    keys = ("neighbour", "skip", "none", "removed")
    labels = {
        "neighbour": "joined to a neighbouring section",
        "skip": "joined across a skipped section",
        "none": "not joined",
        "removed": "removed by the clean-up",
    }
    totals = [sum(c[k] for k in keys) for c in counts]
    top = max(max(totals), 1)
    rows = []
    for i, (s, c) in enumerate(zip(sections, counts, strict=True)):
        segs = [
            {
                "key": k,
                "n": c[k],
                "w": f"{100 * c[k] / top:.2f}",
                "label": c[k] / top > 0.09,
                "title": f"{s['name']}: {c[k]} {labels[k]}",
            }
            for k in keys
            if c[k]
        ]
        rows.append({"kind": "sec", "name": s["name"], "segs": segs, "total": totals[i]})
        if i < len(cuts):
            cut = cuts[i]
            rec = rec_cuts[i] if i < len(rec_cuts) else None
            joined = len(rec["joins"]) if rec else (cut.get("pairs") or 0)
            refused = _guard_counts(rec)["refused"]
            good = bool(cut.get("chained")) and not refused and not cut.get("weak_from")
            text = (
                f"{joined} across the cut, {_pct(cut.get('match')) or 0}% of ends matched"
                if cut.get("chained")
                else f"not joined, {_pct(cut.get('match')) or 0}% of ends matched"
            )
            if refused:
                text += f", {plural(refused, 'join')} refused by the crossing guard"
            rows.append({"kind": "cut", "good": good, "text": text})
    ends = [sections[0]["name"], sections[-1]["name"]] if len(sections) > 1 else []
    cut = [(s["name"], s["outside_volume"]) for s in sections if s.get("outside_volume")]
    outside = (
        "Points traced outside their own volume, where the tomogram has no data, were removed "
        "before stitching: "
        + "; ".join(
            f"{name}: {plural(o['points'], 'point')}, {plural(o['cut'], 'microtubule')} cut"
            + (f", {o['rejoined']} joined back along the face" if o.get("rejoined") else "")
            + (f", {o['removed']} wholly outside removed" if o.get("removed") else "")
            for name, o in cut
        )
        + "."
        if cut
        else None
    )
    return {
        "outside": outside,
        "rows": rows,
        "removed": any(c["removed"] for c in counts),
        "table": [
            [s["name"], totals[i], c["neighbour"], c["skip"], c["none"], c["removed"]]
            for i, (s, c) in enumerate(zip(sections, counts, strict=True))
        ],
        "ends": ends,
    }


def _cut_rows(journal, record: dict | None) -> list[dict]:
    f = journal.facts
    rec_cuts = (record or {}).get("interfaces") or []
    fill = f.get("image_fill") or {}
    outcomes = fill.get("outcomes") or []
    image_only = f.get("mode") == "image-only"
    rows = []
    for i, c in enumerate(f.get("cuts") or []):
        rec = rec_cuts[i] if i < len(rec_cuts) else None
        if image_only:
            joined = None
        elif rec is not None:
            joined = len(rec["joins"])
        else:
            joined = c.get("pairs")
        if c.get("warp_ok") is None:
            warp = "none (no microtubules)" if image_only else "–"
        else:
            warp = "applied" if c["warp_ok"] else "too twisty, left out"
            if c.get("warp_check") and not c["warp_check"].get("kept", True):
                warp = "left out: faces agree better without it"
        fill_text = outcomes[i] if i < len(outcomes) and outcomes[i] else fill.get("reason") or "–"
        rows.append(
            {
                "label": c["label"],
                "joined": joined,
                "match": _pct(c.get("match")),
                "rotation": None if c.get("rotation_deg") is None else f"{c['rotation_deg']:+.1f}°",
                "warp": warp,
                "fill": fill_text,
                "guard": "–" if image_only else _guard_text(_guard_counts(rec)),
            }
        )
    return rows


def _graph(journal, seams, record: dict | None) -> dict | None:
    numbers = None if seams is None else seams.graph_numbers()
    if not numbers:
        return None
    n_sec = len(journal.facts.get("sections") or [])
    lead = f"{plural(numbers['filaments'], 'filament')} and {plural(numbers['points'], 'point')}."
    if n_sec > 1 and journal.facts.get("mode") != "image-only":
        lead += (
            f" {plural(numbers['across'], 'filament')} "
            f"{'is' if numbers['across'] == 1 else 'are'} joined across at least one cut; "
            f"{numbers['through_all']:,} {'runs' if numbers['through_all'] == 1 else 'run'} "
            f"through all {n_sec} sections."
        )
    refine = (record or {}).get("refine")
    before = after = None
    if refine:
        st, en = refine.get("start") or {}, refine.get("end") or {}
        before = []
        if st.get("threshold_A") is not None:
            before.append(
                f"{plural(int(st.get('smoothed_points', 0)), 'point')} smoothed (jerks over "
                f"{float(st['threshold_A']):.0f} Å)"
            )
        removed = [
            plural(len(st.get("copies", [])), "exact copy", "exact copies"),
            plural(len(st.get("short", [])), "very short piece"),
            plural(len(st.get("overlaps", [])), "piece") + " lying on another",
        ]
        if any(len(st.get(k, [])) for k in ("copies", "short", "overlaps")):
            before.append(_join_words(removed) + " removed")
        else:
            before.append(
                "Nothing removed: no copies, very short pieces or pieces lying on another"
            )
        if st.get("break_joins"):
            before.append(plural(len(st["break_joins"]), "tracing break") + " joined")
        after = [plural(len(en.get("break_joins", [])), "tracing break") + " joined"]
        names = [x["name"] for x in journal.facts.get("sections", [])]
        weak, drawn, unmeasured, _ = _gap_joins(record, names)
        n_gap = len(en.get("gap_joins", []))
        if n_gap:
            bits = [f"{drawn} drawn along the microtubule", f"{len(weak)} left straight and marked"]
            if unmeasured:
                bits.append(f"{unmeasured} not measured")
            after.append(f"{plural(n_gap, 'join')} across a skipped section: {', '.join(bits)}")
        else:
            after.append("No joins across a skipped section")
        after.append(
            f"{plural(int(en.get('smoothed_points', 0)), 'point')} smoothed near the joints"
        )
        n_short, n_over = len(en.get("short", [])), len(en.get("overlaps", []))
        if n_short or n_over:
            after.append(
                f"{plural(n_short, 'short chain')} and {plural(n_over, 'chain')} lying on "
                "another removed"
            )
        else:
            after.append("No short or overlapping chains removed")
    return {"lead": lead, "before": before, "after": after}


def _files(journal, written: dict | None, folder: str | None, seams) -> dict | None:
    if not folder or not os.path.isdir(folder):
        return None
    facts = journal.facts
    started = journal.started_at - 2.0
    numbers = None if seams is None else seams.graph_numbers()
    about = {
        "stitch_record.json": "every decision, for scripts",
        "stitch_log.txt": "the full step-by-step log",
        "stitch_report.html": "this page",
    }
    vol = facts.get("volume")
    if vol:
        z, y, x = vol["shape"]
        text = f"{z:,} × {y:,} × {x:,} voxels of {vol['px']:g} Å"
        about["stitched_volume.am"] = about["stitched_volume.mrc"] = text
    if numbers:
        text = f"{plural(numbers['filaments'], 'filament')}, {plural(numbers['points'], 'point')}"
        about["stitched_spatialGraph.am"] = about["stitched_model.mod"] = text
    rows, earlier = [], []
    for name, what in OUTPUT_FILES:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if os.path.getmtime(path) < started:
            earlier.append(name)
            continue
        rows.append(
            {
                "what": what,
                "name": name,
                "size": size(os.path.getsize(path)),
                "about": about.get(name, ""),
            }
        )
    earlier += [n for n in journal.previous_files if os.path.isfile(os.path.join(folder, n))]
    note = None
    if earlier:
        note = (
            "The folder also holds files of an earlier run, older than this one: "
            + ", ".join(earlier)
            + "."
        )
    return {"folder": folder, "rows": rows, "note": note}


def _leaf_steps(journal) -> list:
    """The steps for the chart's bands: main steps, a main step with parts replaced by them."""
    out = []
    steps = journal.steps
    for i, s in enumerate(steps):
        if s.sub:
            continue
        subs = []
        for t in steps[i + 1 :]:
            if not t.sub:
                break
            subs.append(t)
        out.extend(subs or [s])
    return out


def _time(journal) -> dict | None:
    main = [s for s in journal.steps if not s.sub and s.end is not None]
    if not main:
        return None
    total = journal.now() if journal.status == "running" else max(s.end for s in main)
    longest = max(main, key=lambda s: s.end - s.start)
    tmax = max(s.end - s.start for s in main) or 1.0
    share = 100 * (longest.end - longest.start) / max(total, 1e-9)
    return {
        "lead": f"{longest.title} took the longest: {duration(longest.end - longest.start)} of "
        f"the run's {duration(total)} ({share:.0f}%).",
        "rows": [
            {
                "name": s.title,
                "secs": f"{s.end - s.start:.1f} s",
                "w": f"{100 * (s.end - s.start) / tmax:.1f}",
            }
            for s in main
        ],
        "total": duration(total),
    }


def _resources(journal, monitor) -> dict | None:
    if monitor is None or not monitor.samples:
        return None
    s = monitor.summary()
    leaves = [st for st in _leaf_steps(journal) if st.end is not None]
    if not leaves:
        return None
    per = monitor.per_step([(st.title, st.start, st.end) for st in leaves])
    peak_step = next(
        (st.title for st in leaves if st.start <= s["peak_t"] <= st.end), leaves[-1].title
    )
    device = journal.facts.get("device_name") or journal.facts.get("device") or "cpu"
    summary = [
        (
            "Memory",
            f"{s['peak_mem'] / GB:.1f} GB at most",
            f"of {s['ram'] / GB:.0f} GB in this computer; highest during: "
            f"{peak_step[0].lower() + peak_step[1:]}",
        ),
        (
            "Processor",
            f"{s['cores']:.1f} cores busy on average",
            f"of {s['cpu_count']}; {duration(s['cpu_s'])} of processor time in "
            f"{duration(s['wall_s'])}",
        ),
        (
            "Graphics card",
            f"{s['gpu_peak'] / GB:.1f} GB at most" if s["gpu_peak"] is not None else "not used",
            device if s["gpu_peak"] is not None else "the run computed on the processor",
        ),
        (
            "Disk",
            f"read {s['read'] / GB:.1f} GB, wrote {s['written'] / GB:.1f} GB",
            (
                f"{s['drive_free'] / GB:.0f} GB left on the output drive"
                if s["drive_free"] is not None
                else ""
            ),
        ),
    ]
    rows = [
        {
            "name": st.title,
            "secs": f"{st.end - st.start:.1f} s",
            "mem": f"{p['mem'] / GB:.1f} GB",
            "cores": f"{p['cores']:.1f}",
            "read": f"{p['read'] / GB:.2f} GB",
            "written": f"{p['written'] / GB:.2f} GB",
            "gpu": "–" if p["gpu"] is None else f"{p['gpu'] / GB:.2f} GB",
        }
        for st, p in zip(leaves, per, strict=True)
    ]
    heavy = max(zip(leaves, per, strict=True), key=lambda sp: sp[0].end - sp[0].start)
    lead = (
        f"{heavy[0].title} took the longest and wrote {heavy[1]['written'] / GB:.1f} GB to the "
        f"disk. The run used at most {s['peak_mem'] / GB:.1f} GB of memory."
    )
    series = monitor.series()
    return {
        "lead": lead,
        "summary": summary,
        "rows": rows,
        "note": "Memory and processor time are those of all pandorica processes together: "
        "the main one and its worker processes. Disk numbers are the bytes these processes "
        "read and wrote, as the operating system counts them.",
        "data": {
            "duration": (end := max(series["t"][-1] if series["t"] else 0.0, leaves[-1].end)),
            "ticks": time_ticks(end),
            "steps": [
                {
                    "name": st.title,
                    "short": SHORT.get(st.key, st.title),
                    "t0": st.start,
                    "t1": st.end,
                }
                for st in leaves
            ],
            "series": series,
            "summary": {"cores": s["cpu_count"]},
        },
    }


def _header(journal) -> dict:
    f = journal.facts
    now = time.time()
    head = {
        "title": f.get("stack") or "Stitch",
        "version": version,
        "when": day_and_time(journal.started_at),
        "updated": clock(now),
        "status": journal.status,
        "took": None,
        "running": None,
        "failure": None,
        "refresh": journal.status == "running",
    }
    if journal.status == "running":
        step = journal.current_step()
        head["running"] = {
            "step": step.title if step else "starting",
            "since": clock(journal.started_at + (step.start if step else 0.0)),
        }
    else:
        head["took"] = duration(journal.now())
    if journal.failure:
        fail = journal.failure
        if fail["step"]:
            where = f"during {fail['step'][0].lower()}{fail['step'][1:]}"
            if fail.get("sub"):
                where += f" ({fail['sub']})"
        elif fail.get("after"):
            where = f"after {fail['after'][0].lower()}{fail['after'][1:]}"
        else:
            where = "before the first step"
        how = {
            "stopped by the user": "Stopped with Ctrl-C",
            "stopped by the system": "Stopped by the system",
        }.get(fail["status"], "Did not finish")
        head["failure"] = {
            "headline": f"{how}: stopped {where}.",
            "error": f"{fail['type']}: {fail['message']}" if fail["message"] else fail["type"],
            "notes": fail["notes"],
            "traceback": fail["traceback"],
        }
    return head


def _details(journal) -> dict:
    f = journal.facts
    log_text = ""
    if journal.path and os.path.isfile(journal.path):
        with open(journal.path, encoding="utf-8", errors="replace") as fh:
            log_text = fh.read()
    return {
        "settings": f.get("settings") or [],
        "environment": f.get("environment") or [],
        "image_lines": f.get("image_lines") or [],
        "poses": f.get("poses") or [],
        "log": log_text,
    }


def verdict(journal, record: dict | None) -> dict | None:
    """The page's verdict: its headline, the things to check and the things the run checked
    itself. The command shows it again at the end of the run, in the terminal."""
    return _verdict(journal, record)


def build_view(journal, monitor=None, seams=None, record=None, written=None, folder=None) -> dict:
    """Everything the page shows, as plain data (see the module's description)."""
    # A keeper that failed is not read at all: what it holds may be partial.
    live = seams if seams is not None and seams.enabled else None
    seam_data = None
    if live is not None:
        data = seams.seam_data()
        if data["seams"]:
            seam_data = data
    pictures = bool(seam_data) and any(s["a"] and s["b"] for s in seam_data["seams"])
    return {
        "head": _header(journal),
        "verdict": _verdict(journal, record),
        "stack": _stack(journal, live, record),
        "cuts": _cut_rows(journal, record),
        "image_only": journal.facts.get("mode") == "image-only",
        "seams": seam_data,
        "pictures": pictures,
        "face_slices": getattr(seams, "face_slices", 9),
        "graph": _graph(journal, live, record),
        "files": _files(journal, written, folder or journal.folder, seams),
        "time": _time(journal),
        "resources": _resources(journal, monitor),
        "details": _details(journal),
        "citation": "Kiewisz, R. pandorica: analytical tools for electron microscopy (2026), "
        "https://github.com/pandorica-scientific/pandorica.",
    }


def load_record(path: str | None) -> dict | None:
    """The record a run wrote, or ``None`` when it has none (yet)."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None
