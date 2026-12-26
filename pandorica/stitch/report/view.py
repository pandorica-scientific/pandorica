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
from collections import Counter
from collections.abc import Sequence

from pandorica._version import version
from pandorica.stitch.matching.joins import MIN_FRAME_JOINS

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
_GRAPH = "stitched_spatialGraph.am"
# Files a stitch run writes into its output folder, in the order the page lists them.
OUTPUT_FILES = (
    ("stitched_volume.am", "Stitched volume"),
    ("stitched_volume.mrc", "Stitched volume"),
    (_GRAPH, "Stitched graph"),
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
    "faces": "Faces",
    "cuts": "Placing and joining",
    "image-only": "Rotation and shift",
    "image-fill": "Fill",
    "export": "Export",
    "merge": "Merge",
    "warp-volume": "Warping the sections, writing the volume",
    "finish-volume": "Finish",
    "graph": "Graph",
}
# How a cut came out, in the words of the page: the mark and the colour each state has.
_STATES = {
    "joined": ("✓", "good"),
    "few sure joins": ("!", "check"),
    "not joined": ("!", "check"),
    "NOT PLACED": ("✗", "bad"),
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


# --------------------------------------------------------------------------------------------- #
# parts of the page
# --------------------------------------------------------------------------------------------- #
def _state(cut: dict) -> dict | None:
    """How a cut came out, with its mark and colour; ``None`` without microtubules."""
    if cut["placed"] is None:
        return None
    if not cut["placed"]:
        text = "NOT PLACED"
    elif not cut["chained"]:
        text = "not joined"
    else:
        text = "few sure joins" if cut["few"] else "joined"
    mark, tone = _STATES[text]
    return {"text": text, "mark": mark, "tone": tone}


def _join_counts(facts: dict, record: dict | None) -> list[tuple[int, int]]:
    """How many sure and possible joins each cut has: those of the record once it is written (the
    clean-up after the joins can take some out), else those the cuts were joined with."""
    if record:
        return [(len(e["joins"]), len(e["possible"])) for e in record["interfaces"]]
    return [(c["sure"], c["possible"]) for c in facts["cuts"]]


def _written_now(journal, folder: str | None, name: str) -> bool:
    """Whether this run (not an earlier one into the same folder) wrote the file ``name``."""
    path = os.path.join(folder or "", name)
    if not folder or not os.path.isfile(path):
        return False
    return os.path.getmtime(path) >= journal.started_at - 2.0  # a drive may round the time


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


def _cuts_to_check(cuts: list[dict], counts: list[tuple[int, int]]) -> list[dict]:
    """The cuts to look at: first the sections that were not placed, then the cuts placed with
    few sure joins or none."""
    lost, thin = [], []
    for cut, (sure, possible) in zip(cuts, counts, strict=True):
        if not cut["placed"]:
            lost.append(
                {
                    "what": f"{cut['label']}: the section could not be placed",
                    "where": "Neither the microtubule ends nor the images, where there are any, "
                    "show where it lies. Its position, and that of every section above it, is a "
                    "guess, and no microtubule is joined across the cut.",
                    "why": "This happens when a section is missing from the stack, out of order or "
                    "upside down, or when few microtubules cross the cut and the two faces look "
                    "different.",
                }
            )
        elif not cut["chained"]:
            thin.append(
                {
                    "what": f"{cut['label']}: no sure join",
                    "where": f"{plural(possible, 'possible join')}, and no microtubule is joined "
                    "across the cut. Look at this seam.",
                    "why": "The section was placed, but no microtubule surely continues across the "
                    "cut. That can be real, where few microtubules cross. The seam picture shows "
                    "the ends of the possible joins.",
                }
            )
        elif cut["few"]:
            thin.append(
                {
                    "what": f"{cut['label']}: few sure joins",
                    "where": f"{plural(sure, 'sure join')} and {possible:,} possible. Look at this "
                    "seam.",
                    "why": f"The section was placed, but fewer than {MIN_FRAME_JOINS} microtubules "
                    "surely continue across the cut: too few to bend the section onto the one "
                    "below. That can be real, where few microtubules cross. The seam picture shows "
                    "the ends of the possible joins.",
                }
            )
    return lost + thin


def _possible_item(journal, record: dict | None, n: int) -> dict:
    """The possible joins in the run's own checks."""
    rest = ". Each may be right, but is not sure, and does not shape the stitch."
    if _written_now(journal, journal.folder, _GRAPH):
        rest += " In the graph each is a segment of its own, by level in the label group Joins."
    elif record:
        rest += " All are listed in the record."
    return {"bold": plural(n, "possible join"), "rest": rest}


def _fill_item(outcomes: list, cuts: list[dict], image_only: bool) -> dict:
    """The image fill in the run's own checks: where it was used, what the volume follows
    elsewhere and why."""
    used = sum(1 for o in outcomes if o == "filled")
    rest = f" used at {used} of {len(outcomes)} cuts"
    lost = sum(1 for o in outcomes if o == "section not placed")
    if lost:
        rest += f", and not tried at {lost} where the section could not be placed"
    others = [
        (o, c)
        for o, c in zip(outcomes, cuts, strict=True)
        if o not in ("filled", "section not placed")
    ]
    if others:
        # A cut with few sure joins has no warp of its own.
        bare = 0 if image_only else sum(1 for _, c in others if c["few"])
        alone = "the rotation, shift and stretch alone"
        if image_only:
            follow = "the rotation and shift"
        elif bare == len(others):
            follow = alone
        else:
            follow = "the warp of the sure joins"
            if bare:
                follow += f", or {alone} at {bare} of them"
        why = ", ".join(f"{n} {o}" for o, n in Counter(o for o, _ in others).items())
        rest += f"; at the other {len(others)} the volume follows {follow} ({why})"
    return {"bold": "Image fill", "rest": rest + "."}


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

    if n == 0:
        headline = "One section: nothing to join."
    elif image_only:
        headline = f"{plural(n, 'cut')} aligned from the images."
        to_check += [
            {
                "what": f"{c['label']}: the rotation comes from the images alone",
                "where": "The image step was unsure of its direction, and there are no "
                "microtubules to confirm it. Look at this seam.",
            }
            for c in cuts
            if c.get("image_flagged")
        ]
    else:
        joined = sum(1 for c in cuts if c["chained"])
        headline = (
            f"All {plural(n, 'cut')} joined." if joined == n else f"{joined} of {n} cuts joined."
        )
        counts = _join_counts(f, record)
        to_check += _cuts_to_check(cuts, counts)
        n_possible = sum(possible for _, possible in counts)
        if n_possible:
            checked.append(_possible_item(journal, record, n_possible))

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

    outcomes = (f.get("image_fill") or {}).get("outcomes")
    if outcomes:
        checked.append(_fill_item(outcomes, cuts, image_only))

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


def _stack(journal, seams, record: dict | None) -> dict | None:
    f = journal.facts
    counts = None if seams is None else seams.section_counts()
    sections = f.get("sections")
    if not counts or not sections or f.get("mode") == "image-only":
        return None
    cuts = f.get("cuts") or []
    joins = _join_counts(f, record) if cuts else []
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
            sure, possible = joins[i]
            text = (
                f"{plural(sure, 'sure join')}, {possible:,} possible"
                if cuts[i]["placed"]
                else "its position is a guess"
            )
            rows.append({"kind": "cut", "state": _state(cuts[i]), "text": text})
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
    cuts = f.get("cuts") or []
    fill = f.get("image_fill") or {}
    outcomes = fill.get("outcomes") or [fill.get("reason")] * len(cuts)
    # Without microtubules there are no joins to count.
    counted = bool(cuts) and f.get("mode") != "image-only"
    joins = _join_counts(f, record) if counted else [(None, None)] * len(cuts)
    rows = []
    for c, (sure, possible), filled in zip(cuts, joins, outcomes, strict=True):
        turn = None if c["rotation_deg"] is None else f"{c['rotation_deg']:+.1f}°"
        if turn and c["placed"] is False:
            turn += " (a guess)"
        rows.append(
            {
                "label": c["label"],
                "sure": sure,
                "possible": possible,
                "state": _state(c),
                "rotation": turn or "–",
                "fill": filled or "–",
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
        n_lost = len(en.get("removed_possible", []))
        if n_lost:
            after.append(
                f"{plural(n_lost, 'possible join')} dropped: an end was on a removed chain"
            )
    return {"lead": lead, "before": before, "after": after}


def _files(journal, folder: str | None, seams) -> dict | None:
    if not folder or not os.path.isdir(folder):
        return None
    facts = journal.facts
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
        about[_GRAPH] = about["stitched_model.mod"] = text
        if numbers["possible"]:
            about[_GRAPH] += f", and {plural(numbers['possible'], 'possible join')}"
    rows, earlier = [], []
    for name, what in OUTPUT_FILES:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if not _written_now(journal, folder, name):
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
            for seam, cut in zip(data["seams"], journal.facts.get("cuts") or [], strict=False):
                seam["state"] = _state(cut)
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
        "files": _files(journal, folder or journal.folder, seams),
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
