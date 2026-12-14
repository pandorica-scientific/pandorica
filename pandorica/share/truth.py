# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The seam inspector's marks on a case bundle as a truth file: ``pandorica truth MARKS BUNDLE``.

A reviewer opens a bundle's stitched graph (``run/stitched_spatialGraph.am``) in the seam
inspector of ``napari_general`` and marks unconnected ends near the seams: ``connect`` (to a
partner vertex), ``real_end`` (no partner), ``not_traced`` (the microtubule goes on in the
image, but nothing was traced on the other side) or ``unsure``. :func:`marks_to_truth` turns
the marks into a truth file in the ``pandorica score`` format (:mod:`pandorica.stitch.score`),
its ends named as the stitch record names them, by default ``<bundle stem>.truth.json`` next to
the bundle, where ``pandorica bench`` reads it:

* ``connect`` to an end of the next section: a join ``[k, edge_a, end_a, edge_b, end_b]``
  (``a`` in section ``k``), once, also when it was marked from both ends;
* ``real_end``: an unmatched end ``[k, side, edge, end]``, ``k`` the cut at the mark's seam,
  ``side`` 0 for section ``k`` and 1 for section ``k + 1``;
* ``connect`` inside one section, ``not_traced`` and ``unsure``: listed under ``review``;
* a tip used twice (two partners, or a partner and ``real_end``): neither is kept, each is
  listed under ``review.skipped`` with the reason; likewise a join whose partner end carries
  its own mark, made by hand, that says something else, and every mark that cannot be read or
  placed.

**A vertex as (section, edge, end).** Each edge of the stitched graph is one chain made of
pieces of the sections' graphs: the runs of equal ``SectionIdx`` and ``PieceId`` (the original
Amira edge of each point, written by the track clean-up, so a chain may hold two pieces of one
section) or, in a graph without ``PieceId`` (``--no-refine-tracks``), the one piece per section
that the record's joins chain together, as the export chains them. Which end of its piece a
chain's tip is: where the tip piece meets the next piece of its chain, the record names that
piece's end (a join between sections, or the clean-up's join inside a section or across a
missing section); the tip is the piece's other end. A chain of one piece keeps its trace order
(the export turns only the pieces of chains across sections), so its first point is end 0.
Where the record names no such join, the piece's z profile against its trace in the section
graph decides (the export only shifts z); a piece that reads alike both ways is skipped. Every
tip piece is checked against the bundle's section graphs (``inputs/``, loaded as the run
loaded them).

The bundle and the marks file are not trusted: the bundle is read only through
:class:`~pandorica.share.bundle.Bundle`, the marks must have been made on the bundle's graph
(the SHA-1 of its vertices, as the inspector stores it), and every mark's kind, vertex and
partner are checked.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import stat
import tempfile
from pathlib import Path

import numpy as np

from pandorica.share.bundle import Bundle, redact_home

MARK_KINDS = ("connect", "real_end", "not_traced", "unsure")
GRAPH_ENTRY = "run/stitched_spatialGraph.am"
RECORD_ENTRY = "run/stitch_record.json"
SEAM_TOL_A = 0.1  # the marks file stores the seams' z rounded to 0.1 Å
END_TOL_A = 1.0  # a piece's z profile tells its ends apart only beyond this
_MAX_MARKS_BYTES = 256 * 1024 * 1024
_LOAD_OPTIONS = ("pixel_size", "force_pixel_size", "imod_objects")


def truth_path(bundle_path) -> Path:
    """``<bundle stem>.truth.json`` next to the bundle: where ``pandorica bench`` looks."""
    p = Path(bundle_path)
    return p.with_name(f"{p.stem}.truth.json")


def vertices_sha1(graph) -> str:
    """The graph's fingerprint as the seam inspector stores it: SHA-1 of its vertices."""
    return hashlib.sha1(np.ascontiguousarray(graph.vertices, dtype="<f8").tobytes()).hexdigest()


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _section_field(graph) -> np.ndarray:
    values = graph.point_int_fields.get("SectionIdx")
    if values is None or len(values) != len(graph.point_coordinates):
        raise ValueError(
            f"the bundle's {GRAPH_ENTRY} has no SectionIdx field for its points, so its ends "
            "cannot be placed in sections"
        )
    return np.asarray(values).astype(np.int64)


def graph_seams(graph) -> tuple[list[int], list[float]]:
    """The sections present and the seam z between neighbours, as the seam inspector finds
    them: the midpoint of the lower section's highest point and the upper one's lowest."""
    sec = _section_field(graph)
    z = graph.point_coordinates[:, 2]
    present = sorted(int(s) for s in np.unique(sec))
    seams = [
        float((z[sec == lo].max() + z[sec == hi].min()) / 2)
        for lo, hi in itertools.pairwise(present)
    ]
    return present, seams


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_marks(path) -> dict:
    """
    The marks file, its form checked: an object with ``graph`` (holding ``sha1_vertices``),
    ``settings`` and the list ``marks``. Each mark is checked later, on its own.

    :raises ValueError: the file cannot be read as a marks file of the seam inspector.
    """
    path = Path(path)
    try:
        if path.stat().st_size > _MAX_MARKS_BYTES:
            raise ValueError("it is larger than 256 MiB")
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"{path}: cannot read this marks file ({e})") from None
    problem = None
    if not isinstance(data, dict):
        problem = "not a JSON object"
    elif not isinstance(data.get("graph"), dict) or not isinstance(
        data["graph"].get("sha1_vertices"), str
    ):
        problem = "no fingerprint of its graph (graph.sha1_vertices)"
    elif not isinstance(data.get("settings"), dict):
        problem = "no settings"
    elif not isinstance(data.get("marks"), list):
        problem = "'marks' is not a list"
    if problem is not None:
        raise ValueError(f"{path} is not a marks file of the seam inspector: {problem}")
    return data


def _read_graph(data: bytes, folder: Path):
    from pandorica.io.amira import read_spatial_graph

    path = folder / "stitched_spatialGraph.am"
    with open(path, "xb") as f:
        f.write(data)
    return read_spatial_graph(str(path))


def _read_record(bundle: Bundle) -> dict:
    try:
        record = json.loads(bundle.read_bytes(RECORD_ENTRY))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"the bundle's {RECORD_ENTRY} cannot be read ({e})") from None
    sections = record.get("sections") if isinstance(record, dict) else None
    interfaces = record.get("interfaces") if isinstance(record, dict) else None
    ok = (
        isinstance(sections, list)
        and all(isinstance(s, str) for s in sections)
        and isinstance(interfaces, list)
        and len(interfaces) == max(0, len(sections) - 1)
        and all(isinstance(it, dict) for it in interfaces)
    )
    if not ok:
        raise ValueError(
            f"the bundle's {RECORD_ENTRY} does not list its sections and the cuts between them"
        )
    return record


def _load_options(record: dict) -> dict:
    """The options the run loaded the stack with (records from 1.12.0 on), checked."""
    opts = record.get("load_options") or {}
    if not isinstance(opts, dict):
        raise ValueError(f"the bundle's {RECORD_ENTRY}: load_options is not an object")
    out = {}
    for key in _LOAD_OPTIONS:
        value = opts.get(key)
        if value is None:
            continue
        if key == "imod_objects":
            if not isinstance(value, list) or not all(_whole(o) for o in value):
                raise ValueError(
                    f"the bundle's {RECORD_ENTRY}: imod_objects is not a list of numbers"
                )
            out[key] = tuple(value)
        elif not _number(value):
            raise ValueError(f"the bundle's {RECORD_ENTRY}: {key} is not a number")
        else:
            out[key] = float(value)
    return out


def section_pieces(bundle: Bundle, record: dict, folder: Path) -> dict[tuple[int, int], np.ndarray]:
    """
    Every piece of every section graph the bundle holds, as the run loaded them: ``inputs/``
    written to ``folder`` by file name only and loaded with the run's options, each volume's
    header stub opened from the bundle (:func:`~pandorica.share.replay.inputs_overlay`).

    :return: ``{(section, edge): points [n, 3]}`` in trace order (``edge`` the id the record
        uses: the Amira edge index, or the IMOD contour's).
    :raises ValueError: the inputs are not the record's sections, or cannot be loaded.
    """
    from pandorica.share.replay import inputs_overlay, write_inputs
    from pandorica.stitch.dataset import load_dataset
    from pandorica.stitch.geometry import id_groups

    stubs = write_inputs(bundle, folder)
    with inputs_overlay(bundle, stubs):
        ds = load_dataset(str(folder), **_load_options(record))
    if list(ds.names) != list(record["sections"]):
        raise ValueError(
            f"the bundle's inputs are the sections {', '.join(ds.names)}, its record names "
            f"{', '.join(record['sections'])}"
        )
    pieces = {}
    for k, s in enumerate(ds.sections):
        c = np.asarray(s.coords, dtype=float)
        if not len(c):
            continue
        ids = c[:, 0].astype(np.int64)
        for g in id_groups(ids):
            pieces[(k, int(ids[g[0]]))] = c[g, 1:4]
    return pieces


# --------------------------------------------------------------------------- #
# A vertex as (section, edge, end)
# --------------------------------------------------------------------------- #
def _entries(rows, n: int) -> list[tuple[int, ...]]:
    """The entries of a record list that are ``n`` whole numbers; others are left out."""
    if not isinstance(rows, list):
        return []
    return [tuple(r) for r in rows if isinstance(r, list) and len(r) == n and all(map(_whole, r))]


def record_junctions(record: dict) -> dict[frozenset, dict[tuple[int, int], int]]:
    """
    Every join the record names between two pieces: the joins between sections, and the track
    clean-up's joins inside a section (start and end steps) and across a missing section.

    :return: ``{frozenset((a, b)): {a: end_a, b: end_b}}``, ``a`` and ``b`` as ``(section,
        edge)``. A pair named twice with other ends is left out.
    """
    named = []
    for k, it in enumerate(record.get("interfaces") or []):
        for a, ea, b, eb in _entries(it.get("joins"), 4):
            named.append(((k, a), ea, (k + 1, b), eb))
    refine = record.get("refine") if isinstance(record.get("refine"), dict) else {}
    steps = [refine.get(step) for step in ("start", "end")]
    for step in (s for s in steps if isinstance(s, dict)):
        for k, a, ea, b, eb in _entries(step.get("break_joins"), 5):
            named.append(((k, a), ea, (k, b), eb))
    if isinstance(steps[1], dict):
        for ka, a, ea, kb, b, eb in _entries(steps[1].get("gap_joins"), 6):
            named.append(((ka, a), ea, (kb, b), eb))
    out: dict[frozenset, dict[tuple[int, int], int]] = {}
    clash = set()
    for a, ea, b, eb in named:
        if a == b or ea not in (0, 1) or eb not in (0, 1):
            continue
        key, ends = frozenset((a, b)), {a: ea, b: eb}
        if out.get(key, ends) != ends:
            clash.add(key)
        out[key] = ends
    for key in clash:
        del out[key]
    return out


def _runs(sec: np.ndarray, piece: np.ndarray) -> list[tuple[int, int, tuple[int, int]]]:
    """``[(start, stop, (section, piece))]``: the runs of equal section and piece along one
    chain, the points the density step added (piece −1) left out."""
    if not len(sec):
        return []
    change = np.flatnonzero((sec[1:] != sec[:-1]) | (piece[1:] != piece[:-1])) + 1
    bounds = np.r_[0, change, len(sec)]
    return [
        (int(a), int(b), (int(sec[a]), int(piece[a])))
        for a, b in itertools.pairwise(bounds)
        if piece[a] >= 0
    ]


def _chained_pieces(graph, record: dict, pieces: dict, sec: np.ndarray) -> np.ndarray:
    """
    For a graph without ``PieceId``: each point's piece, from the record's joins chained as
    the export chains them (:func:`~pandorica.stitch.chain.chain_filaments`; the chains in
    order of their ids, those of one point left out), one piece per section and chain.

    :raises ValueError: the graph's chains are not those the record's joins make.
    """
    from pandorica.stitch.chain import chain_filaments

    n_sec = len(record["sections"])
    ids = [sorted(p for k, p in pieces if k == s) for s in range(n_sec)]
    interfaces = record["interfaces"]
    pairs = [[(a, b, 0.0) for a, _, b, _ in _entries(it.get("joins"), 4)] for it in interfaces]
    chained = [it.get("chained") is True for it in interfaces]
    id_map, _ = chain_filaments(ids, pairs, chained)
    by_chain: dict[int, dict[int, int]] = {}
    for (k, m), gid in id_map.items():
        by_chain.setdefault(gid, {})[k] = m  # one piece per section: checked below
    kept = sorted(
        g for g, ps in by_chain.items() if sum(len(pieces[(k, m)]) for k, m in ps.items()) > 1
    )
    nep = graph.num_edge_points.astype(np.int64)
    problem = None
    if len(kept) != len(nep):
        problem = f"the record's joins make {len(kept)} chains, the graph has {len(nep)}"
    out = np.full(len(sec), -1, dtype=np.int64)
    start = 0
    for e, n in enumerate(nep):
        if problem is not None:
            break
        part = slice(start, start + int(n))
        start += int(n)
        chain = by_chain[kept[e]]
        got = dict(zip(*np.unique(sec[part], return_counts=True), strict=True))
        want = {k: len(pieces[(k, m)]) for k, m in chain.items()}
        if {int(k): int(v) for k, v in got.items()} != want:
            problem = f"chain {e} does not hold the pieces the record's joins chain"
            break
        out[part] = [chain[int(k)] for k in sec[part]]
    if problem is not None:
        raise ValueError(
            f"the bundle's {GRAPH_ENTRY} has no PieceId field and its chains cannot be told "
            f"from the record: {problem}"
        )
    return out


def _end_by_z(z_from_tip: np.ndarray, trace_z: np.ndarray) -> int | None:
    """The end of the piece at the tip, from the z profile: 0 when the trace read from its end
    0 follows the run read from the tip, 1 when read from its end 1; ``None`` when both fit
    within :data:`END_TOL_A` of each other. ``z`` is only shifted on export."""
    from_0 = float(np.ptp(z_from_tip - trace_z))
    from_1 = float(np.ptp(z_from_tip - trace_z[::-1]))
    if abs(from_0 - from_1) <= END_TOL_A:
        return None
    return 0 if from_0 < from_1 else 1


def vertex_table(graph, record: dict, pieces: dict) -> dict[int, tuple[int, int, int] | str]:
    """
    What each vertex of the stitched graph is (see the module's docstring).

    :param graph: the stitched graph (:class:`~pandorica.io.amira.SpatialGraph`).
    :param record: the run's stitch record.
    :param pieces: :func:`section_pieces`.
    :return: ``{vertex: (section, edge, end)}``, or for a vertex that cannot be placed the
        reason, as a text.
    """
    n_sec = len(record["sections"])
    sec = _section_field(graph)
    piece = graph.point_int_fields.get("PieceId")
    if piece is None:
        piece = _chained_pieces(graph, record, pieces, sec)
    elif len(piece) != len(sec):
        raise ValueError(f"the bundle's {GRAPH_ENTRY}: PieceId does not cover every point")
    piece = np.asarray(piece).astype(np.int64)
    junctions = record_junctions(record)
    conn = np.asarray(graph.edge_connectivity, dtype=np.int64).reshape(-1, 2)
    nep = graph.num_edge_points.astype(np.int64)
    n_vertices = len(graph.vertices)
    degree = np.bincount(conn.ravel(), minlength=n_vertices)
    z = graph.point_coordinates[:, 2]
    table: dict[int, tuple[int, int, int] | str] = {}
    start = 0
    for e, n in enumerate(nep):
        part = slice(start, start + int(n))
        start += int(n)
        runs = _runs(sec[part], piece[part])
        for side in (0, 1):
            v = int(conn[e, side])
            if not 0 <= v < n_vertices:
                continue
            if degree[v] != 1:
                table[v] = "it is not the end of one chain"
                continue
            if n and piece[part][0 if side == 0 else -1] < 0:
                table[v] = "its chain ends on a point no piece was traced at"
                continue
            table[v] = _tip(runs, side, z[part], pieces, junctions, n_sec)
    for v in range(n_vertices):
        table.setdefault(v, "it is the end of no chain")
    return table


def _tip(runs, side: int, z, pieces, junctions, n_sec: int) -> tuple[int, int, int] | str:
    if not runs:
        return "its chain holds no traced piece"
    a, b, key = runs[0] if side == 0 else runs[-1]
    s, p = key
    if not 0 <= s < n_sec:
        return f"its section {s} is not a section of the stack"
    trace = pieces.get(key)
    if trace is None:
        return f"the bundle's section graph {s} has no edge {p}"
    if b - a != len(trace):
        return (
            f"its piece, edge {p} of section {s}, has {b - a} points in the stitched graph and "
            f"{len(trace)} in the section graph"
        )
    if len(runs) == 1:
        return (s, p, side)  # a chain of one piece keeps its trace order
    nxt = runs[1] if side == 0 else runs[-2]
    ends = junctions.get(frozenset((key, nxt[2])))
    if ends is not None:
        return (s, p, 1 - ends[key])
    run_z = z[a:b] if side == 0 else z[a:b][::-1]
    end = _end_by_z(run_z, trace[:, 2])
    if end is None:
        return (
            f"the record names no join of edge {p} of section {s} with the next piece of its "
            "chain, and its two ends read alike"
        )
    return (s, p, end)


# --------------------------------------------------------------------------- #
# Marks to truth
# --------------------------------------------------------------------------- #
def _mark_problem(m, n_vertices: int) -> str | None:
    """Why a mark cannot be used as it is, or ``None``."""
    if not isinstance(m, dict):
        return "the mark is not an object"
    v = m.get("vertex")
    if not _whole(v):
        return f"its vertex {v!r} is not a vertex number"
    if not 0 <= v < n_vertices:
        return f"vertex {v} is not a vertex of the graph ({n_vertices} vertices)"
    kind = m.get("mark")
    if not isinstance(kind, str) or kind not in MARK_KINDS:
        return f"unknown mark {kind!r}"
    if not _whole(m.get("section")):
        return f"its section {m.get('section')!r} is not a number"
    if kind != "connect" and not _whole(m.get("seam")):
        return f"its seam {m.get('seam')!r} is not a number"
    if kind == "connect":
        p = m.get("partner")
        if not isinstance(p, dict) or not _whole(p.get("vertex")) or not _whole(p.get("section")):
            return "a connect mark without its partner's vertex and section"
        if not 0 <= p["vertex"] < n_vertices:
            return f"partner {p['vertex']} is not a vertex of the graph"
        if p["vertex"] == v:
            return "the end is marked to connect to itself"
    return None


def convert(marks: dict, graph, record: dict, table: dict) -> dict:
    """
    The marks as truth: ``sections``, ``joins``, ``unmatched_ends`` and ``review``
    (``same_section``, ``not_traced``, ``unsure``, ``skipped``), by the rules of the module's
    docstring. A vertex marked twice keeps its last mark, as the seam inspector does.

    :param marks: :func:`read_marks`.
    :param table: :func:`vertex_table`.
    """
    n_vertices = len(graph.vertices)
    present, seams = graph_seams(graph)
    stored = marks["settings"].get("seams_A")
    seams_from_graph = (
        isinstance(stored, list)
        and len(stored) == len(seams)
        and all(_number(a) and abs(a - b) <= SEAM_TOL_A for a, b in zip(stored, seams, strict=True))
    )
    n_interfaces = len(record["interfaces"])
    joins: dict[tuple, set[int]] = {}  # truth item -> the vertices whose marks gave it
    unmatched: dict[tuple, set[int]] = {}
    join_pair: dict[tuple, tuple[int, int]] = {}  # join -> its two vertices
    same_section: dict[tuple, dict] = {}
    not_traced, unsure, skipped = [], [], []

    def skip(m, reason: str) -> None:
        d = m if isinstance(m, dict) else {}
        skipped.append(
            {
                "vertex": d.get("vertex") if _whole(d.get("vertex")) else None,
                "mark": d.get("mark") if isinstance(d.get("mark"), str) else None,
                "reason": reason,
            }
        )

    by_vertex: dict[int, dict] = {}
    for m in marks["marks"]:
        problem = _mark_problem(m, n_vertices)
        if problem is not None:
            skip(m, problem)
            continue
        if m["vertex"] in by_vertex:
            skip(by_vertex[m["vertex"]], f"a later mark of vertex {m['vertex']} replaces it")
        by_vertex[m["vertex"]] = m

    for v, m in by_vertex.items():
        kind, where = m["mark"], table[v]
        if isinstance(where, str):
            skip(m, f"vertex {v} cannot be placed: {where}")
            continue
        sec, edge, end = where
        if sec != m["section"]:
            skip(m, f"the marks file says section {m['section']}, the graph says {sec}")
            continue
        note = {"note": m["note"]} if isinstance(m.get("note"), str) and m["note"] else {}
        if kind == "connect":
            p = m["partner"]["vertex"]
            p_where = table[p]
            if isinstance(p_where, str):
                skip(m, f"partner {p} cannot be placed: {p_where}")
                continue
            p_sec, p_edge, p_end = p_where
            if p_sec != m["partner"]["section"]:
                skip(
                    m,
                    f"the marks file puts partner {p} in section {m['partner']['section']}, "
                    f"the graph in {p_sec}",
                )
                continue
            if p_sec == sec:
                key = tuple(sorted((v, p)))
                item = same_section.setdefault(
                    key,
                    {
                        "vertices": list(key),
                        "section": sec,
                        "ends": sorted([[edge, end], [p_edge, p_end]]),
                    },
                )
                item.update(note)
            elif abs(p_sec - sec) == 1:
                lo, hi = ((sec, edge, end, v), (p_sec, p_edge, p_end, p))
                if p_sec < sec:
                    lo, hi = hi, lo
                key = (lo[0], lo[1], lo[2], hi[1], hi[2])
                joins.setdefault(key, set()).add(v)
                join_pair[key] = (lo[3], hi[3])
            else:
                skip(m, f"partner {p} is in section {p_sec}, not next to section {sec}")
        elif kind == "real_end":
            i = m["seam"]
            if not seams_from_graph:
                skip(
                    m,
                    "the seams were given by hand, not found in the graph, so a seam is not a cut",
                )
                continue
            if not 0 <= i < len(seams):
                skip(m, f"seam {i} is not a seam of the graph ({len(seams)} seams)")
                continue
            lo_sec, hi_sec = present[i], present[i + 1]
            if hi_sec != lo_sec + 1 or not 0 <= lo_sec < n_interfaces:
                skip(m, f"seam {i} lies between sections {lo_sec} and {hi_sec}, not at one cut")
                continue
            if sec not in (lo_sec, hi_sec):
                skip(m, f"the end is in section {sec}, not next to seam {i}")
                continue
            unmatched.setdefault((lo_sec, int(sec == hi_sec), edge, end), set()).add(v)
        else:
            entry = {"vertex": v, "section": sec, "edge": edge, "end": end, "seam": m["seam"]}
            (not_traced if kind == "not_traced" else unsure).append({**entry, **note})

    _skip_tips_used_twice(joins, unmatched, skipped)
    _skip_contradicted_joins(joins, join_pair, by_vertex, skipped)
    return {
        "sections": list(record["sections"]),
        "joins": sorted(list(j) for j in joins),
        "unmatched_ends": sorted(list(u) for u in unmatched),
        "review": {
            "same_section": list(same_section.values()),
            "not_traced": not_traced,
            "unsure": unsure,
            "skipped": skipped,
        },
    }


def _skip_tips_used_twice(joins: dict, unmatched: dict, skipped: list) -> None:
    """A section tip may be used once: two partners, or a partner and "real end", leave every
    item on that tip out."""
    uses: dict[tuple, list] = {}
    for j in joins:
        uses.setdefault((j[0], j[1], j[2]), []).append(("join", j))
        uses.setdefault((j[0] + 1, j[3], j[4]), []).append(("join", j))
    for u in unmatched:
        uses.setdefault((u[0] + u[1], u[2], u[3]), []).append(("real_end", u))
    for tip, items in uses.items():
        if len(items) < 2:
            continue
        found = [(what, it, (joins if what == "join" else unmatched).get(it)) for what, it in items]
        clash = "; ".join(
            f"{'connect' if what == 'join' else 'real end'} by vertex "
            + ", ".join(map(str, sorted(vs)))
            for what, _, vs in found
            if vs is not None
        )
        reason = f"section {tip[0]} edge {tip[1]} end {tip[2]} is used twice: {clash}"
        for what, it, vs in found:
            if vs is None:  # already left out at another tip
                continue
            (joins if what == "join" else unmatched).pop(it)
            mark = "connect" if what == "join" else "real_end"
            skipped.extend({"vertex": v, "mark": mark, "reason": reason} for v in sorted(vs))


def _skip_contradicted_joins(joins: dict, join_pair: dict, by_vertex: dict, skipped: list) -> None:
    """A join whose end carries its own mark, made by hand, that says something else (not
    traced, unsure, or another partner) is left for review, not scored."""
    for j in list(joins):
        for u, other in (join_pair[j], join_pair[j][::-1]):
            mu = by_vertex.get(u)
            if mu is None or mu.get("auto") is True:
                continue
            if mu["mark"] == "connect" and mu["partner"]["vertex"] == other:
                continue
            said = (
                mu["mark"] if mu["mark"] != "connect" else f"connect to {mu['partner']['vertex']}"
            )
            reason = f"vertex {u}, its partner here, is marked '{said}' by hand"
            skipped.extend(
                {"vertex": v, "mark": "connect", "reason": reason} for v in sorted(joins.pop(j))
            )
            break


def _version() -> str:
    from pandorica import __version__

    return str(__version__)


def _check_out(out: Path, marks_path: Path, bundle_path: Path, force: bool) -> None:
    for other, what in ((marks_path, "the marks file"), (bundle_path, "the bundle")):
        if out.resolve() == other.resolve():
            raise ValueError(f"{out} is {what}: choose another truth file with --out")
    if (out.exists() or out.is_symlink()) and not force:
        raise FileExistsError(
            f"{out} exists: add --force to replace it, or choose another file with --out"
        )


def _write(out: Path, truth: dict, force: bool) -> None:
    """Write the truth file: a new file, or with ``force`` a new temporary file of its own
    (never one already there, nor a link) made whole on the disk and then renamed over ``out``."""
    text = json.dumps(truth, indent=1)
    if not force:
        with open(out, "x", encoding="utf-8") as f:
            f.write(text)
        return
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            with contextlib.suppress(OSError):  # mkstemp makes it the owner's only
                os.chmod(tmp, stat.S_IMODE(os.stat(out).st_mode))
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def marks_to_truth(marks_path, bundle_path, out=None, force: bool = False) -> dict:
    """
    Turn the seam inspector's marks on a case bundle's stitched graph into a truth file.

    :param marks_path: the marks file (``<stem>_seam_review.json``), made on the bundle's
        ``run/stitched_spatialGraph.am``.
    :param bundle_path: the case bundle (``pandorica_case_*.zip``).
    :param out: the truth file to write; default ``<bundle stem>.truth.json`` next to the
        bundle, where ``pandorica bench`` reads it.
    :param force: replace ``out`` when it exists; without it an existing file is refused.
    :return: what was written: the ``pandorica score`` truth format (``sections``, ``joins``,
        ``unmatched_ends``) plus ``made_from`` (the marks and bundle files with the home
        folder as ``~``, the graph's fingerprint, this version) and ``review``.
    :raises FileExistsError: ``out`` exists and ``force`` is not given.
    :raises ValueError: the marks were made on another graph; the marks file, the bundle or
        its record cannot be read as such; ``out`` is the marks file or the bundle.
    """
    marks_path, bundle_path = Path(marks_path), Path(bundle_path)
    out = truth_path(bundle_path) if out is None else Path(out)
    _check_out(out, marks_path, bundle_path, force)
    marks = read_marks(marks_path)
    with (
        Bundle(bundle_path) as bundle,
        tempfile.TemporaryDirectory(prefix="pandorica-truth-") as tmp,
    ):
        graph = _read_graph(bundle.read_bytes(GRAPH_ENTRY), Path(tmp))
        digest = vertices_sha1(graph)
        made_on = marks["graph"]
        if made_on["sha1_vertices"] != digest:
            raise ValueError(
                f"{marks_path.name} belongs to another graph: it was made on "
                f"{made_on.get('path')} ({made_on.get('n_vertices')} vertices), not on "
                f"{GRAPH_ENTRY} of {bundle_path.name} ({len(graph.vertices)} vertices)"
            )
        record = _read_record(bundle)
        inputs = Path(tmp) / "inputs"
        inputs.mkdir()
        pieces = section_pieces(bundle, record, inputs)
    table = vertex_table(graph, record, pieces)
    found = convert(marks, graph, record, table)
    truth = {
        "sections": found["sections"],
        "joins": found["joins"],
        "unmatched_ends": found["unmatched_ends"],
        "made_from": {
            "marks": redact_home(str(marks_path.absolute())),
            "bundle": redact_home(str(bundle_path.absolute())),
            "sha1_vertices": digest,
            "pandorica": _version(),
        },
        "review": found["review"],
    }
    _write(out, truth, force)
    return truth
