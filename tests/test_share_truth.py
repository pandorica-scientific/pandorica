# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``pandorica truth MARKS BUNDLE``: the seam inspector's marks on a bundle's stitched graph as a
truth file in the ``pandorica score`` format.

The cases are 256 px demo stacks whose graphs are changed so every kind of tip occurs: one
microtubule per section is traced top down (:data:`TURNED`), and in one stack one of them is
traced as two pieces of the middle section (:data:`SPLIT`). Stitched without their volumes, the
stacks are placed truly; with every pair cut from chaining (:data:`UNJOINED`) every end at a cut
stays unconnected, as a reviewer would find missed joins. What each end is comes from the
section graphs themselves (:func:`_end_at`), never from the code under test.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.io import volume
from pandorica.io.amira import read_segmented_points, read_spatial_graph, write_spatial_graph
from pandorica.share.bundle import Bundle
from pandorica.share.truth import marks_to_truth
from pandorica.stitch.score import load_truth, record_joins
from tests.share_helpers import run_case, small_stack
from tests.test_share_replay import _rewrite as _rewrite_bundle

WIDE = {"COLUMNS": "200"}
# Section -> the microtubule traced top down there (its end 0 at the section's top face).
TURNED = {0: 1, 1: 5, 2: 7}
# The middle section's microtubule 5 (traced top down) traced as two pieces: rows 0-11 keep edge
# 5 (the upper half), rows 12-24 become edge 23, the next edge of that section (the demo's gap
# microtubule, 23, is not traced there). The clean-up joins the two halves inside the section.
SPLIT = (1, 5, 23)
UNJOINED = {"cut_vertical_jog_rho": 1e-9}  # every pair cut from chaining: no join at any cut
NEAR_A = 600.0  # a tip within this of a seam (in z) is at that seam; half a section


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #
def _change_graph(path: Path, change) -> None:
    coords = read_segmented_points(str(path))
    write_spatial_graph(str(path), change(coords))


def _turn(edge: int):
    def change(c):
        rows = c[:, 0] == edge
        c[rows] = c[rows][::-1]
        return c

    return change


def _split(edge: int, new: int):
    def change(c):
        rows = np.flatnonzero(c[:, 0] == edge)
        upper = c[rows[12:]].copy()
        upper[:, 0] = new
        assert new == int(c[:, 0].max()) + 1
        return np.vstack([np.delete(c, rows[12:], axis=0), upper])

    return change


def _stack(demo: Path, folder: Path, split: bool) -> Path:
    """A copy of the 256 px demo stack ``demo`` in ``folder``, its graphs changed."""
    shutil.copytree(demo, folder)
    for k, m in TURNED.items():
        _change_graph(folder / f"sec{k + 1:02d}_spatialGraph.am", _turn(m))
    if split:
        k, m, new = SPLIT
        _change_graph(folder / f"sec{k + 1:02d}_spatialGraph.am", _split(m, new))
    return folder


def _graphs_only(stack: Path, folder: Path) -> Path:
    folder.mkdir()
    for p in stack.glob("*_spatialGraph.am"):
        shutil.copy2(p, folder / p.name)
    return folder


def _bundle(folder: Path, out: Path, **kw) -> Path:
    bundle = run_case(folder, out, share=True, **kw).bundle
    assert bundle is not None
    return bundle


@pytest.fixture(autouse=True)
def _nothing_left_installed():
    yield
    assert volume._overlay is None, "the bundle overlay was left installed"


@pytest.fixture(scope="module")
def split_cases(tmp_path_factory) -> dict:
    """The stack with the split piece: unjoined with its volumes (the stubs go through the
    overlay) and without them."""
    base = tmp_path_factory.mktemp("truth_split")
    stack = _stack(small_stack(tmp_path_factory), base / "stack", split=True)
    graphs = _graphs_only(stack, base / "graphs")
    return {
        "stack": stack,
        "volumes": _bundle(stack, base / "out_volumes", **UNJOINED),
        "unjoined": _bundle(graphs, base / "out_unjoined", **UNJOINED),
    }


@pytest.fixture(scope="module")
def plain_cases(tmp_path_factory) -> dict:
    """The stack without the split piece, without volumes: unjoined and stitched as it comes,
    each with and without the track clean-up."""
    base = tmp_path_factory.mktemp("truth_plain")
    demo = small_stack(tmp_path_factory)
    stack = _graphs_only(_stack(demo, base / "stack", split=False), base / "graphs")
    return {
        "stack": stack,
        "unjoined": _bundle(stack, base / "out_unjoined", **UNJOINED),
        "joined": _bundle(stack, base / "out_joined"),
        "unjoined_no_refine": _bundle(
            stack, base / "out_unjoined_nr", refine_tracks=False, **UNJOINED
        ),
        "joined_no_refine": _bundle(stack, base / "out_joined_nr", refine_tracks=False),
    }


def _end_at(stack: Path, section: int, edge: int, face: str) -> int:
    """The end of the section graph's edge at the section's ``top`` or ``bottom`` face, from
    the trace itself (end 0 is the edge's first point)."""
    c = read_segmented_points(str(stack / f"sec{section + 1:02d}_spatialGraph.am"))
    z = c[c[:, 0] == edge, 3]
    top = int(z[-1] > z[0])
    return top if face == "top" else 1 - top


def _record(bundle: Path) -> dict:
    with Bundle(bundle) as b:
        return json.loads(b.read_bytes("run/stitch_record.json"))


def _copy(bundle: Path, folder: Path) -> Path:
    """The bundle alone in ``folder``: its default truth file lands there."""
    folder.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(bundle, folder / bundle.name))


# --------------------------------------------------------------------------- #
# Marks, as the seam inspector writes them (napari_general's marks.py)
# --------------------------------------------------------------------------- #
class _Graph:
    """A bundle's stitched graph as the seam inspector sees it: vertices, seams, tips."""

    def __init__(self, bundle: Path, tmp: Path):
        path = tmp / f"{bundle.stem}_graph.am"
        with Bundle(bundle) as b:
            path.write_bytes(b.read_bytes("run/stitched_spatialGraph.am"))
        g = read_spatial_graph(str(path))
        self.bundle, self.g = bundle, g
        sec = g.point_int_fields["SectionIdx"].astype(int)
        piece = g.point_int_fields.get("PieceId")
        z = g.point_coordinates[:, 2]
        present = np.unique(sec)
        self.seams = np.array(
            [
                (z[sec == lo].max() + z[sec == hi].min()) / 2
                for lo, hi in itertools.pairwise(present)
            ]
        )
        nep = g.num_edge_points.astype(int)
        starts = np.r_[0, np.cumsum(nep)[:-1]]
        self.tip = {}
        for e, (a, b) in enumerate(g.edge_connectivity.astype(int)):
            self.tip[int(a)] = int(starts[e])
            self.tip[int(b)] = int(starts[e] + nep[e] - 1)
        self.section = {v: int(sec[i]) for v, i in self.tip.items()}
        self.piece = None if piece is None else {v: int(piece[i]) for v, i in self.tip.items()}
        self.sha1 = hashlib.sha1(
            np.ascontiguousarray(g.vertices, dtype="<f8").tobytes()
        ).hexdigest()

    def vertex(self, section: int, piece: int, face: str) -> int:
        """The chain end in ``section`` on ``piece`` at the section's top or bottom face."""
        found = [v for v in self.tip if (self.section[v], self.piece[v]) == (section, piece)]
        assert found, f"no chain end on piece {piece} of section {section}"
        z = {v: self.g.vertices[v, 2] for v in found}
        return max(found, key=z.get) if face == "top" else min(found, key=z.get)

    def seam_of(self, v: int) -> tuple[int, float]:
        """The nearest seam and the z from it (Å)."""
        z = self.g.vertices[v, 2]
        i = int(np.argmin(np.abs(z - self.seams)))
        return i, float(z - self.seams[i])

    def at_seam(self, k: int, below: bool) -> list[int]:
        """The chain ends within :data:`NEAR_A` of seam ``k``, in the section below it or the
        one above it (by section, as the inspector tells the sides: without volumes the two
        faces meet at the seam's z)."""
        out = []
        for v in self.tip:
            i, dz = self.seam_of(v)
            if i == k and abs(dz) < NEAR_A and self.section[v] == (k if below else k + 1):
                out.append(v)
        return sorted(out)

    def where(self, v: int) -> dict:
        return {
            "vertex": int(v),
            "xyz": [float(c) for c in self.g.vertices[v]],
            "section": self.section[v],
            "seam": self.seam_of(v)[0],
        }

    def mark(self, v: int, kind: str, partner: int | None = None, auto=False, note="") -> dict:
        m = {**self.where(v), "mark": kind, "time": "2026-12-14T10:00:00"}
        if partner is not None:
            m["partner"] = self.where(partner)
        if auto:
            m["auto"] = True
        if note:
            m["note"] = note
        return m

    def connect(self, a: int, b: int) -> list[dict]:
        """``a`` marked to connect to ``b`` by hand, and ``b`` back automatically."""
        return [self.mark(a, "connect", b), self.mark(b, "connect", a, auto=True)]

    def true_pairs(self) -> list[tuple[int, int]]:
        """At each seam, every end below it with the end above it that continues it: the
        nearest across the seam in x and y, the microtubules being 600 Å apart or more."""
        pairs = []
        for k in range(len(self.seams)):
            above = self.at_seam(k, below=False)
            for a in self.at_seam(k, below=True):
                d = [np.hypot(*(self.g.vertices[b, :2] - self.g.vertices[a, :2])) for b in above]
                if d and min(d) < 300.0:
                    pairs.append((a, above[int(np.argmin(d))]))
        return pairs

    def write(self, path: Path, marks: list[dict], sha1: str | None = None) -> Path:
        data = {
            "tool": "seam_end_inspector 0.2",
            "graph": {
                "path": f"{self.bundle}:run/stitched_spatialGraph.am",
                "n_vertices": len(self.g.vertices),
                "sha1_vertices": sha1 or self.sha1,
            },
            "volume": None,
            "settings": {
                "radius_A": 1000.0,
                "seam_distance_A": 1000.0,
                "order": "seam",
                "seams_A": [round(float(z), 1) for z in self.seams],
            },
            "marks": marks,
        }
        path.write_text(json.dumps(data, indent=1))
        return path


# --------------------------------------------------------------------------- #
# The rules
# --------------------------------------------------------------------------- #
def test_a_connect_mark_becomes_a_join_in_section_terms(tmp_path, split_cases):
    stack = split_cases["stack"]
    bundle = _copy(split_cases["unjoined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    a, b = g.vertex(0, 1, "top"), g.vertex(1, 1, "bottom")  # 1 runs top down in section 0
    c, d = g.vertex(1, 2, "top"), g.vertex(2, 2, "bottom")
    e, f = g.vertex(1, 3, "bottom"), g.vertex(1, 4, "bottom")
    marks = [
        *g.connect(a, b),  # marked from one end, its partner marked back automatically
        g.mark(c, "connect", d),  # marked by hand from both ends: one join
        g.mark(d, "connect", c),
        g.mark(e, "connect", f, note="both in section 1"),
    ]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)

    want = [
        [0, 1, _end_at(stack, 0, 1, "top"), 1, _end_at(stack, 1, 1, "bottom")],
        [1, 2, _end_at(stack, 1, 2, "top"), 2, _end_at(stack, 2, 2, "bottom")],
    ]
    assert want[0][2] == 0  # the turned piece's top is its end 0
    assert truth["joins"] == sorted(want)
    assert truth["unmatched_ends"] == []
    assert truth["sections"] == ["sec01", "sec02", "sec03"]
    (inside,) = truth["review"]["same_section"]
    assert inside["section"] == 1 and inside["vertices"] == sorted([e, f])
    assert inside["ends"] == sorted([[3, 0], [4, 0]]) and inside["note"] == "both in section 1"
    assert truth["review"]["skipped"] == []

    path = bundle.with_name(f"{bundle.stem}.truth.json")
    assert json.loads(path.read_text()) == truth
    loaded = load_truth(str(path))
    assert loaded.joins == {tuple(j) for j in want}
    assert loaded.sections == ["sec01", "sec02", "sec03"]


def test_a_real_end_becomes_an_unmatched_end(tmp_path, split_cases, monkeypatch):
    stack = split_cases["stack"]
    home = tmp_path / "home"
    case = home / "cases"
    bundle = _copy(split_cases["volumes"], case)  # its MRC stubs open through the overlay
    monkeypatch.setenv("HOME", str(home))
    g = _Graph(bundle, tmp_path)
    # Every end just above seam 0 (section 1's bottom face) and below seam 1 (its top face),
    # whatever this stitch of the volumes joined elsewhere.
    above0 = [v for v in g.at_seam(0, below=False) if g.section[v] == 1]
    below1 = [v for v in g.at_seam(1, below=True) if g.section[v] == 1]
    assert len(above0) >= 10 and len(below1) >= 10
    marks = [g.mark(v, "real_end") for v in above0 + below1]
    truth = marks_to_truth(g.write(case / "marks.json", marks), bundle)

    want = {(0, 1, g.piece[v], _end_at(stack, 1, g.piece[v], "bottom")) for v in above0}
    want |= {(1, 0, g.piece[v], _end_at(stack, 1, g.piece[v], "top")) for v in below1}
    assert {tuple(u) for u in truth["unmatched_ends"]} == want
    assert len(truth["unmatched_ends"]) == len(marks)
    assert (0, 1, SPLIT[2], 1) in want  # the lower half of the split, turned piece
    assert truth["joins"] == [] and truth["review"]["skipped"] == []
    assert truth["made_from"]["marks"] == "~/cases/marks.json"
    assert truth["made_from"]["bundle"] == f"~/cases/{bundle.name}"
    assert truth["made_from"]["sha1_vertices"] == g.sha1


def test_a_tip_used_twice_and_a_contradicted_join_are_skipped(tmp_path, split_cases):
    bundle = _copy(split_cases["unjoined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    top = {m: g.vertex(0, m, "top") for m in (3, 4, 6, 8, 9)}
    bottom = {m: g.vertex(1, m, "bottom") for m in (3, 4, 6, 8, 9)}
    marks = [
        *g.connect(top[3], bottom[3]),
        g.mark(bottom[4], "connect", top[3]),  # a second partner for the same tip
        g.mark(top[6], "real_end"),
        g.mark(bottom[6], "connect", top[6]),  # a partner for a tip marked as a real end
        g.mark(top[8], "connect", bottom[8]),
        g.mark(bottom[8], "unsure", note="faint"),  # its partner says otherwise, by hand
        *g.connect(top[9], bottom[9]),  # untouched by the others
    ]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)

    assert truth["joins"] == [[0, 9, 1, 9, 0]]
    assert truth["unmatched_ends"] == []
    skipped = truth["review"]["skipped"]
    by = {(s["vertex"], s["mark"]): s["reason"] for s in skipped}
    twice = [top[3], bottom[3], bottom[4], top[6], bottom[6]]
    for v in twice:
        kind = "real_end" if v == top[6] else "connect"
        assert "is used twice" in by[(v, kind)], by
    assert (
        f"vertex {bottom[8]}, its partner here, is marked 'unsure' by hand"
        in by[(top[8], "connect")]
    )
    assert len(skipped) == 6
    (unsure,) = truth["review"]["unsure"]
    assert unsure["vertex"] == bottom[8] and unsure["note"] == "faint"
    assert unsure["section"] == 1 and unsure["edge"] == 8 and unsure["end"] == 0


def test_a_chain_with_two_pieces_of_one_section_maps_by_piece_id(tmp_path, split_cases):
    stack = split_cases["stack"]
    bundle = _copy(split_cases["unjoined"], tmp_path / "case")
    k, upper, lower = SPLIT
    # The clean-up joined the two halves inside the section: one chain holds both.
    ends = _record(bundle)["refine"]["end"]["break_joins"]
    assert ends == [[k, upper, 1, lower, 0]]
    g = _Graph(bundle, tmp_path)
    chain = [
        e
        for e, (a, b) in enumerate(g.g.edge_connectivity.tolist())
        if g.section[a] == g.section[b] == k and {g.piece[a], g.piece[b]} == {upper, lower}
    ]
    assert len(chain) == 1
    top, bottom = g.vertex(k, upper, "top"), g.vertex(k, lower, "bottom")
    assert {top, bottom} == {int(v) for v in g.g.edge_connectivity[chain[0]]}
    marks = [
        *g.connect(top, g.vertex(2, upper, "bottom")),
        *g.connect(g.vertex(0, upper, "top"), bottom),
        g.mark(g.vertex(1, 6, "top"), "not_traced"),
    ]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)

    want = [
        [0, upper, _end_at(stack, 0, upper, "top"), lower, _end_at(stack, k, lower, "bottom")],
        [1, upper, _end_at(stack, k, upper, "top"), upper, _end_at(stack, 2, upper, "bottom")],
    ]
    assert want == [[0, 5, 1, 23, 1], [1, 5, 0, 5, 0]]  # the split piece runs top down
    assert truth["joins"] == want
    assert truth["review"]["skipped"] == []
    (nt,) = truth["review"]["not_traced"]
    assert (nt["section"], nt["edge"], nt["end"]) == (1, 6, _end_at(stack, 1, 6, "top"))


def test_marks_on_another_graph_are_refused(tmp_path, split_cases):
    one = _copy(split_cases["unjoined"], tmp_path / "one")
    other = _copy(split_cases["volumes"], tmp_path / "other")
    g = _Graph(one, tmp_path)
    marks = g.write(tmp_path / "marks.json", [g.mark(g.vertex(0, 3, "top"), "real_end")])
    with pytest.raises(ValueError, match="another graph"):
        marks_to_truth(marks, other)
    assert not other.with_name(f"{other.stem}.truth.json").exists()
    tampered = g.write(tmp_path / "tampered.json", [], sha1="0" * 40)
    with pytest.raises(ValueError, match="another graph"):
        marks_to_truth(tampered, one)
    assert not one.with_name(f"{one.stem}.truth.json").exists()


def test_the_truth_scores_with_pandorica_score(tmp_path, plain_cases):
    """Marks made on a stitch that missed every join, scored against a stitch that made them:
    the truth names each join as the stitch record does, so every join is correct."""
    bundle = _copy(plain_cases["unjoined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    pairs = g.true_pairs()
    marks = [m for a, b in pairs for m in g.connect(a, b)]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)
    joined = _record(plain_cases["joined"])
    made = record_joins(joined)
    assert len(made) == 46 and len(pairs) == 46  # 23 microtubules cross each cut
    assert {tuple(j) for j in truth["joins"]} == made

    record = tmp_path / "stitch_record.json"
    record.write_text(json.dumps(joined))
    path = bundle.with_name(f"{bundle.stem}.truth.json")
    runner = CliRunner()
    r = runner.invoke(cli.main, ["score", str(record), str(path), "--json"], env=WIDE)
    assert r.exit_code == 0, r.output
    result = json.loads(r.output)
    assert result["truth"] == result["correct"] == result["predicted"] == 46
    assert result["recall"] == result["precision"] == result["f1"] == 1.0
    r = runner.invoke(cli.main, ["score", str(record), str(path)], env=WIDE)
    assert r.exit_code == 0, r.output
    assert "46 in the truth · 46 correct" in r.output and "F1 1.000" in r.output


# --------------------------------------------------------------------------- #
# Beyond the brief: chains across sections, the z profile, a graph without piece ids, the
# command, malformed marks
# --------------------------------------------------------------------------- #
def test_the_far_ends_of_chains_across_every_section_are_named_from_the_record(
    tmp_path, plain_cases
):
    """The export turns the first piece of a chain to end on its top tip: the turned piece of
    section 0 starts its chain with its end 1. Only the record's join below or above a far end
    tells which end it is."""
    stack = plain_cases["stack"]
    bundle = _copy(plain_cases["joined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    bottoms = [v for v in g.tip if g.section[v] == 0 and g.seam_of(v)[1] < -NEAR_A]
    tops = [v for v in g.tip if g.section[v] == 2 and g.seam_of(v)[1] > NEAR_A]
    assert len(bottoms) == len(tops) == 24  # the gap microtubule's chain too
    marks = [g.mark(v, "real_end") for v in bottoms + tops]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)
    want = {(0, 0, m, _end_at(stack, 0, m, "bottom")) for m in range(24)}
    want |= {(1, 1, m, _end_at(stack, 2, m, "top")) for m in range(24)}
    assert (0, 0, TURNED[0], 1) in want and (1, 1, TURNED[2], 0) in want
    assert {tuple(u) for u in truth["unmatched_ends"]} == want


def test_where_the_record_names_no_join_the_z_profile_decides_or_the_mark_is_skipped(
    tmp_path, split_cases
):
    src = split_cases["unjoined"]
    record = _record(src)
    record["refine"]["end"]["break_joins"] = []  # the split piece's join, not named
    bundle = _rewrite_bundle(
        src,
        tmp_path / "case" / src.name,
        replace={"run/stitch_record.json": json.dumps(record).encode()},
    )
    g = _Graph(bundle, tmp_path)
    k, upper, lower = SPLIT
    top, bottom = g.vertex(k, upper, "top"), g.vertex(k, lower, "bottom")
    marks = g.write(
        tmp_path / "marks.json",
        [
            *g.connect(top, g.vertex(2, upper, "bottom")),
            *g.connect(g.vertex(0, upper, "top"), bottom),
        ],
    )
    truth = marks_to_truth(marks, bundle)
    assert truth["joins"] == [[0, 5, 1, 23, 1], [1, 5, 0, 5, 0]]

    # The section graph's halves made flat: both ways read alike, so the marks are skipped.
    with Bundle(bundle) as b:
        graph = b.read_bytes("inputs/sec02_spatialGraph.am")
    path = tmp_path / "sec02_spatialGraph.am"
    path.write_bytes(graph)

    def flat(c):
        c[np.isin(c[:, 0], [upper, lower]), 3] = 600.0
        return c

    _change_graph(path, flat)
    flat_bundle = _rewrite_bundle(
        bundle,
        tmp_path / "flat" / src.name,
        replace={"inputs/sec02_spatialGraph.am": path.read_bytes()},
    )
    truth = marks_to_truth(marks, flat_bundle)
    assert truth["joins"] == []
    reasons = {s["vertex"]: s["reason"] for s in truth["review"]["skipped"]}
    for v in (top, bottom):
        assert "its two ends read alike" in reasons[v], reasons


def test_a_graph_without_piece_ids_maps_through_the_record(tmp_path, plain_cases):
    stack = plain_cases["stack"]
    unjoined = _copy(plain_cases["unjoined_no_refine"], tmp_path / "unjoined")
    g = _Graph(unjoined, tmp_path)
    assert g.piece is None
    marks = [m for a, b in g.true_pairs() for m in g.connect(a, b)]
    truth = marks_to_truth(g.write(tmp_path / "m1.json", marks), unjoined)
    assert {tuple(j) for j in truth["joins"]} == record_joins(_record(plain_cases["joined"]))

    # Chains across every section: their top ends map through the record's joins.
    joined = _copy(plain_cases["joined_no_refine"], tmp_path / "joined")
    g = _Graph(joined, tmp_path)
    tops = [v for v in g.tip if g.section[v] == 2 and g.seam_of(v)[1] > NEAR_A]
    assert len(tops) == 24
    truth = marks_to_truth(
        g.write(tmp_path / "m2.json", [g.mark(v, "real_end") for v in tops]), joined
    )
    want = {(1, 1, m, _end_at(stack, 2, m, "top")) for m in range(24)}
    assert (1, 1, TURNED[2], 0) in want
    assert {tuple(u) for u in truth["unmatched_ends"]} == want


def test_the_truth_command_writes_and_never_replaces_a_file_silently(tmp_path, split_cases):
    bundle = _copy(split_cases["unjoined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    marks = g.write(
        tmp_path / "marks.json",
        [
            *g.connect(g.vertex(0, 3, "top"), g.vertex(1, 3, "bottom")),
            g.mark(g.vertex(1, 9, "top"), "real_end"),
            g.mark(g.vertex(1, 10, "top"), "unsure"),
            g.mark(g.vertex(0, 11, "top"), "connect", g.vertex(0, 12, "top")),
            {"vertex": 10**6, "mark": "real_end", "section": 0, "seam": 0},
        ],
    )
    path = bundle.with_name(f"{bundle.stem}.truth.json")
    runner = CliRunner()
    r = runner.invoke(cli.main, ["truth", str(marks), str(bundle)], env=WIDE)
    assert r.exit_code == 0, r.output
    assert str(path) in r.output
    assert "1 join" in r.output and "1 real end" in r.output
    assert "1 inside one section" in r.output and "1 unsure" in r.output
    assert "1 skipped" in r.output and "vertex 1000000" in r.output
    first = path.read_text()

    r = runner.invoke(cli.main, ["truth", str(marks), str(bundle)], env=WIDE)
    assert r.exit_code == 1
    assert "exists" in r.output and "--force" in r.output
    assert path.read_text() == first

    path.write_text("{}")
    r = runner.invoke(cli.main, ["truth", str(marks), str(bundle), "--force"], env=WIDE)
    assert r.exit_code == 0, r.output
    assert "replaced" in r.output
    assert path.read_text() == first

    other = tmp_path / "elsewhere" / "mine.json"
    other.parent.mkdir()
    r = runner.invoke(cli.main, ["truth", str(marks), str(bundle), "--out", str(other)], env=WIDE)
    assert r.exit_code == 0, r.output
    assert json.loads(other.read_text()) == json.loads(first)

    r = runner.invoke(
        cli.main, ["truth", str(marks), str(bundle), "--out", str(marks), "--force"], env=WIDE
    )
    assert r.exit_code == 1 and "marks file" in r.output
    assert json.loads(marks.read_text())["marks"]


def test_malformed_marks_are_skipped_with_a_reason_and_a_broken_file_is_refused(
    tmp_path, split_cases
):
    bundle = _copy(split_cases["unjoined"], tmp_path / "case")
    g = _Graph(bundle, tmp_path)
    v = {m: g.vertex(0, m, "top") for m in (3, 4, 6)}
    marks = [
        "not a mark",
        {**g.mark(v[6], "real_end"), "mark": "maybe"},
        {**g.mark(v[3], "real_end"), "vertex": True},
        {**g.mark(v[3], "real_end"), "vertex": -1},
        {**g.mark(v[3], "real_end"), "section": 2},
        g.mark(g.vertex(1, 3, "bottom"), "connect"),  # a connect without its partner
        {**g.mark(v[4], "real_end"), "seam": 7},
    ]
    truth = marks_to_truth(g.write(tmp_path / "marks.json", marks), bundle)
    reasons = [s["reason"] for s in truth["review"]["skipped"]]
    assert len(reasons) == len(marks), reasons
    assert any("not an object" in r for r in reasons)
    assert any("'maybe'" in r for r in reasons)
    assert any("the marks file says section 2, the graph says 0" in r for r in reasons)
    assert any("partner" in r for r in reasons)
    assert any("seam 7" in r for r in reasons)
    assert truth["joins"] == [] and truth["unmatched_ends"] == []

    for broken in ({"marks": []}, {"graph": {}, "settings": {}, "marks": {}}, []):
        path = tmp_path / "broken.json"
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="marks file"):
            marks_to_truth(path, bundle, out=tmp_path / "x.json")
    path.write_text("{ not json")
    with pytest.raises(ValueError, match="marks file"):
        marks_to_truth(path, bundle, out=tmp_path / "x.json")


@pytest.mark.parametrize("error", [ZeroDivisionError(), OverflowError("too large"), KeyError("x")])
def test_the_truth_command_puts_a_lookup_or_arithmetic_error_in_its_panel(
    tmp_path, monkeypatch, error
):
    import pandorica.share.truth as truth_module

    def deep(*args, **kwargs):
        raise error

    monkeypatch.setattr(truth_module, "marks_to_truth", deep)
    marks, bundle = tmp_path / "marks.json", tmp_path / "case.zip"
    marks.write_text("{}")
    bundle.write_bytes(b"")
    r = CliRunner().invoke(cli.main, ["truth", str(marks), str(bundle)], env=WIDE)
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit), r.output
    assert "cannot make the truth file" in r.output and type(error).__name__ in r.output


def test_force_never_writes_through_a_link_at_the_old_partial_name(tmp_path, monkeypatch):
    import os

    from pandorica.share.truth import _write

    out = tmp_path / "case.truth.json"
    out.write_text("{}")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    (tmp_path / ".case.truth.json.partial").symlink_to(victim)  # a stale link, or a planted one
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    _write(out, {"joins": []}, force=True)
    assert victim.read_text() == "keep me"
    assert not out.is_symlink() and json.loads(out.read_text()) == {"joins": []}
    assert synced, "the truth file was not flushed to the disk before the rename"
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [".case.truth.json.partial", "case.truth.json", "victim.txt"]


def test_a_force_write_that_fails_leaves_the_old_file_and_no_temporary(tmp_path, monkeypatch):
    import os

    from pandorica.share.truth import _write

    out = tmp_path / "case.truth.json"
    out.write_text("{}")

    def refused(src, dst):
        raise OSError("the rename failed")

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(OSError, match="the rename failed"):
        _write(out, {"joins": []}, force=True)
    assert out.read_text() == "{}"
    assert [p.name for p in tmp_path.iterdir()] == ["case.truth.json"]
