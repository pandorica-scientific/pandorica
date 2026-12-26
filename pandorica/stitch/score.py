# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Score a stitch against a curated ground truth.

The stitch side is the ``stitch_record.json`` the export writes. The truth is either a
truth JSON or an Amira Serial Section Aligner ``SerialSectionStack`` file::

    {
      "joins": [[k, edge_a, end_a, edge_b, end_b], ...],
      "unmatched_ends": [[k, side, edge, end], ...],
      "ignore": [[section, edge], ...],
      "unsure": [[k, edge_a, end_a, edge_b, end_b], ...],
      "poses": {"<section k>-><section k+1>": {"angle": deg, "tx": Å, "ty": Å, "sx": 1, "sy": 1,
                                               "cx": Å, "cy": Å}},
      "sections": ["<section 0>", "<section 1>", ...]
    }

* ``joins`` — the curated continuations across interface ``k``: edge ``edge_a`` of
  section ``k`` to edge ``edge_b`` of section ``k + 1`` (Amira edge indices; ``end`` 0 is
  the edge's first point, 1 its last).
* ``unmatched_ends`` (optional) — ends the curator marked as having no partner across
  interface ``k``; ``side`` 0 is section ``k``, 1 is section ``k + 1``.
* ``ignore`` (optional) — pieces outside the curation (for example deleted by the
  curator). A join touching one is reported separately; it still counts as not correct.
* ``unsure`` (optional) — joins the curator could not decide. A predicted join on this list
  is counted on its own and left out of the score; these are not truth joins.
* ``poses`` (optional) — hand-recorded relative poses, as in ``coarse_gt.json`` (written by
  the Coarse GT Recorder of the napari plugin, which pandorica shipped up to 1.8.1): section
  ``k + 1`` is rotated by ``R(angle) · diag(sx, sy)`` about ``(cx, cy)``, then shifted by
  ``(tx, ty)``. The recorder rotated about the centroid of the moving face ends and stored that
  point, because which ends count as face ends has changed between versions.
* ``sections`` (optional) — the section names the truth was curated on, in stack order. When
  given, a stitch record of other sections is refused instead of scored interface by
  interface against the wrong ones.

Every predicted join falls in exactly one category, checked in this order: ``correct``
(it is a truth join), ``ignored`` (it touches an ignored piece), ``wrong_partner`` (one of
its ends has a different partner in the truth), ``unmatched_end`` (one of its ends has no
partner in the truth) and ``no_evidence``. Recall is correct joins over truth joins;
precision is correct joins over all scored predicted joins (the unsure ones are not scored).
From 1.20.0 on a record holds two groups: the sure joins, which are in the graph, and the possible
ones, which are only labelled. The score is that of the sure joins; the possible ones, and both
together, are scored beside it.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from os.path import isdir, join
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pandorica.stitch.transform.solver import Pose

Join = tuple[int, int, int, int, int]  # (interface, edge_a, end_a, edge_b, end_b)
End = tuple[int, int, int, int]  # (interface, side, edge, end)

CATEGORIES = ("correct", "ignored", "wrong_partner", "unmatched_end", "no_evidence")


@dataclass
class Truth:
    """A curated ground truth (see the module docstring for the fields)."""

    joins: set[Join]
    unmatched_ends: set[End] = field(default_factory=set)
    ignore: set[tuple[int, int]] = field(default_factory=set)
    unsure: set[Join] = field(default_factory=set)
    poses: dict[str, dict[str, float]] = field(default_factory=dict)
    sections: list[str] | None = None


def truth_from_serial_section_stack(path: str) -> Truth:
    """
    The joins and unmatched ends of an Amira ``SerialSectionStack`` file. Manual and automatic
    matches are truth joins; temporary ones (type 2, not confirmed) are ``unsure``.
    """
    from pandorica.io.amira import SerialSectionStack, read_serial_section_stack

    stack = read_serial_section_stack(path)
    joins, unsure = set(), set()
    for k, (m, types) in enumerate(zip(stack.matches, stack.match_types, strict=True)):
        for row, t in zip(m, types, strict=True):
            (unsure if int(t) == 2 else joins).add((k, *map(int, row)))
    unmatched = {
        (k, side, int(i) // 2, int(i) % 2)
        for k, sides in enumerate(stack.end_states)
        for side, states in enumerate(sides)
        for i in np.flatnonzero(states == SerialSectionStack.UNMATCHED)
    }
    return Truth(joins=joins, unmatched_ends=unmatched, unsure=unsure)


def load_truth(path: str) -> Truth:
    """Read a truth JSON, or a ``SerialSectionStack`` ``.am`` file."""
    if path.lower().endswith(".am"):
        return truth_from_serial_section_stack(path)
    with open(path) as f:
        d = json.load(f)
    return Truth(
        joins={tuple(int(v) for v in j) for j in d["joins"]},
        unmatched_ends={tuple(int(v) for v in e) for e in d.get("unmatched_ends", [])},
        ignore={tuple(int(v) for v in p) for p in d.get("ignore", [])},
        unsure={tuple(int(v) for v in j) for j in d.get("unsure", [])},
        poses=dict(d.get("poses", {})),
        sections=d.get("sections"),
    )


def save_truth(truth: Truth, path: str) -> None:
    """Write ``truth`` as a truth JSON."""
    d = {
        "joins": sorted(list(j) for j in truth.joins),
        "unmatched_ends": sorted(list(e) for e in truth.unmatched_ends),
        "ignore": sorted(list(p) for p in truth.ignore),
        "unsure": sorted(list(j) for j in truth.unsure),
        "poses": truth.poses,
    }
    if truth.sections is not None:
        d["sections"] = list(truth.sections)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


def load_record(path: str) -> dict:
    """Read ``stitch_record.json``, given its path or the stitch output folder."""
    if isdir(path):
        path = join(path, "stitch_record.json")
    with open(path) as f:
        return json.load(f)


def record_joins(record: dict) -> set[Join]:
    """The joins in the merged graph, as ``(interface, edge_a, end_a, edge_b, end_b)``: from
    1.20.0 on the sure ones."""
    return {(k, *map(int, j)) for k, it in enumerate(record["interfaces"]) for j in it["joins"]}


def record_possible_joins(record: dict) -> set[Join] | None:
    """The possible joins, the same way; ``None`` for a record from before 1.20.0, which had one
    group of joins."""
    if not any("possible" in it for it in record["interfaces"]):
        return None
    return {
        (k, *map(int, p["join"]))
        for k, it in enumerate(record["interfaces"])
        for p in it.get("possible", [])
    }


def score_joins(predicted: Iterable[Join], truth: Truth) -> dict:
    """
    Categorise every predicted join and compute recall, precision and F1.

    :return: ``{"predicted", "unsure", "truth", "missed", <category>: count, "recall",
        "precision", "f1", "interfaces": [{"interface", "predicted", "correct", "truth"}, ...]}``;
        ``predicted`` counts the scored joins, ``unsure`` the predicted joins left out.
    """
    predicted = set(predicted)
    n_unsure = len(predicted & truth.unsure)
    predicted -= truth.unsure
    partner = {}
    for j in truth.joins:
        partner[(j[0], 0, j[1], j[2])] = j
        partner[(j[0], 1, j[3], j[4])] = j
    counts = dict.fromkeys(CATEGORIES, 0)
    per_k: dict[int, list[int]] = {}
    for j in predicted:
        a, b = (j[0], 0, j[1], j[2]), (j[0], 1, j[3], j[4])
        if j in truth.joins:
            cat = "correct"
        elif (j[0], j[1]) in truth.ignore or (j[0] + 1, j[3]) in truth.ignore:
            cat = "ignored"
        elif a in partner or b in partner:
            cat = "wrong_partner"
        elif a in truth.unmatched_ends or b in truth.unmatched_ends:
            cat = "unmatched_end"
        else:
            cat = "no_evidence"
        counts[cat] += 1
        row = per_k.setdefault(j[0], [0, 0, 0])
        row[0] += 1
        row[1] += cat == "correct"
    for j in truth.joins:
        per_k.setdefault(j[0], [0, 0, 0])[2] += 1

    recall = counts["correct"] / len(truth.joins) if truth.joins else 0.0
    precision = counts["correct"] / len(predicted) if predicted else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {
        "predicted": len(predicted),
        "unsure": n_unsure,
        "truth": len(truth.joins),
        "missed": len(truth.joins) - counts["correct"],
        **counts,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "interfaces": [
            {"interface": k, "predicted": r[0], "correct": r[1], "truth": r[2]}
            for k, r in sorted(per_k.items())
        ],
    }


def recorded_pose(r: dict[str, float], label: str):
    """
    The pose of one hand-recorded entry: ``x' = R(angle) · diag(sx, sy) · (x − c) + c + (tx, ty)``
    with ``c = (cx, cy)``.

    :raises ValueError: the entry has no rotation centre (``coarse_gt.json`` files written before
        1.8.0 do not store it, and the pose cannot be read without it).
    """
    from pandorica.stitch.geometry import centroid_pose

    if "cx" not in r or "cy" not in r:
        raise ValueError(
            f"hand-recorded pose {label} has no rotation centre (cx, cy); a coarse_gt.json "
            "written before 1.8.0 does not store it"
        )
    c = np.array([r["cx"], r["cy"]], float)
    return centroid_pose(r["angle"], r["tx"], r["ty"], c, sx=r.get("sx", 1.0), sy=r.get("sy", 1.0))


def pose_errors(
    poses: Sequence["Pose"],
    truth_poses: dict[str, dict[str, float]],
    coords_list: Sequence[np.ndarray],
    labels: Sequence[str],
) -> dict[str, float]:
    """
    RMS distance (Å) between the moving section's bottom-face ends mapped by the truth's
    relative pose and by the stitch's relative pose ``inv(P_k) ∘ P_{k+1}``.

    :param poses: the stitch's absolute section poses.
    :param truth_poses: hand-recorded relative poses by interface label, each with its
        rotation centre (see :func:`recorded_pose`).
    :param coords_list: the input section graphs (``[N, 4]`` ``[id, x, y, z]``).
    :param labels: interface labels, ``labels[k]`` for section ``k`` to ``k + 1``.
    :return: ``{label: rms}`` for every interface with a truth pose and boundary ends.
    :raises ValueError: a truth pose has no rotation centre.
    """
    from pandorica.stitch.matching.mt_endpoints import face_endpoints
    from pandorica.stitch.transform.solver import apply_pose, compose_poses, invert_pose

    out = {}
    for k, label in enumerate(labels):
        r = truth_poses.get(label)
        p = face_endpoints(coords_list[k + 1], "bottom").xy
        if r is None or not len(p):
            continue
        gt = recorded_pose(r, label)
        rel = compose_poses(invert_pose(poses[k]), poses[k + 1])
        out[label] = float(np.sqrt(((apply_pose(rel, p) - apply_pose(gt, p)) ** 2).sum(1).mean()))
    return out


def score(record: dict, truth: Truth, dataset=None) -> dict:
    """
    Score a stitch record against a truth.

    :param dataset: optional loaded input :class:`~pandorica.stitch.dataset.Dataset`;
        needed for pose errors. Its section names must match the record's.
    :return: the :func:`score_joins` result of the joins in the graph, plus ``"possible"`` and
        ``"with_possible"``: the same of the possible joins alone and of both groups together
        (``None`` for a record with one group); and ``"pose_rms_A"`` (``{label: rms}``, empty
        without a dataset or truth poses).
    """
    if truth.sections is not None and list(truth.sections) != list(record["sections"]):
        raise ValueError(
            f"truth sections {truth.sections} do not match the record's {record['sections']}"
        )
    n_interfaces = len(record["interfaces"])
    beyond = sorted({j[0] for j in truth.joins | truth.unsure if j[0] >= n_interfaces})
    if beyond:
        raise ValueError(
            f"the truth has joins at interface {beyond[0]}, the record only "
            f"{n_interfaces} interface(s): it was curated on other sections"
        )
    sure, possible = record_joins(record), record_possible_joins(record)
    result = score_joins(sure, truth)
    result["possible"] = result["with_possible"] = None
    if possible is not None:
        result["possible"] = score_joins(possible, truth)
        result["with_possible"] = score_joins(sure | possible, truth)
    result["pose_rms_A"] = {}
    if dataset is not None and truth.poses:
        if dataset.names != record["sections"]:
            raise ValueError(
                f"dataset sections {dataset.names} do not match the record's {record['sections']}"
            )
        labels = [it["label"] for it in record["interfaces"]]
        from pandorica.stitch.transform.solver import Pose

        poses = [Pose.from_dict(p) for p in record["poses"]]
        result["pose_rms_A"] = pose_errors(poses, truth.poses, dataset.coords_list(), labels)
    return result
