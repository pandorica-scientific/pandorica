# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The possible joins in the stitched graph.

Each possible join is a segment of its own, a straight line between the two ends, in the Amira
label group ``Joins``: there it can be coloured, hidden or deleted by its level. It ends on the
nodes of the two microtubules, which themselves stay as they are.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from pandorica.io.amira import LabelGroup, SpatialGraph
from pandorica.stitch.cuts import number_possible
from pandorica.stitch.geometry import id_groups

if TYPE_CHECKING:
    from pandorica.stitch.cuts import CutResult
    from pandorica.stitch.dataset import Dataset


# The label group ``Joins`` of the graph's segments: the level of a possible join, 3 the best. A
# microtubule has no label (0).
JOIN_LABELS = LabelGroup(
    {
        "Possible_level_1": (1, (0.9, 0.1, 0.3)),
        "Possible_level_2": (2, (1.0, 0.5, 0.0)),
        "Possible_level_3": (3, (1.0, 0.9, 0.1)),
    },
    color=(0.75, 0.75, 0.75),
)


@dataclass(frozen=True)
class PossibleTips:
    """
    The possible joins of a stack by the graph rows of their two ends.

    :param number / level / cut: per join its number (1, 2, 3 …), its level and its cut.
    :param row: ``[n, 2]``, the row of the lower and of the upper end in its section's
        ``coords``; the sections are ``cut`` and ``cut + 1``.
    """

    number: np.ndarray
    level: np.ndarray
    cut: np.ndarray
    row: np.ndarray

    @property
    def held(self) -> set[tuple[int, int]]:
        """Every end of a possible join as ``(section, row)``: joined to nothing else."""
        sections = np.column_stack([self.cut, self.cut + 1])
        return set(zip(sections.ravel().tolist(), self.row.ravel().tolist(), strict=True))


def possible_tips(dataset: "Dataset", cuts: "Sequence[CutResult]") -> PossibleTips:
    """The possible joins of ``cuts``, each end as a row of its section's graph."""
    ends = []  # per section {piece: (first row, last row)}
    for s in dataset.sections:
        ids = s.coords[:, 0].astype(np.int64) if len(s.coords) else np.empty(0, np.int64)
        groups = id_groups(ids) if len(ids) else []
        ends.append({int(ids[g[0]]): (int(g[0]), int(g[-1])) for g in groups})
    found = []
    for k, (cut, numbers) in enumerate(zip(cuts, number_possible(cuts), strict=True)):
        for number, p in zip(numbers, cut.possible, strict=True):
            lower, lower_end, upper, upper_end = p.join
            rows = ends[k][lower][lower_end], ends[k + 1][upper][upper_end]
            found.append((number, p.level, k, *rows))
    table = np.array(found, dtype=np.int64).reshape(-1, 5)
    return PossibleTips(table[:, 0], table[:, 1], table[:, 2], table[:, 3:])


def draw_possible(
    merged: np.ndarray,
    section: np.ndarray,
    row: np.ndarray,
    tips: PossibleTips,
    fields: dict[str, dict[str, np.ndarray]],
) -> tuple[SpatialGraph, set[int]]:
    """
    The stitched graph with its possible joins, each a segment after those of the microtubules.

    :param merged: ``[N, ≥4]``, columns ``[filament id, x, y, z, …]``, the rows of a filament
        together, as they are written.
    :param section / row: the section of each row and its place in that section's ``coords``
        (-1 for a row the clean-up added).
    :param fields: the microtubules' fields, as :func:`~pandorica.io.amira.write_spatial_graph`
        takes them (``{"point_int_fields": {name: values}, …}``).
    :return: the graph, and the numbers of the joins that lost an end to the clean-up. The two
        points of a possible join repeat the two ends, their fields included; its segment's fields
        are 0, but for the two added ones: ``Joins`` (its level, :data:`JOIN_LABELS`) and
        ``PossibleJoin`` (its number). Both are 0 for a microtubule.
    """
    graph = SpatialGraph.from_segmented_points(merged[:, :4])
    at = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(section, row, strict=True))}
    pairs = [
        (at.get((int(k), int(r[0]))), at.get((int(k) + 1, int(r[1]))))
        for k, r in zip(tips.cut, tips.row, strict=True)
    ]
    kept = np.array([None not in p for p in pairs], dtype=bool)
    ends = np.array([p for p, k in zip(pairs, kept, strict=True) if k], np.int64).reshape(-1, 2)
    # The nodes of microtubule f are 2f, its first point, and 2f + 1, its last.
    last = np.cumsum(graph.num_edge_points) - 1
    of = np.searchsorted(last, ends)
    is_last = ends == last[of]
    assert np.all(is_last | (ends == last[of] - graph.num_edge_points[of] + 1))
    n = len(ends)

    def points(values):
        return np.concatenate([values, values[ends.ravel()]])

    def segments(values):
        return np.concatenate([values, np.zeros(n, dtype=values.dtype)])

    drawn = {
        scope: {
            name: (points if scope.startswith("point") else segments)(np.asarray(values))
            for name, values in of_scope.items()
        }
        for scope, of_scope in fields.items()
    }
    none = np.zeros(graph.n_edges, dtype=np.int64)
    graph = replace(
        graph,
        edge_connectivity=np.concatenate([graph.edge_connectivity, 2 * of + is_last]),
        num_edge_points=np.r_[graph.num_edge_points, np.full(n, 2)],
        point_coordinates=points(graph.point_coordinates),
        **drawn,
    ).with_labels("Joins", JOIN_LABELS, segments=np.r_[none, tips.level[kept]])
    graph.edge_int_fields["PossibleJoin"] = np.r_[none, tips.number[kept]]
    return graph, set(tips.number[~kept].tolist())


def microtubules_only(graph: SpatialGraph) -> SpatialGraph:
    """``graph`` without the segments of the possible joins: its microtubules, on the same nodes.
    A graph of an earlier version, which has none, comes back as it is."""
    number = graph.edge_int_fields.get("PossibleJoin")
    if number is None:
        return graph
    edge = np.asarray(number) == 0
    point = np.repeat(edge, graph.num_edge_points)
    fields = {
        f"{scope}_{kind}_fields": {
            name: v[kept] for name, v in getattr(graph, f"{scope}_{kind}_fields").items()
        }
        for scope, kept in (("edge", edge), ("point", point))
        for kind in ("int", "float")
    }
    return replace(
        graph,
        edge_connectivity=graph.edge_connectivity[edge],
        num_edge_points=graph.num_edge_points[edge],
        point_coordinates=graph.point_coordinates[point],
        **fields,
    )
