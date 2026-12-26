# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Native AmiraMesh I/O for pandorica.

A self-contained reader/writer for the two file kinds the stitcher touches:

    * **Image lattice** (``.am`` volume) — :class:`LazyAmiraVolume` (read slab by slab;
      ``np.asarray`` reads it whole), :class:`AmiraVolumeWriter`.
    * **Spatial graph** (``*_spatialGraph.am``) — :func:`read_spatial_graph`,
      :func:`write_spatial_graph`, with the :class:`SpatialGraph` container.

Both the reader and writer are **lossless** with respect to the rich
AmiraMesh feature set: any int/float field declared per ``VERTEX``,
``EDGE`` or ``POINT`` is decoded into a typed dict on read, and either
written back verbatim (when handed a :class:`SpatialGraph`) or supplied
explicitly via the writer's ``*_int_fields`` / ``*_float_fields`` kwargs.

The parser is single-pass and confines the ``@N`` lookup to the data
section: Amira's ``Parameters`` block embeds literal strings like ``@5`` in
its TCL history log, and a naïve ``list.index("@5")`` could pick those up
before the real data marker.
"""

from __future__ import annotations

import re
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from numbers import Integral
from os import listdir, stat
from os import path as _osp
from os.path import isfile, join, split, splitext

import numpy as np
from numpy.typing import ArrayLike

from pandorica._version import version as __version__
from pandorica.io._raw import PartialFileWriter, RawVolume

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Headers mix ASCII with a single ISO-8859-1 byte (0xC5 == "Å"). Reading in
# 8859-1 means that byte round-trips cleanly without surrogate hand-holding.
_ENC = "iso-8859-1"

_DATA_MARKER_TXT = "# Data section follows"
_DATA_MARKER_BIN = b"# Data section follows\n"

# Field declaration: ``LOCATION { type[K]? Name } @N``, where LOCATION is a declared row set
# (``VERTEX``, ``EDGE``, ``POINT`` in a spatial graph; ``MATCHINGS`` etc. in a serial-section
# stack). Every AmiraMesh element type is known, so a binary reader can step over a field it
# does not use. The types below are little-endian; a binary file's banner gives its byte order
# (``BINARY-LITTLE-ENDIAN``, or plain ``BINARY`` for big-endian) and the reader adapts them.
_WIRE_DTYPES = {
    "byte": np.dtype("u1"),
    "short": np.dtype("<i2"),
    "ushort": np.dtype("<u2"),
    "int": np.dtype("<i4"),
    "float": np.dtype("<f4"),
    "double": np.dtype("<f8"),
}
_DECL_RE = re.compile(
    r"^\s*([A-Za-z_]\w*)\s*\{\s*"
    r"(byte|short|ushort|int|float|double)(?:\[(\d+)\])?\s+(\w+)\s*\}"
    r"\s*@(\d+)\s*$"
)
_DEFINE_RE = re.compile(r"^\s*define\s+([A-Za-z_]\w*)\s+(\d+)\s*$")
_AT_LINE_RE = re.compile(r"^@(\d+)\s*$")


class AmiraFormatError(ValueError):
    """Raised when a ``.am`` file does not match the expected schema."""


Color = tuple[float, float, float]  # red, green, blue, each 0 to 1
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_LABEL = 2**31 - 1  # Amira stores labels as 32-bit whole numbers
# What a graph's header says itself: no label group may have one of these names.
_RESERVED = {
    "VertexCoordinates",
    "EdgeConnectivity",
    "NumEdgePoints",
    "EdgePointCoordinates",
    "Units",
    "ContentType",
    "SpatialGraphUnitsVertex",
    "SpatialGraphUnitsEdge",
    "SpatialGraphUnitsPoint",
}


def _is_color(color) -> bool:
    return len(color) == 3 and all(0 <= c <= 1 for c in color)


@dataclass(frozen=True)
class LabelGroup:
    """
    An Amira label group: what the values of a graph's labels are called, and their colours.

    :param labels: ``{name: (value, colour)}``, names without spaces, values from 1.
    :param color: the colour of the value 0, which means "no label".

    :meth:`SpatialGraph.with_labels` puts one on a graph.
    """

    labels: dict[str, tuple[int, Color]]
    color: Color = (1.0, 0.0, 0.0)

    def __post_init__(self):
        for name in self.labels:
            if not re.fullmatch(r'[^\s{}",\u0100-\U0010ffff]+', name):  # the header is Latin-1
                raise ValueError(
                    f"not a name for a label (no space, comma, quote, brace): {name!r}"
                )
        values = [value for value, _ in self.labels.values()]
        whole = all(isinstance(v, Integral) and not isinstance(v, bool) for v in values)
        if not whole or len(set(values)) < len(values):
            raise ValueError(f"every label needs a whole number of its own, got {values}")
        if values and not 1 <= min(values) <= max(values) <= _MAX_LABEL:
            raise ValueError(f"the value of a label is 1 to {_MAX_LABEL}, got {values}")
        for color in (self.color, *(color for _, color in self.labels.values())):
            if not _is_color(color):
                raise ValueError(f"a label's colour is three numbers from 0 to 1, got {color}")


# ---------------------------------------------------------------------------
# SpatialGraph container
# ---------------------------------------------------------------------------


@dataclass
class SpatialGraph:
    """In-memory representation of an AmiraMesh ``*_spatialGraph.am`` file.

    The four core fields (``vertices``, ``edge_connectivity``,
    ``num_edge_points``, ``point_coordinates``) match the Amira data model.
    Every optional per-element scalar declared in the file lands in a typed
    dict — ``vertex_int_fields``, ``edge_float_fields`` etc. — so reads are
    lossless and writes preserve whatever the caller chooses to keep.

    ``label_groups`` names the values of the int fields that are Amira label
    groups, by field (:meth:`with_labels`). Labels that lie inside other
    labels in Amira are read as one flat list, and a space in a name becomes ``_``.

    Coordinates are normalised to **Ångströms** on read regardless of the
    file's declared ``Coordinates`` unit; writes always emit ``"Å"``.
    """

    vertices: np.ndarray  # (V, 3) float64 — Å, upcast from any source dtype
    edge_connectivity: np.ndarray  # (E, 2) int32
    num_edge_points: np.ndarray  # (E,) int32
    point_coordinates: np.ndarray  # (P, 3) float64 — Å
    vertex_int_fields: dict[str, np.ndarray] = field(default_factory=dict)
    vertex_float_fields: dict[str, np.ndarray] = field(default_factory=dict)
    edge_int_fields: dict[str, np.ndarray] = field(default_factory=dict)
    edge_float_fields: dict[str, np.ndarray] = field(default_factory=dict)
    point_int_fields: dict[str, np.ndarray] = field(default_factory=dict)
    point_float_fields: dict[str, np.ndarray] = field(default_factory=dict)
    label_groups: dict[str, LabelGroup] = field(default_factory=dict)

    # ----- convenience ------------------------------------------------------

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.num_edge_points.shape[0])

    @property
    def n_points(self) -> int:
        return int(self.point_coordinates.shape[0])

    def segmented_points(self) -> np.ndarray:
        """Return ``[seg_id, x, y, z]`` per polyline point as ``(P, 4)``.

        The segment id is the Amira edge index; this is the graph layout used
        throughout the stitcher.
        """
        if self.n_edges == 0:
            return np.zeros((0, 4), dtype=float)
        seg = np.repeat(
            np.arange(self.n_edges, dtype=float),
            self.num_edge_points.astype(int),
        )
        if seg.shape[0] != self.n_points:
            raise AmiraFormatError(
                f"NumEdgePoints sum ({seg.shape[0]}) does not match POINT "
                f"count ({self.n_points})"
            )
        return np.column_stack((seg, self.point_coordinates.astype(float)))

    def with_labels(
        self,
        name: str,
        group: LabelGroup,
        *,
        nodes: ArrayLike | None = None,
        segments: ArrayLike | None = None,
        points: ArrayLike | None = None,
        whole: bool = False,
    ) -> SpatialGraph:
        """
        This graph with one more label group. The graph itself stays as it is.

        In Amira a label can sit on a node (the end of a segment), on a segment (``EDGE``) and
        on a point. Give the labels of one, two or all three, one value of ``group`` per node,
        segment or point, 0 for none::

            red, blue, grey = (1, 0, 0), (0, 0, 1), (0.8, 0.8, 0.8)
            poles = LabelGroup({"Pole1": (1, red), "Pole2": (2, blue)}, color=grey)
            graph = graph.with_labels("KMT", poles, segments=[1, 0, 2], whole=True)
            write_spatial_graph("labelled.am", graph, binary=True)

        :param name: the group's name, ``[A-Za-z_][A-Za-z0-9_]*``.
        :param whole: label entire segments: the label of each segment also goes on its two nodes
            and on all its points. A node where two different labels meet gets none. Mind that
            Amira deletes a segment with either of its nodes, so deleting a label that is on
            shared nodes takes their other segments too.
        """
        if not _NAME_RE.fullmatch(name) or name in _RESERVED:
            raise ValueError(f"not a name for a label group (letters, digits and _): {name!r}")
        fields = {
            f"{scope}_{kind}_fields": dict(getattr(self, f"{scope}_{kind}_fields"))
            for scope in ("vertex", "edge", "point")
            for kind in ("int", "float")
        }
        if any(name in of_scope for of_scope in fields.values()):
            raise ValueError(f"the graph already has a field {name!r}")
        if whole:
            if segments is None or nodes is not None or points is not None:
                raise ValueError("to label an entire segment, give the labels of the segments only")
            segments = self._labels(name, group, segments, "segments", self.n_edges)
            points = np.repeat(segments, self.num_edge_points)
            nodes = np.zeros(self.n_vertices, dtype=np.int64)
            on = segments != 0
            ends, of = self.edge_connectivity[on].T, segments[on]
            for end in ends:
                nodes[end] = of
            for end in ends:
                nodes[end[nodes[end] != of]] = 0
        given = {
            "vertex_int_fields": (nodes, "nodes", self.n_vertices),
            "edge_int_fields": (segments, "segments", self.n_edges),
            "point_int_fields": (points, "points", self.n_points),
        }
        if nodes is None and segments is None and points is None:
            raise ValueError("give the labels of the nodes, segments or points")
        for scope, (labels, what, n) in given.items():
            if labels is not None:
                fields[scope][name] = self._labels(name, group, labels, what, n)
        return replace(self, label_groups=self.label_groups | {name: group}, **fields)

    @staticmethod
    def _labels(name: str, group: LabelGroup, labels: ArrayLike, what: str, n: int) -> np.ndarray:
        """``labels`` as an array, checked: ``n`` whole numbers that ``group`` names, or 0."""
        labels = np.asarray(labels)
        if labels.shape != (n,):
            raise ValueError(f"{name!r}: {labels.size} labels for {n} {what}")
        if labels.size and labels.dtype.kind not in "iu":
            raise ValueError(f"{name!r}: labels are whole numbers, got {labels.dtype}")
        known = [0, *(value for value, _ in group.labels.values())]
        for value in np.setdiff1d(labels, known)[:1]:
            raise ValueError(f"{name!r}: no label has the value {value}")
        return labels.astype(np.int64)

    @classmethod
    def from_segmented_points(cls, coords: np.ndarray) -> SpatialGraph:
        """Build a chain-only graph (one polyline per segment) from ``(N, 4)``.

        Each unique segment id becomes one edge with degree-1 endpoints
        (two new vertices per segment, indexed ``2k`` and ``2k+1``). Used by
        the stitcher to turn its merged ``(N, 4)`` array into a writeable
        graph object without losing topology.
        """
        coords = np.asarray(coords)
        if coords.ndim != 2 or coords.shape[1] != 4:
            raise ValueError(f"coords must be (N, 4) [seg_id, x, y, z]; got {coords.shape}")
        coords = _drop_single_point_filaments(coords)
        coords = _reorder_segments_id(coords)

        if coords.shape[0] == 0:
            return cls(
                vertices=np.zeros((0, 3), dtype=np.float32),
                edge_connectivity=np.zeros((0, 2), dtype=np.int32),
                num_edge_points=np.zeros((0,), dtype=np.int32),
                point_coordinates=np.zeros((0, 3), dtype=np.float32),
            )

        seg_ids = coords[:, 0].astype(np.int64)
        change = np.flatnonzero(np.diff(seg_ids)) + 1
        start_idx = np.concatenate(([0], change))
        end_idx = np.concatenate((change, [coords.shape[0]]))
        n_segments = int(start_idx.shape[0])

        # Vertices: start_xyz, end_xyz, interleaved per segment.
        seg_starts = coords[start_idx, 1:4]
        seg_ends = coords[end_idx - 1, 1:4]
        vertices = np.empty((n_segments * 2, 3), dtype=np.float32)
        vertices[0::2] = seg_starts
        vertices[1::2] = seg_ends

        edge_connectivity = np.column_stack(
            (np.arange(0, 2 * n_segments, 2), np.arange(1, 2 * n_segments, 2))
        ).astype(np.int32)
        num_edge_points = (end_idx - start_idx).astype(np.int32)
        point_coordinates = coords[:, 1:4].astype(np.float32)

        return cls(
            vertices=vertices,
            edge_connectivity=edge_connectivity,
            num_edge_points=num_edge_points,
            point_coordinates=point_coordinates,
        )


# ---------------------------------------------------------------------------
# Header parsing helpers
# ---------------------------------------------------------------------------


def _peek_header(p: str, n: int = 16384) -> str:
    """Decode the first ``n`` bytes as ISO-8859-1 for format sniffing."""
    with open(p, "rb") as f:
        return f.read(n).decode(_ENC, errors="ignore")


def _parse_header_lines(
    lines: list[str],
) -> tuple[dict[str, int], dict[int, tuple[str, int, np.dtype, str]]]:
    """Return ``(counts, specs)`` for every ``@N`` block declared in ``lines``.

    ``counts`` maps each declared location (``VERTEX``, ``EDGE``, ...) to its row count.
    ``specs[N]`` is ``(location, ncols, dtype, field_name)``.
    """
    counts: dict[str, int] = {}
    specs: dict[int, tuple[str, int, np.dtype, str]] = {}
    for line in lines:
        m = _DEFINE_RE.match(line)
        if m:
            counts[m.group(1)] = int(m.group(2))
            continue
        m = _DECL_RE.match(line)
        if m:
            section, base, k, name, n = m.group(1, 2, 3, 4, 5)
            ncols = int(k) if k else 1
            dtype = _WIRE_DTYPES[base]
            specs[int(n)] = (section, ncols, dtype, name)
    return counts, specs


_COORDINATES_RE = re.compile(r'^\s*Coordinates\s+"([^"]+)"')
_UNIT_ALIASES = {
    "\u00c5": "A",
    "A": "A",
    "angstrom": "A",
    "Angstrom": "A",
    "nm": "nm",
    "nanometer": "nm",
    "um": "um",
    "\u03bcm": "um",
    "\u00b5m": "um",
    "micron": "um",
    "m": "m",
}


def _coordinate_unit(lines: list[str]) -> str:
    """The header's ``Coordinates "<unit>"`` field as ``A``/``nm``/``um``/``m``.

    Defaults to ``A`` when absent; an unknown unit is returned unchanged.
    """
    for line in lines:
        m = _COORDINATES_RE.match(line)
        if m:
            u = m.group(1).strip()
            return _UNIT_ALIASES.get(u, u)
    return "A"


def _label_groups(lines: list[str], fields: set[str]) -> dict[str, LabelGroup]:
    """
    The label groups of a header, those of the int ``fields`` only, by field.

    Nothing here fails a read: a value or colour that is none is left out. Labels inside labels
    come as one list; a name that is taken gets the outer label's name in front.
    """
    groups: dict[str, LabelGroup] = {}
    labels: dict[str, tuple[int, Color]] = {}
    seen = set()  # the values of ``labels``
    start = next((i for i, line in enumerate(lines) if line.strip().startswith("Parameters")), 0)
    # A text over several lines (the history of Amira's modules) may hold braces of its own.
    header = re.sub(r'"(?:[^"\\]|\\.)*"', _one_line, "\n".join(lines[start:]), flags=re.S)
    blocks = []  # the open ones, outermost first: [name, value, colour]
    for line in header.split("\n"):
        text = line.strip().rstrip(",")
        if text.endswith("{"):
            name = re.sub(r'[\s{}",]+', "_", text[:-1].strip(' "')) or "_"
            blocks.append([name, 0, LabelGroup.color])
        elif text == "}" and blocks:
            name, value, color = blocks.pop()
            if len(blocks) == 1:  # a block of Parameters: all its labels are read
                if name in fields:
                    groups[name] = LabelGroup(labels, color)
                labels, seen = {}, set()
            elif blocks and 0 < value <= _MAX_LABEL and value not in seen:
                if name in labels:
                    name = f"{blocks[-1][0]}_{name}"
                while name in labels:
                    name = f"{name}_{value}"
                labels[name] = value, color
                seen.add(value)
        elif blocks and (m := re.fullmatch(r"Id (\d+)", text)):
            blocks[-1][1] = int(m[1])
        elif blocks and text.startswith("Color "):
            with suppress(ValueError):
                color = tuple(float(c) for c in text.split()[1:])
                blocks[-1][2] = color if _is_color(color) else LabelGroup.color
    return groups


def _one_line(text: re.Match) -> str:
    return '""' if "\n" in text[0] else text[0]


def _scale_to_A(coords: np.ndarray, unit: str) -> np.ndarray:
    """Convert ``coords`` to Ångströms if a non-Å unit is declared."""
    if unit == "A":
        return coords
    if unit == "nm":
        return coords * 10.0
    if unit == "um":
        return coords * 1.0e4
    if unit == "m":
        return coords * 1.0e10
    return coords  # unknown unit — leave as-is


# ---------------------------------------------------------------------------
# ASCII spatial-graph reader
# ---------------------------------------------------------------------------


_Blocks = tuple[
    list[str], dict[str, int], dict[int, tuple[str, int, np.dtype, str]], dict[int, np.ndarray]
]


def _read_ascii_blocks(p: str) -> _Blocks:
    """``(header_lines, counts, specs, blocks)`` of an ASCII AmiraMesh file."""
    with open(p, encoding=_ENC) as f:
        raw = f.read()
    try:
        header_end = raw.index(_DATA_MARKER_TXT)
    except ValueError as e:
        raise AmiraFormatError(f"{_osp.basename(p)}: '{_DATA_MARKER_TXT}' marker not found") from e

    header_lines = [ln for ln in raw[:header_end].splitlines() if ln.strip()]
    counts, specs = _parse_header_lines(header_lines)

    # Body = everything after the marker line. Walk it once, slicing each
    # block according to the row count its spec implies; a stray "@N"
    # literal in the (already-past) Parameters block can't reach us.
    body_lines = raw[header_end:].splitlines()[1:]
    blocks: dict[int, np.ndarray] = {}
    i = 0
    n_body = len(body_lines)
    while i < n_body:
        line = body_lines[i].strip()
        if not line:
            i += 1
            continue
        m = _AT_LINE_RE.match(line)
        if not m:
            i += 1
            continue
        n = int(m.group(1))
        spec = specs.get(n)
        if spec is None:
            i += 1
            while i < n_body and not _AT_LINE_RE.match(body_lines[i].strip()):
                i += 1
            continue
        section, ncols, dtype, _name = spec
        rows = counts.get(section, 0)
        # Parse ASCII floats into float64: the wire dtype (<f4) is only a hint
        # about the original binary precision, not the precision of the textual
        # decimal in the file; a float32 buffer would truncate it to ~7 significant
        # digits.
        parse_dtype = np.dtype(np.float64) if dtype.kind == "f" else np.dtype(np.int64)
        rows_buf = np.empty((rows, ncols), dtype=parse_dtype)
        r = 0
        i += 1
        while r < rows and i < n_body:
            tok_line = body_lines[i].strip()
            if not tok_line:
                i += 1
                continue
            if _AT_LINE_RE.match(tok_line):
                raise AmiraFormatError(
                    f"{_osp.basename(p)}: block @{n} ({section}) declared "
                    f"{rows} rows but found {r} before next @N"
                )
            parts = tok_line.split()
            if len(parts) < ncols:
                raise AmiraFormatError(
                    f"{_osp.basename(p)}: block @{n} row {r} has "
                    f"{len(parts)} columns; expected {ncols}"
                )
            try:
                rows_buf[r] = [
                    (float(parts[j]) if parse_dtype.kind == "f" else int(parts[j]))
                    for j in range(ncols)
                ]
            except ValueError as e:
                raise AmiraFormatError(
                    f"{_osp.basename(p)}: malformed value in block @{n} " f"row {r}: {tok_line!r}"
                ) from e
            r += 1
            i += 1
        if r != rows:
            raise AmiraFormatError(
                f"{_osp.basename(p)}: block @{n} ({section}) declared "
                f"{rows} rows but only {r} parsed"
            )
        blocks[n] = rows_buf

    return header_lines, counts, specs, blocks


# ---------------------------------------------------------------------------
# Binary spatial-graph reader
# ---------------------------------------------------------------------------


def _read_binary_blocks(p: str, order: str = "<") -> _Blocks:
    """``(header_lines, counts, specs, blocks)`` of a binary AmiraMesh or Avizo file.

    ``order`` is the file's byte order (``"<"`` little-endian, ``">"`` big-endian); the blocks
    come back in this machine's byte order.
    """
    with open(p, "rb") as f:
        raw = f.read()
    pos = raw.find(_DATA_MARKER_BIN)
    if pos < 0:
        raise AmiraFormatError(f"{_osp.basename(p)}: binary '{_DATA_MARKER_TXT}' marker not found")
    header_text = raw[:pos].decode(_ENC, errors="ignore")
    header_lines = [ln for ln in header_text.splitlines() if ln.strip()]
    counts, specs = _parse_header_lines(header_lines)

    body = raw[pos + len(_DATA_MARKER_BIN) :]
    blocks: dict[int, np.ndarray] = {}
    p_idx = 0
    n_body = len(body)
    while p_idx < n_body:
        if body[p_idx : p_idx + 1] == b"\n":
            p_idx += 1
            continue
        if body[p_idx : p_idx + 1] != b"@":
            break
        nl = body.find(b"\n", p_idx)
        if nl < 0:
            break
        try:
            n = int(body[p_idx + 1 : nl])
        except ValueError:
            break
        p_idx = nl + 1
        spec = specs.get(n)
        if spec is None:
            break
        section, ncols, dtype, _name = spec
        dtype = dtype.newbyteorder(order)
        rows = counts.get(section, 0)
        nbytes = rows * ncols * dtype.itemsize
        if p_idx + nbytes > n_body:
            raise AmiraFormatError(
                f"{_osp.basename(p)}: block @{n} truncated "
                f"(expected {nbytes} bytes, body has {n_body - p_idx})"
            )
        arr = np.frombuffer(body[p_idx : p_idx + nbytes], dtype=dtype)
        if not dtype.isnative:
            arr = arr.astype(dtype.newbyteorder("="))
        blocks[n] = arr.reshape(rows, ncols)
        p_idx += nbytes

    return header_lines, counts, specs, blocks


def _read_blocks(p: str) -> _Blocks:
    """Read any AmiraMesh or Avizo data file into its declared blocks: ASCII, or binary in
    either byte order (the encoding comes from the first line, as for volumes)."""
    is_ascii, order = _banner_encoding(_peek_header(p, n=256).split("\n", 1)[0], p)
    if is_ascii:
        return _read_ascii_blocks(p)
    return _read_binary_blocks(p, order)


def _assemble_spatial_graph(
    p: str,
    header_lines: list[str],
    counts: dict[str, int],
    specs: dict[int, tuple[str, int, np.dtype, str]],
    blocks: dict[int, np.ndarray],
) -> SpatialGraph:
    """Common reducer: extract the four core fields and route everything else."""

    def _pick(name: str) -> np.ndarray | None:
        for n, (_sec, _nc, _dt, nm) in specs.items():
            if nm == name and n in blocks:
                return blocks[n]
        return None

    vertices = _pick("VertexCoordinates")
    edge_conn = _pick("EdgeConnectivity")
    num_pts = _pick("NumEdgePoints")
    pt_coords = _pick("EdgePointCoordinates")
    missing = [
        nm
        for nm, arr in (
            ("VertexCoordinates", vertices),
            ("EdgeConnectivity", edge_conn),
            ("NumEdgePoints", num_pts),
            ("EdgePointCoordinates", pt_coords),
        )
        if arr is None
    ]
    if missing:
        raise AmiraFormatError(
            f"{_osp.basename(p)}: missing required field(s): {', '.join(missing)}"
        )

    if vertices.shape[0] != counts.get("VERTEX", vertices.shape[0]):
        raise AmiraFormatError(
            f"{_osp.basename(p)}: VERTEX count mismatch "
            f"({vertices.shape[0]} vs {counts.get('VERTEX')})"
        )
    if edge_conn.shape[0] != counts.get("EDGE", edge_conn.shape[0]):
        raise AmiraFormatError(
            f"{_osp.basename(p)}: EDGE count mismatch "
            f"({edge_conn.shape[0]} vs {counts.get('EDGE')})"
        )
    if pt_coords.shape[0] != counts.get("POINT", pt_coords.shape[0]):
        raise AmiraFormatError(
            f"{_osp.basename(p)}: POINT count mismatch "
            f"({pt_coords.shape[0]} vs {counts.get('POINT')})"
        )

    # Upcast to float64 regardless of source: binary blocks are float32 on the
    # wire, ASCII blocks are parsed as float64 directly. Coordinate arrays end
    # up at the same precision either way.
    unit = _coordinate_unit(header_lines)
    vertices = _scale_to_A(vertices.astype(np.float64), unit)
    pt_coords = _scale_to_A(pt_coords.astype(np.float64), unit)

    vertex_int: dict[str, np.ndarray] = {}
    vertex_float: dict[str, np.ndarray] = {}
    edge_int: dict[str, np.ndarray] = {}
    edge_float: dict[str, np.ndarray] = {}
    point_int: dict[str, np.ndarray] = {}
    point_float: dict[str, np.ndarray] = {}
    consumed = {
        "VertexCoordinates",
        "EdgeConnectivity",
        "NumEdgePoints",
        "EdgePointCoordinates",
    }
    for n, (section, ncols, dtype, name) in specs.items():
        if name in consumed or n not in blocks:
            continue
        arr = blocks[n]
        if ncols == 1:
            arr = arr.ravel()
        # Promote floats to float64 for consistency across binary / ASCII
        # sources; integer fields keep their wire type since precision isn't
        # at stake. Amira marks missing values in optional fields with signalling
        # NaNs; they stay NaN, without numpy's "invalid value" warning.
        if dtype.kind == "f":
            with np.errstate(invalid="ignore"):
                arr = arr.astype(np.float64)
        if section == "VERTEX":
            (vertex_int if dtype.kind in "iu" else vertex_float)[name] = arr
        elif section == "EDGE":
            (edge_int if dtype.kind in "iu" else edge_float)[name] = arr
        elif section == "POINT":
            (point_int if dtype.kind in "iu" else point_float)[name] = arr

    return SpatialGraph(
        vertices=vertices,
        edge_connectivity=edge_conn.astype(np.int32),
        num_edge_points=num_pts.astype(np.int32).ravel(),
        point_coordinates=pt_coords,
        vertex_int_fields=vertex_int,
        vertex_float_fields=vertex_float,
        edge_int_fields=edge_int,
        edge_float_fields=edge_float,
        point_int_fields=point_int,
        point_float_fields=point_float,
        label_groups=_label_groups(header_lines, {*vertex_int, *edge_int, *point_int}),
    )


def read_spatial_graph(p: str) -> SpatialGraph:
    """Load an Amira spatial-graph ``.am`` file (ASCII or binary).

    All declared per-element fields are decoded into the typed dicts on the
    returned :class:`SpatialGraph`. Coordinates are normalised to Ångströms.
    """
    return _assemble_spatial_graph(p, *_read_blocks(p))


def read_segmented_points(p: str) -> np.ndarray:
    """``(N, 4)`` ``[seg_id, x, y, z]`` of a spatial graph, in Å.

    ``seg_id`` is the Amira edge index. Coordinates are as stored: no volume
    offset is subtracted and no pixel-size scaling is applied.
    """
    return read_spatial_graph(p).segmented_points()


# ---------------------------------------------------------------------------
# Volume (image lattice) reader
# ---------------------------------------------------------------------------


_LATTICE_DEF_RE = re.compile(r"^\s*define\s+Lattice\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_BBOX_RE = re.compile(
    r"^\s*BoundingBox\s+"
    r"(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s+"
    r"(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s+"
    r"(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*,?\s*$"
)


# ---------------------------------------------------------------------------
# Serial Section Aligner stack (curated Amira stitch)
# ---------------------------------------------------------------------------


@dataclass
class SerialSectionStack:
    """
    The microtubule joins of an Amira Serial Section Aligner ``SerialSectionStack`` file.

    One entry per interface ``k`` (section ``k`` to section ``k + 1``):

    * ``matches[k]`` — ``[m, 4]`` rows ``(edge_a, end_a, edge_b, end_b)``: ``a`` on section
      ``k``, ``b`` on section ``k + 1``; ``edge`` is the Amira edge index in that section's
      spatial graph, ``end`` is ``0`` for its first point and ``1`` for its last.
    * ``match_types[k]`` — ``[m]``: ``0`` manual, ``1`` automatic, ``2`` temporary.
    * ``end_states[k]`` — ``(states_a, states_b)``, one state per end of every edge of the
      two sections (index ``2 · edge + end``): ``0`` undefined, ``1`` matched, ``11``
      matched automatically, ``2`` unmatched (no partner across this interface).
    """

    matches: list[np.ndarray]
    match_types: list[np.ndarray]
    end_states: list[tuple[np.ndarray, np.ndarray]]

    UNMATCHED = 2


def read_serial_section_stack(p: str) -> SerialSectionStack:
    """Read the joins and end states of an Amira ``SerialSectionStack`` file.

    The layout follows the Serial Section Aligner's ``HxSerialSectionStack::saveAmiraMesh``
    (zibamira/SerialSectionAligner); landmarks, colours and section boxes are not read.
    """
    _header, counts, specs, blocks = _read_blocks(p)
    by_name = {(s[0], s[3]): blocks[n] for n, s in specs.items() if n in blocks}

    def data(location: str, name: str, ncols: int) -> np.ndarray:
        if (location, name) in by_name:
            return np.asarray(by_name[(location, name)]).reshape(-1, ncols).astype(np.int64)
        if location in counts and counts[location] == 0:
            return np.zeros((0, ncols), np.int64)
        raise AmiraFormatError(
            f"{_osp.basename(p)}: not a SerialSectionStack (no {location} {{ {name} }})"
        )

    n_match = data("SECTION_CHANGES", "Matchings", 1).ravel()
    n_ends = data("SECTION_CHANGES", "MicrotubuleEnds", 2)
    matches = data("MATCHINGS", "Matches", 4)
    types = data("MATCHINGS", "Types", 1).ravel()
    states = data("MICROTUBULE_ENDS", "States", 1).ravel() & 0x7FFF  # bit 15: "forbidden"
    if n_match.sum() != len(matches) or n_ends.sum() != len(states):
        raise AmiraFormatError(f"{_osp.basename(p)}: per-interface counts do not add up")

    m_off = np.concatenate([[0], np.cumsum(n_match)])
    e_off = np.concatenate([[0], np.cumsum(n_ends.sum(1))])
    return SerialSectionStack(
        matches=[matches[m_off[k] : m_off[k + 1]] for k in range(len(n_match))],
        match_types=[types[m_off[k] : m_off[k + 1]] for k in range(len(n_match))],
        end_states=[
            (states[e_off[k] : e_off[k] + a], states[e_off[k] + a : e_off[k + 1]])
            for k, (a, _b) in enumerate(n_ends)
        ],
    )


_LATTICE_DECL_RE = re.compile(r"^\s*Lattice\s*\{\s*(\w+)\s+(\w+)\s*\}\s*(?:=\s*)?@(\d+)(.*)$")
_LATTICE_TYPES = {"byte": "u1", "sbyte": "i1", "short": "i2", "ushort": "u2", "float": "f4"}


def _banner_encoding(first_line: str, p: str) -> tuple[bool, str]:
    """``(is_ascii, byte_order)`` from an AmiraMesh or Avizo banner (the file's first line).

    ``BINARY-LITTLE-ENDIAN`` is little-endian; plain ``BINARY`` is big-endian in Amira.
    """
    if "ASCII" in first_line:
        return True, "<"
    if "BINARY-LITTLE-ENDIAN" in first_line:
        return False, "<"
    if "BINARY" in first_line:
        return False, ">"
    raise AmiraFormatError(
        f"{_osp.basename(p)}: not an AmiraMesh or Avizo file "
        f"(first line {first_line.strip()[:60]!r} names no ASCII or BINARY encoding)"
    )


def _parse_volume_header(text: str, p: str):
    """Header facts of an image lattice, from the text before its data section.

    The data type, with its byte order, comes from the ``Lattice { <type> <name> } @1``
    declaration and the first line. Label fields, files with more than one lattice and
    compressed lattices are refused: none of them can be read as one plain volume.
    """
    name = _osp.basename(p)
    cut = text.find("\n@1\n")
    header = text if cut < 0 else text[:cut]
    lines = header.splitlines()
    is_ascii, order = _banner_encoding(lines[0] if lines else "", p)
    nx = ny = nz = None
    bbox = None
    decls = []
    for line in lines:
        m = _LATTICE_DEF_RE.match(line)
        if m:
            nx, ny, nz = int(m.group(1)), int(m.group(2)), int(m.group(3))
            continue
        m = _BBOX_RE.match(line)
        if m:
            bbox = [float(g) for g in m.groups()]
            continue
        m = _LATTICE_DECL_RE.match(line)
        if m:
            decls.append(m)

    if nx is None or ny is None or nz is None:
        raise AmiraFormatError(f"{name}: 'define Lattice nx ny nz' not found")
    if not decls:
        raise AmiraFormatError(f"{name}: no 'Lattice {{ <type> <name> }} @1' declaration found")
    if len(decls) > 1:
        raise AmiraFormatError(
            f"{name}: more than one Lattice field ({', '.join(d.group(2) for d in decls)}); "
            "save the image field alone"
        )
    type_name, field_name, _n, rest = decls[0].groups()
    if field_name == "Labels" or re.search(r"^\s*Materials\s*\{", header, re.MULTILINE):
        raise AmiraFormatError(f"{name}: an Amira label field, not an image volume")
    if rest.strip().startswith("("):
        raise AmiraFormatError(
            f"{name}: compressed lattice {rest.strip()}; save it uncompressed in Amira"
        )
    if type_name not in _LATTICE_TYPES:
        raise AmiraFormatError(
            f"{name}: unsupported Lattice data type {type_name!r} "
            "(expected byte, sbyte, short, ushort or float)"
        )
    dtype = np.dtype(order + _LATTICE_TYPES[type_name])
    return nx, ny, nz, bbox, dtype, _coordinate_unit(lines), is_ascii


def _pixel_size_A(
    nx: int, bbox: list[float] | None, unit: str
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``(pixel_size_A, physical_size, transformation)``, all in Å.

    Pixel size is the X-extent of the BoundingBox divided by ``nx - 1``. Mirrors
    the historical derivation. ``physical_size`` is the BoundingBox's upper corner
    ``(x, y, z)`` and ``transformation`` its lower corner, the origin: the position of
    voxel ``(0, 0, 0)`` in the frame the volume's spatial graph is drawn in.
    """
    if bbox is None or len(bbox) != 6:
        return 1.0, np.zeros(3), np.zeros(3)
    tx, x_hi, ty, y_hi, tz, z_hi = bbox
    to_A = float(_scale_to_A(np.array(1.0), unit))
    physical_size = np.array([x_hi, y_hi, z_hi], dtype=float) * to_A
    transformation = np.array([tx, ty, tz], dtype=float) * to_A
    px = (x_hi - tx) / max(nx - 1, 1) * to_A
    return round(float(px), 3), physical_size, transformation


def _volume_layout(p: str):
    """Header facts of an AmiraMesh image lattice, read without touching the voxels.

    :return: ``(nx, ny, nz, dtype, pixel_size_A, physical_size, origin, is_ascii,
        data_offset)``; ``data_offset`` is the byte offset of the first voxel.
    """
    head = _peek_header(p, n=32768)
    nx, ny, nz, bbox, dtype, unit, is_ascii = _parse_volume_header(head, p)
    px, physical_size, transformation = _pixel_size_A(nx, bbox, unit)
    if is_ascii:
        offset = _find_ascii_lattice_offset(p)
        if offset < 0:
            raise AmiraFormatError(f"{_osp.basename(p)}: ASCII data section (@1) not found")
    else:
        # Read from the '@1' marker: Amira (and AmiraVolumeWriter) end the
        # file with a newline after the data, so taking the last bytes of the file
        # would read that newline as a voxel and shift the volume one voxel in x.
        offset = head.find("\n@1\n")
        if offset < 0:
            raise AmiraFormatError(f"{_osp.basename(p)}: binary '@1' data marker not found")
        offset += 4
    return nx, ny, nz, dtype, px, physical_size, transformation, is_ascii, offset


class LazyAmiraVolume(RawVolume):
    """
    A read-only ``[Z, Y, X]`` view of an Amira image lattice that reads only what is asked.

    Opening reads the header alone. ``vol[k]`` (one Z index) and ``vol[a:b:s]`` (a Z
    slice) read just those slices from disk, so a caller that walks a volume slab by slab,
    or needs only its top and bottom faces, never holds the whole multi-GB lattice.
    ``downscale`` decimates all three axes on read, exactly like ``volume[::d, ::d, ::d]``:
    Z indices count decimated slices. An ``sbyte`` lattice is shifted to ``uint8``
    (``-128`` → 0); other types keep their type, in this machine's byte order. Binary lattices
    are read in either byte order, ASCII ones as text. ``np.asarray(vol)`` reads the whole
    (decimated) volume.

    An ASCII lattice is read slab by slab too. Numbers in text have different lengths, so on
    the first read the data section is parsed once, one slice at a time, to record where
    each slice starts (kept for the file while it is unchanged, so other views of it are
    not parsed again); a read then parses only the slices asked for.

    :param path: the ``.am`` image file.
    :param downscale: integer decimation step for all three axes (``>= 1``).
    :raises AmiraFormatError: a malformed header, or a binary file shorter than its header
        says (checked on opening, not halfway through a read). An ASCII file with fewer
        values than its header says is refused on its first read.
    """

    format = "amira"

    def __init__(self, path: str, downscale: int = 1):
        nx, ny, nz, dtype, px, physical_size, origin, is_ascii, offset = _volume_layout(path)
        self._ascii = is_ascii
        super().__init__(
            path,
            offset,
            (nz, ny, nx),
            dtype,
            downscale=downscale,
            shift_signed_bytes=np.dtype(dtype) == np.int8,
            error=AmiraFormatError,
        )
        self.pixel_size = px  # Å, of the full-resolution lattice
        self.physical_size = physical_size
        self.origin = origin

    def _check_size(self) -> None:
        if not self._ascii:
            super()._check_size()

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """A block read through a memory map (:meth:`RawVolume.crop`); binary lattices only.

        :raises ValueError: on an ASCII lattice, whose slices have no fixed byte offsets.
        """
        if self._ascii:
            raise ValueError(
                f"{_osp.basename(self.path)}: an ASCII lattice cannot be cropped; "
                "save it as binary"
            )
        return super().crop(lo_zyx, hi_zyx)

    def _read(self, ks: range) -> np.ndarray:
        """Decimated slices ``ks`` as one ``[len(ks), Y', X']`` array."""
        if not self._ascii:
            return super()._read(ks)
        offsets = _ascii_slice_offsets(self.path, self._offset, self._dims, self._file_dtype)
        _, ny, nx = self._dims
        d = self.downscale
        plane = ny * nx
        with open(self.path, "rb") as f:
            if d == 1 and ks.step == 1 and len(ks) > 0:
                # One contiguous run of slices: a single parse.
                f.seek(int(offsets[ks.start]))
                out = _parse_ascii(f, self._file_dtype, len(ks) * plane, self.path, ks.start)
                if out.size != len(ks) * plane:
                    self._short(ks.stop - 1)
                out = out.reshape(len(ks), ny, nx)
            else:
                out = np.empty((len(ks), self.shape[1], self.shape[2]), self._file_dtype)
                for i, k in enumerate(ks):
                    f.seek(int(offsets[k * d]))
                    raw = _parse_ascii(f, self._file_dtype, plane, self.path, k * d)
                    if raw.size != plane:
                        self._short(k)
                    out[i] = raw.reshape(ny, nx)[::d, ::d]
        return self._native(out)


# Slice offsets of ASCII lattices, per file while it is unchanged and per layout read from its
# header: (path, size, mtime, data offset, dimensions, type) -> offsets.
_ASCII_OFFSETS: dict[tuple, np.ndarray] = {}


def _parse_ascii(f, dtype, count: int, path: str, k: int | None = None) -> np.ndarray:
    """Up to ``count`` values of an ASCII lattice from ``f``'s position (fewer at the end of
    the file); ``k`` is the first slice read, for the message.

    :raises AmiraFormatError: text that is not a number before ``count`` values were read.
    """
    try:
        return np.fromfile(f, dtype=dtype, sep=" ", count=count)
    except ValueError as e:  # NumPy: "could not be read to its end due to unmatched data"
        where = "" if k is None else f" (from slice {k})"
        raise AmiraFormatError(
            f"{_osp.basename(path)}: the lattice holds text that is not a number{where}"
        ) from e


def _ascii_slice_offsets(path: str, offset: int, dims: tuple[int, int, int], dtype) -> np.ndarray:
    """Byte offsets of the slices of an ASCII lattice (see :func:`_scan_ascii_offsets`),
    scanned once per file and layout, and kept while the file's size and modification time
    stay the same."""
    st = stat(path)
    layout = (int(offset), tuple(int(n) for n in dims), np.dtype(dtype).str)
    key = (_osp.realpath(path), st.st_size, st.st_mtime_ns, *layout)
    if key not in _ASCII_OFFSETS:
        _ASCII_OFFSETS[key] = _scan_ascii_offsets(path, offset, dims, dtype)
    return _ASCII_OFFSETS[key]


def _scan_ascii_offsets(path: str, offset: int, dims: tuple[int, int, int], dtype) -> np.ndarray:
    """``nz + 1`` byte offsets of an ASCII lattice: where each full-resolution slice's first
    value starts, then the end of the last value.

    Parses the data section from ``offset`` one slice at a time (one slice of values in
    memory) and records the file position after each; NumPy's text parser leaves it at the
    next value. Anything after the last value (another data block) is not read.

    :raises AmiraFormatError: fewer values than ``nz * ny * nx``, or text that is not a number.
    """
    nz, ny, nx = (int(n) for n in dims)
    plane = ny * nx
    offsets = np.empty(nz + 1, dtype=np.int64)
    with open(path, "rb") as f:
        f.seek(offset)
        offsets[0] = f.tell()
        for k in range(nz):
            got = _parse_ascii(f, dtype, plane, path, k).size
            if got != plane:
                raise AmiraFormatError(
                    f"{_osp.basename(path)}: lattice has {k * plane + got} voxels, "
                    f"expected {nz * plane}"
                )
            offsets[k + 1] = f.tell()
    return offsets


def _find_ascii_lattice_offset(p: str) -> int:
    """Byte offset to the start of an ASCII Lattice ``@1`` data section.

    Streams the file in 1 MiB chunks looking for ``\\n@1\\n`` so a multi-GB
    body is never loaded into RAM more than once.
    """
    marker = b"\n@1\n"
    keep = len(marker) - 1
    pos = 0
    buf = b""
    with open(p, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                return -1
            buf += chunk
            idx = buf.find(marker)
            if idx >= 0:
                return pos + idx + len(marker)
            if len(buf) > keep:
                pos += len(buf) - keep
                buf = buf[-keep:]


# ---------------------------------------------------------------------------
# Small array helpers (used by the writer's V2 synthesis path)
# ---------------------------------------------------------------------------


def _reorder_segments_id(coord: np.ndarray) -> np.ndarray:
    """Rewrite the segment-ID column to a dense ``0..N-1`` range, preserving order."""
    if coord.shape[0] == 0:
        return coord
    _, inv = np.unique(coord[:, 0], return_inverse=True)
    out = coord.copy()
    out[:, 0] = inv.astype(out.dtype)
    return out


def _drop_single_point_filaments(coord: np.ndarray) -> np.ndarray:
    """Remove segments with only one polyline point (not a valid Amira edge)."""
    if coord.shape[0] == 0:
        return coord
    uniq, counts = np.unique(coord[:, 0], return_counts=True)
    return coord[np.isin(coord[:, 0], uniq[counts > 1])]


# ---------------------------------------------------------------------------
# Spatial-graph writer
# ---------------------------------------------------------------------------


def _default_sg_banner(binary: bool = False) -> list[str]:
    year = datetime.now().year
    magic = "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0" if binary else "# ASCII Spatial Graph"
    return [
        magic,
        "# PANDORICA - Serial Stitcher",
        f"# pandorica v{__version__}",
        f"# PolyForm Noncommercial 1.0.0 * 2026-{year} * Robert Kiewisz",
    ]


def _merge_extra_fields(
    sg_dict: dict[str, np.ndarray],
    extra: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    """Right-biased merge: ``extra`` overrides ``sg_dict``."""
    out = dict(sg_dict)
    if extra:
        for k, v in extra.items():
            out[k] = np.asarray(v)
    return out


def _validate_field_lengths(
    sg: SpatialGraph,
    vertex_int: dict[str, np.ndarray],
    vertex_float: dict[str, np.ndarray],
    edge_int: dict[str, np.ndarray],
    edge_float: dict[str, np.ndarray],
    point_int: dict[str, np.ndarray],
    point_float: dict[str, np.ndarray],
) -> None:
    def _check(scope: str, expected: int, fields: dict[str, np.ndarray]) -> None:
        for name, arr in fields.items():
            if arr.shape[0] != expected:
                raise ValueError(
                    f"{scope} field {name!r}: length {arr.shape[0]} "
                    f"does not match {scope} count {expected}"
                )

    _check("VERTEX", sg.n_vertices, vertex_int)
    _check("VERTEX", sg.n_vertices, vertex_float)
    _check("EDGE", sg.n_edges, edge_int)
    _check("EDGE", sg.n_edges, edge_float)
    _check("POINT", sg.n_points, point_int)
    _check("POINT", sg.n_points, point_float)


def write_spatial_graph(
    p: str,
    data: np.ndarray | SpatialGraph,
    *,
    binary: bool = False,
    history: list[str] | None = None,
    vertex_int_fields: dict[str, np.ndarray] | None = None,
    vertex_float_fields: dict[str, np.ndarray] | None = None,
    edge_int_fields: dict[str, np.ndarray] | None = None,
    edge_float_fields: dict[str, np.ndarray] | None = None,
    point_int_fields: dict[str, np.ndarray] | None = None,
    point_float_fields: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a spatial-graph ``.am`` file at ``p``.

    ---------------------------------------------------------------------
    HOW TO FORMAT YOUR INPUT
    ---------------------------------------------------------------------

    **1. Pick a shape for** ``data``::

        # Option A — segmented polyline points, one row per sample:
        #   (N, 4) float array, columns = [segment_id, x, y, z]
        #   Coordinates in Ångströms. Rows of the same segment_id must
        #   be contiguous and ordered along the spline. The writer
        #   synthesises chain endpoints (two vertices per segment).
        #
        #   Use this when you have a "merged points" array from the
        #   stitcher or a custom pipeline.
        coords = np.array([
            [0, x0, y0, z0],   # segment 0, sample 0
            [0, x1, y1, z1],   # segment 0, sample 1
            [1, x0, y0, z0],   # segment 1, sample 0
            ...
        ])
        write_spatial_graph("out.am", coords)

        # Option B — full SpatialGraph (round-trips read_spatial_graph
        # losslessly, preserves arbitrary VERTEX/EDGE topology):
        sg = read_spatial_graph("in.am")
        write_spatial_graph("out.am", sg)

    **2. Add labels / scores via the** ``*_fields`` **kwargs.**

    Every kwarg is a ``{name: 1-D array}`` dict. The array length must
    match the count of its scope (VERTEX / EDGE / POINT). Names become
    Amira field names verbatim — keep them ``[A-Za-z_][A-Za-z0-9_]*``.

    +----------------------+----------+----------+--------------------------+
    | kwarg                | one per  | dtype    | typical use              |
    +======================+==========+==========+==========================+
    | vertex_int_fields    | VERTEX   | int      | endpoint kind / category |
    | vertex_float_fields  | VERTEX   | float    | per-end scalar           |
    | edge_int_fields      | EDGE     | int      | per-spline class flag    |
    | edge_float_fields    | EDGE     | float    | tortuosity, length, etc. |
    | point_int_fields     | POINT    | int      | boundary / region flag   |
    | point_float_fields   | POINT    | float    | thickness, quality, etc. |
    +----------------------+----------+----------+--------------------------+

    In chain-only graphs (the V2 schema produced from an ``(N, 4)``
    array) every VERTEX is degree-1, laid out as
    ``[start_e0, end_e0, start_e1, end_e1, …]``. Index even VERTEX rows
    for "start of spline" labels, odd rows for "end of spline".

    **3. Worked example — labels at all three levels.**

    ::

        from pandorica.io.amira import (
            SpatialGraph, write_spatial_graph, read_spatial_graph,
        )

        coords = ...                              # (N, 4) [seg, x, y, z]
        sg = SpatialGraph.from_segmented_points(coords)

        write_spatial_graph(
            "labelled.am", sg,
            edge_int_fields   = {"IsGood":    np.array([1, 0, 1, ...])},
            edge_float_fields = {"Tortuosity": np.array([1.05, 1.22, ...])},
            point_int_fields  = {"BoundaryFlag": np.array([1, 0, 0, ...])},
            point_float_fields= {"thickness":  np.array([2.5, 2.6, ...])},
            vertex_int_fields = {"EndpointKind": np.tile([1, 2], sg.n_edges)},
            history           = ["pandorica labelled run on 2026-05-30"],
        )

    Labels with names and colours, which Amira lists and selects by, go on the graph first
    (:meth:`SpatialGraph.with_labels`): on nodes, on segments, on points or on entire segments.

    **4. Field merging.**

    When ``data`` is a SpatialGraph that already carries fields (e.g.
    from a fresh read), kwargs **override** matching names and **add**
    new ones. Pass an empty dict to keep existing values untouched.

    **5. ASCII vs binary.**

    Default is ASCII (``# ASCII Spatial Graph`` magic, ``.17e`` float
    text — round-trip-safe for float64). Set ``binary=True`` for
    ``AmiraMesh BINARY-LITTLE-ENDIAN`` output: float fields downcast to
    ``float32`` and ints to ``int32`` on the wire, matching Amira's
    binary convention. Binary → binary round-trip is bit-equal.
    ASCII → binary loses precision below float32 (~7 digits) by design.

    **6. Pitfalls.**

    - Path must end in ``.am``.
    - ``(N, 4)`` rows must be grouped by ``segment_id`` (contiguous
      blocks). The writer drops segments with only one point and
      densifies IDs to ``0..n_segments-1`` automatically.
    - Field array dtype is enforced by which kwarg you use, not by the
      array's own dtype. A float array passed to ``edge_int_fields`` is
      coerced to ``int32`` (loss is silent — pick the right kwarg).
    - History lines are emitted verbatim as ``# <line>`` comments at
      the top of the header; keep them ASCII-safe.

    :param p: output ``.am`` path (must end in ``.am``).
    :param data: ``(N, 4)`` ``[seg_id, x, y, z]`` array, or a
        :class:`SpatialGraph`.
    :param binary: emit ``AmiraMesh BINARY-LITTLE-ENDIAN`` if ``True``,
        ASCII otherwise (default).
    :param history: optional ``# <line>`` comments stamped into the
        header (e.g. provenance / processing notes).
    :param vertex_int_fields: ``{name: (V,) int}`` per-vertex labels.
    :param vertex_float_fields: ``{name: (V,) float}`` per-vertex scalars.
    :param edge_int_fields: ``{name: (E,) int}`` per-spline labels.
    :param edge_float_fields: ``{name: (E,) float}`` per-spline scalars.
    :param point_int_fields: ``{name: (P,) int}`` per-point labels.
    :param point_float_fields: ``{name: (P,) float}`` per-point scalars.
    """
    if not p.endswith(".am"):
        raise ValueError(f"spatial graph path must end in .am: {p!r}")

    sg = data if isinstance(data, SpatialGraph) else SpatialGraph.from_segmented_points(data)

    v_int = _merge_extra_fields(sg.vertex_int_fields, vertex_int_fields)
    v_flt = _merge_extra_fields(sg.vertex_float_fields, vertex_float_fields)
    e_int = _merge_extra_fields(sg.edge_int_fields, edge_int_fields)
    e_flt = _merge_extra_fields(sg.edge_float_fields, edge_float_fields)
    p_int = _merge_extra_fields(sg.point_int_fields, point_int_fields)
    p_flt = _merge_extra_fields(sg.point_float_fields, point_float_fields)
    _validate_field_lengths(sg, v_int, v_flt, e_int, e_flt, p_int, p_flt)

    # Decl list: (block_id, section, base, name, source_array). Same shape
    # is consumed by both writers below.
    decl_blocks: list[tuple[int, str, str, str, np.ndarray]] = []
    next_id = 5
    for nm, arr in v_int.items():
        decl_blocks.append((next_id, "VERTEX", "int", nm, arr))
        next_id += 1
    for nm, arr in v_flt.items():
        decl_blocks.append((next_id, "VERTEX", "float", nm, arr))
        next_id += 1
    for nm, arr in e_int.items():
        decl_blocks.append((next_id, "EDGE", "int", nm, arr))
        next_id += 1
    for nm, arr in e_flt.items():
        decl_blocks.append((next_id, "EDGE", "float", nm, arr))
        next_id += 1
    for nm, arr in p_int.items():
        decl_blocks.append((next_id, "POINT", "int", nm, arr))
        next_id += 1
    for nm, arr in p_flt.items():
        decl_blocks.append((next_id, "POINT", "float", nm, arr))
        next_id += 1

    header_text = _build_sg_header_text(
        sg, v_int, v_flt, e_int, e_flt, p_int, p_flt, decl_blocks, binary, history
    )

    # The text header is iso-8859-1 (because of the "Å" byte). Open the file
    # binary and emit either ASCII data lines (iso-8859-1) or raw little-
    # endian bytes after the data marker; both paths use the same encoding
    # for the header.
    header = header_text.encode(_ENC)  # before the file is opened: a name may not fit
    with open(p, "wb") as f:
        f.write(header)
        if binary:
            _emit_binary_data_section(f, sg, decl_blocks)
        else:
            _emit_ascii_data_section(f, sg, decl_blocks)


def _build_sg_header_text(
    sg: SpatialGraph,
    v_int: dict[str, np.ndarray],
    v_flt: dict[str, np.ndarray],
    e_int: dict[str, np.ndarray],
    e_flt: dict[str, np.ndarray],
    p_int: dict[str, np.ndarray],
    p_flt: dict[str, np.ndarray],
    decl_blocks: list[tuple[int, str, str, str, np.ndarray]],
    binary: bool,
    history: list[str] | None,
) -> str:
    """Return the full text header, ending with ``"# Data section follows\\n"``."""
    out = list(_default_sg_banner(binary=binary))
    if history:
        out.append("")
        out.append("# PANDORICA history:")
        out.extend("# " + h if not h.startswith("#") else h for h in history)
    out.append("")
    out.append(f"define VERTEX {sg.n_vertices}")
    out.append(f"define EDGE {sg.n_edges}")
    out.append(f"define POINT {sg.n_points}")
    out.append("")
    out.append("Parameters {")
    out.append("    Units {")
    out.append('        Coordinates "\xc5"')
    out.append("    }")
    _append_units_block(out, "Vertex", list(v_int.keys()) + list(v_flt.keys()))
    _append_units_block(out, "Edge", list(e_int.keys()) + list(e_flt.keys()))
    out.append("    SpatialGraphUnitsPoint {")
    # dict.fromkeys, not a set: a set's order changes between Python processes, so two
    # identical stitches would write headers in different orders.
    for nm in dict.fromkeys(["thickness", *p_int.keys(), *p_flt.keys()]):
        out.append(f"        {nm} {{")
        out.append("            Unit -1,")
        out.append("            Dimension -1")
        out.append("        }")
    out.append("    }")
    # Label-group blocks: the graph's, and one per other int-typed VERTEX field.
    named = {nm: g for nm, g in sg.label_groups.items() if nm in {*v_int, *e_int, *p_int}}
    groups = {nm: LabelGroup({"Label0": (i + 1, (1, 0.5, 0.5))}) for i, nm in enumerate(v_int)}
    for nm, group in (groups | named).items():
        out.append(f"    {nm} {{")
        for label, (label_id, color) in group.labels.items():
            out.append(f"        {label} {{")
            out.append(f"            Color {' '.join(f'{c:.15g}' for c in color)},")
            out.append(f"            Id {label_id}")
            out.append("        }")
        out.append("        Id 0,")
        out.append(f"        Color {' '.join(f'{c:.15g}' for c in group.color)}")
        out.append("    }")
    out.append('    ContentType "HxSpatialGraph"')
    out.append("}")
    out.append("")
    out.append("VERTEX { float[3] VertexCoordinates } @1")
    out.append("EDGE { int[2] EdgeConnectivity } @2")
    out.append("EDGE { int NumEdgePoints } @3")
    out.append("POINT { float[3] EdgePointCoordinates } @4")
    for n, section, base, nm, _arr in decl_blocks:
        out.append(f"{section} {{ {base} {nm} }} @{n}")
    out.append("")
    out.append("# Data section follows")
    return "\n".join(out) + "\n"


def _append_units_block(out: list[str], kind: str, names: list[str]) -> None:
    out.append(f"    SpatialGraphUnits{kind} {{")
    for nm in names:
        out.append(f"        {nm} {{")
        out.append("            Unit -1,")
        out.append("            Dimension -1")
        out.append("        }")
    out.append("    }")


def _emit_ascii_data_section(
    f,
    sg: SpatialGraph,
    decl_blocks: list[tuple[int, str, str, str, np.ndarray]],
) -> None:
    """Write the ASCII data blocks (text lines, iso-8859-1 bytes)."""

    def w(line: str) -> None:
        f.write((line + "\n").encode(_ENC))

    w("@1")
    for row in sg.vertices:
        w(f"{float(row[0]):.17e} {float(row[1]):.17e} {float(row[2]):.17e}")
    w("")
    w("@2")
    for row in sg.edge_connectivity:
        w(f"{int(row[0])} {int(row[1])}")
    w("")
    w("@3")
    for v in sg.num_edge_points:
        w(f"{int(v)}")
    w("")
    w("@4")
    for row in sg.point_coordinates:
        w(f"{float(row[0]):.17e} {float(row[1]):.17e} {float(row[2]):.17e}")
    for n, _section, base, _nm, arr in decl_blocks:
        w("")
        w(f"@{n}")
        flat = np.asarray(arr).ravel()
        if base == "int":
            for v in flat:
                w(f"{int(v)}")
        else:
            for v in flat:
                w(f"{float(v):.17e}")


def _emit_binary_data_section(
    f,
    sg: SpatialGraph,
    decl_blocks: list[tuple[int, str, str, str, np.ndarray]],
) -> None:
    """Write little-endian binary blocks; each ``@N`` followed by raw bytes.

    Float fields are downcast to ``<f4`` and int fields to ``<i4`` so the
    output is round-trip-compatible with :func:`read_spatial_graph` (which
    reads each block at the on-wire dtype declared in the header — and the
    declared types are always ``float[K]`` / ``int[K]``).
    """

    def block(n: int, arr: np.ndarray, kind: str, ncols: int) -> None:
        f.write((f"@{n}\n" if n == 1 else f"\n@{n}\n").encode(_ENC))
        if kind == "float":
            buf = np.ascontiguousarray(arr.reshape(-1, ncols)).astype("<f4")
        else:
            buf = np.ascontiguousarray(arr.reshape(-1, ncols)).astype("<i4")
        f.write(buf.tobytes())

    # Amira's own layout: "# Data section follows\n@1\n<data>\n@2\n<data>...\n" (a
    # newline before each later marker and after the last block).
    block(1, sg.vertices, "float", 3)
    block(2, sg.edge_connectivity, "int", 2)
    block(3, sg.num_edge_points, "int", 1)
    block(4, sg.point_coordinates, "float", 3)
    for n, _section, base, _nm, arr in decl_blocks:
        flat = np.asarray(arr)
        ncols = flat.shape[1] if flat.ndim > 1 else 1
        block(n, flat, base, ncols)
    f.write(b"\n")


# ---------------------------------------------------------------------------
# Volume writer (streamed byte lattice)
# ---------------------------------------------------------------------------


def _default_lattice_banner() -> list[str]:
    year = datetime.now().year
    return [
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0",
        "# PANDORICA - Serial Stitcher",
        f"# pandorica v{__version__}",
        f"# PolyForm Noncommercial 1.0.0 * 2026-{year} * Robert Kiewisz",
    ]


_LATTICE_TYPE_NAMES = {np.dtype(v).newbyteorder("<"): k for k, v in _LATTICE_TYPES.items()}


def _lattice_type_name(dtype) -> str:
    """Amira's name for a data type the writer supports (``byte``, ``short``, ...)."""
    dt = np.dtype(dtype).newbyteorder("<")
    if dt not in _LATTICE_TYPE_NAMES or dt == np.int8:
        raise ValueError(
            f"Amira volumes are written as byte, short, ushort or float, not {np.dtype(dtype)}"
        )
    return _LATTICE_TYPE_NAMES[dt]


def _lattice_header_lines(
    nz: int,
    ny: int,
    nx: int,
    pixel_size_A: float,
    header: list[str] | None = None,
    dtype=np.uint8,
) -> list[str]:
    type_name = _lattice_type_name(dtype)
    xLen = (nx - 1) * pixel_size_A
    yLen = (ny - 1) * pixel_size_A
    zLen = (nz - 1) * pixel_size_A
    out = list(_default_lattice_banner())
    if header:
        out += ["# " + h if not h.startswith("#") else h for h in header]
    out += [
        "",
        "",
        f"define Lattice {nx} {ny} {nz}",
        "",
        "Parameters {",
        "    Units {",
        '        Coordinates "\xc5"',
        "    }",
    ]
    if type_name == "byte":
        # Other types: no display window; Amira computes one from the data.
        out.append('    DataWindow "0.000000 255.000000",')
    out += [
        f'    Content "{nx}x{ny}x{nz} {type_name}, uniform coordinates",',
        f"    BoundingBox 0 {xLen} 0 {yLen} 0 {zLen},",
        '    CoordType "uniform"',
        "}",
        "",
        f"Lattice {{ {type_name} Data }} @1",
        "",
        "# Data section follows",
        "@1",
    ]
    return out


class AmiraVolumeWriter(PartialFileWriter):
    """A binary little-endian AmiraMesh lattice, written as its slices come.

    :meth:`write` takes raw C-order little-endian bytes of ``dtype`` (``uint8``, ``int16``,
    ``uint16`` or ``float32``) in Z order; the file is ``path`` only once all of
    ``shape`` = ``(nz, ny, nx)`` came (see :class:`~pandorica.io._raw.PartialFileWriter`).
    The header is written with ``"\\n"`` line ends on every system.
    """

    def __init__(
        self,
        path: str,
        shape: tuple[int, int, int],
        pixel_size_A: float,
        *,
        dtype=np.uint8,
        header: list[str] | None = None,
    ):
        if not str(path).endswith(".am"):
            raise ValueError(f"volume path must end in .am: {path!r}")
        nz, ny, nx = (int(v) for v in shape)
        self._head = _lattice_header_lines(nz, ny, nx, pixel_size_A, header, dtype=dtype)
        super().__init__(path, nz * ny * nx * np.dtype(dtype).itemsize)

    def _begin(self, f) -> None:
        f.write("".join(line + "\n" for line in self._head).encode("utf-8"))

    def _finish(self, f) -> None:
        f.write(b"\n")


# ---------------------------------------------------------------------------
# Folder discovery — pair Amira images with their spatial graphs
# ---------------------------------------------------------------------------


def sort_tomogram_files(path: str) -> tuple[list[str], list[str | None]]:
    """Discover and pair image + spatial-graph files in a folder.

    Returns ``(image_paths, coord_paths)`` lists where ``coord_paths[i]`` is
    the spatial graph paired with ``image_paths[i]`` (or ``None`` if no
    matching graph was found). Pairing is by filename-stem containment: a
    graph is paired with the image whose stem appears in the graph's stem.

    ``.am`` files are classified by **header content**, not by the format
    string (which varies — ``AmiraMesh`` / ``Avizo``, BINARY / ASCII, 2.x /
    3.x). A file that defines a ``Lattice`` is treated as an image volume;
    anything that defines ``VERTEX`` / ``EDGE`` / ``HxSpatialGraph`` is
    treated as a microtubule graph. Other volumes (``.tif`` / ``.tiff`` /
    ``.mrc`` / ``.rec``) and IMOD models (``.mod``) are accepted by extension,
    in any letter case.

    If the folder has only graphs (no image volumes), the image list comes
    back empty and the caller can fall back to a graph-only mode.

    :raises ValueError: two volumes with the same file-name stem (``sec01.mrc``
        and ``sec01.rec``): a graph could not tell which one it belongs to; or an IMOD
        model and another graph that both match one volume (next to an Amira volume, an
        IMOD model is left out instead, as it cannot pair with one).
    """
    image_exts = {".tif", ".tiff", ".mrc", ".rec", ".am"}
    coord_exts = {".mod", ".am"}

    images: list[str] = []
    coordinates: list[str] = []

    for fname in listdir(path):
        # Skip hidden files, above all macOS AppleDouble companions ("._<name>")
        # written next to every file on exFAT / FAT / network drives. Their name
        # contains the real file's stem, so they would otherwise be paired as a
        # section's graph and load as zero microtubules.
        if fname.startswith("."):
            continue
        fpath = join(path, fname)
        if not isfile(fpath):
            continue

        ext = splitext(fname)[1].lower()

        # Normal image types (non-.am)
        if ext in image_exts and ext != ".am":
            images.append(fpath)
            continue

        # Normal coordinate types (non-.am)
        if ext in coord_exts and ext != ".am":
            coordinates.append(fpath)
            continue

        # Handle .am files (Amira/Avizo) — classify by header CONTENT.
        if ext == ".am":
            try:
                with open(fpath, encoding="utf-8", errors="ignore") as f:
                    head = f.read(8192).lower()
            except OSError:
                continue  # skip unreadable files

            is_graph = "hxspatialgraph" in head or "define vertex" in head or "define edge" in head
            if "define lattice" in head and not is_graph:
                images.append(fpath)
            else:
                coordinates.append(fpath)

    # Graph-only folder: hand the graphs back so the caller can build
    # volume-free sections.
    if not images:
        return [], sorted(coordinates)

    by_stem: dict[str, str] = {}
    for img in sorted(images):
        stem = splitext(split(img)[-1])[0].lower()
        if stem in by_stem:
            raise ValueError(
                f"two volumes with the same name stem: {split(by_stem[stem])[-1]} and "
                f"{split(img)[-1]}; keep one per section"
            )
        by_stem[stem] = img

    img_path_list: list[str] = []
    coord_path_list: list[str | None] = []
    for img in sorted(images):
        img_path_list.append(img)

        stem = splitext(split(img)[-1])[0].lower()
        matches = [p for p in coordinates if stem in splitext(split(p)[-1])[0].lower()]
        if any(m.lower().endswith(".mod") for m in matches) and len(matches) > 1:
            if img.lower().endswith(".am"):
                # An IMOD model never pairs with an Amira volume (the caller notes it).
                matches = [m for m in matches if not m.lower().endswith(".mod")] or matches
            if len(matches) > 1:
                names = ", ".join(sorted(split(m)[-1] for m in matches))
                raise ValueError(
                    f"more than one graph for the volume {split(img)[-1]}: {names}; keep one "
                    "per section"
                )

        coord_path_list.append(matches[0] if matches else None)

    return img_path_list, coord_path_list


__all__ = [
    "AmiraFormatError",
    "AmiraVolumeWriter",
    "LazyAmiraVolume",
    "SerialSectionStack",
    "SpatialGraph",
    "read_segmented_points",
    "read_serial_section_stack",
    "read_spatial_graph",
    "sort_tomogram_files",
    "write_spatial_graph",
]
