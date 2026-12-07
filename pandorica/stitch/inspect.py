# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Inspection bundle: dump the per-interface MT matches + warp field so the napari
``WarpMatchInspectorWidget`` can render them without re-running the (slow) stitch.

The expensive registration runs once in the CLI; ``--save-inspect`` writes a
portable ``.npz`` that the plugin loads and overlays. Everything is stored in the
**graph output frame** (each section placed by its absolute pose, in Å), the same
frame the exported spatial graph lands in — so a match line's length is the real
residual misalignment and the warp/curl sit where the artefact is.

Bundle layout (``np.savez_compressed``)::

    manifest                     JSON str: n_interfaces, per-interface QC, frame
    if{k}_match_ref   (M, 2)     matched reference endpoints (x, y) Å
    if{k}_match_mov   (M, 2)     matched moving endpoints (x, y) Å, posed (+warp if applied)
    if{k}_match_cost  (M,)       matcher cost per pair (lower = better)
    if{k}_vec_pts     (G, 2)     warp sample points (x, y) Å
    if{k}_vec_dir     (G, 2)     warp displacement (dx, dy) Å at those points
    if{k}_curl        (gn, gn)   |curl| of the warp field on a regular grid
    if{k}_extent      (4,)       [xmin, xmax, ymin, ymax] of the curl grid, Å

Coordinates are physical Å in natural ``(x, y)`` order; the plugin swaps to
napari's ``(row, col) = (y, x)`` on display.
"""

import json
from typing import List, Sequence

import numpy as np

from pandorica.stitch.matching.mt_endpoints import FACE_ZONE_A, face_endpoints
from pandorica.stitch.stitch import FramedWarp
from pandorica.stitch.transform.diagnostics import curl, padded_grid
from pandorica.stitch.transform.solver import Pose, apply_pose


def _curl_grid(warp, frame_pose: Pose, lo, hi, grid_n: int):
    """Sample |curl| of the warp displacement on a regular grid over [lo, hi] (Å)."""
    pts, dx, dy, lo, hi = padded_grid(lo, hi, grid_n, 0.05)
    U = FramedWarp(warp, frame_pose).displacement(pts).reshape(grid_n, grid_n, 2)
    extent = np.array([lo[0], hi[0], lo[1], hi[1]], dtype=float)
    return np.abs(curl(U, dx, dy)), extent, pts, U.reshape(-1, 2)


def write_inspection_bundle(
    result,
    coords_list: Sequence[np.ndarray],
    poses: Sequence[Pose],
    section_names: Sequence[str],
    out_path: str,
    face_zone_A: float = FACE_ZONE_A,
    grid_n: int = 48,
    vec_stride: int = 3,
) -> str:
    """
    Write a napari inspection bundle from a completed stitch.

    :param result: ``SerialStitchResult`` (uses ``result.base.interfaces``).
    :param coords_list: per-section MT coords ``[N, >=4]`` (gid, x, y, z, ...).
    :param poses: absolute per-section poses (length == n_sections).
    :param section_names: per-section names, for interface labels.
    :param out_path: ``.npz`` path to write.
    :return: ``out_path``.
    """
    interfaces = result.base.interfaces
    arrays = {}
    meta: List[dict] = []

    for k, iface in enumerate(interfaces):
        ref_eps = face_endpoints(coords_list[k], "top", face_zone_A)
        mov_eps = face_endpoints(coords_list[k + 1], "bottom", face_zone_A)
        ref_by_id = {int(e["id"]): np.asarray(e["pos"][:2], float) for e in ref_eps}
        mov_by_id = {int(e["id"]): np.asarray(e["pos"][:2], float) for e in mov_eps}

        warp_applied = bool(iface.warp.accepted)
        m_ref, m_mov, m_cost = [], [], []
        for ref_id, mov_id, cost in iface.id_pairs:
            ri, mi = int(ref_id), int(mov_id)
            if ri not in ref_by_id or mi not in mov_by_id:
                continue
            r_w = apply_pose(poses[k], ref_by_id[ri][None, :])[0]
            m_w = apply_pose(poses[k + 1], mov_by_id[mi][None, :])[0]
            if warp_applied:
                m_w = m_w + FramedWarp(iface.warp, poses[k + 1]).displacement(m_w[None, :])[0]
            m_ref.append(r_w)
            m_mov.append(m_w)
            m_cost.append(float(cost))
        m_ref = np.asarray(m_ref, float).reshape(-1, 2)
        m_mov = np.asarray(m_mov, float).reshape(-1, 2)

        # Warp field + |curl| over the matched footprint (the reference endpoints).
        if len(m_ref):
            lo, hi = m_ref.min(0), m_ref.max(0)
        else:  # no matches — fall back to the posed reference cloud
            rc = apply_pose(poses[k], np.array(list(ref_by_id.values())).reshape(-1, 2))
            lo, hi = (rc.min(0), rc.max(0)) if len(rc) else (np.zeros(2), np.ones(2))
        curl, extent, vpts, vdir = _curl_grid(iface.warp, poses[k + 1], lo, hi, grid_n)

        arrays[f"if{k}_match_ref"] = m_ref.astype(np.float32)
        arrays[f"if{k}_match_mov"] = m_mov.astype(np.float32)
        arrays[f"if{k}_match_cost"] = np.asarray(m_cost, np.float32)
        arrays[f"if{k}_vec_pts"] = vpts[::vec_stride].astype(np.float32)
        arrays[f"if{k}_vec_dir"] = vdir[::vec_stride].astype(np.float32)
        arrays[f"if{k}_curl"] = curl.astype(np.float32)
        arrays[f"if{k}_extent"] = extent.astype(np.float32)

        c = iface.warp.certificate
        meta.append(
            {
                "k": k,
                "name": f"{section_names[k]}->{section_names[k + 1]}",
                "warp_accepted": warp_applied,
                "chainable": bool(iface.qc.chainable),
                "qc_accepted": bool(iface.qc.accepted),
                "max_curl": float(c.max_abs_vorticity),
                "min_detj": float(c.min_det_j),
                "match_fraction": float(iface.qc.match_fraction),
                "n_matches": int(len(m_cost)),
                "reasons": "; ".join(iface.qc.reasons),
            }
        )

    manifest = {
        "n_interfaces": len(interfaces),
        "frame": "graph_output_A (x, y)",
        "face_zone_A": face_zone_A,
        "interfaces": meta,
    }
    np.savez_compressed(out_path, manifest=np.array(json.dumps(manifest)), **arrays)
    return out_path
