# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
GPU-accelerated volume warp (torch ``grid_sample``), with memory-capped Z-chunking.

The export's per-slice resampling is the heavy compute on a full-res stack. This
module runs it on the GPU (CUDA → MPS → CPU, auto) via ``grid_sample``, processing
**a few Z-slices at a time** so peak device memory is bounded (it never holds the
whole multi-GB stack). It reproduces the Z-varying blend of the CPU path:
the displacement at slice ``k`` interpolates the bottom field ``b_grid`` (low-Z)
and top field ``t_grid`` (high-Z); a uniform warp is just ``b_grid == t_grid``.

``align_corners=True`` + bilinear matches scipy ``map_coordinates(order=1,
mode='constant', cval=0)`` so GPU and CPU outputs agree (verified in tests).
"""

import numpy as np

from pandorica.stitch.transform.solver import Pose, linear_part

# The integer types the warp converts on the device, both ways: uploaded as they are and
# turned into float32 there (exact for these types), and the clamped samples turned back
# into the type there (truncation, as numpy's cast) before they are downloaded. Measured on
# MPS to give the bytes of the processor conversion; it moves a quarter of the bytes for
# 8-bit data. 16- and 32-bit floats keep the processor conversion (16-bit subnormals,
# infinities and NaN were not measured on the device).
_DEVICE_CASTS = {
    np.dtype("uint8"): "uint8",
    np.dtype("int16"): "int16",
    np.dtype("uint16"): "uint16",
}


def pick_device(prefer_gpu: bool = True) -> str:
    """Choose a torch device string: 'cuda' > 'mps' > 'cpu'."""
    if not prefer_gpu:
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _per_slice_bytes(out_hw: tuple[int, int], in_hw: tuple[int, int]) -> int:
    """
    Bytes per Z-slice that :func:`warp_volume_torch` allocates on the device.

    Per chunk it builds (all float32): the input slab ``vin`` (``4·Hin·Win``),
    the displacement ``disp`` (``8·Hc·Wc``), the source coords ``src`` (``8``),
    the sampling grid ``grid`` (``8``), the sampled output ``sampled`` (``4``)
    and the cast/clamp temp ``chunk_out`` (``4``). Sum per slice ≈
    ``32·Hc·Wc + 4·Hin·Win`` bytes. The persistent ``out_t`` (~8·Hc·Wc) is
    amortised across chunks and a small constant relative to a multi-slice chunk,
    so it is not modelled here.
    """
    hc, wc = out_hw
    hin, win = in_hw
    return 32 * int(hc) * int(wc) + 4 * int(hin) * int(win)


def device_free_bytes(device: str) -> int | None:
    """
    Free device memory in bytes, or ``None`` when the device has no query API.

    CUDA exposes :func:`torch.cuda.mem_get_info` (free, total). MPS has no
    free-memory API — return ``None`` and let callers choose a conservative
    fallback.
    """
    import torch

    if device == "cuda" and torch.cuda.is_available():
        try:
            free, _ = torch.cuda.mem_get_info()
            return int(free)
        except Exception:  # noqa: BLE001
            return None
    return None


def auto_gpu_chunk(
    device: str,
    out_hw: tuple[int, int],
    in_hw: tuple[int, int],
    safety_frac: float = 0.5,
    max_chunk: int = 64,
    min_chunk: int = 1,
    fallback: int = 4,
) -> int:
    """
    Pick a Z-slice chunk size that fits in available device memory.

    The export warp loop processes ``chunk`` slices at a time. Bigger chunks
    amortise H2D/D2H overhead but raise peak device memory. We size the chunk
    so peak per-chunk allocation stays under ``safety_frac`` of free device
    memory, clamped to ``[min_chunk, max_chunk]``. ``safety_frac`` defaults to
    0.5 so transient allocations elsewhere (other tensors, other processes)
    do not OOM the device.

    Returns ``fallback`` on:

    * CPU device (no GPU memory to budget against)
    * MPS (no free-memory API in torch — apply the fallback rather than guess)
    * any query failure

    :param device: ``'cuda'`` / ``'mps'`` / ``'cpu'``.
    :param out_hw: output canvas ``(Hc, Wc)``.
    :param in_hw: input section ``(Hin, Win)``.
    :param safety_frac: fraction of free device memory we allow ourselves.
    :param max_chunk: hard upper bound (returns diminish past ~64 on CUDA).
    :param min_chunk: floor — must be ≥ 1.
    :param fallback: used when no memory query is available for this device.
    """
    per_slice = _per_slice_bytes(out_hw, in_hw)
    if per_slice <= 0 or device == "cpu":
        return int(fallback)

    free_bytes = device_free_bytes(device)
    if free_bytes is None:
        return int(fallback)

    frac = max(0.05, min(0.95, float(safety_frac)))
    budget = int(free_bytes * frac)
    return max(int(min_chunk), min(int(max_chunk), int(budget // per_slice)))


def warp_volume_torch(
    volume,
    inv_pose: Pose,
    out_pts: np.ndarray,
    grid,
    slice_inverse,
    device: str | None = None,
    chunk: int = 4,
    dtype=np.uint8,
    out: np.ndarray | None = None,
):
    """
    Warp a ``[Z, Y, X]`` volume on the GPU, ``chunk`` slices at a time.

    Mirrors :func:`.stitch._warp_volume_zblend`: slice ``k`` samples the input at
    ``inv_pose(out_pts − E_k)``, where ``E_k = slice_inverse(k)`` is the exact inverse
    displacement as a node field on ``grid`` (see :class:`.stitch._SliceInverse`). The
    node fields are uploaded and upsampled bilinearly on the device (``align_corners``
    matches the grid's edge-to-edge nodes), so only ``chunk`` slices' grids/data live
    on the device at once: memory ≈ ``chunk × Hc × Wc`` — set it down if a device runs
    tight.

    :param inv_pose: inverse of the section's absolute (pixel, canvas-offset) pose.
    :param out_pts: ``[M, 2]`` output ``(x, y)`` (M = Hc·Wc).
    :param grid: the canvas node grid (``.out_hw``, ``.shape``) the fields live on.
    :param slice_inverse: callable ``k -> [n_y, n_x, 2]`` node field or ``None``.
    :param out: optional destination. An ``[Z, Hc, Wc]`` array written in place, OR
        a writable **binary file** (anything with ``.write``) — in which case each
        Z-chunk is handed to ``out.write`` in order as a fresh C-contiguous array that is
        not used again (so a writer may keep it until written), and nothing larger than
        one chunk is held here. If ``None``, a host array is allocated and returned.
    :return: the warped array, or the file handle when streaming.
    """
    import torch
    import torch.nn.functional as F

    dev = torch.device(device or pick_device())
    z, h_in, w_in = volume.shape
    hc, wc = grid.out_hw
    n_y, n_x = grid.shape

    # apply_pose(inv_pose, p) = p @ L.T + t. Use the full 2x2 linear part so an
    # anisotropic / sheared inverse pose warps correctly; for an isotropic pose
    # L = Scale * R and this reduces to the old (Angle, Scale) construction.
    rt = torch.tensor(
        np.ascontiguousarray(linear_part(inv_pose).T), dtype=torch.float32, device=dev
    )  # L.T
    tt = torch.tensor([inv_pose.tx, inv_pose.ty], dtype=torch.float32, device=dev)
    out_t = torch.as_tensor(np.asarray(out_pts, np.float32), device=dev)  # [M,2]
    zero = np.zeros((n_y, n_x, 2), np.float32)

    stream = hasattr(out, "write")
    if out is None:
        out = np.empty((z, hc, wc), dtype=dtype)
    # Clamp to the output type's range (float32 sampling can overshoot an integer limit by
    # a fraction); float outputs are not clamped.
    out_dt = np.dtype(dtype)
    bounds = (
        (float(np.iinfo(out_dt).min), float(np.iinfo(out_dt).max)) if out_dt.kind in "iu" else None
    )
    up = _DEVICE_CASTS.get(np.dtype(volume.dtype).newbyteorder("="))
    down = _DEVICE_CASTS.get(out_dt.newbyteorder("="))
    for z0 in range(0, z, chunk):
        z1 = min(z0 + chunk, z)
        fields = [slice_inverse(k) for k in range(z0, z1)]
        if all(f is None for f in fields):
            src = (out_t @ rt + tt).expand(z1 - z0, -1, -1)  # [n, M, 2]
        else:
            nodes = np.stack([zero if f is None else np.asarray(f, np.float32) for f in fields])
            e = torch.as_tensor(nodes, device=dev).permute(0, 3, 1, 2)  # [n, 2, n_y, n_x]
            if (n_y, n_x) != (hc, wc):
                e = F.interpolate(e, size=(hc, wc), mode="bilinear", align_corners=True)
            disp = e.permute(0, 2, 3, 1).reshape(z1 - z0, hc * wc, 2)
            src = (out_t[None] - disp) @ rt + tt  # [n, M, 2] input (x, y)
            del e, disp
        gx = 2.0 * src[..., 0] / max(w_in - 1, 1) - 1.0
        gy = 2.0 * src[..., 1] / max(h_in - 1, 1) - 1.0
        grid_xy = torch.stack([gx, gy], dim=-1).reshape(z1 - z0, hc, wc, 2)
        if up is not None:
            # torch takes neither negative strides nor a foreign byte order. numpy counts an
            # axis of length 1 as contiguous whatever its stride, so check the strides too.
            raw = np.asarray(volume[z0:z1])
            raw = np.ascontiguousarray(raw, dtype=raw.dtype.newbyteorder("="))
            if min(raw.strides) < 0:
                raw = raw.copy()
            vin = torch.as_tensor(raw, device=dev).float().unsqueeze(1)  # [n,1,Hin,Win]
        else:
            vin = torch.as_tensor(np.asarray(volume[z0:z1], np.float32), device=dev).unsqueeze(1)
        sampled = F.grid_sample(
            vin, grid_xy, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        chunk_out = sampled.squeeze(1)
        if bounds is not None:
            chunk_out = chunk_out.clamp(*bounds)
        if down is not None:
            chunk_arr = chunk_out.to(getattr(torch, down)).cpu().numpy()
            if chunk_arr.dtype != out_dt:
                chunk_arr = chunk_arr.astype(out_dt)
        else:
            chunk_arr = chunk_out.to("cpu").numpy().astype(dtype)
        if stream:
            out.write(np.ascontiguousarray(chunk_arr))
        else:
            out[z0:z1] = chunk_arr
        del src, gx, gy, grid_xy, vin, sampled, chunk_out, chunk_arr
    return out
