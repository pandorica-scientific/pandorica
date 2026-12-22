"""
A volume seen on another voxel grid: the sections of one stack on one pixel size.

Sections whose files differ in pixel size, or whose voxels are not cubes (taller than wide,
for one), are read through :class:`ResampledVolume`: each axis is resampled to cubes of the
stack's pixel size as the slices are read, so every later step sees one pixel size, as it
assumes. Voxel 0 keeps its place (the volume's origin), so a graph in Å still sits on it.

Each axis is weighted with a tent: linear interpolation where the new grid is finer, and an
average over the old voxels a new one covers where it is coarser (no aliasing). An axis whose
spacing already matches is left as it is.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ResampledVolume", "full_dims", "resampled_length", "tent_weights"]


def full_dims(vol) -> tuple[int, int, int]:
    """A reader's full-resolution ``(Z, Y, X)`` size (before its downscale)."""
    for name in ("dims", "full_shape", "_dims"):
        dims = getattr(vol, name, None)
        if dims is not None:
            return tuple(int(v) for v in dims)
    d = int(getattr(vol, "downscale", 1))
    return tuple(int(n) * d for n in vol.shape)


def resampled_length(n: int, spacing: float, target: float) -> int:
    """Voxels of an axis of ``n`` voxels of ``spacing`` Å on a grid of ``target`` Å: the
    same first voxel centre, the last one nearest the old last centre."""
    if n <= 1:
        return int(n)
    return round((n - 1) * spacing / target) + 1


def tent_weights(n_out: int, n_in: int, ratio: float):
    """``[n_out, n_in]`` sparse weights: new voxel ``j`` sits at old index ``j * ratio``
    (``ratio`` = new spacing / old spacing) and takes a tent of half width ``max(1, ratio)``
    over the old voxels there, normalised; past the first or last old voxel the tent keeps its
    part inside. A tent wider than one voxel, sampled at whole voxels, is centred up to a
    tenth of a voxel off ``j * ratio``; each row whose ``u = j * ratio`` lies within the old
    voxels is tilted (weights × ``1 - a (i - u)``) to put its centre back there, and where
    that would make a weight negative (at a face) the weight is 0."""
    from scipy import sparse

    h = max(1.0, float(ratio))
    rows, cols, vals = [], [], []
    for j in range(int(n_out)):
        u = j * ratio
        i = np.arange(max(0, int(np.ceil(u - h))), min(n_in - 1, int(np.floor(u + h))) + 1)
        w = 1.0 - np.abs(i - u) / h
        keep = w > 0
        i, w = i[keep], w[keep]
        if not len(i):  # u a tent's width past the old voxels: the nearest one
            i, w = np.array([min(n_in - 1, max(0, round(u)))]), np.array([1.0])
        w = w / w.sum()
        off = i - u
        m1, m2 = float(w @ off), float(w @ (off * off))
        if m2 > 0.0 and abs(m1) > 1e-12 and i[0] <= u <= i[-1]:  # a centre the data reach
            tilted = np.clip(w * (1.0 - (m1 / m2) * off), 0.0, None)
            if tilted.sum() > 0.0:
                w = tilted / tilted.sum()
        rows.append(np.full(len(i), j))
        cols.append(i)
        vals.append(w)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(int(n_out), int(n_in)),
        dtype=np.float32,
    )


def _to_dtype(a: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Back to the input's type: integers rounded and clipped to the type's range."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(a), info.min, info.max).astype(dtype)
    return a.astype(dtype)


class ResampledVolume:
    """
    A lazy ``[Z, Y, X]`` volume (an Amira, MRC or TIFF reader, at its downscale) seen on
    cubes of ``target`` Å.

    :param inner: the reader; Z index or Z slice reads, ``shape``, ``dtype``, ``downscale``.
    :param spacing: ``(x, y, z)`` Å of one full-resolution voxel of the file.
    :param target: the stack's pixel size (Å).
    :param axes: which of ``(x, y, z)`` to resample; the others keep their voxels.

    Reads ask the reader for the slices a request needs, once each while requests move up the
    volume (the export reads slice after slice). Values that are not finite count as 0 (no
    data), as the image steps read them. ``pixel_size`` and ``spacing`` give ``target``;
    ``dims`` the full-resolution size on the new grid; anything else is the reader's.
    """

    def __init__(self, inner, spacing, target: float, axes=(True, True, True)):
        self._inner = inner
        self.target = float(target)
        d = int(getattr(inner, "downscale", 1))
        nz, ny, nx = full_dims(inner)
        sx, sy, sz = (float(s) for s in spacing)
        ax, ay, az = (bool(a) for a in axes)
        self.dims = (
            resampled_length(nz, sz, target) if az else nz,
            resampled_length(ny, sy, target) if ay else ny,
            resampled_length(nx, sx, target) if ax else nx,
        )
        self.downscale = d
        self.shape = tuple(-(-n // d) for n in self.dims)
        self.dtype = inner.dtype
        # set here, so the reader's own (reached through __getattr__) are never read instead
        self.pixel_size = self.target
        self.spacing = (self.target, self.target, self.target)
        mz, my, mx = inner.shape
        self._wz = tent_weights(self.shape[0], mz, target / sz) if az else None
        self._wy = tent_weights(self.shape[1], my, target / sy) if ay else None
        self._wx = tent_weights(self.shape[2], mx, target / sx) if ax else None
        self._held: tuple[int, np.ndarray] | None = None  # (first slice, slices) last read

    def __getattr__(self, name):
        if name == "_inner" or "_inner" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"ResampledVolume({self._inner!r}, target={self.target:g} Å, shape={self.shape})"

    def __array__(self, dtype=None, copy=None):
        arr = self[:]
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def __getitem__(self, key):
        n = self.shape[0]
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            k = int(key) + (n if int(key) < 0 else 0)
            if not 0 <= k < n:
                raise IndexError(f"slice {int(key)} out of range for a volume of {n} slices")
            return self._read(range(k, k + 1))[0]
        if isinstance(key, slice):
            return self._read(range(*key.indices(n)))
        raise TypeError(
            f"ResampledVolume takes one Z index or one Z slice, not {type(key).__name__}"
        )

    def crop(self, lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]:
        """The block ``[lo, hi)`` (clipped to the volume) and its first voxel; its own, so the
        reader's (on the file's grid) is never reached through ``__getattr__``."""
        lo = np.clip(np.asarray(lo_zyx, dtype=int), 0, self.shape)
        hi = np.clip(np.asarray(hi_zyx, dtype=int), lo, self.shape)
        block = self._read(range(int(lo[0]), int(hi[0])))
        return block[:, lo[1] : hi[1], lo[2] : hi[2]], lo

    def _source(self, i0: int, i1: int) -> np.ndarray:
        """The reader's slices ``[i0, i1)``, as float32 with non-finite values 0; slices the
        last read held are not read again."""
        held = self._held
        if held is not None and held[0] <= i0 < held[0] + len(held[1]):
            have = held[1][i0 - held[0] :]
            if len(have) >= i1 - i0:
                block = have[: i1 - i0]
            else:
                block = np.concatenate([have, self._fresh(i0 + len(have), i1)])
        else:
            block = self._fresh(i0, i1)
        self._held = (i0, block)
        return block

    def _fresh(self, i0: int, i1: int) -> np.ndarray:
        a = np.asarray(self._inner[i0:i1], dtype=np.float32)
        bad = ~np.isfinite(a)
        if bad.any():
            a[bad] = 0.0
        return a

    def _read(self, ks: range) -> np.ndarray:
        ks = list(ks)
        if not ks:
            return np.empty((0, *self.shape[1:]), dtype=self.dtype)
        if self._wz is None:
            block = self._source(min(ks), max(ks) + 1)[np.asarray(ks) - min(ks)]
        else:
            w = self._wz[ks]
            cols = w.indices
            i0, i1 = int(cols.min()), int(cols.max()) + 1
            src = self._source(i0, i1)
            w = w[:, i0:i1]
            block = np.asarray(w @ src.reshape(len(src), -1)).reshape(len(ks), *src.shape[1:])
        nk, ny, nx = block.shape
        if self._wx is not None:
            block = np.asarray(self._wx @ block.reshape(nk * ny, nx).T).T.reshape(nk, ny, -1)
            nx = block.shape[2]
        if self._wy is not None:
            flat = block.transpose(1, 0, 2).reshape(ny, nk * nx)
            block = np.asarray(self._wy @ flat).reshape(-1, nk, nx).transpose(1, 0, 2)
        return _to_dtype(np.ascontiguousarray(block), self.dtype)
