# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Dependency-light block-matching primitives (cv2 + numpy only).

Provides the pluggable, contrast-robust, masked, subpixel matcher used by
:mod:`.image_warp` (image fill) and :mod:`.image_pose`, parallelised over grid cells, and
:func:`disagreeing_matches`, which flags the matches that are not measurements.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

# Per-method config: (face pre-processing, similarity metric).
_METHODS = {"ncc": ("clahe", "ncc"), "grad": ("grad", "ncc"), "mi": (None, "mi")}

# A cell is matched only if its moving window's spread is at least this share of the face's own
# pixel noise (:func:`face_noise`), so faces in 8-bit, 16-bit or floating-point grey values are
# judged alike. On the 8-bit test stacks and shared cases (noise 11-21 grey levels) it is 3-6
# grey levels, and no window there is that flat.
_MIN_TEXTURE = 0.3
_NOISE_SAMPLE = 7  # every 7th data pixel is enough for the median


def _prep(img: np.ndarray, mode: str | None) -> np.ndarray:
    """Pre-process a face: 'clahe' (contrast-eq), 'grad' (edges), or raw."""
    img = np.asarray(img, np.float32)
    if mode == "grad":
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy).astype(np.float32)
    if mode == "clahe":
        lo, hi = np.percentile(img, [1.0, 99.0])
        u = np.clip((img - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
        return cv2.createCLAHE(2.0, (8, 8)).apply(u).astype(np.float32)
    return img


def face_noise(img: np.ndarray) -> float:
    """A face's pixel noise in its own grey values: 1.4826 times the median absolute deviation
    of the face minus its 1-pixel Gaussian, over its data (pixels not exactly 0, the padding of
    a resampled face). 0 for a face with fewer than 100 data pixels."""
    img = np.asarray(img, np.float32)
    data = img != 0
    if data.sum() < 100:
        return 0.0
    r = (img - cv2.GaussianBlur(img, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT))[data]
    r = r[::_NOISE_SAMPLE] if r.size > 100 * _NOISE_SAMPLE else r
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def _mi(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """Mutual information of two equal-size patches (contrast/modality-robust)."""
    h, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins)
    s = h.sum()
    if s <= 0:
        return 0.0
    pxy = h / s
    px, py = pxy.sum(1), pxy.sum(0)
    nz = pxy > 0
    hxy = -(pxy[nz] * np.log(pxy[nz])).sum()
    hx = -(px[px > 0] * np.log(px[px > 0])).sum()
    hy = -(py[py > 0] * np.log(py[py > 0])).sum()
    return float(hx + hy - hxy)


def _metric_map(tmpl, region, metric, tmask=None) -> np.ndarray:
    """Similarity map of ``tmpl`` slid over ``region`` (NCC via cv2, or MI loop)."""
    if metric == "mi":
        ph, pw = tmpl.shape
        hh, ww = region.shape[0] - ph + 1, region.shape[1] - pw + 1
        ts = tmpl[::2, ::2]  # subsample for histogram speed
        fm = tmask[::2, ::2].astype(bool) if tmask is not None else None
        tflat = ts[fm] if fm is not None else ts
        m = np.empty((hh, ww), np.float32)
        for i in range(hh):
            for j in range(ww):
                cand = region[i : i + ph : 2, j : j + pw : 2]
                m[i, j] = _mi(tflat, cand[fm] if fm is not None else cand)
        return m
    if tmask is not None:
        res = cv2.matchTemplate(region, tmpl, cv2.TM_CCORR_NORMED, mask=tmask)
        return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    return cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)


def _subpix(m: np.ndarray, py: int, px: int):
    """Parabolic subpixel offset (dy, dx) of a similarity-map peak at (py, px)."""

    def off(vm, vc, vp):
        d = vm - 2 * vc + vp
        return 0.0 if abs(d) < 1e-9 else 0.5 * (vm - vp) / d

    dy = off(m[py - 1, px], m[py, px], m[py + 1, px]) if 0 < py < m.shape[0] - 1 else 0.0
    dx = off(m[py, px - 1], m[py, px], m[py, px + 1]) if 0 < px < m.shape[1] - 1 else 0.0
    return dy, dx


# --- cell worker: the shared context is set by _cell_init before the cells are matched --- #
_CTX: dict = {}


def _cell_init(fix_p, mov_p, mov_raw, mask, metric, half, search, min_pk, min_std, min_free):
    _CTX.update(
        fix_p=fix_p,
        mov_p=mov_p,
        mov_raw=mov_raw,
        mask=mask,
        metric=metric,
        half=half,
        search=search,
        min_pk=min_pk,
        min_std=min_std,
        min_free=min_free,
    )


def _cell_work(cyx):
    """Match one grid cell using the shared context; returns (src, dst, conf) or None."""
    c = _CTX
    cy, cx = cyx
    half, search = c["half"], c["search"]
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    if min(c["mov_raw"][sl].shape) == 0:
        # The cells sit on the fixed face; a moving face smaller by more than a window and its
        # search (a binned or cropped section) has no pixels under this one: nothing to match.
        return None
    tmask = None
    if c["mask"] is not None:
        free = ~c["mask"][sl]
        if free.mean() < c["min_free"] or c["mov_raw"][sl][free].std() < c["min_std"]:
            return None
        tmask = free.astype(np.float32)
    elif c["mov_raw"][sl].std() < c["min_std"]:
        return None
    tmpl = c["mov_p"][sl]
    y0, x0 = cy - half - search, cx - half - search
    region = c["fix_p"][y0 : cy + half + search, x0 : cx + half + search]
    if region.shape[0] <= tmpl.shape[0] or region.shape[1] <= tmpl.shape[1]:
        return None
    m = _metric_map(tmpl, region, c["metric"], tmask)
    _, peak, _, loc = cv2.minMaxLoc(m)
    peakiness = (peak - float(np.median(m))) / (float(m.std()) + 1e-6)
    if peakiness < c["min_pk"]:
        return None
    dy, dx = _subpix(m, loc[1], loc[0])
    return [cx, cy], [x0 + loc[0] + dx + half, y0 + loc[1] + dy + half], peakiness


def block_match(
    fixed: np.ndarray,
    moving: np.ndarray,
    mask: np.ndarray | None = None,
    method: str = "ncc",
    grid: int = 16,
    half: int = 64,
    search: int = 16,
    min_peakiness: float = 4.0,
    min_texture: float = _MIN_TEXTURE,
    min_free: float = 0.3,
    workers: int = 1,
):
    """
    Large-window, subpixel, masked block-match with a pluggable contrast-robust metric.

    ``method``: ``'ncc'`` (CLAHE + normalized cross-correlation), ``'grad'`` (NCC on
    gradient/edge maps), ``'mi'`` (mutual information). Confidence is a
    metric-agnostic **peakiness** ``(peak − median)/std``. When ``mask`` (True = MT)
    is given a big window may overlap MTs — similarity uses only its MT-free pixels
    (cell kept if ≥ ``min_free`` free). A cell is matched only if the spread of its moving
    window (its free pixels) is at least ``min_texture`` times the moving face's pixel noise
    (:func:`face_noise`), whatever the face's grey-value range.

    Cells are placed where a window and its whole search region lie inside the face; a face
    smaller than ``2 * (half + search)`` on a side has no cell and gives no matches.

    ``workers > 1`` matches grid cells across **threads** — ``cv2.matchTemplate``
    and the numpy reductions release the GIL, so the ``ncc``/``grad`` metrics
    parallelise with no process-spawn or pickling cost and share the face arrays
    (memory stays flat). The pure-Python ``mi`` metric is GIL-bound, so it runs
    effectively serially — fine, as it is the rare path.

    :return: ``(src, dst, conf)`` source / matched ``(x, y)`` (subpixel) + peakiness.
    """
    prep, metric = _METHODS.get(method, (None, "ncc"))
    fix_p = _prep(fixed, prep)
    fix_p = fix_p - float(fix_p.mean())  # zero-mean: masked CCORR / MI stability
    mov_p = _prep(moving, prep)
    mov_p = mov_p - float(mov_p.mean())
    mov_raw = np.asarray(moving, np.float32)
    # a flat window (spread 0) is never matched, even on a face with no measurable noise
    min_std = max(min_texture * face_noise(mov_raw), 1e-12)
    h, w = fixed.shape
    reach = half + search  # a cell's window plus its search region, each side of the centre
    if min(h, w) < 2 * reach:
        cells = []  # no cell fits: a window would read past the face's edge
    else:
        cys = np.linspace(reach, h - reach, grid).astype(int)
        cxs = np.linspace(reach, w - reach, grid).astype(int)
        cells = [(int(cy), int(cx)) for cy in cys for cx in cxs]
    args = (
        fix_p,
        mov_p,
        mov_raw,
        mask,
        metric,
        half,
        search,
        min_peakiness,
        min_std,
        min_free,
    )

    _cell_init(*args)
    if workers and workers > 1 and len(cells) > 1:
        with ThreadPoolExecutor(max_workers=min(int(workers), len(cells))) as ex:
            results = list(ex.map(_cell_work, cells))
    else:
        results = [_cell_work(c) for c in cells]

    src, dst, conf = [], [], []
    for r in results:
        if r is not None:
            src.append(r[0])
            dst.append(r[1])
            conf.append(r[2])
    return (
        np.array(src, float).reshape(-1, 2),
        np.array(dst, float).reshape(-1, 2),
        np.array(conf, float),
    )


def disagreeing_matches(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    search: float,
    tolerance: float,
    near: float = 0.0,
    neighbours: int = 8,
    threshold: float = 3.0,
) -> np.ndarray:
    """
    Flag matches that are not measurements: a peak on the edge of the search region, or a
    displacement that disagrees with the matches around it.

    The second test is the normalised median test of particle image velocimetry (Westerweel
    and Scarano, 2005), applied after a whole-face affine fit (shift, rotation, scale, shear)
    is removed from the displacements, so a smooth field over sparse matches is not flagged.
    A match's score is its distance from the median displacement of its ``neighbours``
    nearest matches (median per component, ties in match order), divided by the median
    distance of those neighbours from that median plus ``tolerance``; it is flagged above
    ``threshold``. A match within ``near`` of an earlier one (in match order) is a copy of it:
    their windows nearly coincide, as when grid cells repeat or bunch on a face barely larger
    than the minimum, so they are one measurement and must not vouch for each other. Each
    measurement is tested once, at its first match, and every copy gets its flag.

    Few matches limit the test. With fewer than 6 different positions the affine fit is
    skipped, since it would absorb a false match; a good but strongly curved field can then be
    flagged. With 6 to 9 the affine fit can still absorb a false match now and then.

    :param src: ``[n, 2]`` source ``(x, y)`` positions (face pixels), as :func:`block_match`
        returns them.
    :param dst: ``[n, 2]`` matched positions (face pixels).
    :param search: the search radius the matches were made with (face pixels); a
        displacement of at least ``search - 0.5`` on an axis is a peak on the edge.
    :param tolerance: displacement noise allowed (face pixels).
    :param near: a match this close (face pixels) to an earlier one is a copy of it.
    :return: ``[n]`` bool, True = flagged.
    """
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    gap = np.linalg.norm(src[:, None] - src[None], axis=2)
    copy_of = np.full(len(src), -1)
    first = []
    for i in range(len(src)):
        if copy_of[i] < 0:
            copy_of[(copy_of < 0) & (gap[i] <= near)] = len(first)
            first.append(i)
    p, d = src[first], dst[first] - src[first]
    flags = np.abs(d).max(axis=1) >= search - 0.5
    n = len(p)
    if n >= 2:
        if n >= 6:
            d = d - _affine_part(p, d)
        dist = gap[np.ix_(first, first)]
        np.fill_diagonal(dist, np.inf)
        nb = np.argsort(dist, axis=1, kind="stable")[:, : min(neighbours, n - 1)]
        med = np.median(d[nb], axis=1)
        spread = np.median(np.linalg.norm(d[nb] - med[:, None], axis=2), axis=1)
        flags |= np.linalg.norm(d - med, axis=1) / (spread + tolerance) > threshold
    return flags[copy_of]


def _affine_part(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The whole-face affine part of displacements ``d`` at ``p``: a least-squares fit, then a
    refit without the matches whose residual is over 3 times the median residual."""
    x = np.c_[p, np.ones(len(p))]
    coef = np.linalg.lstsq(x, d, rcond=None)[0]
    resid = np.linalg.norm(d - x @ coef, axis=1)
    med = float(np.median(resid))
    if med > 0:
        use = resid <= 3 * med
        coef = np.linalg.lstsq(x[use], d[use], rcond=None)[0]
    return x @ coef
