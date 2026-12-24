# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Image-only coarse poses (no microtubules).

Same two-stage method as the MT stitcher, but driven by **image patches** instead
of microtubule landmarks:

* **coarse** — a rotation sweep scored by *weighted RANSAC inlier support*: rotate the
  moving boundary-face over candidate angles, block-match onto the fixed face, fit a
  rigid transform by confidence-weighted RANSAC, and keep the angle with the most inlier
  support (a wrong 180° flip leaves few consistent cells, so its support collapses; a
  central-disk NCC breaks a residual tie). RANSAC carries the translation too;
* **fine** — the same guarded image-patch warp (``image_residual_warps``) used for
  MT-free regions, applied here over the whole (mask-free) face.

The moving face is rotated with the *same* pose operator the exporter applies, so
the returned angle plugs straight into the v2 pose convention. Per-interface
relatives compose into absolute poses (section 0 = gauge). Memory-safe: volumes
are read two at a time, downsampled.
"""

import numpy as np

from pandorica.stitch.matching.mt_transform import fit_affine_2d, fit_rigid_transform_2d
from pandorica.stitch.transform.solver import (
    rotation_matrix,
    IDENTITY,
    Pose,
    compose_poses,
    pose_from_matrix,
)
from pandorica.stitch.transform.applier import (
    make_inverse_map,
    warp_volume_slicewise,
)
from pandorica.stitch import geometry as geo
from pandorica.stitch.match import block_match, _prep, _mi, _METHODS
from pandorica.stitch.dataset import Dataset
from pandorica.stitch.contour_rotation import contour_rotation

# Coarse pose robustness (image_only_poses): the two faces are different cut surfaces, so
# ~half the block-match cells decorrelate; a confidence-weighted RANSAC fits the rigid
# transform on the rest and we ABSTAIN when too few cells are inliers (also catches a bad
# flip, which leaves few consistent cells).
MATCH_GRID = 12  # block-match grid: the faces are matched at 12 x 12 points
_GATE_FRAC = 0.12  # min rigid-inlier fraction to trust the block-match pose
_MIN_CELLS = 12  # and at least this many correspondences, for a stable fit

# Anisotropic/shear refine (image_only_poses): once the angle is locked, a small-window
# block-match + affine RANSAC recovers a per-interface (sx, sy)/shear the rigid fit cannot.
# On real EM faces:
# the fit returns ~identity on isotropic data (0.07% spurious aniso over a 10-section
# chain) and recovers a planted aniso to <0.5% with a small window; a large window biases
# the magnitude ~+5pp (within-window deformation). So we use a SMALL window here and commit
# the affine only when the residual stretch clears a gate (else keep the validated rigid).
_AFFINE_HALF = 20  # small match window: minimises within-window-deformation aniso bias
_ANISO_GATE = 0.02  # commit aniso/shear only if max(sx,sy)/min(sx,sy)-1 exceeds this
# The fitted affine is committed as it is, not clamped: real sections differ in area by up
# to 17% (FemalePN, measured alike by this fit and by the microtubule joins). A stretch far
# beyond that (outside _STRETCH_BAND per axis or in area) is an overfit: the rigid pose is kept
# and the interface is flagged. On the microtubule path gate_coarse_scale also drops a stretch
# the microtubules reject; on the image-only path the band is the only check.
_STRETCH_BAND = (0.75, 1.33)

# Rotation = the angle with the most weighted RANSAC inlier SUPPORT (not a central-disk
# NCC peak), which resolves the 180° branch by image consensus: a wrong flip leaves few
# rigidly consistent cells so its support collapses.
_SWEEP_STEP = 15.0  # coarse angle step (deg); one local refine at step/5 follows
_BRANCH_FRAC = 0.85  # flag + NCC-tiebreak only when the opposite (~180°) branch keeps
# >= this fraction of the winner's support (a true near-tie); a
# clear margin trusts the RANSAC winner over the weaker NCC.
_ROT_TOL = 10.0  # sweep-chosen vs contour angle gap (deg) above this = disagree


def _rotate_face(face, angle, center, out_hw=None):
    """Resample a 2-D face by ``angle`` about ``center`` (px) — same op the exporter uses —
    onto a frame of ``out_hw`` pixels (rows, columns; the face's own by default), from the same
    corner. A face compared pixel by pixel with another section's must be drawn on that face's
    frame: sections need not be the same size."""
    pose = geo.centroid_pose(angle, 0.0, 0.0, center)
    inv = make_inverse_map(pose)
    out_hw = face.shape if out_hw is None else tuple(out_hw)
    return warp_volume_slicewise(face[None], inv, out_hw=out_hw, dtype=np.float32)[0]


def _similarity(a, b, valid, metric):
    aa, bb = a[valid], b[valid]
    if aa.size < 100:
        return -1e9
    if metric == "mi":
        return _mi(aa, bb)
    am, bm = aa - aa.mean(), bb - bb.mean()
    den = np.sqrt((am * am).sum() * (bm * bm).sum())
    return float((am * bm).sum() / den) if den > 0 else -1e9


def _ransac_rigid(
    src: np.ndarray,
    dst: np.ndarray,
    conf: np.ndarray,
    *,
    tol: float,
    iters: int = 200,
    seed: int = 0,
):
    """Confidence-weighted RANSAC 2-D rigid fit (rotation + translation).

    A rigid transform is fixed by **two** point correspondences, so the minimal
    sample is 2 pairs — drawn with probability ∝ ``conf`` so the most matchable
    cells seed the hypotheses. The model with the largest confidence-weighted inlier
    support (Σ ``conf`` over pairs within ``tol`` px of the model) wins, then a
    weighted refit on that inlier set. Picking by *weighted support* (not a raw
    agreeing-cell count) is the per-cell-information weighting: a handful of confident,
    geometrically consistent landmarks beats a larger spray of low-information cells,
    and a wrong 180° flip leaves few consistent pairs so it still loses on support.

    :return: ``(angle_deg, t_xy, inlier_mask, support)`` — ``support`` = Σ conf over
        inliers (``0`` when < 2 correspondences or no model gathers ≥ 2 inliers).
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    conf = np.asarray(conf, float)
    n = len(src)
    if n < 2:
        return 0.0, np.zeros(2), np.zeros(n, bool), 0.0
    p = conf / conf.sum() if conf.sum() > 0 else None
    rng = np.random.default_rng(seed)
    iters = min(int(iters), n * (n - 1) // 2)
    best_support, best_inl = -1.0, None
    for _ in range(iters):
        i, j = rng.choice(n, size=2, replace=False, p=p)
        if np.linalg.norm(src[i] - src[j]) < tol:
            continue  # too short a baseline -> the 2-point angle is unstable
        ang, tx, ty, _ = fit_rigid_transform_2d(dst[[i, j]], src[[i, j]], allow_scale=False)
        pred = src @ rotation_matrix(ang).T + (tx, ty)
        inl = np.linalg.norm(pred - dst, axis=1) < tol
        support = float(conf[inl].sum())
        if support > best_support:
            best_support, best_inl = support, inl
    if best_inl is None or int(best_inl.sum()) < 2:
        return 0.0, np.zeros(2), np.zeros(n, bool), 0.0
    ang, tx, ty, _ = fit_rigid_transform_2d(
        dst[best_inl], src[best_inl], allow_scale=False, weights=conf[best_inl]
    )
    return ang, np.array([tx, ty]), best_inl, float(conf[best_inl].sum())


def _match_rigid(fixed, moving, ang, center, *, metric, grid, search, tol, workers, half=64):
    """Rotate ``moving`` by ``ang``, block-match, then weighted-RANSAC a rigid refine.

    The block-match gives cell correspondences each with a confidence (peakiness);
    :func:`_ransac_rigid` fits a rigid transform on the most matchable, geometrically
    consistent cells. The sweep angle and the RANSAC residual rotation compose into a
    single angle about ``center`` plus a net translation (the exporter's pose
    convention), so the branch record stays ``(rot, shift)``.

    :return: ``dict(rot, shift, agree, ncell, support)`` — ``support`` = weighted Σ conf
        over rigid inliers (the rotation score, where the per-cell-information weighting
        lives); ``agree`` = plain fraction of correspondences that are rigid inliers (an
        unweighted, hard-to-game floor for the abstain gate); ``ncell`` = correspondences
        found.
    """
    moving_rot = _rotate_face(moving, ang, center)
    src, dst, conf = block_match(
        fixed,
        moving_rot,
        None,
        method=metric,
        grid=grid,
        half=half,
        search=search,
        workers=workers,
    )
    ncell = len(src)
    dang, t, inl, support = _ransac_rigid(src, dst, conf, tol=tol)
    agree = float(inl.sum()) / ncell if ncell else 0.0
    center = np.asarray(center, float)
    shift = rotation_matrix(dang) @ center + t - center
    return {
        "rot": float(ang + dang),
        "ang": float(ang),
        "shift": np.asarray(shift, float),
        "agree": float(agree),
        "ncell": int(ncell),
        "support": float(support),
    }


def _ransac_affine(
    src: np.ndarray,
    dst: np.ndarray,
    conf: np.ndarray,
    *,
    tol: float,
    iters: int = 30000,
    seed: int = 0,
    success: float = 0.999,
):
    """Confidence-weighted RANSAC full-affine fit (minimal sample = 3 pairs).

    A 2-D affine is fixed by **three** correspondences, so the minimal sample is 3
    (drawn ∝ ``conf``; near-collinear triples are skipped as degenerate). The model
    with the largest confidence-weighted inlier support wins, then a weighted refit on
    that inlier set. Affine inliers (not the rigid ones) are required because under real
    anisotropy a rigid model only agrees near the centre, biasing the fit inward.

    The number of samples adapts: after each new best model it is set to the standard
    RANSAC count ``log(1 − success) / log(1 − w³)``, where ``w`` is the sampling
    probability of the best model's inliers, and ``iters`` caps it. On real EM faces
    only 11–14 % of these block matches are right, so a sample is all-inlier ~0.2 % of
    the time; a fixed 300 tries often found none and the fitted stretch then depended
    on the seed (0.85–1.15 on one Monopoles interface).

    :return: ``(A, t, inlier_mask)``.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    conf = np.asarray(conf, float)
    n = len(src)
    if n < 3:
        return np.eye(2), np.zeros(2), np.zeros(n, bool)
    p = conf / conf.sum() if conf.sum() > 0 else np.full(n, 1.0 / n)
    rng = np.random.default_rng(seed)
    best_support, best_inl = -1.0, None
    needed, done = int(iters), 0
    while done < needed:
        done += 1
        idx = rng.choice(n, size=3, replace=False, p=p)
        d1, d2 = src[idx[1]] - src[idx[0]], src[idx[2]] - src[idx[0]]
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1.0:
            continue  # near-collinear triple -> degenerate affine
        A, t = fit_affine_2d(dst[idx], src[idx])
        if not np.isfinite(A).all():
            continue
        inl = np.linalg.norm(src @ A.T + t - dst, axis=1) < tol
        support = float(conf[inl].sum())
        if support > best_support:
            best_support, best_inl = support, inl
            w3 = float(p[inl].sum()) ** 3
            if 0.0 < w3 < 1.0:
                needed = min(int(iters), int(np.ceil(np.log(1.0 - success) / np.log1p(-w3))))
            elif w3 >= 1.0:
                needed = done
    if best_inl is None or int(best_inl.sum()) < 3:
        return np.eye(2), np.zeros(2), np.zeros(n, bool)
    A, t = fit_affine_2d(dst[best_inl], src[best_inl], weights=conf[best_inl])
    return A, t, best_inl


def _affine_refine(fixed, moving, ang, center, *, metric, grid, search, workers, half=_AFFINE_HALF):
    """Recover a per-interface anisotropic/shear linear part once the angle is locked.

    Mirrors :func:`_match_rigid` at the committed sweep angle ``ang`` — rotate ``moving``
    by ``ang`` about ``center``, block-match (but with the SMALL :data:`_AFFINE_HALF`
    window, which minimises the within-window-deformation bias on the aniso magnitude),
    confidence-weighted affine-RANSAC — then builds the rel pose's linear part exactly
    like production's rigid formula with the residual rigid ``R(dtheta)`` replaced by the
    residual affine ``A_res``::

        L = A_res · R(ang)            (rigid limit A_res = R(dtheta) ⇒ L = R(ang+dtheta))
        shift = A_res·center + t − center

    On a rigid interface ``A_res ≈ I`` and this reproduces the rigid pose to <0.3 px.
    :return: ``(L, shift_px, (sx, sy), n_inl)``
    — ``(sx, sy)`` = singular values of ``A_res`` (residual stretch magnitudes), or
    ``None`` when too few correspondences for a stable affine.
    """
    moving_rot = _rotate_face(moving, ang, center)
    src, dst, conf = block_match(
        fixed,
        moving_rot,
        None,
        method=metric,
        grid=grid,
        half=half,
        search=search,
        workers=workers,
    )
    if len(src) < _MIN_CELLS:
        return None
    tol = max(6.0, search / 8.0)
    A, t, inl = _ransac_affine(src, dst, conf, tol=tol)
    if int(inl.sum()) < _MIN_CELLS:
        return None
    R = rotation_matrix(ang)
    center = np.asarray(center, float)
    L = A @ R
    shift = A @ center + t - center
    s = np.linalg.svd(A, compute_uv=False)
    return L, np.asarray(shift, float), (float(s.min()), float(s.max())), int(inl.sum())


def _angle_gap(a: float, b: float) -> float:
    """Smallest absolute angular difference (deg) in ``[0, 180]`` (branch-aware)."""
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def _agree_rotation(fixed, moving, center, *, mk, step: float = _SWEEP_STEP):
    """Rotation with the largest weighted RANSAC support, via a two-stage sweep.

    Stage 1 ranks every angle in ``[-180, 180)`` by a *cheap* confidence-weighted RANSAC
    fit (half-resolution faces + coarse block-match grid) — just enough to locate the
    basin and the opposite 180° branch. Stage 2 recomputes support at the full grid /
    resolution around those two seeds, so the committed pose never inherits the coarse
    ranking grid. The score is the weighted **inlier support** (summed confidence of
    cells consistent with one rigid transform): a few confident, geometrically consistent
    landmarks beat a spray of low-information cells, and a wrong 180° flip loses because
    it leaves few consistent pairs. The ranking pass is ~10× cheaper per angle — full
    grid × every swept angle was the cost of this stage.

    :return: ``(win, opp)`` — branch records ``dict(rot, shift, agree, ncell, support)``;
        ``win`` = best angle, ``opp`` = best angle in the OPPOSITE (>90°) branch (``None``
        if only one branch swept). ``opp`` support near ``win``'s = ambiguous 180° flip.
    """
    # Stage 1 — cheap RANKING sweep (coarse grid; half-res when the face is big enough
    # for the coarse block-match geometry — half=64 + search). Support only ORDERS
    # angles; every committed value is recomputed full-res in stage 2, so the ranking
    # grid never leaks into the result. Tiny faces (unit tests) stay full-res.
    search_c = max(32, int(mk["search"]) // 2)
    ds_c = 2 if min(fixed.shape) // 2 >= 2 * (64 + search_c) + 8 else 1
    fx_c, mv_c = fixed[::ds_c, ::ds_c], moving[::ds_c, ::ds_c]
    center_c = np.asarray(center, float) / ds_c
    mk_c = dict(
        mk,
        grid=max(4, int(mk["grid"]) // 2),
        search=search_c,
        tol=max(6.0, float(mk["tol"]) / 2.0),
        half=64,
    )
    coarse = {
        round(float(a), 3): _match_rigid(fx_c, mv_c, a, center_c, **mk_c)["support"]
        for a in np.arange(-180.0, 180.0, step)
    }
    c_best = max(coarse, key=coarse.get)
    opp_pool = [a for a in coarse if _angle_gap(a, c_best) > 90.0]
    c_opp = max(opp_pool, key=coarse.get) if opp_pool else None

    # Stage 2 — full grid/res: refine around the winner, and score the opposite branch's
    # coarse winner once (so win vs opp compare on the same full-grid support scale).
    scored = {}  # sweep angle -> dict(rot, shift, agree, ncell, support)

    def at(ang):
        ang = round(float(ang), 3)
        if ang not in scored:
            scored[ang] = _match_rigid(fixed, moving, ang, center, **mk)
        return scored[ang]

    for ang in np.arange(c_best - step, c_best + step + 1e-9, step / 5.0):
        at(ang)
    if c_opp is not None:
        at(c_opp)

    best = max(scored, key=lambda a: scored[a]["support"])
    opp_cands = [a for a in scored if _angle_gap(a, best) > 90.0]
    opp = scored[max(opp_cands, key=lambda a: scored[a]["support"])] if opp_cands else None
    return scored[best], opp


def rotation_search(
    fixed,
    moving,
    *,
    metric: str = "ncc",
    full_range: float = 180.0,
    coarse_step: float = 5.0,
):
    """
    Coarse inter-section rotation from images (the MT rotation-search analog).

    Rotates the moving face over ``[-full_range, full_range)`` in ``coarse_step``
    increments (then two refinement passes) and keeps the angle maximising image
    similarity to the fixed face. ``metric`` selects the pre-processing + score
    (``'ncc'`` CLAHE, ``'grad'`` edges, ``'mi'`` mutual information) — robust to
    contrast / blur, like the fine matcher.

    :return: best rotation (deg) to apply to ``moving`` to align it onto ``fixed``.
    """
    prep, score_metric = _METHODS.get(metric, (None, "ncc"))
    fp = _prep(fixed, prep)
    mp = _prep(moving, prep)
    h, w = fixed.shape
    center = np.array([w / 2.0, h / 2.0])
    # Score over a FIXED central disk that stays in-frame under any rotation, so
    # every candidate angle is compared on the same pixels (NCC/MI over an
    # angle-dependent overlap is not comparable and lets a 180°-flip win).
    yy, xx = np.ogrid[:h, :w]
    radius = 0.45 * min(h, w)
    disk = (xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2 <= radius * radius
    fixed_valid = disk & (fp != 0)

    def score(angle):
        r = _rotate_face(mp, angle, center, out_hw=fixed.shape)
        return _similarity(fp, r, fixed_valid & (r != 0), score_metric)

    best, best_s = 0.0, -1e9
    grid = list(np.arange(-full_range, full_range, coarse_step))
    for span, step in [
        (0.0, 0.0),
        (coarse_step, coarse_step / 5.0),
        (coarse_step / 5.0, coarse_step / 25.0),
    ]:
        cands = grid if step == 0.0 else np.arange(best - span, best + span + 1e-9, step)
        for ang in cands:
            s = score(float(ang))
            if s > best_s:
                best_s, best = s, float(ang)
    return best


def match_settings(shape, metric: str, match_grid: int, match_search, workers: int) -> dict:
    """The block-match settings of a face of ``shape`` (rows, columns), as
    :func:`image_only_poses` uses them for the rotation sweep and the translation."""
    hf, wf = shape
    # Large search so the bulk drift is inside the window (FFT-NCC ~ free); a too-small
    # window misses it and the shift returns noise.
    search = match_search or int(np.clip(min(hf, wf) // 8, 64, 256))
    tol = max(12.0, search / 6.0)  # scales with search -> noise floor stays ~2%
    # Block-match window scaled to the face so each translation cell sees a
    # CONSTANT physical area across load_downscale: a fixed 64 px half covered only
    # ~half the structure at a 2048 px (ds=2) face vs a 1024 px (ds=4) one, halving
    # the RANSAC inlier agreement and destabilising the translation (agree
    # 0.16 -> 0.3 at a 2048 px face). The 64 floor leaves <=1024 px faces (the
    # validated ds=4 size, and every unit-test face) byte-for-byte unchanged.
    match_half = max(64, min(hf, wf) // 16)
    return {
        "metric": metric,
        "grid": match_grid,
        "search": search,
        "tol": tol,
        "workers": workers,
        "half": match_half,
    }


def image_only_poses(
    dataset: Dataset,
    *,
    load_downscale: int = 2,
    n_slices: int = 10,
    metric: str = "ncc",
    match_grid: int = MATCH_GRID,
    match_search: int | None = None,
    min_inlier_frac: float = _GATE_FRAC,
    workers: int = 1,
    on_interface=None,
    log=print,
) -> list[Pose]:
    """
    Absolute per-section rigid poses from images alone (no microtubules).

    Per interface both the **rotation** and its **translation** come from one
    confidence-weighted RANSAC rigid fit on a large-window block-match, evaluated over a
    full-range angle sweep (:func:`_agree_rotation`): the angle kept is the one with the
    most weighted inlier SUPPORT — the cells that see continuing structure fit a common
    rigid transform while ~half fall on the gap-decorrelated cut surface, and a wrong
    180° flip leaves few rigidly consistent cells. The weighted support is the rotation
    score (a few high-confidence, geometrically consistent landmarks outweigh a larger
    spray of low-information cells); the plain rigid-inlier FRACTION is the translation
    confidence (the abstain gate). Choosing the angle by this downstream signal (not a
    central-disk NCC peak) resolves the 180° branch by image consensus. *Too few inlier*
    cells **abstains** to a rotation-only rigid (zero shift) rather than inject noise into
    the pose chain. The relative rigid is composed onto the running absolute pose
    (section 0 = gauge); fine deformation is added later by ``image_residual_warps``.

    :func:`.contour_rotation.contour_rotation` still runs as an independent geometry
    cross-check: an interface is **flagged** needs-review when the sweep angle and the
    contour angle disagree, when the two 180° branches tie in weighted support (a
    central-disk NCC then breaks the tie by image evidence, but the interface stays
    flagged), when contour itself is unsure, or when the translation abstained — never
    silently committed. On abstain the rotation-only rigid **keeps the RANSAC rotation**
    (it already beat its 180° flip on weighted support); only the translation is dropped
    to zero. Contour stays a cross-check (the review flag), not a rotation override.

    :param load_downscale: volume decimation for pose estimation (only the two faces of
        each interface are read).
    :param metric: image similarity for the block-match that scores both the rotation
        sweep and the committed translation.
    :param match_search: block-match search radius (px) for the translation; ``None``
        auto-sizes it to the face so the bulk drift is covered (FFT-NCC makes a large
        window cheap). Too small a window misses the drift.
    :param min_inlier_frac: abstain gate — below this rigid-inlier fraction the
        block-match pose is untrusted, so the interface gets a rotation-only rigid
        and is flagged for review.
    :param on_interface: optional inspection hook ``f(info: dict)`` called once per
        interface with the committed result (keys: ``label, fixed, moving`` MIP faces,
        ``rot`` deg, ``shift`` px, ``center`` px, ``plain`` = the relative pose of that rotation
        and shift, before any stretch, ``agree``, ``ncell``, ``trans_ok``,
        ``flagged``, ``tag``, ``rot_geom`` = the contour cross-check angle, or
        ``None`` when the nucleus can't be segmented; ``support`` = committed-branch
        weighted RANSAC inlier support, ``branch_ambiguous`` = the 180° branches tied,
        ``opp_rot`` = opposite-branch angle deg or ``None``, ``pxf`` = Å per face pixel;
        ``sx``, ``sy`` = the residual-affine singular values (in-plane stretch
        magnitudes; ``(1, 1)`` when the angle abstained or the affine refine failed),
        ``aniso_committed`` = whether that ``(sx, sy)``/shear was actually committed
        into the pose, i.e. it cleared :data:`_ANISO_GATE`).
        Pure side-channel for diagnostics and visualisation — it does not affect the
        returned poses. ``None`` (default) disables it.
    :return: list of ``n`` absolute poses (Å, section 0 = identity).
    """
    n = len(dataset.sections)
    poses: list[Pose] = [IDENTITY]
    if n < 2:
        return poses
    ns = max(1, n_slices // max(load_downscale, 1))
    flagged: list[str] = []

    prev = dataset.sections[0].open_volume(downscale=load_downscale)
    for k in range(n - 1):
        s_next = dataset.sections[k + 1]
        cur = s_next.open_volume(downscale=load_downscale)
        pxf = s_next.pixel_size  # Å per face pixel at load_downscale
        label = dataset.interface_label(k)

        # MIP faces drive the translation block-match; mean faces drive the geometry
        # rotation (segmentation needs the smooth membrane, which a MIP's speckle breaks).
        # Each face is read once (geo.zmax_face is the max of the same slab).
        fixed_slab = geo.face_slab(prev, "top", ns)
        moving_slab = geo.face_slab(cur, "bottom", ns)
        fixed = np.asarray(fixed_slab.max(axis=0), np.float32)
        moving = np.asarray(moving_slab.max(axis=0), np.float32)
        fixed_mean = fixed_slab.mean(axis=0).astype(np.float32)
        moving_mean = moving_slab.mean(axis=0).astype(np.float32)
        center = np.array([moving.shape[1] / 2.0, moving.shape[0] / 2.0])  # (x, y) px

        mk = match_settings(fixed.shape, metric, match_grid, match_search, workers)

        # Rotation = angle with most weighted RANSAC support (see _agree_rotation);
        # contour_rotation runs as an independent geometry cross-check (review flag only).
        est = contour_rotation(fixed_mean, moving_mean)
        win, opp = _agree_rotation(fixed, moving, center, mk=mk)
        rot, shift, agree, ncell = win["rot"], win["shift"], win["agree"], win["ncell"]
        committed_ang = win["ang"]  # sweep angle of the committed branch (for affine refine)
        rot_geom = est.angle if est is not None else None  # contour cross-check (diagnostics)
        win_count = win["support"]
        opp_count = opp["support"] if opp is not None else 0.0
        # 180° branches tie when the opposite keeps nearly the winner's support
        # (near-symmetric content — sign unrecoverable from consensus alone).
        branch_ambiguous = opp is not None and opp_count >= _BRANCH_FRAC * win_count

        # Tie-break ONLY here with the central-disk NCC (fixed in-frame disk, so a flip
        # can't win on overlap): commit the nearer branch. Stays flagged either way.
        rot_ncc = None
        if branch_ambiguous:
            rot_ncc = rotation_search(fixed, moving, metric=metric)
            if _angle_gap(opp["rot"], rot_ncc) < _angle_gap(rot, rot_ncc):
                rot, shift, agree, ncell = (opp["rot"], opp["shift"], opp["agree"], opp["ncell"])
                committed_ang = opp["ang"]
                win_count, opp_count = opp_count, win_count

        trans_ok = ncell >= _MIN_CELLS and agree >= min_inlier_frac
        contour_disagree = est is not None and _angle_gap(rot, est.angle) > _ROT_TOL
        is_flagged = bool(branch_ambiguous or contour_disagree or (est is not None and est.flagged))
        cross = f"vs contour {est.angle:+.1f}°" if est is not None else "no contour"
        tie = f" tie->ncc {rot_ncc:+.1f}°" if rot_ncc is not None else ""
        tag = (
            f"ransac-sweep rot={rot:+.1f}° (flip {win_count:.0f}v{opp_count:.0f}{tie}) "
            f"{cross}{' DISAGREE' if contour_disagree else ''}"
        )
        # Abstain: too few inlier cells -> drop the shift to zero (don't inject noise)
        # but KEEP the RANSAC rotation (it already beat its 180° flip on support). Flag.
        if not trans_ok:
            shift = np.zeros(2)

        # Default to the validated rigid pose. Then, with the angle locked, fit a
        # small-window affine on its own RANSAC inliers and COMMIT the (sx, sy)/shear it
        # finds — but only when the residual stretch clears _ANISO_GATE (isotropic serial
        # sections fit ~identity, so this is a no-op there; see the probe constants above).
        sx = sy = 1.0
        aniso_committed = False
        stretch_refused = False
        rel = geo.centroid_pose(rot, float(shift[0]) * pxf, float(shift[1]) * pxf, center * pxf)
        plain = rel  # before any stretch: what the microtubules check a stretch against
        if trans_ok:
            # The affine window AND cell grid scale with the face so each cell covers a
            # CONSTANT physical area and the cell DENSITY is constant across
            # load_downscale: the validated (_AFFINE_HALF, match_grid) config is for a
            # ~1024 px face (ds=4); at 2048 px (ds=2) a 20 px window over a 12-cell grid
            # returned too few affine inliers to recover the stretch at all.
            # Floors keep <=1024 px faces (ds=4, unit tests) unchanged.
            aff_scale = min(fixed.shape) / 1024.0
            aff_half = max(_AFFINE_HALF, round(_AFFINE_HALF * aff_scale))
            aff_grid = max(match_grid, round(match_grid * aff_scale))
            ref = _affine_refine(
                fixed,
                moving,
                committed_ang,
                center,
                metric=metric,
                grid=aff_grid,
                half=aff_half,
                search=mk["search"],
                workers=workers,
            )
            if ref is not None:
                L, shift_aff, (sx, sy), n_aff = ref
                stretch = max(sx, sy) / max(min(sx, sy), 1e-9) - 1.0
                lo, hi = _STRETCH_BAND
                if not (lo <= sx and sy <= hi and lo <= sx * sy <= hi):
                    stretch_refused = True
                    sx = sy = 1.0
                elif stretch > _ANISO_GATE and n_aff >= _MIN_CELLS:
                    c_phys = center * pxf
                    t_rel = c_phys - L @ c_phys + shift_aff * pxf
                    rel = pose_from_matrix(L, t_rel)
                    aniso_committed = True
        poses.append(compose_poses(poses[-1], rel))
        reasons = [
            r
            for r, bad in (
                ("sign", is_flagged),
                ("shift", not trans_ok),
                ("stretch", stretch_refused),
            )
            if bad
        ]
        if reasons:
            flagged.append(label)
        review = f"  NEEDS REVIEW ({'+'.join(reasons)})" if reasons else ""
        aniso_note = f"  aniso=({sx:.3f},{sy:.3f})" if aniso_committed else ""
        log(
            f"  [image-pose] {label}: rot={rot:+.1f}°  "
            f"shift=({shift[0]:+.0f},{shift[1]:+.0f})px  "
            f"matches={ncell} agree={agree:.0%}{aniso_note}  [{tag}]{review}"
        )
        if on_interface is not None:
            on_interface(
                {
                    "label": label,
                    "fixed": fixed,
                    "moving": moving,
                    "rot": rot,
                    "plain": plain,
                    "shift": np.asarray(shift, float),
                    "center": center,
                    "agree": agree,
                    "ncell": ncell,
                    "trans_ok": trans_ok,
                    "flagged": is_flagged,
                    "tag": tag,
                    "rot_geom": rot_geom,
                    "support": float(win_count),
                    "branch_ambiguous": bool(branch_ambiguous),
                    "opp_rot": (float(opp["rot"]) if opp is not None else None),
                    "pxf": float(pxf),
                    "sx": float(sx),
                    "sy": float(sy),
                    "aniso_committed": bool(aniso_committed),
                }
            )

        dataset.sections[k].drop_volume()
        prev = cur
    dataset.sections[-1].drop_volume()

    if flagged:
        log(
            f"  [image-pose] {len(flagged)}/{n - 1} interface(s) flagged for review "
            f"(sign, shift or stretch): {', '.join(flagged)}"
        )
        log(
            "  [image-pose] NOTE: 'sign' = the 180° flip is weak on near-circular "
            "faces; 'shift' = too few cells agreed, so the interface kept a "
            "rotation-only rigid (decorrelated gap or a wrong rotation); 'stretch' = "
            f"the fitted stretch lay outside {_STRETCH_BAND[0]}–{_STRETCH_BAND[1]}, so the "
            "rigid pose was kept — verify flagged interfaces visually."
        )
    return poses
