# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Headless, production entry point for the serial-section stitcher.

``run_stitch`` drives the full validated pipeline end-to-end with auto defaults —
load → coarse (CPD) + MT match + guarded TPS warp + global solve → optional
image-fill of MT-free regions → GPU/CPU volume warp + microtubule merge — and
writes a stitched ``.am`` volume, merged ``*_spatialGraph.am``, and a detailed log
(settings used, per-interface transforms + QC, global poses, device, and a compute
time breakdown). No GUI; safe to call from a terminal CLI or a cluster job.

GPU is auto-selected (CUDA → MPS → CPU) and memory-bounded (slice-chunked warp,
lazy volume loading), so the same call runs on a workstation, a Mac, or a CUDA box.
"""

import time
from contextlib import suppress
from datetime import datetime
from os import makedirs
from os.path import join

from pandorica._version import version as _VERSION
from pandorica.stitch.dataset import load_dataset, stack_formats_line
from pandorica.stitch import stitch as stitch
from pandorica.stitch import image_warp as imgwarp
from pandorica.stitch import accel as accel
from pandorica.stitch.pipeline.parallel import check_not_starting_worker, cut_pool
from pandorica.stitch.pipeline.stitcher import stitch_sections
from pandorica.stitch.refine import settings as refine_settings
from pandorica.stitch.refine.start import StartReport, refine_sections

_BANNER_WIDTH = 75  # total chars per header line (sized for the BibTeX block)
_BANNER_BORDER = "#" * _BANNER_WIDTH


def _h(text: str = "") -> str:
    """Format one interior banner line as ``"# <text> #"`` padded to width.

    Picked so every line in the citation block is a fully-closed box rather
    than an open-right comment ruler — the previous ``"#  ..."`` lines had
    a top/bottom border but no closing column.
    """
    inner = _BANNER_WIDTH - 4  # 2 chars ("# ") on left + 2 chars (" #") on right
    return f"# {text:<{inner}} #"


def _report_header(pandorica_version: str) -> list[str]:
    """Build the citation / provenance preamble that opens every saved log.

    The block is emitted verbatim through the log callback (so callers — the
    pandorica CLI, custom scripts — all see the same text in their terminal) and is
    also the first thing written into ``stitch_log.txt`` next to the stitched volume.
    The text covers three points a reader needs to reproduce or attribute a run:

        1. Tool name + version (what produced this output).
        2. Project URL + license (where to verify / how it may be used).
        3. BibTeX entry for the software (academic citation for pandorica).

    Followed by the runtime ``Settings`` block, the file is self-contained:
    given the log + the named pandorica version, the run can be reproduced.

    Note: prior-work references for the stitching method live in the source
    (where the algorithms are documented), not here — pandorica's method is
    an independent reimplementation and does not borrow code from upstream,
    so no third-party citation is required of users of this output.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [
        _BANNER_BORDER,
        _h(" PANDORICA  —  serial-section tomogram stitcher"),
        _h(f" Version : pandorica v{pandorica_version}"),
        _h(f" Date    : {now}"),
        _h(" Project : https://github.com/pandorica-scientific/pandorica"),
        _h(" License : PolyForm Noncommercial 1.0.0"),
        _BANNER_BORDER,
        _h(),
        _h(" Please cite pandorica if it contributes to a publication:"),
        _h(),
        _h("   @software{kiewisz_pandorica_2026,"),
        _h("     author  = {Kiewisz, Robert},"),
        _h("     title   = {pandorica: analytical tools for electron microscopy},"),
        _h("     year    = {2026},"),
        _h(f"     version = {{v{pandorica_version}}},"),
        _h("     url     = {https://github.com/pandorica-scientific/pandorica},"),
        _h("     license = {PolyForm-Noncommercial-1.0.0}"),
        _h("   }"),
        _h(),
        _BANNER_BORDER,
        "",
    ]


def _fmt_pose(p):
    return f"angle={p.angle:+8.3f}°  Tx={p.tx:+10.1f}  Ty={p.ty:+10.1f}  scale={p.scale:.4f}"


def _parse_objects(text: str | None):
    """``"1,3"`` -> ``(1, 3)``; ``None`` stays ``None``."""
    if text is None or not str(text).strip():
        return None
    try:
        objs = tuple(int(t) for t in str(text).replace(" ", "").split(",") if t)
    except ValueError:
        raise ValueError(f"--imod-objects takes object numbers like 1,3; got {text!r}") from None
    if not objs or min(objs) < 1:
        raise ValueError(f"--imod-objects numbers start at 1; got {text!r}")
    return objs


def _ascii_volume_summary(sections):
    """
    Identify ASCII Amira volumes among ``sections`` and report on them.

    Returns ``(n_ascii, total_bytes)``. ASCII ``.am`` images are ~200× slower
    to parse than BINARY-LITTLE-ENDIAN — without this audit, users see a long
    silent wait and assume the pipeline hung.
    """
    from os.path import getsize

    n_ascii = 0
    total_bytes = 0
    for s in sections:
        if not s.has_volume() or s.image_path is None:
            continue
        try:
            with open(s.image_path, "rb") as f:
                head = f.read(200)
        except OSError:
            continue
        if b"AmiraMesh 3D ASCII" in head:
            n_ascii += 1
            with suppress(OSError):
                total_bytes += getsize(s.image_path)
    return n_ascii, total_bytes


def _start_lines(report: StartReport, names: list[str]) -> list[str]:
    """One log line per start step of the track clean-up, with its count, in the order run."""
    if report.threshold_A is None:
        smoothing = "after the stitch, on whole chains"
    else:
        smoothing = f"{report.smoothed_points} points moved (threshold {report.threshold_A:.1f} Å)"
    lines = [
        f"  exact copies removed     : {len(report.copies)}",
        f"  very short pieces removed: {len(report.short)}",
        f"  pieces lying on another  : {len(report.overlaps)}",
        f"  jerk smoothing           : {smoothing}",
        f"  tracing breaks joined    : {len(report.break_joins)}",
    ]
    if report.face_moved:
        # Measured after the removals only: smoothing never counts.
        lines.append(
            "  faces moved by removals  : "
            + ", ".join(names[k] for k in report.face_moved)
            + "   (a removed piece held the section's lowest or highest point)"
        )
    return lines


# The crossing guard's actions, as cross_guard.guard_crossings names them.
_GUARD_ACTIONS = ("swapped", "reassigned", "refused")


def _guard_lines(guard: list[dict | None], labels: list[str]) -> list[str]:
    """One log line per interface where the crossing guard changed a join."""
    lines = []
    for label, actions in zip(labels, guard, strict=True):
        if not actions or not any(len(v) for v in actions.values()):
            continue
        counts = ", ".join(f"{key} {len(actions.get(key, []))}" for key in _GUARD_ACTIONS)
        lines.append(f"  crossing guard {label.replace('->', ' → ')}: {counts}")
    return lines


def _end_lines(export_log: str) -> list[str]:
    """
    The track clean-up lines of the export's own ``stitch_log.txt``, from its first
    ``refine end:`` line on (the export writes them last), indented for the run's log.

    ``run_stitch`` rewrites ``stitch_log.txt`` with its own report, so these lines are
    carried over before that.
    """
    try:
        with open(export_log) as f:
            text = f.read().splitlines()
    except OSError:
        return []
    start = next((i for i, line in enumerate(text) if line.startswith("refine end:")), None)
    if start is None:
        return []
    return [f"  {line}" for line in text[start:] if line.strip()]


def run_stitch(
    input_dir: str,
    output_dir: str | None = None,
    *,
    image_fill: bool = True,
    method: str = "ncc",
    warp_omega: float = 0.3,
    warp_tangent_weight: float = 0.4,
    cut_vertical_jog_rho: float = 2.0,
    cpd_coarse: bool = True,
    refine_tracks: bool = True,
    downscale: int = 1,
    use_gpu: bool | None = None,
    gpu_chunk: int | None = None,
    warp_coarse_px: int = 8,
    workers: int | None = None,
    allow_scale: bool = False,
    lambda_scale: float = 1.0,
    pixel_size: float | None = None,
    force_pixel_size: float | None = None,
    imod_objects: str | None = None,
    dev: bool = False,
    log=print,
) -> dict:
    """
    Stitch a folder of serial-section tomograms and write the output.

    :param input_dir: folder of section volumes (Amira ``.am``, MRC ``.mrc``/``.rec`` or
        TIFF stacks) and microtubule graphs (Amira ``*_spatialGraph.am`` or IMOD ``.mod``),
        paired by file name. Output files follow the input formats.
    :param output_dir: output folder (default ``<input_dir>/stitched_output``).
    :param image_fill: also align MT-free regions from image content (needs volumes).
    :param method: image-fill matching metric — ``'ncc'`` (default, cv2 FFT, fast),
        ``'grad'`` (NCC on edge maps), ``'mi'`` (mutual information; ~2× slower,
        helps only for cross-modality / contrast-mismatched faces).
    :param warp_omega: TPS vorticity bound (lower = smoother / fewer whirlpools).
    :param warp_tangent_weight: gentle tangent-continuity term in the fine warp (0 = off,
        ~0.4 = gentle). Nudges matched SHALLOW-MT stubs toward continuing smoothly across the
        seam (minimises "stairs"), staying subordinate to the vorticity/detJ guard so it never
        forces a whirlpool nor smooths a wrong (near-vertical) match into a convincing fake.
    :param cut_vertical_jog_rho: cut a NEAR-VERTICAL matched pair from chaining when its
        residual lateral jog (after coarse+warp) exceeds this many ρ (``0`` = off). Such pairs
        have no reliable in-plane direction to judge them by; a large jog means two different
        microtubules were joined. Conservative (``2.0``):
        on a healthy stack no near-vertical pair clears it.
    :param cpd_coarse: CPD multi-seed coarse rotation search (decoy-/±90°-robust).
    :param refine_tracks: clean the microtubule tracks (on by default). Before the joins,
        each section graph loses exact copies, very short pieces and pieces lying on another
        piece; small jerks are smoothed and breaks in the tracing inside a section are joined
        where both ends lie more than 1000 Å from the section's faces. After the joins, the
        breaks left (on chain ends still free) are joined, chains are joined across one
        missing section, short chains and chains lying on another are removed, and the seams
        are smoothed. Removed tracks go to
        stitched_spatialGraph_removed.am (Amira output) and every change to
        stitch_record.json. Skipped unless every section has a graph. The crossing guard in
        the join decision runs either way.
    :param downscale: integer volume decimation (1 = full resolution).
    :param use_gpu: GPU warp; ``None`` = auto (CUDA→MPS→CPU), ``False`` = force CPU.
    :param gpu_chunk: Z-slice chunk for the GPU warp. ``None`` (default) sizes
        the chunk from free CUDA memory so peak per-chunk allocation stays
        under 50 % of free VRAM (clamped to [1, 64] slices). On MPS the query
        API is unavailable; falls back to 4. Pass an explicit int to override.
    :param warp_coarse_px: TPS displacement-grid spacing in canvas pixels
        (default 8). The smooth warp is evaluated on a coarse canvas grid and
        bilinearly interpolated to full resolution — sub-pixel error, but cuts
        the dominant export cost from minutes to seconds. ``0`` forces the
        original per-pixel evaluation.
    :param workers: CPU workers (``None`` = cpu_count − 2): threads for the image coarse,
        processes that align and fill the interfaces side by side.
    :param allow_scale: also estimate a per-section isotropic scale in the
        Procrustes fit and the global solve. Default ``False`` keeps Scale=1.0
        for every section (matches the prior behavior). Enable when you
        actually need scale recovery — e.g. when ASCII-vs-binary readers or
        section-thickness mismatch produce a per-section scale offset.
    :param lambda_scale: weight of the scale→1 prior in the global solve
        (only active with ``allow_scale=True``). Higher = pulled harder
        toward 1; default ``1.0`` is a mild bias that suppresses greedy's
        multiplicative scale drift while still letting the solve adapt.
    :param pixel_size: pixel size in Å for files that carry none: TIFF stacks, MRC files
        without a calibration (IMOD writes 1.0 Å then; anything below 2.5 Å counts as none),
        and IMOD models in pixels without a volume. A file with its own calibration that
        differs by more than 1% stops the run; Amira files ignore it.
    :param force_pixel_size: pixel size in Å that replaces every file's own value: MRC and
        TIFF headers, Amira volume bounding boxes (the origin is kept), and the conversion of
        IMOD models. Amira graphs are taken to be in true Å and are never rescaled. Not with
        --pixel-size.
    :param imod_objects: IMOD object numbers to read as microtubules, as 3dmod numbers them
        (for example ``1,3``); default every object of open contours.
    :param dev: stream the full per-interface internals, the dense QC table, the
        per-section pose matrices, and the per-stage timing to the terminal (for
        debugging). Default ``False`` prints a clean, legible summary instead; the
        full detail is **always** written to ``stitch_log.txt`` either way.
    :param log: line logger (default ``print``); receives each report line.
    :return: dict with output paths and a timing/settings report.
    """
    import os as _os

    check_not_starting_worker()
    t0 = time.perf_counter()
    out = output_dir or join(input_dir, "stitched_output")
    if workers is None:
        workers = max(1, (_os.cpu_count() or 4) - 2)
    device = "cpu" if use_gpu is False else accel.pick_device(True)
    gpu_on = device != "cpu"

    report = [
        *_report_header(_VERSION),
        "--- Settings (full kwargs for reproduction) ---",
        f"input_dir      : {input_dir}",
        f"output_dir     : {out}",
        f"downscale      : {downscale}",
        f"image_fill     : {image_fill}",
        f"method         : {method}",
        f"warp_omega     : {warp_omega}",
        f"warp_tan_weight: {warp_tangent_weight}",
        f"cut_vert_jog_ρ : {cut_vertical_jog_rho}",
        f"cpd_coarse     : {cpd_coarse}",
        f"refine_tracks  : {refine_tracks}",
        f"use_gpu        : {use_gpu}   (resolved device: {device})",
        f"gpu_chunk      : {gpu_chunk}   "
        f"({'auto (sized from free VRAM)' if gpu_chunk is None else 'manual'})",
        f"warp_coarse_px : {warp_coarse_px}",
        f"workers        : {workers}",
        f"pixel_size     : {pixel_size}",
        f"force_pixel_sz : {force_pixel_size}",
        f"imod_objects   : {imod_objects}",
        f"dev            : {dev}",
        "",
    ]
    for line in report:
        log(line)

    def _say(msg):
        report.append(msg)
        log(msg)

    def _dev(msg):
        # Full detail: always recorded to stitch_log.txt; echoed to the terminal only
        # under --dev, so the default view stays clean.
        report.append(msg)
        if dev:
            log(msg)

    def _clean(msg):
        # A legible terminal-only line for the default view (the file keeps the fuller
        # _dev line instead). Suppressed under --dev, where the full line shows.
        if not dev:
            log(msg)

    def _coarse_clean(info):
        # One readable line per interface in the default view; the full "[image-pose] …"
        # line is recorded via _dev / the log file.
        lbl = info["label"].replace("->", " → ")
        sh = info["shift"]
        bits = [f"rotate {info['rot']:+.1f}°", f"shift {abs(sh[0]):.0f}×{abs(sh[1]):.0f} px"]
        if info.get("aniso_committed"):
            bits.append(f"stretch {info['sx']:.2f}×{info['sy']:.2f}")
        line = f"  {lbl}   {', '.join(bits)}   ({info['agree']:.0%} agree)"
        if info.get("flagged") or not info.get("trans_ok", True):
            line += "   — REVIEW (verify visually)"
        _clean(line)

    def _joint_status(row):
        # One readable status line per joint in the default view (replaces the dense
        # coarse/rel/match/warp/QC table, which goes to _dev / the log file).
        lbl = row["interface"].replace("->", " → ").strip()
        m = f"{row['match_frac'] * 100:.0f}% matched"
        if not row["chained"]:
            _clean(
                f"  REVIEW  {lbl}   not connected · {m}"
                + (f" · {row['reasons']}" if row["reasons"] else "")
            )
        elif not row["warp_ok"]:
            _clean(f"  {lbl}   connected · {m} · warp too twisty — kept coarse alignment")
        else:
            _clean(f"  {lbl}   connected · {m} · warp applied")

    # --- load -------------------------------------------------------------- #
    t = time.perf_counter()
    ds = load_dataset(
        input_dir,
        pixel_size=pixel_size,
        force_pixel_size=force_pixel_size,
        imod_objects=_parse_objects(imod_objects),
    )
    # Only now, once the input has sections: a mistyped path must not be created as
    # <input>/stitched_output and then reported as an empty folder.
    makedirs(out, exist_ok=True)
    has_vol = all(s.has_volume() for s in ds.sections)
    # Every section has a microtubule graph. Decided before the track clean-up, so a section
    # it empties does not switch the run to image-only.
    n_graph = sum(1 for s in ds.sections if len(s.coords) > 0)
    use_mt = n_graph == len(ds)
    t_load = time.perf_counter() - t
    _say(f"--- Loaded {len(ds)} sections ({', '.join(ds.names)}) ---")
    for s in ds.sections:
        _say(f"  {s.name:>16}: {s.n_mts:5d} MTs   {s.describe()}")
    for note in ds.notes:
        _say(f"  note: {note}")
    # Fail before hours of matching: one volume format and one data type per stack.
    _say(f"  formats: {stack_formats_line(ds)}")

    # ASCII Amira volumes parse at ~25 MB/s (vs ~5 GB/s for binary). Each is parsed once in
    # full, on its first read, to index its slices; later reads parse only the slices they
    # need. Warn up front so the long wait doesn't look like a hang. Estimate is rough — kept
    # as a range so it doesn't look more precise than it is.
    n_ascii, ascii_bytes = _ascii_volume_summary(ds.sections)
    if n_ascii:
        gb = ascii_bytes / (1024**3)
        est_min = ascii_bytes / (25 * 1024**2) / 60  # one full parse at ~25 MB/s
        _say(f"  NOTE: {n_ascii}/{len(ds)} volume(s) are ASCII Amira (~{gb:.1f} GB total).")
        _say(
            "        ASCII parsing is ~200x slower than binary; each ASCII volume is parsed once "
            f"in full (roughly {est_min * 0.7:.0f}-{est_min * 1.3:.0f} min in all), then read "
            "slice by slice."
        )
        _say(
            "        Re-export volumes as 'AmiraMesh BINARY-LITTLE-ENDIAN' "
            "for ~200x faster loads.\n"
        )

    if not use_mt and not has_vol:
        raise ValueError(
            "Nothing to stitch: sections lack both complete microtubule graphs "
            "AND volumes. Provide a graph for every section (Amira *_spatialGraph.am or "
            "IMOD .mod: MT-based stitching) or a volume for every section (.am, .mrc, .rec, "
            ".tif: image-only stitching)."
        )
    mode = "MT-based" if use_mt else "image-only"
    _say(f"  mode: {mode}\n")

    # --- track clean-up, start steps (on the section graphs, before the joins) --- #
    refine = None
    refine_start = None
    t_refine = None
    if refine_tracks and use_mt:
        t = time.perf_counter()
        refine = refine_settings.RefineSettings()
        # Read at call time, so an experiment can switch where the smoothing runs.
        refine_start = refine_sections(ds, refine, smooth=refine_settings.SMOOTH_AT_START)
        t_refine = time.perf_counter() - t
        _say("--- Track clean-up before the joins (--refine-tracks) ---")
        for line in _start_lines(refine_start, ds.names):
            _say(line)
        _say("")
    elif refine_tracks:
        _say("--- Track clean-up skipped: not every section has a microtubule graph ---\n")
    coords = ds.coords_list()

    # One pool of worker processes for the interfaces, shared by the solve and the fill. Its
    # processes start when the first interfaces are mapped.
    with cut_pool(workers) as pool:
        # --- poses: MT-based or image-only ------------------------------------- #
        t = time.perf_counter()
        t_solve = 0.0
        t_coarse = 0.0
        if use_mt:

            finished = {}

            def _solve_progress(phase, k, ntot):
                # Fired as interface k is finished; with several workers they finish in any
                # order, so the count is of interfaces finished in this phase.
                finished[phase] = finished.get(phase, 0) + 1
                i = finished[phase]
                _dev(f"  [{phase}] interface {i}/{ntot}")
                verb = "re-aligned" if phase == "rescue-warp" else "aligned"
                _clean(f"  {verb} {ds.interface_label(k).replace('->', ' → ')}  ({i}/{ntot})")

            if has_vol:
                # COARSE -> FINE (default): the image fixes the global pose — translation,
                # rotation, AND anisotropic scale — and that one pose is applied to the
                # microtubules too; the MTs then only fit the fine residual warp on top of
                # it (the spatially-varying baking deformation a single global affine
                # cannot hold). The MT pose solve is the no-volume path below.
                from pandorica.stitch.image_pose import image_only_poses

                _say(
                    "--- Coarse poses from image (rotation + shift + anisotropic scale; "
                    "applied to MTs) ---"
                )
                _dev(
                    "    NOTE: the inter-section ROTATION is image-derived; the MT match "
                    "fraction below validates it (a wrong rotation collapses the match)."
                )
                _tc = time.perf_counter()
                coarse_poses = image_only_poses(
                    ds,
                    metric=method if method != "mi" else "ncc",
                    workers=workers,
                    log=_dev,
                    on_interface=_coarse_clean,
                )
                t_coarse = time.perf_counter() - _tc
                _say("")
                _say("--- MT fine residual warp (relative to the image coarse; live) ---")
                _ts = time.perf_counter()
                result = stitch_sections(
                    coords,
                    coarse_poses=coarse_poses,
                    warp_omega_max=warp_omega,
                    warp_tangent_weight=warp_tangent_weight,
                    cut_vertical_jog_rho=cut_vertical_jog_rho,
                    progress=_solve_progress,
                    pool=pool,
                    section_names=ds.names,
                )
                t_solve = time.perf_counter() - _ts
            else:
                _say("--- No volumes: MT pose solve (coarse rotation -> register; live) ---")
                _ts = time.perf_counter()
                result = stitch_sections(
                    coords,
                    warp_omega_max=warp_omega,
                    warp_tangent_weight=warp_tangent_weight,
                    cut_vertical_jog_rho=cut_vertical_jog_rho,
                    cpd_coarse=cpd_coarse,
                    allow_scale=allow_scale,
                    lambda_scale=lambda_scale,
                    progress=_solve_progress,
                    pool=pool,
                    section_names=ds.names,
                )
                t_solve = time.perf_counter() - _ts

            poses = stitch.result_poses(result)
            mt_warps = stitch.result_warps(result)
            chain_pairs = [iface.id_pairs for iface in result.base.interfaces]
            # What the crossing guard changed in each join decision (None where it did
            # nothing), for the record.
            interface_guard = [
                iface.confidence.get("join_guard") for iface in result.base.interfaces
            ]
            # Chain on match trustworthiness, NOT the full QC: an interface whose warp is
            # too twisty to apply to pixels (rejected) but whose MT matches are coherent
            # is still safe to CONNECT. The volume already falls back to coarse for the
            # rejected warp.
            chain_accepted = [bool(iface.qc.chainable) for iface in result.base.interfaces]
            # What the join decision fitted on each interface, for the record.
            chain_fit = [
                {
                    key: float(iface.confidence[key])
                    for key in ("along_ratio", "depth_slope")
                    if key in iface.confidence
                }
                for iface in result.base.interfaces
            ]
            _say("--- Joints ---")
            rows = stitch.interface_rows(result, ds)
            for row in rows:
                _dev(
                    f"  {row['interface']:>16}: coarse={row['coarse_deg']:+7.1f}°  "
                    f"rel={row['relative_deg']:+7.2f}°  match={row['match_frac'] * 100:4.0f}%"
                    f"  along={row['along_ratio']:.2f}  depth_slope={row['depth_slope']:.2f}"
                    f"  rounds={row['join_rounds']}"
                    + (f" ({row['join_stop']})" if row["join_stop"] not in ("", "repeat") else "")
                    + f"  warp_ok={row['warp_ok']!s:5}  qc_ok={row['qc_ok']!s:5}"
                    f"  chained={row['chained']!s:5}"
                    f"  coarse_flag={row['hybrid_flag']!s:5}"
                    + (f"  [{row['reasons']}]" if row["reasons"] else "")
                    + (
                        "  [warp flagged but MTs chained]"
                        if row["chained"] and not row["qc_ok"]
                        else ""
                    )
                )
                _joint_status(row)
            for line in _guard_lines(
                interface_guard, [ds.interface_label(k) for k in range(len(ds) - 1)]
            ):
                _say(line)
            _say(f"  overall accepted: {result.accepted}")
            # Decompose the accept gate so a False is explained, not just reported.
            # accepted = base.accepted AND no coarse-flagged interface.
            if not result.accepted:
                flagged = [r["interface"] for r in rows if r["hybrid_flag"]]
                _say("  why not accepted:")
                if not result.base.accepted:
                    _say("    - base QC rejected an interface (see warp_ok / qc_ok above)")
                if flagged:
                    _say(
                        "    - coarse rotation flagged as ambiguous (sign / 180° "
                        f"unresolved): {', '.join(flagged)}"
                    )
                if not (flagged or not result.base.accepted):
                    _say("    - (no gating interface failed; check above)")
                _say(
                    "    NOTE: flagged = needs human review, NOT proven wrong "
                    "(large rotations the pipeline can't auto-verify are flagged)."
                )

            if result.rescues:
                _say("")
                _say(
                    f"--- MT rotation rescue: {len(result.rescues)} interface(s) where "
                    "the image coarse rotation failed (the dense MTs re-estimated it) ---"
                )
                for k, img_a, mt_a, img_m, mt_m, aniso in result.rescues:
                    aniso_s = (
                        f"  aniso=({aniso[0]:.3f},{aniso[1]:.3f})" if aniso is not None else ""
                    )
                    _say(
                        f"  {ds.interface_label(k):>16}: image {img_a:+.1f}° "
                        f"(match {img_m * 100:.0f}%)  ->  MT {mt_a:+.1f}° "
                        f"(match {mt_m * 100:.0f}%){aniso_s}"
                    )

            if result.scale_gates:
                _say("")
                _say(
                    f"--- MT scale-gate: {len(result.scale_gates)} interface(s) where the "
                    "image-coarse scale was dropped (the dense MTs matched better "
                    "rotation-only — an overfit stretch that warps the volume corner) ---"
                )
                for k, det, m_full, m_rot in result.scale_gates:
                    _say(
                        f"  {ds.interface_label(k):>16}: image scale det={det:.3f} "
                        f"(match {m_full * 100:.0f}%)  ->  rotation-only "
                        f"(match {m_rot * 100:.0f}%)"
                    )
        else:
            from pandorica.stitch.image_pose import image_only_poses

            _say("!" * 71)
            _say("! WARNING: image-only stitching (no microtubule graphs).")
            _say("! The inter-section ROTATION is recovered from image content alone.")
            _say("! For symmetric / near-circular cross-sections the image carries no")
            _say("! rotational cue, so the rotation can be unreliable — VERIFY VISUALLY,")
            _say("! and prefer providing *_spatialGraph.am (MT-based) when possible.")
            _say("!" * 71)
            _say("--- Image-only coarse poses (weighted-RANSAC rigid: rotation + shift) ---")
            _ts = time.perf_counter()
            poses = image_only_poses(
                ds,
                metric=method if method != "mi" else "ncc",
                workers=workers,
                log=_dev,
                on_interface=_coarse_clean,
            )
            t_solve = time.perf_counter() - _ts
            mt_warps = None
            chain_pairs = None
            chain_accepted = None
            chain_fit = None
            interface_guard = None
        t_stitch = time.perf_counter() - t
        _dev("")
        _dev("--- Global per-section poses (section 0 = gauge) ---")
        for name, p in zip(ds.names, poses, strict=True):
            _dev(f"  {name:>16}: {_fmt_pose(p)}")
        _dev("")

        # --- image-fill (MT-free regions; also the fine warp for image-only) --- #
        image_warps = None
        t_fill = 0.0
        if image_fill and not has_vol:
            _say("--- Image-fill skipped (no volumes) ---\n")
        if image_fill and has_vol:
            t = time.perf_counter()
            fill = imgwarp.image_residual_warps(
                ds,
                poses,
                mt_warps=mt_warps,
                method=method,
                omega_max=warp_omega,
                progress=lambda m, fr: None,
                pool=pool,
            )
            image_warps = fill.warps
            t_fill = time.perf_counter() - t
            _say(f"--- Image-fill: {fill.summary()} (metric={method}) ---")
            _say(f"  settings: {fill.settings.describe()}")
            for note in fill.notes():
                _say(f"  note: {note}")
            _say("")

    # --- export ------------------------------------------------------------ #
    t = time.perf_counter()
    # rich Progress bar with a single live-updating line. Falls back to plain prints
    # when stdout isn't a TTY (piped logs, CI capture) so log files don't fill with
    # ANSI noise.
    import sys as _sys

    def _export(progress):
        return stitch.export_stitched(
            ds,
            poses,
            out,
            downscale=downscale,
            write_volume=has_vol,
            warps=mt_warps,
            image_warps=image_warps,
            use_gpu=gpu_on,
            gpu_chunk=gpu_chunk,
            warp_coarse_px=warp_coarse_px,
            interface_id_pairs=chain_pairs,
            interface_accepted=chain_accepted,
            interface_join_fit=chain_fit,
            refine=refine,
            refine_start=refine_start,
            interface_guard=interface_guard,
            progress=progress,
        )

    if _sys.stdout.isatty():
        from rich.progress import (
            BarColumn,
            Progress,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        with Progress(
            TextColumn("  export: [progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("/"),
            TimeRemainingColumn(),
            transient=False,
        ) as bar:
            task = bar.add_task("starting…", total=1000)
            written = _export(
                lambda m, fr: bar.update(task, completed=int(fr * 1000), description=m)
            )
    else:
        written = _export(lambda m, fr: log(f"  export: {m} ({fr * 100:.0f}%)"))
    t_export = time.perf_counter() - t

    if refine is not None:
        # The export logged the end steps in its own stitch_log.txt, which is rewritten below.
        _say("")
        _say("--- Track clean-up after the joins (--refine-tracks) ---")
        for line in _end_lines(written["log"]):
            _say(line)

    total = time.perf_counter() - t0
    _say("")
    _say("--- Outputs ---")
    for k, v in written.items():
        _say(f"  {k:>8}: {v}")
    _say("")
    _say("--- Compute time ---")
    _dev(f"  load          : {t_load:7.1f} s")
    if t_refine is not None:
        _dev(f"  track clean-up: {t_refine:7.1f} s")
    _dev(f"  register      : {t_stitch:7.1f} s")
    if use_mt:
        if has_vol:
            _dev(f"    img-coarse  : {t_coarse:7.1f} s")
            _dev(f"    mt-warp     : {t_solve:7.1f} s")
        else:
            _dev(f"    mt-solve    : {t_solve:7.1f} s")
    else:
        _dev(f"    image-pose  : {t_solve:7.1f} s")
    _dev(f"  image-fill    : {t_fill:7.1f} s")
    _dev(f"  export/warp   : {t_export:7.1f} s")
    _dev(f"  TOTAL         : {total:7.1f} s")
    _clean(f"  total time: {int(total // 60)}m {int(total % 60):02d}s")

    log_path = join(out, "stitch_log.txt")
    with open(log_path, "w") as f:
        f.write("\n".join(report) + "\n")
    written["log"] = log_path
    written["report"] = "\n".join(report)
    written["seconds"] = total
    return written
