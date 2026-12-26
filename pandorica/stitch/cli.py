# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Headless, production entry point for the serial-section stitcher.

``run_stitch`` drives the full validated pipeline end-to-end with auto defaults —
load → each cut placed and its microtubules joined (one warp a cut) → optional image fill of
the regions without microtubules → GPU/CPU volume warp + microtubule merge —
and writes the stitched volume and the merged graph (in the input's formats), a log written
as the run goes (settings used, every cut's placement and joins, global poses, device,
environment, a compute time breakdown and the resources used) and a report page,
``stitch_report.html``. No GUI; safe to call from a terminal CLI or a cluster job.

GPU is auto-selected (CUDA → MPS → CPU) and memory-bounded (slice-chunked warp,
lazy volume loading), so the same call runs on a workstation, a Mac, or a CUDA box.
"""

import inspect
import time
from contextlib import nullcontext, suppress
from dataclasses import fields
from datetime import datetime
from os import makedirs, sep
from os.path import abspath, basename, join

import numpy as np

from pandorica._version import version as _VERSION
from pandorica.stitch.dataset import load_dataset, stack_formats_line
from pandorica.stitch import stitch as stitch
from pandorica.stitch import image_warp as imgwarp
from pandorica.stitch import accel as accel
from pandorica.stitch.cuts import CutResult, stitch_sections
from pandorica.stitch.parallel import check_not_starting_worker, cut_pool
from pandorica.stitch.refine import settings as refine_settings
from pandorica.stitch.refine.start import StartReport, refine_sections
from pandorica.stitch.report import view
from pandorica.stitch.report.journal import (
    PAGE_NAME,
    RunJournal,
    quiet_sigterm,
    terminate_raises,
)
from pandorica.stitch.report.render import write_page
from pandorica.stitch.report.resources import ResourceMonitor
from pandorica.stitch.report.seams import SeamKeeper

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
        smoothing = "not run"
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


# What a block's numbers mean, one or two lines under its heading in the terminal (never in the
# log): the words of docs/superpowers/specs/2026-12-14-terminal-readability-design.md.
_HINTS = {
    "loaded": ("MTs: microtubules traced in each section's graph.",),
    "clean-up": (
        "Fixes to the traced microtubules before they are joined; counts only, nothing to act on.",
    ),
    "cuts": (
        "sure: joins drawn as one microtubule; they alone align the sections. possible: joins "
        "that may be right, labelled in the graph and used for nothing.",
        "✗ not placed: the section's position is a guess. ! few sure joins: look at the seam.",
    ),
    "image-only": (
        "Rotation and shift from the images alone: no microtubules check them, so look at any "
        "cut marked !.",
        "agree: the share of image patches that fit it; 20–90% is usual.",
    ),
    "fill": (
        "Aligns the areas without microtubules from the image. A refused cut keeps the "
        "microtubules' warp; that is normal.",
    ),
    "fill-image-only": (
        "Aligns each cut from the image. A refused cut keeps the rotation and shift; that is "
        "normal.",
    ),
}


def _pose_line(info: dict) -> tuple[str, bool]:
    """One cut's line under the image poses (without microtubules), and whether it is marked:
    ``!`` only where the image step was unsure or too few image patches agreed (agree alone says
    nothing of right or wrong)."""
    lbl = info["label"].replace("->", " → ")
    sh = info["shift"]
    bits = [f"rotate {info['rot']:+.1f}°", f"shift {abs(sh[0]):.0f}×{abs(sh[1]):.0f} px"]
    if info.get("aniso_committed"):
        bits.append(f"stretch {info['sx']:.2f}×{info['sy']:.2f}")
    unsure = bool(info.get("flagged"))
    few = not info.get("trans_ok", True)
    line = (
        f"  {'!' if unsure or few else ' '} {lbl}   {', '.join(bits)}   ({info['agree']:.0%} agree)"
    )
    if unsure or few:
        why = [w for w, on in (("unsure", unsure), ("too few image patches agreed", few)) if on]
        line += f"   {'; '.join(why)}; look at this seam"
    return line, unsure or few


def _cut_line(label: str, cut: CutResult) -> str:
    """One cut's line in the default view: a mark (✓ joined; ! placed, with few sure joins or
    none; ✗ not placed), and how many joins are sure and possible."""
    lbl = label.replace("->", " → ").strip()
    if not cut.placed:
        return f"  ✗ {lbl}   not placed · its position is a guess: look at this seam"
    state = "joined" if cut.chained else "not joined"
    line = f"{lbl}   {state} · {len(cut.sure)} sure, {len(cut.possible)} possible"
    if cut.few:
        return f"  ! {line} · few sure joins: look at this seam"
    return f"  ✓ {line}"


def _cut_detail(label: str, cut: CutResult) -> str:
    """One cut's line for the log: how it was placed, the step at the seam and the warp."""
    p, law = cut.placement, cut.law
    s = np.linalg.svd(cut.pose.matrix, compute_uv=False)
    levels = [sum(j.level == n for j in cut.possible) for n in (3, 2, 1)]
    smoothing = "none" if cut.warp.smoothing is None else f"{cut.warp.smoothing:g}"
    return (
        f"  {label:>16}: rotation={cut.pose.angle:+.2f}°  stretch={s[0]:.3f}x{s[1]:.3f}  "
        f"ends={cut.ends[0]}/{cut.ends[1]}  placed={cut.placed!s:5} (score {p.score:.2f}: joins "
        f"{p.joins:.0f}, images {p.pictures:.1f}; {p.source})  sure={len(cut.sure)}  "
        f"possible={len(cut.possible)} (levels 3/2/1: {levels[0]}/{levels[1]}/{levels[2]})  "
        f"seam: {law.g:.0f} Å + {law.b:.2f} x depth  warp smoothing={smoothing}"
    )


# The export's progress messages (by their start) and the part of the export each begins,
# for the Time and Resources tables; ``None`` ends the last part.
_EXPORT_PARTS = (
    ("merging", "merge", "Merging the microtubules"),
    ("warping", "warp-volume", "Warping the sections and writing the volume"),
    ("writing volume", "finish-volume", "Finishing the volume"),
    ("writing the graph", "graph", "Writing the graph and the clean-up after the joins"),
    ("done", None, None),
)
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _stack_name(input_dir: str) -> str:
    """The input folder's name (the stack's name on the report page)."""
    return basename(abspath(input_dir).rstrip(sep)) or str(input_dir)


def _settings_items(settings) -> list[tuple[str, object]]:
    """The fields of a settings dataclass, in order."""
    return [(f.name, getattr(settings, f.name)) for f in fields(settings)]


def _settings_text(settings) -> str:
    return ", ".join(f"{k}={v}" for k, v in _settings_items(settings))


def _processor() -> str:
    """The processor: its architecture, and the name the system gives it when it differs."""
    import platform

    machine, name = platform.machine(), platform.processor()
    return machine if not name or name == machine else f"{machine} ({name})"


def _linear_algebra() -> dict:
    """numpy's linear-algebra library and its version, as ``numpy.show_config`` reports them
    (it decides how fits round in their last digits)."""
    try:
        import numpy as np

        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return {
            "name": str(blas.get("name") or "unknown"),
            "version": str(blas.get("version") or "unknown"),
        }
    except Exception:  # noqa: BLE001 - an older numpy, or a build that does not say
        return {"name": "unknown", "version": "unknown"}


def _linear_algebra_text(lib: dict) -> str:
    return lib["name"] if lib["version"] == "unknown" else f"{lib['name']} {lib['version']}"


def _environment(device: str) -> list[tuple[str, str]]:
    """What the run ran on: the command, versions, the machine, the device, thread settings.
    Package versions come from their metadata, so nothing is imported for this."""
    import os
    import platform
    import shlex
    import sys
    from importlib import metadata

    import psutil

    def ver(*names: str) -> str:
        for name in names:
            with suppress(metadata.PackageNotFoundError):
                return metadata.version(name)
        return "not installed"

    gpu = device
    if device == "cuda":
        with suppress(Exception):
            gpu = f"cuda, {sys.modules['torch'].cuda.get_device_name()}"
    elif device == "mps":
        gpu = f"mps, Apple graphics ({platform.machine()})"
    env = [
        ("command", shlex.join(sys.argv)),
        ("pandorica", _VERSION),
        ("Python", platform.python_version()),
        ("numpy", ver("numpy")),
        ("linear algebra", _linear_algebra_text(_linear_algebra())),
        ("scipy", ver("scipy")),
        ("torch", ver("torch")),
        ("OpenCV", ver("opencv-python-headless", "opencv-python")),
        ("psutil", ver("psutil")),
        ("Jinja2", ver("jinja2")),
        ("platform", platform.platform()),
        ("processor", _processor()),
        ("processor cores", str(os.cpu_count())),
        ("memory", f"{psutil.virtual_memory().total / 2**30:.0f} GB"),
        ("device", gpu),
    ]
    env += [(v, os.environ[v]) for v in _THREAD_VARIABLES if os.environ.get(v)]
    return env


def _machine(workers: int) -> dict:
    """The machine as the case bundle's manifest records it: what decides how fits round
    (platform, processor, numpy's linear-algebra library, thread variables, workers), and
    nothing the log's Environment block does not list."""
    import os
    import platform

    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "processor": _processor(),
        "linear_algebra": _linear_algebra(),
        "threads": {v: os.environ[v] for v in _THREAD_VARIABLES if os.environ.get(v)},
        "workers": int(workers),
    }


def _share_settings(args: dict) -> dict:
    """The run's settings for the case bundle: the annotated ``run_stitch`` parameters as
    called, JSON-safe, the home folder in paths written as ``~``."""
    import numbers

    from pandorica.share.bundle import redact_home

    out = {}
    for name, p in inspect.signature(run_stitch).parameters.items():
        if p.annotation is inspect.Parameter.empty:
            continue
        v = args[name]
        if v is None or isinstance(v, bool):
            pass
        elif isinstance(v, numbers.Integral):
            v = int(v)
        elif isinstance(v, numbers.Real):
            v = float(v)
        else:
            v = redact_home(str(v))
        out[name] = v
    return out


def _share_consent(share: bool, consent):
    """The consent a run with ``share`` goes on with; ``None`` runs without sharing.

    A build without an upload form says so; without a consent the terms are asked on the
    terminal (a Rich console on standard output), as the command does. A terminal that
    cannot be read is no answer.
    """
    if not share:
        return None
    from rich.console import Console

    from pandorica.share import terms

    console = Console(highlight=False)
    if not terms.available():
        console.print(terms.NOT_AVAILABLE, style="yellow", markup=False)
        return None
    if consent is not None:
        return consent
    try:
        return terms.ask(console)
    except (OSError, ValueError):  # a broken terminal read: no answer
        console.print(terms.NO_TERMINAL, style="yellow", markup=False)
        return None


def _resource_lines(journal, monitor, rep: dict) -> list[str]:
    """The log's ``--- Resources ---`` block, from the stopped resource monitor; ``rep`` holds
    the seam keeper and the time spent on the page."""
    s = monitor.summary()
    gb = float(1 << 30)
    peak = next(
        (
            st.title
            for st in journal.steps
            if not st.sub and st.end is not None and st.start <= s["peak_t"] <= st.end
        ),
        None,
    )
    gpu = "not used" if s["gpu_peak"] is None else f"{s['gpu_peak'] / gb:.2f} GB at most"
    lines = [
        "",
        "--- Resources ---",
        f"  memory at most        : {s['peak_mem'] / gb:.2f} GB, all pandorica processes "
        "together" + (f", during: {peak}" if peak else ""),
        f"  processor             : {s['cpu_s']:.1f} s of processor time in {s['wall_s']:.1f} s"
        f", {s['cores']:.1f} cores busy on average, of {s['cpu_count']}",
        f"  graphics memory       : {gpu}",
        f"  disk                  : read {s['read'] / gb:.2f} GB, wrote {s['written'] / gb:.2f} GB",
    ]
    if s["drive_free"] is not None:
        lines.append(f"  free on output drive  : {s['drive_free'] / gb:.0f} GB")
    keeper = 0.0 if rep["seams"] is None else rep["seams"].seconds
    lines.append(
        f"  the report's own cost : seam pictures {keeper:.1f} s, page {rep['page_s']:.1f} s "
        f"({rep['pages']} builds), resource sampling {s['own_cpu_s']:.2f} s of processor time"
    )
    return lines


def run_stitch(
    input_dir: str,
    output_dir: str | None = None,
    *,
    image_fill: bool = True,
    method: str = "ncc",
    warp_omega: float = 0.3,
    refine_tracks: bool = True,
    downscale: int = 1,
    use_gpu: bool = True,
    gpu_chunk: int | None = None,
    warp_coarse_px: int = 8,
    workers: int | None = None,
    pixel_size: float | None = None,
    force_pixel_size: float | None = None,
    imod_objects: str | None = None,
    dev: bool = False,
    share: bool = False,
    share_consent=None,
    replay=None,
    log=print,
) -> dict:
    """
    Stitch a folder of serial-section tomograms and write the output.

    :param input_dir: folder of section volumes (Amira ``.am``, MRC ``.mrc``/``.rec`` or
        TIFF stacks) and microtubule graphs (Amira ``*_spatialGraph.am`` or IMOD ``.mod``),
        paired by file name. Output files follow the input formats.
    :param output_dir: output folder (default ``<input_dir>/stitched_output``).
    :param image_fill: also align the regions without microtubules from the images (needs
        volumes).
    :param method: image-fill matching metric — ``'ncc'`` (default, cv2 FFT, fast),
        ``'grad'`` (NCC on edge maps), ``'mi'`` (mutual information; ~2× slower,
        helps only for cross-modality / contrast-mismatched faces).
    :param warp_omega: the largest local twist (curl) the image fill's warp may have; lower is
        smoother, with fewer swirls.
    :param refine_tracks: clean the microtubule tracks (on by default). Before the joins,
        each section graph loses exact copies, very short pieces and pieces lying on another
        piece; small jerks are smoothed and breaks in the tracing inside a section are joined
        where both ends lie more than 1000 Å from the section's faces. After the joins, the
        breaks left (on chain ends still free) are joined, chains are joined across one missing
        section (where both cuts have enough sure joins), chains under 250 Å beside a kept chain and
        chains lying on another are removed, and the seams are smoothed. Removed tracks go to
        stitched_spatialGraph_removed.am (Amira output) and every change to stitch_record.json.
        Skipped unless every section has a graph. Without it, a microtubule that was traced twice
        makes its joins only possible: each copy is as good as the other.
    :param downscale: read the volumes taking every N-th voxel along each axis (1 = full
        resolution).
    :param use_gpu: warp on the first GPU found (CUDA, then Apple MPS, else the CPU); off
        (``--no-use-gpu``) forces the CPU.
    :param gpu_chunk: Z-slice chunk for the GPU warp. ``None`` (default) sizes
        the chunk from free CUDA memory so peak per-chunk allocation stays
        under 50 % of the free GPU memory (clamped to [1, 64] slices). On MPS the query
        API is unavailable; falls back to 4. Pass an explicit int to override.
    :param warp_coarse_px: displacement-grid spacing in canvas pixels
        (default 8). The smooth warp is evaluated on a coarse canvas grid and
        bilinearly interpolated to full resolution — sub-pixel error, but cuts
        the dominant export cost from minutes to seconds. ``0`` forces the
        original per-pixel evaluation.
    :param workers: CPU workers (``None`` = cpu_count − 2): processes that place, join and fill
        the cuts side by side.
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
    :param dev: stream the full per-interface internals, every cut's details, the
        per-section pose matrices, and the per-stage timing to the terminal (for
        debugging). Default ``False`` prints a clean, legible summary instead; the
        full detail is **always** written to ``stitch_log.txt`` either way.
    :param share: also save a case bundle (a ZIP file in the output folder) that you can
        upload: your microtubule graphs and the file headers; a copy of every section at a
        quarter of its resolution, and the image slices the stitch read; full-resolution boxes
        around microtubule ends near each cut (on a dense stack, up to about half of your
        volume); and the run's log, record and report. A bundle can be several gigabytes.
        Nothing is sent. The data-sharing terms are shown first and need your agreement.
    :param log: line logger (default ``print``); receives each terminal line.
    :return: dict with output paths (``page`` is the report page, ``stitch_report.html``;
        ``log`` is ``stitch_log.txt``), the log's text (``report``), the run's seconds, and
        ``verdict``: the page's verdict (``headline``, ``sub``, ``to_check``, ``checked``), which
        the command shows as its Result panel.

    The output folder gets ``stitch_log.txt``, written line by line as the run goes (each
    line starts with the time since the start), and ``stitch_report.html``, a page rebuilt
    after each step: what to check, the cuts, the microtubules per section, the seams, the
    time and the resources used. A run that fails or is stopped (Ctrl-C, SIGTERM) still
    leaves both, saying where it stopped, and the error is raised again.

    With ``share``, the case bundle is ``pandorica_case_<YYYY-MM-DD_HHMMSS>.zip`` in the output
    folder, and the returned dict gains ``bundle`` (its path) and ``bundle_bytes``. A run that
    fails or is stopped with Ctrl-C still finishes the bundle from what was captured (its
    manifest says ``failed`` or ``stopped``) and puts ``{"path", "bytes", "status"}`` on the
    raised error as ``share_bundle``; SIGTERM deletes the partial bundle. Sharing never fails
    a run: an error in it turns it off with one warning.

    Code that has asked for the agreement itself passes ``share_consent`` (a
    ``pandorica.share.terms.Consent``) with ``share=True``; without one the terms are asked on
    the terminal. ``replay`` is for the bundle's own tools (``pandorica replay``): a
    ``pandorica.share.replay.ReplaySource``, with the sections' volumes served from the bundle;
    the export then does all it does when it writes the volume but write it, and the run has no
    seam pictures. Neither is a command-line option.
    """
    args = {k: v for k, v in locals().items() if k != "log"}  # as called, for the settings
    import os as _os

    check_not_starting_worker()
    if share and replay is not None:
        raise ValueError("a replay of a case bundle does not save a bundle of its own")
    # The terms come before anything else; declined or not asked, the run goes on without.
    args["share_consent"] = _share_consent(share, share_consent)
    args["share"] = args["share_consent"] is not None
    out = output_dir or join(input_dir, "stitched_output")
    if workers is None:
        workers = max(1, (_os.cpu_count() or 4) - 2)
    device = accel.pick_device(True) if use_gpu else "cpu"
    gpu_on = device != "cpu"

    # The run's own log, written line by line into the output folder (opened at once when the
    # folder exists, else once the sections are loaded and the folder is made), the resource
    # monitor, the seam keeper, and the page, rebuilt after each step.
    journal = RunJournal(terminal=log, dev=dev)
    if _os.path.isdir(out):
        journal.open(out)
    monitor = ResourceMonitor(
        device=device, output_dir=out, origin=journal.origin, clock=journal.clock
    )
    journal.monitor = monitor
    rep: dict = {
        "seams": None,
        "record": None,
        "written": None,
        "pool": None,
        "page_s": 0.0,  # time spent building the page, and how often
        "pages": 0,
    }

    def _page() -> None:
        if journal.folder is None:
            return
        t = time.perf_counter()
        page = view.build_view(
            journal,
            monitor=monitor,
            seams=rep["seams"],
            record=rep["record"],
            written=rep["written"],
            folder=journal.folder,
        )
        write_page(join(journal.folder, PAGE_NAME), page)
        rep["page_s"] += time.perf_counter() - t
        rep["pages"] += 1

    journal.on_change = _page

    def _pool_pids() -> list[int]:
        pool = rep["pool"]
        return [] if pool is None else pool.worker_pids()

    sharing = None
    if args["share"]:
        from pandorica.share.session import ShareSession

        sharing = ShareSession(
            args["share_consent"],
            journal,
            lambda: {
                "settings": _share_settings(args),
                "device": device,
                "machine": _machine(workers),
            },
        )
    monitor.set_pids(_pool_pids)
    monitor.start()
    with terminate_raises(_pool_pids):
        try:
            written = _run_stitch(
                journal, monitor, rep, args, out, workers, device, gpu_on, _page, sharing
            )
        except BaseException as exc:
            # Written down while SIGTERM is still caught, and ignored: a second signal does
            # not cut the record short.
            with quiet_sigterm():
                journal.fail(exc)
                monitor.stop()
                with suppress(Exception):  # the page never replaces the run's own error
                    _page()
                if sharing is not None:  # the bundle's block, the log closed, the bundle
                    sharing.end_failed(exc)
                journal.close()
            raise
        finally:
            if sharing is not None:
                sharing.close()  # the recorder removed; a bundle not finished deleted
    return written


def _share_setting(share: bool, consent) -> str:
    """The Settings line of ``share``: no, or yes with the terms version and when agreed."""
    if not share:
        return "no"
    if consent is None:
        return "yes"
    try:
        when = f"{datetime.fromisoformat(consent.agreed_at):%Y-%m-%d %H:%M}"
    except ValueError:
        when = consent.agreed_at
    return f"yes (terms version {consent.terms_version}, agreed {when})"


def _run_stitch(
    journal, monitor, rep, args, out, workers, device, gpu_on, _page, sharing=None
) -> dict:
    """The body of :func:`run_stitch`, with its journal, monitor and report state, and the
    case bundle's session (``sharing``) when the run shares."""
    input_dir = args["input_dir"]
    image_fill = args["image_fill"]
    method = args["method"]
    warp_omega = args["warp_omega"]
    refine_tracks = args["refine_tracks"]
    downscale = args["downscale"]
    gpu_chunk = args["gpu_chunk"]
    warp_coarse_px = args["warp_coarse_px"]
    pixel_size = args["pixel_size"]
    force_pixel_size = args["force_pixel_size"]
    imod_objects = args["imod_objects"]
    dev = args["dev"]
    t0 = time.perf_counter()
    _say, _dev, _clean, _hint = journal.say, journal.detail, journal.clean, journal.hint
    facts = journal.facts
    facts["stack"] = _stack_name(input_dir)
    facts["device"] = device

    for line in _report_header(_VERSION):
        _say(line)
    _say("--- Settings (every value, for reproducing the run) ---")
    # What a default or an automatic choice came to, beside the value as called.
    resolved = {
        "output_dir": out if args["output_dir"] is None else "",
        "use_gpu": f"device {device}",
        "gpu_chunk": (
            "sized from the free graphics memory" if gpu_on and args["gpu_chunk"] is None else ""
        ),
        "workers": f"{workers}" if args["workers"] is None else "",
    }
    shown = {
        k: v for k, v in args.items() if k != "share_consent" and not (k == "replay" and v is None)
    }
    width = max(len(k) for k in shown)
    settings = []
    for k, v in shown.items():
        note = resolved.get(k, "")
        text = f"{v}" + (f"   ({note})" if note else "")
        if k == "share":
            text = _share_setting(v, args["share_consent"])
        elif k == "replay":
            text = basename(str(v))
        _say(f"{k:<{width}} : {text}")
        settings.append((k, text))
    facts["settings"] = settings
    _say("")
    if method == "mi":
        _dev("  the rotation and shift step uses ncc; mi is used by the image fill")
    _dev(
        f"  worker processes: {workers}"
        if workers > 1
        else "  worker processes: none, the cuts run in this process"
    )
    try:
        facts["environment"] = _environment(device)
    except Exception as e:  # noqa: BLE001 - the report never stops a run
        facts["environment"] = []
        journal.warn(f"the environment could not be listed: {type(e).__name__}: {e}")
    if facts["environment"]:
        _dev("--- Environment ---")
        for k, v in facts["environment"]:
            _dev(f"  {k:<22}: {v}")
        _dev("")

    def _coarse_clean(info):
        # One readable line per interface in the default view (see _pose_line); the full
        # "[image-pose] …" line is recorded via _dev / the log file.
        line, flagged = _pose_line(info)
        _clean(line)
        image_cuts[info["label"]] = {"rot": float(info["rot"]), "flagged": flagged}

    def _explain(key):
        for line in _HINTS[key]:
            _hint(line)

    def _image_log(line):
        _dev(line)
        if str(line).strip().startswith("[image-pose]"):
            facts.setdefault("image_lines", []).append(str(line).strip())

    image_cuts: dict[str, dict] = {}

    # --- load -------------------------------------------------------------- #
    journal.begin("load", "Loading the sections", header=False)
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
    journal.open(out)
    if sharing is not None:  # the bundle, and the recorder on every volume read from here
        sharing.start(ds, out)
    # A replay writes no volume, so it has no seam pictures.
    rep["seams"] = SeamKeeper(ds.names) if args["replay"] is None else None
    has_vol = all(s.has_volume() for s in ds.sections)
    # Every section has a microtubule graph. Decided before the track clean-up, so a section
    # it empties does not switch the run to image-only.
    n_graph = sum(1 for s in ds.sections if len(s.coords) > 0)
    use_mt = n_graph == len(ds)
    t_load = time.perf_counter() - t
    _say(f"--- Loaded {len(ds)} sections ({', '.join(ds.names)}) ---")
    _explain("loaded")
    for s in ds.sections:
        _say(f"  {s.name:>16}: {s.n_mts:5d} MTs   {s.describe()}")
    facts["sections"] = [
        {"name": s.name, "mts": int(s.n_mts), "describe": s.describe()}
        | ({"outside_volume": s.outside_volume.as_dict()} if s.outside_volume else {})
        for s in ds.sections
    ]
    for note in ds.notes:
        _say(f"  note: {note}")
    for warning in ds.warnings:
        journal.warn(warning)
    for error in ds.load_errors:
        name, _, why = error.partition(": ")
        journal.warn(f"{name} could not be read: {why}" if why else error)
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
    # A section stored with the other contrast (dense parts bright where the others have them
    # dark) is read flipped, when the images agree (pandorica.stitch.contrast).
    if has_vol:
        from pandorica.stitch.contrast import check_contrast

        contrast = check_contrast(ds, metric=method if method != "mi" else "ncc", workers=workers)
        if contrast is not None:
            for line in contrast.lines(ds.names):
                (_say if contrast.suspects else _dev)(f"  {line}")
            if contrast.flipped:
                flipped = ", ".join(ds.names[k] for k in contrast.flipped)
                journal.warn(
                    f"{flipped}: stored with the stack's contrast inverted (its faces lean bright "
                    "where the others lean dark, and the images match its neighbours better "
                    "flipped); read flipped. Check its seams in the stitched volume"
                )
            if sharing is not None:
                sharing.contrast_checked(ds)
    mode = "MT-based" if use_mt else "image-only"
    facts["mode"] = mode
    _say(f"  mode: {mode}\n")
    no_volume = [s.name for s in ds.sections if not s.has_volume()]
    if no_volume and len(no_volume) < len(ds):
        journal.warn(
            "no volume is written and the image fill is skipped: "
            f"{', '.join(no_volume)} {'has' if len(no_volume) == 1 else 'have'} no volume"
        )

    # --- track clean-up, start steps (on the section graphs, before the joins) --- #
    refine = None
    refine_start = None
    t_refine = None
    if refine_tracks and use_mt:
        journal.begin("clean-start", "Clean-up before the joins", header=False)
        t = time.perf_counter()
        refine = refine_settings.RefineSettings()
        refine_start = refine_sections(ds, refine, smooth=True)
        t_refine = time.perf_counter() - t
        _say("--- Track clean-up before the joins (--refine-tracks) ---")
        _explain("clean-up")
        for line in _start_lines(refine_start, ds.names):
            _say(line)
        _dev(f"  settings: {_settings_text(refine)}")
        facts["settings"] = settings + [
            (f"clean-up: {k}", str(v)) for k, v in _settings_items(refine)
        ]
        _say("")
    elif refine_tracks:
        _say("--- Track clean-up skipped: not every section has a microtubule graph ---\n")
    coords = ds.coords_list()

    # One pool of worker processes for the interfaces, shared by the solve and the fill. Its
    # processes start when the first interfaces are mapped.
    with cut_pool(workers) as pool:
        rep["pool"] = pool
        # --- poses: MT-based or image-only ------------------------------------- #
        t = time.perf_counter()
        t_faces = 0.0
        faces = None  # both faces of every section, for the placement and the fill
        cuts = None  # one CutResult per cut; None without microtubules
        labels = [ds.interface_label(k) for k in range(len(ds) - 1)]
        if use_mt:
            if has_vol:
                journal.begin("faces", "Reading the sections' faces", header=False)
                faces = imgwarp.read_faces(ds)
                t_faces = time.perf_counter() - t
            journal.begin("cuts", "Placing and joining the cuts", header=False)
            _say(
                "--- Placing the sections and joining their microtubules"
                + ("" if has_vol else " (no volumes: microtubule ends alone)")
                + " ---"
            )
            _explain("cuts")
            _ts = time.perf_counter()
            finished = []

            def _cut_done(k, n):
                # With several workers the cuts finish in any order: the count is of those done.
                finished.append(k)
                _clean(f"  done {labels[k].replace('->', ' → ')}  ({len(finished)}/{n})")

            result = stitch_sections(
                coords, faces, section_names=ds.names, progress=_cut_done, pool=pool
            )
            t_solve = time.perf_counter() - _ts
            poses, cuts = result.poses, result.cuts
            _say("--- Joins ---")
            for label, cut in zip(labels, cuts, strict=True):
                _dev(_cut_detail(label, cut))
                _clean(_cut_line(label, cut))
            for what, look in (
                ("not placed", [k for k, c in enumerate(cuts) if not c.placed]),
                ("placed with few sure joins", [k for k, c in enumerate(cuts) if c.few]),
            ):
                if look:
                    _say(f"  {what}: {', '.join(labels[k] for k in look)}")
            n_sure = sum(len(c.sure) for c in cuts)
            _say(f"  {n_sure} sure and {sum(len(c.possible) for c in cuts)} possible joins in all")
            facts["cuts"] = [
                {
                    "label": label.replace("->", " → "),
                    "placed": cut.placed,
                    "chained": cut.chained,
                    "few": cut.few,
                    "sure": len(cut.sure),
                    "possible": len(cut.possible),
                    "ends": list(cut.ends),
                    "rotation_deg": float(cut.pose.angle),
                }
                for label, cut in zip(labels, cuts, strict=True)
            ]
        else:
            from pandorica.stitch.image_pose import image_only_poses

            journal.begin("image-only", "Rotation and shift from the images", header=False)
            _say("!" * 71)
            _say("! WARNING: image-only stitching (no microtubule graphs).")
            _say("! The inter-section ROTATION is recovered from image content alone.")
            _say("! For symmetric / near-circular cross-sections the image carries no")
            _say("! rotational cue, so the rotation can be unreliable — VERIFY VISUALLY,")
            _say("! and prefer providing *_spatialGraph.am (MT-based) when possible.")
            _say("!" * 71)
            _say("--- Image-only coarse poses (weighted-RANSAC rigid: rotation + shift) ---")
            _explain("image-only")
            _ts = time.perf_counter()
            poses = image_only_poses(
                ds,
                metric=method if method != "mi" else "ncc",
                workers=workers,
                log=_image_log,
                on_interface=_coarse_clean,
            )
            t_solve = time.perf_counter() - _ts
            facts["cuts"] = [
                {
                    "label": label.replace("->", " → "),
                    "placed": None,
                    "chained": None,
                    "rotation_deg": image_cuts.get(label, {}).get("rot"),
                    "image_flagged": image_cuts.get(label, {}).get("flagged", False),
                }
                for label in labels
            ]
        t_stitch = time.perf_counter() - t
        _dev("")
        _dev("--- Global per-section poses (section 0 = gauge) ---")
        for name, p in zip(ds.names, poses, strict=True):
            _dev(f"  {name:>16}: {_fmt_pose(p)}")
        _dev("")
        facts["poses"] = [
            {"name": name, "angle": p.angle, "tx": p.tx, "ty": p.ty, "scale": p.scale}
            for name, p in zip(ds.names, poses, strict=True)
        ]

        # --- image-fill (MT-free regions; also the fine warp for image-only) --- #
        image_warps = None
        fill_outcomes = None
        fill_checks = None
        t_fill = 0.0
        if not image_fill:
            facts["image_fill"] = {"reason": "off (--no-image-fill)"}
        if image_fill and not has_vol:
            facts["image_fill"] = {"reason": "skipped, not every section has a volume"}
            _say("--- Image-fill skipped (no volumes) ---\n")
        if image_fill and has_vol:
            journal.begin("image-fill", "Image fill", header=False)
            t = time.perf_counter()
            fill = imgwarp.image_residual_warps(
                ds, poses, cuts, method=method, omega_max=warp_omega, faces=faces, pool=pool
            )
            image_warps = fill.warps
            fill_outcomes = [str(o) for o in fill.outcomes]
            fill_checks = [None if d is None else d.as_dict() for d in fill.details]
            facts["image_fill"] = {"outcomes": fill_outcomes}
            if fill.spread is not None:
                facts["image_fill"]["scrambled_spread"] = fill.spread.as_dict()
            t_fill = time.perf_counter() - t
            _say(f"--- Image-fill: {fill.summary()} (metric={method}) ---")
            _explain("fill" if use_mt else "fill-image-only")
            _say(f"  settings: {fill.settings.describe()}")
            for note in fill.notes():
                _say(f"  note: {note}")
            for line in fill.cut_lines(labels):
                _dev(f"  {line}")
            for k, pull, limit in fill.pulled_apart(cuts):
                journal.warn(
                    f"{labels[k]}: the image fill pulls a joined pair apart by "
                    f"{pull:.0f} Å, more than right joins are ({limit:.0f} Å): the guard refused "
                    "the fit that would hold it. Check the joins at this seam"
                )
            _say("")
        faces = None  # the export reads the volumes itself: free the faces before it
        rep["pool"] = None

    # --- export ------------------------------------------------------------ #
    journal.begin("export", "Writing the volume and the graph")
    journal.begin("export-start", "Reading the volume headers", sub=True)
    t = time.perf_counter()
    # rich Progress bar with a single live-updating line. Falls back to plain prints
    # when stdout isn't a TTY (piped logs, CI capture) so log files don't fill with
    # ANSI noise.
    import sys as _sys

    export_lines: list[str] = []

    def _export_log(line: str) -> None:
        export_lines.append(line)
        journal.export_line(line)

    def _mark(message: str) -> None:
        # The export's progress messages mark its parts, for the Time and Resources tables.
        for prefix, key, title in _EXPORT_PARTS:
            if message.startswith(prefix):
                current = journal.current_step()
                if key is None:
                    journal.end(sub=True)
                elif current is None or current.key != key:
                    journal.begin(key, title, sub=True)
                return

    def _export(progress):
        return stitch.export_stitched(
            ds,
            poses,
            out,
            downscale=downscale,
            write_volume=has_vol,
            cuts=cuts,
            image_warps=image_warps,
            use_gpu=gpu_on,
            gpu_chunk=gpu_chunk,
            warp_coarse_px=warp_coarse_px,
            refine=refine,
            refine_start=refine_start,
            progress=progress,
            log=_export_log,
            warn=journal.warn,
            seams=rep["seams"],
            interface_fill=fill_outcomes,
            interface_fill_check=fill_checks,
            share=None if sharing is None else sharing.export_hooks(),
            replay=args["replay"],
        )

    tty = _sys.stdout.isatty()
    with journal.hold_terminal() if tty else nullcontext():
        if tty:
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

                def _bar(m, fr):
                    _mark(m)
                    bar.update(task, completed=int(fr * 1000), description=m)

                written = _export(_bar)
        else:

            def _plain(m, fr):
                _mark(m)
                journal.echo(f"  export: {m} ({fr * 100:.0f}%)")

            written = _export(_plain)
    t_export = time.perf_counter() - t
    rep["record"] = view.load_record(written.get("record"))
    if "volume" in written:
        with suppress(Exception):  # the page's description of the volume only
            from pandorica.io.volume import open_volume_file

            v = open_volume_file(written["volume"])
            facts["volume"] = {"shape": tuple(int(n) for n in v.shape), "px": v.pixel_size}

    if not dev and refine is not None:
        # The terminal gets the track clean-up's end lines (the file has them already, in the
        # export's lines): from the export's first "refine end:" line on.
        start = next(
            (i for i, line in enumerate(export_lines) if line.startswith("refine end:")), None
        )
        journal.echo("")
        journal.echo("--- Track clean-up after the joins (--refine-tracks) ---")
        for line in export_lines[start:] if start is not None else []:
            if line.strip():
                journal.echo(f"  {line}")
    journal.end()

    written["log"] = journal.path
    written["page"] = join(out, PAGE_NAME)
    rep["written"] = written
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
        _dev(f"    faces       : {t_faces:7.1f} s")
        _dev(f"    cuts        : {t_solve:7.1f} s")
    else:
        _dev(f"    image-pose  : {t_solve:7.1f} s")
    _dev(f"  image-fill    : {t_fill:7.1f} s")
    _dev(f"  export/warp   : {t_export:7.1f} s")
    _dev(f"  TOTAL         : {total:7.1f} s")
    _clean(f"  total time: {int(total // 60)}m {int(total % 60):02d}s")

    monitor.stop()
    try:
        for line in _resource_lines(journal, monitor, rep):
            _dev(line)
    except Exception as e:  # noqa: BLE001 - the report never stops a run
        journal.warn(f"the resources could not be listed: {type(e).__name__}: {e}")
    journal.finish()
    journal.refresh()  # the last page; an error in it is a warning, not a failed run
    if sharing is not None:  # the --- Case bundle --- block, the last lines of the log
        sharing.log_block(written)
    journal.close()
    if sharing is not None:  # the run's own files copied, the bundle finished
        sharing.finish(written)
    with open(journal.path, encoding="utf-8") as f:
        written["report"] = f.read()
    written["seconds"] = total
    # The page's verdict, for the command's Result panel; not a file, so set after the
    # Outputs block and the bundle.
    with suppress(Exception):  # the report never stops a run
        written["verdict"] = view.verdict(journal, rep["record"])
    return written
