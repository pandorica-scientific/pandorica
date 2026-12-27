# The run report and the run log — design

Robert asked on 2026-12-13 for the last part of the release (shipped as 1.14.1; 1.14.0 is not
released): "loging stored for the user every time, can we make it prittier and easeir to read,
is this logging understandable or we can improve it, does the log store all important infos?
and should we also improve debbugin loggs". He approved the HTML mockup
(`scratch-workspace/report-mockup/stitch_report.html`, built from a test stack), its seam pictures,
the bar plot of microtubules per section and the resource chart, and said: "add psutil".

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

Today a run writes one file, `stitch_log.txt`, at its very end:

- It is hard to read: dense developer rows (`coarse= rel= along= depth_slope= rounds= warp_ok=`),
  mixed indents and prefixes, no verdict at the top. On one test stack some cuts say
  `NEEDS REVIEW (sign)` while every cut joined well; on the checked stack it says
  `overall accepted: False` with the plain reason only on the terminal.
- It loses facts. `run_stitch` overwrites the export's own `stitch_log.txt` and copies back only
  the lines from `refine end:` on (`_end_lines`, `stitch/cli.py`), so these never reach the user:
  the warning "the warp inverse did not converge … the volume may sit off the microtubules"
  (`stitch.py`), the canvas size and offset, the GPU chunk, the per-section `warped ->` lines and
  `merged graph: N pts / M filaments`.
- A run that fails writes nothing: `run_stitch` has no `try`/`finally`, so an old
  `stitch_log.txt` from an earlier run stays and looks current.
- A graph that fails to parse is caught into `load_errors` (`dataset.py`) and reported only when
  no section loads at all. Otherwise the section silently has no microtubules, the run switches
  to image-only, and its warning block wrongly says the stack has no graphs.
- The Settings block, titled "full kwargs for reproduction", lacks `allow_scale` and
  `lambda_scale`, the command line, and the versions and machine the run used.
- Missing: joins per cut, the image fill's outcome per cut (not even in the record), which joins
  across a missing section were flagged, how much memory, processor, disk and graphics card the
  run used.

## Goals

1. Every run that gets as far as making its output folder leaves two files that describe it,
   whether it finishes, fails, is stopped with Ctrl-C or by the system:
   - `stitch_report.html`: a self-contained page to read (works offline, no links that
     download, light and dark), built from a template;
   - `stitch_log.txt`: the full text log, written line by line as the run goes, each line with
     the time since the start. This is the debug log.
2. The page shows as much as possible as pictures, as in the approved mockup: a verdict, the
   microtubules per section, a seam panel per cut, the run's time and resources.
3. The log keeps every line the run and the export produce, including the export's warnings.
4. Reproduction: every `run_stitch` argument, the command line, versions, machine.
5. Resource tracking costs under 0.1 % of one processor core (measured: one memory and CPU read
   of one process takes about 2 µs; one disk-counter read 0.9 µs). The seam pictures cost under
   1 % of the export's time.
6. Outputs other than the log, the report and the record's new keys stay byte-identical to
   `output_1.14.0` on the test stacks (volume SHA-256, graph, removed graph); the record differs
   only by its new keys.

## Non-goals

- No change of any stitching method, setting or result.
- No change of the terminal's default view beyond: export warnings shown after the export,
  a load error shown as a warning, the report's path in the final panel.
- Not covered: a run killed hard (SIGKILL, out of memory, a crash in compiled code, power loss).
  The text log then still holds every line up to that moment; the page shows the last step it
  saw as running.
- How busy the graphics card was: not readable on a Mac without administrator rights.
- Sending the report anywhere; a report for `pandorica score`.

## Anti-goals

- The report or the resource tracking breaking or slowing a run. A failure to build the page is
  a warning in the log; the run's outputs and exit status do not depend on it.
- A page that says more than the run knows: every sentence on it comes from a number the run
  measured or recorded.
- Hiding a failure: an error is re-raised after it is written down, so the exit status still
  shows it.

## Approaches considered

1. **HTML report plus a text log, both written during the run (chosen).** The page for reading,
   the log for debugging and for a run killed hard.
2. HTML only. Rejected: a page is rebuilt whole, so a run killed between two rebuilds loses the
   last lines; a text log appended line by line does not.
3. Text only, made prettier. Rejected by Robert ("what about not .txt but an html").

Template engine: **Jinja2 with autoescaping** (my call). It is already installed with torch
(a torch requirement), so declaring it adds nothing to an install; autoescaping keeps a file
name with `<` or `&` from breaking the page. The other option, a `{{NAME}}` string replace with
Python-built HTML fragments (the mockup), needs no package but puts loops and escaping in Python.

Resources: **psutil** (Robert's choice), a new required dependency. Disk bytes come from the
operating system's own per-process counters: on macOS `proc_pid_rusage` (measured on this Mac:
it counted 240 MB read and 200 MB written exactly, reads a child process's counters, costs
0.9 µs, needs no administrator rights), on Linux and Windows psutil's `io_counters`. So
pandorica's readers need no hooks and the worker processes count too. (A first draft counted
bytes in pandorica's readers; the review found it missed TIFF, ASCII and graph reads and the
decimated reads, so it was dropped.)

## Design

### Package

`pandorica/stitch/report/`:

| Module | Holds |
| --- | --- |
| `journal.py` | `RunJournal`: the text log, terminal routing, steps, facts, failure |
| `resources.py` | `ResourceMonitor`: the sampling thread, per-step numbers |
| `seams.py` | `SeamKeeper`: face pictures, warp arrows, ends at each cut, counts per section |
| `view.py` | turns the run's facts into the page's content (verdict rules, rows, numbers) |
| `render.py` | renders `template.html` with Jinja2, writes the page atomically |
| `template.html` | the page: HTML, CSS and the two scripts (seams, resource chart) |

`CutPool.worker_pids()` lists the pool's worker processes from its own process table (empty for
the serial pool, and after shutdown).

### The text log (`RunJournal`)

- Created at the start of `run_stitch`. When the output folder already exists the journal opens
  at once; otherwise lines (the banner, settings, the load) are held until `run_stitch` makes the
  folder after the load. On opening, an earlier run's `stitch_log.txt` and `stitch_report.html`
  are renamed `stitch_log.previous.txt` and `stitch_report.previous.html`; they are deleted when
  this run finishes. A run that fails therefore never overwrites the description of an earlier
  run whose files are still in the folder.
- Written in UTF-8, every line flushed as it comes. A message with line breaks is split into
  lines. Every line after the banner starts with the time since the start, `[0:01:12.4] `. A
  helper `strip_time(line)` gives the line without it (tests, scripts).
- Routing, as today: `say` (file and terminal), `detail` (file; terminal with `--dev`), `clean`
  (terminal only), plus `warn` (file and terminal, and listed for the page's verdict). While the
  export's progress bar is live, terminal lines are held and printed when it closes.
- Steps: `step(key, title)` (a context manager) and `begin(key, title)` / `end()` for steps
  marked from a callback. A step writes `--- title ---`, records its start and end, asks the
  resource monitor for a sample at both, and rebuilds the page when it ends.
- The export gets `log=journal.export_line` (written to the file indented under
  `--- Export ---`, terminal only with `--dev`) and `warn=journal.warn`, so all its lines land in
  the file in the order they happen. After the export the clean-up lines are echoed to the
  terminal (terminal only, so the file has them once). The export's progress messages mark its
  sub-steps: "merging microtubules", "warping <section>" (one step for all sections), "writing
  volume", "writing the graph".
- New lines in the file (terminal only with `--dev`, so the default view keeps its look): joined
  pairs per cut in the Joints section (from the join decision); the worker processes used ("8
  worker processes" or "in this process"); `--method mi`: "the rotation and shift step uses ncc;
  mi is used by the image fill". Warnings (file and terminal): a stack where only some sections
  have a volume: "no volume is written and the image fill is skipped: sec03, sec05 have no
  volume" (in place of "no volumes"); a graph that failed to parse, naming the file and the
  error (`Dataset.load_errors`, kept when other sections loaded); the image-only warning block
  then says "not every section has a readable microtubule graph".
- Settings: every `run_stitch` argument, read from its signature (so a new argument cannot be
  missed), and the clean-up settings when the clean-up runs. Environment: the process's command
  line, pandorica, Python, numpy, torch, OpenCV, psutil versions, platform, processor cores,
  memory, the device and graphics card name, and the thread variables (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) when set.
- End: `--- Resources ---` with peak memory, average cores, processor time, graphics memory,
  bytes read and written, free space left on the output drive, and the report's own cost (time
  spent in the seam keeper, processor time of the sampling thread).
- Failure: any exception, Ctrl-C or SIGTERM is caught at the top of `run_stitch`, written
  (`--- Stopped ---`, the step it stopped in, the error and its notes, the traceback), the page
  is rebuilt as "did not finish", the resource monitor stopped, and the exception re-raised.
  Nothing in this path may raise in place of the original error: the monitor's `stop()`, the
  page build and the folder listing each catch their own errors.
- SIGTERM: while `run_stitch` runs in the main thread and the SIGTERM handler is the default
  one (so a host program's own handler is never replaced), a handler forwards SIGTERM to the cut
  pool's workers (so a running cut does not hold the run up) and raises `RunTerminated` (a
  `BaseException`). A second SIGTERM while the failure is being written is ignored. The old
  handler is put back afterwards. The CLI shows "stopped by the system" and exits with 143.

### The export (`export_stitched`)

- New keyword arguments `log: Callable[[str], None] | None = None`,
  `warn: Callable[[str], None] | None = None`, `seams: SeamKeeper | None = None`,
  `interface_fill: Sequence[str] | None = None`.
- With `log` given, its lines go to `log` as they happen and the export writes no
  `stitch_log.txt` of its own (the caller owns it). Without `log`, it writes its own file as
  today (UTF-8), so a script or test calling `export_stitched` alone is unchanged. `warn` gets
  the inverse warning (and is `log` when not given).
- The track clean-up's end lines get a header line `--- Track clean-up after the joins ---` in
  the export's own lines. `_end_lines` and its read-back of the file are removed.
- `seams`: every call into it is guarded. An exception switches the keeper off and sends one
  warning ("the seam pictures were left out: <error>"); the volume, the graph and the record are
  written as without it. Its hooks:
  - `begin(shape_zyx, block_starts, dtype)` when a volume is written;
  - `write(buf)` as one more tap of `CopyingWriter`, which takes any number of taps (today the
    density step's `KeptCrops`), with a read-only view of each buffer;
  - `keep_field(k, field, x_step, y_step)` from `_face_field`;
  - `keep_joins(points, section, cut_z_A)`: the merged rows after the chains are turned and
    single points dropped, before the end clean-up (so the joined ends are as the warp left
    them, not yet smoothed);
  - `keep_graph(points, section, piece, traced, removed_sections)` after the graph is final:
    `piece` is each row's piece (`PieceId` when the clean-up ran, else the section graph's own
    id), `traced` marks traced rows, `removed_sections` the section of each track the clean-up
    removed.
  - Cut planes `cut_z_A[k]`: with a volume, half a slice below section k+1's first slice in the
    stitched frame; without, midway between section k's highest and section k+1's lowest
    stitched Z.
- The record gets `interfaces[i]["image_fill"]`: the image fill's outcome for that cut
  (`FillOutcome` text, for example `"filled"`, `"refused by the guard"`), when the image fill
  ran.

### The seam keeper (`SeamKeeper`)

- Made empty by `run_stitch` (`SeamKeeper(names)`), so a page can be built at any time.
- Faces: for each cut k, the mean of the 9 outermost slices of each side (top of section k,
  bottom of section k+1), each slice shrunk (OpenCV `INTER_AREA`, in float32 whatever the
  volume's type) so the longer side is at most 1000 px, normalised to the 1st–99th percentile
  of the face's covered pixels, encoded as JPEG (quality 82). Covered: non-zero in all its
  slices.
- Arrows: each cut's warp field thinned to about 18 nodes across, only inside the covered area,
  drawn scaled (the longest about one node spacing, at most two), true length in the tooltip.
- Joined pairs (from `keep_joins`): consecutive rows of one filament whose sections go k → k+1.
  Distance at the cut: each piece is extended straight along the direction from its point about
  300 Å back to its end, to the cut plane; the extension is used when it runs forward, is at
  most 1000 Å, and the direction's Z part is at least a tenth of its length; otherwise the end
  point itself. The distance is the in-plane distance between the two. (The mockup measured end
  point to end point on the final, smoothed graph; this measure is the gap the warp left at the
  cut.)
- Free ends (from `keep_graph`): the first and last traced rows of each final filament within
  600 Å of the cut plane, in section k or k+1.
- Counts per section (from `keep_graph`, traced rows only): each (section, piece) is "joined to
  a neighbouring section" when its filament has traced rows in section k−1 or k+1, else "joined
  only across a skipped section" when in k−2 or k+2, else "not joined"; "removed by the
  clean-up" from `removed_sections`. Graph numbers: filaments, points, filaments with traced
  rows in at least two sections, filaments through every section.
- Without a written volume: no faces, no arrows; the panel shows the ends on a plain background
  sized from the graph. Image-only runs: faces and arrows, no ends.

### The resource monitor (`ResourceMonitor`)

- A daemon thread samples every 0.25 s, and the journal asks for a sample at every step
  boundary (`sample_now()`), so per-step numbers do not depend on the sampling interval. A
  sample: memory in use and processor time of the main process and of the pool's workers
  (`CutPool.worker_pids()`), graphics memory (CUDA: `torch.cuda.memory_allocated`, with the step
  peak from `max_memory_allocated`; MPS: `torch.mps.driver_allocated_memory`; only when the run
  uses that device and torch is imported), and bytes read and written (the system's
  per-process counters, summed over the processes; a worker that exits keeps its last values).
- Memory in use: the physical footprint on macOS (what Activity Monitor shows), the resident
  size elsewhere; summed over the processes, which counts shared libraries once per process.
  The page says "all pandorica processes together".
- Past 3,000 samples every other one is dropped and the interval doubled.
- The sampling loop catches every error (a sample it cannot take is skipped); `stop()` never
  raises (free space is left out when the folder does not exist).
- `summary()` and `per_step(steps)`: peak memory and when, cores busy on average and processor
  time, graphics memory peak, bytes read and written per step and in all, free space on the
  output drive, the thread's own processor time.

### The page

The approved mockup, rewritten as a template where every number and sentence comes from data:

- Header: stack name, pandorica version, date, run time; "page last updated at <time>"; while
  running "Running: <step>, started at <time>" and a 15 s refresh; after a failure a red block
  "Did not finish: stopped during <step>" with the error, the traceback folded below.
- Verdict: "All N cuts joined." (or "K of N cuts joined.", or for image-only "N cuts aligned
  from the images."), one line "X things to check. Y more the run checked itself.", then two
  lists:
  - To check: a cut not joined; a rotation the image step flagged that the microtubules did not
    confirm (the cut not chained, or image-only); joins across a missing section with no
    microtubule in the image (a table: join, skipped section, match); a crossing-guard refusal;
    the warp inverse warning; a graph that failed to load; every other `warn` line.
  - Checked by the run: rotations flagged by the image step and confirmed by the microtubules
    (with the match range); rotation rescues and scale gates; joins across a missing section
    drawn in the image; the image fill outcome per cut.
- Microtubules per section: the keeper's counts as horizontal stacked bars, totals at the end,
  each cut's status between bars, "Show the numbers" table; the two end sections carry the note
  "an end of the stack: microtubules leaving through its outer face cannot be joined".
- Cuts table: joins from the record (the joins in the graph), ends matched, rotation, warp,
  image fill, crossing guard.
- Seams: the mockup's controls (three colour schemes, both or one face, flick, joined ends,
  free ends, warp arrows) and a histogram of the joined pairs' distances at the cut.
- The stitched graph: the keeper's graph numbers and the clean-up's counts (start and end
  reports, as the log lists them).
- Files written (the folder with a copy button, no links; after a failure only files written
  since the run started, and a note when the folder holds an earlier run's files), Time (the
  steps; the longest step named in the lead), Resources (summary, chart, per-step table),
  Details (settings, environment, the image step's lines, poses, the full log), citation.
- Rebuilt after each step, at the end, and on failure; written to a temporary file and renamed,
  so a browser never sees half a page. JSON for the scripts through Jinja2's `tojson`.
- `run_stitch` returns the page's path as `written["page"]`; `written["report"]` keeps the log
  text, so callers are unchanged.

## Validation

- Unit tests for each module, including the failure paths (an error in a step, Ctrl-C, SIGTERM
  in a subprocess) and the page in each state (running, finished, failed; image-only; graphs
  only; one section).
- The test stacks with `--refine-tracks`, into scratch folders on the data drive: volume SHA-256,
  graph and removed graph byte-identical to `output_1.14.0`; record identical apart from
  `interfaces[i].image_fill`; run time within the 1.14.0 range; each report looked at in a browser.
- Validation runs use the code before the version bump: the volume and graph headers carry the
  version, so a bump breaks byte identity. The record is compared without `pandorica_version`.
- Runs stopped with SIGTERM during the image fill (worker processes busy) and during the export:
  the log ends with `--- Stopped ---` naming the step, the page says where it stopped, the exit
  status is 143, within a few seconds of the signal.
- The report's own cost from the log's Resources block (seam keeper time, sampling thread's
  processor time), not from the run time alone.
- A wheel built with `uv build` contains `template.html`.

## Left to the builder

- Wording of the page's sentences, within the rules above.
- How `view.py` splits its functions; the page's CSS beyond the mockup.
- Which taps and hooks share code with the density step's `KeptCrops`.
