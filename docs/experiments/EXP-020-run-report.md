# EXP-020 — The run report: what it costs and what it changes (1.14.1)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-13
- **Status:** done. Built into pandorica 1.14.1. Every run writes `stitch_report.html` and writes
  `stitch_log.txt` as it goes; a failed or stopped run leaves both. On the test stacks every
  output is byte-identical to a run without the report.
- **Data kind:** real: the test stacks, with images at full resolution, `stitch --refine-tracks`
  with defaults.
- **Code:** `release/1.14.0` working tree on `b40078e`, run from frozen copies of the code (one
  with the report, one with the committed code). Design:
  `docs/superpowers/specs/2026-12-13-run-report-design.md`. Machine: Apple M1 Pro, 10 cores, 32 GB,
  MPS; output on an external USB drive (a spinning disk). Scripts (local, not in git):
  `scratch-workspace/run-report/`.

## Question

The maintainer asked for a clearer, complete record of every run: a page to read, a log written as
the run goes, the resources used, and a record of a run that fails. Does keeping it change any
output, and what does it cost in time?

## Setup

- **Outputs:** each stack stitched with the report and compared with the 1.14.0 output: the volume
  by SHA-256, the graph and the removed graph byte for byte, the record as JSON after taking out
  `interfaces[i].image_fill` (new). Twice: run 1 with the first build of the seam keeper, run 2
  after it was made faster (below).
- **Cost the report counts itself** (the log's `Resources` block): the seam keeper's hooks, the
  page builds, and the processor time of the resource sampling thread.
- **Time, A against B:** the committed code (A) and the code with the report (B) on the same
  stack, alternating A B A B, each output folder deleted before the next run, nothing else on the
  drive.
- **Stopping:** `kill -TERM` sent to a run during the image fill and during the export.
- **Pages:** looked at in a browser, light and dark, on all the test stacks.

## Result

**Outputs.** Run 1, run 2 and run 3 (the final code, after the review fixes): on every test stack
the volume (SHA-256), the graph and the removed graph are the same, byte for byte, as in 1.14.0,
and the record is the same apart from the new `image_fill`. No `*.partial` or `*.previous.*` file
was left. The new `image_fill` entries differ from stack to stack: at some cuts the fill was
made, at others the guard refused it or there were too few matches.

**The report's own cost** (from each log's `Resources` block). Run 1 missed the plan's limit for
the seam pictures (1 % of the export): they took 2.6–3.9 %. Almost all of it was shrinking each
face slice, converted to 32-bit floats and shrunk by a fraction. Shrinking by whole blocks in the
volume's own type, OpenCV's fast path, is about 15 times faster; each face picture is now made
once, not at every page build. Run 3: 0.2–0.5 % of the export. The page builds (6 of them) take
under 1 s in all, and the sampling thread uses about 0.1 % of the run's time in processor time,
on its own thread.

**Time, A against B** (alternating, each output deleted before the next run): no measurable
difference. The drive's own spread between runs is larger than any difference. One first run of
the largest stack is left out: the volumes of the other stacks were being hashed on the same
drive during its first steps.

**Stopping** (`kill -TERM` to the main process):

| When | Exit code | Stopped after | Worker processes left | Files left |
| --- | --- | --- | --- | --- |
| image fill, 1 s in | 143 | a few seconds | none | log and page |
| export, while warping | 143 | some seconds later | none | log and page |

Each log ends with `--- Stopped ---`, `stopped by the system, during: <step>` (the export also
names its part, "Warping the sections and writing the volume"), the error and the traceback; each
page says "Stopped by the system: stopped during …". The delay in the export is the graphics card
finishing the block it was warping: the signal is handled between Python steps.

**Pages.** All pages open with no script error, in light and dark.

**Review.** A fresh reviewer found no critical problem and five important ones, all fixed with a
test that failed first:
- a host program's own SIGTERM handler turned the run's error into a `RuntimeError`;
- the running page never named its step;
- section names reached the page's HTML unescaped in the seam script;
- two failed reruns lost the log of the last finished run;
- the page was readable by its owner only.

Six findings graded minor were raised and fixed too:
- a second SIGTERM could cut the failure record short;
- the face sums were 64-bit;
- some keeper work ran outside its guard;
- a failure after the last step was placed "before the first step";
- the Environment and Resources blocks were unguarded on a finished run;
- the chart's time labels overlapped on long runs.

Run 3 is the code after these fixes.

## Decisions

- The report is on for every run; there is no switch, since it costs under a second and changes
  no output.
- Disk counts come from the operating system's counters for the run's processes, not from
  psutil's disk-wide counters, so other programs' reads are not counted and no administrator
  rights are needed (macOS: `proc_pid_rusage`, through ctypes).
- Memory is the footprint on macOS (as Activity Monitor shows it), resident memory elsewhere.
- Every hook into the export is guarded: an error in the report switches it off with one warning,
  and the outputs are written as without it.
- Deferred minors (in the ledger of the session): samples can be stored slightly out of time
  order; a keeper failure also drops the per-section bars but warns only about the pictures; an
  image-only run with some graphs shows free-end circles; two tiny scale and counting
  differences.

## Open

- The maintainer has not yet seen the final pages on his own runs.
- Windows: SIGTERM is never sent there, and a log locked by another program would stop the rename
  to `*.previous.*`; not tested.
- The face sums are kept until the run ends: about 9 MB per cut at the 1,000-pixel cap.
