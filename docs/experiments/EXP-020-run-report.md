# EXP-020 — The run report: what it costs and what it changes (1.14.1)

- **Date:** 2026-12-13
- **Status:** done. Built into pandorica 1.14.1. Every run writes `stitch_report.html` and writes
  `stitch_log.txt` as it goes; a failed or stopped run leaves both. On the four test stacks every
  output is byte-identical to a run without the report.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images at full resolution, `stitch --refine-tracks` with defaults.
- **Code:** `release/1.14.0` working tree on `b40078e`, run from frozen copies of the code
  (`scratch-workspace/run-report/code`, and `code_head` for the committed code). Design:
  `docs/superpowers/specs/2026-12-13-run-report-design.md`; plan:
  `docs/superpowers/plans/2026-12-13-run-report.md`. Machine: Apple M1 Pro, 10 cores, 32 GB, MPS;
  output on an external USB drive (a spinning disk). Scripts (local, not in git):
  `scratch-workspace/run-report/` (`run_all.sh`, `compare.py`, `ab.sh`).

## Question

Robert asked for a clearer, complete record of every run: a page to read, a log written as the
run goes, the resources used, and a record of a run that fails. Does keeping it change any output,
and what does it cost in time?

## Setup

- **Outputs:** each stack stitched with the report and compared with `output_1.14.0`: the volume
  by SHA-256, the graph and the removed graph byte for byte, the record as JSON after taking out
  `interfaces[i].image_fill` (new). Twice: run 1 with the first build of the seam keeper, run 2
  after it was made faster (below).
- **Cost the report counts itself** (the log's `Resources` block): the seam keeper's hooks, the
  page builds, and the processor time of the resource sampling thread.
- **Time, A against B:** the committed code (A) and the code with the report (B) on the same
  stack, alternating A B A B, each output folder deleted before the next run, nothing else on the
  drive.
- **Stopping:** `kill -TERM` sent to a FemalePN run during the image fill and during the export.
- **Pages:** looked at in a browser, light and dark, on all four stacks.

## Result

**Outputs.** Run 1, run 2 and run 3 (the final code, after the review fixes): on all four stacks
the volume (SHA-256), the graph and the removed graph are the same, byte for byte, as
`output_1.14.0`, and the record is the same apart from the new `image_fill`. No `*.partial` or
`*.previous.*` file was left.

| Stack | `image_fill` per cut |
| --- | --- |
| curated | filled, refused by the guard, filled, filled |
| MaleMeiosis | refused by the guard, filled, refused by the guard, too few matches |
| FemalePN | refused by the guard, filled, refused by the guard, with disagreeing matches |
| Monopoles | filled at 1 of 10 cuts, refused by the guard at 9 |

**The report's own cost** (from each log's `Resources` block):

| Stack | Export (s) | Seam pictures, run 1 (s) | Seam pictures, run 3 (s) | Page builds, run 3 (s) | Sampling, processor time (s) |
| --- | --- | --- | --- | --- | --- |
| curated | 43.1 | 1.5 | 0.2 | 0.3 (6 builds) | 0.06 |
| MaleMeiosis | 55.6 | 2.1 | 0.2 | 0.3 (6 builds) | 0.07 |
| FemalePN | 188.8 | 4.5 | 0.3 | 0.3 (6 builds) | 0.24 |
| Monopoles | 341.3 | 11.1 | 0.9 | 0.7 (6 builds) | 0.77 |

Run 1 missed the plan's limit for the seam pictures (1 % of the export): 2.6–3.9 %. Almost all of
it was shrinking each face slice, converted to 32-bit floats and shrunk by a fraction (56 ms a
slice at 4,821 × 4,670). Shrinking by whole blocks in the volume's own type, OpenCV's fast path,
takes 3.6 ms; each face picture is now made once, not at every page build. Run 3: 0.2–0.5 % of
the export. The sampling thread uses about 0.1 % of the run's time in processor time, on its own
thread.

**Time, A against B** (MaleMeiosis and FemalePN, alternating, each output deleted before the next
run):

| Stack | Committed code (s) | With the report (s) |
| --- | --- | --- |
| MaleMeiosis | 73.9, 62.7 | 56.6, 64.3 |
| FemalePN | 225.7, 228.1 | 227.9, 226.1 |

No measurable difference. The drive's own spread is larger: FemalePN took 222–244 s in the
other runs of this experiment and 213 s in EXP-019. Run 1's Monopoles time (735 s) is left out:
the volumes of the other stacks were being hashed on the same drive during its first steps.

**Stopping** (FemalePN, `kill -TERM` to the main process):

| When | Exit code | Stopped after | Worker processes left | Files left |
| --- | --- | --- | --- | --- |
| image fill, 1 s in | 143 | 2.2 s | none (5 before) | log and page |
| export, 25 s in (warping) | 143 | 9.1 s | none (1 before) | log and page |

Each log ends with `--- Stopped ---`, `stopped by the system, during: <step>` (the export also
names its part, "Warping the sections and writing the volume"), the error and the traceback; each
page says "Stopped by the system: stopped during …". The 9 s in the export is the graphics card
finishing the block it was warping: the signal is handled between Python steps.

**Pages.** All four pages open with no script error, in light and dark. The largest is 8.1 MB
(Monopoles, 20 face pictures).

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

- Robert has not yet seen the final pages on his own runs.
- Windows: SIGTERM is never sent there, and a log locked by another program would stop the rename
  to `*.previous.*`; not tested.
- The face sums are kept until the run ends: about 9 MB per cut at the 1,000-pixel cap (about
  90 MB on Monopoles).
