# EXP-021 — Sharing a case: what a bundle holds, what it costs, and whether it reproduces the run (1.15.0)

- **Date:** 2026-12-14
- **Status:** done. Built into pandorica 1.15.0. `pandorica stitch --share` writes a case bundle;
  `pandorica replay`, `bench` and `truth` work on bundles; the seam inspector opens one. On the
  four test stacks every output is byte-identical with and without sharing, and every bundle
  replays to the same graphs and record.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images at full resolution, `stitch --refine-tracks` with defaults.
- **Code:** `release/1.14.0` working tree on `655e055`, run from a frozen copy of the final code
  (`scratch-workspace/share-validation/code`, version 1.15.0). Design:
  `docs/superpowers/specs/2026-12-14-share-case-bundle-design.md`; plan:
  `docs/superpowers/plans/2026-12-14-share-case-bundle.md`. Machine: Apple M1 Pro, 10 cores,
  32 GB, MPS; output on an external USB drive (a spinning disk). Scripts (local, not in git):
  `scratch-workspace/share-validation/` (`run_all.sh`, `compare.py`, `shared_run.py`,
  `builder_check.py`, `inspector_check.py`, `make_marks.py`, `crop_profile.py`, `ab.sh`).

## Question

Robert asked for a way for users to send a case that went wrong without sending gigabytes of
volumes, with enough of the images to rebuild the warp and the joins between sections. Does
recording the run change any output? Does the bundle hold enough to rerun the stitch and to
inspect the seams? How large is it, and what does it cost in time and memory?

## Setup

- **Runs.** Each stack three times with the final code: plain (the command line, as 1.14.0 was
  run), shared (`run_stitch(..., share=True)` with a recorded consent; the upload form and contact
  set to test values for the run only), and a replay of the shared run's bundle
  (`pandorica replay`). Run 1 used the code before the final review's fixes; run 2 the final code.
  Peak memory from `/usr/bin/time -l`.
- **Outputs.** Plain against `output_1.14.0`: volume by SHA-256, graph and removed graph byte for
  byte, record as JSON without `interfaces[i].image_fill` (new in 1.14.1) and
  `pandorica_version`; the header line `# pandorica v1.15.0` read as `v1.14.0` (the only place the
  version is written). Shared against plain: the same four files, all bytes. Replay: its own
  verdict (`replay_check.txt`).
- **The builder.** Boxes of the inspector's crop size (±1000 Å across, ±500 Å deep) around 30
  ends of the stitched graph, rendered from the bundle (lenient), every covered voxel compared
  with the stitched volume of the same run: once against the shared run (warped on the graphics
  processor) and once against a shared run with `--no-use-gpu`.
- **The inspector, without a window.** napari_general's own end list (unconnected ends within
  1000 Å of a seam), crop box and bundle volume; how much of each crop the bundle holds, and the
  time per crop.
- **Truth from marks.** A marks file written with napari_general's own API on the FemalePN
  bundle (synthetic marks: connect to the inspector's best candidate, real end where there is
  none, a few unsure), then `pandorica truth`.
- **The bench.** `pandorica bench` on a folder holding the four bundles and the curated truth.
- **Linux.** The builder and replay tests in a Linux container (Python 3.12, numpy with
  OpenBLAS, installed as CI does).
- **Time, A against B:** FemalePN plain and shared alternating, twice, and Monopoles once each,
  each output deleted before its run, nothing else running.

## Result

**Outputs.** In run 1 and run 2, on all four stacks:
- plain against `output_1.14.0`: volume, graph, removed graph and record the same;
- shared against plain: volume, graph, removed graph and record the same, byte for byte;
- replay: "same as the bundle" (graphs and record byte for byte);
- no `*.partial` file left.

**Bundles** (run 2; MB by kind as the manifest counts them):

| Stack | Size | read | quarter | full | density | geometry | inputs | run | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| curated | 1.42 GB | 47 | 28 | 1,312 | 14 | 6 | 1 | 5 | none |
| MaleMeiosis | 1.42 GB | 47 | 25 | 1,310 | 15 | 9 | 11 | 4 | none |
| FemalePN | 1.94 GB | 189 | 115 | 1,580 | 21 | 23 | 1 | 3 | none |
| Monopoles | 7.71 GB | 466 | 215 | 6,884 | 21 | 52 | 36 | 24 | 12 drops |

Most of a bundle is `full`: the boxes around microtubule ends. Monopoles reached the 8 GB budget.
The planner left out the every-end boxes of all 11 sections, then the seam-end boxes of the last
cut (sec01 to sec02; this stack's order runs sec05 to sec13, then sec01 and sec02), with a note
for each. 22,759 seam-end boxes stayed. This is the order the design sets.

**Time and memory** (run 2; other work shared the machine, so the wall times are a rough guide —
see A against B below):

| Stack | Plain (s) | Shared (s) | Bundle work in the log (s) | Replay (s) | Peak memory plain / shared / replay (GB) |
| --- | --- | --- | --- | --- | --- |
| curated | 69 | 87 | 37.1 | 24 | 1.27 / 1.63 / 0.53 |
| MaleMeiosis | 85 | 104 | 44.0 | 23 | 1.26 / 1.49 / 0.55 |
| FemalePN | 265 | 298 | 80.2 | 52 | 1.97 / 2.66 / 1.18 |
| Monopoles | 640 | 830 | 312.3 | 337 | 1.83 / 2.88 / 1.58 |

A replay needs no volume and takes a fifth to a third of the plain run's time on three stacks
and about half on Monopoles, which reads its 7.7 GB bundle from the same spinning disk.

**Time, A against B** (nothing else running, each output deleted before its run; TOTAL from
the log):

| Stack | Plain (s) | Shared (s) | Extra | Bundle work in the log (s) |
| --- | --- | --- | --- | --- |
| FemalePN, round 1 | 250.4 | 284.2 | 33.8 s (13 %) | 79.5 |
| FemalePN, round 2 | 257.0 | 294.7 | 37.7 s (15 %) | 80.1 |
| Monopoles | 667.5 | 845.9 | 178.4 s (27 %) | 320.9 |

A shared run takes 36 s (14 %) longer on FemalePN and 178 s (27 %) on Monopoles. The log's bundle
time adds up the time spent in each sharing step; it is longer than the difference between the
runs, so part of it overlaps the run's own work (how much was not measured). The two
FemalePN rounds differ by 7–10 s between themselves, as in EXP-020 (the drive spreads FemalePN over
213–244 s).

**The builder.**

| Stitched volume written on | Boxes | Covered voxels | Differ | Largest difference | Render per box (median) |
| --- | --- | --- | --- | --- | --- |
| graphics processor (MPS) | 30 | 8,759,700 | 49.97 % | 1 grey level | 0.71 s |
| processor (`--no-use-gpu`) | 30 | 8,759,700 | 0 | 0 | 0.52 s |

The builder computes on the processor, so it reproduces a volume warped on the processor bit for
bit, and one warped on the graphics processor to one grey level. In the Linux container with
OpenBLAS the builder and replay tests passed (44 passed; the one test that compares coordinates
bit for bit runs only with Accelerate, by design).

**The inspector.** On the curated bundle all 30 sampled crops were held whole (2,200 ends listed
at 4 seams). On Monopoles 55 of 60 were held whole; every gap was at the cut whose seam-end boxes
the budget left out (held 82 % at the median there, none at worst). Opening a bundle takes 1–2 s.
A crop of Monopoles took 5.2 s with the disk idle: 90 % of it inverting the warp slice by slice
(about 37 ms a slice), 6 % reading the bundle. Each crop worked out the same slices again: the
builder kept only every 16th slice. It now keeps every slice it computes, up to 256 MiB a
section (always every 16th), and leaves out first the slices the current box does not need.
Eight crops in the inspector's order then took 16.1 s instead of 41.8 s (377 slices worked out
instead of 1,008): the first crop in a section still about 5 s, the next ones under 1 s. 400
random boxes in random order, at three budgets, still matched the export bit for bit. The cost is
memory: up to 256 MiB for each section the inspector has shown.

**Truth from marks** (FemalePN, 382 ends listed): 13 connect marks gave 13 joins, 20 real-end
marks 20 unmatched ends, 5 unsure went under review; no mark was skipped, so every end mapped to
its section, piece and end. 1.3 s.

**The bench** (`pandorica bench` on the four bundles, the code that made them): 7 min 14 s. Every
cut has the same joins before and now (on Monopoles, 1,027 to 1,094 a cut), and the curated stack
scores recall 0.985, precision 0.900, F1 0.940 against the reviewed truth, as in EXP-017. On the
data drive (exFAT) macOS writes a hidden `._<name>.zip` beside every file; the bench listed each
as a broken bundle. It now skips names that start with a dot.

**Review.** The final whole-branch review found no critical problem and two important ones:
- the terms and the help understated what a bundle holds ("small parts of your images");
  they now list the quarter-resolution copy of every section and the full-resolution boxes,
  which can reach about half of a dense stack;
- the upload form and contact address are empty (they are Robert's to fill; until then `--share`
  says it is not available).

Eight minor findings were fixed in the same wave (a failure while warning could stop a run;
crafted bundles could still raise tracebacks; a replay could overwrite a run's own results; the
home folder escaped in the report page; the budget step recomputed every box's chunks; sizes in
MB; no IMOD replay test; a stale symlink followed by `truth --force`), each with a test that
failed first. Run 2 is the code after them.

## Decisions

- The bundle is written while the run reads, not reconstructed afterwards: the recorder sits
  behind `open_volume_file`, the export's own reads are tapped, and every hook is guarded so that
  a failure in sharing leaves one warning and the run as without it.
- The budget is 8 GB (the upload form takes 10 GB a file). Drop order: the boxes around every
  end, then the seam-end boxes cut by cut from the last, then the density footprints, then the
  quarter copy.
- The builder is promised exact only on the machine and linear-algebra library that made the
  bundle (measured on macOS with Accelerate); elsewhere a rare voxel may differ by one grey
  level. The tests say so on both.
- The builder keeps the warp of every slice it works out, up to 256 MiB a section, so the
  inspector's next crop near the same cut is fast; the cost is that memory for each section shown.
- The bench skips files whose names start with a dot (hidden files such as macOS's `._` copies).
- The terms keep version 1: version 1 was never shown to anyone before the wording was
  corrected.

## Open

- The upload form address and the contact address (`pandorica/share/terms.py`): until both are
  set, `--share` prints that it is not available and the run goes on without it.
- The terms should be read by whoever drafted Robert's NDA template.
- A bundle made with `--downscale` above 1 holds no full-resolution boxes; the inspector opens it
  without the tomogram and says why.
- The seam inspector itself (napari_general) was not opened with a window in this experiment;
  its crop path was run without one.
