# EXP-021 — Sharing a case: what a bundle holds, what it costs, and whether it reproduces the run (1.15.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-14
- **Status:** done. Built into pandorica 1.15.0. `pandorica stitch --share` writes a case bundle;
  `pandorica replay`, `bench` and `truth` work on bundles; the seam inspector opens one. On the
  test stacks every output is byte-identical with and without sharing, and every bundle replays to
  the same graphs and record.
- **Data kind:** real: the test stacks, with images at full resolution, `stitch --refine-tracks`
  with defaults.
- **Code:** `release/1.14.0` working tree on `655e055`, run from a frozen copy of the final code
  (version 1.15.0). Design: `docs/superpowers/specs/2026-12-14-share-case-bundle-design.md`.
  Machine: Apple M1 Pro, 10 cores, 32 GB, MPS; output on an external USB drive (a spinning
  disk). Scripts (local, not in git): `scratch-workspace/share-validation/`.

## Question

The maintainer asked for a way for users to send a case that went wrong without sending
gigabytes of volumes, with enough of the images to rebuild the warp and the joins between
sections. Does recording the run change any output? Does the bundle hold enough to rerun the
stitch and to inspect the seams? How large is it, and what does it cost in time and memory?

## Setup

- **Runs.** Each test stack three times with the final code: plain (the command line, as 1.14.0
  was run), shared (`run_stitch(..., share=True)` with a recorded consent; the upload form and
  contact set to test values for the run only), and a replay of the shared run's bundle
  (`pandorica replay`). Run 1 used the code before the final review's fixes; run 2 the final
  code. Peak memory from `/usr/bin/time -l`.
- **Outputs.** Plain against the 1.14.0 output: volume by SHA-256, graph and removed graph byte
  for byte, record as JSON without `interfaces[i].image_fill` (new in 1.14.1) and
  `pandorica_version`; the header line `# pandorica v1.15.0` read as `v1.14.0` (the only place the
  version is written). Shared against plain: the same four files, all bytes. Replay: its own
  verdict (`replay_check.txt`).
- **The builder.** Boxes of the inspector's crop size (±1000 Å across, ±500 Å deep) around 30
  ends of a stitched graph, rendered from the bundle (lenient), every covered voxel compared
  with the stitched volume of the same run: once against the shared run (warped on the graphics
  processor) and once against a shared run with `--no-use-gpu`.
- **The inspector, without a window.** napari_general's own end list (unconnected ends within
  1000 Å of a seam), crop box and bundle volume; how much of each crop the bundle holds, and the
  time per crop.
- **Truth from marks.** A marks file written with napari_general's own API on a test bundle
  (synthetic marks: connect to the inspector's best candidate, real end where there is none, a
  few unsure), then `pandorica truth`.
- **The bench.** `pandorica bench` on a folder holding the test bundles and the truth of a
  checked stack.
- **Linux.** The builder and replay tests in a Linux container (Python 3.12, numpy with
  OpenBLAS, installed as CI does).
- **Time, A against B:** plain and shared runs alternating, each output deleted before its run,
  nothing else running.

## Result

**Outputs.** In run 1 and run 2, on every test stack:
- plain against the 1.14.0 output: volume, graph, removed graph and record the same;
- shared against plain: volume, graph, removed graph and record the same, byte for byte;
- replay: "same as the bundle" (graphs and record byte for byte);
- no `*.partial` file left.

**Bundles.** Most of a bundle, about 80–90%, is `full`: the boxes around microtubule ends. The
rest is small: the quarter-resolution copies, the files as read, the density footprints, the
geometry, the inputs and the run's files. The bundle of the largest stack reached the 8 GB
budget, so the planner dropped parts in the design's order: first the every-end boxes of all its
sections, then the seam-end boxes of the last cut, with a note for each. The other bundles
needed no drops.

**Time and memory** (run 2; other work shared the machine, so the wall times are a rough guide;
see A against B below). A shared run needs about 20–55% more peak memory than a plain one. A
replay needs no volume: it takes a fifth to a third of the plain run's time on the smaller
stacks and about half on the largest, whose bundle it reads from the same spinning disk, and its
peak memory is 40–85% of the plain run's.

**Time, A against B** (nothing else running): a shared run takes about 14% longer on a
mid-sized stack (two rounds, 13% and 15%) and about 27% longer on the largest. The log's bundle
time adds up the time spent in each sharing step; it is longer than the difference between the
runs, so part of it overlaps the run's own work (how much was not measured). Two rounds on the
same stack differ from each other by a few seconds, as in EXP-020.

**The builder.**

| Stitched volume written on | Covered voxels that differ | Largest difference |
| --- | --- | --- |
| graphics processor (MPS) | about half | 1 grey level |
| processor (`--no-use-gpu`) | none | 0 |

The builder computes on the processor, so it reproduces a volume warped on the processor bit for
bit, and one warped on the graphics processor to one grey level. In the Linux container with
OpenBLAS the builder and replay tests passed (44 passed; the one test that compares coordinates
bit for bit runs only with Accelerate, by design).

**The inspector.** On the smaller bundles every sampled crop was held whole. On the largest bundle
every crop that was not whole lay at the cut whose seam-end boxes the budget had left out. Opening a
bundle takes a second or two. A crop on the largest stack, with the disk idle, spent 90 % of its
time inverting the warp slice by slice and 6 % reading the bundle. Each crop worked out the same
slices again: the builder kept only every 16th slice. It now keeps every slice it computes, up to
256 MiB a section (always every 16th), and leaves out first the slices the current box does not
need. A series of eight crops in the inspector's order then ran about 2.6 times faster, with about a
third of the slices worked out: the first crop in a section still pays the full cost, the next ones
take under a fifth of it. 400 random boxes in random order, at three budgets, still matched the
export bit for bit. The cost is memory: up to 256 MiB for each section the inspector has shown.

**Truth from marks** (synthetic marks on a test bundle): connect marks gave joins, real-end
marks gave unmatched ends, the unsure ones went under review; no mark was skipped, so every end
mapped to its section, piece and end. It took about a second.

**The bench** (`pandorica bench` on the test bundles, the code that made them): every cut has the
same joins before and now, and the checked stack scores recall 0.985, precision 0.900, F1 0.940
against the reviewed truth, as in EXP-017. On the data drive (exFAT) macOS writes a hidden
`._<name>.zip` beside every file; the bench listed each as a broken bundle. It now skips names
that start with a dot.

**Review.** The final whole-branch review found no critical problem and two important ones:
- the terms and the help understated what a bundle holds ("small parts of your images");
  they now list the quarter-resolution copy of every section and the full-resolution boxes,
  which can reach about half of a dense stack;
- the upload form and contact address are empty (they are the maintainer's to fill; until then
  `--share` says it is not available). Both were set on 2026-12-14, after the review: the form is
  a Google Form, and uploading to it needs a Google account.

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

- The terms should be read by whoever drafted the maintainer's NDA template.
- A bundle made with `--downscale` above 1 holds no full-resolution boxes; the inspector opens it
  without the tomogram and says why.
- The seam inspector itself (napari_general) was not opened with a window in this experiment;
  its crop path was run without one.
