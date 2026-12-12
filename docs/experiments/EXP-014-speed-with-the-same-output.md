# EXP-014 — A faster microtubule warp and image fill, with the same output (shipped in 1.12.0)

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0: matching on arrays with a k-d tree, the join
  decision fitted on candidate pairs only, and the cuts run side by side in worker processes
  (`--workers`). On macOS the output is byte-identical to the code before (1.11.0, which was not
  released), with any number of workers. With OpenBLAS (Linux, Windows) the last bits of a few
  numbers can differ (see *Other platforms*).
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images and graphs.
- **Code:** branch `release/1.11.0`, base `a8189ac` (1.11.0). Machine: Apple M1 Pro, 10 cores,
  32 GB, export on the MPS graphics device. Scripts (local, not in git): `scratch-workspace/speed/`
  (`profile_mt_fill.py`, `profile_cut.py`, `run_set.sh`, `check_all.sh`, `check_workers1.sh`,
  `bench_full.sh`, `compare_runs.py`); outputs on the external drive under
  `pandorica_data/scratch-workspace/speed/` and `pandorica_data/<stack>/output_1.12.0/`. The
  outputs of this work were byte-identical to `output_1.11.0/`; `output_1.12.0/` was later
  replaced by the run of EXP-015, which differs on Monopoles.

## Question

On Monopoles (11 sections, about 1,500 microtubules a section) the microtubule warp took about 10
minutes and the image fill about 4. Where does that time go, and can it be cut without dropping
any microtubule from the solver and without changing a single number of the output?

## Setup

- **Profile:** one full-resolution Monopoles run of 1.11.0 under `cProfile` (8 workers for the
  image threads).
- **Identity:** each stack stitched at downscale 4 with the base and with the new code, after each
  step of the work, and once more with one worker. `compare_runs.py` compares the stitch record
  value by value (the version left out), the log line by line (dates, folders and times left out),
  and the data of the stitched volume and graph byte by byte.
- **Bit for bit in the tests:** the replaced matcher functions are kept as references inside
  `tests/test_matcher_arrays.py`, and the new ones must return the same bytes on random scenes
  (with and without the depth slope, with few or no candidates). The worker count is tested the
  same way on synthetic stacks (`tests/test_parallel.py`). Bit for bit where numpy uses Apple's
  Accelerate; elsewhere the decisions exactly and the numbers to a tolerance (`tests/rounding.py`).
- **Benchmark:** the four stacks at full resolution with the default settings (8 workers), each
  alone on the machine, against the 1.11.0 runs in `<stack>/output_1.11.0/` (made from the final
  1.11.0 code), compared the same way.
- **Other platforms:** the test suite in Docker containers with numpy's OpenBLAS: Linux x86 under
  Rosetta, with OpenBLAS's Haswell kernels forced (`OPENBLAS_CORETYPE=Haswell`; under emulation it
  picks older kernels without fused multiply-add, which real Intel and AMD servers do not use),
  and Linux ARM natively.

## Result

**Where the time went (1.11.0, Monopoles, profiled).** The microtubule warp spent its time in
per-end Python loops: removing duplicate ends (459 s under the profiler; the run made 278 million
calls to `norm`), the search matcher's cost matrix (227 s) and the join decision (394 s), which fitted its
model on every pair of ends of a cut. Fitting and evaluating the guarded warps took 201 s. The
image fill (254 s) worked one cut after another. Each cut is independent: it needs only its two
faces' ends, its relative pose and the settings.

**What changed.**
- The duplicate ends, the cost matrix, the crossing repair and the smoothness filter work on arrays,
  with a k-d tree for the neighbours; a k-d tree query with a small slack, then the exact test of
  before, keeps the same candidates.
- The join decision fits its model on the candidate pairs (a few per end) in place of every pair.
  Its sums over a row or a column are still taken over a full row of zeros and values, so they add
  in the same order and round the same way. One Monopoles cut: 13.8 → 2.1 s.
- The cuts run in worker processes, one thread each for linear algebra and OpenCV: the microtubule
  warp with its rescue and scale check, the graph-only registration and the image fill.

**Same output (macOS).** At downscale 4 the stitch record, the log, the graph and the volume
are identical to 1.11.0 on all four stacks after each step of the work, with 8 workers and with
one (whose log differs only in its `workers` line). At full resolution the four stacks are
identical too: record, log, volume and graph.

**Time, downscale 4** (seconds; 8 workers):

| Stack | img-coarse | mt-warp | image-fill | export | total |
|---|---|---|---|---|---|
| curated | 10.5 → 12.2 | 17.0 → 1.7 | 6.8 → 3.1 | 5.7 → 11.5 | 40.8 → 29.4 |
| MaleMeiosis | 12.0 → 12.2 | 12.1 → 1.5 | 6.0 → 2.6 | 7.9 → 8.4 | 39.3 → 26.1 |
| FemalePN | 47.5 → 47.6 | 0.9 → 0.6 | 6.4 → 4.4 | 39.1 → 33.7 | 94.8 → 87.3 |
| Monopoles | 119.5 → 118.8 | 594.5 → 64.9 | 259.9 → 68.9 | 122.5 → 86.7 | 1,099.5 → 342.5 |

**Time, full resolution** (seconds; 8 workers; MPS export):

| Stack | img-coarse | mt-warp | image-fill | export | total |
|---|---|---|---|---|---|
| curated | 13.1 → 12.0 | 17.2 → 1.7 | 8.3 → 3.5 | 99.1 → 90.4 | 139.0 → 108.7 |
| MaleMeiosis | 12.0 → 11.9 | 12.3 → 1.5 | 6.0 → 2.6 | 131.4 → 124.5 | 163.1 → 141.9 |
| FemalePN | 54.5 → 47.2 | 0.9 → 0.5 | 6.0 → 2.3 | 454.0 → 374.6 | 516.5 → 425.7 |
| Monopoles | 124.3 → 117.7 | 601.6 → 63.7 | 249.1 → 65.4 | 747.9 → 757.4 | 1,728.2 → 1,007.4 |

On Monopoles the microtubule warp and the image fill together went from 850.7 to 129.1 s (6.6
times faster), and the run from 28.8 to 16.8 minutes. The image coarse pose and the export were not
changed: their differences, in both tables, are what two runs of the same code differ by (curated
export at downscale 4: 5.7 and 11.5 s).

**Other platforms.** With OpenBLAS the last bits are not guaranteed. On Linux x86 with the Haswell
kernels a 2 × 2 matrix product rounds differently from the same products written out (14,195 of
50,000 random products), so the ends moved by a pose differ from 1.11.0's by one unit in the last
place; dot products and lengths do not. On Linux ARM lengths differ too (7,869 of 100,000).
1.11.0's own results differed between processors in the same way. And a cut aligned in the main
process, whose linear algebra uses every core, can round differently from one aligned in a worker,
which uses one thread: the image-fill test differed in the last bits of the warp check until
`OPENBLAS_NUM_THREADS=1` was set. With the tolerance of `tests/rounding.py` the suite passes on
both (697 passed, 8 skipped for missing data, GPU or IMOD); the decisions were the same.

## What is left

- **The export** is now the largest stage at full resolution (75% of the Monopoles run, 88% of
  FemalePN's). It reads, warps and writes every voxel; EXP-007 found the time there in reading,
  field evaluation and writing.
- **The image coarse pose** (about 2 minutes on Monopoles) already matches its cells in threads;
  it was not part of this work.
- **The radial-basis evaluation of the warps** over the faces (about 145 s under the profiler)
  evaluates one point set at a time; evaluating several at once would change the order of its
  sums and so the last bits, which this work was not allowed to do.
- `--workers 1` gives the image coarse pose one thread too, as before: on the curated stack at
  downscale 4 it then takes 28.4 s, against 12.2 s with 8 workers.
- The rescue and the scale check fit their warps with the default warp settings, not the run's
  `warp_omega` and `warp_tangent_weight`, as in 1.11.0. This work kept that behaviour.
- Peak memory with 8 workers was not measured. Each worker holds its cut's ends and, for the fill,
  its two small faces.
- On Linux and Windows, results that do not depend on `--workers` to the last bit need
  `OPENBLAS_NUM_THREADS=1`.

## Not tried

- **Rewriting the matcher in a compiled language** (Rust, C). The profile put the time in Python
  loops that numpy and a k-d tree remove; after that, the remaining time is in the warp fits and
  in the export, which already run compiled code.
- **Dropping microtubules from the solver** to save time: ruled out at the start; every
  microtubule end stays.
