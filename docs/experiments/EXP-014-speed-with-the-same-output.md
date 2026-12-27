# EXP-014 — A faster microtubule warp and image fill, with the same output (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0: matching on arrays with a k-d tree, the join
  decision fitted on candidate pairs only, and the cuts run side by side in worker processes
  (`--workers`). On macOS the output is byte-identical to the code before (1.11.0, which was not
  released), with any number of workers. With OpenBLAS (Linux, Windows) the last bits of a few
  numbers can differ (see *Other platforms*).
- **Data kind:** real: test stacks, with images and graphs.
- **Code:** branch `release/1.11.0`, base `a8189ac` (1.11.0). Machine: Apple M1 Pro, 10 cores,
  32 GB, export on the MPS graphics device. The scripts are local and not in git. The outputs of
  this work were byte-identical to those of 1.11.0; the later 1.12.0 reference output was replaced
  by the run of EXP-015, which differs on one stack.

## Question

On the largest test stack the microtubule warp took the most time and the image fill came next.
Where does that time go, and can it be cut without dropping any microtubule from the solver and
without changing a single number of the output?

## Setup

- **Profile:** one full-resolution run of 1.11.0 on the largest stack under `cProfile` (8 workers
  for the image threads).
- **Identity:** each stack stitched at downscale 4 with the base and with the new code, after each
  step of the work, and once more with one worker. `compare_runs.py` compares the stitch record
  value by value (the version left out), the log line by line (dates, folders and times left out),
  and the data of the stitched volume and graph byte by byte.
- **Bit for bit in the tests:** the replaced matcher functions are kept as references inside
  `tests/test_matcher_arrays.py`, and the new ones must return the same bytes on random scenes
  (with and without the depth slope, with few or no candidates). The worker count is tested the
  same way on synthetic stacks (`tests/test_parallel.py`). Bit for bit where numpy uses Apple's
  Accelerate; elsewhere the decisions exactly and the numbers to a tolerance (`tests/rounding.py`).
- **Benchmark:** the test stacks at full resolution with the default settings (8 workers), each
  alone on the machine, against the 1.11.0 runs (made from the final 1.11.0 code), compared the
  same way.
- **Other platforms:** the test suite in Docker containers with numpy's OpenBLAS: Linux x86 under
  Rosetta, with OpenBLAS's Haswell kernels forced (`OPENBLAS_CORETYPE=Haswell`; under emulation it
  picks older kernels without fused multiply-add, which real Intel and AMD servers do not use),
  and Linux ARM natively.

## Result

**Where the time went (1.11.0, largest stack, profiled).** The microtubule warp spent its time in
per-end Python loops: removing duplicate ends (the most, with a very large number of calls to
`norm`), the join decision, which fitted its model on every pair of ends of a cut, and the search
matcher's cost matrix. Fitting and evaluating the guarded warps came after. The image fill worked
one cut after another. Each cut is independent: it needs only its two faces' ends, its relative
pose and the settings.

**What changed.**
- The duplicate ends, the cost matrix, the crossing repair and the smoothness filter work on arrays,
  with a k-d tree for the neighbours; a k-d tree query with a small slack, then the exact test of
  before, keeps the same candidates.
- The join decision fits its model on the candidate pairs (a few per end) in place of every pair.
  Its sums over a row or a column are still taken over a full row of zeros and values, so they add
  in the same order and round the same way. One cut of the largest stack became about 6 times
  faster.
- The cuts run in worker processes, one thread each for linear algebra and OpenCV: the microtubule
  warp with its rescue and scale check, the graph-only registration and the image fill.

**Same output (macOS).** At downscale 4 the stitch record, the log, the graph and the volume
are identical to 1.11.0 on all test stacks after each step of the work, with 8 workers and with
one (whose log differs only in its `workers` line). At full resolution the test stacks are
identical too: record, log, volume and graph.

**Time.** At downscale 4 and at full resolution the microtubule warp became about 8 to 10 times
faster on the stacks where it takes time, and the image fill about 1.5 to 4 times faster. The whole
run became 13 to 42% shorter at full resolution, the most on the largest stack; on that stack the
microtubule warp and the image fill together were about 6.6 times faster, and the run about 40%
shorter. The image coarse pose and the export were not changed: their differences are what two runs
of the same code differ by.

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

- **The export** is now the largest stage at full resolution, about three quarters of a run or
  more. It reads, warps and writes every voxel; EXP-007 found the time there in reading, field
  evaluation and writing.
- **The image coarse pose** is a small part of a run and already matches its cells in threads; it
  was not part of this work.
- **The radial-basis evaluation of the warps** over the faces evaluates one point set at a time;
  evaluating several at once would change the order of its sums and so the last bits, which this
  work was not allowed to do.
- `--workers 1` gives the image coarse pose one thread too, as before: it then takes about twice as
  long as with 8 workers.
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
