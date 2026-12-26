# EXP-007 — Reading volumes slab by slab, and warping only each section's footprint

- **Date:** 2026-12-07
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.8.1 (tag `v1.8.1`, frozen copy) against branch `release/1.9.0`: the slab
  reader alone, and the slab reader plus a footprint-only warp (tried, then dropped).

## Question

Up to 1.8.1 the stitcher loaded every section volume whole, three times per run. The coarse pose
and the image-fill used only the top and bottom slices, and export needed one slice or one GPU
chunk at a time. Two changes were tested under the same two conditions:

1. **Slab reader.** Read only the slices each step uses (`LazyAmiraVolume`, `Section.open_volume`),
   with downscale applied while reading. Export on the CPU writes each warped slice as it goes.
2. **Footprint-only warp.** Warp each section only over the canvas window it can reach, and write
   zeros elsewhere. This is the warp-time half of the "large-rotation canvas" roadmap item.

The conditions: the stitch output must not change, and the saving must be real.

## Setup

- **Datasets:** the curated five-section stack (`--downscale 2`, the setting used for scoring),
  and FemalePN and MaleMeiosis at full resolution (`--downscale 1`), all with `--workers 8`.
- **Machine:** a 32 GB Mac, with the warp on the default device (MPS).
- **Memory:** resident memory of the whole process tree, sampled every 0.2 s
  (`scratch-workspace/release-1.9.0/measure_run.py`). It is split into stages with the log's
  compute times.
- **Identity:** the stitched volume's data, the stitched graph's data and `stitch_record.json`
  (without the version), compared byte for byte (`compare_outputs.py`).
- **Runs:** 1.8.1 ran twice per dataset. Its first run read from a cold file cache, so all
  timings use second runs. The new code ran once per dataset straight after, with a warm cache.
- **Outputs:** `pandorica_data/scratch-workspace/release-1.9.0/` on the external drive.

## Result

**The output is unchanged.** 1.8.1 was byte-identical between its two runs on all three datasets,
so the GPU warp repeats exactly. The slab reader's output equals 1.8.1's on all three datasets, and
so does the footprint warp's. On the CPU (`--no-use-gpu`, curated stack), 1.8.1 and the slab reader
give identical files as well. Curated score: F1 0.937 (recall 0.976, precision 0.900, 1 wrong
partner), as in 1.8.0.

**Peak memory and time** (second runs):

| Dataset | Version | Peak memory | Coarse-step peak | Coarse step | Image-fill | Export | Total |
|---|---|---|---|---|---|---|---|
| FemalePN, full resolution | 1.8.1 | 6.95 GB | 5.85 GB | 97.9 s | 20.0 s | 398.8 s | 517.6 s |
| | slab reader | **2.39 GB** | 1.11 GB | 45.8 s | 4.2 s | 374.9 s | **426.0 s** |
| | + footprint warp | 3.27 GB | 1.11 GB | 45.5 s | 4.2 s | 378.6 s | 429.2 s |
| MaleMeiosis, full resolution | 1.8.1 | 2.18 GB | 1.18 GB | 22.8 s | 5.7 s | 90.1 s | 128.4 s |
| | slab reader | **1.12 GB** | 0.50 GB | 11.4 s | 5.8 s | 91.9 s | **118.9 s** |
| | + footprint warp | 1.40 GB | 0.50 GB | 11.4 s | 5.7 s | 92.1 s | 119.0 s |
| Curated, downscale 2 | 1.8.1 | 1.80 GB | 1.55 GB | 23.7 s | 6.6 s | 10.6 s | 54.1 s |
| | slab reader | **0.73 GB** | 0.48 GB | 11.8 s | 7.0 s | 23.5 s | 55.5 s |
| | + footprint warp | 0.79 GB | 0.48 GB | 11.7 s | 6.5 s | 22.6 s | 53.9 s |

On the CPU (curated stack), export took 21.5 s in 1.8.1, 21.2 s with the slab reader and 20.5 s
with the footprint warp. Export peak memory was 2.10, 0.50 and 0.66 GB.

**After the review clean-up.** The review's small fixes were made afterwards: in-memory export,
every header checked before warping, each face read once, and a clear error for a file cut short
after opening. All three datasets were then run again, once each. The outputs are still
byte-identical to 1.8.1. Peak memory and total time stayed within run-to-run variation (FemalePN
2.46 GB, 440 s); reading each face once saved no measurable time.

## Conclusion

**The slab reader** cuts peak memory by half to two-thirds: FemalePN 6.95 → 2.39 GB, MaleMeiosis
2.18 → 1.12 GB, curated 1.80 → 0.73 GB.
- The coarse step gains the most (5.85 → 1.11 GB on FemalePN): it held two whole
  full-resolution volumes and now reads only the face slices it uses.
- Full-resolution stitches are also faster (FemalePN −18%, MaleMeiosis −7%).
- On the curated stack at downscale 2, export got slower (10.6 → 23.5 s) while the total stayed
  within 3%. A profile shows why. 1.8.1's coarse step read every volume whole, which left the
  files in the operating system's cache for export. Now the coarse step reads only the faces, so
  export is the first to read the middle slices from the drive. The reading time moved; it did
  not grow.
- The slab reader ships in 1.9.0.

**The footprint warp** keeps the output identical but saves no time: export changes by −4% to
+1% on the GPU and −3% on the CPU. It also raises peak memory by 0.06–0.9 GB. Export time goes to
reading, warp-field evaluation and writing, not to sampling the empty canvas. It is dropped.
An uncompressed Amira `.am`, which pandorica writes, cannot skip empty regions on disk either.
AmiraMesh also has compressed encodings (for example `HxZip`) that would store an empty region in
few bytes; whether Amira and other readers accept a compressed stitched volume was not tested.

## Side finding (pre-existing, unchanged)

The CPU and GPU warps of 1.8.1 do not give the same volume. On the curated stack they differ in
109,184,962 of 294,118,848 voxels:
- In 108,366,760 voxels the CPU value is 1 grey level higher, because `map_coordinates` rounds to
  the integer output and the GPU path truncates.
- In 752,044 voxels the CPU volume is 0 and the GPU volume is not. This is a one-pixel band along
  each section's edge: `map_coordinates` with `mode="constant"` does not interpolate beyond the
  edge, while `grid_sample` with zero padding blends the edge voxel with zero.

The microtubules and the joins are not affected.
