# EXP-007 — Reading volumes slab by slab, and warping only each section's footprint

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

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

- **Data:** the curated stack at `--downscale 2` (the setting used for scoring), and other test
  stacks at full resolution (`--downscale 1`), all with `--workers 8`.
- **Machine:** a 32 GB Mac, with the warp on the default device (MPS).
- **Memory:** resident memory of the whole process tree, sampled every 0.2 s. It is split into
  stages with the log's compute times.
- **Identity:** the stitched volume's data, the stitched graph's data and `stitch_record.json`
  (without the version), compared byte for byte.
- **Runs:** 1.8.1 ran twice per stack. Its first run read from a cold file cache, so all timings
  use second runs. The new code ran once per stack straight after, with a warm cache.

## Result

**The output is unchanged.** 1.8.1 was byte-identical between its two runs on every stack,
so the GPU warp repeats exactly. The slab reader's output equals 1.8.1's on every stack, and
so does the footprint warp's. On the CPU (`--no-use-gpu`, curated stack), 1.8.1 and the slab reader
give identical files as well. Curated score: F1 0.937 (recall 0.976, precision 0.900), as in 1.8.0.

**Peak memory and time** (second runs), relative to 1.8.1:

| Change | Peak memory | Peak memory of the coarse step | Total time |
|---|---|---|---|
| slab reader | 49–66% lower on every stack | 58–81% lower | 18% and 7% lower on the full-resolution stacks; 3% higher at downscale 2 |
| + footprint warp | 8–37% higher than the slab reader alone | same as the slab reader | no change (within 1%) |

The coarse step gains the most. On the CPU (curated stack), the export took the same time with the
slab reader and with the footprint warp as in 1.8.1 (within 5%); its peak memory was about 75%
lower with the slab reader and about 70% lower with the footprint warp.

**After the review clean-up.** The review's small fixes were made afterwards: in-memory export,
every header checked before warping, each face read once, and a clear error for a file cut short
after opening. All stacks were then run again, once each. The outputs are still
byte-identical to 1.8.1. Peak memory and total time stayed within run-to-run variation; reading
each face once saved no measurable time.

## Conclusion

**The slab reader** cuts peak memory by half to two-thirds.
- The coarse step gains the most: it held two whole full-resolution volumes and now reads only the
  face slices it uses.
- Full-resolution stitches are also faster (by 7–18%).
- On the curated stack at downscale 2, export got more than twice as slow while the total stayed
  within 3%. A profile shows why. 1.8.1's coarse step read every volume whole, which left the
  files in the operating system's cache for export. Now the coarse step reads only the faces, so
  export is the first to read the middle slices from the drive. The reading time moved; it did
  not grow.
- The slab reader ships in 1.9.0.

**The footprint warp** keeps the output identical but saves no time: export changes by −4% to +1% on
the GPU and −3% on the CPU. It also raises peak memory. Export time goes to reading, warp-field
evaluation and writing, not to sampling the empty canvas. It is dropped. An uncompressed Amira
`.am`, which pandorica writes, cannot skip empty regions on disk either. AmiraMesh also has
compressed encodings (for example `HxZip`) that would store an empty region in few bytes; whether
Amira and other readers accept a compressed stitched volume was not tested.

## Side finding (pre-existing, unchanged)

The CPU and GPU warps of 1.8.1 do not give the same volume. On the curated stack over a third of
the voxels differ:
- In nearly all of them the CPU value is 1 grey level higher, because `map_coordinates` rounds to
  the integer output and the GPU path truncates.
- In a small share the CPU volume is 0 and the GPU volume is not. This is a one-pixel band along
  each section's edge: `map_coordinates` with `mode="constant"` does not interpolate beyond the
  edge, while `grid_sample` with zero padding blends the edge voxel with zero.

The microtubules and the joins are not affected.
