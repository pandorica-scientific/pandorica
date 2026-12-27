# Lazy input slabs (1.9.0, item 1 of 3)

- **Date:** 2026-12-07
- Edited on 2026-12-27: figures and details of the data are not published; the design is
  unchanged.
- **Release:** 1.9.0. Order agreed with Robert: lazy input slabs, then multi-section join
  decision, then flagged interfaces. Canvas efficiency is skipped (the disk half is impossible
  with a dense Amira `.am`; the warp-time half stays possible later, in the same export loop).

## Intent

Lower the stitcher's peak memory by reading each section volume only where and when it is
needed, instead of loading every multi-GB volume whole. Robert's conditions: measure what it
really saves, and show it does not change the predictions.

## What happens today

- `Section.load_volume` (`stitch/dataset.py`) reads the whole lattice with
  `read_amira_volume`, then decimates with `vol[::d, ::d, ::d]`. The decimated array is a view,
  so the full-resolution array stays in memory behind it while the section is cached.
- Coarse pose (`image_pose.py:483`) keeps two whole volumes (`prev`, `cur`) at once, but uses
  only the top `n_slices` of one and the bottom `n_slices` of the other (default 10, at
  `load_downscale` 2).
- Image-fill (`image_warp._faces`) loads each whole volume for its top and bottom face
  projections only.
- Export (`stitch.export_stitched`) loads the first whole volume only to read its size and
  pixel size (`stitch.py:424`), then each whole volume again for the warp. The warp itself only
  needs one slice (CPU, `_warp_volume_zblend`) or one chunk of slices (GPU,
  `accel.warp_volume_torch`) at a time.

## Goals

1. Coarse pose and image-fill read only the face slices they use.
2. Export reads each section in Z-slabs no larger than the warp step (one slice on CPU, one
   chunk on GPU), and reads the frame size and pixel size from the header.
3. Downscale is applied while reading, so no full-resolution array is held.
4. Measured: peak memory and wall time before and after, per run.

## Anti-goals (would make this a failure even if it works)

- Any change to the stitch result: poses, joins, warps, the stitched volume or the stitched
  graph.
- A slower stitch on the usual data (binary volumes).

## Non-goals

- ASCII volumes: still loaded whole, as today (all volumes of the test stacks are binary). They
  go through the same interface, so callers do not care.
- The napari plugin's volume loading.
- Canvas size (skipped item).

## Approaches

- **A. Slab reader (chosen).** Parse the header once (shape, data type, data offset, pixel
  size, origin, `sbyte` flag) and read only the requested slices with seek + read, decimating
  as it reads. Predictable memory: exactly what is asked for. Cost: the four call sites change.
- **B. Memory-mapped file.** Fewest code changes, but pages read stay counted in the process's
  memory until the operating system reclaims them, so the measured peak may not drop, and
  in-plane decimation touches most pages anyway.
- **C. Convert to a chunked format (Zarr).** New dependency and a conversion step for little
  gain over A. Dropped.

## Design

- In `pandorica/io/amira.py`: a lazy, read-only, array-like volume over a binary lattice, with
  `shape`, `dtype` and `__getitem__` for an integer Z index and a Z slice (step allowed). Each
  access opens the file, reads only those slices, applies the `sbyte` → `uint8` shift, and
  returns a NumPy array. In-plane downscale is applied per slice on read. Values are identical
  to today's `read_amira_volume(...)[::d, ::d, ::d]`.
- `Section` gains a lazy accessor (shape and pixel size from the header, origin set as today);
  `load_volume` keeps its behaviour for callers that need the whole array (napari).
- `geometry.face_slab` slices before converting to an array, so passing the lazy volume reads
  only the face.
- Coarse pose, image-fill and export use the lazy volume. `_warp_volume_zblend` and
  `warp_volume_torch` already index by slice or chunk, so they take the lazy volume unchanged.

## Verification (Robert's two conditions)

1. **Repeatability first.** Run 1.8.1 twice on the same input and confirm the outputs are
   byte-identical. The default warp device is auto (MPS on this Mac); if the GPU warp is not
   bit-repeatable, compare on CPU (`--no-use-gpu`) and compare the GPU volume with a tolerance.
2. **No change to predictions.** On a test stack at full resolution and on the checked stack:
   `stitch_record.json`, the stitched graph and the stitched volume checksum match 1.8.1; `pandorica
   score` on the checked stack stays at F1 0.937 (image path).
3. **What it saves.** Peak resident memory sampled through each run, with the stage (coarse,
   image-fill, export) read from the log timestamps, and wall time; 1.8.1 against the new code on
   the same machine (32 GB Mac). Written up as an experiment note (EXP-007) whatever the result.
4. Unit tests: the lazy volume equals the whole-array read for every index and slice form,
   with and without downscale, for `byte`, `sbyte` and `float`; ASCII falls back to a whole
   read.

## Added on approval: footprint-only warp (the warp-time half of skipped item 2)

Robert (2026-12-07): "test 2 as 4 and then implement if all pass" — read as: try the warp-time
half of the canvas item under the same two conditions, and keep it only if both pass.

- Today every section is warped over the whole canvas `Hc × Wc`; on the 1.6.0 outputs of
  the test stacks a section fills only part of it, on some stacks less than half.
- Change: per section, warp only the canvas window that can receive a non-zero voxel, and write
  zeros elsewhere. The window is the section's posed frame (corners through its canvas pose),
  widened by the largest node displacement of its bottom and top fields (the inverse field is
  bounded by them) plus a few pixels for bilinear sampling at the frame edge. A window that is
  too wide only costs time; one that is too narrow changes voxels, which the checksum test
  catches.
- The `.am` file stays a dense block of the same size (disk use unchanged). The full-canvas
  `out_pts` array (`Hc·Wc·8` bytes) is replaced by the window's points, so it also lowers
  memory.
- Same tests as above: byte-identical stitched volume on CPU (and on GPU if it is repeatable),
  plus measured warp time and peak memory. Kept only if both pass; measured separately from the
  slab reader so each change's saving is known.

## Left to the builder

- Names of the new class and `Section` methods.
- How the memory sampler is built (a scratch script; not shipped).
