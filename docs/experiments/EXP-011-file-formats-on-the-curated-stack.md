# EXP-011 — MRC, TIFF and IMOD formats on the curated stack (shipped in 1.12.0)

- **Date:** 2026-12-10 and 11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): MRC, TIFF and IMOD inputs; Amira volumes of every
  image type; the output in the input's format and data type.
- **Data kind:** real (the curated stack), converted to the new formats.
- **Code:** commit `061c7d8` on branch `release/1.11.0` (base `8f7b342`). The last 8-bit MRC run
  was repeated after the code review's fixes, with the same joins and poses. Scripts (local, not in
  git): `scratch-workspace/formats/acceptance/` (`convert.py`, `run.sh`, `compare.py`,
  `RESULTS.md`); outputs on the external drive under `pandorica_data/formats_acceptance/`.

## Question

Does a stack stitch the same when its files are MRC volumes and IMOD models instead of Amira files,
at 8 and at 16 bits? And is the Amira output of the new code the same as before?

## Setup

Data: the curated stack (T0391 worm13 metaphase01, sections 06–10; 2048 × 2048 × 77–92 voxels of
23.2 Å; truth of EXP-003).

**Conversion.** The volumes were written as MRC by pandorica's writer, once as 8-bit and once as
16-bit with every value × 257. IMOD's `header` and `clip stats` read them: 2048 × 2048 × 81, modes 0
and 6, 23.200 Å, origin 0; mean 150.6977 at 8 bits (the Amira volume's mean) and 38729.30 at 16
bits (257 × 150.6977). The graphs were turned into IMOD models by **IMOD's own** `point2model
-image <volume.mrc> -open`, from the points in pixels (x/px + 0.5, y/px + 0.5, (z − z-origin)/px),
so that the IMOD side of the conversion is not pandorica's code.

**Runs.** `pandorica stitch` on four inputs, downscale 2, CPU warp, 4 workers: the Amira stack with
the code before the format work (`8f7b342`) and with the new code, and the 8-bit and 16-bit MRC +
IMOD stacks with the new code.

**Checks (from the design).** The same joins and poses as from Amira, any difference explained;
16-bit poses within 0.01 pixel and 0.001°, and a volume within 129 grey levels of the 8-bit one ×
257 (half a level at 8 bits, × 257, plus half a level at 16 bits); the Amira output byte-for-byte
as before.

## Result

### 1. A finding before the runs: graphs past the volume's faces

The first loader refused the converted models: "points lie outside" the volume. The curated graphs
run past the top and bottom of their trimmed volumes, by 2–11 slices of about 80:

| Section | Points | Beyond a Z face | Furthest |
|---|---|---|---|
| 06 | 9,907 | 107 | 4 slices |
| 07 | 10,892 | 140 | 11 slices |
| 08 | 11,745 | 455 | 3 slices |
| 09 | 10,849 | 469 | 7 slices |
| 10 | 10,074 | 179 | 4 slices |

In X and Y the graphs stay inside. The check was changed: in X and Y a point more than one voxel
outside still stops the run; in Z a point up to a quarter of the volume's thickness beyond a face
is kept and counted in a note, and only beyond that does the run stop. Loaded this way, every
section has the same number of microtubules as from Amira (515, 560, 676, 640, 554) and the points
lie within 0.004 Å of the Amira graph's.

### 2. The runs

| Check | Result |
|---|---|
| Amira output of the new code against `8f7b342` | voxel bytes identical; the same joins and poses in the record |
| 8-bit MRC + IMOD: joins | equal at 4 of 4 gaps (1,343 joins) |
| 8-bit MRC + IMOD: poses | equal (0.0000 pixel, 0.00000°) |
| 16-bit MRC + IMOD: joins | equal at 4 of 4 gaps |
| 16-bit: poses | equal (0.0000 pixel, 0.00000°) |
| 16-bit volume against 8-bit × 257 | 8 voxels of 294,118,848 at 130 grey levels; all others within 129 |

Wall time, whole run with export: Amira before 67 s, Amira now 58 s, 8-bit MRC 64–71 s, 16-bit MRC
92–99 s (twice the bytes to read, warp and write). Peak memory was not measured.

### 3. Why the 8-bit MRC volume is not the Amira volume

Joins and poses are equal, but 4.1% of the voxels differ, by up to 234 grey levels: sub-pixel
shifts in parts of some sections. The section-0 slice at the bottom is identical and the first
difference is at its second slice, so the cause is a warp, not a pose. The warps the export
receives were captured for each run:

1. **The pixel size.** The MRC cell is stored as a 32-bit float, so the pixel size read back as
   23.2000008 Å, where the Amira header gives 23.2 Å as text. This was fixed: 32-bit header values
   are now read as the shortest decimal that stores to the same value (23.2). The runs above are
   after the fix.
2. **The points.** IMOD stores points as 32-bit floats, here about 0.002 Å from the Amira values.
   That alone flips the smoothing that the image-fill warp chooses at gap 08→09 (20 with the Amira
   points, 5 with the IMOD ones); every other warp is the same to 0.001 Å. Rounding the Amira
   stack's own points the same way, with no format code involved, flips the choice too.

So the difference is a knife-edge in the existing image-fill step, not a format error. The design
asks for equal joins and poses, not equal 8-bit voxels. The 8-bit MRC volumes with the Amira graphs
(moved to the index frame by the z-origin) give the same joins, the same poses and voxels
identical to the Amira run, so the MRC reader, the MRC writer and the export add no error.

### 4. The 8 voxels at 130 grey levels

The 129-level bound assumes that both runs sample the same positions. The 16-bit run fits its
image-fill warp on 16-bit faces; the warps differ from the 8-bit run's by at most 9e-5 Å, with the
same smoothing choices, and that moves 8 voxels on steep edges one level over the bound. Accepted.

## Conclusion

The new formats stitch the curated stack as the Amira files do: the same 1,343 joins and the same
poses at 8 and at 16 bits, and the Amira output is unchanged. Two fixes came from this experiment:
graph points past a trimmed volume's Z faces are kept (with a note), and 32-bit header values are
read as short decimals. Left as known issues: a stack converted between formats can give a
slightly different stitched volume, because of the image-fill knife-edge at one gap; and the image
steps were not measured on signed or float data with negative values.
