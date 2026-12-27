# EXP-011 — MRC, TIFF and IMOD formats on a checked stack (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-10 and 11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): MRC, TIFF and IMOD inputs; Amira volumes of every
  image type; the output in the input's format and data type.
- **Data kind:** real (one checked stack), converted to the new formats.
- **Code:** commit `061c7d8` on branch `release/1.11.0` (base `8f7b342`). The last 8-bit MRC run
  was repeated after the code review's fixes, with the same joins and poses. The scripts are local
  and not in git.

## Question

Does a stack stitch the same when its files are MRC volumes and IMOD models instead of Amira files,
at 8 and at 16 bits? And is the Amira output of the new code the same as before?

## Setup

Data: one checked stack of a few sections (the truth of EXP-003).

**Conversion.** The volumes were written as MRC by pandorica's writer, once as 8-bit and once as
16-bit with every value multiplied by 257. IMOD's `header` and `clip stats` read them with the right
modes, pixel size and origin, and the mean of the 16-bit volume was 257 times the 8-bit mean. The
graphs were turned into IMOD models by **IMOD's own** `point2model -image <volume.mrc> -open`, from
the points in pixels, so that the IMOD side of the conversion is not pandorica's code.

**Runs.** `pandorica stitch` on four inputs, downscale 2, CPU warp, 4 workers: the Amira stack with
the code before the format work (`8f7b342`) and with the new code, and the 8-bit and 16-bit MRC +
IMOD stacks with the new code.

**Checks (from the design).** The same joins and poses as from Amira, any difference explained;
16-bit poses within 0.01 pixel and 0.001°, and a volume within 129 grey levels of the 8-bit one
multiplied by 257 (half a level at 8 bits, times 257, plus half a level at 16 bits); the Amira
output byte-for-byte as before.

## Result

### 1. A finding before the runs: graphs past the volume's faces

The first loader refused the converted models: "points lie outside" the volume. The checked graphs
run a little past the top and bottom faces of their trimmed volumes, by a few slices at most, for a
small share of their points. In X and Y the graphs stay inside. The check was changed: in X and Y a
point more than one voxel outside still stops the run; in Z a point up to a quarter of the volume's
thickness beyond a face is kept and counted in a note, and only beyond that does the run stop.
Loaded this way, every section has the same number of microtubules as from Amira and the points lie
within 0.004 Å of the Amira graph's.

### 2. The runs

| Check | Result |
|---|---|
| Amira output of the new code against `8f7b342` | voxel bytes identical; the same joins and poses in the record |
| 8-bit MRC + IMOD: joins | equal at every gap |
| 8-bit MRC + IMOD: poses | equal (0.0000 pixel, 0.00000°) |
| 16-bit MRC + IMOD: joins | equal at every gap |
| 16-bit: poses | equal (0.0000 pixel, 0.00000°) |
| 16-bit volume against 8-bit × 257 | a handful of voxels one level over the bound; all others within it |

Run time of the whole run with export: the new Amira run was a little faster than the old one, the
8-bit MRC run about as fast as the old one, and the 16-bit MRC run about 1.5 times slower (twice the
bytes to read, warp and write). Peak memory was not measured.

### 3. Why the 8-bit MRC volume is not the Amira volume

Joins and poses are equal, but a few percent of the voxels differ, by up to a few hundred grey
levels: sub-pixel shifts in parts of some sections. The slice at the bottom of the first section is
identical and the first difference is at its second slice, so the cause is a warp, not a pose. The
warps the export receives were captured for each run:

1. **The pixel size.** The MRC cell is stored as a 32-bit float, so a pixel size such as 23.2 Å read
   back as 23.2000008 Å, where the Amira header gives it as text. This was fixed: 32-bit header
   values are now read as the shortest decimal that stores to the same value. The runs above are
   after the fix.
2. **The points.** IMOD stores points as 32-bit floats, about 0.002 Å from the Amira values. That
   alone flips the smoothing that the image-fill warp chooses at one gap (the ladder value differs
   between the Amira points and the IMOD ones); every other warp is the same to 0.001 Å. Rounding
   the Amira stack's own points the same way, with no format code involved, flips the choice too.

So the difference is a knife-edge in the existing image-fill step, not a format error. The design
asks for equal joins and poses, not equal 8-bit voxels. The 8-bit MRC volumes with the Amira graphs
(moved to the index frame by the z-origin) give the same joins, the same poses and voxels
identical to the Amira run, so the MRC reader, the MRC writer and the export add no error.

### 4. The few voxels one level over the bound

The 129-level bound assumes that both runs sample the same positions. The 16-bit run fits its
image-fill warp on 16-bit faces; the warps differ from the 8-bit run's by at most 9e-5 Å, with the
same smoothing choices, and that moves a handful of voxels on steep edges one level over the bound.
Accepted.

## Conclusion

The new formats stitch the checked stack as the Amira files do: the same joins and the same poses at
8 and at 16 bits, and the Amira output is unchanged. Two fixes came from this experiment: graph
points past a trimmed volume's Z faces are kept (with a note), and 32-bit header values are read as
short decimals. Left as known issues: a stack converted between formats can give a slightly
different stitched volume, because of the image-fill knife-edge at one gap; and the image steps were
not measured on signed or float data with negative values.
