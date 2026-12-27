# MRC volumes, TIFF stacks and IMOD models (pandorica 1.11.0) — design

Edited on 2026-12-27: figures and details of the data are not published; the design is
unchanged.

Date: 2026-12-10. Branch: `release/1.11.0` (the one-warp change of EXP-010 is committed on it as
`8f7b342`). Status: revised twice, after a builder check (six questions) and a rubber-duck review
(both by agents, checked against IMOD 5.1 on this machine; their evidence was kept in
a temporary folder, under `tifcheck/` and `duck/`). Decisions that
are mine rather than Robert's are marked *[call]*. Robert asked for the review and then
implementation, without a separate approval step.

## Why

Today the stitcher reads only Amira files. Data from IMOD users (MRC tomograms, IMOD models) and
TIFF stacks cannot be stitched without converting them to Amira first. The folder scan already
lists `.mrc`, `.rec` and `.tif` files and `.csv` graphs by extension, but loading then fails: an MRC
volume stops with an Amira header error, and a `.csv` graph silently loads as zero microtubules.

## Decided in conversation (Robert, 2026-12-10)

- **Formats.** Volumes: Amira, MRC (`.mrc`, `.rec`) and TIFF stacks. Graphs: Amira spatial graphs
  and IMOD models (`.mod`).
- **No library for MRC.** Port the reader of tardis_em (`load_mrc_file`, `mrc_read_header`,
  `mrc_mode` in `tardis_em/utils/load_data.py`) and fix what is wrong in it. Changes stay in
  pandorica; tardis_em is not touched.
- **Output follows input.** Amira volumes give an Amira volume; MRC or TIFF volumes give an MRC
  volume. Amira graphs give an Amira graph; IMOD models give an IMOD model.
- **Output data type follows input**, for every format, Amira included.
- **The Amira header states the data type**; read it from there (and the byte order with it).
- **Release:** part of 1.11.0.

## Goals

1. Read MRC volumes slab by slab, correctly in byte order, data start, mode, row and axis order and
   pixel size.
2. Read TIFF stacks (one multi-page file per section) page range by page range, with OpenCV.
3. Read and write Amira volumes of 16-bit (signed and unsigned) and float data, besides 8-bit.
4. Read IMOD binary models into the stitcher's graph array, in the frame of their paired volume.
5. Write the stitched volume as MRC when the input volumes are MRC or TIFF, and the stitched graph
   as an IMOD model when the input graphs are IMOD models, so that IMOD's viewer (3dmod) shows the
   two together.
6. Keep the input data type through the export, on the CPU and the GPU paths.
7. Stop with a clear message whenever a file, or a pairing of files, cannot be read correctly.

## Non-goals

- TIFF output; a folder of single-slice TIFF files as one section; `.csv` or text graphs. The
  folder scan stops listing `.csv` files as graphs.
- MRC modes 3, 4 (complex), 16 (colour), 101 (4-bit) and mode 0 with packed 4-bit data
  (`imodFlags & 16`); Amira `int` and `double` lattices, label fields and compressed lattices:
  refused with a message.
- Converting IMOD models between image frames (subvolume offsets, rotations, flips, binning). IMOD
  does this with `imodtrans -i <volume> in.mod out.mod`, which the reviewer checked handles all of
  them, half-pixel included; the stitcher names that command when a model does not fit.
- Text IMOD models (the output of `imodinfo -a`).
- The ground-truth and score tools: they stay Amira-only.
- Checking image contrast polarity (an existing assumption of the image steps; stated as a limit).
- Any change in tardis_em.

## Anti-goals (a failure even if everything else works)

- **Any change for existing Amira data.** The same input must give the same stitched voxel bytes,
  graph, joins and record as the code before this change. Checks on new formats are not applied to
  Amira-only stacks.
- **Silent fallbacks.** No reading of a damaged file "as far as it goes", no guessed axis order, no
  placeholder pixel size, no graph laid on a volume it was not drawn on.
- **A new required dependency.**

## Constraints

- **Memory:** volumes are read slab by slab, as Amira volumes are since 1.9.0 (`LazyAmiraVolume`).
  IMOD models are small and read whole.
- **The stitcher's frame.** Graph points are `[id, x, y, z]` in Å. In the plane, x = (voxel-centre
  index) × pixel size: the pipeline does not use the volume origin in x and y. In z, the export
  subtracts `Section.origin[2]` to place graph points on the volume's slices. Readers deliver this
  frame. (That the in-plane origin is not used is an existing assumption for Amira data.)
- **Native byte order in memory.** Readers return arrays in this machine's byte order with native
  data types; writers write explicit little-endian types *[review A3]*.
- **CI** runs flake8 and black, without IMOD. Small files made by IMOD are committed as test
  fixtures, so readers are checked against real IMOD output on every run; tests that call IMOD's
  programs skip when IMOD is missing.
- Heavy test outputs go to the external drive.

## Approaches

- **A. A reader and writer per format behind the interface the pipeline already uses (chosen).**
  Volume readers return an object that behaves like `LazyAmiraVolume`; graph readers return the
  same `[N, 4]` array in Å as `read_segmented_points`. The pipeline between them does not change.
- **B. Convert at the door** to Amira in a temporary folder and back. Doubles disk use and time on
  multi-GB volumes and hides the conventions that must be right. Rejected.
- **C. Libraries** (`mrcfile`, `tifffile`, `imodmodel`). Ruled out for MRC by Robert; `imodmodel`
  needs pandas; OpenCV, already a dependency, reads TIFF stacks. Rejected.
- **Within A, the simpler variant (adopted from the review):** IMOD models must already be in the
  paired volume's frame; their MINX record is used only to check this. The first draft converted
  subvolume offsets itself, and the review showed that conversion placed points wrongly without a
  warning (sign of the origin) and gave frames the stitcher refuses (flip flag). Mixed data types,
  mixed Amira and non-Amira volumes, and IMOD models with Amira volumes are refused rather than
  reconciled.

## Design

### Volume readers

One function opens a volume by file type and returns the lazy volume object (shape, data type,
pixel size, origin, Z indexing and slicing, `np.asarray`, `downscale`, and the format it came
from). `Section.open_volume` and `Section.load_volume` call it.

**MRC** (new; port of the tardis_em reader with these fixes):

| tardis_em today | Here |
|---|---|
| Reads the whole file and keeps the last nx·ny·nz values | Data start = 1024 + `next` (the extended-header length); a file shorter than its header says is an error |
| Whole volume in memory | Slab by slab |
| Header read in this machine's byte order | Byte order from the machine stamp at offset 212 (counted from 0): `44 44` or `44 41` little-endian, `11 11` big-endian; any other stamp: try both orders and use the one whose mode and sizes make sense; refuse if both or neither do *[review B3]* |
| Pixel size `xlen / nx` | `xlen / mx`; `mx = 0` counts as no pixel size; a warning when Y or Z spacing differs from X by more than 1% |
| Axis order not read; nz > 2·ny is transposed | `mapc, mapr, maps` = 1, 2, 3 or 0, 0, 0 (IMOD reads the latter as 1, 2, 3) are read as stored; anything else, `mapr = −2` included (IMOD 5.1 itself cannot open such a file), is refused *[review A10, B4]* |
| No row inversion | Rows reversed, as IMOD 5.1 does, when `extType` is FEI1, FEI2, … and the IMOD stamp is absent and `nversion` is a valid MRC2014 version (20140 ≤ nversion < 10 × (current year + 2)) *[review A10]* |
| Origin not read | Read, in IMOD's sign: stored value negated when the IMOD stamp is present and `imodFlags & 4` (IMOD 5.1 writes the MRC2014 sign and sets that flag; checked: stored (100, 50, 20), `header` reports (−100, −50, −20)) *[review A1]*. Used only to check IMOD models; the volume is placed in its index frame |
| Signed bytes guessed from `amin < 0` | With the IMOD stamp (1146047817), bit 0 of `imodFlags` decides; without it, `amin < 0`. Signed bytes are shifted to unsigned 8-bit, as IMOD does on reading and the Amira reader does for `sbyte`. IMOD 5.1 writes 8-bit MRC as signed bytes by default (checked) |
| `TardisError(...)` without `raise`; damaged files cut to fewer slices | Every such case raises an error naming the file and the problem |

Modes read: 0 (8-bit), 1 (signed 16-bit), 2 (float), 6 (unsigned 16-bit), 12 (16-bit float).

**Shape warning.** A volume whose Y size is smaller than its Z size is probably stored with Y as
the beam axis; the log warns and names `clip rotx` *[review B4: a warning, not a refusal, so small
crops still load]*.

**TIFF stack** (new):

- `cv2.imcount(path, flags=cv2.IMREAD_UNCHANGED)` and
  `cv2.imreadmulti(path, start=…, count=…, flags=cv2.IMREAD_UNCHANGED)`, flags always by keyword
  (as a 4th positional argument OpenCV 5.1 takes it for `mats`, and without the flag the range form
  converts 16-bit to 8-bit) *[review A4]*. The page range of one slab is read in one call.
- Types kept: unsigned 8-bit, signed 8-bit (shifted like `sbyte`), signed and unsigned 16-bit,
  float. Anything else (32-bit integer, 64-bit float, colour or multi-channel pages) is refused.
  Pages must share one size and type.
- A file with one page is refused, as is an ImageJ description whose `images=N` differs from the
  page count: ImageJ writes stacks over 4 GB with one directory entry, which would load as one
  slice *[review A4]*.
- **Rows are reversed on reading** *[call]*: TIFF stores the top line first and IMOD puts it at
  y = ny − 1 (checked with `tif2mrc` and `newstack`), so a TIFF reads the same way up as its
  `tif2mrc` conversion and as in 3dmod.
- No pixel size is read from the file; `--pixel-size` is required.

**Downscale with reversed rows:** reverse first, then take every d-th row, so the volume stays
aligned with its graph *[review A9]*.

**Amira** (extended), every fact from the header:

- Data type from the `Lattice { <type> <name> } @1` line: `byte`, `sbyte`, `short`, `ushort`,
  `float`. A label field (name `Labels`, or a `Materials` block) and a file with more than one
  `Lattice` declaration are refused *[review A11]*.
- Byte order and encoding from the first line, for `AmiraMesh` and `Avizo` banners:
  `BINARY-LITTLE-ENDIAN`, `BINARY` (big-endian in Amira) or `ASCII`.
- Compressed lattices (`@1(HxZip,…)`, `@1(HxByteRLE,…)`) are refused with a message.
- The writer states the type in the `Lattice` and `Content` lines and writes little-endian.

### Pixel size *[call, after review A6, A7, B2]*

- Each volume's pixel size comes from its header. A value that is 0, negative or below 2.5 Å counts
  as no calibration for MRC and TIFF: `tif2mrc` writes 1.0 Å when there is none, and binning such a
  file gives 2.0 Å (checked with `newstack -bin 2`); the matching works in fixed lengths in Å, so a
  placeholder would wreck it. Bin-1 cryo data below 2.5 Å are passed with `--pixel-size`.
- `--pixel-size` (Å) is used only where a file has no calibration (TIFF, uncalibrated MRC, IMOD
  models in pixel units without a volume). When it is given and a file has its own calibration that
  differs by more than 1%, the run stops. For Amira files it is ignored with a warning (anti-goal).
- The log lists each section's pixel size and where it came from.

### IMOD models

**Reader** (new): big-endian; `IMOD` `V1.2`; 232-byte header; `OBJT` objects (176 bytes); `CONT`
contours (16 bytes and 12 bytes per point); `MESH` chunks skipped by their vertex and index counts;
other chunks skipped by their size field; `IEOF` ends the file.

- **Microtubules:** objects with open contours (object flag bit 3) that are not scattered points
  (bit 9); contours with at least two points; one contour, one microtubule. `--imod-objects 1,3`
  picks objects by number (from 1, as 3dmod shows them).
- **Frame:** voxel-centre index = x − 0.5, y − 0.5, z as stored (checked against `imodmop`: a point
  at (10.5, 20.5, 5) paints a ball centred on voxel (10, 20, 5), one at (30, 12, 7) on
  (29.5, 11.5, 7)). Å = index × pixel size, with the paired volume's pixel size.
- **The model must already be in the paired volume's frame** *[review E1]*. With a paired MRC or
  TIFF volume the reader stops, naming `imodtrans -i <volume> in.mod out.mod`, when:
  - the flip flag (model flag bit 16) is set *[review A2]*;
  - MINX implies a subvolume offset: start index = (O − ctrans) / cscale is not 0 (within 0.01 of a
    voxel), where O is the volume's origin in IMOD's sign (above);
  - the MINX rotation differs from the volume's current tilt angles by more than 0.01° (a model
    drawn on a volume rotated with `clip rotx` carries (−90, 0, 0), as does the volume);
  - the MINX pixel spacing differs from the volume's header spacing by more than 1%, unless either
    is a placeholder (TIFF files read as 1.0 Å in 3dmod) *[review B2]*;
  - a point lies more than 1 voxel outside the volume (IMOD's own range is 0..N in X and Y and
    −0.5..N − 0.5 in Z) *[review B5]*.
- **An IMOD model with an Amira volume is refused** *[review E3]*: 3dmod cannot open `.am`
  files, so the model cannot have been drawn on that volume. The message says to pair the model with
  the MRC it was drawn on.
- **Without a volume (graphs only):** the flip flag is refused; points are used as stored; pixel
  size from `--pixel-size`, else the model header (`pixsize` with `units`, when units are not
  pixels), else the MINX spacing, with the same placeholder rule; none is an error. The resolved
  pixel size is stored on the section, so the writer can use it.

**Writer** (new): one object, "microtubules", open contours with the contour "wild" flag (bit 4) as
`point2model` sets it, one contour per stitched microtubule; points in the pixel frame of the
stitched volume (x / px + 0.5, y / px + 0.5, z / px); header `pixsize` = pixel size, units Å;
`xmax, ymax, zmax` = volume size; MINX with that spacing, zero translation and rotation. Without a
stitched volume, the pixel size is the sections'. The per-point labels of the Amira graph are not
written.

### Pairing checks *[review A5]*

For every graph–volume pair that involves a new format (an MRC or TIFF volume, or an IMOD model),
the graph's points must lie within the volume's box (index frame, ±1 voxel); otherwise the run
stops and names both files. This catches an Amira graph drawn in a frame that Amira offset by the
MRC origin, which was not checked. Amira–Amira pairs are not checked (anti-goal). An Amira graph
with a TIFF volume also gets a log warning that Amira's row order for TIFF was not checked.

### MRC writer

Streamed slab by slab like `write_amira_volume_streamed`: mode from the data type (0, 1, 2, 6, 12);
8-bit written as signed bytes with bit 0 of `imodFlags` set and `nversion` 20140, as IMOD 5.1
writes them, so IMOD reads back the same 0–255 values and MRC2014 readers read the same contrast
*[call, after review D]*; sampling grid = image size; cell = size × pixel size; axis order 1, 2, 3;
origin 0; minimum, maximum, mean and standard deviation gathered while writing and the header
rewritten at the end; IMOD stamp; little-endian machine stamp `44 44`; one label naming pandorica
and its version.

### Export

- **One data type per stack:** sections of different data types are refused, and so is a stack
  that mixes Amira volumes with MRC or TIFF volumes *[review A8, E2]*. MRC and TIFF volumes may be
  mixed (both give MRC).
- **CPU warp:** as today for 8-bit (scipy `map_coordinates` with uint8 input, so 8-bit output stays
  byte-identical); integer types likewise (scipy rounds to the nearest value and never overflows,
  checked at the 16-bit extremes); 16-bit float is warped as 32-bit float and cast back
  (scipy refuses float16) *[review B1]*.
- **GPU warp:** clamp to the output type's range, lower bound included (today it clamps from 0)
  *[review B6]*; no clamp for float.
- **Which writer:** volume as MRC for MRC or TIFF input, else Amira; graph as IMOD model when every
  section's graph is an IMOD model, else Amira. Files: `stitched_volume.mrc` or `.am`;
  `stitched_model.mod` or `stitched_spatialGraph.am`. The log says which formats were read and
  written and the data type.

### Folder scan

Volumes: Amira lattices, `.mrc`, `.rec`, `.tif`, `.tiff`. Graphs: Amira spatial graphs, `.mod`.
Pairing by file-name stem as today. Two volumes with the same stem (`sec01.mrc` and `sec01.rec`)
are an error; a graph that pairs with no volume is reported in the log *[review D]*. `.csv` is no
longer listed.

### Command line

- `--pixel-size` (Å), as above.
- `--imod-objects`: object numbers to read from IMOD models.

### Tests

- **MRC:** both byte orders; stamps `44 41` and zero; an extended header of odd length; every mode;
  refused modes, packed 4-bit, refused axis orders, axis map 0, 0, 0; FEI inversion with and
  without a valid `nversion`; a short file; slab reads equal the whole read; write and read back;
  the written statistics agree with IMOD's `clip stats` and the header with `header` (skipped
  without IMOD); an IMOD-written signed-byte file; big-endian input comes out native.
- **TIFF:** page ranges; types kept with the flag passed by keyword; int8 shifted; int32, float64
  and colour pages refused; single-page file refused; `images=N` mismatch refused; a TIFF reads the
  same way up as its `tif2mrc` conversion; missing `--pixel-size`.
- **Amira:** 16-bit and float volumes read and written; big-endian 16-bit; an Avizo banner; a field
  name other than `Data`; label field, two lattices and a compressed lattice refused.
- **IMOD, with IMOD as the reference** *[review C]*: committed fixtures made with IMOD's programs;
  pandorica's reading of (model, volume) compared with the coordinates of
  `imodtrans -i <volume> <model>` for: a model on its own subvolume (accepted), the same model with
  the full volume (refused, then accepted after `imodtrans`), a `clip rotx` volume with its model
  (accepted) and with the unrotated volume (refused), a flip-flagged model from `imodtrans -Y -T`
  (refused); a MINX spacing mismatch (refused) and a TIFF placeholder (accepted); two objects (open
  and closed) and a scattered-point object; the half-pixel fixture painted by `imodmop`.
- **IMOD writer:** read back by the reader and by `imodinfo` / `model2point`; an overlay check:
  stitch one section with identity poses, paint the input and output models with `imodmop` onto
  their volumes, and the painted masks must match (skipped without IMOD).
- **Export:** negative 16-bit and float values and values above 255; 16-bit float on the CPU path;
  big-endian input; mixed types refused; downscale with reversed rows and ny not ≡ 1 (mod d); the
  GPU path keeps negative values.
- **Byte identity:** a golden digest of the stitched voxel bytes of a synthetic Amira 8-bit stack,
  recorded with the code before this change, checked by a test (the header line names the version,
  so whole files cannot be compared).
- **Acceptance on real data** (outside CI) *[call on the tolerances]*:
  - the checked stack converted to MRC (pandorica's writer, checked with IMOD's `header` and
    `clip stats`) plus IMOD models (made by IMOD's `point2model` from the graph points in pixels;
    the half-pixel rule is pinned independently by the `imodmop` fixture) gives the same joins and
    poses as from Amira; any join that differs is explained;
  - converted to 16-bit (values × 257) it gives the same joins, poses within 0.01 pixel and 0.001°
    (the image steps quantise to 8 bits along the way, so exact float equality is not expected),
    and a stitched volume within 129 grey levels of the 8-bit one × 257 on the CPU path;
  - the Amira output of the new code has the same voxel bytes as before this change.

### Documentation

CHANGELOG (1.11.0 block, *✨ New*), the top README's input description, the stitcher README,
`HOW_IT_WORKS.md` (loading and export), the workflow page (steps 1 and 10), the stitch map, and the
limits: Amira's TIFF row order unchecked; contrast polarity not checked; IMOD models must be in the
paired volume's frame (`imodtrans -i`).

## Left to the builder

- Module and function names within `pandorica/io/`.
- How each IMOD fixture is made with IMOD's programs.
- Wording of messages and log lines.
