# EXP-012 — The later 1.11.0 additions on the test stacks (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): binary graph output, Avizo and big-endian binary
  graphs read, ASCII Amira volumes slab by slab, image-fill settings that follow the pixel size,
  the image-fill outcome count, `--force-pixel-size`, the loading options in the record, and the
  crossing-repair fix.
- **Data kind:** real: test stacks, one of them checked by hand. Some had the pixel size the
  settings were tuned at (23.2 Å), some a larger one.
- **Code:** commit `f2df349` on branch `release/1.11.0` (base `9fe7665`). The scripts are local and
  not in git.

## Question

Do the additions change only what they should? The design set these anti-goals: the stacks at the
tuned pixel size keep their stitched volume and graph; the binary graph loses nothing; the ASCII
reader equals the whole-file read and never reads past a short file quietly; `--force-pixel-size`
never rescales an Amira graph; nothing falls back silently. And what do the image-fill change on the
stacks with the larger pixel size and the crossing-repair fix do?

## Setup

Four builds: `base` (`9fe7665`); `new` (the additions, before the code review's fixes); `uncoff`
(`new` with the one-line crossing-repair fix taken out, scratch only); `fixed` (after the review's
fixes, the committed code). Every run: `pandorica stitch`, CPU export, 4 workers; with images at
downscale 2; graphs-only runs from folders holding only the graphs. A wrapper counted the moving
tips that `uncross_pairs` gave to more than one pair.

## Result

### 1. Nothing changes where nothing should

`uncoff` against `base`:

- Stitched voxels identical on the stacks at the tuned pixel size (digest of the data section).
- The binary graph read back equals the base text graph (points, vertices, every field as 32-bit
  floats) on every stack tried, with and without images.
- Joins identical on every stack and path compared.

The log count of before was wrong: for the same voxels `base` reported more filled interfaces than
the new code, which names the others ("too few matches", "refused by the guard"). An interface with
too few matches was counted as filled.

The review's fixes (`fixed` against `new`) change nothing on real data: the two stacks tried, both
with images, give identical voxels, graph points and joins.

### 2. The crossing-repair fix

Before the fix a few moving tips were given to two pairs, on three of the test stacks, among many
thousands of search pairs; after it none is. On the checked stack no join changes, with images or
without. On the stacks that cannot be scored, a few joins changed (one to three at most, gained and
lost), only on the graphs-only path and on the largest stack with images.

The checked stack's score is the same with and without the fix (images: F1 0.940, no wrong partner;
graphs only: F1 0.941).

### 3. The binary graph

The binary graph is about 4.4 times smaller than the text graph, with the same ratio on the stacks
tried. The writer uses Amira's own layout (`# Data section follows`, `@1`, the data, a newline
before each later marker and after the last block), checked against a graph Amira wrote. Whether
Amira opens the stitched graph was not checked here.

### 4. The image fill at a larger pixel size

The settings follow the pixel size: at the reference 23.2 Å they are as before, and at a larger
pixel size the resolution step, the slice count, the window, the search, the mask and the cell grid
are scaled.

On the stacks with the larger pixel size the new settings filled fewer cuts than `base`: most
cuts were refused by the guard, only a few were filled, and the run time of the fill was about the
same as `base`. How far the fill moves the two faces against each other was measured against a
no-fill build of the same code: at most cuts it is small, at a few it is large. The largest moves
are at the limit of the check's search (about 120 nm), so they are at least that large.

At one of those cuts many of the matched patches move that far. *Corrected and resolved in EXP-013:*
with a search wide enough to see the largest moves, even more of them do, the fit went through a few
false matches, and the fill damaged the cut; it is now refused. With no ground truth, whether that
corrects or damages the cut was not known at the time of this experiment. The spike before the
design found that settings 10% apart change which cuts the guard accepts, whatever the scaling rule.

### 5. ASCII volumes, slab by slab

One section written as ASCII is about four times the size of the binary file. Every slice, and both
faces at downscale 4, read equal to the binary file. The first read scans the file once, in as long
as one whole-file read; after it, a few slices and the top faces at downscale 4 take a few seconds,
and the whole volume at downscale 2 about half the scan time. Peak memory of a process that scans
and then reads the faces and the downscale-2 volume is about a fifth of that of the whole-file read.

### 6. `--force-pixel-size`

One stack was written as 8-bit MRC with every header set to a wrong pixel size and its Amira graphs
in true Å. With `--force-pixel-size` set to the true value, the joins are identical to EXP-011's run
of the same stack with true headers; stitched voxels and graph points are identical, and the output
pixel size is the same at downscale 2. The record keeps `load_options: {force_pixel_size: ...}`, and
the log notes "header ... replaced by --force-pixel-size ..." for each file. Without the option the
run stops at loading: the graph's points lie outside the volume.

### 7. What the code review found

A fresh review of the whole change found one critical problem, measured on synthetic stacks. The
scaled settings keep the window and search near 64 face pixels, so a face narrower than one window
and its search on both sides gives cells outside the face. That happens with a small field of view
at fine pixels: 2048 pixels of 4 Å got an accepted warp that moved the section by up to 525 nm, and
8 Å made the run stop with an OpenCV error. Fixed: the block matcher places cells only where a
window and its search fit, and such a face gets no fill, named in the log ("too small for the
window"). None of the test stacks is affected. Also fixed from the review: a placeholder pixel size
(under 2.5 Å) uses the tuned settings; text in an ASCII lattice that is not a number names the file;
the slice-offset cache is keyed by the layout too; the binary graph uses Amira's exact layout.

## Conclusion

No anti-goal is broken. The output at the tuned pixel size does not change; the binary graph reads
back equal everywhere and is 4.4 times smaller; the ASCII reader equals the binary read at a fifth
of the memory; `--force-pixel-size` reproduces the run with true headers and leaves Amira graphs as
they are; the crossing repair no longer gives one tip to two pairs, without changing a checked join.
Open: whether Amira opens the binary graph, and (at the time) whether the large fill movement at one
cut helps; EXP-013 answers that it damages the cut. Small fields of view at fine pixels get no image
fill; whether to shrink the window there instead is open.
