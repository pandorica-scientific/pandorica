# EXP-012 — The later 1.11.0 additions on four stacks (shipped in 1.12.0)

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): binary graph output, Avizo and big-endian binary
  graphs read, ASCII Amira volumes slab by slab, image-fill settings that follow the pixel size,
  the image-fill outcome count, `--force-pixel-size`, the loading options in the record, and the
  crossing-repair fix.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å).
- **Code:** commit `f2df349` on branch `release/1.11.0` (base `9fe7665`). Scripts (local, not in
  git): `scratch-workspace/exp012/` (`run.sh`, `run2.sh`, `runner.py`, `compare.py`,
  `compare2.py`, `move_new.py`, `ascii_check.py`, `make_wrongpx.py`, `RESULTS.md`); outputs on the
  external drive under `pandorica_data/scratch-workspace/exp012/`.

## Question

Do the additions change only what they should? The design set these anti-goals: the 23.2 Å stacks
keep their stitched volume and graph; the binary graph loses nothing; the ASCII reader equals the
whole-file read and never reads past a short file quietly; `--force-pixel-size` never rescales an
Amira graph; nothing falls back silently. And what do the image-fill change on the 25.72 Å stacks
and the crossing-repair fix do?

## Setup

Four builds: `base` (`9fe7665`); `new` (the additions, before the code review's fixes); `uncoff`
(`new` with the one-line crossing-repair fix taken out, scratch only); `fixed` (after the review's
fixes, the committed code). Every run: `pandorica stitch`, CPU export, 4 workers; with images at
downscale 2; graphs-only runs from folders holding only the graphs. A wrapper counted the moving
tips that `uncross_pairs` gave to more than one pair.

## Result

### 1. Nothing changes where nothing should

`uncoff` against `base`:

- Stitched voxels identical on the curated stack and MaleMeiosis (digest of the data section).
- The binary graph read back equals the base text graph (points, vertices, every field as 32-bit
  floats) on the curated stack and MaleMeiosis on both paths, and on FemalePN and Monopoles
  without images.
- Joins identical on every stack and path compared.

The log count of before was wrong: on MaleMeiosis `base` printed "2/4 interfaces filled" for the
same voxels that the new code reports as "1/4 interfaces filled (1 too few matches, 2 refused by
the guard)". An interface with too few matches was counted as filled.

The review's fixes (`fixed` against `new`) change nothing on real data: the curated stack and
FemalePN, both with images, give identical voxels, graph points and joins.

### 2. The crossing-repair fix

| Stack, path | Moving tips given to two pairs (of all search pairs) | Joins gained / lost |
|---|---|---|
| curated, images | 5 → 0 (3,829) | 0 / 0 |
| curated, graphs only | 11 → 0 (8,104) | 0 / 0 |
| MaleMeiosis, images | 0 → 0 (3,246) | 0 / 0 |
| MaleMeiosis, graphs only | 5 → 0 (5,839) | 2 / 3 |
| FemalePN, images / graphs only | 0 → 0 (627 / 608) | 0 / 0 |
| Monopoles, images | 47 → 0 (55,899) | 1 / 0 |
| Monopoles, graphs only | 56 → 0 (56,945) | 1 / 2 |

The curated score is the same with and without the fix (images: F1 0.940, 1,207 correct, no wrong
partner; graphs only: F1 0.941). The changed joins on the other stacks cannot be scored.

### 3. The binary graph

Sizes: curated 6,965,486 → 1,581,962 bytes (4.4 times smaller), MaleMeiosis 5,460,591 →
1,240,134, Monopoles (graphs only) 44,965,514 → 10,176,176. The writer uses Amira's own layout
(`# Data section follows`, `@1`, the data, a newline before each later marker and after the last
block), checked against a graph Amira wrote. Whether Amira opens the stitched graph was not
checked here.

### 4. The image fill on the 25.72 Å stacks

Settings: resolution step 4, 9 slices, window and search 58, mask 22, 16 × 16 cells (23.2 Å: 4,
10, 64, 64, 24, as before).

| Stack | Filled | Others | Fill time (base) |
|---|---|---|---|
| FemalePN | 2 of 4 (cuts 2-3, 4-5) | 2 refused by the guard | 6.4 s (6.7 s) |
| Monopoles | 1 of 10 (cut 8-9) | 9 refused by the guard | 257 s (246 s) |

Base filled FemalePN cuts 1-2 and 2-3 and Monopoles cuts 6-7, 7-8 and 8-9. How far the fill moves
the two faces against each other, measured against a no-fill build of the same code (median and
90th percentile, nm): FemalePN cut 2-3 14.9 and 25.8, cut 4-5 15.0 and 170.3, cut 3-4 1.2 and 1.6,
cut 1-2 0.1 and 0.2; Monopoles cut 8-9 0.1 and 3.5, every other cut 0.1 or less. Values above
about 120 nm are at the limit of the check's search, so at least that large.

A tenth of the matched patches at FemalePN cut 4-5 move by at least 120 nm. *Corrected and
resolved in EXP-013:* with a search wide enough to see the largest moves, a fifth move 120 nm or
more (median 18 nm, 90th percentile 193 nm, largest 297 nm), the fit went through 5 false
matches, and the fill damaged the cut; it is now refused. With no ground truth,
whether that corrects or damages the cut is not known. The spike before the design found that
settings 10% apart change which cuts the guard accepts, whatever the scaling rule.

### 5. ASCII volumes, slab by slab

Curated section 06 (2048 × 2048 × 92, bytes) written as ASCII: 1,511,645,493 bytes (binary:
385,878,407). Every slice, and both faces at downscale 4, read equal to the binary file. The first
read scans the file once in 72 s, as long as one whole-file read (71.9 s); after it, 3 slices take
2.3 s, the top faces at downscale 4 2.3 s, and the whole volume at downscale 2 35.7 s. Peak memory
of a process that scans and then reads the faces and the downscale-2 volume: 97.5 MB, against
421.6 MB for the whole-file read.

### 6. `--force-pixel-size`

The curated stack as 8-bit MRC with every header set to 20 Å (true: 23.2 Å) and its Amira graphs in
true Å. With `--force-pixel-size 23.2`: 1,343 joins, identical to EXP-011's run of the same stack
with true headers; stitched voxels and graph points identical; output pixel size 46.4 Å at downscale
2 in both. The record keeps `load_options: {force_pixel_size: 23.2}`, and the log notes "header
20 Å replaced by --force-pixel-size 23.2 Å" for each file. Without the option the run stops at
loading: the graph's points lie outside the volume.

### 7. What the code review found

A fresh review of the whole change found one critical problem, measured on synthetic stacks. The
scaled settings keep the window and search near 64 face pixels, so a face narrower than one window
and its search on both sides gives cells outside the face. That happens with a small field of view
at fine pixels: 2048 pixels of 4 Å got an accepted warp that moved the section by up to 525 nm, and
8 Å made the run stop with an OpenCV error. Fixed: the block matcher places cells only where a
window and its search fit, and such a face gets no fill, named in the log ("too small for the
window"). None of the four stacks is affected (fields of view of 4.75 and 10.5 µm; the fill needs
about 2.4 µm). Also fixed from the review: a placeholder pixel size (under 2.5 Å) uses the tuned
settings; text in an ASCII lattice that is not a number names the file; the slice-offset cache is
keyed by the layout too; the binary graph uses Amira's exact layout.

## Conclusion

No anti-goal is broken. The 23.2 Å stacks' output does not change; the binary graph reads back
equal everywhere and is 4.4 times smaller; the ASCII reader equals the binary read at a fifth of the
memory; `--force-pixel-size` reproduces the run with true headers and leaves Amira graphs as they
are; the crossing repair no longer gives one tip to two pairs, without changing a curated join.
Open: whether Amira opens the binary graph, and whether the large fill movement at FemalePN cut 4-5
helps. Small fields of view at fine pixels get no image fill; whether to shrink the window there
instead is open.
