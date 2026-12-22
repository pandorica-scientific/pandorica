# EXP-022 — 1.17.0: each change measured alone, and inputs unlike the test stacks

- **Date:** 2026-12-21 to 2026-12-22
- **Status:** done. Built into pandorica 1.17.0, which also carries the never-published 1.16.0
  (the fixes from the first four shared cases).
- **Data kind:** real and simulated. Real: the curated stack (23.2 Å, 1,226 reviewed joins),
  MaleMeiosis (23.2 Å), FemalePN and Monopoles (25.72 Å), stitched with `--refine-tracks`, and
  four cases that users shared with `--share` (79 cuts), rerun from their bundles. Cases are named
  by number only. Simulated: 30 altered copies of a small demo specimen (three sections of
  640 × 640 pixels at 25 Å, 149 microtubules across each cut) whose true poses and joins are known.
- **Code:** branch `fix/user-cases-2026-12`, commit `8dd1dc5` (1.16.0) and the working tree after
  it; every check ran on a frozen copy of the package taken when it started. Machine: Apple M1 Pro,
  10 cores, 32 GB; data on an external spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (`quickcheck.py`, `LEDGER.md`), `scratch-workspace/user-cases-eval/`
  (case replays), `scratch-workspace/robustness/` (`matrix.py`, `outcheck.py`),
  `scratch-workspace/px-contrast/` (surveys, graph-only runs).

## Question

The maintainer went through the stitcher's fixed numbers one by one and marked those that should
be derived from each stack's own images or microtubules. His rule for the work: measure every
change on its own; keep a change that makes no stitch worse; leave one that makes any stitch worse
as a patch for his decision. Which derived numbers hold up? Then, after a user's run stopped on
sections of different sizes: which other inputs, unlike the test stacks, break the stitcher?

## Setup

- **The check of one change.** The change is built alone on top of the last kept state and run on
  the full tier: the four test stacks stitched, and the four cases replayed. Measured per seam: how
  well the two faces agree as the export aligns them (normalised cross-correlation), the median gap
  between joined tips, the joined pairs, the warp and fill outcome; on the curated stack the joins
  against the reviewed truth (F1). A seam counts as better or worse when its faces' agreement
  changes by more than 0.005. Verdicts: IDENTICAL (every output the same, byte for byte), SAME,
  BETTER, MIXED (some seams better, some worse), WORSE. The first full run of the unchanged 1.16.0
  came out IDENTICAL, which tested the check itself.
- **Inputs unlike the test stacks.** Each altered copy is stitched and checked three ways: the
  poses against the true ones, the joins against the true pairs, and the stitched volume itself
  (each section whole on the canvas, its middle slice compared with the section's own file placed
  by the true pose, and the graph on dark microtubule lumens). Each copy ran with 1.15.0, with the
  branch before the input fixes, and with the final code.

## Results

### The fixed numbers (full tier unless marked quick)

| Change | Verdict | Decision |
|---|---|---|
| `allow_scale`, `lambda_scale` removed (a per-section scale nothing turned on) | IDENTICAL (quick) | kept |
| Block-match texture test relative to each face's own pixel noise, not 5 grey values | IDENTICAL (quick) | kept; 16-bit and 0–1 faces now match |
| Near-vertical jog limit from the join decision's fitted offset spread | IDENTICAL (quick) | kept |
| Warp smoothing chosen by cross-validation also past 500 | BETTER (quick) | kept: curated 07→08 faces 0.131 → 0.152; a case 4 fill now passes |
| A rescue keeps a stretch only where it predicts held-out joins better | IDENTICAL | kept |
| Join decision's neighbourhood width chosen per cut from left-out offsets | MIXED: 16 better, 13 worse | kept by the maintainer: mean +0.0009; curated keeps 1,199 of 1,201 correct joins |
| Fill tolerance from the matches' own spread | SAME (quick), then lost a case 2 fill on the full tier | dropped: false matches inflate the spread (14.4 px against 1.8) |
| Refused warp refitted without the disputed joins (two forms) | MIXED: 1 better, 5 worse; 1 better, 2 worse | dropped: the fill does better from the pose alone |
| Join search's refit warp starts at the cross-validated smoothing | MIXED: 21 better, 16 worse; again 19/23 after the neighbourhood change | flagged, not built in |
| Final warp's tangent weight chosen by held-out tangents | MIXED: 8/6, then 5/6 | flagged: the held-out score barely moves with the weight |
| Fill's warp starts at the cross-validated smoothing | WORSE: 0 better, 2 worse | dropped |
| Image stretch kept only where it predicts held-out matches (against a similarity; against rotation and shift) | MIXED (quick); MIXED 9/11 | dropped |
| Decision model's tail weight fitted per cut | MIXED: 10/16, curated correct 1,201 → 1,197 | dropped: on simulated joins with known tails the fit is biased |
| Fill peak bar, rescue adoption by a count test, twist cap 1.0, image-shift gate from a decoy | MIXED, WORSE, MIXED, MIXED (quick) | dropped |
| CPD outlier weight estimated by EM | not run: collapses to 0.01 with half the points decoys | dropped |

Measured and left as they are: the direction window (150/1,000 Å gives 6.17° between the tips of a
true join, the best pair 5.54°), the fill's outlier score (false matches 16–22, good ones at most
1.87, limit 3.0), at least four joins for a warp (no cut ends with one to three).

### Inputs unlike the test stacks

| Input | 1.15.0 | 1.17.0 |
|---|---|---|
| Sections of slightly different sizes | stops: "operands could not be broadcast" (the user's report) | right |
| A later section larger than the first | 2% of it cut off | whole |
| A section binned 2× (50 Å beside 25 Å) | stops in OpenCV | right: resampled; output 0.99 |
| A section of 240 of 640 pixels | stops in OpenCV | runs; first cut right, the cut to the larger section after it "not joined" |
| One NaN pixel; a NaN border | cut 78° off, marked joined; 148° off | right |
| Amira volume cropped in Amira (its own x, y origin) | no cut joined | right |
| Pixel size 30 Å beside 25 Å | stops | right: resampled; its output against the truth 0.98 |
| Pixel size 25.5 Å beside 25 Å | pose 174 Å off; output 0.09 | pose 11 Å off; output 0.97 |
| Amira volume with Z spacing 1.3 × x | 149 microtubules cut at the volume's top | right: Z resampled; output 0.98 |
| One section with inverted contrast | first cut 176° off, marked joined; 0 of 149 joins right | found and read flipped: pose 10 Å off, 149 of 149, output equal to the normal copy's (0.98) |
| Floating point with negative values | 148° off | right |
| A thinner middle section | second cut not joined | right |
| 16-bit, TIFF, Amira, empty outer slices, two sections, a section without a graph, graphs only | right | right |
| Mixed data types; a graph that fits an MRC only through its header origin | clear stop | clear stop |

Still not handled: a small section followed by a much larger one. The matching cells sit on the
small face, so that cut ends "not joined" with a flag, not wrong.

The real data hold none of these inputs. Every test stack and case has one pixel size and cubic
voxels; no Amira volume has an x, y origin; no cut is one where the image step gave up (the fewest
agreeing patches is 13%, the limit 12%). All 210 faces of the test stacks and cases are dark-tailed
(dense matter dark; grey-value asymmetry −0.37 to −0.16, skew −1.48 to −0.50), so no section was
ever stored inverted. Flipping a section of the curated stack lowers the image match at its cut
by 17–78%; flipping the inverted demo section raises it from 420 to 3,734.

The input fixes together: IDENTICAL on the full tier. Removing the code behind switches nothing
turned on: IDENTICAL. One pixel size for the stack: IDENTICAL. The contrast check: IDENTICAL. On the
30 altered copies the last two changed only the copies they were made for.

### The release review

Three reviewers read the branch before release (the pipeline, the inputs, the docs), each fresh
to it, and a fourth read the fixes. What they found, and each fix's check (one full check per
fix, in order: the leftovers with the graph-only jog spread, the jog floor, the input fixes, the
vote):

| Finding | Fix | Check |
|---|---|---|
| The package did not import on Python 3.11 to 3.13 (an annotation 3.14 reads lazily) | quoted | the suite passes on 3.11 |
| Stacks without volumes kept the old fixed jog limit (the fitted spread was never passed there) | both paths take the spread from one helper | IDENTICAL; stacks without volumes: graphs and joins the same on all four |
| The jog is measured before the warp, the spread after it, so a well-warped cut could refuse a right join | the limit never below 2 spacings, the old fixed limit | IDENTICAL |
| The shift vote's tie-break pulls the shift up to a bin and a half to one side (140 Å on a test) | the vote-weighted centre of the winning 3 × 3 block: **not shipped** | WORSE: one shared-case fill lost (faces agree 0.066 → 0.043), the test stacks unchanged; flagged for the maintainer |
| A flipped section was mirrored about its data type's range, so 12-bit data in a 16-bit file came back near white | mirrored with the exact inversion constant (0, 255, 4095, 65535 …) nearest the stack's grey level; a first fix matched the level freely, which the fourth reviewer showed turns old padding into dark data | IDENTICAL; on altered copies (12-bit data in a 16-bit file inverted as 4095 − v; decimal data inverted as −v) the flipped section's median grey value 64,627 → 3,187, the others 3,184 and 3,185 (c = 4095; a negation for the decimal copy, 255 for the 8-bit one); poses and joins right in all |
| A shared case kept a flipped section's stitched-volume parts unflipped (241 grey levels off) | the export's planes reach the bundle as the stitch read them | a test |
| Voxels taller than wide were only noted, though a wrong z spacing in a header stretches the section | a warning with the thickness both ways and the graph's span, naming `--force-pixel-size` | IDENTICAL |
| The contrast check read each face twice (on a spinning disk) | once | IDENTICAL |
| Code no run reaches: parameters, fields and helpers, and history in comments and docs | removed | IDENTICAL |

### 1.15.0 against 1.17.0

The two faces agree better at 89 of the 101 seams (22 of the test stacks, 79 of the cases) and
worse at 5; curated F1 0.940 → 0.942.

## What was not shipped

The flagged and dropped changes above stay as patches in `scratch-workspace/quickcheck/flagged/`
and `dropped/`. Three proposals wait for the maintainer: choosing the fill's smoothing by its gain
on the held-out half of the face; keeping a fill only in the regions where it helps (case 1, cut
7→8: the fill raises the whole face 0.020 → 0.075 while it spoils the top-right quarter); and an
image check on a shift-vote rescue at a cut that is not joined (case 3: one such move put the pose
0.7 µm off on 21% of ends matched).
