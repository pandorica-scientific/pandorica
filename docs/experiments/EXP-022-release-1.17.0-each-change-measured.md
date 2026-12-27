# EXP-022 — 1.17.0: each change measured alone, and inputs unlike the test stacks

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-21 to 2026-12-22
- **Status:** done. Built into pandorica 1.17.0, which also carries the never-published 1.16.0
  (the fixes from the first shared cases).
- **Data kind:** real and simulated. Real: the test stacks (one with a reviewed set of joins),
  stitched with `--refine-tracks`, and the cases that users shared with `--share`, rerun from
  their bundles. Simulated: 30 altered copies of a small demo specimen (three sections of
  640 × 640 pixels at 25 Å, 149 microtubules across each cut) whose true poses and joins are
  known.
- **Code:** branch `release/1.17.0`, commit `c9e8dbb` (1.16.0) and the working tree after
  it; every check ran on a frozen copy of the package taken when it started. Machine: Apple M1 Pro,
  10 cores, 32 GB; data on a spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (`quickcheck.py`, `LEDGER.md`), `scratch-workspace/robustness/`
  (`matrix.py`, `outcheck.py`) and other folders of surveys and graph-only runs.

## Question

The maintainer went through the stitcher's fixed numbers one by one and marked those that should be
derived from each stack's own images or microtubules. His rule for the work: measure every change on
its own; keep a change that makes no stitch worse; leave one that makes any stitch worse as a patch
for his decision. Which derived numbers hold up? Then, after a run stopped on sections of different
sizes: which other inputs, unlike the test stacks, break the stitcher?

## Setup

- **The check of one change.** The change is built alone on top of the last kept state and run on
  one of two tiers. The quick tier: three test stacks stitched with `--refine-tracks`, and one
  shared case replayed up to the fill. The full tier (several times longer): those plus the
  largest test stack and the other shared cases, so every test stack stitched and every shared
  case replayed. A change marked quick below was checked alone on the quick tier only; it was
  then part of every later full run of the kept state. Measured per seam: how well the two faces
  agree as the export aligns them (normalised cross-correlation), the median gap between joined
  tips, the joined pairs, the warp and fill outcome; on the checked stack the joins against the
  reviewed truth (F1). A seam counts as better or worse when its faces' agreement changes by more
  than 0.005. Verdicts: IDENTICAL (every output the same, byte for byte), SAME, BETTER, MIXED
  (some seams better, some worse), WORSE. The first full run of the unchanged 1.16.0 came out
  IDENTICAL, which tested the check itself.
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
| Warp smoothing chosen by cross-validation also past 500 | BETTER (quick) | kept: the faces agree better at a seam, and a fill that failed now passes |
| A rescue keeps a stretch only where it predicts held-out joins better | IDENTICAL | kept |
| Join decision's neighbourhood width chosen per cut from left-out offsets | MIXED: a few more seams better than worse, a tiny mean gain | kept by the maintainer; the checked stack keeps nearly all of its correct joins |
| Fill tolerance from the matches' own spread | SAME (quick), then lost a fill on the full tier | dropped: false matches inflate the spread |
| Refused warp refitted without the disputed joins (two forms) | MIXED: more worse than better | dropped: the fill does better from the pose alone |
| Join search's refit warp starts at the cross-validated smoothing | MIXED: about as many worse as better, again after the neighbourhood change | flagged, not built in |
| Final warp's tangent weight chosen by held-out tangents | MIXED, evenly | flagged: the held-out score barely moves with the weight |
| Fill's warp starts at the cross-validated smoothing | WORSE: none better, some worse | dropped |
| Image stretch kept only where it predicts held-out matches (against a similarity; against rotation and shift) | MIXED (quick); MIXED | dropped |
| Decision model's tail weight fitted per cut | MIXED; the checked stack lost a few correct joins | dropped: on simulated joins with known tails the fit is biased |
| Fill peak bar, rescue adoption by a count test, twist cap 1.0, image-shift gate from a decoy | MIXED, WORSE, MIXED, MIXED (quick) | dropped |
| Outlier weight of the Coherent Point Drift (CPD) rotation search estimated by expectation-maximisation | not run: collapses to 0.01 with half the points decoys | dropped |

Measured and left as they are: the direction window, the fill's outlier score (false matches
score far above the limit 3.0, good ones below it), at least four joins for a warp (no cut ends
with one to three).

### Inputs unlike the test stacks

These are the altered copies of the demo specimen.

| Input | 1.15.0 | 1.17.0 |
|---|---|---|
| Sections of slightly different sizes | stops: "operands could not be broadcast" | right |
| A later section larger than the first | 2% of it cut off | whole |
| A section binned 2× (50 Å beside 25 Å) | stops in OpenCV | right: resampled; output 0.99 |
| A section of 240 of 640 pixels | stops in OpenCV | runs; first cut right, the cut to the larger section after it "not joined" |
| One NaN pixel; a NaN border | off by 78° at the cut, marked joined; off by 148° | right |
| Amira volume cropped in Amira (its own x, y origin) | no cut joined | right |
| Pixel size 30 Å beside 25 Å | stops | right: resampled; its output against the truth 0.98 |
| Pixel size 25.5 Å beside 25 Å | pose 174 Å off; output 0.09 | pose 11 Å off; output 0.97 |
| Amira volume with Z spacing 1.3 × x | 149 microtubules cut at the volume's top | right: Z resampled; output 0.98 |
| One section with inverted contrast | off by 176° at the first cut, marked joined; 0 of 149 joins right | found and read flipped: pose 10 Å off, 149 of 149, output equal to the normal copy's (0.98) |
| Floating point with negative values | off by 148° | right |
| A thinner middle section | second cut not joined | right |
| 16-bit, TIFF, Amira, empty outer slices, two sections, a section without a graph, graphs only | right | right |
| Mixed data types; a graph that fits an MRC only through its header origin | clear stop | clear stop |

Still not handled: a small section followed by a much larger one. The matching cells sit on the
small face, so that cut ends "not joined" with a flag, not wrong.

The real data hold none of these inputs, so on them the fixes changed nothing. A survey of the
real faces found that none leans bright: the dense matter is dark on every face that could be
measured, and a few faces are too uniform to measure. So no real section was ever stored
inverted, and the contrast check has never acted on real data. Flipping a section of a checked
stack clearly lowers the image match at its cut; flipping the inverted demo section raises it
from 420 to 3,734.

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
| Stacks without volumes kept the old fixed jog limit (the fitted spread was never passed there) | both paths take the spread from one helper | IDENTICAL; stacks without volumes: graphs and joins the same on all test stacks |
| The jog is measured before the warp, the spread after it, so a well-warped cut could refuse a right join | the limit never below 2 spacings, the old fixed limit | IDENTICAL |
| The shift vote's tie-break pulls the shift up to a bin and a half to one side (140 Å on a test) | the vote-weighted centre of the winning 3 × 3 block: **not shipped** | WORSE: one fill of a shared case lost, the test stacks unchanged; flagged for the maintainer |
| A flipped section was mirrored about its data type's range, so 12-bit data in a 16-bit file came back near white | mirrored with the exact inversion constant (0, 255, 4095, 65535 …) nearest the stack's grey level; a first fix matched the level freely, which the fourth reviewer showed turns old padding into dark data | IDENTICAL; on altered copies (12-bit data in a 16-bit file inverted as 4095 − v; decimal data inverted as −v) the flipped section's median grey value 64,627 → 3,187, the others 3,184 and 3,185 (c = 4095; a negation for the decimal copy, 255 for the 8-bit one); poses and joins right in all |
| A shared case kept a flipped section's stitched-volume parts unflipped | the export's planes reach the bundle as the stitch read them | a test |
| Voxels taller than wide were only noted, though a wrong z spacing in a header stretches the section | a warning with the thickness both ways and the graph's span, naming `--force-pixel-size` | IDENTICAL |
| The contrast check read each face twice (on a spinning disk) | once | IDENTICAL |
| Code no run reaches: parameters, fields and helpers, and history in comments and docs | removed | IDENTICAL |

### The second review

With the pull request open, three more fresh reviewers on another model read the whole branch again: the
pipeline, the inputs, and the documents against the code. Each fix has a test that failed first;
each that could change an output had its own full check against the kept state.

| Finding | Fix | Check |
|---|---|---|
| The face fit gives a joined pair lying near the face (rising less than 1 in 4) the capped slope, 4:1, in a direction set by the sign of its tiny z part; such a pair also weighs about 100 times a slanted one in the share fit (on a test, a few of them pulled a cut's share from 1 to 0.64) | the share fitted only on the slanted pairs (the others still moved): **not shipped** | MIXED: about as many seams agree better as worse, most where a fill was switched on or off; the checked stack's joins the same; dropped by the maintainer |
| (the same) | such a pair keeps its tips (slope 0), which also takes it out of the share fit: **not shipped** | MIXED, mostly worse: clearly more seams worse than better (worse agreement, longer tip gaps), on every test stack; the checked stack's joins the same. On real data the capped slope does better than none; dropped by the maintainer |
| An Amira graph drawn from its volume's first voxel, not at the BoundingBox origin, lost every microtubule as outside the volume (1.15.0 loaded it) | the placement that fits more points is taken, with a note; a section that loses more than half its microtubules gets a warning | IDENTICAL, with the clean-ups below (one full check): the real data hold none of these inputs; a test on each |
| A coordinate that is not a number removed its whole microtubule and wrote NaN into the record | the point is dropped on its own | as above |
| How far points lay outside was counted in x's spacing, plus half a voxel | in voxels of each axis, past the face (`voxels_beyond`) | as above |
| An MRC whose z spacing put the graph outside stopped with no fix named; the warning about voxels that are not cubes compared z with x only | the message names `--force-pixel-size` when cubes fit; the warning names the axis that differs | as above |
| A flipped half-precision volume: 65535 overflowed, and 4095 and up are not held exactly | only constants the type holds exactly (0 to 1023), the flip kept finite | as above |
| The vote gate passes on two unrelated faces too | its docstring says so; what decides is the margins after it | no code change |
| The jog limit can only allow longer jogs than the fixed one | the documents say so | no code change |
| Tests that could not fail (a bound four times the value, `joined >= 0`, a planted shift on a bin edge, sizes on a rounding tie, a patch to a removed rule) | tightened | the suite |
| Code no run reaches, a fallback for records no run writes, jargon in the command-line help, and stale or missing statements in the documents | removed or fixed | as above |

### 1.15.0 against 1.17.0

The two faces agree better at about 88% of the seams and worse at about 5%; the checked stack's
F1 0.940 → 0.942.

## What was not shipped

The flagged and dropped changes above stay as patches in `scratch-workspace/quickcheck/flagged/` and
`dropped/`. Three proposals wait for the maintainer: choosing the fill's smoothing by its gain on
the held-out half of the face; keeping a fill only in the regions where it helps (at one cut a fill
raises the whole face's agreement while it spoils one quarter of it); and an image check on a
shift-vote rescue at a cut that is not joined (such a move can put the pose far off for a part of
the ends matched). The maintainer dropped both face-fit fixes of the second review (the capped slope
stays; patches in `dropped/`). From the second review, also for the maintainer: the shift vote's
gate, which two unrelated faces also pass (what decides is the margins after it; it goes with the
image check on a shift-vote rescue above); and the jog limit, which can only allow longer jogs than
the fixed one did.
