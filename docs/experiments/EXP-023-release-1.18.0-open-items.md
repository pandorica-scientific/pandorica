# EXP-023 — 1.18.0: the items left open in 1.17.0, each measured

- **Date:** 2026-12-22
- **Status:** done. Two changes kept for 1.18.0: the fill is held at zero where it does harm
  (better), and the shift vote's centre (worse by one fragile fill; kept at the maintainer's
  decision). One flagged for the maintainer (the pins held exactly); the rest investigated and
  left as they are, with the reasons below.
- **Data kind:** real. The four test stacks (the curated stack and MaleMeiosis at 23.2 Å,
  FemalePN and Monopoles at 25.72 Å), stitched with `--refine-tracks`, and the four cases that
  users shared with `--share`, rerun from their bundles (101 seams in all). Cases are named by
  number only; a cut is named by the numbers of its two sections.
- **Code:** branch `release/1.18.0` from `main` at `6998046` (1.17.0) and the working tree
  after it; every check ran on a frozen copy of the package taken when it started. Machine:
  Apple M1 Pro, 10 cores, 32 GB; data on an external spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (the check), `scratch-workspace/investigate-1.18/`
  (`fill/` for the fill items, `rescue/` for the rescue items, `contrast/` for the flip).

## Question

1.17.0 left five items for the maintainer: choosing the fill's smoothing by its held-out gain
(D20c); judging the fill by region, since a kept fill can spoil part of a face (F1); an image
check on a pose the shift vote moved at a cut that is not joined (R1); a margin for the contrast
flip, which flips on any win of the images (from the pre-release review); and the shift vote's
centre, whose fix came out worse. Which of them hold up when measured, and what do the ones
that do not show?

## Setup

- **The check of one change** is the full tier of EXP-022: the change built alone on the last
  kept state; the four test stacks stitched and scored (curated truth F1, faces agree and tip gap
  per seam), the four cases replayed up to the fill (faces agree and joins per seam); a change
  is better or worse past 0.005 of agreement. IDENTICAL, SAME and BETTER become the new kept
  state; MIXED and WORSE are saved as a patch for the maintainer.
- **Before any build**, each item was studied on single cuts: the fill's exact inputs dumped per
  cut (and checked to reproduce the recorded outcome), the rescue's inputs captured per cut,
  and for the contrast flip the image support of every cut as stored, with either face flipped,
  and for two unrelated faces of the same stack.

## Results

### A kept fill held at zero where it does harm (item F1) — kept

At case 1, cut 7→8 the kept fill raises the whole face's agreement while it spoils one area. The
cause is one isolated match moved 46 pixels unlike its neighbours; the neighbour test cannot
single it out, because its 8 neighbours disagree among themselves. A first form of the rule
marked the matches whose own areas lose on the held-out pixels. That is the wrong place: a pixel
near a match of one chessboard half is scored by the fill fitted on the other half, so a bad
match shows up as losses around it, not at it, and good neighbours were dropped (at cut 7→8 three
good matches were dropped, and the agreement of their tile fell from 0.199 to 0.030).

The rule built: a region is a group of neighbouring matches (edges of their Delaunay
triangulation) whose areas agree worse with the kept fill (in sample, which points at the bad
match itself); it does harm only when the held-out fills also lose there by more than 1.645 times
the noise of that loss, measured as the check measures its own. Those matches become pins (the
fill is zero there, the microtubule warp alone) and the fill is refitted once; a refit the guard
refuses leaves the fill as it was. No new fixed number. On a synthetic face with a wrongly
matched patch of 22 matches the step flags 18 of them and 2 just outside; on correct matches it
flags none.

| Seam | Faces agree, 1.17.0 → kept |
|---|---|
| Case 1, cut 7→8 | 0.077 → 0.103 |
| Case 2, cut 2→3 | 0.126 → 0.140 |
| Case 3, cut 3→4 | 0.186 → 0.199 |
| Case 3, cut 13→14 | 0.125 → 0.134 |

Full check: BETTER, 4 seams better and none worse; curated F1 0.942 unchanged; the graphs of the
curated stack, MaleMeiosis and Monopoles byte-identical, FemalePN's one tip gap 74.25 → 74.2 Å. The
step reads the images the held-out check already made for the fill's own matches; a second full
check of that reuse came out IDENTICAL. Finding the regions takes 0.2 to 0.6 s for each kept fill
on these faces, plus one refit where the step acts. With nothing else running, the fill step took
5.1 → 5.7 s (curated stack), 8.7 → 11.8 s (FemalePN), 7.1 → 6.9 s (MaleMeiosis) and 84.7 → 74.7 s
(Monopoles); whole runs and replays took 1 to 8% longer (case 1 325 → 352 s, Monopoles 890 → 906
s). The fill-step times moved both ways (Monopoles was faster), so they are as much the disk's
spread as the step's cost.

In the release (both changes; the vote change drops one of the 63 fills the region step alone
keeps on the shared cases), the step acted at 31 of the 62 kept fills of the shared cases,
holding 1 to 34 matches at zero (median 5), and at 2 of the 12 kept fills of the test stacks
(FemalePN, 24 and 8), counted from each cut's record of the full check; at all but 4 seams the
faces' agreement moved by less than 0.005. A group is every connected match that loses, so it can
hold good neighbours of the false ones. The guard tries the smoothings 0, 1, 5, 20 and 100 in
turn (its rungs) and keeps the first fill that does not fold; at one cut of 31 the refit sat on a
smoother rung than the fill it replaced (case 1, cut 7→8, rung 0 → 1, the seam it helped most).

### The pins at the joins are not held exactly — flagged

Both ends of every chained join are pins: the fill must be zero there, or the export pulls the
pair apart. The pins enter the fit with the matches and one smoothing, so they are met exactly
only on the guard's first rung. A fill on a smoother rung moved joined ends by up to 1,129 Å
(case 1, cut 1→2; median 2 Å, 95th percentile 198 Å), 726 Å (case 1, cut 10→11), 660 Å
(case 1, cut 4→5), 283 Å (MaleMeiosis) and 174 Å (the curated stack). Holding them exactly
(smoothing 0 on the pins, the rung's on the matches; a pin wins over a match at the same place)
keeps every pin at 0 Å. Full check: MIXED. The stacks' tip gaps fell slightly or stayed
(FemalePN 79.1 → 77.4 Å, Monopoles 112.7 → 111.4 Å, the curated stack 119.1 → 118.4 Å, curated
F1 unchanged), but the faces agreed worse at 7 shared-case seams and better at 1 (largest:
case 2, cut 20→21, 0.066 → 0.045, a fill on the highest rung). Saved as
`flagged/qc-pins-exact-pins-with-tests.patch`. The documents now say what the code does: the
pins are exact only when the fill needs no smoothing. A narrower rule, holding only the pairs the
fill pulls apart further than right joins are, measured with the pull itself: EXP-024.

### D20c: smoothing chosen by the held-out gain — not built

Over 15 cuts the best starting smoothing beat today's by 0.000 to 0.008 of held-out gain; at 5
cuts measured against the check's own paired noise every difference was under 1 times its noise
(0.5 to 0.9), and at case 1, cut 7→8 the two halves disagreed in sign. Choosing by it would be
choosing by noise. Made honest (the scrambled fills choose their smoothing the same way), it
flips three decisions both ways (FemalePN cut 3→4 and MaleMeiosis cut 3→4 gain a fill, FemalePN
cut 4→5 loses one) and costs 50 half-fits a cut instead of 10. A smoothing above 0 also moves the
pins (above), which is the likely cause of D20b's tip-gap rise in EXP-022.

### R1: an image check on a pose the vote moved — not built

Four voted poses were adopted over the eight data sets (case 2 cuts 16→17 and 20→21, case 3
cuts 34→35 and 35→36; none on the test stacks). Scored as the warp's image check scores, the move
changed the faces' agreement by +7.1, +0.4, −1.0 and +0.7 times its noise: none is worse past
1.645, so the check would refuse none. At case 3 cut 34→35 the voted pose sits at chance level
on a map of all shifts; the map's highest point is 0.4 µm away, where the joins swing from 9 to
22 with moves of 100 to 200 Å. The image cannot settle that cut. Building it would mean reading
the faces before the stitch (about 300 MB held longer on case 3) for a check that changes
nothing here.

### The vote's gate — not built; its docstring corrected

The gate (the peak's 3 × 3 sum at least 3 times the histogram's median) lets 55 to 61% of
mismatched face pairs through (a mirrored face, another section's face, turned copies), measured at
44 cuts of three test stacks and two shared cases; there the ratio of peak to median is 4.6 to 44
(median 8.3) for right poses and a median of 3.3 to 3.6 for the mismatched pairs. The median sits
in the sparse outer part of the ±15 µm square, so the ratio measures how crowded the offsets are
near zero, and a right pose's peak is more than one bin from zero at 93% of cuts. The margins after
the gate decide: of 123 mismatched pairs (of 201) that passed it they adopted one, on faces of 115
and 50 ends. A gate against the highest of 19 turned copies passes 11 of 201 decoys but would block
the likely right move at case 3 cut 35→36, where 21 ends tie with chance at 4 against 4.

### The vote's centre — measured again, kept at the maintainer's decision

The shift is the centre of the highest bin of the summed histogram, the first in row order when
neighbouring bins tie. With tight votes all in one bin, the nine sums around it tie, and the
tie-break lands on a neighbour: on 40 synthetic faces the shift came out up to 140 Å off, 81 and
68 Å to one side on average (x and y). The fix (the vote-weighted centre of the peak's 3 × 3
block) brings the largest error to 41 Å and the average lean to 3 and 4 Å; a test of that
fails on the old code.

On real data it moves the four adopted shifts by 9 to 100 Å. Built alone on top of the fill's
region step and checked on the full tier: WORSE, as in EXP-022, for the same one seam. The four
stacks' graphs are byte-identical, curated F1 0.942; case 2, cut 16→17 keeps its faces' agreement
with one join fewer (692 → 691); case 2, cut 20→21 keeps its 404 joins but loses its fill, and the
faces agree 0.066 → 0.043. That fill passed its check narrowly (2.03 times its noise against a bar
of 1.645), on the guard's smoothest rung, where the pins at the joins are not held exactly; with
the shift 19 Å away one of its two held-out halves gives no score, so the fill is not shown to
help. Under the exact pins the same fill is kept but agrees worse (0.066 → 0.045): its 0.066 needs
the joined ends to move. It flipped in five earlier checks of unrelated changes. The fix is right;
the loss is a fill at the edge of its own check. In the seam pictures the faces line up in both
versions (the dark bodies change shape between the two faces) and the fill makes little visible
difference. The maintainer chose to keep it.

Other estimates of the centre lie as close to the bin centre: the mean of the block's offsets 7 to
86 Å from it, keeping the joins at all four voted cuts; their median 26 to 83 Å, keeping them at
two (692 → 688 and 33 → 27 at the others). Refitting the shift from the decided pairs would move
it 290 to 560 Å; at three of the four cuts that is inside the spread of the pairs' offsets (480 to
790 Å, section deformation the warp takes up), at the fourth 390 Å against 270.

### The contrast flip's margin — not built

A run of suspect sections is flipped when the images agree better flipped by any amount. Over all
101 cuts, a wrongly flipped face keeps a median 20% of the right contrast's support; it comes
within 20% at 5 cuts and wins at 2. Four of the five are case 2 cuts 16→17, 18→19, 19→20 and
20→21, the cuts
where the image pose failed and the rescue moved it, and there two unrelated faces score 76 to
139% of the right pair too: the images carry no information about the contrast there. The fifth
is the curated stack's first cut (83%, unrelated faces 54%). A fixed margin of 20% would already
miss a real inversion there. A chance level from the same face mirrored (no extra reads) fails
where it would matter: at case 2 cut 16→17 every score sits at chance (55 as stored, 75 flipped,
59 and 63 mirrored), so it would neither stop a wrong flip nor keep a right one. A suspect needs
first a section whose faces lean bright among faces that lean dark; none of the 218 faces
surveyed in 1.17.0 nor of the shared cases does, so the decision has never run on real data.
Left as it is; a known issue.

## Review

A fresh reviewer on another model (Fable) than the one that built the code read the code of both
changes and ran them on synthetic faces: nothing serious. It found that the harm step gave a
verdict on a noise of zero (it now gives none, as the check of the microtubule warp; a test fails
without it; its own full check came out IDENTICAL), that the record's halves and scores are those
of the fill before the refit, that the step and the refit were not described where a reader of
`_fill_cut` looks, and that with the shift on its votes the rule that a voted shift lie more than
one bin from zero is now a true 100 Å distance (before, the four bins around zero). It also asked
for tests of the join pins in the refit, of a refit with too few matches left and of a zero noise;
they were added. Two suggestions were measured and left: to refuse a refit on a smoother rung (it
would undo the largest gain, above), and to drop the harmful matches rather than pin them (on its
synthetic faces pinning scored higher at 10 of 17 cuts and dropping at 7).

A second fresh reviewer on Fable read the documents against the code and the measured results.
It found numbers that did not match their source (the other estimates of the vote's centre, the
distances of a refitted shift, the count of kept fills, and the claim that the exact pins drop
the fragile fill, which they keep), the four contrast cuts named as a range, version labels still
at 1.17.0, and a check reported before it had finished; all were corrected.

## What shipped

The region step of the fill (F1); the shift vote's centre; the documents corrected on the pins;
the vote gate's docstring with the measured pass rate. Nothing else changes an output; the
record's `image_fill_check` gains `pinned`, and the log says where a fill was held at zero.

Against 1.17.0, both changes together (outputs of the two checks compared with the 1.17.0
baseline, whose outputs match the release): the faces agree better at 4 of the 101 seams and
worse at 1 (case 2, cut 20→21, 0.066 → 0.043); the joins are the same at 100 seams (692 → 691 at
case 2, cut 16→17); curated F1 0.942; the graphs of the curated stack, MaleMeiosis and Monopoles
byte-identical, FemalePN's one tip gap 74.25 → 74.2 Å.

## What was not shipped

The exact pins (MIXED; a patch for the maintainer; followed up in EXP-024); D20c, R1, a new vote gate and a contrast
margin (above). If a section stored inverted ever meets cuts whose images carry no
information, the next step for the contrast check is a chance level from many decoys (as the
vote's 19 turned copies), measured on that case.
