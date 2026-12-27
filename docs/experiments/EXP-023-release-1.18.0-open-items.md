# EXP-023 — 1.18.0: the items left open in 1.17.0, each measured

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-22
- **Status:** done. Two changes kept for 1.18.0: the fill is held at zero where it does harm
  (better), and the shift vote's centre (worse by one fragile fill; kept at the maintainer's
  decision). One flagged for the maintainer (the pins held exactly); the rest investigated and
  left as they are, with the reasons below.
- **Data kind:** real. The test stacks, stitched with `--refine-tracks`, and the cases that
  users shared with `--share`, rerun from their bundles.
- **Code:** branch `release/1.18.0` from `main` at `6998046` (1.17.0) and the working tree
  after it; every check ran on a frozen copy of the package taken when it started. Machine:
  Apple M1 Pro, 10 cores, 32 GB; data on a spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (the check), `scratch-workspace/investigate-1.18/`
  (folders for the fill items, the rescue items and the flip).

## Question

1.17.0 left five items for the maintainer: choosing the fill's smoothing by its held-out gain
(D20c); judging the fill by region, since a kept fill can spoil part of a face (F1); an image
check on a pose the shift vote moved at a cut that is not joined (R1); a margin for the contrast
flip, which flips on any win of the images (from the pre-release review); and the shift vote's
centre, whose fix came out worse. Which of them hold up when measured, and what do the ones
that do not show?

## Setup

- **The check of one change** is the full tier of EXP-022: the change built alone on the last
  kept state; the test stacks stitched and scored (checked-stack F1, faces agree and tip gap per
  seam), the shared cases replayed up to the fill (faces agree and joins per seam); a change is
  better or worse past 0.005 of agreement. IDENTICAL, SAME and BETTER become the new kept state;
  MIXED and WORSE are saved as a patch for the maintainer.
- **Before any build**, each item was studied on single cuts: the fill's exact inputs dumped per
  cut (and checked to reproduce the recorded outcome), the rescue's inputs captured per cut,
  and for the contrast flip the image support of every cut as stored, with either face flipped,
  and for two unrelated faces of the same stack.

## Results

### A kept fill held at zero where it does harm (item F1) — kept

At one cut the kept fill raised the whole face's agreement while it spoiled one area. The cause
was one isolated match moved far unlike its neighbours; the neighbour test cannot single it out,
because its neighbours disagree among themselves. A first form of the rule marked the matches
whose own areas lose on the held-out pixels. That is the wrong place: a pixel near a match of one
chessboard half is scored by the fill fitted on the other half, so a bad match shows up as losses
around it, not at it, and good neighbours were dropped (at that cut good matches were
dropped, and the agreement of their tile fell sharply).

The rule built: a region is a group of neighbouring matches (edges of their Delaunay
triangulation) whose areas agree worse with the kept fill (in sample, which points at the bad
match itself); it does harm only when the held-out fills also lose there by more than 1.645 times
the noise of that loss, measured as the check measures its own. Those matches become pins (the
fill is zero there, the microtubule warp alone) and the fill is refitted once; a refit the guard
refuses leaves the fill as it was. No new fixed number. On a synthetic face with a wrongly
matched patch of 22 matches the step flags 18 of them and 2 just outside; on correct matches it
flags none.

Full check: BETTER. The faces agree better at a few seams of the shared cases (the one that
showed the fault gained most) and worse at none; the checked stack's F1 0.942 is unchanged; the
graphs of most test stacks are byte-identical and on one a single tip gap changes by a hair.
The step reads the images the held-out check already made for the fill's own matches; a second
full check of that reuse came out IDENTICAL. Finding the regions takes under a second for each
kept fill on these faces, plus one refit where the step acts. The fill-step times moved both ways
(one stack was faster), so they are as much the disk's spread as the step's cost; whole runs and
replays took 1 to 8% longer.

In the release (both changes; the vote change drops one of the fills the region step alone
keeps on the shared cases), the step acted at about half of the kept fills of the shared cases,
holding a handful of matches at zero (from one to a few dozen), and at about a sixth of those of
the test stacks, counted from each cut's record of the full check; at nearly all seams the faces'
agreement moved by less than 0.005. A group is every connected match that loses, so it can hold
good neighbours of the false ones. The guard tries the smoothings 0, 1, 5, 20 and 100 in turn
(its rungs) and keeps the first fill that does not fold; at one cut, the one the step helped
most, the refit sat on a smoother rung than the fill it replaced.

### The pins at the joins are not held exactly — flagged

Both ends of every chained join are pins: the fill must be zero there, or the export pulls the pair
apart. The pins enter the fit with the matches and one smoothing, so they are met exactly only on
the guard's first rung. A fill on a smoother rung moved joined ends by large distances at some cuts.
Holding them exactly (smoothing 0 on the pins, the rung's on the matches; a pin wins over a match at
the same place) keeps every pin at 0 Å. Full check: MIXED. The stacks' tip gaps fell slightly or
stayed and the checked stack's F1 was unchanged, but the faces agreed worse at several shared-case
seams and better at one (the largest loss was a fill on the highest rung). Saved as
`flagged/qc-pins-exact-pins-with-tests.patch`. The documents now say what the code does: the pins
are exact only when the fill needs no smoothing. A narrower rule, holding only the pairs the fill
pulls apart further than right joins are, measured with the pull itself: EXP-024.

### D20c: smoothing chosen by the held-out gain — not built

Over the cuts studied the best starting smoothing beat today's by a tiny held-out gain; at the
cuts measured against the check's own paired noise every difference was under 1 times its noise,
and at one cut the two halves disagreed in sign. Choosing by it would be choosing by noise. Made
honest (the scrambled fills choose their smoothing the same way), it flips three decisions both
ways (some fills gained, one lost) and costs 50 half-fits a cut instead of 10. A smoothing above
0 also moves the pins (above), which is the likely cause of D20b's tip-gap rise in EXP-022.

### R1: an image check on a pose the vote moved — not built

A voted pose was adopted at only a few cuts of the shared cases and none on the test stacks.
Scored as the warp's image check scores, the move changed the faces' agreement by amounts of a
few times the noise at most, one of them clearly better; none is worse past 1.645, so the check
would refuse none. At one cut the voted pose sits at chance level on a map of all shifts; the
map's highest point is far from it, and there the joins swing with small moves. The
image cannot settle that cut. Building it would mean reading the faces before the stitch (more
memory held longer) for a check that changes nothing here.

### The vote's gate — not built; its docstring corrected

The gate (the peak's 3 × 3 sum at least 3 times the histogram's median) lets 55 to 61% of
mismatched face pairs through (a mirrored face, another section's face, turned copies), measured
at many cuts of the test stacks and shared cases; the ratio of peak to median for right poses has
a median more than twice that of the mismatched pairs, but the ranges overlap. The median sits
in the sparse outer part of the ±15 µm square, so the ratio measures how crowded the offsets are
near zero, and a right pose's peak is more than one bin from zero at 93% of cuts. The margins
after the gate decide: of the mismatched pairs that passed it they adopted only one. A gate
against the highest of 19 turned copies passes about 5% of decoys but would block the likely
right move at a cut with few ends, where the ends tie with chance.

### The vote's centre — measured again, kept at the maintainer's decision

The shift is the centre of the highest bin of the summed histogram, the first in row order when
neighbouring bins tie. With tight votes all in one bin, the nine sums around it tie, and the
tie-break lands on a neighbour: on 40 synthetic faces the shift came out up to 140 Å off, 81 and
68 Å to one side on average (x and y). The fix (the vote-weighted centre of the peak's 3 × 3
block) brings the largest error to 41 Å and the average lean to 3 and 4 Å; a test of that
fails on the old code.

On real data it moves the adopted shifts by up to one bin. Built alone on top of the fill's region
step and checked on the full tier: WORSE, as in EXP-022, for the same one seam. The test stacks'
graphs are byte-identical, checked-stack F1 0.942; at one cut a join is lost, and at another the
joins stay but the fill is lost and the faces agree worse. That fill passed its check narrowly (2.03
times its noise against a bar of 1.645), on the guard's smoothest rung, where the pins at the joins
are not held exactly; with the shift moved slightly one of its two held-out halves gives no score,
so the fill is not shown to help. Under the exact pins the same fill is kept but agrees worse: its
agreement needs the joined ends to move. It flipped in five earlier checks of unrelated changes. The
fix is right; the loss is a fill at the edge of its own check. In the seam pictures the faces line
up in both versions and the fill makes little visible difference. The maintainer chose to keep it.

Other estimates of the centre lie as close to the bin centre: the mean of the block's offsets
keeps the joins at every voted cut; their median keeps them at some and loses a few at the
others. Refitting the shift from the decided pairs would move it several bins; at most
voted cuts that is inside the spread of the pairs' offsets (section deformation the warp takes
up), at the others it is not.

### The contrast flip's margin — not built

A run of suspect sections is flipped when the images agree better flipped by any amount. Over all
cuts, a wrongly flipped face keeps typically a fifth of the right contrast's support; it comes
within 20% at a few cuts and wins at some. Most of them are cuts where the image pose failed and the
rescue moved it, and there two unrelated faces score as high as the right pair too: the images carry
no information about the contrast there. At one more cut a fixed margin of 20% would already miss a
real inversion. A chance level from the same face mirrored (no extra reads) fails where it would
matter: at one cut every score sits at chance, so it would neither stop a wrong flip nor keep a
right one. A suspect needs first a section whose faces lean bright among faces that lean dark; none
of the faces surveyed in 1.17.0 nor of the shared cases does, so the decision has never run on real
data. Left as it is; a known issue.

## Review

A fresh reviewer on another model than the one that built the code read the code of both
changes and ran them on synthetic faces: nothing serious. It found that the harm step gave a
verdict on a noise of zero (it now gives none, as the check of the microtubule warp; a test fails
without it; its own full check came out IDENTICAL), that the record's halves and scores are those
of the fill before the refit, that the step and the refit were not described where a reader of
`_fill_cut` looks, and that with the shift on its votes the rule that a voted shift lie more than
one bin from zero is now a true 100 Å distance (before, the four bins around zero). It also asked
for tests of the join pins in the refit, of a refit with too few matches left and of a zero noise;
they were added. Two suggestions were measured and left: to refuse a refit on a smoother rung (it
would undo the largest gain, above), and to drop the harmful matches rather than pin them (on its
synthetic faces pinning scored higher at most cuts, dropping at the others).

A second fresh reviewer on another model read the documents against the code and the measured
results. It found numbers that did not match their source (the other estimates of the vote's centre,
the distances of a refitted shift, the count of kept fills, and the claim that the exact pins drop
the fragile fill, which they keep), cuts named as a range, version labels still at 1.17.0, and a
check reported before it had finished; all were corrected.

## What shipped

The region step of the fill (F1); the shift vote's centre; the documents corrected on the pins;
the vote gate's docstring with the measured pass rate. Nothing else changes an output; the
record's `image_fill_check` gains `pinned`, and the log says where a fill was held at zero.

Against 1.17.0, both changes together (outputs of the two checks compared with the 1.17.0
baseline, whose outputs match the release): the faces agree better at a few seams and worse at
one (the fill lost to the vote's centre); the joins are the same at all seams but one, where one
join is lost; checked-stack F1 0.942; the graphs of most test stacks byte-identical, on one stack a
single tip gap changed by a hair.

## What was not shipped

The exact pins (MIXED; a patch for the maintainer; followed up in EXP-024); D20c, R1, a new vote gate and a contrast
margin (above). If a section stored inverted ever meets cuts whose images carry no
information, the next step for the contrast check is a chance level from many decoys (as the
vote's 19 turned copies), measured on that case.
