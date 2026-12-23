# EXP-024 — 1.18.0: the pins at the joins held where the fill pulls a pair apart

- **Date:** 2026-12-23
- **Status:** done. Full check MIXED: the largest pull of a joined pair falls at every cut where
  it was large (up to 1,248 → 130 Å), the faces agree worse at 3 seams and better at 1.
  Kept at the maintainer's decision, as the second commit of 1.18.0.
- **Data kind:** real. The four test stacks and the four shared cases of EXP-023 (101 seams),
  cases named by number only, a cut by the numbers of its two sections.
- **Code:** branch `release/1.18.0` at `db5ddca` (1.18.0 before this change) and the working
  tree after it; every check ran on a frozen copy of the package. Machine: Apple M1 Pro, 10
  cores, 32 GB; data on an external spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (the check, with the new measure),
  `scratch-workspace/investigate-1.18/pins/` (design, diagnosis, tables).

## Question

Both ends of every chained join are pins: the image fill must be zero there, because the export
moves the upper end by half the fill and the lower end by minus half, so a pair the fill does
not hold at zero is pulled apart. The pins are met exactly only on the guard's first rung of
smoothing (EXP-023), and a fill on a smoother rung pulled joined pairs apart by up to 1,129 Å.
Holding every pin exactly on every rung came out mixed in EXP-023 (the faces agreed worse at 7
shared-case seams), but that check scored the shared cases by the faces' agreement only: it saw
the cost of holding the pins, not the gain. What does the fill do to joined pairs on the shared
cases, why, and can the pairs be held without the cost?

## Setup

- **A measure for the gain.** The check's case replays stop before the export, so it now dumps
  each cut's pins, every end at the two faces and the join decision's fitted spread, and reports
  per cut how far the kept fill pulls joined pairs apart (half the sum of the fill at the pair's
  two ends; median, 95th percentile, largest), judged on the 95th percentile with the stacks'
  tip-gap tolerance (10 Å). 1.18.0 as committed, run again with these dumps: IDENTICAL, the
  baseline.
- **Diagnosis** on that baseline (no code change): for each pair pulled far, is the upper end's
  nearest lower end still its partner, with the fill and without it (does the fill move it onto
  another microtubule)?
- **Design review** before the build by a fresh reviewer on another model (Fable), with a
  synthetic test of the first prototype; **code review** after the build by another.

## Results

### What the fill does to joined pairs

The join decision fits a right join's offset as a two-dimensional Student-t with 4 degrees of
freedom and scale `offset_sd` at the face (40 to 233 Å on the shared cases). A right join lies
farther apart than 3.73 times that scale 1 time in 20: that radius is 151 to 869 Å per cut.
Before the change the kept fill pulled 48 joined pairs further than their cut's radius, at 18
of the 51 shared-case cuts with a kept fill and joins (1 to 11 a cut, of 101 to 1,312 joined
pairs). For 46 of the 48 the upper end's nearest lower end is still its own partner, with the
fill and without it: the fill does not move these ends onto other microtubules. They are joined
microtubules in sparse areas, with no other end nearer than the partner, dragged with the
tissue the image matches follow.

The pair's whole gap is not a measure of harm here: joined ends sit 187 to 1,077 Å apart
already (median per cut, with the microtubule warp alone), because they lie at some depth along
microtubules that cross the faces at a slant. The pull the fill adds is.

### The rule

A joined pair the fill pulls apart further than the cut's radius is held exactly at both ends
(smoothing 0 on its two pins, the rung's smoothing on everything else; a pin wins over a match
at the same place) and the fill is refitted, until no pair is added; the set only grows. Where
the guard refuses a refit, the last fill it accepted stays. The pairs are chosen once, on the
cut's own fill, and the held-out halves and the scrambled fills hold the same pairs; the region
step's refit (EXP-023) keeps them and may add more. The record's `image_fill_check` gains
`held` (pairs held) and `pull_left` (the largest pull of a joined pair the kept fill leaves, Å).
The radius's 1 in 20 is the same risk the fill's check takes (`_CHECK_Z`), a choice, not a
measurement; the rest comes from each cut's own join fit. When no pair is beyond the radius the
fill is computed exactly as before.

The design review changed three things in the first prototype: its tolerance was 1 time the
scale, beyond which 64% of right joins lie (it would have held most pairs, much like holding
every pin); it refitted every half and scrambled fill on its own (twice the fitting time where
it acted); and one refit could leave pairs beyond. Its other proposal, to judge the growth of
the pair's gap rather than the pull, does not fit these data (the gap above).

### Full check against 1.18.0 as committed: MIXED

| Shared case, cut | Pairs held | Largest pull, Å | Rung | Faces agree |
|---|---|---|---|---|
| Case 4, cut 5→6 | 6 of 1,185 | 1,248 → 130 | 5 | 0.199 → 0.195 |
| Case 4, cut 8→9 | 1 of 1,088 | 1,191 → 392 | 5 → 20 | 0.123 → 0.121 |
| Case 1, cut 1→2 | 11 of 265 | 1,105 → 141 | 5 | 0.159 → 0.164 |
| Case 3, cut 27→28 | 1 of 739 | 930 → 327 | 5 | 0.115 → 0.114 |
| Case 4, cut 7→8 | 4 of 1,290 | 755 → 210 | 5 | 0.165 → 0.166 |
| Case 1, cut 10→11 | 4 of 101 | 712 → 279 | 5 | 0.190 → 0.187 |
| Case 3, cut 16→17 | 1 of 1,035 | 689 → 340 | 5 | **0.149 → 0.144** |
| Case 1, cut 4→5 | 3 of 350 | 657 → 162 | 5 | 0.196 → 0.196 |
| Case 3, cut 10→11 | 1 of 188 | 654 → 202 | 1 | 0.142 → 0.142 |
| Case 1, cut 5→6 | 3 of 368 | 553 → 150 | 5 → 20 | **0.185 → 0.167** |
| Case 2, cut 17→18 | 5 of 676 | 528 → 184 | 20 → 5 | 0.095 → 0.096 |
| Case 4, cut 1→2 | 5 of 1,071 | 405 → 267 | 1 → 5 | 0.131 → 0.131 |
| Case 4, cut 3→4 | 8 of 1,113 | 398 → 234 | 1 → 5 | **0.178 → 0.173** |
| Case 3, cut 8→9 | 2 of 67 | no fill → 285 | → 5 | **0.151 → 0.167** |

Pairs were held at 21 of the shared cases' cuts: the 14 above, and 7 where the largest pull was
smaller (case 1 cut 2→3 302 → 142 Å, case 3 cut 28→29 379 → 240, case 3 cut 21→22 269 → 92,
case 2 cut 10→11 261 → 154, case 2 cut 12→13 203 → 124, and two where the kept fill's largest
pull did not change, 139 and 0 Å). The largest pull fell at every cut where it had been large.
The faces agree worse past 0.005 at 3 seams and better at 1 (bold): case 1, cut 5→6 is the one
sizeable loss, where holding 3 pairs pushed the refit to a smoother rung (5 → 20). At
3 of the 4 cuts where the refit moved to a smoother rung, the faces agreed a little worse; at one
it moved to a less smooth rung. At case 3, cut 8→9 a fill that did not pass its check before now
passes (z 1.36 → 1.97 against 1.65) and is kept; it pulls pairs by up to 285 Å, inside that
cut's radius of 644 Å, which the check counts as a worse 95th percentile (0 → 235 Å).

The test stacks barely change: the rule held 1 pair at one MaleMeiosis cut and 9 at one
Monopoles cut, and the largest pull a kept fill leaves on the stacks is 190 Å (from each run's
record). The curated stack's and FemalePN's graphs are byte-identical (curated F1 0.942);
MaleMeiosis and Monopoles move by up to 0.4 Å in a seam's median tip gap and 0.003 in
agreement. Run times moved from −8% to +15%, both ways, in parallel runs (the curated
stack, whose graph is identical, among the slowest); holding every pin exactly took 15 to 40%
longer in every run (EXP-023).

Against holding every pin exactly (EXP-023: 7 seams worse, 1 better), the faces lose at 3
seams, with the largest pulls gone all the same.

## Review

The code review (a fresh reviewer, Fable) found no fault in the stitcher's path: the result is
byte-identical when no pair is beyond the radius (checked on random sets, the deduplication
rebuilt on a shared helper included), the pins' indexing, the pool's argument order and the
loop's end hold. Fixed after it: the warp fit refuses exact points together with softening
(which would smooth them again; the fill never softens); the record counts held pairs also for a
fill that is not kept; a `join_fit` of the wrong length is refused by name; tests for the
held-out halves and scrambled fills holding the same pairs, the region step's refit keeping
them, a refused second refit, and no radius without joins. Their full check against the build
came out IDENTICAL.

A review on the pull request before the release raised six points, none blocking:

- The changelog now names both pull figures: the largest pull left is 392 Å at the cuts where
  pairs were held, and 491 Å at any cut (at a cut where no pair was beyond its 869 Å).
- The seam count against 1.17.0 (5 better, 3 worse) is not the sum of the two commits' counts:
  the pins' third loss, case 4 cut 3→4 (0.178 → 0.173), undoes a gain of the first commit and
  ends within 0.005 of 1.17.0 (0.175). The changelog says so.
- An offset spread that is not a positive number is refused by name; it held no pair (not a
  number) or every pair (zero or less), silently. The join decision never gives one (it keeps
  the spread within 30 to 600 Å); a caller from Python could.
- `fit_guarded_warp` refuses an `exact` list of the wrong length by name (SciPy refused it,
  naming the smoothing).
- Near points are merged by distance, not by rounding to a 1 Å grid, which kept two points
  0.02 Å apart on either side of a grid line. Unchanged since the first version; a pin and a
  match there that disagree make the first rung fail and the fill one rung smoother.
- The command line warns when a kept fill leaves a joined pair beyond its limit because the
  guard refused the refit that would hold it. No fill does on the 101 seams or the four test
  stacks (the largest pull left on a stack is 88% of its limit), so the behaviour itself, the
  last accepted fill kept, stays as it was.

The two refusals' full check came out IDENTICAL; the merge's and the warning's, IDENTICAL.

## What shipped

The rule as described, kept at the maintainer's decision although the full check came out
MIXED: the joins are what the stitch delivers, and the three seams that lose agree only a little
worse and look the same by eye. In the code: `fit_guarded_warp` takes `exact` (points held with
smoothing 0); the fill finds the pairs beyond the cut's radius and refits
(`image_warp.py`); `image_residual_warps` takes each cut's join fit (`join_fit`), which the
command line passes, and warns where a pair is left beyond its limit; the record's
`image_fill_check` gains `held` and `pull_left`. Near points of a fill are merged by distance.
Tests in `tests/test_image_fill.py` and `tests/test_warp.py`.
