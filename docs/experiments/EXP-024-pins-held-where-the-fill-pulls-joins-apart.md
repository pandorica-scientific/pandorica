# EXP-024 — 1.18.0: the pins at the joins held where the fill pulls a pair apart

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-23
- **Status:** done. Full check MIXED: the largest pull of a joined pair falls at every cut where
  it was large, the faces agree worse at a few seams and better at one. Kept at the maintainer's
  decision, as the second commit of 1.18.0.
- **Data kind:** real. The test stacks and the shared cases of EXP-023.
- **Code:** branch `release/1.18.0` at `db5ddca` (1.18.0 before this change) and the working
  tree after it; every check ran on a frozen copy of the package. Machine: Apple M1 Pro, 10
  cores, 32 GB; data on a spinning disk. Scripts (local, not in git):
  `scratch-workspace/quickcheck/` (the check, with the new measure),
  `scratch-workspace/investigate-1.18/pins/` (design, diagnosis, tables).

## Question

Both ends of every chained join are pins: the image fill must be zero there, because the export
moves the upper end by half the fill and the lower end by minus half, so a pair the fill does
not hold at zero is pulled apart. The pins are met exactly only on the guard's first rung of
smoothing (EXP-023), and a fill on a smoother rung pulled joined pairs apart by large distances.
Holding every pin exactly on every rung came out mixed in EXP-023 (the faces agreed worse at
several shared-case seams), but that check scored the shared cases by the faces' agreement only:
it saw the cost of holding the pins, not the gain. What does the fill do to joined pairs on the
shared cases, why, and can the pairs be held without the cost?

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
- **Design review** before the build by a fresh reviewer on another model, with a
  synthetic test of the first prototype; **code review** after the build by another.

## Results

### What the fill does to joined pairs

The join decision fits a right join's offset as a two-dimensional Student-t with 4 degrees of
freedom and scale `offset_sd` at the face. A right join lies farther apart than 3.73 times that
scale 1 time in 20: that radius is set per cut. Before the change the kept fill pulled a few joined
pairs further than their cut's radius at about a third of the shared-case cuts that have a kept fill
and joins. For nearly all of them the upper end's nearest lower end is still its own partner, with
the fill and without it: the fill does not move these ends onto other microtubules. They are joined
microtubules in sparse areas, with no other end nearer than the partner, dragged with the tissue the
image matches follow.

The pair's whole gap is not a measure of harm here: joined ends sit far apart already (with the
microtubule warp alone), because they lie at some depth along microtubules that cross the faces
at a slant. The pull the fill adds is.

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

- Pairs were held at about 40% of the shared-case cuts that have a kept fill and joins, a few
  pairs at a time. The largest pull fell at every cut where it had been large, typically to a
  fraction of its former size.
- The faces agree worse past 0.005 at a few seams and better at one. The one sizeable loss is a
  cut where holding three pairs pushed the refit to a smoother rung. At most of the cuts where
  the refit moved to a smoother rung, the faces agreed a little worse; at one it moved to a less
  smooth rung.
- At one cut a fill that did not pass its check before now passes and is kept; it pulls pairs by an
  amount inside that cut's radius, which the check counts as a worse 95th percentile.

The test stacks barely change: the rule held a few pairs at one cut of two stacks, and the largest
pull a kept fill leaves on the stacks is small (from each run's record). Two stacks' graphs are
byte-identical (the checked stack's F1 0.942); the other two move by a fraction of an ångström in
a seam's median tip gap and by 0.003 in agreement. Run times moved from −8% to +15%, both ways,
in parallel runs (a stack whose graph is identical among the slowest); holding every pin exactly
took 15 to 40% longer in every run (EXP-023).

Against holding every pin exactly (EXP-023: several seams worse, one better), the faces lose at
fewer seams, with the largest pulls gone all the same.

## Review

The code review (a fresh reviewer) found no fault in the stitcher's path: the result is
byte-identical when no pair is beyond the radius (checked on random sets, the deduplication
rebuilt on a shared helper included), the pins' indexing, the pool's argument order and the
loop's end hold. Fixed after it: the warp fit refuses exact points together with softening
(which would smooth them again; the fill never softens); the record counts held pairs also for a
fill that is not kept; a `join_fit` of the wrong length is refused by name; tests for the
held-out halves and scrambled fills holding the same pairs, the region step's refit keeping
them, a refused second refit, and no radius without joins. Their full check against the build
came out IDENTICAL.

A review on the pull request before the release raised six points, none blocking:

- The changelog now names both pull figures: the largest pull left at the cuts where pairs were
  held, and at any cut (one where no pair was beyond its radius).
- The seam count against 1.17.0 is not the sum of the two commits' counts: one seam's loss from
  the pins undoes a gain of the first commit and ends within 0.005 of 1.17.0. The changelog says
  so.
- An offset spread that is not a positive number is refused by name; it held no pair (not a
  number) or every pair (zero or less), silently. The join decision never gives one (it keeps
  the spread within 30 to 600 Å); a caller from Python could.
- `fit_guarded_warp` refuses an `exact` list of the wrong length by name (SciPy refused it,
  naming the smoothing).
- Near points are merged by distance, not by rounding to a 1 Å grid, which kept two points
  0.02 Å apart on either side of a grid line. Unchanged since the first version; a pin and a
  match there that disagree make the first rung fail and the fill one rung smoother.
- The command line warns when a kept fill leaves a joined pair beyond its limit because the
  guard refused the refit that would hold it. No fill does on any seam or test stack (the largest
  pull left on a stack is 88% of its limit), so the behaviour itself, the last accepted fill
  kept, stays as it was.

The two refusals' full check came out IDENTICAL; the merge's and the warning's, IDENTICAL.

## What shipped

The rule as described, kept at the maintainer's decision although the full check came out
MIXED: the joins are what the stitch delivers, and the seams that lose agree only a little
worse and look the same by eye. In the code: `fit_guarded_warp` takes `exact` (points held with
smoothing 0); the fill finds the pairs beyond the cut's radius and refits
(`image_warp.py`); `image_residual_warps` takes each cut's join fit (`join_fit`), which the
command line passes, and warns where a pair is left beyond its limit; the record's
`image_fill_check` gains `held` and `pull_left`. Near points of a fill are merged by distance.
Tests in `tests/test_image_fill.py` and `tests/test_warp.py`.
