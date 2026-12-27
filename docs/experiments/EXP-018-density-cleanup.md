# EXP-018 — Joins across a missing section drawn through the image, and short tracks kept on their own (1.14.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-13
- **Status:** done. Built as pandorica 1.14.0, which was not published: released in 1.14.1.
  After the clean-up's smoothing, each join across one missing section is compared with the
  stitched volume: drawn along the microtubule where it shows, flagged for review where it does
  not. A short chain is removed only next to another track. Joins between sections, the checked
  score and every traced point are unchanged.
- **Data kind:** real: test stacks, one of them checked, with images at full resolution; the
  maintainer's verdicts on the review cases of 1.13.0 (2026-12-13), among them a set on short chains
  removed by the end step.
- **Code:** `release/1.14.0` working tree (on `main` at `ba0d291`), run from a frozen copy of the
  code. Design: `docs/superpowers/specs/2026-12-13-density-cleanup-design.md`. Machine: Apple M1
  Pro, 10 cores, 32 GB. The scripts are local and not in git.

## Question

The maintainer's review of 1.13.0 (most cases right) found two weak spots in the clean-up after the
joins. Joins across one missing section are drawn as one straight step, which "can be just a bit
off" the microtubule. And of the short chains (under 250 Å) the end step removed, about 40% were
real microtubules. Can the stitched volume move such a join onto the microtubule, and tell a
missing microtubule from a visible one? And what tells a real short piece from junk?

## Setup

- **Measurement first** (1.13.0 output, scratch code): the mean cross-section of traced
  microtubules as a template, normalised cross-correlation along a step, a best path through 100 Å
  slabs; the hidden-section check (microtubules traced through sections k, k+1 and k+2, k+1
  hidden, the traced line in k+1 as the truth); every real gap join; the labelled short chains plus
  a few from the start rule.
- **The product code** (`pandorica/stitch/refine/density.py`, end step 6): templates of up to 100
  windows per kind (flat, steep), drawn with a fixed seed; slabs every 100 Å, each ±100 Å along
  the step; search ±100 Å; path change at most 3 voxels per slab, 0.02 per voxel; the path's ends
  pinned within 2 voxels of the traced ends; drawn when the path's median score is at least 0.3.
  Only when the export writes the volume at full resolution, and only where the three sections
  were imaged.
- **Short chains:** removed only when a kept chain comes within 150 Å, shortest first.
- **Against 1.13.0:** the test stacks with images at full resolution (`--refine-tracks`, default
  settings), compared value by value (`compare.py`); the checked stack scored against its truth.
- **Hidden-section check with the product code** (`sim_product.py`): every passing triple, plus
  the same 40 drawn per stack as in the measurement.

## Result

### Measurement (scratch code, 1.13.0 output)

- **Re-centring works.** In the hidden-section check the path lies roughly half as far from the
  true centre as the straight step does, on every stack. A curve leaving each end along its own
  direction is no better than the straight step.
- **Density cannot refuse a join.** The one wrong checked join scores low on the step and a little
  higher along the path; a join judged right scores lower still. Refusing below 0.3 would drop
  about half of the right joins of one stack to catch its one wrong join. Lines through plain
  background reach 0.3 along a path about one time in four; simulated wrong partners score
  0.40–0.47. So the score is a review flag, not a decision.
- **Short chains: the neighbour, not the density.** All junk chains lie within 150 Å of another
  track; all real ones lie well beyond that (over 240 Å) from any track. Among the farther ones
  density separates only weakly.

### 1.14.0 against 1.13.0 (test stacks, full resolution)

Final code (after the final review's crop fix); before it the same joins were drawn and flagged,
with scores within 0.02. About three quarters of the gap joins are drawn and the rest flagged; on
the largest stack all are drawn. Fewer short chains are removed. Run time rose by up to about a
quarter, almost all of it reading the volume (see *Time*).

- **Nothing else changes.** On all test stacks the joins between sections, the start report and
  the break and gap joins are identical to 1.13.0; no join is removed with a chain. The checked
  score is identical (no wrong partners, F1 0.940). Traced points never move in this step (a test
  checks every row).
- **The flags fall where the review said.** On the checked stack the one gap join is the one the
  maintainer judged wrong, and it is flagged. The other flagged ones were judged right, one of them
  with a score near zero on the step. On the largest stack all gap joins are drawn, with scores
  clearly above the threshold and a moderate median shift.
- **Short chains: about three quarters right, from about 60%** (the design predicted about 70%).
  All real ones are kept. Most junk chains are removed: all of them lie next to a track, or next to
  another short junk chain that is still there when the shorter one is decided. A few junk chains
  far from any track are kept.
- **Hidden-section check with the product code** (final code, a large number of microtubules): the
  path lies more than twice as near to the traced line than the straight step does, and is nearer
  for the large majority of microtubules on every stack. The worst point of a path is typically
  nearer than the step's, but on one stack it was not. About 1.4% score under 0.3 along the path
  and would be flagged. Where the path meets a traced end it bends sharply over its first 50 Å:
  the ends are pinned within 2 voxels, not on the end itself.
- **Time.** The step met the target of under 2 minutes on the largest stack. Almost all of it is
  reading the volume: the computation takes under a second, and on a spinning drive a crop costs
  about 11 ms per slice when the file is not cached. After the final review a crop holds only the
  box its samples touch: a steep window reads about 14–26 slices in place of 46. Sorting the reads
  by depth saved nothing and reading all crops slice by slice about a fifth: not done. Phases this
  release does not touch ran 3–9% slower than in the 1.13.0 run. Later (EXP-019) the step stopped
  reading the volume back and takes under a second.

## Decisions

- Draw the path only where its median score reaches 0.3; otherwise keep the straight step and
  flag both ends (`RefineJoin` 3). Never refuse a join on density (the maintainer's ruling on the
  measurement).
- Run after the smoothing, so the drawn points are never smoothed, and never move a traced
  point.
- Skip the step without a written volume or with `--downscale` above 1 (measured at full
  resolution only); measure a join only where its three sections were imaged.
- Remove a short chain only within 150 Å of another chain. The few far junk chains are accepted
  for now.
- Crop exactly the box a cross-section's samples touch (final review): a steep window reads
  about a third of the slices, and no corner sample is lost.

## Open

- A second sign for short chains far from any track (density separates them only weakly).
- The flag finds a missing microtubule, not a wrong partner: a join to the wrong microtubule
  nearby can be drawn.
- The kink where a drawn path meets a traced end: smoothing those legs would remove it.
- One very short piece that the start rule removes was judged a microtubule: unconfirmed.
- From the 1.13.0 review, still open: the kink at one guarded joint, one join lost to smoothing
  before the matcher, and one pair of microtubules.
- Final-review minors deferred: listed in the 1.14.0 release notes of the session.
