# EXP-003 — Join decision against a curated Amira stitch

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-04 to 2026-12-05
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.6.0 (`matching/mt_endpoints.py`, `decide_joins` in `matching/matcher.py`,
  `_find_joins` in `pipeline/core.py`); baseline: pandorica 1.5.0.

## Question

How many of the microtubule joins that an expert accepts does the stitcher make, and how many does
it make that the expert would not? Then: which parts of the pipeline lose or invent joins, and does a
fitted join model fix them without breaking the alignment on stacks that have no ground truth?

## Ground truth

A short stack of consecutive sections, stitched with the Amira Serial Section Aligner and then
curated by hand. The data stay local; they are not in the repository.

- The stack file stores every Amira match as temporary; the curation lives only in the edited
  spatial graph (deleted pieces, trimmed tips, hand-added segments). A join counts as ground truth
  when both of its pieces survive in the edited graph.
- A set of doubtful cases was then reviewed by an expert, using a depth slider through the volume.
  A little over a third of the doubtful curated joins were judged wrong (all of them large sideways
  jumps), one join was added, and a few unsure cases were set aside.
- One reviewed case is still disputed. It is scored as wrong.

Scores: recall = share of the curated joins that were made; precision = share of the joins made that
are curated. A made join outside the curation is split into *wrong partner* (the curated join for
that end is a different one), *deleted piece* (one of its pieces was deleted by the curator, so the
curation cannot judge it), and *no evidence* (neither).

## What was wrong in 1.5.0 (about a quarter of the curated joins missed, before the review)

| cause | share of the lost joins |
|---|---|
| the assignment forces as many pairs as possible: in 84% of its cases the curated pair was cheaper than both pairs chosen instead | about 50% |
| the boundary zone was a fixed share of the depth and too thin: curated joins use ends further from the face | about 31% |
| the 30° direction gate on the in-plane direction blocks steep microtubules | about 11% |
| split at export, other steps | about 6% |

The end extraction also sorted each microtubule's points by Z, so for flat or wavy microtubules
(under a tenth of all) the "end" could be an interior point; for a small share of ends the tip moves
by more than 100 nm when taken along the path.

## Result (image-coarse path, reviewed ground truth)

| version | recall | precision | F1 |
|---|---|---|---|
| 1.5.0 | 0.749 | 0.829 | 0.787 |
| 1.6.0 | 0.958 | 0.900 | 0.928 |

Wrong partners fell from a sizeable group to a handful. Precision leaving out the deleted-piece
joins: 0.913 → 0.987. Of the reviewed cases, 1.6.0 makes 73% of the joins the expert confirmed and
23% of those the expert rejected (1.5.0: 14% and 20%).

Graph-only path (no volumes; poses solved from the microtubules): F1 0.574 with the search matcher's
pairs as joins, 0.936 with the join decision (almost no wrong partner).

The learned along/across slack ratio differs by gap, between about 1.2 and 2.7.

## Steps on the way (frozen alignment, mixture model, scored on reviewed ground truth)

| change | F1 |
|---|---|
| 100 nm zone, ends sorted by Z | 0.902 |
| tip taken along the path | 0.916 |
| + direction over 100 nm, skipping the last 15 nm | 0.918 |
| + learned along/across slack | 0.926–0.928 |
| + neighbours' shared shift | 0.929 |
| straightening bent tips (on top) | 0.929 |
| a simple fix instead (price for an unmatched end + 3D angle gate) | 0.886 |

The number of wrong partners fell with every step except the last, and the simple fix left many.
Bent-tip straightening was left out: no gain beyond one conflict.

## Checks while porting to the project code

- The production code reproduced the experiment's joins exactly before the fix below.
- The experiment's along/across ratio was too high by √2: its formula had a factor 2 under the
  square root, as if the sideways offset had two axes; in the plane it has one. With the fix:
  F1 0.927 instead of 0.929.
- The search matcher's clean-up filters (crossing repair, smoothness, rigid outliers) add nothing
  after the join decision (F1 0.927 with or without them) and were left out of it.
- An independent code review then found and fixed: directions stretched away from unit length
  by an anisotropic pose; a spread fit that collapsed when only one depth bin was populated; the
  missing normalisation of the along-fibre stretch in the offset density; directions rotated
  twice before the warp's tangent term. Final numbers above are after these fixes (F1 0.928).

## Stacks without ground truth (1.6.0)

On every test stack without truth, every interface stays accepted and chainable. On the largest
stack 1.6.0 makes a few percent more joins than 1.5.0, and the rotation rescue fires on some of its
interfaces.

## Limits

- One curated stack, a few interfaces. The numbers show the method works on this kind of data; they
  are not a general accuracy.
- The curation itself is good but not perfect: a large part of the doubtful curated joins were
  wrong.
- Joins to pieces the curator deleted cannot be judged and count against precision.
- The evaluation scripts live in the local scratch workspace, not in the repository.
