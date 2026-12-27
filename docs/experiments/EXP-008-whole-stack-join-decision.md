# EXP-008 — Deciding all joins of a stack at once (tried, not shipped)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-08
- **Status:** done. The result is negative; the code is kept for later.
- **Data kind:** real
- **Code:** pandorica 1.9.0 (`cd55004`, the decision per gap) against branch
  `item3/whole-stack-decision` (`31854d5`, kept unmerged).

## Question

Today each gap decides its joins alone. A one-to-one assignment keeps the pairs whose fitted
log likelihood ratio, "same microtubule" against "unrelated end", is positive. In dense regions and
bundles, a microtubule might take its neighbour's partner, and a short piece's own direction says
little about where it continues. The question was whether one decision for the whole stack does
better. Two kinds of evidence link two joins together:

1. **Path term.** Two joins through one piece (q → p at gap k−1, p → r at gap k). The term
   measures the bend between q's direction, turned by p's own bend, and r's direction.
2. **Neighbour term.** Two joins at one gap whose fixed-side ends lie within 1,000 Å. It measures
   the difference between their offsets. Each term is divided by the larger of the two joins'
   neighbour counts, so a bundle does not pile up evidence.

Each term is a fitted log likelihood ratio, capped at ±10 (no hand weights), added to today's
score. All joins with a score above −3 are then decided exactly in one integer program
(`scipy.optimize.milp`, HiGHS), with each end joined at most once.

Ship rule, set before the measurement: curated F1 at least 0.937, today's value.

## Setup

- **Data:** the curated stack (`--downscale 2`, `--workers 8`), scored with `pandorica score`
  against the reviewed truth.
- **Identity check:** with both terms off, the stitched volume, the graph and
  `stitch_record.json` equal 1.9.0's byte for byte. This was checked on the curated stack and on
  12 synthetic stitches.

## Result

| run | F1 | recall | precision |
|---|---|---|---|
| per gap (1.9.0) | **0.937** | 0.976 | 0.900 |
| v1, both terms | 0.923 | 0.940 | 0.907 |
| v1, path only | 0.935 | 0.965 | 0.907 |
| v1, neighbour only | 0.923 | 0.948 | 0.900 |
| v2, both terms | 0.931 | 0.959 | 0.905 |
| v2, path only | 0.937 | 0.968 | 0.907 |
| v2, neighbour only | 0.929 | 0.964 | 0.896 |

- **v1** fitted both components of each term ("same" and "other") on the pairs today's score
  accepts. Nearly all of those are true joins, so "other" learned the spread of true joins, and
  true joins that bend or shift a little more than average were then penalised.
- **v2** fitted "other" on decoys: pairs where today's score rejects exactly one of the two
  joins. The components moved apart, but they still overlap a lot.
- Both versions mostly **remove** joins (many more removed than added), and about two thirds of the
  removed joins are confirmed true. A penalty applies only when both joins are chosen, so the
  solver can always avoid it by dropping one join, at the cost of that join's score.
- The one wrong partner of the per-gap decision stays wrong.
- **Speed and memory:** the solve takes a negligible part of the step. Peak memory is unchanged on
  the curated stack.

## Conclusion

Not shipped. The shipped default (both terms) fails the ship rule, and no variant beats the
per-gap decision. Path-only ties on F1 with lower recall. Choosing it after this table would mean
selecting among variants on the test data.

Why it does not help here:
- the per-gap score already measures each join's offset against the local shift of nearby joins
  (a Gaussian neighbourhood 2,000 Å wide), so the neighbour term mostly counts that evidence twice;
- the path term's bend is in effect the difference of the two joints' direction mismatches, which
  the per-gap angle term already uses;
- on this stack the per-gap decision leaves little to gain (one wrong partner, about 2% of the
  curated joins missed).

The code stays on branch `item3/whole-stack-decision`, to pick up when more curated stacks exist.
One version is worth testing then: a path term that can only add joins, through pieces too short
to give their own direction. It should be judged on data other than the stack it was tuned on.

## Side finding: the tip-direction window

A tip's direction is the chord over 100 nm of path, starting 15 nm behind the tip (`DIR_SKIP_A`,
`DIR_LEN_A`). The 15 nm was set by hand in 1.6.0 (EXP-003) and had never been swept. With the
per-gap decision on the curated stack:

| window starts at | F1 |
|---|---|
| the tip (0 nm) | 0.936 |
| 15 nm along the path (default) | **0.937** |
| 30 nm along the path | 0.936 |
| 50 nm along the path | 0.929 |
| 75 nm along the path | 0.932 |
| 10 nm below the face | 0.932 |
| 20 nm below the face | 0.929 |
| 40 nm below the face | 0.926 |
| 60 nm below the face | 0.925 |

Starting anywhere from 0 to 30 nm along the path gives the same result. Starting further away,
whether measured along the path or as depth below the cut face, is worse: the part of the
microtubule nearest the joint predicts its continuation best. The default stays.

## Follow-up (2026-12-09)

EXP-009 re-examined this result. Once one joint of a path is known, it and the piece's own bend
explain 1.3% of the direction change at the next joint (measured over the true paths of the curated
stack). A path therefore factorises into its joints, and the best whole-stack decision is the set
of best per-gap decisions. The recommendation above, to test a path term that can only add joins,
is withdrawn: there is no evidence for such a term to use.
