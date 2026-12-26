# EXP-008 — Deciding all joins of a stack at once (tried, not shipped)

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

- **Data:** the curated five-section stack (`--downscale 2`, `--workers 8`), scored with
  `pandorica score` against `truth_reviewed_2026-12-05.json`.
- **Identity check:** with both terms off, the stitched volume, the graph and
  `stitch_record.json` equal 1.9.0's byte for byte. This was checked on the curated stack and on
  12 synthetic stitches.
- **Outputs:** `pandorica_data/scratch-workspace/item3/` on the external drive.

## Result

| run | F1 | recall | precision | correct | missed | joins added / removed |
|---|---|---|---|---|---|---|
| per gap (1.9.0) | **0.937** | 0.976 | 0.900 | 1,197 | 29 | — |
| v1, both terms | 0.923 | 0.940 | 0.907 | 1,152 | 74 | +5 / −65 |
| v1, path only | 0.935 | 0.965 | 0.907 | 1,183 | 43 | +4 / −30 |
| v1, neighbour only | 0.923 | 0.948 | 0.900 | 1,162 | 64 | +5 / −44 |
| v2, both terms | 0.931 | 0.959 | 0.905 | 1,176 | 50 | +7 / −37 |
| v2, path only | 0.937 | 0.968 | 0.907 | 1,187 | 39 | +4 / −26 |
| v2, neighbour only | 0.929 | 0.964 | 0.896 | 1,182 | 44 | +9 / −20 |

- **v1** fitted both components of each term ("same" and "other") on the pairs today's score
  accepts. Nearly all of those are true joins, so "other" learned the spread of true joins:
  - path: 6.3° against 11°;
  - neighbour: 95–177 Å against 226–503 Å.

  True joins that bend or shift a little more than average were then penalised.
- **v2** fitted "other" on decoys: pairs where today's score rejects exactly one of the two
  joins. The components moved apart:
  - path: 6.9° against 12.7°;
  - neighbour: 140–254 Å against 430–843 Å.

  They still overlap a lot.
- Both versions mostly **remove** joins, and about two thirds of the removed joins are confirmed
  true. A penalty applies only when both joins are chosen, so the solver can always avoid it by
  dropping one join, at the cost of that join's score.
- The one wrong partner of the per-gap decision stays wrong.
- **Speed and memory:** the solve takes 0.1–0.3 s, and the whole step about 2 s. Peak memory is
  unchanged on the curated stack (0.74 → 0.71 GB).

## Conclusion

Not shipped. The shipped default (both terms) fails the ship rule, and no variant beats the
per-gap decision. Path-only ties on F1 with 10 fewer correct joins. Choosing it after this table
would mean selecting among variants on the test data.

Why it does not help here:
- the per-gap score already measures each join's offset against the local shift of nearby joins
  (a Gaussian neighbourhood 2,000 Å wide), so the neighbour term mostly counts that evidence twice;
- the path term's bend is in effect the difference of the two joints' direction mismatches, which
  the per-gap angle term already uses;
- on this stack the per-gap decision leaves little to gain (1 wrong partner, 29 missed joins).

The code stays on branch `item3/whole-stack-decision`, to pick up when more curated stacks exist.
One version is worth testing then: a path term that can only add joins, through pieces too short
to give their own direction. It should be judged on data other than the stack it was tuned on.

## Side finding: the tip-direction window

A tip's direction is the chord over 100 nm of path, starting 15 nm behind the tip (`DIR_SKIP_A`,
`DIR_LEN_A`). The 15 nm was set by hand in 1.6.0 (EXP-003) and had never been swept. With the
per-gap decision on the curated stack:

| window starts at | F1 | correct | wrong partner | missed |
|---|---|---|---|---|
| the tip (0 nm) | 0.936 | 1,203 | 1 | 23 |
| 15 nm along the path (default) | **0.937** | 1,197 | 1 | 29 |
| 30 nm along the path | 0.936 | 1,198 | 3 | 28 |
| 50 nm along the path | 0.929 | 1,187 | 6 | 39 |
| 75 nm along the path | 0.932 | 1,193 | 3 | 33 |
| 10 nm below the face | 0.932 | 1,194 | 3 | 32 |
| 20 nm below the face | 0.929 | 1,189 | 4 | 37 |
| 40 nm below the face | 0.926 | 1,189 | 6 | 37 |
| 60 nm below the face | 0.925 | 1,186 | 6 | 40 |

Starting anywhere from 0 to 30 nm along the path gives the same result. Starting further away,
whether measured along the path or as depth below the cut face, is worse: the part of the
microtubule nearest the joint predicts its continuation best. The default stays.

## Follow-up (2026-12-09)

EXP-009 re-examined this result. Once one joint of a path is known, it and the piece's own bend
explain 1.3% of the direction change at the next joint (430 true paths on the curated stack). A
path therefore factorises into its joints, and the best whole-stack decision is the set of best
per-gap decisions. The recommendation above, to test a path term that can only add joins, is
withdrawn: there is no evidence for such a term to use.
