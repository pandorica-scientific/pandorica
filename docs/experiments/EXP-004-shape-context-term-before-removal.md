# EXP-004 — Shape-context term of the search matcher, before its removal

- **Date:** 2026-12-07
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.7.0 (`git show 42c6c30`; `matching/constellation.py`, option
  `constellation_weight`), with the 1.8.0 chain-orientation fix applied so that the stitched graph
  holds the decided joins; compared with pandorica 1.8.0.

## Question

1.7.0 could blend a shape-context term into the search matcher that drives the warp search: each
candidate pair was also scored on how well the pattern of its 10 nearest boundary neighbours
(within 6 ρ) agrees, meant to separate parallel neighbours in dense bundles. It was off by default
(`constellation_weight = 0`) and had never been measured. Does it improve the joins?

## Setup

The curated five-section stack and reviewed ground truth of EXP-003 (1,226 joins; 3 unsure joins
left out of the score). `pandorica stitch --downscale 2 --workers 8 --constellation-weight W` for W in
0, 0.2, 0.3, 0.4, 0.5 and 0.8 (the option's help suggested 0.3–0.5), on the image-coarse path and on
the graph-only path (the same graphs without volumes). 1.7.0 writes no `stitch_record.json`, so the
joins were read back from the stitched graph; with the fix this gives exactly the joins of the 1.8.0
record. Scored with `pandorica.stitch.score`. Runs are deterministic: repeated runs gave identical
joins.

## Result

| weight | image path: correct | wrong partner | F1 | graph-only: correct | wrong partner | F1 |
|---|---|---|---|---|---|---|
| 0 (off; same joins as 1.8.0) | 1,197 | 1 | 0.937 | 1,198 | 2 | 0.936 |
| 0.2 | 1,198 | 1 | 0.937 | 1,200 | 1 | 0.937 |
| 0.3 | 1,200 | 0 | 0.938 | 1,202 | 1 | 0.938 |
| 0.4 | 1,200 | 0 | 0.938 | 1,200 | 1 | 0.937 |
| 0.5 | 1,196 | 3 | 0.935 | 1,199 | 2 | 0.936 |
| 0.8 | 1,198 | 1 | 0.937 | 1,199 | 2 | 0.936 |

Each weight changes 3 to 12 of about 1,335 joins against the term switched off.

## Conclusion

At its best weight, 0.3, the term adds 3 curated joins on the image path and 4 on the graph-only
path (recall +0.3 points on both) and removes one wrong-partner join on each; 0.2 and 0.4 gain 1–3.
At 0.5, inside the suggested range, the image path is worse than without it (1 curated join fewer,
2 wrong partners more). The gain is a few joins on one stack, and
the best weight sits next to one that hurts, so 1.8.0 removes the term (with its three options). With
more curated stacks it can be measured again from the 1.7.0 code.

## Side finding

The stitched graph did not always join the ends the join decision chose: the export turned each
piece of a chain by whichever end lay nearest the next piece, and attached 3 short, slanted pieces
by their far end (3 of 1,337 joins on the graph-only path, none on the image path). Fixed in 1.8.0:
pieces are turned by the Z rule of `face_endpoints`, ties included.
