# EXP-004 — Shape-context term of the search matcher, before its removal

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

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

The curated stack and reviewed ground truth of EXP-003 (a few unsure joins left out of the score).
`pandorica stitch --downscale 2 --workers 8 --constellation-weight W` for W in 0, 0.2, 0.3, 0.4,
0.5 and 0.8 (the option's help suggested 0.3–0.5), on the image-coarse path and on the graph-only
path (the same graphs without volumes). 1.7.0 writes no `stitch_record.json`, so the joins were read
back from the stitched graph; with the fix this gives exactly the joins of the 1.8.0 record. Scored
with `pandorica.stitch.score`. Runs are deterministic: repeated runs gave identical joins.

## Result

| weight | image path F1 | graph-only F1 |
|---|---|---|
| 0 (off; same joins as 1.8.0) | 0.937 | 0.936 |
| 0.2 | 0.937 | 0.937 |
| 0.3 | 0.938 | 0.938 |
| 0.4 | 0.938 | 0.937 |
| 0.5 | 0.935 | 0.936 |
| 0.8 | 0.937 | 0.936 |

Each weight changes under 1% of the joins against the term switched off.

## Conclusion

At its best weight, 0.3, the term adds a few curated joins on both paths (recall +0.3 points) and
removes one wrong-partner join on each; 0.2 and 0.4 gain a little less. At 0.5, inside the
suggested range, the image path is worse than without it (slightly lower recall, more wrong
partners). The gain is a few joins on one stack, and the best weight sits next to one that hurts,
so 1.8.0 removes the term (with its three options). With more curated stacks it can be measured
again from the 1.7.0 code.

## Side finding

The stitched graph did not always join the ends the join decision chose: the export turned each
piece of a chain by whichever end lay nearest the next piece, and attached a few short, slanted
pieces by their far end (well under 1% of the joins on the graph-only path, none on the image
path). Fixed in 1.8.0: pieces are turned by the Z rule of `face_endpoints`, ties included.
