# EXP-006 — Does 1.8.0 score better than 1.7.0 on the ground truth?

- **Date:** 2026-12-07
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.7.0 (release) against 1.8.0 (branch `release/1.8.0`, after the review fixes).

## Question

1.8.0 removes unused code and fixes the stretch clamp of the image pose, the graph-only seed and the
reading of hand-recorded poses (EXP-005). Do the scores against the ground truth we have get better,
stay the same, or get worse?

## Setup

Two kinds of ground truth:

- **Joins:** the curated five-section stack (1,226 joins after expert review), scored with
  `pandorica score` against `truth_reviewed_2026-12-05.json`. 1.8.0 was run with
  `pandorica stitch` (image path: the stack with its volumes, `--downscale 2`; graph-only path: the
  same graphs without volumes). The 1.7.0 numbers are those of EXP-004 at weight 0, the 1.7.0
  default.
- **Poses:** the hand-recorded poses of MaleMeiosis (4 interfaces) and Monopoles (10), which are
  right to within 160–640 Å (EXP-005), read about their stored centre. Both versions were run as
  `pandorica stitch` runs them (image coarse poses, then `stitch_sections` with its defaults; and
  the graph-only path), without the export. Pose error: RMS over the moving face's ends between
  the stitch's relative pose and the hand-recorded one. The hand poses of FemalePN are off by
  900–3,200 Å, so FemalePN is compared with the joins decided from the hand pose instead
  (EXP-005's reference run, before any 1.8.0 fix).

## Result

**Curated joins.**

| Path | 1.7.0 | 1.8.0 |
|---|---|---|
| Image | 1,197 correct, 1 wrong partner, F1 0.937 | 1,197 correct, 1 wrong partner, F1 0.937 |
| Graph-only | 1,198 correct, 2 wrong partners, F1 0.936 | 1,198 correct, 2 wrong partners, F1 0.935 |

The graph-only path decides one more join, at interface 07→08, to a piece the curator deleted;
the score counts it as not correct.

**Pose error against the hand-recorded poses, median (range), Å.**

| Stack, path | 1.7.0 | 1.8.0 |
|---|---|---|
| MaleMeiosis, image | 308 (225–658) | 308 (225–658), same joins |
| MaleMeiosis, graph-only | 1,051 (577–1,165) | 514 (193–1,112) |
| Monopoles, image | 419 (218–831) | 419 (218–831), same joins |
| Monopoles, graph-only | 3,226 (677–4,134), 6 interfaces with 0–7 joins | 630 (186–1,735), all connected |

**FemalePN, joins shared with the run from the hand pose.**

| Interface | Image path 1.7.0 | Image path 1.8.0 | Graph-only 1.7.0 | Graph-only 1.8.0 |
|---|---|---|---|---|
| sec09→sec10 (27) | 27 of 29 | 27 of 30 | 15 of 16 | 15 of 16 |
| sec10→sec11 (35) | 31 of 37 | 30 of 37 | 4 of 7 | 4 of 7 |
| sec11→sec12 (49) | 44 of 48 | 44 of 48 | 30 of 32 | 31 of 33 |
| sec12→sec13 (41) | 19 of 27 | 37 of 47 | 0 of 0 | 17 of 24 |

## Conclusion

- **On the curated joins, 1.8.0 scores the same as 1.7.0**: image path F1 0.937, graph-only F1
  0.935 against 0.936, from one join to a deleted piece. Correct joins and wrong partners are
  unchanged on both paths.
- **The image path is unchanged wherever 1.7.0 was right** (MaleMeiosis and Monopoles: same poses,
  same joins) **and better where it was wrong** (FemalePN sec12→sec13: 37 of the 41 reference joins
  instead of 19).
- **The graph-only path is much better on stacks whose section frames are offset**: Monopoles'
  median pose error falls from 3,226 to 630 Å and all 10 interfaces connect; MaleMeiosis' from
  1,051 to 514 Å.
- **Still weak:** the graph-only path on FemalePN (50–115 ends per face): 7–33 joins per interface
  and 14–46% matched, in both versions. Only one curated stack has join ground truth.
