# EXP-006 — Does 1.8.0 score better than 1.7.0 on the ground truth?

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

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

- **Joins:** the curated stack (joins after expert review), scored with `pandorica score` against
  the reviewed truth. 1.8.0 was run with `pandorica stitch` (image path: the stack with its volumes,
  `--downscale 2`; graph-only path: the same graphs without volumes). The 1.7.0 numbers are those of
  EXP-004 at weight 0, the 1.7.0 default.
- **Poses:** the hand-recorded poses of two test stacks, which are right to within a few hundred
  ångströms (EXP-005), read about their stored centre. Both versions were run as `pandorica stitch`
  runs them (image coarse poses, then `stitch_sections` with its defaults; and the graph-only path),
  without the export. Pose error: RMS over the moving face's ends between the stitch's relative pose
  and the hand-recorded one. The hand poses of the stack with few ends per face are off (EXP-005),
  so that stack is compared with the joins decided from the hand pose instead (EXP-005's reference
  run, before any 1.8.0 fix).

## Result

**Curated joins.**

| Path | 1.7.0 F1 | 1.8.0 F1 |
|---|---|---|
| Image | 0.937 | 0.937 |
| Graph-only | 0.936 | 0.935 |

Correct joins and wrong partners are the same in both versions on both paths. The graph-only path
decides one more join, to a piece the curator deleted; the score counts it as not correct.

**Pose error against the hand-recorded poses, median.**

- Image path, both stacks: identical to 1.7.0, with the same joins.
- Graph-only path, the stack with offset section frames: the median error falls by about 80% and
  every interface now connects (1.7.0: most interfaces had almost no joins).
- Graph-only path, the other stack: the median error halves.

**The stack with few ends per face, joins shared with the run from the hand pose.** On most of its
interfaces both versions share about the same joins on both paths. On the interface that was
wrong in 1.7.0 (EXP-005), the image path now shares about 90% of the reference joins instead of
under half, and the graph-only path, which found none, now finds a good part of them.

## Conclusion

- **On the curated joins, 1.8.0 scores the same as 1.7.0**: image path F1 0.937, graph-only F1
  0.935 against 0.936, from one join to a deleted piece. Correct joins and wrong partners are
  unchanged on both paths.
- **The image path is unchanged wherever 1.7.0 was right** (same poses, same joins) **and better
  where it was wrong** (the interface of EXP-005).
- **The graph-only path is much better on stacks whose section frames are offset**: the median pose
  error falls by about 80% on one stack and by about half on another.
- **Still weak:** the graph-only path on the stack with few ends per face: few joins per interface
  and under half the ends matched, in both versions. Only one curated stack has join ground truth.
