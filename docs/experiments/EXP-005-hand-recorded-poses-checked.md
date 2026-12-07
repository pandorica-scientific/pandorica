# EXP-005 — Are the hand-recorded poses right?

- **Date:** 2026-12-07
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.8.0 (working tree before release).

## Question

FemalePN, MaleMeiosis and Monopoles each have a `coarse_gt.json`: one pose per interface, set by
hand in the napari Coarse GT Recorder in May and June 2026. `pandorica score --data` measures the
pose error against them. On FemalePN sec11→sec12 the hand-recorded pose turned out to be off
(1.8.0 changelog). Are the other 17 right?

## Setup

For each interface, three candidate relative poses (section k+1 onto section k):

- **image**: the image coarse pose of the default path;
- **hand**: the hand-recorded pose;
- **graph**: the pose of the graph-only path (microtubules alone).

Two witnesses, neither of which is one of the candidates:

- **Joins.** The stitch was run three times, from the image poses, from the hand poses and on the
  graph-only path, with the default options. An affine map is fitted to each run's decided joins
  (one trimming pass at 3 × the median residual). Where runs from different starts reach the same
  affine, that affine does not depend on the start, and it is taken as the reference.
- **Images.** Normalised cross-correlation (NCC) of the band-passed top face of section k with the
  bottom face of section k+1 (maximum projection of 5 slices, at half resolution), mapped by each
  pose. An overlay figure was checked by eye on the interfaces where the poses disagree.

Distances are root-mean-square distances (Å) between two poses, over the bottom-face ends of section
k+1. A hand-recorded pose has rotation and x/y stretch but no shear, so it cannot fit the joins'
affine exactly: on stacks with many microtubules the closest poses are 90–300 Å from it.

The recorder rotated about the centre of the moving face's ends as it chose them on the recording
day (the lowest point of every microtubule in the bottom 15% of the section's Z range). That rule
reproduces the saved end counts (`n_moving`, `n_fixed`) on all 18 interfaces, so the hand poses here
use that centre. Scripts: `scratch-workspace/stitch-review/hand_pose_check.py`,
`hand_pose_centroid.py`, `hand_pose_table.py`, `hand_pose_join_overlap.py` (local, not in git).

## Result

Reference: the joins affine with the higher NCC. The runs from the image and hand poses reach the
same affine within 13 Å on every interface except FemalePN sec10→sec11 (102 Å), sec11→sec12 (84 Å)
and sec12→sec13 (2,147 Å, below).

| Stack | Interface | hand: Å from reference | image: Å from reference | NCC hand | NCC image | NCC reference |
|---|---|---|---|---|---|---|
| FemalePN | sec09→sec10 | 903 | 585 | 0.039 | 0.103 | 0.186 |
| FemalePN | sec10→sec11 | 1,266 | **2,807** | 0.054 | 0.005 | 0.166 |
| FemalePN | sec11→sec12 | 1,811 | 139 | 0.005 | 0.171 | 0.170 |
| FemalePN | sec12→sec13 | 3,199 | **3,494** | 0.000 | 0.004 | 0.253 |
| MaleMeiosis | 4→5 | 234 | 328 | 0.123 | 0.084 | 0.165 |
| MaleMeiosis | 5→6 | 493 | 797 | 0.059 | 0.069 | 0.124 |
| MaleMeiosis | 6→7 | 171 | 141 | 0.130 | 0.113 | 0.133 |
| MaleMeiosis | 7→8 | 467 | 616 | 0.108 | 0.109 | 0.137 |
| Monopoles | sec05→sec06 | 158 | 295 | 0.094 | 0.069 | 0.130 |
| Monopoles | sec06→sec07 | 190 | 292 | 0.098 | 0.068 | 0.093 |
| Monopoles | sec07→sec08 | 613 | 351 | 0.055 | 0.051 | 0.105 |
| Monopoles | sec08→sec09 | 255 | 214 | 0.063 | 0.088 | 0.101 |
| Monopoles | sec09→sec10 | 412 | 355 | 0.057 | 0.080 | 0.129 |
| Monopoles | sec10→sec11 | 396 | 110 | 0.049 | 0.101 | 0.099 |
| Monopoles | sec11→sec12 | 453 | 90 | 0.053 | 0.120 | 0.123 |
| Monopoles | sec12→sec13 | 400 | 230 | 0.075 | 0.097 | 0.126 |
| Monopoles | sec13→sec01 | 639 | 244 | 0.029 | 0.061 | 0.069 |
| Monopoles | sec01→sec02 | 420 | **44,786** | 0.039 | −0.001 | 0.036 |

## Conclusion

- **MaleMeiosis and Monopoles: the hand-recorded poses are right** to within 160–640 Å, as close as
  the image poses (90–800 Å, leaving out Monopoles sec01→sec02). They can score poses to a few
  hundred ångströms, not finer.
- **FemalePN: all four hand-recorded poses are off,** by 900–3,200 Å. On sec12→sec13 the shift is
  close (535 Å at the ends' centre) but the angle is 3.2° off. FemalePN has 50–115 ends per face,
  against 250–1,450 on the other two stacks. Its `coarse_gt.json` should not be used to score poses.
- **The image coarse pose is also wrong on three interfaces** (bold). Monopoles sec01→sec02
  (rotation off by 131°) and FemalePN sec10→sec11 (shift off by about 2.5 µm) are recovered by the
  microtubule stage: the runs from the image and the hand poses decide the same joins (1,019 of
  about 1,030, and 31 of about 36). **FemalePN sec12→sec13 is not recovered** (shift off by about
  3.2 µm). From the image poses the default path decides 27 joins; from the hand poses it decides 41,
  with a much better image overlap (NCC 0.253 against 0.075) and a smaller join residual (181 against
  879 Å). Only 19 joins are shared, so the default output likely has wrong joins on this interface
  and misses about 22. Cause found and fixed the same day (see Follow-up).
- **The scorer reads the hand poses about the wrong centre.** Since 1.6.0, `pandorica score --data`
  and the recorder take the centre of today's face ends (path tips within 100 nm of the face), not
  the recording-day centre, and `coarse_gt.json` does not store the centre. On the two large
  rotations this moves the pose by 1,343 Å (FemalePN sec12→sec13, −89°) and 242 Å (MaleMeiosis 4→5,
  +39°); on the other 16 interfaces by 2–187 Å. Fixed the same day (see Follow-up).

## Side finding

The graph-only path fails on Monopoles: 6 of 10 interfaces (sec05→sec06 to sec10→sec11) are not
connected, with 0–7 decided joins against about 1,050 on the image path, and the other 4 keep the
coarse alignment because their warp is too twisty. The run flags all of this for review. Its poses
have the right angle (within 1.2°) but are 2,900–4,200 Å off in shift. `pandorica stitch` on the
Monopoles graphs without volumes gives the same with 1.7.0 and 1.8.0, so the clean-up did not cause
it. The graph-only F1 of 0.936 holds for the curated stack only. Cause found and fixed the same day
(see Follow-up).

## Follow-up (2026-12-07)

The recorder now stores the rotation centre of each pose as `cx`, `cy`, and shows a saved pose about
it; `pandorica score --data` reads each pose about its stored centre and refuses a pose without one.
The three `coarse_gt.json` files were given the recording-day centre: the old end rule reproduces
the saved `n_moving` and `n_fixed` on all 18 interfaces, and the stored centres give the poses used
in this experiment to within 0.001 Å (the rounding). Nothing else in the files changed; the
originals are kept as a backup on the data drive. The MaleMeiosis file still holds one entry,
`T0391_worm13_metaphase02->T0391_worm13_metaphase02`, that is not an interface of the dataset (it
predates unique section names); it was left as it is.

**FemalePN sec12→sec13.** The image pose had the right angle and the right stretch fit; a clamp
on the stretch moved it. The clamp held the area change to 0.90–1.10 and rescaled the linear part
about pixel (0, 0), but kept the shift fitted for the unclamped stretch, so the face centre moved.
FemalePN sections really differ in area: 1.112, 0.837, 1.009 and 1.174 on its four interfaces, from
the image fit and the joins alike. Unclamped, the image poses are 228, 539, 190 and 239 Å from the
joins' affine (clamped: 590, 2,792, 190 and 3,494 Å). The microtubule stage could not undo it: with
image poses it matches only within 2,500 Å, and its rotation rescue found the right angle but
started from the moving ends' centroid without a shift, 10,040 Å off, where 2 pairs matched and it
needs 3. On sec10→sec11 that start was 3,772 Å off, matched 7 pairs, and the rescue recovered the
interface; the warp did not. The interface still passed the quality check, which looks at the match
fraction (0.40) and the spread of the pair shifts (0.45 ρ), not at their common offset.

The clamp is removed. With the code after the change, the default path decides 47 joins on
sec12→sec13 (was 27), 37 of the 41 decided from the hand-recorded pose (was 19), and 30, 37 and 48
on the other three FemalePN interfaces (27, 30 and 44 of them shared with the hand start; before:
27, 31, 44). MaleMeiosis and Monopoles keep the same poses and joins; the curated stack keeps
F1 0.937 on the image path (the graph-only path does not use image poses). On MaleMeiosis no stretch
fit reaches 12 inliers, and on Monopoles every committed area change lies in 0.94–1.03, so the clamp
never acted there; the overfit it was written for (Monopoles sec12→sec13, area 1.12) no longer
occurs since the stretch fit's sample count became adaptive in 1.7.0. The microtubule scale gate
(`gate_coarse_scale`) remains the check on the stretch.

**Graph-only path on Monopoles.** `register_section_stack` seeded the matcher with the coarse
rotation about the moving face's centre of ends and no shift; the rotation search does align the two
centres but passes on only its angle. Monopoles' section frames are offset: the two face centres lie
1,450–4,875 Å apart, and the in-place seed was 3,100–4,400 Å from the joins' alignment on the 6
failing interfaces and 1,500–2,500 Å on the 4 that worked. The matcher looks for a partner within
2,500 Å at most, so on the 6 only wrong neighbours were in reach. It is not partial sections: once
the centres are aligned, 92–99% of the ends of each face have a partner within 2ρ. On the curated
stack the frames already line up (seed 410–955 Å off). The seed is now tried in place and with the
centres aligned, and the one that matches more ends is kept. Monopoles: all 10 interfaces connected,
772–1,097 joins each, 10,044 of the image path's 10,538 joins shared. Curated: F1 0.935 (was 0.936),
the same 1,198 correct joins and 2 wrong partners plus one join to a piece the curator deleted.
MaleMeiosis graph-only: unchanged but for +1 and −3 joins on two interfaces. The image path is not
affected (same joins on all three stacks). The warp on the graph-only path is still often rejected
as too twisty (8 of 10 Monopoles interfaces); that is fitted on the search matcher's pairs and does
not affect the joins.
