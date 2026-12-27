# EXP-005 — Are the hand-recorded poses right?

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-07
- **Status:** done
- **Data kind:** real
- **Code:** pandorica 1.8.0 (working tree before release).

## Question

Each of the test stacks has a `coarse_gt.json`: one pose per interface, set by hand in the napari
Coarse GT Recorder in May and June 2026. `pandorica score --data` measures the pose error against
them. On one interface the hand-recorded pose turned out to be off (1.8.0 changelog). Are the
others right?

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
affine exactly: even the closest poses keep a small distance from it.

The recorder rotated about the centre of the moving face's ends as it chose them on the recording
day (the lowest point of every microtubule in the bottom 15% of the section's Z range). That rule
reproduces the saved end counts (`n_moving`, `n_fixed`) on every interface, so the hand poses here
use that centre.

## Result

Reference: the joins affine with the higher NCC. The runs from the image and hand poses reach the
same affine within a small distance on every interface but one, where they differ a lot.

- **On the stacks with many microtubules per face, the hand-recorded poses are right** to within
  a few hundred ångströms, as close as the image poses are. They can score poses to a few hundred
  ångströms, not finer.
- **On the stack with few ends per face, all hand-recorded poses are off,** by several hundred
  ångströms up to a few µm; on one interface the shift is close but the angle is off. Its
  `coarse_gt.json` should not be used to score poses.
- **The image coarse pose is also wrong on a few interfaces.** On some of them (one with a rotation
  off by a large angle, one with a shift off by a few µm) the microtubule stage recovers: the runs
  from the image and the hand poses decide nearly the same joins. **One is not recovered** (shift
  off by a few µm). From the image poses the default path decides clearly fewer joins than from the
  hand pose, with a much worse image overlap (NCC) and a larger join residual; only about 70% of the
  joins from the image poses are shared. So the default output likely had wrong joins on this
  interface and missed a large share. Cause found and fixed the same day (see Follow-up).
- **The scorer read the hand poses about the wrong centre.** Since 1.6.0, `pandorica score --data`
  and the recorder take the centre of today's face ends (path tips within 100 nm of the face), not
  the recording-day centre, and `coarse_gt.json` did not store the centre. On the two large
  rotations this moves the pose by a few hundred to over a thousand ångströms; on the other
  interfaces by much less. Fixed the same day (see Follow-up).

## Side finding

The graph-only path fails on the largest stack: most interfaces are not connected, with almost no
decided joins where the image path has many, and the rest keep the coarse alignment
because their warp is too twisty. The run flags all of this for review. Its poses have the right
angle but are several thousand ångströms off in shift. `pandorica stitch` on those
graphs without volumes gives the same with 1.7.0 and 1.8.0, so the clean-up did not cause it. The
graph-only F1 of 0.936 holds for the curated stack only. Cause found and fixed the same day (see
Follow-up).

## Follow-up (2026-12-07)

The recorder now stores the rotation centre of each pose as `cx`, `cy`, and shows a saved pose about
it; `pandorica score --data` reads each pose about its stored centre and refuses a pose without one.
The `coarse_gt.json` files were given the recording-day centre: the old end rule reproduces the
saved `n_moving` and `n_fixed` on every interface, and the stored centres give the poses used in
this experiment to within 0.001 Å (the rounding). Nothing else in the files changed; the originals
are kept as a backup. One file still holds an entry that is not an interface of its dataset (it
predates unique section names); it was left as it is.

**The unrecovered interface.** The image pose had the right angle and the right stretch fit; a clamp
on the stretch moved it. The clamp held the area change to 0.90–1.10 and rescaled the linear part
about pixel (0, 0), but kept the shift fitted for the unclamped stretch, so the face centre moved.
The sections of that stack really differ in area by more than the clamp allowed, from the image fit
and the joins alike. Unclamped, the image poses are within a few hundred ångströms of the joins'
affine on every interface of the stack; clamped, two of them were off by several thousand. The
microtubule stage could not undo it: with image poses it matches only within 2,500 Å, and its
rotation rescue found the right angle but started from the moving ends' centroid without a shift,
far off, where too few pairs matched (it needs 3). On the other badly started interface the start
was also far off but matched enough pairs, and the rescue recovered the interface; the warp did not.
The interface still passed the quality check, which looks at the match fraction and the spread of
the pair shifts, not at their common offset.

The clamp is removed. With the code after the change, the default path finds about 90% of the joins
decided from the hand-recorded pose on that interface (before: under half), and the other
interfaces of the stack gain a few joins. The other test stacks keep the same poses and joins; the
curated stack keeps F1 0.937 on the image path (the graph-only path does not use image poses). On
the other stacks the clamp never acted; the overfit it was written for no longer occurs since
the stretch fit's sample count became adaptive in 1.7.0. The microtubule scale gate
(`gate_coarse_scale`) remains the check on the stretch.

**Graph-only path on the largest stack.** `register_section_stack` seeded the matcher with the
coarse rotation about the moving face's centre of ends and no shift; the rotation search does align
the two centres but passes on only its angle. The section frames of that stack are offset: the two
face centres lie further apart than the matcher's search radius (at most 2,500 Å), so on the failing
interfaces only wrong neighbours were in reach. It is not partial sections: once the centres are
aligned, nearly all ends of each face have a partner within 2ρ. On the curated stack the frames
already line up. The seed is now tried in place and with the centres aligned, and the one that
matches more ends is kept. On the largest stack all interfaces connect, and almost all of their
joins are also found by the image path. Curated: F1 0.935 (was 0.936), the same correct joins and
wrong partners plus one join to a piece the curator deleted. The other stack without images is
unchanged but for a join or two. The image path is not affected (same joins on all stacks). The warp
on the graph-only path is still often rejected as too twisty on the largest stack; that is fitted on
the search matcher's pairs and does not affect the joins.
