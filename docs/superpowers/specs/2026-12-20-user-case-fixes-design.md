# Fixes from the first four shared cases: pose rescue, local warp softening, image fill

Design, 2026-12-20, revised after the review agent's report (rulings at the end). Robert agreed
to items 1–3 of the proposal on 2026-12-20 and asked to replace the 30% join check (item 4)
with a confidence for each join. That is research first and is not part of this build (see "Not
in this build").

Extended 2026-12-21 with items 5 and 6, after the tests of the evening of 2026-12-20: the final
microtubule warp fitted where the microtubules cross the faces and checked against the image
(item 5), and a fill kept only when its gain is larger than its own noise (item 6). Robert asked
to choose item 5's open details "based on experiment and evidence"; item 6's level is explained
under item 6. Everything ships together as 1.16.0 (his call).

Extended again on 2026-12-21 (items 7 and 8). Robert asked why item 6's level is a fixed number
("can it be derived from current data based on some evidence prior?") and then: "add to the
design plan to look for any hardcoded number and check if it can be replaced with a number that
is derived per dataset based on image data or mt". Item 7 sets the two image rules (the fill's
keep rule and the microtubule warp's image check) from each run's own data: a noise measured on
the cut's own faces and, for the fill, a centre from scrambled fills at the cut. Item 8 is the
sweep of every other fixed number.

## Why

Four cases that users shared with `--share` (1.15.0) showed three faults. Each was measured with a
patch on the cases' own data (scripts in `scratch-workspace/user-cases-eval/`).

1. **The pose rescue keeps the shift of the moving section's own frame.** It turns the moving
   ends about their own centre by the angle its rotation search found and moves them nowhere
   (`_centroid_rotation_seed(angle, mov_eps)`); the rigid fit that follows can only recover a
   shift within the matcher's 2,500 Å. At grid changes and where the image pose failed, the
   frames differ by µm, so the rescue's rotation is right but its match stays low and it is
   rejected. Example: case 2, grid change at cut 15: the rotation (−5.6°) is right, but the
   shift is 4.4 µm off, and the cut gets 25%, under the 0.3 limit. Cuts 16 and 20 keep an image
   pose about 70° wrong (Robert's comment 6).
2. **A microtubule warp is refused as a whole for a few local spots.** In case 4, 9 of 11 warps
   fail the twist limit (curl 0.32–0.46 against 0.3). Over the face, 0% of the area is above the
   limit; the failures are 1–5 check points per cut, each 1–3 ρ from a few joins whose offset
   differs from their neighbours' by 2–4 ρ. They are not crossed joins: removing the crossed
   joins changes nothing, removing the odd joins passes. The guard can only smooth every join
   alike (ladder 0, 1, 5, 20, 100) and drops the warp when the last rung fails. The curated
   stack's cut 06->07 is refused the same way in 1.15.0.
3. **The image fill is refused almost everywhere.** Users: 0 cuts filled; bench: 6 of 22. Two
   causes. First, a few false image matches make the guard refuse the fit; the test that would
   drop them (`disagreeing_matches`) runs only after the guard accepted, and then refuses the
   whole cut. Second, every microtubule end of both faces is pinned at zero, and ρ is the
   median spacing of all fit points, which the dense ends set (a few hundred Å). The image
   matches lie on a 16 × 16 grid, 5,450 Å apart on case 4, so they are fitted on a scale far
   too fine.

## Goal

- Recover a pose the image got wrong when the microtubules clearly show a better one.
- Keep a warp's good part when only a few joins break it.
- Fill the cuts the image can align, and never make a cut's faces agree less.

**Anti-goals** (a failure even if the code works):
- A cut that is rescued, warped or filled correctly in 1.15.0 gets worse.
- A join is made or broken by items 1 or 2 at a cut they do not trigger on.
- A joined pair is pulled apart by the fill.
- A warp is stacked on another warp: every warp stays one fit from the current joins.

**Non-goals:**
- Changing the 0.3 join check (`chainable`). See "Not in this build".
- Softening the warps of the join search, of the rescue's scoring and of the image fill.
- New command-line options. Everything is on by default; each item has a switch in Python
  (item 1: `rescue_coarse_poses(..., vote=False)`; item 2: `CutSettings.soften`; item 3:
  `image_residual_warps(..., joins=None)` keeps today's pins, the rest of item 3 has no
  switch).

## Build order

Items 1 and 2 first. With them, FemalePN, MaleMeiosis and Monopoles must stay byte-identical in
volume and graph (only Monopoles' rescue record numbers may change), and the curated stack may
change only at 06->07. Then item 3, which changes every stack with faces. Items 5 and 6 come
last (stage 4); they change every cut with joins. Item 7 replaces item 6's level and item 5's
image-check margin, and makes both checks undo the warp exactly, before the stage 4 runs. Item 8 decides, number by number, what else is built
before 1.16.0 (Robert's ruling on the list). Item 9 (graph points outside the volume removed
on loading) goes in before the bench is run again; it changes the curated stack and MaleMeiosis
everywhere and FemalePN and Monopoles at a few points.

## 1. Pose rescue with a shift vote

`rescue_coarse_poses` (`pipeline/core.py`), called from `stitch_sections` (`pipeline/stitcher.py`).

- **When:** at a cut where the first pass's single-pass match is under the gate (as today) **or**
  its decided joins (`qc.match_fraction`) are. `stitch_sections` passes both lists.
- **Candidates,** in this order:
  1. the image pose (its decided joins are known from the first pass);
  2. the microtubule pose (`_rescue_relative`: rotation search, rigid fit, stretch recovery).
     When the search angle's seed matches too few ends for the rigid fit, the seed itself (the
     moving ends turned in place by the search angle) is the candidate, so its vote below can
     still find the shift;
  3. the image pose with its shift moved by the vote;
  4. the microtubule pose with its shift moved by the vote.

  A vote candidate is added only when the vote's peak is at least 3 times the background and
  the peak lies more than one bin (100 Å) from zero.
- **The vote** (`_shift_vote(ref_xy, mov_xy)`): the offsets from every moving end, as the
  candidate places it, to every reference end within 1.5 µm (15,000 Å); at least 10 offsets, or
  no vote; a 2-D histogram of 100 Å bins over ±1.5 µm; each bin summed with its 8 neighbours,
  with zeros outside the histogram (no wrap-around); the peak is the centre of the highest bin
  (the first in row order on ties), and the background is the median of the summed histogram,
  at least 1. The offsets are added up in chunks, so memory stays bounded on faces with
  thousands of ends. The 15,000 Å and 100 Å are the values measured; coordinates are always Å.
- **Score:** the decided-join fraction of `_warp_cut` under each candidate, with the main pass's
  settings but no softening, so a candidate is judged by the joins it will get.
  `_rescue_relative` returns the microtubule candidate's score, which it already computes.
- **Adopt** the candidate with the highest score (ties: the earlier one) when:
  - its score is at least the image pose's + 0.10;
  - it has at least 4 decided joins (on a face of 10 ends or fewer, one chance join is 0.10);
  - for a vote candidate, its score is at least its own base candidate's + 0.05 (a shift snapped
    to 100 Å bins must not replace an equal rotation-only fit, as at Monopoles sec01->sec02,
    where both score 0.86).

  No 0.3 floor: on faces with no continuation (40 neighbours mirrored, 29 faces from different
  cases) the whole search reaches at most 0.03 decided joins, and turned placements of the
  curated truth at most 0.074. This drops today's "the rescue must reach 0.3" for placing a
  section. Whether the cut's microtubules are **joined** is still decided by the 0.3 check, so a
  cut placed at 0.21 is aligned but not chained.
- **Scale check:** a cut rescued with a vote candidate is not scale-checked. The check's
  rotation-only pose turns in place and would drop the vote's shift, so it could only keep the
  stretch there.
- **Record:** a `Rescue` named tuple `(k, image_angle, new_angle, image_match, new_match, aniso,
  source, shift)`. `source` is `"MT"`, `"image + shift"` or `"MT + shift"`; `shift` is the vote's
  move in Å, or `None`. `new_angle` is the adopted pose's angle. `image_match` and `new_match` are
  decided-join fractions; today they are the single-pass match, or the search fraction when the
  stretch is recovered. So Monopoles' record numbers change while its pose does not.
  - Readers to update:
    - the rescue lines and record in `cli.py`, which unpack 6-tuples;
    - `_cut_line`, which says "the image rotation was wrong";
    - the "rescue" explanation;
    - `report/view.py` ("turned by …").

    Each must say "shifted by … µm" for an image + shift rescue. The run record's `rescues` keep
    `mt_deg` and `mt_match` (older records) and gain `source` and `shift_um`.
- **Work:** each triggered cut runs one rotation search (as today) and at most two more
  `_warp_cut` calls (the vote candidates), in the pool. The trigger fired at 13 cuts across
  the four cases; time cases 2 and 3 as well as Monopoles.

Measured with the patch (`fix_replay.py --rescue-vote 0.1 --vote-trigger-joins`): case 2 goes
from 15 to 18 of 20 cuts joined (16 and 20 corrected), case 3 from 25 to 26 of 35; case 1, case
4 and the four bench stacks are unchanged (Monopoles sec01->sec02 keeps its rescue). The patch
had no 4-join rule, no 0.05 rule and no seed fallback; the cuts must be re-measured.

## 2. Local softening of a refused warp

`fit_guarded_warp` (`transform/warp.py`) gets `soften: bool = False`; `WarpSettings.fit` passes
it; `CutSettings` gets `soften: bool = False`.

- Runs only when every rung of the ladder fails and `soften` is on. A warp that passes today is
  returned exactly as today.
- Start: every pair at the last rung's smoothing (100, ρ-normalised).
- **Deviation** of each pair: the distance (ρ) between its displacement and the median
  displacement (per component) of its 6 nearest other pairs by source position.
- **Each round:**
  1. Find the check points over the limit, on det J or on twist: grid points by the grid's own
     differences, border dropped as the certificate drops it, and mesh points by their point
     differences.
  2. For each such point, take its 6 nearest pairs that lie within 3 ρ (the nearest pair is
     always taken) and whose smoothing is under the cap. Pick the one with the largest
     deviation; ties go to the nearer pair.
  3. Multiply the picked pairs' smoothing by 10, capped at 10⁵. A tangent-step point (the
     tangent term) carries its own pair's smoothing.
  4. Refit with per-point smoothing (`RBFInterpolator` takes an array) and check the certificate
     as today.
- **Stop:**
  - accepted: the certificate passes;
  - refused:
    - no check point is over the limit while the certificate fails;
    - no pair is left to soften;
    - more pairs are softened than the smaller of 20 and 5% of the pairs (rounded up);
    - 10 rounds have run.

  A refused field is the ladder's own last fit, with `softened = 0`, so a cut that stays refused
  keeps today's certificate and log reason. The prototype needed at most 4 rounds and 16 pairs.
- `GuardedWarp` gains `softened: int = 0`, the number of pairs whose smoothing was raised. A
  softened field reports `smoothing` = the start (100).
- **Used by** the final microtubule warp only:
  - `_warp_cut` when `cut.soften` (the main pass and the re-warp of rescued or scale-checked
    cuts);
  - `_register_cut` (graph-only path) for its warp refitted on the decided joins.

  The join search's refits, the rescue's and scale check's scoring and the image fill do not
  soften.
- **Joins are not changed:** a softened pair stays joined; the warp just follows it less.
  - The interface's confidence gains `warp_softened` (count), only when above 0.
  - The cut's log line shows `[warp passed after softening N joins]`.
  - The run record's cut gains `warp_softened`.

Measured (`relax_test.py`, warp omega 0.3), on the pairs after the vertical-jog cut. The
production fit uses the pairs before it, so case 4 must be re-measured (curated 06->07: 326
pairs either way):
- Case 4: all 9 refused warps pass, 3–16 joins softened, curl 0.24–0.30.
- Curated 06->07: passes with 2 softened, both correct joins in the truth.
- Softened joins' ends stay 730–1,800 Å apart (median per cut); the others stay a median of
  150–270 Å apart, as now.

## 3. Image fill

`_fill_cut` and `image_residual_warps` (`image_warp.py`).

1. **Drop disagreeing matches before the fit.** Flag the block matches with
   `disagreeing_matches` (same settings as today) and fit without them; fewer than 4 left is
   `TOO_FEW`. The `DISAGREE` outcome goes away: today it is reached only after the guard
   accepted.
2. **Pin both ends of every chained join, and nothing else.** The export moves the upper face's
   ends by half the fill at their own posed position and the lower face's ends by minus half
   at theirs. So a pair stays joined only if the fill is zero at both ends. The anchors are each
   join's lower end (the top face of section k) and its upper end posed by the cut's relative
   pose, as today's anchors are. The microtubule mask for block matching still covers every end
   of both faces, as today.
3. **ρ from the image matches.** The fit is normalised by the median nearest-neighbour spacing
   of the kept image matches (Å), after removing near-copies (matches within `near` = half / 8
   face pixels of an earlier one, as `disagreeing_matches` defines them).
4. **Keep a fill only when it improves the faces it was not fitted on.**
   - The kept matches are split by their grid cell, like a chessboard. Each half is fitted alone,
     with the same pins and settings, and scored on the pixels nearest to the other half's
     matches.
   - Score: the correlation of the two faces after a band-pass filter (a Gaussian of 1 face pixel
     minus one of 12), with the moving face aligned by pose and microtubule warp, with and
     without the half's fill.
   - The pixels scored are those the moving face covers in both alignments (an image of ones,
     warped with the same maps, above 0.5) and where the fixed face is not exactly 0 (padding).
     The mask is eroded by 4 pixels on every side (9 × 9), the same for both scores, and must
     keep at least 500 pixels.
   - The fill on all kept matches is used only when both halves improve the score. Otherwise
     (a half worse, a half refused by the guard or with fewer than 4 matches, too few pixels)
     the outcome is `NOT_BETTER = "not shown to help"` and the cut gets no fill. **Item 6
     replaces "both halves improve" with "the mean gain is larger than its noise".**

   A check on the matches' own pixels would pass almost always: block matching picks the
   displacement that raises the correlation there.

- **Interface:** `image_residual_warps(..., joins: Sequence[Sequence[tuple[int, int]]] | None =
  None)`: per cut, the `(reference id, moving id)` of its chained joins (empty at a cut that is
  not chained). The fill looks them up among its own face ends; a pair it cannot find is
  skipped. `None` pins every end of both faces, as today. The command line passes the joins of
  `result.base.interfaces` where `qc.chainable`; image-only runs have no ends to pin.
- **Log:** under the fill summary, one line per cut: outcome, matches kept and dropped, face
  agreement of the two halves without and with their fill. Example: `sec01->sec02: filled, 33
  matches (4 dropped as disagreeing), held-out agreement 0.124 -> 0.151 and 0.118 -> 0.139`.
  `FillResult` gains `details` (per cut: matches, dropped, the two halves' scores).
- `disagreement_threshold=None` still turns the test off (no match dropped).

Measured on case 4 (`fix_replay.py --fill-probe all`, omega 0.3, with 1.15.0's refused
microtubule warps, pinning top-face ends only, the check not held out): 10 of 11 cuts filled,
against 0 today. Mean face agreement went from 0.094 (no fill) to 0.121, better at every filled
cut. Pinning no ends where the microtubule warp was refused gave a higher mean (0.133) but was
worse than no fill at 3 cuts. Items 2 and 3 change the input of this measurement, so it must be
repeated with both.

## 5. The final microtubule warp fitted at the faces, checked against the image

`_final_warp` (`core.py`) for the fit; the image check is its own step right after the stitch
(`image_warp.check_mt_warps`, `stitcher.refuse_warps`), before anything reads the warps.

**Why.** The final warp is fitted on the raw tip positions. A tip lies 120–280 Å from its face
(`tilt_test.py`) and most microtubules cross the cut at a slant, so the two raw tips of a joined
pair are apart in x and y by the slant times the gap, even where the sections are placed
perfectly. The warp stretches the face to close that gap: a false stretch. Judged by the image
(band-pass agreement of the two faces, decided and scored on different halves of a chessboard of
64 px cells), today's warp makes the faces agree worse than the pose alone (by more than 0.01) at
case 3 19 of 26 cuts, case 2 9 of 18, case 4 6 of 11, case 1 2 of 8, curated 2 of 4,
FemalePN 1 of 4 (`warp_options.py`). Robert's comment on case 3 cut 34→35 ("the pose
only gives much better match") is one of them.

**Change** (the final warp of each cut only; the warps of the join search are not changed):
1. **Tips moved to their faces.** For each chained join, the slope `s` is the in-plane part of
   the pair's mean direction over its z part (z at least 0.25 of the unit direction, so at most
   4:1). The moving tip is moved by `-β s z_m` and the reference tip by `+β s z_r`, where `z` is
   each tip's distance from its face (`FaceEnds.zgap`). The share `β` is fitted per cut, together
   with an affine map, by least squares on the joins (7 unknowns), and clipped to 0–1.5. The
   warp is fitted on the moved tips, with the same tangents, guard and softening as today.
2. **Smoothing chosen by cross-validation.** Over (0, 1, 5, 20, 100, 500) on at most 800 joins
   (a fixed random choice, so a run repeats exactly), 3 folds, the smoothing with the lowest
   median held-out miss wins. The guard's ladder then starts at that rung: the rungs of today's
   ladder at or above it, or 500 alone.
3. **Image check.** Where every section has a volume, right after the stitch and before the
   terminal, the record, the page, the fill and the export read the warps: the faces are read
   once (`read_faces`, the fill's settings; the fill reuses them), and their agreement (the
   fill's band-pass correlation, whole face, on the pixels both alignments cover with data on
   both faces, eroded) is measured aligned by the pose alone and by the pose and the warp,
   with the standard error (SE) of the difference from item 6's tile resampling. The warp is
   refused only when the pose alone agrees better **by more than 1.645 times the blocked noise**
   (item 7c; 2.33 SE in the build of 2026-12-21 morning, "Why 2.33"): the joins already
   support the warp, so the image overrules them only when its verdict is larger than its own
   noise (review finding 8). A refused warp is left out exactly as one the guard refuses: not
   accepted, no joins softened, the cut's check flagged with the reason "warp refused by the
   image check (faces agree a with the rotation and shift alone, b with the warp (± se))", and
   so the run's "overall accepted" is false, as with a guard-refused warp. The joins and whether
   the cut is chained do not change. With fewer than 500 pixels or 10 tiles of 64 px there is no
   decision and the warp is kept. `--no-image-fill` does not turn the check off; a graph-only
   run (no volumes) has none.

The pairs the fit uses are those of today's fit: every join the decision made at the cut, before
the vertical-jog cut, at chained and unchained cuts alike. The offline numbers below used the
fill's joins (chained cuts, after the jog cut, at least 6 joins); the stage 4 replays measure
the built pairs (review finding 3).

The joins, the chain decision and the 0.3 check do not change: item 5 moves the warp only. At a
cut whose warp the image check refuses, joined ends meet with the pose alone: the join step
spans their offset, as at a cut whose warp the guard refuses today.

**Choices settled by experiment** (`warp_choices.py`, 2026-12-21; the same folds and pixels
for every variant). The score for β is the held-out miss of the partner tip's raw position,
with β fitted inside the fold, so it does not favour either choice:
- **β fitted per cut, not fixed at 1.** Over the 75 cuts, the fitted β misses the partner by
  less (by more than 0.1 face px) at 20 cuts and by more at 6; the faces agree better (by more
  than 0.005, image check on, held out) at 24 and worse at 6. The difference is in the curated
  stack, where β is 0.3–0.55 at 3 of 4 cuts: there a fixed 1 misses by 1.71 px on average
  against 0.85, and makes the faces agree worse than the pose alone (−0.004 against +0.030).
  Elsewhere the two are close.
- **The warp's certificate stays on the joins' box (+10%).** Certifying the whole face changes
  the warp at 1 of 75 cuts (case 3 cut 14→15: one more join softened, same scores).
  Sampled every 4 px over the whole face, the warps certified on the box never come near
  folding (det J at least 0.54) and twist at most 0.31 against the limit 0.30, exactly as much
  as with the whole-face certificate: those spots lie between the certificate's check points,
  not outside its box. A thin-plate spline is almost affine away from its points. Correction to
  the report of 2026-12-20: the case 3 section 34 warp did not pass because its box was small. It
  compresses the face by 19% and 11%, which neither folds nor twists; only the image check
  refuses it.

**Follow-ups from the review** (`warp_choices2.py`, 2026-12-21, 75 cuts, against the build's
choices; "better / worse" counts cuts whose held-out miss changes by more than 0.05 px and whose
image agreement changes by more than 0.003):
- **β above 1 is real; the clip stays at 1.5.** The unclipped β has a median of 0.99; 37 cuts
  fit above 1, most with small errors (case 2 cuts 13–15: 1.5–1.8 ± 0.03). Clipping at 1: miss
  better 6 / worse 14, image better 0 / worse 21. Clipping at 3: 1 / 2 and 1 / 0. Why β goes
  above 1 is open; the review's guess is that a tip's depth is measured from the graph's
  highest or lowest point, not from the cut surface. The record keeps the unclipped β and its
  standard error.
- **No cap on how far a tip moves.** Capping each move at 1 ρ: miss 8 / 10, image 3 / 17.
- **No "determined" rule for few joins** (old fit below 20 joins or an SE above 0.25): it
  touches 2 of the 75 cuts, miss 1 / 3, image 0 / 0.
- **Smoothing range kept at 0–500.** Up to 2000: miss 4 / 4, image 9 / 1, mean agreement about
  +0.002; 21 cuts then choose above 500 and 12 sit at the new top. A candidate, not adopted:
  the gain is small and the image check and the fill act after.

**Measured** (offline, from the saved states of `snap_s3`, before the fill; `warp_choices.py`,
`warp_options.py`). Miss: the partner tip's held-out miss, mean over cuts, face px. Faces worse /
better: cuts whose faces agree worse / better than with the pose alone by more than 0.01.

| Stack | cuts | miss: pose / today / item 5 | faces worse: today / item 5 | faces better: today / item 5 |
|---|---|---|---|---|
| curated | 4 | 3.4 / 1.9 / 0.9 | 2 / 0 | 2 / 4 |
| MaleMeiosis | 4 | 4.7 / 1.8 / 0.7 | 0 / 0 | 3 / 4 |
| FemalePN | 4 | 2.9 / 2.3 / 1.4 | 1 / 0 | 2 / 2 |
| case 1 | 8 | 6.7 / 3.1 / 1.8 | 2 / 0 | 3 / 6 |
| case 2 | 18 | 6.8 / 3.3 / 2.2 | 9 / 0 | 6 / 13 |
| case 3 | 26 | 6.2 / 2.5 / 1.8 | 19 / 0 | 1 / 3 |
| case 4 | 11 | 6.7 / 3.0 / 1.7 | 6 / 0 | 4 / 7 |

The miss of item 5 is the warp's own. Where the image check refuses the warp (case 3: 18 of 26
cuts), the joined pairs keep the pose's offset (case 3: about 6 face px): the microtubules and
the image disagree there, and item 5 sides with the image. Which one is wrong at case 3 is not
known; wrong joins in its densest regions are the suspect, not checked.

After the fill (`warp_after_fill.py`), the mean agreement over the pose alone goes from today's
+0.010 to +0.034 (curated), +0.040 to +0.058 (MaleMeiosis), +0.034 to +0.054 (FemalePN), +0.063
to +0.081 (case 1), +0.021 to +0.044 (case 2), +0.008 to +0.032 (case 3) and +0.011 to +0.048
(case 4). The image check keeps the warp at 4/4, 4/4, 3/4, 6/8, 12/18, 8/26 and 10/11 cuts.

**Record and report:** per cut `"warp": {"face_share", "face_share_fit", "face_share_se",
"smoothing", "image_check": {"pose", "warp", "noise", "kept"}}`, with the keys that apply. The
terminal line of a refused cut reads "warp left out (the faces agree better without it); the
volume keeps the rotation and shift", with one summary line listing the cuts; the page lists it
under "checked" with both agreements, its cut table says "left out: faces agree better without
it", and the fill's line names the cuts that keep the rotation and shift.

## 6. A fill kept only when its gain is larger than its noise

Replaces "both halves improve" in item 3, step 4. The held-out check stays as it is, and keeps
for each half the sums the correlation needs, per 64 px tile of the scored pixels. The gain is
the mean over the two halves of (agreement with the half's fill − without). Its standard error
(SE) comes from 500 resamples of the tiles with replacement (a fixed seed), per half; the mean's
SE is `sqrt(se0² + se1²) / 2`. The fill is kept when **gain > 2.33 SE** (built first as 1.645;
see "Why 2.33" in the build notes). **Replaced by item 7**: the noise is the blocked one (7a) and
the bar is set per cut (7b).

**Why 1.645 (first build, replaced; see "Why 2.33" in the build notes).** A yes-or-no rule needs one number
for the risk it accepts. 1.645 standard errors
is the one-sided 95% point of the normal distribution: a fill whose true gain is zero passes
in 5% of cases (1 in 20). The bar on the gain itself is measured per cut (a noisy face needs a
larger gain), so no gain value is fixed. The level is the textbook one, not fitted to our data,
and the same risk as the slow noise test, which keeps a fill only when it beats all of 19 fills
fitted to scrambled matches (rank 1 of 20, also 1 in 20). Measured on the 75 filled cuts
(`fill_boot.py`, `fill_null.py`):

| Level (SE) | 0 | 1.0 | 1.645 | 2.0 | 2.33 |
|---|---|---|---|---|---|
| Fills kept of 75 | 75 | 73 | 71 | 68 | 67 |

Built details (review finding 9): the gain and its noise come from the same tile sums; a half
with fewer than 10 tiles, or not scored, leaves the fill "not shown to help"; the masks leave
out padding on the moving face too. The offline counts below are from `fill_boot.py`, which used
one random generator for every cut; the build seeds each half.

- At 1.645 it drops MaleMeiosis 5->6 (gain 0.019 ± 0.017) and 6->7 (0.002 ± 0.003), case 2
  18->19 (0.006 ± 0.007, the bent empty corner) and case 3 cut 20→21 (0.009 ± 0.006).
- It agrees with the noise test on 73 of 75 cuts, and costs milliseconds instead of 20–70 s.
- "Both halves better" keeps all 75, the 4 cuts above included. Asking each half to beat its own
  noise test would drop case 1 cut 7→8 (+0.121 and +0.002), the fix of Robert's comment 7.

## 7. The image rules set per run, from the run's own data

**Why.** Item 6 keeps a fill when its gain is above 1.645 tile standard errors, meant as a 1 in
20 risk for a fill that carries no information. Measured on fills fitted to the same matches with
every displacement turned by a random angle ("scrambled fills"; 19 at each of the 75 filled cuts
of 7 stacks, `fill_null_tiles.py`), 14.1% of them pass. The tile size is not the cause (32–256 px
all fail, see the build notes). The scores show two separate things:

- **Inside one cut** the scrambled fills spread 1.14–1.37 tile standard errors (per stack; pooled
  1.23): the 64 px tiles are not independent, so their standard error is about 20% too small.
- **The centre moves from cut to cut**, from −4.5 to +2.3 tile standard errors. At some cuts any
  fill, even a scrambled one, raises the agreement (most likely the smoothing that resampling a
  noisy face brings; not confirmed); at others any fill lowers it.

So one number for every cut is wrong both ways, and a fixed 2.33 (the build-notes stopgap) only
fixes the average: judged on each stack with the number measured on the other six, it lets 5.8% of
scrambled fills through and keeps 64 of 75 real fills.

The first design of item 7 pooled the spread over the run with a prior from the 7 stacks, and
measured the warp check's spread from scrambled warps. The review (findings below) showed that
the prior and the pooling add nothing a measured noise does not, and that scrambled warps are
not a fair null. As built, both rules measure their noise from the cut's own faces and use no
prior.

### 7a. The noise of a gain: blocked tiles

The tile standard error (500 resamples of the tiles with replacement, a fixed seed per half) is
computed at two tile sizes, 64 and 128 px, and the larger one is the noise. Larger tiles hold
the correlation between neighbouring 64 px tiles inside one tile, so when the tiles are not
independent the 128 px error is the larger one; when they are, the two agree and nothing is lost.
128 px counts only where it has at least 10 tiles (a small face keeps the 64 px value); below
10 tiles of 64 px there is no noise and no decision, as before.

Measured on the 1,425 scrambled fills (`null_blocked.py`), the spread inside a cut, in units of
each noise:

| Noise | Pooled | Per stack | Cuts unlike each other (Levene p) |
|---|---|---|---|
| 64 px tiles | 1.23 | 1.14–1.37 | 7e-5 |
| **Blocked 64–128 px (built)** | **1.06** | **1.02–1.10, curated 1.30** | **5e-3** |
| Blocked 64–256 px | 0.93 | 0.84–1.04, curated 1.30 | 5e-3 |

The blocked noise brings the spread to about 1, so the rule can take it as 1 with no prior. It
lowers the differences between cuts but does not remove them (review S2). 256 px tiles
overshoot (0.93) and leave too few tiles on 512 px faces.

### 7b. The fill: a bar for each cut

1. At each cut whose fill reaches the held-out check (gain above 0 and a noise), fit **k = 4
   scrambled fills**: the same matches after the disagreeing ones are dropped, the same pins and
   ρ; each match's displacement turned by its own random angle (the generator seeded from the
   cut's index, so a run repeats exactly with any number of workers). Score each with the same
   held-out check: `z_j = gain_j / noise_j`. A scrambled fill that cannot be scored counts as 0
   (no gain), so a strong fill is never dropped for lack of a centre (review S4).
2. The cut's **centre** `m` is the mean of its `z_j`.
3. **Keep** the fill when both hold:
   - `z > 1.645`: it clears its own noise;
   - `z > m + 1.645 · sqrt(1 + 1/k)`: it beats fills without the match information at this
     cut (the square root widens the bar for a centre known from only k fills; with k = 4 the
     bar is m + 1.84).
   1.645 is the risk accepted, 1 in 20 for each test: a choice, not a measurement (class P in
   item 8). Measured offline, the two tests together let through about 1 scrambled fill in 40–50
   (review N1).
4. Decided in the worker: each cut needs only its own scores, so cuts stay independent and the
   parent only collects (review S1).
5. **Record** per cut (`image_fill_check`): gain, noise, z, the scrambled z, the centre, the bar,
   kept. Per run (`facts.image_fill.scrambled_spread`): the spread of the scrambled fills around
   their cut's centre, pooled over the run, with its degrees of freedom and the range chance
   gives at that size (chi-square, 90%). **Notes** (page and terminal): "fills from scrambled
   matches spread 1.1 times their noise at a cut (60 degrees of freedom; the rule takes 1, chance
   gives 0.85 to 1.15)", with a warning when it is outside: the rule is then too strict (below)
   or too lax (above) for that run. **Per cut** (developer view): "gain 0.024 ± 0.006 (4.0 times
   its noise; fills from scrambled matches +0.4 here, so the bar is 2.2)" (review N6).

**Tested offline**, each stack judged with 4 of its 19 scrambled fills as the centre and the
other 15 as the test (200 draws; `null_blocked_rule.py`, `null_cutbar2.py`):

| Rule | Scrambled fills let through | Real fills kept |
|---|---|---|
| 1.645 tile SE (item 6 as built) | 14.1% | 72 of 75 |
| 2.33 tile SE (stopgap), judged on a stack it did not see | 5.8% | 64 of 75 |
| A bar per cut, 64 px noise, no prior | 3.8% | 70.4 of 75 |
| A bar per cut, 64 px noise, prior from the other six stacks (first design) | 1.9% | 65.8 of 75 |
| **A bar per cut, blocked 64–128 px noise, no prior (built)** | **2.3%** | **66.4 of 75** |
| A bar per cut, blocked 64–256 px noise, no prior | 1.4% | 58.9 of 75 |

The built rule lets through the risk it states (1 in 20 per test: test 2 alone lets 6.0% through)
without any number measured on our stacks, which is what a new user's data needs. Per stack it
lets through 0–3.7%, except the curated stack (8.6%; only 2 filled cuts, where its spread is 1.3).
MaleMeiosis keeps none of its 3 fills: all three are weak (1.6, 1.1 and 0.9 times their blocked
noise; 2.0, 1.4 and 1.1 times the 64 px one).

**Cost.** A scrambled fill costs one held-out check: 1.4 s on a 1,024 px face, 0.7–1.3 s on a
512 px face (`time_heldout.py`). Four per cut, spread over the workers: about 25 s on case 3 (33
cuts). Monopoles is measured in stage 4 against its budget (10% over 1.15.0).

**To re-measure (review N2).** The offline null used the 75 cuts that were filled under item 6.
The stage 4 records hold the scrambled scores of every cut that reaches the held-out check; the
spread is re-measured there, and the run's own spread note does it on every run.

### 7c. The microtubule warp's image check: blocked noise

1. Scored as today (item 5, step 3): the faces' agreement aligned by the pose alone and by the
   pose and the warp. The noise of the difference is the blocked noise of 7a.
2. **Refuse** the warp only when `(pose − warp) / noise > 1.645`. No centre: the check compares
   two fixed alignments, and the joins already support the warp, so the image overrules them
   only when it is sure.
3. **Known limit (review S3).** The pose is fitted on these same faces (the image pose) and the
   warp on the joins; the check scores both on the faces, so the pose has an in-sample advantage.
   Where the two are close the check leans toward refusing the warp. The 1.645 bar on a noise
   that is not too small limits that, and a refusal only takes the warp out (the joins stay).
   Not measured; a held-out version (pose fitted on one half of the face, scored on the other)
   is left for later.
4. **Not built: scrambled warps.** Warps refitted to joins with turned displacements came out at
   about 40% of the real warp's size (the guard and the smoothing shrink a field without
   structure), and the guard refused many. They do not stand for "a warp without information"
   (review B1). Record: `z` per cut, beside the pose, warp and noise.

### 7d. Both checks undo the warp exactly

The check and the fill aligned the moving face by `y − u(y)`, the first-order inverse of the
warp `x ↦ x + u(x)`. The export inverts exactly (fixed-point iteration, `stitch._invert_field`).
Where a warp compresses a face strongly the first order is far off: on case 3 (`inverse_error.py`)
the error is under 1 px at most cuts, 6.5 px (95th percentile) at cut 5→6, 14 px at
cut 32→33 and 36 px (up to 49 px) at cut 34→35, the cut Robert flagged ("the pose
only gives much better match"). The check was then scoring a different alignment from the one the
export writes. As built, the check and the fill evaluate each field on nodes every
`_CHECK_FIELD_STEP` pixels, invert it there by the same fixed-point iteration (to 0.01 px, at most
50 steps), and interpolate; with a fill, the microtubule field and the fill's field are added
first and the sum is inverted, as the export adds them. Cost: 0.07 s per 1,024 px face.

**Effect, measured** (`inverse_ab.py`, the saved cut states, same matches and seeds, first order
against exact): no warp-check verdict changes at case 3's five most warped cuts (4, 5, 32, 33,
34; z moves by at most 0.3, and cut 34→35 stays refused: its warp scores below zero
both ways). The fill's z moves by up to 1.1: case 3 cut 6→7 8.3 -> 7.2, cut 32→33
0.2 -> 1.1, curated 06->07 2.35 -> 1.61 (kept -> not kept), curated 08->09 2.39 -> 2.14. So the
exact inverse is a correctness fix (the check now scores what the export writes) and not the
cause of the case 3 refusals.

The offline evidence of 7a–7b used the first-order alignment. At most cuts the difference is
under a pixel, inside the band-pass's smoothing; stage 4 re-measures the null with the exact one.

## 8. Every other fixed number: derived per dataset where the data can say

Robert, 2026-12-21: look for any hardcoded number and check whether a number derived per dataset
from the image data or the microtubules can replace it.

1. **Inventory** of the current code (all of `pandorica/stitch/`, the track clean-up and the
   command line's defaults), starting from the read-only audit of 2026-12-20
   (`scratch-workspace/threshold-audit/report.md`, about 50 numbers, nothing run) and adding
   what items 1–7 brought in. Output: `scratch-workspace/threshold-audit/inventory_2026-12-21.md`.
2. **Class of each number:**
   - D: can be derived per dataset from the image or the microtubules (a null from scrambled
     matches or decoy faces, cross-validation, a fitted noise level, a prior pooled over the
     run's cuts);
   - P: a policy choice the user owns (a risk level such as 1 in 20, a precision target);
   - S: a physical, safety or identifiability limit (a microtubule is 250 Å across; no folds,
     det J ≥ 0.05; a thin-plate spline needs 4 points);
   - E: engineering only (speed, numerical stability, loop caps, sampling steps).
3. **Test for each D number**, the same as 7a: on the saved cut states of the 7 stacks, each stack
   judged with the rule's prior measured on the other six, against the fixed number. A rule is
   built only if it does at least as well out of sample, and the curated score (F1 0.940) and
   the run time (10% over 1.15.0) hold.
4. **Robert rules** on the P numbers (the risks and targets he wants) and on which D numbers are
   built before 1.16.0. The 0.3 chain rule belongs to item 4 (a confidence per join), which
   waits until the rest is fixed.

Already in this pattern: item 5's tilt share (fitted per cut) and its smoothing (cross-validated
per cut); item 7.

### 8.5 The inventory (2026-12-21)

94 numbers (`inventory_2026-12-21.md`, with file and line for each): D 34 (18 ranked as worth
deriving), already derived 4, P 9, S 14, E 33. The five ranked first, each with the data it
would be tested on and its cost:

1. **Block-match chance level (peakiness 4.0) and texture (5.0 grey values).** Derive the
   chance level from decoy matches (the fixed face turned 180°, or another cut's face) and the
   texture from the face's own noise (a robust spread of its high-pass). The texture limit is in
   raw grey values: on float or 16-bit data it means nothing (see the findings below). Benefit
   medium to high; risk medium (the image pose feeds every pose).
2. **Rescue adoption margins and the shift vote's 3 × peak.** Derive from mirrored-end decoys at
   the cut (its own chance level) and a binomial test on the face's n ends; today's fractions
   ignore face size (case 3: 13–67 ends, one join is 2–8%). Benefit medium; risk low (only
   triggered cuts change).
3. **Twist limit 0.3** for the microtubule warp and the fill. Keep 1.0 (the library's default) as
   a safety and let the held-out joins and the image check decide; the evidence prior is the
   curl of the warps the image check keeps. Stage 4 still refuses one warp for twist (case 2,
   20→21). Risk medium: a graph-only run has no image check and keeps 0.3.
4. **Face position and face zone** from the tips' depth distribution (a robust plane through the
   face tips, the zone where tip density falls to the interior's), instead of the single extreme
   point. Every depth moves, so risk medium to high.
5. **Continuation prior by empirical Bayes**: pool the run's own join rates per face-distance
   bin, with the curated values as the hyper-prior. Benefit medium on small faces; one more
   decision per cut (+5–10% of the microtubule stage).

Each is tested as in 8.3 before it is built. Robert rules on which go into 1.16.0.

**Findings that look like bugs (from the inventory, not measured unless stated):**

- The check and the fill undid the warp to first order while the export inverts exactly:
  measured and fixed in this build (7d).
- `match.py` texture limit in raw grey values (above).
- `_MARGIN_MIN` is defined and never used.
- A tangent term at `core.py:254` is computed and never used.
- Three different caps on how flat a microtubule may lie (tan ≤ 6, ≤ 3.9, and 0.2/0.25 in the
  track clean-up): one physical limit written three ways.

## 9. Microtubule points outside the volume are removed on loading (Robert's ruling, 2026-12-21)

**Rule.** A section's microtubules are known only inside its tomogram. Every graph point outside
the volume is an artifact of the tracing and is removed before anything else runs (before
--refine-tracks, the joins, the warps and the export). The volume is never changed.

**Inside** means within the volume's outer faces: half a voxel beyond the outermost voxel
centres, in x, y and depth, in the frame the volume is placed in (Amira: from its BoundingBox
origin; MRC and TIFF: from 0). Graphs far outside, in another frame, still stop the run as today
(`points_outside`'s "far" test: more than one voxel off in x or y, or beyond a quarter of the
thickness in depth).

**How a microtubule is cut** (Robert, 2026-12-21: "choose the one which is better"). The line,
not only its points, is cut: each microtubule keeps the part of its traced line inside the box
and ends exactly where the line crosses the face (Liang and Barsky on each segment). Ending at
the last point inside instead would leave ends short of the face by a median 35 Å, 10% over
100 Å and up to 1,056 Å (curated and MaleMeiosis), so they would look farther from the seam than
they are; the crossing keeps exactly the drawn line inside the volume and invents nothing. A
two-point microtubule whose points both lie past opposite faces keeps the line between. One
whose line never enters the volume is removed.

**A microtubule that leaves the volume and comes back** (Robert: "stitch them back on the seam
... but only if the second part is long enough ... if not, then only keep the longest part").
Measured: 23 of 5,195 in the curated stack and MaleMeiosis; the stretch outside strays a median
half a slice (at most 4 slices) and runs 342–6,274 Å along the face; the part that comes back is
1–2 points (0 Å) in 11 of them, 77–763 Å in 5, 1,464 Å or more in the rest. The longest part
inside is kept; a neighbouring part is joined to it, its stretch outside laid on the face (points
clipped to the box), when it is at least the **rejoin length**; the first shorter one ends the
microtubule on that side, at the face. The rejoin length comes from the stack: the length of
the traced line past the face at cut ends (overshoot strokes, artifacts by the ruling above),
pooled over the stack's sections, at the 95% point (one-sided, as the image rules' 1.645): a
part that comes back shorter than 95% of the stack's own artifact strokes cannot be told from
one. Curated 914 Å, MaleMeiosis 895 Å (rough count before the build); with fewer than 20
strokes the longest stroke, with none every part is joined. On the 23, expected: 7 joined back
(both parts 2,373 Å or longer), 16 keep their longest part. Ids are kept.

**Measured before the build** (`scratch-workspace/user-cases-eval/outside_volume.py`; every
outside point is in depth, none in x or y):

| Stack | Points outside | Microtubules cut | Wholly outside |
|---|---|---|---|
| Curated | 2,262 of 53,467 (4.2%) | 1,277 of 2,945 (43%) | 11 |
| MaleMeiosis | 3,586 of 42,011 (8.5%) | 1,469 of 2,250 (65%) | 11 |
| FemalePN | 3 of 8,274 | 3 | 0 |
| Monopoles | 16 of 352,540 | 16 | 0 |

**Said where.** One line per section in the terminal and stitch_log.txt ("12 microtubules
reached past the volume: 611 points removed, up to 8 slices beyond the faces; 1 lay wholly
outside and was removed"), the counts in the record (`facts["outside_volume"]`) and in the
report's run summary. Replaces today's note "... beyond the Z faces ...; kept".

**Without a volume** nothing is removed (there is no volume to test against); the report says
the graph could not be checked.

**Expected effect.** The outermost tips now sit at the volume edges, so the plane the warp lines
joins up at (item 5) is the seam the export writes, and MaleMeiosis' larger tip gap from item 5
should go. The curated score will move: the truth was made on the uncut graphs.

**Checks.** Unit tests (`tests/test_outside_volume.py`, and the overshoot tests in
`test_dataset_formats.py` and `test_imod_frame.py`): a graph inside is returned unchanged; a
microtubule past both faces ends where its line crosses them, its inside points untouched; a
two-point line through the volume is kept inside; one wholly outside is removed and the others
keep their ids and row order; a long part after a stretch outside is joined back along the face,
a short one left out; strokes are measured from the face; the rejoin length from the stack's
strokes. Full suite: 1484 passed, 3 skipped. Bench: FemalePN and Monopoles
change only at the cut microtubules; the curated score and MaleMeiosis' tip gaps reported
against 1.15.0 and the stage 4 build.

## Expected effect

| Data | Item 1 | Item 2 | Item 3 |
|---|---|---|---|
| Curated, FemalePN, MaleMeiosis | no cut triggers | curated 06->07 accepted (2 joins softened); others unchanged | fills change at every cut with faces |
| Monopoles | sec01->sec02 keeps its pose; record numbers change | unchanged (no warp refused) | fills change |
| Case 1 | unchanged | (to measure) | (to measure) |
| Case 2 | 15 -> 18 of 20 joined | warps at cuts 10, 13–17 (to measure) | (to measure) |
| Case 3 | 25 -> 26 of 35 joined | (to measure) | (to measure) |
| Case 4 | unchanged | 9 refused warps pass | 10 of 11 filled (to re-measure) |

The fill change moves the export's volume and the ends it does not pin, so no bench stack stays
byte-identical after item 3. Joins can change only through the track clean-up and the density
step (`--refine-tracks`), which read end positions after the export.

## Checks (acceptance)

1. **Unit tests:**
   - the vote:
     - finds a known shift;
     - refuses a flat histogram, too few offsets and an empty background;
     - does not wrap around the histogram's edge;
   - the rescue:
     - triggers on decided joins;
     - adopts by the margin, the 4-join rule and the 0.05 rule;
     - falls back to the seed;
     - records the source;
     - skips the scale check after a vote;
   - softening:
     - leaves a passing warp unchanged;
     - passes a field broken by one outlier pair while softening only that pair;
     - gives up at the limits and then returns the ladder's fit;
   - the fill:
     - drops flagged matches;
     - pins both ends of chained joins only, and keeps today's pins with `joins=None`;
     - takes ρ from the matches;
     - keeps a fill only when both held-out halves improve.
2. **Stage 1 (items 1 and 2):** full runs of the four bench stacks with volumes. Compare with
   `output_1.15.0`:
   - FemalePN, MaleMeiosis and Monopoles volume and graph byte-identical;
   - curated changed only at 06->07;
   - curated F1 not lower than 1.15.0's.
3. **Stage 2 (item 3):** the same runs.
   - Per cut: outcome and held-out agreement. At the 6 bench cuts that 1.15.0 fills, compare
     against 1.15.0's own fill.
   - Joins unchanged except where the clean-up explains them; curated F1 not lower.
   - Monopoles' total time at most 10% longer than 1.15.0's.
4. **Replays of the four cases** up to the fill (`fix_replay.py`; their export needs density
   blocks the bundles do not hold):
   - joins, rescues, warps accepted, joins softened, fills and agreement;
   - time of cases 2 and 3.
5. **Overlays** of the seams Robert commented on: case 1 cut 7; case 2 cuts 15, 16 and 18–20;
   case 3 cuts 8 and 34.
6. **Stage 4 (items 5 and 6):**
   - unit tests: β recovers a known slant on made-up joins and is clipped; the tips move to
     their faces; cross-validation picks a higher smoothing on noisy joins and the ladder starts
     there; the image check keeps a warp that helps and refuses one that hurts, and a refused
     warp reaches neither the fill nor the export; a fill fitted to noise is dropped and a real
     one kept; the same input gives the same β, smoothing and decision twice;
   - full runs of the four bench stacks with volumes, and replays of the four cases up to the
     fill: per cut β, smoothing, image check, fill gain and SE, compared with the offline
     numbers above; curated F1 not lower; Monopoles' time at most 10% over 1.15.0's;
   - **side-by-side views of the stitched tomograms, 1.15.0 against 1.16.0** (Robert,
     2026-12-21): for every cut of every stack, a slice across the seam through the stitched
     volume and the two faces overlaid.
7. **Item 7:**
   - unit tests: the noise is the larger of the 64 and 128 px tile errors; a fill must beat the
     scrambled fills at its cut (a centre of 2 raises the bar to 3.84); an unscored scrambled
     fill counts as 0; the run's spread pools the cuts and flags a run outside chance; the warp
     check refuses only beyond 1.645 times the noise; the inverse is exact on a 15% compression
     (where the first order is off by more than 5 px); the record keeps each cut's rule;
   - in stage 4: the spread of the scrambled fills over every cut that reaches the held-out
     check (N2) near 1 and inside chance; the fills kept against the offline 66 of 75; the image
     check's refusals at case 3 with the exact inverse; Monopoles' time.

## Not in this build: a confidence for each join (item 4)

Robert (2026-12-20): the 0.3 check counts joins; it should judge how much each join can be
trusted. Measured on the curated truth (thinned cuts, `gt_chance.py`, `join_confidence.py`):
- Below 0.3 the placement is usually right, but 40–57% of the joins are wrong at 15% true
  partners.
- No score we have separates right from wrong joins well. On a scale where 0.5 is chance and 1
  is perfect separation (AUC):
  - the decision's own likelihood: 0.63–0.66;
  - the direction match: 0.66–0.68;
  - a leave-one-out landing distance: 0.57–0.63;
  - all of them combined: 0.65–0.67.
- At 15% true partners, the best quarter of joins is 65% right (all joins: 51%).

Item 1 already stops using 0.3 for placing a section. Next ideas:
- labels for joins on real low-match cuts;
- evidence the warp cannot fake, such as the image along the microtubule.

**Correction (2026-12-21).** The numbers above count every join that is not a truth join as
wrong, including the joins to pieces the curators deleted. The truth file marks those pieces
`ignore` (222 pieces); `pandorica score` reports them as "ignored piece" and still counts them
in its precision. At full truth they are 129 of the 1,341 joins (`output_s2`); Amira's own
uncurated stitch made 79 of the same joins. Left out, as they should be (a deleted piece cannot
be judged), the thinned-truth precision is (`join-confidence/decoy_runs.pkl`):

| True partners kept (q) | 1.0 | 0.4 | 0.25 | 0.15 | 0.08 |
|---|---|---|---|---|---|
| Counted as wrong (above) | 90% | 76% | 66% | 51% | 34% |
| Left out | 99.8% | 95% | 91% | 81% | 65% |

And with those joins left out, the decision's own log likelihood ratio separates right from
wrong joins with an AUC of 0.74–0.88 at q 0.4 and below, not 0.63–0.66.
So the joins at a cut with few true partners are much more often right than the 30% count
assumes, and the decision's own score is a usable start for a confidence per join.

## Review findings and rulings

The review agent's report (2026-12-20), with my rulings. Numbers refer to its findings.

1. Vote background and small faces: floor of 1, at least 10 offsets, and at least 4 decided
   joins to adopt. Accepted.
2. Monopoles kept its rescue only by a tie (MT and MT + vote both 0.86): a vote candidate must
   beat its base by 0.05. Accepted. Every vote adoption measured beat its base by 0.19 or more.
3. The rescue gave up when its seed matched nothing (case 3 cut 33→34), and the "Why"
   text described a centroid shift that the code does not make: seed fallback added, text
   corrected.
4. The scale check would discard a vote's shift: vote-rescued cuts are not scale-checked.
5. The record's new shape breaks readers that unpack 6-tuples, and several texts say "the image
   rotation was wrong": readers listed, record keys kept.
6. Cost: the microtubule candidate's score is reused; cases 2 and 3 timed.
7. Softening would run in every `_warp_cut`, including scoring calls that ignore the warp: moved
   to `CutSettings.soften`, on only for the main pass and the re-warp.
8. What a refused softening returns: the ladder's own last fit, `softened = 0`.
9. The prototype fitted the pairs after the vertical-jog cut; production fits before it:
   re-measure case 4.
10. No ceiling on softened pairs: refuse above min(20, 5% of the pairs).
11. "Over the limit" includes det J; `_register_cut` softens its refit on the decided joins.
12. **Pinning only top-face ends would open joined pairs** (the export moves upper ends by half
    the fill at their own position): both ends of every chained join are pinned.
13. The agreement check scored the pixels the fit came from, so it would rarely refuse, and its
    mask and small-overlap case were undefined: held-out halves, one mask, refuse under 500
    pixels.
14. Item 3 was measured with 1.15.0's refused warps: re-measure items 2 and 3 together.
15. `joins=None` keeps today's pins; ρ after removing near-copies; the tests that will change
    are noted (`test_image_fill.py` outcome tests, `test_settings.py` outcome strings).
16. Build in stages to keep the byte-identical check for items 1 and 2: accepted (Build order).
17. Vote details: "moves" means more than one bin; zero padding, no wrap. Accepted.

Not taken: one refit with every pair's smoothing set from its deviation (the review's simpler
option for item 2). It is untested; the round-by-round softening is what was measured, and it
softens only pairs next to a failing point.

## Review findings and rulings, items 5 and 6 (2026-12-21)

The second review agent's report, on sections 5 and 6 and the first build of them.

1. **Blocker: the image check ran inside the fill, after the terminal lines, the record's
   softened counts, the page's facts and the accept flag had read the warp.** Ruled: the check is
   its own step right after the stitch (`check_mt_warps`, then `refuse_warps` on the stitch
   result), so everything after it reads the final warp; the faces are read once and passed to
   the fill.
2. `--no-image-fill` turned the check off, so the same data gave a different warp with the fill
   switched off. Ruled: the check runs whenever every section has a volume.
3. The pair set of the build (every decided join, before the jog cut, chained or not) differs
   from the prototypes' (the fill's joins). Ruled: named in section 5; the stage 4 replays
   measure the built pairs.
4. Few joins make β and the cross-validation noisy. Measured (`warp_choices2.py`): the
   suggested "determined" rule touches 2 of 75 cuts and does slightly worse there. Not adopted;
   the image check acts after, and the record keeps β's standard error.
5. β at the 1.5 clip looks systematic. Measured: clipping at 1 is worse at 14 to 21 cuts; at 3
   no change. Clip kept; the unclipped β and its error are recorded; the cause is open.
6. Flat microtubules move far. Measured: a 1 ρ cap is worse (image worse at 17 cuts). Not
   adopted.
7. Cross-validation often picks 500, the top. Measured with a range to 2000: joins unchanged,
   image +0.002. Range kept; noted as a candidate.
8. The image check had no noise margin and scored the moving face's padding. Ruled: refuse only
   when the pose is better by more than 1.645 SE of the difference (the same tile resampling as
   item 6; 2.33 since the measurement in the build notes); padding on the moving face is left out of both masks; under 500 pixels or 10 tiles
   the warp is kept, as written in section 5.
9. Item 6: too few tiles, a half not scored, two computations, prototype differences, and
   tiles that are not independent. Ruled: at least 10 tiles; not scored = "not shown to help";
   gain and noise from the same sums; the counts are from `fill_boot.py`'s output. The 1 in 20
   is checked on fills fitted to scrambled matches (`fill_null_boot.py`): see the result below.
10. Design gaps: table filled, record keys aligned with the build. A flag for joins at a cut
    whose warp the image refused ("joins not confirmed by the image") is left for item 4, the
    confidence per join.

## Review findings and rulings, item 7 (2026-12-21)

The third review agent's report, on the first build of item 7 (a spread pooled over the run with
a prior from the 7 stacks; scrambled warps for the warp check).

- **B1. The warp check's null was not evidenced.** Scrambled warps came out at about 40% of the
  real warp's size and the guard refused many; the warp check had borrowed the fill's prior.
  Ruled: scrambled warps dropped; the check uses the blocked noise of 7a (7c).
- **S1. The prior and the pooling add nothing and couple the cuts.** With the noise right, the
  spread is about 1 on its own; pooling made one cut's decision depend on the others and moved
  the decision to the parent. Ruled: no prior, no pooling; decided in the worker; the run only
  reports its spread and flags it when chance cannot explain it.
- **S2. The cuts still differ.** The blocked noise reduces the differences between cuts (Levene
  p 7e-5 to 5e-3) and does not remove them. Ruled: stated in 7a; the per-cut centre handles the
  larger part (the shift); the run's spread note shows what is left.
- **S3. The warp check favours the pose.** The image pose is fitted on the same faces it is
  scored on. Ruled: stated as the known limit in 7c; a held-out pose is left for later.
- **S4. A strong fill could be dropped for lack of a centre** (fewer than 2 scrambled fills
  scored). Ruled: an unscored scrambled fill counts as 0.
- **N1. The overall risk.** Two tests at 1 in 20 each let through about 1 in 40–50 together, not
  1 in 20. Ruled: said in 7b.
- **N2. The null is measured on filled cuts only.** Ruled: re-measured in stage 4 from the
  records, which hold the scrambled scores of every cut that reaches the held-out check.
- **N3, N4.** On the scrambled warps' refit and cost: moot after B1.
- **N5. Seeds and memory.** Each cut seeded from its index; no change in peak memory. No action.
- **N6. Text.** "Noise units" was undefined and "(± 1.2)" read as a range. Ruled: "times its
  noise", and the bar is printed.

## Left to the builder

- Test names and data.
- The exact log wording, within the examples above.
- How `stitch_sections` passes the decided-join fractions to the rescue.

## Build notes (2026-12-20)

What the build found that the design did not say, or said wrongly.

1. **The vote's reach is 1.5 µm** (15,000 Å), as the prototype measured. An earlier draft of this
   design said 15 µm.
2. **The vote's peak test does not reject unrelated faces by itself.** On 300 and 1,000 random
   ends with no relation, the peak is 5.3 and 3.2 times the background, above the 3 needed. What
   keeps a vote from placing a section wrongly is the adoption margin: the decoy runs (the whole
   search, vote included) reached at most 0.03 decided joins.
3. **A lone bin's peak can land one bin off.** Its 3 × 3 sums tie over nine bins and the first
   in row order is taken: at most 100 Å, which the warp absorbs.
4. **Softening needs a smoothing to raise.** A ladder whose last rung is 0 is not softened (10
   times 0 is 0). The default ladder ends at 100, so this changes nothing in a run.
5. **Curated 06->07 passes after softening 3 joins**, not the 2 the prototype found: the
   prototype fitted the pairs left after the vertical-jog cut, the build fits the pairs before
   it, as the export does. Joins and F1 (0.940) are unchanged.
6. **With item 2 alone, curated 06->07 loses its 1.15.0 fill** ("refused by the guard"): the
   moving face now carries the microtubule warp, and the old fill fitted on top of it twists.
   Item 3 changes the fill, so the cut is re-measured in stage 2.

## Build notes, items 5 and 6 (2026-12-21)

The code review agent's report on the whole branch found no crash and no wrong result on normal
data; it confirmed the wiring after `refuse_warps`, repeatability (every random choice seeded,
results in task order) and the tilt correction end to end on `face_endpoints` output. Fixed:

1. **The faces stayed in memory through the export.** They are freed after the fill.
2. **The band-pass filter carried the jump to padding about 30 pixels into the data** (the wide
   Gaussian; the erosion removes 4). Next to padding, the filtered data was biased by about two
   of its own spreads. Both faces are now filtered on their data only (each Gaussian divided by
   the same Gaussian of the data mask); a pixel interpolated next to padding is not data.
3. **A NaN (not-a-number) score refused the warp.** NaN pixels are not data; a check whose
   scores are not finite gives no decision (the warp is kept).
4. **Page wording:** "its joins stay joined" only at a chained cut; the fill's line says "the
   rotation and shift alone at N of them", which also covers cuts that never had a warp.
5. **A refused warp kept its softened count in the cut's numbers.** Dropped.
6. **Cuts with 2–3 joins** (the identity, no warp) recorded a tilt share and a smoothing and
   were image-checked. Now nothing is recorded and the identity is not checked.
7. Noted, not changed: a bundle made before 1.16.0 with `--no-image-fill` has no face slices at
   the fill's scale, so its replay now stops for missing data (ruling 2 above).
8. Noted, not changed: each tip's direction is turned up on its own; `FaceEnds` gives both ends
   of a join the same sign, so this is the same as turning the pair together.
9. Tests added: a whole run (`run_stitch`) where the check refuses a warp, followed through the
   fill, the export, the record and the terminal; the cross-validation answer for 4 pairs.

**The 1.645 rule is too lax with 64 px tiles.** Measured on fills fitted to scrambled matches
(`fill_null_boot.py`): 14.3% of them pass on case 2 (49 of 342) and 7.9% on curated (3 of 38),
not 5%. The reviewer's reason holds: a fill is smooth over more than one tile, so neighbouring
tiles are not independent and resampling them underestimates the noise. The same applies to the
image check of the microtubule warp. `fill_null_tiles.py` measures the pass rate at tiles of 32,
64, 128 and 256 px to choose the tile size from data.

**Why 2.33 (the rule as built that morning; replaced by item 7 the same day).** `fill_null_tiles.py` scored the real fill and 19 fills fitted to
matches turned in random directions at each of the 75 filled cuts of 7 stacks (1,425 such fills),
with the standard error from tiles of 32, 64, 128 and 256 px. The fills that carry no information
gain nothing on average (mean gain −0.004 to +0.000 per stack), so the scores are fair; their
spread is what the tiles miss: gain / SE has a spread of 1.6–2.2 instead of 1 at 64 px.

| Tile | Pass at 1.645 | Pass at 2.33 | Real fills kept at 1.645 | at 2.33 |
|---|---|---|---|---|
| 32 px | 16.4% | 8.1% | 72/75 | 69/75 |
| 64 px | 14.1% | **5.0%** | 72/75 | **65/75** |
| 128 px | 11.1% | 3.3% | 67/74 | 62/74 |
| 256 px | 7.5% | 1.7% | 64/70 | 54/70 |

Per stack at 64 px and 1.645: case 1 16.4%, case 2 14.6%, case 3 18.1%, case 4 7.9%, curated 10.5%,
FemalePN 0%, MaleMeiosis 1.8%. Larger tiles alone do not reach 5%: at 256 px case 3 still passes
12.1%, and curated and MaleMeiosis have fewer than 10 tiles (no decision). Taking the largest
standard error over 64, 128 and 256 px tiles ("blocking") gives 6.9% pooled and 11.2% on case 3.

So the tile stays at 64 px and the point is measured instead of taken from the textbook: the 95th
percentile of gain / SE over the 1,425 fills is **2.33** (the same value as the textbook 99% point,
by coincidence). Leaving out any one stack gives 2.23–2.41; resampling the 75 cuts gives a 90%
interval of 2.15–2.57. Per stack at 2.33: case 1 5.3%, case 2 5.8%, case 3 6.7%, case 4 1.6%,
curated 2.6%, FemalePN 0%, MaleMeiosis 0%. The 1 in 20 risk is the stated one again.

Cost: 7 more real fills left out (72 → 65 of 75), those with gain / SE between 1.7 and 2.1 (case 1
one, case 2 one, case 3 two, case 4 one, FemalePN one, MaleMeiosis one). At that level a fill does
no better than 1 in 10 of the fills that carry no information, so the data cannot tell it from
chance. The image check of the microtubule warp uses the same tiles, so it uses the same point:
the warp is refused only when the pose alone is better by more than 2.33 SE. Its effect on the
refusals is measured in the stage 4 runs.

## Build notes, stage 4 (2026-12-21, afternoon)

**The face the warp aligns at is not the plane the export cuts at (open, for Robert).** Item 5
moves each joined tip to its face, and the face is the section's outermost traced tip
(`face_endpoints`). The export stacks the volumes edge to edge and places each graph by its
volume header; the report measures the seam half a slice past the last slice. In the curated
stack and MaleMeiosis the traced microtubules reach past their volume's edge by 35–244 Å
(`face_vs_edge.py`; FemalePN: within 13 Å). With slanted microtubules (median slope 1.4–2.2 in
these two stacks), aligning at one plane leaves each microtubule off at the other by its slope
times the offset; the affine part of the fit removes only the mean of that.

Seen in stage 4 as the report's tip gap on MaleMeiosis: median 79/86/106/130 Å in 1.15.0,
94/106/128/198 Å with items 5–7 (items 1–3 alone: unchanged), while the faces agree better at 3 of
4 cuts. Refit on the saved cuts both ways (`face_plane.py`, `face_plane_bench2.txt`; median
distance of joined tips, all joins / held-out joins, Å):

| Stack, cut | 1.15.0 at the edge | Built (outermost tip) at the edge | Edge-aligned at the edge | Built at the outermost tip |
|---|---|---|---|---|
| MaleMeiosis 4→5 | 94 / 135 | 167 / 170 | 89 / 135 | 67 / 81 |
| MaleMeiosis 5→6 | 87 / 145 | 150 / 150 | 107 / 121 | 58 / 67 |
| MaleMeiosis 6→7 | 129 / 180 | 169 / 172 | 125 / 163 | 54 / 65 |
| MaleMeiosis 7→8 | 274 / 314 | 370 / 363 | 274 / 329 | 54 / 76 |
| Curated 06→07 | 170 / 198 | 131 / 141 | 116 / 129 | 101 / 116 |
| Curated 07→08 | 109 / 183 | 171 / 180 | 129 / 148 | 305 / 304 |
| Curated 08→09 | 101 / 128 | 117 / 123 | 87 / 105 | 137 / 136 |
| Curated 09→10 | 78 / 111 | 98 / 102 | 84 / 94 | 220 / 220 |

(The refit measures at a plane by moving each tip along its microtubule with share 1; the
report extends the graph's own rays, so its absolute numbers differ, not the ranking.)

- Each fit is best at the plane it aligns at. At the export's plane, edge-aligned beats the
  build at all 8 cuts and beats 1.15.0 on held-out joins at 6 of 8 (ties at MaleMeiosis 4→5,
  worse at 7→8). FemalePN has no offset and does not change.
- Against it: aligned at the edge, MaleMeiosis' fitted share of the slant falls to 0–0.39 (at
  the outermost tip it is 0.68–0.98), so the slant no longer explains the offsets at that plane.
  The traced tips past the edge may be real microtubule in material the volume left out
  (trimmed slices: the curated files are named "flattrim"), or a z registration difference
  between graph and volume. The data cannot tell which.
- **The test that measures at neither plane** (`face_plane.py`, `face_plane_pred.txt`): for
  held-out joins, the moving tip moved to the plane with the fold's share, warped, moved off it
  on the other side, against the partner's traced tip. Median miss, Å: MaleMeiosis (a) 62–75,
  (b) 127–193, 1.15.0 125–202; curated (a) 64–95, (b) 94–139, 1.15.0 142–259; FemalePN (a)
  121–174, (b) 123–174 (no overlap). So the microtubules line up when the two outermost-tip
  planes touch: the warp as built has the geometry right, and the jog is made by the export,
  which stacks the volumes edge to edge while the traced material overlaps.
- **The volume headers say why** (`graph_vs_volume_z.py`): in the curated stack and MaleMeiosis
  each graph spans 7–14% more depth than its volume; the volume's first slice sits 0–8 slices
  after the graph's start and its last slice 2–11 before the graph's end, always whole slices,
  same coordinates and slice size; the excess differs per section, so not one depth scale.
  FemalePN: graph and volume agree within one slice. Stacking trimmed volumes edge to edge
  makes the stitched stack 7–14% too shallow. So the microtubules were
  traced on the full reconstruction and the volume files were trimmed from it afterwards
  ("flattrim"): the parts past the edge are microtubule in trimmed slices, not tracing errors.
  Cutting the graph at the volume edge (Robert's question, 2026-12-21) makes the graph fit the
  volume but still leaves out the trimmed depth, so it behaves as (b).
- Most tips stop near the volume edge; only the outermost reach past it, so the written graph
  rarely folds back (`seam_foldback.py`: median 0 Å at every MaleMeiosis seam; at 7->8, 56 of
  233 microtubules fall back by more than 50 Å).
- Options: (a) keep the build (the seam in the export shows the jog); (b) align at the volume
  edge (smaller jog, partner prediction up to twice as bad); (c) keep (a) and move the seam in
  the export to where the outermost tips meet: a band with no image between the volumes as
  thick as the overlap (if the volumes were trimmed after tracing) or each graph compressed in
  depth by 5–13% (if graph and volume differ in depth scale). Runs without volumes already
  stack by the microtubules' own depth. Recommended: (a) now, (c) next; needs a steadier face
  estimate than one outermost tip. Explainer: artifact "Seam plane options". Robert's call.
- **Robert's ruling (2026-12-21): the overshoot is a tracing artifact.** A microtubule is known
  only inside the tomogram it was traced in; anything drawn outside that volume (automatic or
  manual overshoot) is an artifact and is removed before any stitching. The volume itself is
  never trimmed or padded: no gap band, no squeeze. My reading above (volumes trimmed after
  tracing, the overhang real) was wrong, and the partner test was biased towards (a): it scored
  against the traced tips, overshoot included. Options (b) and (c) are dropped; item 9 below
  removes the overshoot, after which the outermost tips sit at the volume edges and the warp as
  built lines up at the export's seam.

## Build notes, stage 5: item 9 measured (2026-12-21)

Snapshot `snap_s7` (the working tree with item 9), against stage 4 (`snap_s6`, items 1–7) and
1.15.0, on the four test stacks and the four shared cases.

1. **A bug the tests missed.** The counts of `OutsideCut` were numpy integers, which the run
   record's JSON writer refuses: every bench run stopped at its last step (the record and the
   graph). Fixed by casting the counts; `test_outside_volume.py` now writes them as JSON. The
   case replays stop before that step, so their results stood.
2. **What was cut.** Curated: 1,263 microtubules cut, 3 joined back, 6 parts left out, 2 wholly
   outside removed. MaleMeiosis: 1,452 cut, 8 joined back, 6 left out, 2 removed. Cases: 45, 83,
   286 and 516 cut; 0, 1, 3 and 0 joined back; nothing left out or removed. The rejoin length
   came to 456 Å (curated) and 541 Å (MaleMeiosis), not the 914 and 895 Å measured offline,
   so 11 dip-outs were joined back instead of the expected 7. The stroke measure in the code and
   the offline script differ; not yet traced. Cases 2 and 3: 108 and 61 Å (their tracings
   barely overshoot).
3. **Joins.** Curated F1 0.940 → 0.943: 1,322 predicted (−19), 1,201 correct (−6), 25 missed
   (+6), precision 0.900 → 0.908, recall 0.985 → 0.980. Joined pairs at the seams: MaleMeiosis
   1,051 → 1,018, Monopoles 10,552 → 10,550, FemalePN 161 → 161.
4. **Seams, item 9 alone (stage 4 → stage 5).** Faces agree: curated 0.156 → 0.151, MaleMeiosis
   0.158 → 0.161, FemalePN and Monopoles unchanged. Median tip gap (mean over cuts): curated
   98 → 112 Å (07→08: 102 → 149), MaleMeiosis 132 → 151 Å (7→8: 198 → 249), FemalePN 67 → 71,
   Monopoles 194 → 197. Cases, faces agree: 0.148 → 0.146, 0.116 → 0.118, 0.137 → 0.137,
   0.152 → 0.146; case 1 cut 6 0.131 → 0.075 (the warp's cross-validated smoothing went from
   500 to 20 on the cut graph), case 1 cut 7 0.096 → 0.150 (its fill now passes).
5. **Against 1.15.0 (items 1–9).** Faces agree better at 73 of the cases' 79 seams (worse at 2)
   and at 12 of the test stacks' 22 (worse at 3). Run times within 3%.
6. **Open:** why removing the overshoot raises the tip gap on the two stacks that overshoot,
   and the 6 true joins lost. Shipped in 1.16.0 on Robert's instruction to commit; first item
   for the 1.17.0 checks.
