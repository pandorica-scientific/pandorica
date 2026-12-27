# Image fill: refuse a cut whose matches disagree (1.11.0, PR #48)

Short design. Robert chose approach 1 on 2026-12-11.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

The pixel-size scaled image fill (new in 1.11.0) fills one cut on a test stack that the old
fixed settings did not fill. The fill damages that cut. In one region the offset between the
faces grows. Elsewhere on the cut a large movement is added, and many patches move by more
than the search was meant to allow.

Cause, measured on matches saved from the fill:
- Nearly all of the cut's matches move only a little.
- A handful are false: they move far, each in another direction, with peakiness just above
  the threshold of 4 (4.01–4.15), and some sit at the edge of the search region.
- The guard only checks that the warp does not fold or twist. It accepted a smoothed fit
  through the false matches.

All cuts the guard refuses on the test stacks also have such matches.

## Goal

Stop the fill from accepting a warp fitted through matches that disagree with their
neighbours.

**Anti-goals** (a failure even if the code works):
- any filled cut other than that one changes outcome or output;
- the volume of any of the other test stacks changes.

**Non-goals:**
- dropping the false matches and filling with the rest (approach 2: many new fills of
  unknown quality, its own measurement round);
- a peakiness change (approach 3: fragile, removes about half the good matches);
- a command-line option.

## Approaches

1. **Refuse a cut when the test flags any match.** Chosen: the smallest change, and it
   changes only the known-bad cut on today's data.
2. **Drop flagged matches and fill with the rest.** Turns most of the refused cuts into
   fills; some keep far-moving matches after the test.
3. **Raise the peakiness threshold.** False matches score 4.01–4.15, good ones a median of
   4.2–4.7; a cut on the checked stack would drop to too few matches.

## Design

Revised after the rubber-duck review (findings and rulings at the end).

- **When:** only at an interface the guard has accepted. The test can only turn an accepted
  fill into no fill. Guard refusals keep their outcome and stay visible in the log.
- **Units:** face pixels, as everywhere in `match.py`. The tolerance is a new setting,
  `FillSettings.match_tolerance`: 2 face pixels at 92.8 Å, scaled like the window (`2 * s`).
  It is 2.0 when there is no pixel size, so an uncalibrated stack (placeholder pixel size)
  gets the tuned value and the test stays on. The settings line in the log shows it.
- **The test,** `disagreeing_matches(src, dst, *, search, tolerance, neighbours=8,
  threshold=3.0) -> bool array` in `pandorica/stitch/match.py`, on the image matches of one
  interface (not the microtubule anchors):
  1. Repeated source positions are tested once (first kept). A face barely larger than the
     minimum repeats grid cells, and a match must not be its own neighbour.
  2. A whole-face affine fit (shift, rotation, scale, shear) is removed from the
     displacements: least squares, then refit without matches whose residual exceeds 3 times
     the median residual; with fewer than 6 matches the first fit is kept. A smooth rotation
     or scale with sparse matches then flags nothing. Image-only stacks leave scale and small
     stretch to the fill.
  3. Normalised median test (Westerweel and Scarano, 2005) on what remains:
     - neighbours are the k = 8 nearest other matches by source position (all others when
       fewer), ties broken by match order (stable sort of the distances);
     - the neighbours' median displacement is taken per component, x and y separately;
     - distances are Euclidean;
     - score = distance of the match from that median / (median distance of the neighbours
       from it + tolerance);
     - flagged when the score exceeds 3.
  4. A match whose correlation peak lies on the edge of the search region (displacement of
     at least `search - 0.5` pixels on an axis) is flagged too. It is not a measurement, and
     the neighbour test misses false matches that agree with each other, such as three
     adjacent matches at the search corner on one test stack.
- **Outcome:** if any match is flagged, the interface gets no fill (an identity warp, not
  accepted) and the outcome `DISAGREE = "with disagreeing matches"`. `FillResult.summary()`
  counts it after "refused by the guard". Example: "1/4 interfaces filled (2 refused by the
  guard, 1 with disagreeing matches)".
- **Switch:** `image_residual_warps(..., disagreement_threshold: Optional[float] = 3.0)`;
  `None` turns the test off (the behaviour before). Python interface only, no command-line
  option (my call: `--no-image-fill` remains the way out; add one later if a stack needs it).

## Expected effect on today's data

Measured on the saved matches with the revised test:

| Stack | Change |
|---|---|
| The one damaged test stack | The one damaged cut: filled → with disagreeing matches. A handful of matches flagged, some of them on the search edge; scores far above the threshold of 3. |
| All test stacks | Everything else unchanged. The other filled cuts flag nothing (highest score well under the threshold of 3). The guard refusals and the one "too few matches" cut are never tested. |

With up to 3.4° of rotation or 6% scale added to the real matches of the good filled cuts,
still nothing is flagged. Without the affine step, some good cuts were flagged at 3.2° and
at 1.2°.

## Checks (acceptance)

- Rerun the test stacks with images on the CPU at downscale 2.
- The volumes of the other test stacks must be identical to the EXP-012 runs with
  images, and their graphs must read back point for point equal.
- The damaged stack may differ only in the slices that the damaged cut's fill touches.
- In the region where the offset grew, the offsets at that cut must return to those of the
  no-fill build.
- The score on the checked stack unchanged (F1 0.940 with images).
- An image-only run (volumes of the checked stack without graphs): same outcomes as the branch head,
  or every change explained.

## Review findings and rulings

1. A smooth rotation or scale with sparse matches flagged good matches, which hurts
   image-only stacks. Fixed by removing the affine fit first (step 2).
2. One flag refuses the whole cut, and the command line cannot switch the test off. Kept:
   Robert chose to refuse; the test now runs only on accepted fills, after the affine step,
   with a wide margin. No command-line option (see Switch).
3. The test was off on uncalibrated stacks: an Å tolerance on a 1.0 Å placeholder becomes
   46 face pixels. Fixed: face pixels, with the tolerance in the settings.
4. False matches that agree with each other are missed. Partly fixed by the search-edge
   rule (step 4). Clusters of agreeing false matches away from the edge remain possible. No
   case on today's data.
5. Guard refusals vanished from the log. Fixed: the test runs only after the guard accepts.
6. Ambiguities settled: per-component median with Euclidean distance; stable ties; repeated
   positions tested once; the test runs after the guard; tolerance units and default.

## Left to the builder

- Test names and test data.
- The neighbour search, as long as ties follow match order (at most 256 matches).
- The exact wording of the log line.
