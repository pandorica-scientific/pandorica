# Image fill: refuse a cut whose matches disagree (1.11.0, PR #48)

Short design. Robert chose approach 1 on 2026-12-11.

## Why

The pixel-size scaled image fill (new in 1.11.0) fills FemalePN cut 4-5, which the old fixed
settings did not. The fill damages that cut. At the nuclear envelope, the offset between the
faces grows from 10 to 31 nm on one stretch and from 18 to 36 nm on another. Inside the
nucleus, up to 297 nm of movement is added; a fifth of the patches move 120 nm or more.

Cause, measured on matches saved from the fill (`scratch-workspace/fill-guard/`):
- 86 of the cut's 91 matches move 37 nm or less.
- 5 are false: 440–640 nm in five different directions, peakiness 4.01–4.15 against a
  threshold of 4, two at the edge of the search region, three inside the nucleus.
- The guard only checks that the warp does not fold or twist. It accepted a smoothed fit
  through the five false matches.

All 14 cuts the guard refuses on the four stacks also have such matches.

## Goal

Stop the fill from accepting a warp fitted through matches that disagree with their
neighbours.

**Anti-goals** (a failure even if the code works):
- any filled cut other than FemalePN 4-5 changes outcome or output;
- the curated, MaleMeiosis or Monopoles volume changes.

**Non-goals:**
- dropping the false matches and filling with the rest (approach 2: many new fills of
  unknown quality, its own measurement round);
- a peakiness change (approach 3: fragile, removes about half the good matches);
- a command-line option.

## Approaches

1. **Refuse a cut when the test flags any match.** Chosen: the smallest change, and it
   changes only the known-bad cut on today's data.
2. **Drop flagged matches and fill with the rest.** Turns most of the 14 refused cuts into
   fills; some keep 480–840 nm matches after the test.
3. **Raise the peakiness threshold.** False matches score 4.01–4.15, good ones a median of
   4.2–4.7; curated cut 4-5 would drop to too few matches.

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
     adjacent matches at the search corner on Monopoles sec05->sec06.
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
| FemalePN | sec12->sec13 (cut 4-5): filled → with disagreeing matches. 5 matches flagged, 2 of them on the search edge; scores 16.0–22.4. |
| All four stacks | Everything else unchanged. The six other filled cuts flag nothing (highest score 1.87, curated 08->09). The 14 guard refusals and the one "too few matches" (MaleMeiosis 7->8) are never tested. |

With up to 3.4° of rotation or 6% scale added to the real matches of the six good filled
cuts, still nothing is flagged. Without the affine step, curated 08->09 flagged at 3.2° and
Monopoles sec12->sec13 at 1.2°.

## Checks (acceptance)

- Rerun the four stacks with images on the CPU at downscale 2.
- Curated, MaleMeiosis and Monopoles volumes must be identical to the EXP-012 runs with
  images, and their graphs must read back point for point equal.
- FemalePN may differ only in the slices that sec12->sec13's fill touches.
- At the nuclear envelope, the offsets at FemalePN sec12->sec13 must return to those of the
  no-fill build (10 and 18 nm).
- Curated score unchanged (F1 0.940 with images).
- An image-only run (curated volumes without graphs): same outcomes as the branch head, or
  every change explained.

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
   positions tested once; the test runs after the guard; tolerance units and default; log
   labels used in this document (sec12->sec13, 08->09). Count corrected: 14 guard refusals,
   not 15.

## Left to the builder

- Test names and test data.
- The neighbour search, as long as ties follow match order (at most 256 matches).
- The exact wording of the log line.
