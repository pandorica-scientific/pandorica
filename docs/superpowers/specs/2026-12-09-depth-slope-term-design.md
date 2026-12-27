# Depth-slope term in the join decision (pandorica 1.10.0) — design

Edited on 2026-12-27: figures and details of the data are not published; the design is
unchanged.

Date: 2026-12-09. Status: approved in conversation by Robert ("Yes do it as 1.10.0"), on the
reduced scope reported the same day. Revised the same day after two review agents checked the
design and the plan (`scratch-workspace/item3/duck-plan-review-model.md` and
`duck-plan-review-plan.md`). Branch: `release/1.10.0` (local, from `main` at `ac3ea21`).

## Why

After 1.9.0 the whole-stack join decision (EXP-008) was re-examined, and a larger idea was tested
before any plan: one physical model of a microtubule's path, with evidence from several sections
and with confident joins as "cores" for uncertain ones. The measurements did not support it:

- Evidence from a second joint adds about 1%. On the curated true paths, the first joint and
  the piece's own bend explain 1.3% of the direction change at the second joint. A path is decided
  joint by joint, so a whole-stack decision returns the per-gap decisions.
- Cores add nothing beyond today's soft weighting: the fit already weights every candidate pair
  by how likely it is a continuation.
- The angle between tips, calibrated inside sections, does not carry over the cut (it loses
  joins).

One effect did hold up. A microtubule that crosses the gap at a tilt, and whose tips sit below the
two faces, travels sideways between its tips. The partner is therefore expected further along the
microtubule's in-plane direction, by `tan(tilt) × depth`, where `depth` is the two tips' summed
distance from their faces. Today's model treats that offset as noise along the microtubule.

## What the measurements say

Full pipeline on the checked stack (curated joins), both decision rounds, the warp refitted on
the joins, `--downscale 2 --workers 1`. Shares are of the curated joins:

| Variant | Correct | False | Correct joins gained / lost against 1.9.0 |
|---|---|---|---|
| 1.9.0 | 97.6% | 0.7% | — |
| slope fixed at 1 | 97.8% | 0.5% | about a dozen gained, nearly as many lost |
| slope and constant fitted | 98.5% | 0.4% | about ten gained, none lost |
| slope fitted, no constant, first rule | 98.5% | 0.5% | about ten gained, none lost |
| slope fitted, no constant, this design's rule | 98.5% | 0.5% | about ten gained, none lost |
| the same with the tilt capped at tan 2 / tan 3 | 98.3% / 98.4% | 0.3% / 0.4% | a little fewer gained, none lost |

"False" is wrong partner + unmatched end + no evidence. "Ignored" joins go to pieces the curator
deleted; they are not errors and they move F1 by ±0.003, as much as the gain, so the test is on
counts. Ten variants of the estimator all land at nearly the same correct and false shares: the
gain does not hang on one choice, and one curated stack cannot tell the variants apart.

Other stacks have no curated joins. On the ends of 1.9.0's final frame (one decision, no warp
refit), this design against 1.9.0 gains and loses joins in small numbers: at most about 1% of a
stack's joins in either direction, and on the largest stack well under 0.1%. On one sparse stack
the slope is not determined at any gap, so nothing changes there. The slope applied differs from
gap to gap and from stack to stack.

What the slope is and is not (measured by the review):

- It is the correction applied in a decision round, not a property of the stack. The warp
  between the two rounds takes up part of the effect, so the second round's slope is lower than
  the first's on the checked stack.
- On the sparse stack the effect is **undetermined, not absent**: with few joined pairs per gap,
  the warp between the rounds fits them almost exactly, and before it the ranges include 0.
- On the largest stack it is small before and after the warp.
- Forcing the geometric value (slope 1) is harmful on the largest stack: about 1% of its joins
  are gained and about 1% lost, and joins to decoy ends nearly double.
- The sign is right (the offset grows along the direction of travel) on every gap that shows an
  effect, on every stack where it shows.

So the slope must be fitted per gap, and the term is **not** a general physical law. It is a
fitted correction that stays off unless enough likely pairs agree on it.

## Goals

- Ship the fitted depth-slope term in `decide_joins` as pandorica 1.10.0.
- Checked stack, full pipeline: at least 98% of the curated joins correct, no more false joins than
  1.9.0 has, and at most 3 of 1.9.0's correct joins lost. Expected: the best variant's result, with
  no correct join lost.
- The slope applied is visible to the user per interface (log and record).
- If no decision round finds the slope determined, the join decision is 1.9.0's, exactly. (Corrected
  after the code review: a reported 0 almost always means this, but not always. Once the term is
  on, a later round's fit can be clipped to 0, and the record then says 0 although earlier rounds
  used a positive value. Seen on 11 of 80 synthetic interfaces without an effect, with the log
  ratio differing from 1.9.0's by at most 5.5e-4 and the same joins; not seen on any captured
  real gap.)

## Non-goals

- No path model, no multi-section term, no cores, no in-section angle calibration.
- No restructuring of `_continuation_log_ratio` into separate modules.
- No robust face level (10th percentile of tip depth), no fitted constant, no change to the warp
  between the decision rounds.
- No change to the search matcher, the warp, the QC or the export of joins.

## Anti-goals

- A fixed slope, or any constant tuned to the checked stack.
- A slope set by a handful of pairs.
- Docs that call the term general, call the slope a property of a stack, or compare it between
  stacks.

## Approaches considered

1. **Slope fitted, no constant, as a step of the existing fit, on likely pairs only (picked).**
   One bounded parameter per gap, fitted with the weights the model already has. It is used only
   when at least 20 pairs' worth of evidence determines it.
2. **Slope and constant fitted.** Same correct joins, one fewer false join on the checked
   stack. The constant makes the slope more even between gaps in the first round, but it is a
   second, unbounded parameter whose sign differs between gaps. Rejected for simplicity; the
   docs say the slope is not a physical fraction.
3. **Slope fitted by a separate robust fit** (median-based scale, five inner rounds). Same counts,
   three more constants. Rejected.
4. **Slope fixed at 1 (pure geometry).** Gains about a dozen and loses nearly as many correct
   joins on the checked stack; harmful on the largest stack. Rejected.
5. **Restructure the scoring function first.** Not needed for one term. Rejected.

## The design

All in `pandorica/stitch/matching/matcher.py`.

**Reach.** For every candidate pair with an in-plane direction (`tilted`, as today):

    tan_tilt = min(|mean in-plane direction| / max(|mean z direction|, 1e-3), 6)
    reach    = tan_tilt × depth          (Å; 0 for a pair that is not tilted)

**Prediction.** `expected offset = slope × reach × along_unit`, subtracted from the raw offset
`mov − ref` before the neighbour shift, the slack ratio and the spread are computed. Directions
point up the stack and the reference end is on the lower section, so a positive slope moves the
expected partner along the direction of travel.

**Fit.** In every round of the expectation-maximisation from the second on, after the
responsibilities are computed and before the neighbour shift:

    k = candidate & tilted & (resp ≥ 0.5)                      pairs the model takes for joins
    w = resp[k] × (ν + 2) / (ν + dist[k]² / var[k]) / var[k]   var = s0² + (kappa × depth)²
    x = reach[k]
    y = along component of (raw offset − neighbour shift)[k]
    lever_i = w_i × x_i²
    fitted     = clip(Σ w x y / Σ lever, 0, 1)                 (0 when Σ lever is 0)
    determined = ratio / sqrt(Σ lever) < 0.25  and  (Σ lever)² / Σ lever² ≥ 20

`w` is the weight the Student-t offset model itself gives a pair. `ratio / sqrt(Σ lever)` is the
slope's standard error under the model. `(Σ lever)² / Σ lever²` is the number of pairs' worth of
evidence: it is 1 when one pair carries everything and N when N pairs carry equal shares. This
part is a small pure function, `_depth_slope(reach, along, weight, ratio) -> (fitted, determined)`.

**Switch.** The slope is 0 until a round finds it determined. From that round on, the fitted
value is used in every remaining round, whether or not later rounds still find it determined. So
the switch cannot go off again. The fitted value itself can be 0 in one round and positive in
another, so a reported 0 does not strictly prove the term was never used (see Goals).

**Constants.**

| Name | Value | Reason |
|---|---|---|
| `_REACH_MAX_TAN` | 6.0 | About 80° from the section normal; beyond it `tan` is dominated by tracing error. A small share of joined pairs is beyond it. Caps of 2 and 3 give a little fewer correct joins on the checked stack. |
| `_SLOPE_BOUNDS` | (0.0, 1.0) | 0 is no effect; 1 is the geometric value. The clip at 1 binds only rarely. |
| `_SLOPE_MIN_RESP` | 0.5 | The fit rests on pairs the model takes for joins, so unrelated candidates cannot set it. |
| `_SLOPE_MAX_SE` | 0.25 | The slope is determined to a quarter of its range. |
| `_SLOPE_MIN_PAIRS` | 20 | Between the largest evidence seen where the slope should be off (a sparse stack, and tips forced onto the face on real gaps) and the smallest where it should be on. |

**When the slope is never determined** the function's output is bit-identical to 1.9.0's. That
covers the gaps of the sparse stack and every real gap with the joined tips set onto the face.

**Returned values.** `_continuation_log_ratio` returns `(log_ratio, along_ratio, depth_slope)`.
`decide_joins` adds `confidence["depth_slope"]` next to `confidence["along_ratio"]`.

**Where the user sees it.**

- `stitch_record.json`: per interface with a join decision, `"join_fit": {"along_ratio": float,
  "depth_slope": float}` from the last decision round; the key is absent for image-only
  stitching. `export_stitched` and `write_stitch_record` take an optional `interface_join_fit`.
- The joints lines of `stitch_log.txt` (and of `--dev`) show `along=… depth_slope=…`.

## Tests

`tests/test_matcher.py`:

- `_depth_slope` directly, on arrays: recovers a planted slope; clips at 0 and 1; five pairs with
  reach among a hundred with none are not enough; too little lever is not enough; no lever gives
  `(0.0, False)`.
- On the synthetic interface (which gains `depth_slope` and `tilt_deg` parameters, with the random
  draws in today's order): a planted slope is recovered and the learned slack ratio drops to about
  1; without a depth effect the slope stays small; the slope is exactly 0, and the joins and
  their scores equal those with the term disabled, for tips on the face, eight continuing
  microtubules and vertical microtubules; directions in the section plane give finite results.
- `depth_slope` is in the confidence record.

`tests/test_score.py`: the record carries `join_fit` when given, not when absent or empty, and
`score` reads such a record.

## Final test and ship gate

Gates (a failure stops the release; nothing is tuned to pass):

1. `pytest`, `black --check`, `flake8` clean on `pandorica tests scripts`.
2. Slope pinned to 0: the new function equals 1.9.0's released function exactly on all
   captured gaps, and the full pipeline on the checked stack gives 1.9.0's joins.
3. Tips on the face (the `zgap` of every end 1.9.0 joins set to 0): equal to 1.9.0 exactly on
   every captured gap.
4. Checked stack, full pipeline: at least 98% of the curated joins correct, no more false joins
   than 1.9.0, at most 3 of 1.9.0's correct joins lost.
5. Checked stack, graph-only path: correct joins not below the same code with the slope pinned to 0.
6. The other test stacks, full pipeline: every interface chained in the 1.9.0 run is
   chained, and `warp_ok` / `qc_ok` are unchanged.
7. On 1.9.0's own joins, per captured gap where the slope is on: the along spread after the
   correction is not larger than before.
8. Joins to decoy ends, per stack, same draws for both scores: the mean of (with the term −
   1.9.0) is at most two standard errors of that mean above 0. This guards only against a wider
   acceptance region; it cannot tell a right correction from a wrong one.

Reported, not gated: joins gained and lost on the stacks without truth; the slope per
interface and round; time and memory per call of the score (expected about 10 to 22% more time
and a modest rise in memory on the largest stack).

## Release

Version 1.10.0 in `pandorica/_version.py`, then `scripts/sync_version.py`, the release date in
`CITATION.cff`, a `1.10.0 (2026-12-09)` block in `CHANGELOG.md`, and every doc that states the
checked-stack numbers or describes the join decision (list in the plan). The date is the day of
writing; if the merge is on another day it changes in the changelog and `CITATION.cff`. No
commit, push or pull request by the assistant: Robert makes all commits.

## Risks

- **Nothing here can tell whether the correction is right on a stack without curated joins.**
  The one checked stack gives the same counts for every variant, and the decoy test passes a
  correction with the wrong sign. A second curated stack is the only real test.
- On the stacks without curated joins the term changes a few joins in each direction with no
  way to say which are right.
- The slope depends on the warp's smoothing, the tilt cap and the missing constant; it is not a
  physical fraction.
- Older than this change and as large as its gain: the spread fit has two solutions on two gaps
  of the checked stack (other starting values move a few of 1.9.0's joins). Not addressed
  here; worth its own item.
