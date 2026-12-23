# Depth-slope term in the join decision (pandorica 1.10.0) — design

Date: 2026-12-09. Status: approved in conversation by Robert ("Yes do it as 1.10.0"), on the
reduced scope reported the same day. Revised the same day after two review agents checked the
design and the plan (`scratch-workspace/item3/duck-plan-review-model.md` and
`duck-plan-review-plan.md`). Branch: `release/1.10.0` (local, from `main` at `ac3ea21`).

## Why

After 1.9.0 the whole-stack join decision (EXP-008) was re-examined, and a larger idea was tested
before any plan: one physical model of a microtubule's path, with evidence from several sections
and with confident joins as "cores" for uncertain ones. The measurements did not support it:

- Evidence from a second joint adds about 1%. On 430 curated true paths, the first joint and the
  piece's own bend explain 1.3% of the direction change at the second joint. A path is decided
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

Full pipeline on the curated stack (5 sections, 1,226 curated joins), both decision rounds, the
warp refitted on the joins, `--downscale 2 --workers 1`:

| Variant | Correct | Missed | False | Ignored | Correct gained / lost against 1.9.0 |
|---|---|---|---|---|---|
| 1.9.0 | 1,197 | 29 | 9 | 124 | — |
| slope fixed at 1 | 1,199 | 27 | 6 | 125 | +12 / −10 |
| slope and constant fitted | 1,207 | 19 | 5 | 131 | +10 / −0 |
| slope fitted, no constant, first rule | 1,207 | 19 | 6 | 130 | +10 / −0 |
| slope fitted, no constant, this design's rule | 1,207 | 19 | 6 | 130 | +10 / −0 |
| the same with the tilt capped at tan 2 / tan 3 | 1,205 / 1,206 | 21 / 20 | 4 / 5 | 126 / 127 | +8 / −0, +9 / −0 |

"False" is wrong partner + unmatched end + no evidence. "Ignored" joins go to pieces the curator
deleted; they are not errors and they move F1 by ±0.003, as much as the gain, so the test is on
counts. Ten variants of the estimator all land on 1,205–1,207 correct and 4–7 false: the gain
does not hang on one choice, and one curated stack cannot tell the variants apart.

Other stacks have no curated joins. On the ends of 1.9.0's final frame (one decision, no warp
refit), this design against 1.9.0:

| Stack | Slope applied per gap | Joins gained / lost |
|---|---|---|
| Curated | 0.96, 0.14, 0.23, 0.21 | +17 / −9 of 1,332 |
| MaleMeiosis | 0.23, 0.48, 0.56, 0.44 | +2 / −3 of 1,041 |
| FemalePN | 0 on all four (not determined: 2–8 pairs' worth of evidence) | 0 / 0 of 162 |
| Monopoles | 0.03–0.12 | +2 / −5 of 10,538 |

What the slope is and is not (measured by the review):

- It is the correction applied in a decision round, not a property of the stack. The warp
  between the two rounds takes up part of the effect, so the second round's slope is lower than
  the first's (curated 1.00 → 0.95, 0.24 → 0.14, 0.32 → 0.23, 0.34 → 0.21).
- On FemalePN the effect is **undetermined, not absent**: with 28–47 joined pairs per gap, the
  warp between the rounds fits them almost exactly, and before it the ranges include 0.
- On Monopoles it is small before and after the warp (0.03–0.13).
- Forcing the geometric value (slope 1) is harmful on Monopoles: +82 / −81 joins and joins to
  decoy ends 65 → 116.
- The sign is right (the offset grows along the direction of travel) on every gap that shows an
  effect: curated 4 of 4, MaleMeiosis 4 of 4, Monopoles 10 of 10.

So the slope must be fitted per gap, and the term is **not** a general physical law. It is a
fitted correction that stays off unless enough likely pairs agree on it.

## Goals

- Ship the fitted depth-slope term in `decide_joins` as pandorica 1.10.0.
- Curated stack, full pipeline: at least 1,201 correct, at most 9 false, at most 3 of 1.9.0's
  correct joins lost. Expected: 1,207 correct, 6 false, none lost.
- The slope applied is visible to the user per interface (log and record).
- If no decision round finds the slope determined, the join decision is 1.9.0's, exactly. (Corrected
  after the code review: a reported 0 almost always means this, but not always. Once the term is
  on, a later round's fit can be clipped to 0, and the record then says 0 although earlier rounds
  used a positive value. Seen on 11 of 80 synthetic interfaces without an effect, with the log
  ratio differing from 1.9.0's by at most 5.5e-4 and the same joins; not seen on the 22 real gaps.)

## Non-goals

- No path model, no multi-section term, no cores, no in-section angle calibration.
- No restructuring of `_continuation_log_ratio` into separate modules.
- No robust face level (10th percentile of tip depth), no fitted constant, no change to the warp
  between the decision rounds.
- No change to the search matcher, the warp, the QC or the export of joins.

## Anti-goals

- A fixed slope, or any constant tuned to the curated stack.
- A slope set by a handful of pairs.
- Docs that call the term general, call the slope a property of a stack, or compare it between
  stacks.

## Approaches considered

1. **Slope fitted, no constant, as a step of the existing fit, on likely pairs only (picked).**
   One bounded parameter per gap, fitted with the weights the model already has. It is used only
   when at least 20 pairs' worth of evidence determines it.
2. **Slope and constant fitted.** Same correct joins, one fewer false join on curated (5 against
   6). The constant makes the slope more even between gaps (0.44–0.61 against 0.25–1.05 in the
   first round), but it is a second, unbounded parameter whose sign differs between gaps
   (+88, −93, −19, −57 Å). Rejected for simplicity; the docs say the slope is not a physical
   fraction.
3. **Slope fitted by a separate robust fit** (median-based scale, five inner rounds). Same counts,
   three more constants. Rejected.
4. **Slope fixed at 1 (pure geometry).** Gains 12 and loses 10 correct joins on curated; harmful
   on Monopoles. Rejected.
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
| `_REACH_MAX_TAN` | 6.0 | About 80° from the section normal; beyond it `tan` is dominated by tracing error. 6–8% of joined pairs are beyond it. Caps of 2 and 3 give 2 and 1 fewer correct joins on curated. |
| `_SLOPE_BOUNDS` | (0.0, 1.0) | 0 is no effect; 1 is the geometric value. The clip at 1 binds once (curated gap 0, first round, 1.19 unclipped). |
| `_SLOPE_MIN_RESP` | 0.5 | The fit rests on pairs the model takes for joins, so unrelated candidates cannot set it. |
| `_SLOPE_MAX_SE` | 0.25 | The slope is determined to a quarter of its range. |
| `_SLOPE_MIN_PAIRS` | 20 | Between the largest value where the slope should be off (7: FemalePN, and tips forced onto the face on real gaps) and the smallest where it should be on (38: MaleMeiosis gap 1). |

**When the slope is never determined** the function's output is bit-identical to 1.9.0's. That
covers FemalePN's four gaps and every real gap with the joined tips set onto the face.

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
2. Slope pinned to 0: the new function equals 1.9.0's released function exactly on all 22
   captured gaps, and the curated full pipeline gives 1.9.0's joins.
3. Tips on the face (the `zgap` of every end 1.9.0 joins set to 0): equal to 1.9.0 exactly on
   every captured gap.
4. Curated, full pipeline: correct ≥ 1,201, false ≤ 9, at most 3 of 1.9.0's correct joins lost.
5. Curated, graph-only path: correct joins not below the same code with the slope pinned to 0.
6. MaleMeiosis, FemalePN, Monopoles, full pipeline: every interface chained in the 1.9.0 run is
   chained, and `warp_ok` / `qc_ok` are unchanged.
7. On 1.9.0's own joins, per captured gap where the slope is on: the along spread after the
   correction is not larger than before.
8. Joins to decoy ends, per stack, same draws for both scores: the mean of (with the term −
   1.9.0) is at most two standard errors of that mean above 0. This guards only against a wider
   acceptance region; it cannot tell a right correction from a wrong one.

Reported, not gated: joins gained and lost on the three stacks without truth; the slope per
interface and round; time and memory per call of the score (expected +10 to +22%, +60–80 MB on
Monopoles).

## Release

Version 1.10.0 in `pandorica/_version.py`, then `scripts/sync_version.py`, the release date in
`CITATION.cff`, a `1.10.0 (2026-12-09)` block in `CHANGELOG.md`, and every doc that states the
curated numbers or describes the join decision (list in the plan). The date is the day of
writing; if the merge is on another day it changes in the changelog and `CITATION.cff`. No
commit, push or pull request by the assistant: Robert makes all commits.

## Risks

- **Nothing here can tell whether the correction is right on a stack without curated joins.**
  The one curated stack gives the same counts for every variant, and the decoy test passes a
  correction with the wrong sign. A second curated stack is the only real test.
- On MaleMeiosis and Monopoles the term changes a few joins in each direction with no way to say
  which are right.
- The slope depends on the warp's smoothing, the tilt cap and the missing constant; it is not a
  physical fraction.
- Older than this change and as large as its gain: the spread fit has two solutions on curated
  gaps 1 and 2 (other starting values move 1.9.0's joins by +6 / −1 and +3 / −1). Not addressed
  here; worth its own item.
