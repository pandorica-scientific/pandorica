# EXP-009 — A fitted depth slope in the join decision (+10 curated joins; one gate failed; shipped in 1.10.0)

- **Date:** 2026-12-09
- **Status:** done. Seven of eight ship gates passed. The along-spread gate failed on one Monopoles
  gap, by an amount inside its noise. Shipped as built in pandorica 1.10.0: Robert decided on
  2026-12-09 to release with the failed gate stated in the changelog.
- **Data kind:** real
- **Code:** branch `release/1.10.0` on top of pandorica 1.9.0 (`ac3ea21`), measured before it was
  committed. SHA-1 of the three code files: `matcher.py` `687d0a4a`, `stitch.py` `a2817d9a`,
  `cli.py` `9d9bf4d3`.

## Question

EXP-008 tried to decide all joins of a stack at once and lost joins. Two questions followed.

1. Is there evidence beyond one gap that the per-gap decision does not use: along a microtubule's
   path through several sections, or from confident joins nearby?
2. If not, is there anything left inside one gap that the decision does not model?

## Setup

Data: the four stacks of the earlier experiments. Only the curated stack (5 sections, 4 gaps, truth
`truth_reviewed_2026-12-05.json`, 1,226 joins) has curated joins. MaleMeiosis (4 gaps), FemalePN
(4 gaps) and Monopoles (10 gaps) have none, so checks there use no labels. Besides full pipeline
runs, the ends of every gap were captured in the final aligned frame (22 gaps), so that the released
1.9.0 score and the new one can be compared on identical input.

**Re-examination of EXP-008** (measurements on the curated stack unless said otherwise):

- **Evidence along a path.** On 430 true paths through two gaps, the first joint and the piece's
  own bend explain 1.3% of the direction change at the second joint. Inside sections, across cuts
  made by hand, the figure is 0–1.4% on all four stacks. A path therefore factorises into its
  joints: the best whole-stack decision is the set of best per-gap decisions.
- **Confident joins as cores.** The direction change and offset of confident joins nearby explain
  about 0% of a true join's (−8 to +7% for direction, −23 to 0% for offset, radii 500–4,000 Å).
  The warp and the neighbour shift already use the shared offset.
- **Angle spread measured inside sections** does not transfer across the cut: used in the decision
  it loses 6 true joins (29 with the curve measured on Monopoles).
- **Why EXP-008's terms lost joins.** Their "same microtubule" model was too light-tailed (7.1% of
  true path bends lie beyond 3 sigma, 1.1% predicted), and they counted the per-gap evidence a
  second time (correlation with the per-gap score −0.35 and −0.45 on true pairs).

**What was left.** The decision gives the offset along a microtubule extra slack but predicts
nothing. A microtubule tilted against the section normal, whose tips sit below the two faces,
travels `tan(tilt) × depth` in the section plane between them (`depth`: the two tips' summed
distance from their faces; this product is the pair's *reach*). Its partner should lie that much
further along its direction.

**The term.** The partner is expected `slope × reach` further along, with `tan(tilt)` capped at 6.
The slope is fitted per gap, between 0 and 1, inside the existing fit, from the second round on:
weighted least squares through the origin on the pairs at least 50% likely to be joins, with the
offset model's own weights. It is used only once a round finds it determined: standard error below
0.25, and the evidence spread over the equivalent of at least 20 pairs. From then on every round
uses its own fit. If no round finds it determined, the score is 1.9.0's, bit for bit.

**Choices made by measurement** (curated stack, full pipeline, counts against the truth):

| Variant | Correct | Missed | False | Joins to deleted pieces | Correct gained / lost |
|---|---|---|---|---|---|
| 1.9.0 | 1,197 | 29 | 9 | 124 | — |
| slope fixed at 1 | 1,199 | 27 | 6 | 125 | +12 / −10 |
| slope and a constant, fitted | 1,207 | 19 | 5 | 131 | +10 / −0 |
| slope only, robust fit | 1,207 | 19 | 6 | 130 | +10 / −0 |
| slope only, the model's weights (built) | 1,207 | 19 | 6 | 130 | +10 / −0 |

The slope has to be fitted: fixed at 1 it also changes 163 joins on the Monopoles frames and nearly
doubles the joins to decoy ends there (65 → 116). A constant next to the slope costs no joins to
drop. Caps of 2 and 3 on `tan(tilt)` give 1,205 and 1,206 correct.

**Gates**, set before the final runs, with the rule that a failed gate is reported and nothing is
changed to pass it:

1. the test suite and the linters;
2. with the slope pinned to 0, the score equals the released 1.9.0 function on all 22 gaps, and
   the curated pipeline gives 1.9.0's joins;
3. with every joined tip set onto its face, the score equals 1.9.0's on all 22 gaps;
4. curated, full pipeline: at least 1,201 correct, at most 9 false, at most 3 correct joins lost;
5. curated, graph-only path: not fewer correct joins than with the slope pinned to 0;
6. the other three stacks, full pipeline: every interface still chained, warp and quality flags
   unchanged;
7. on 1.9.0's own joins, per gap where the slope is on: the spread of the along offset is not
   larger after the correction;
8. joins to decoy ends (a quarter of the moving ends copied 5,000 Å away, 10 draws): the mean
   difference to 1.9.0 is at most two standard errors above 0.

## Result

**Gates 1–3: passed.** 336 tests pass, including the three on real data. Pinned to 0, the score
equals 1.9.0's on 22 of 22 gaps and the curated pipeline returns the same 1,332 joins. With tips on
the face the slope is 0 and the score equals 1.9.0's on 22 of 22 gaps. Gates 1–4 were run again
after the code review's edits (docstrings and one guard), with the same results; gates 5–8 were
run on the code before those edits.

**Gates 4 and 5: passed.** Curated stack, counts against the truth:

| Run | Correct | Missed | False | Joins to deleted pieces | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|
| 1.9.0, image path | 1,197 | 29 | 9 | 124 | 0.976 | 0.900 | 0.937 |
| new, image path | 1,207 | 19 | 6 | 130 | 0.985 | 0.899 | 0.940 |
| slope pinned to 0, graph-only path | 1,198 | 28 | 10 | 128 | 0.977 | 0.897 | 0.935 |
| new, graph-only path | 1,207 | 19 | 4 | 129 | 0.985 | 0.901 | 0.941 |

No correct join is lost on either path (+10 / −0 and +9 / −0). Precision does not rise because
more joins go to pieces the curator deleted; those look like ordinary good joins at the joint.
Fitted slopes: image path 0.96, 0.15, 0.23, 0.21; graph-only 1.00, 0.13, 0.28, 0.21. The slack
ratio along the microtubule falls with the term on (image path 2.65, 2.27, 1.40, 3.05 → 2.14, 2.10,
1.27, 2.30): part of what was slack is now predicted.

**Gate 6: passed.** No truth on these stacks, so the join changes are not scored.

| Stack | Fitted slope per gap | Joins | Gained / lost | Interfaces chained, flags |
|---|---|---|---|---|
| FemalePN | 0, 0, 0, 0 | 162 → 162 | +0 / −0 | 4 of 4, unchanged |
| MaleMeiosis | 0.22, 0.48, 0.57, 0.55 | 1,041 → 1,048 | +12 / −5 | 4 of 4, unchanged |
| Monopoles | 0.03–0.12 | 10,538 → 10,538 | +14 / −14 | 10 of 10, unchanged |

**Gate 7: failed on one gap.** Spread = 1.4826 × the median absolute along offset of the tilted
joins, after removing the neighbours' shared shift as the model does. The range is a 95% range from
resampling the joins 2,000 times.

| Stack | Gaps with the slope on | Spread before → after (Å) | Mean change (Å), 95% range |
|---|---|---|---|
| Curated | 4 | 248 → 121, 132 → 97, 132 → 89, 123 → 84 | −61.0 (−72.0 to −49.2) |
| MaleMeiosis | 4 | 59 → 46, 122 → 71, 152 → 79, 162 → 107 | −48.3 (−56.8 to −38.2) |
| Monopoles | 10 | nine gaps fall by 0.6–6.0; one rises, 84.0 → 85.9 | −2.8 (−4.5 to −1.1) |

The gap that rises (Monopoles sec01→sec02, slope 0.03) changes by +1.9 Å with a range of −3.4 to
+5.6 Å. Measured on the raw along offset, without removing the shared shift, the spread is larger
on six Monopoles gaps (by 1.0–3.6 Å) and on MaleMeiosis gap 0 (54.1 → 54.5 Å); the Monopoles mean
change is then +0.8 Å (−0.9 to +2.6). So on Monopoles the correction is too small to show in this
check either way. The gate had no allowance for noise. It was not changed.

**Gate 8: passed.** Joins to decoy ends, mean of 10 draws, 1.9.0 → new: curated 26.8 → 19.6 (paired
difference −7.2, standard error 2.6), MaleMeiosis 6.8 → 5.2 (−1.6, 1.6), FemalePN 0 → 0, Monopoles
67.6 → 62.4 (−5.2, 1.2). This guards only against a wider acceptance region. It cannot reject a
correction of the wrong sign; gate 7 is the check for that.

**Cost.** One scoring call on one gap per stack, best of three: time +7% (curated 0.33 → 0.35 s,
MaleMeiosis 0.15 → 0.16 s, Monopoles 2.31 → 2.47 s; FemalePN +13% of 0.01 s); peak memory of the
call +10, +5, +73 and 0 MB. The alignment-and-decision stage of the full runs, one run each with
other jobs on the machine: curated 13.5 → 14.1 s, MaleMeiosis 9.3 → 9.9 s, FemalePN 0.7 → 0.8 s,
Monopoles 481 → 491 s. The peak memory of the whole run, set by the export, does not rise.

**Code review** by an agent that did not write the code: no wrong result or crash on real input.
It found that a reported slope of 0 does not strictly mean the term was never used: once the term
is on, a later round's fit can be clipped to 0. This happened on 11 of 80 synthetic interfaces
without an effect (same joins, log ratio differing from 1.9.0's by at most 5.5e-4) and on none of
the 22 real gaps. The exact promise holds only when no round finds the slope determined.

## Conclusion

On the only stack with curated joins the term finds 10 more correct joins and loses none, on both
paths, with fewer false joins (9 → 6 and 10 → 4). Off, it is exactly 1.9.0. On the other stacks it
changes 0–1.6% of the joins (FemalePN none, Monopoles 28 of 10,538, MaleMeiosis 17 of 1,041), and
those changes cannot be scored.

What the slope is not, and what stays open:

- **Not a property of the specimen.** The slope is the correction applied in the last decision
  round, after the warp between the two rounds took up its share (curated, round 1 → 2: 1.00 →
  0.95, 0.24 → 0.14, 0.32 → 0.23, 0.34 → 0.21). It should not be compared between stacks.
- **Not a general law.** It is large on the curated stack and MaleMeiosis, 0.03–0.12 on Monopoles,
  and undetermined on FemalePN, which has too few tilted pairs to say whether the effect is there.
- **The fit cannot go below 0,** so noise shows only as positive values. A slope of 0.1–0.3 on a
  gap with few joins is not evidence of an effect.
- **Nothing here tests whether the correction is right on a stack without curated joins.** That
  needs a second curated stack. The curated stack is also the one the term was chosen on.
- **Joins far along can drop out.** The corrected offset is what the search radius (2,500 Å) is
  applied to. On curated gap 0 the prediction reaches 2,926 Å for the most tilted, deepest pairs,
  and the joins lost on the frames are mostly those. None of the lost joins was a correct one on
  the curated stack.
- **Older than this change and as large as its gain:** the fit of the offset spread has two
  solutions on curated gaps 1 and 2, depending on its start. Not addressed here.

The path and neighbour terms of EXP-008, a whole-stack decision, and growing joins out from
confident cores should not be tried again without new evidence worth more than a few percent.
