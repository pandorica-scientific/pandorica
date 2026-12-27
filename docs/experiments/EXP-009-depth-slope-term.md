# EXP-009 — A fitted depth slope in the join decision (about 0.8% more curated joins; one gate failed; shipped in 1.10.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-09
- **Status:** done. Seven of eight ship gates passed. The along-spread gate failed on one gap of
  the largest stack, by an amount inside its noise. Shipped as built in pandorica 1.10.0: the
  maintainer decided on 2026-12-09 to release with the failed gate stated in the changelog.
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

Data: the test stacks of the earlier experiments. Only the curated stack has curated joins (truth:
the reviewed one of EXP-003). The other stacks have none, so checks there use no labels. Besides
full pipeline runs, the ends of every gap were captured in the final aligned frame, so that the
released 1.9.0 score and the new one can be compared on identical input.

**Re-examination of EXP-008** (measurements on the curated stack unless said otherwise):

- **Evidence along a path.** On the true paths through two gaps, the first joint and the piece's
  own bend explain 1.3% of the direction change at the second joint. Inside sections, across cuts
  made by hand, the figure is 0–1.4% on every stack. A path therefore factorises into its
  joints: the best whole-stack decision is the set of best per-gap decisions.
- **Confident joins as cores.** The direction change and offset of confident joins nearby explain
  about 0% of a true join's (−8 to +7% for direction, −23 to 0% for offset, radii 500–4,000 Å).
  The warp and the neighbour shift already use the shared offset.
- **Angle spread measured inside sections** does not transfer across the cut: used in the decision
  it loses true joins.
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

| Variant | Recall | False joins | Correct joins gained / lost |
|---|---|---|---|
| 1.9.0 | 0.976 | baseline | — |
| slope fixed at 1 | 0.978 | a third fewer | about as many gained as lost |
| slope and a constant, fitted | 0.985 | over 40% fewer | gains, none lost |
| slope only, robust fit | 0.985 | a third fewer | gains, none lost |
| slope only, the model's weights (built) | 0.985 | a third fewer | gains, none lost |

The slope has to be fitted: fixed at 1 it also changes many joins on the largest stack and nearly
doubles the joins to decoy ends there. A constant next to the slope costs no joins to drop. Caps of
2 and 3 on `tan(tilt)` give a little less recall than the cap of 6.

**Gates**, set before the final runs, with the rule that a failed gate is reported and nothing is
changed to pass it:

1. the test suite and the linters;
2. with the slope pinned to 0, the score equals the released 1.9.0 function on every captured gap,
   and the curated pipeline gives 1.9.0's joins;
3. with every joined tip set onto its face, the score equals 1.9.0's on every captured gap;
4. curated, full pipeline: recall at least 0.98, no more false joins than 1.9.0, and no more than a
   few correct joins lost;
5. curated, graph-only path: not fewer correct joins than with the slope pinned to 0;
6. the other stacks, full pipeline: every interface still chained, warp and quality flags
   unchanged;
7. on 1.9.0's own joins, per gap where the slope is on: the spread of the along offset is not
   larger after the correction;
8. joins to decoy ends (a quarter of the moving ends copied 5,000 Å away, 10 draws): the mean
   difference to 1.9.0 is at most two standard errors above 0.

## Result

**Gates 1–3: passed.** 336 tests pass, including the three on real data. Pinned to 0, the score
equals 1.9.0's on every captured gap and the curated pipeline returns the same joins. With tips on
the face the slope is 0 and the score equals 1.9.0's on every captured gap. Gates 1–4 were run
again after the code review's edits (docstrings and one guard), with the same results; gates 5–8
were run on the code before those edits.

**Gates 4 and 5: passed.** Curated stack:

| Run | Recall | Precision | F1 |
|---|---|---|---|
| 1.9.0, image path | 0.976 | 0.900 | 0.937 |
| new, image path | 0.985 | 0.899 | 0.940 |
| slope pinned to 0, graph-only path | 0.977 | 0.897 | 0.935 |
| new, graph-only path | 0.985 | 0.901 | 0.941 |

About 0.8% more of the curated joins are found, and no correct join is lost on either path. False
joins fall by a third on the image path and by more than half on the graph-only path. Precision
does not rise because more joins go to pieces the curator deleted; those look like ordinary good
joins at the joint. The slack ratio along the microtubule falls with the term on: part of what was
slack is now predicted.

**Gate 6: passed.** No truth on the other stacks, so the join changes are not scored. Every
interface stays chained and the flags are unchanged. The term changes none of the joins on a stack
with few tilted pairs, and at most about 1.6% on the others; it fitted a clearly positive slope on
two stacks and a slope near 0 on the largest.

**Gate 7: failed on one gap.** Spread = 1.4826 × the median absolute along offset of the tilted
joins, after removing the neighbours' shared shift as the model does. The range is a 95% range from
resampling the joins 2,000 times.

| Stack | Result |
|---|---|
| Curated | the spread falls on every gap, by 27–51%; the mean change is clearly below 0 |
| A second stack | the spread falls on every gap, by 22–48%; the mean change is clearly below 0 |
| The largest stack | the spread falls on all gaps but one, by a few ångströms at most; the mean change is slightly below 0 |

The gap that rises changes by a small amount whose 95% range includes 0, so it is inside the
noise. Measured on the raw along offset, without removing the shared shift, the spread is larger
on several gaps of the largest stack (by a few Å) and on one gap of the second stack (by under
1%); the mean change on the largest stack is then slightly above 0, with a range that includes 0.
So on the largest stack the correction is too small to show in this check either way. The gate had
no allowance for noise. It was not changed.

**Gate 8: passed.** Joins to decoy ends, mean of 10 draws, 1.9.0 → new: 27% fewer on the curated
stack (paired difference 2.8 standard errors below 0), 24% fewer on the second stack (1 standard
error), 8% fewer on the largest stack (4 standard errors), and none on either side on the stack
with few tilted pairs. This guards only against a wider acceptance region. It cannot reject a
correction of the wrong sign; gate 7 is the check for that.

**Cost.** One scoring call on one gap per stack, best of three: time +7%, with a small rise in
peak memory. The alignment-and-decision stage of the full runs, one run each with other jobs on the
machine: 2–6% longer. The peak memory of the whole run, set by the export, does not rise.

**Code review** by an agent that did not write the code: no wrong result or crash on real input.
It found that a reported slope of 0 does not strictly mean the term was never used: once the term
is on, a later round's fit can be clipped to 0. This happened on 11 of 80 synthetic interfaces
without an effect (same joins, log ratio differing from 1.9.0's by at most 5.5e-4) and on no real
gap. The exact promise holds only when no round finds the slope determined.

## Conclusion

On the only stack with curated joins the term finds about 0.8% more of the curated joins and loses
none, on both paths, with a third to more than half fewer false joins. Off, it is exactly 1.9.0.
On the other stacks it changes at most about 1.6% of the joins, and those changes cannot be scored.

What the slope is not, and what stays open:

- **Not a property of the specimen.** The slope is the correction applied in the last decision
  round, after the warp between the two rounds took up its share (the fitted slope falls from the
  first round to the second on every curated gap). It should not be compared between stacks.
- **Not a general law.** It is large on two stacks, small on the largest, and undetermined on one
  with too few tilted pairs to say whether the effect is there.
- **The fit cannot go below 0,** so noise shows only as positive values. A small slope on a
  gap with few joins is not evidence of an effect.
- **Nothing here tests whether the correction is right on a stack without curated joins.** That
  needs a second curated stack. The curated stack is also the one the term was chosen on.
- **Joins far along can drop out.** The corrected offset is what the search radius (2,500 Å) is
  applied to. For the most tilted, deepest pairs of one curated gap the prediction reaches past that
  radius, and the joins lost on the frames are mostly those. None of the lost joins was a correct
  one on the curated stack.
- **Older than this change and as large as its gain:** the fit of the offset spread has two
  solutions on some curated gaps, depending on its start. Not addressed here.

The path and neighbour terms of EXP-008, a whole-stack decision, and growing joins out from
confident cores should not be tried again without new evidence worth more than a few percent.
