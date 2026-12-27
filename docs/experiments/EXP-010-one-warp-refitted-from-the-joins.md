# EXP-010 — One warp, refitted from the current joins; decide until the joins repeat (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-10
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): the one-warp rule with its stop rule, and on the
  graph-only path the search loop and a final warp refitted on the joins. Measured and left out: a
  search cost on distance alone, and a limit on how fast the offset spread may grow with depth.
- **Data kind:** real
- **Code:** branch `release/1.11.0` on top of pandorica 1.10.0 (`f29e7d7`), measured before it was
  committed. SHA-1 of the code files: `pipeline/core.py` `936454ca`, `stitch.py` `7c6c25bf`,
  `cli.py` `cf4f2a8b`; `matching/matcher.py` is unchanged (`687d0a4a`).

## Question

The maintainer reviewed the 1.10.0 workflow step by step on 2026-12-10. Four questions came out
of it.

1. The join decision runs exactly twice on every gap. Should it run until nothing changes?
2. Each pass moves the ends by a new warp **on top of** the warp before it. Should there instead
   be one warp that is rebuilt whenever an end is joined or unjoined?
3. The search matcher's cost is 0.7 × distance + 0.3 × direction. Does the direction part do
   anything, and can it be dropped?
4. Half of the false joins of 1.10.0 sit on one curated gap with a very wide fitted offset
   spread. Does a limit on that spread remove them?

## Setup

Data: the test stacks of the earlier experiments. Only the curated stack has curated joins (truth:
the reviewed one of EXP-003). The other stacks have none. There, a graph-only run is compared with
the 1.10.0 run of the same stack **with** images, whose alignment comes from the image and not from
the microtubules: joins found by both are counted as *shared*. This is agreement, not truth.

All numbers are full pipeline runs. "False" is wrong partner plus no evidence; joins to pieces the
curator deleted are listed apart, as in EXP-009.

**Where 1.10.0 puts one warp on another.** The exported warp of the image path was already a
single warp, fitted on the final joins from the coarse position. The frames in which pairs and
joins are *found* were stacked:

- the search loop (`_find_joins`, image path) moved the already moved ends again on each of up to
  6 passes;
- the decision (`_decide_in_frame`) added one more warp on that;
- the graph-only path applied the warp of its one search pass and put the decision warp on top.

**The rule tested ("one warp").** At any moment there is one warp. It is always fitted from the
moving ends as the pose left them, before any warp, onto the partners of the moment: the search
pairs in the search loop, the joins in the decision. A new warp replaces the one before it. The
decision repeats until it returns joins that an earlier decision returned (the same as the last
one, or a loop through several), with a limit of 25; it also stops on fewer than 4 joins or a
refused warp.

**The search loop on the graph-only path.** Up to 1.10.0 that path paired once, fitted one warp
and decided twice. Tested: after the rigid fit, run the same two stages as the image path
(`_find_joins`) from the posed ends.

**The stored warp of the graph-only path.** Up to 1.10.0 the warp that this path kept for the
export and the QC was the one fitted on the pairs of its single search pass. An independent code
review of this change pointed out that the joins no longer have anything to do with that warp.
Tested: refit it on the decided joins from the posed ends, as the image path does.

## Result

### 1. More rounds with stacked warps make the result worse

Curated stack, 1.10.0's loop with more decision rounds (recall):

| Rounds | Image path | Graph-only |
|---|---|---|
| 1 | 0.984 | 0.983 |
| 2 (1.10.0) | 0.985 | 0.985 |
| 4 | 0.983 | 0.984 |
| 10 | 0.980 | 0.981 |
| 25 | 0.977 | 0.978 |

False joins stay nearly level up to 10 rounds and rise at 25 rounds (by a third on the image path,
to twice as many on the graph-only path).

Each stacked warp pulls the joined ends closer: their median leftover offset falls from tens of
nanometres in round 1 to about nothing by round 25. The decision then fits a spread near its floor
and drops true joins that sit slightly off. "No change in one round" is also not an end state with
stacked warps: the joins changed again later on most curated gaps (image path). Two rounds were a
compromise that hid this.

### 2. One warp, and the search loop without images

Curated stack:

| | F1 |
|---|---|
| 1.10.0, image path | 0.940 |
| 1.11.0, image path | 0.940 |
| 1.10.0, graph-only | 0.941 |
| 1.11.0, graph-only | 0.941 |

Correct and missed joins are the same in all four rows. The counts hide an exchange. On the image
path one curated join is lost and one gained; the one wrong-partner join and one join to a deleted
piece are gone. On the graph-only path one curated join is lost and one (the same) gained; one
no-evidence join and one join to a deleted piece are exchanged for others. So on the curated stack
the change is neutral: it finds no more curated joins and loses none on balance. The fitted values
of the two paths now agree to 0.01 on every gap.

Stacks without truth:

- **With images** the change is small: under 1% of the joins are new on any stack, and more than
  99% of the 1.10.0 joins are kept. A stack with few ends per face gets exactly the same joins.
- **Without images** the join counts rise, as a share of the 1.10.0 count: 3% on the largest
  stack, 7% on a medium one and 77% on the stack with few ends per face. Most of the new joins are
  also made by the image run. The share of joins the image run does not make was 8% on the sparse
  stack (now 12%), 0.9% on the medium one (now 1.0%) and 1.0% on the largest (now 0.7%).

What each part contributes, graph-only: on the medium stack all of the gain comes from the
one-warp rule alone. On the largest stack the one-warp rule gives about 1% and the search loop the
rest of the 3%. On the sparse stack the one-warp rule adds a few percent and the search loop most
of the 77%. The same search loop with stacked warps had lost a couple of curated joins; with one
warp it loses none on balance.

One gap of the sparse stack was not chained by 1.10.0 without images (no joins, few ends matched);
it now is, with nearly as many joins as in the image run. All gaps of the sparse and the largest
stack are chained.

**One gap is worse.** On one gap of the largest stack without images the joins fall by about 2%
against 1.10.0 (the one-warp rule alone gave 6% more). No safe warp exists on the joins of its
second decision, so the loop ends there (`rounds=2 (warp refused)` in the log). Another gap of
that stack gains more from the same change, and the stack as a whole gains about 2% from it.

Decisions made per gap: 2 to 5 in the 1.11.0 runs of all stacks on both paths (most of them 3 or
4); 8 was the most seen in any test run. The limit of 25 was never reached. On nearly all gaps
the loop ended because the joins repeated. On a few gaps, all of the largest stack without images,
it ended on a refused warp.

**The released code gives the same joins as the test harness** that produced the first numbers
(the rule swapped into 1.10.0 in memory): identical join sets on every stack on both paths. The
runs were repeated after the changes that the code review led to; the joins were again identical.

### 3. The stored warp of the graph-only path

The distance between the joined tips after the warp was compared (median and 95th percentile per
gap, in ρ, with the command line's settings). *Before* is the warp of the first search pass, which
1.10.0 stored; *after* is the warp refitted on the decided joins. The joins are the same in both.

The median leftover distance falls on nearly every gap, often to a fraction of its former value, and
on the sparse stack to almost nothing. Before the change the stored warp hardly moved the joined
tips towards each other on several gaps. The joins do not depend on this warp, so every join count
above is unchanged. The share of gaps on which the warp passes its guard rises from under half to
most. The medium stack without images is now accepted as a whole, with all gaps passing the QC
(before: half). The gaps that still fail are one on the curated stack and the gaps of the largest
stack on which the decision loop also ended on a refused warp.

### 4. Search cost on distance alone: not shipped

Measured on top of the changes above (1.11.0 → distance only). On the curated stack it loses one
curated join on each path and gains none; on no other stack does it find more joins (the join counts
are equal or lower by under 1%, the sparse stack is identical, and one gap of the largest stack
without images falls a little more). The direction part is at most 0.04 of a cost that reaches 0.7,
so it only breaks near-ties between partners at almost the same distance, and there it helps
slightly. The weight stays as it is. On 1.10.0, before the changes above, the same test had looked
mixed: no curated join lost, a few fewer false joins on the image path and one more graph-only.

### 5. A limit on the growth of the offset spread: not shipped

The decision lets the offset spread grow with the tips' summed depth below the faces, by a factor
fitted per gap between 0 and 1. On the curated stack it is small on most gaps and near 1 on one;
half of the false joins of 1.10.0 are on that gap. A fixed upper limit (1.0 is as shipped; 0.5, 0.3
and 0.15 tested) on 1.10.0:

- On the curated stack every limit keeps the correct joins (one more on the graph-only path for
  0.5 and 0.15) and cuts false joins: by a third on the image path, by half or more on the
  graph-only path.
- With limit 0.3 on the other stacks: the medium stack is identical on both paths; the sparse stack
  loses almost nothing with images but about a fifth of its joins without (one gap loses them all);
  the largest stack without images loses about 4% of its joins. Without images the leftover
  misalignment is larger and deep tips really are further apart. The gain shows only on the stack
  the limit was chosen on.

### Cost

Time of the microtubule stage, 1.10.0 (an unpacked copy of the tag) against the release code, run
one after the other on the same machine; two runs each, except the largest stack (one). The copy
of 1.10.0 gave 1.10.0's joins and the release code gave the joins above.

- Without images the stage takes about twice as long on every stack: it now runs the search loop
  (up to six matches) and 2 to 5 decisions, where it ran one match and two decisions.
- With images the stage takes about 20–25% longer, from the extra decisions; the whole run with
  images, which is mostly image work, changed by +10% and −2% on two stacks (second runs; the
  first run of 1.10.0 was a cold start). The largest stack with images was timed only on a busy
  machine and not back to back: the stage took about 30% longer.

Peak memory was not measured.

### Code review

An agent that did not write the code reviewed the change. It found no place where a warp is fitted
from, or applied to, ends that were already moved. What it did find, and what was done:

- **The stored warp of the graph-only path** did not follow the joins (result 3 above). Fixed.
- **Four ways to break the loop that no test noticed:** a decision that never moves to the
  refitted frame; the decision starting in the last search frame instead of the best; no stop on
  fewer than four joins; a refused warp applied anyway. Tests were added. Ten such breaks, made one
  at a time in a copy of the code, are now each caught by at least one test.
- **The number of decisions did not say why the loop ended.** `join_stop` was added (`repeat`,
  `few joins`, `warp refused`, `limit`) and is shown in the log when it is not `repeat`.
- **A warp fit on pairs that lie exactly on one line** fails and returns "no warp, safe"
  (`fit_guarded_warp`). The loop then goes on from the unwarped ends, where 1.10.0 kept its current
  frame. This needs four or more paired tips exactly on a line. Not changed.
- **The search fraction of the best pass shifts a little** with the one-warp rule, and the scale
  gate and the rescue were tuned on the old values. With images, the same interfaces are gated and
  rescued as in 1.10.0, and every interface is accepted and chained. The section poses are
  identical to 1.10.0 on all stacks except one interface of the largest stack, the one whose
  rotation the rescue takes from the microtubules: there the rescue now recovers a different
  stretch and the pose moves by a few hundred ångströms. Against the hand-recorded pose its error
  falls by about a third; the hand poses are themselves right to within a few hundred ångströms
  (EXP-005). Without images the poses are identical on all stacks, as that path solves them before
  the joins.
- **An older bug in the search matcher's crossing repair** (`uncross_pairs`), outside this change.
  When the repair swaps the partners of two crossed pairs, it goes on comparing the first pair with
  its old moving tip. A second swap in the same sweep then gives that old tip to a third pair: one
  moving tip is in two pairs and another in none. Counted in runs without images: it happens in a
  minority of calls of the repair and touches about 0.1% of the pairs on the stacks where it
  occurs, and on none of the sparse stack. These are search pairs, which pin the warp; the join
  decision is made separately and gives each tip one partner at most. With the one-line fix (tested
  in memory, the release code unchanged) the joins are identical on the curated stack, the sparse
  stack and, with images, the medium stack. The medium stack without images changes on one gap by
  a few joins: the joins gone were none of those made by the run with images, the new ones both
  were. Not measured on the largest stack. **Not fixed in 1.11.0**: it was not part of this change,
  and the numbers above were measured without the fix.

## Conclusion

The one-warp rule is the correct form of the loop: with it, repeating the decision until the joins
repeat is safe (2 to 5 decisions, no drift), where repeating with stacked warps lost up to about
0.7% of the curated joins. On the curated stack it changes nothing on balance. Its measurable effect
is on runs without images, where the join stage had no repetition at all: 3% to 77% more joins
depending on the stack, almost all of them joins that the image-aligned run also makes. Those joins
are not scored against a truth.

What stays open:

- **Not confirmed by a truth outside the curated stack.** "Shared with the image run" says the two
  alignments agree, not that a join is right. The share of joins that are not shared rises on two
  stacks and falls on the largest.
- **One gap of the largest stack without images** has about 2% fewer joins than 1.10.0 and about 8%
  fewer than the rule alone gives. The loop ends there on a refused warp after the second decision.
  Not addressed.
- **The stack with few ends per face without images** still finds fewer joins than with images.
- **The wide offset spread on one curated gap** remains, with a majority of the false joins left on
  the image path. A fixed limit is not a safe fix.
- **A near-flat microtubule** is expected to travel up to 6 × its depth (the cap on tan(tilt)).
  One case was seen in the false joins; not measured.
- **The crossing-repair bug** (see the code review above) is still in the code.
