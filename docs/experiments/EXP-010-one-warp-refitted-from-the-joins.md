# EXP-010 — One warp, refitted from the current joins; decide until the joins repeat (shipped in 1.12.0)

- **Date:** 2026-12-10
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): the one-warp rule with its stop rule, and on the
  graph-only path the search loop and a final warp refitted on the joins. Measured and left out: a
  search cost on distance alone, and a limit on how fast the offset spread may grow with depth.
- **Data kind:** real
- **Code:** branch `release/1.11.0` on top of pandorica 1.10.0 (`f29e7d7`), measured before it was
  committed. SHA-1 of the code files: `pipeline/core.py` `936454ca`, `stitch.py` `7c6c25bf`,
  `cli.py` `cf4f2a8b`; `matching/matcher.py` is unchanged (`687d0a4a`).

## Question

Robert reviewed the 1.10.0 workflow step by step on 2026-12-10. Four questions came out of it.

1. The join decision runs exactly twice on every gap. Should it run until nothing changes?
2. Each pass moves the ends by a new warp **on top of** the warp before it. Should there instead
   be one warp that is rebuilt whenever an end is joined or unjoined?
3. The search matcher's cost is 0.7 × distance + 0.3 × direction. Does the direction part do
   anything, and can it be dropped?
4. Three of the six false joins of 1.10.0 sit on one curated gap with a very wide fitted offset
   spread. Does a limit on that spread remove them?

## Setup

Data: the four stacks of the earlier experiments. Only the curated stack (5 sections, 4 gaps,
truth `truth_reviewed_2026-12-05.json`, 1,226 joins) has curated joins. MaleMeiosis (4 gaps),
FemalePN (4 gaps) and Monopoles (10 gaps) have none. There, a graph-only run is compared with the
1.10.0 run of the same stack **with** images, whose alignment comes from the image and not from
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

Curated stack, 1.10.0's loop with more decision rounds (correct / false):

| Rounds | Image path | Graph-only |
|---|---|---|
| 1 | 1,206 / 5 | 1,205 / 5 |
| 2 (1.10.0) | 1,207 / 6 | 1,207 / 4 |
| 4 | 1,205 / 6 | 1,206 / 4 |
| 10 | 1,201 / 6 | 1,203 / 4 |
| 25 | 1,198 / 8 | 1,199 / 8 |

Each stacked warp pulls the joined ends closer: their median leftover offset falls from 15–50 nm
in round 1 to 1 nm or less by round 25. The decision then fits a spread near its floor and drops
true joins that sit slightly off. "No change in one round" is also not an end state with stacked
warps: the joins changed again later on 3 of 4 curated gaps (image path). Two rounds were a
compromise that hid this.

### 2. One warp, and the search loop without images

Curated stack, 1,226 joins:

| | Correct | Missed | Wrong partner | No evidence | To deleted pieces | F1 |
|---|---|---|---|---|---|---|
| 1.10.0, image path | 1,207 | 19 | 1 | 5 | 130 | 0.940 |
| 1.11.0, image path | 1,207 | 19 | 0 | 5 | 129 | 0.940 |
| 1.10.0, graph-only | 1,207 | 19 | 0 | 4 | 129 | 0.941 |
| 1.11.0, graph-only | 1,207 | 19 | 0 | 4 | 129 | 0.941 |

The counts hide an exchange. Image path: one curated join lost (gap 07→08, 224→206) and one gained
(gap 08→09, 481→178); the wrong-partner join 489→104 (tips 176 nm apart) and one join to a
deleted piece are gone. Graph-only: one curated join lost (gap 06→07, 488→532) and one gained
(481→178 again); one no-evidence join and one join to a deleted piece are exchanged for others. So on the
curated stack the change is neutral: it finds no more curated joins and loses none on balance.
The fitted values of the two paths now agree to 0.01 on every gap (slack ratio 2.16, 2.10–2.11,
1.28, 2.30; depth slope 1.00, 0.14, 0.24, 0.21).

Stacks without truth, joins per gap. *Shared* is counted against the 1.10.0 image run of the stack.

| Stack, path | 1.10.0 | 1.11.0 | Shared / not, 1.10.0 → 1.11.0 |
|---|---|---|---|
| MaleMeiosis, images | 229, 235, 294, 290 = 1,048 | 231, 235, 294, 293 = 1,053 | 1,046 of the 1,048 kept; 7 new |
| FemalePN, images | 30, 37, 48, 47 = 162 | the same 162 | — |
| Monopoles, images | 1070, 1027, 1028, 1091, 1094, 1063, 1048, 1042, 1043, 1032 = 10,538 | 1071, 1027, 1033, 1091, 1094, 1063, 1048, 1041, 1046, 1038 = 10,552 | 10,524 of the 10,538 kept; 28 new |
| MaleMeiosis, graph-only | 230, 173, 293, 288 = 984 | 229, 234, 297, 293 = 1,053 | 975 / 9 → 1,042 / 11 |
| FemalePN, graph-only | 16, 0, 33, 24 = 73 | 24, 33, 38, 34 = 129 | 67 / 6 → 114 / 15 |
| Monopoles, graph-only | 10,026 | 10,323 | 9,929 / 97 → 10,255 / 68 |

Monopoles graph-only per gap: 1068, 1028, 1028, 1071, 1097, 994, 1037, 1029, 1001, 673 → 1068,
1028, 1033, 1086, 1096, 975, 1044, 1039, 1046, 908. The image run has 1,063 on gap sec10→sec11
and 1,032 on the last gap, sec01→sec02.

What each part contributes, graph-only (joins, shared / not):

| Stack | 1.10.0 | One warp only | One warp + search loop (1.11.0) |
|---|---|---|---|
| Curated (correct / false) | 1,207 / 4 | 1,207 / 4 | 1,207 / 4 |
| MaleMeiosis | 984 (975 / 9) | 1,054 (1,043 / 11) | 1,053 (1,042 / 11) |
| FemalePN | 73 (67 / 6) | 78 (72 / 6) | 129 (114 / 15) |
| Monopoles | 10,026 (9,929 / 97) | 10,137 (10,056 / 81) | 10,323 (10,255 / 68) |

The same search loop with stacked warps had lost two curated joins (1,205 / 4); with one warp it
loses none on balance. On FemalePN gap sec10→sec11, 1.10.0 without images matched 14% of the ends
and did not chain the gap (0 joins); it now matches 65% and chains it (33 joins, the image run has
37). All four FemalePN gaps and all ten Monopoles gaps are chained.

**One gap is worse.** Monopoles sec10→sec11 without images: 994 joins in 1.10.0, 1,056 with one
warp only, 975 with the search loop. No safe warp exists on the joins of its second decision, so
the loop ends there (`rounds=2 (warp refused)` in the log). The last gap rises 673 → 908 from the
same change, and the stack as a whole gains 186 joins from it.

Decisions made per gap: 2 to 5 in the 1.11.0 runs of the four stacks on both paths (44 gaps,
most of them 3 or 4); 8 was the most seen in any test run. The limit of 25 was never reached. On 42
of the 44 gaps the loop ended because the joins repeated. On two it ended on a refused warp, both
on Monopoles without images: sec10→sec11 after 2 decisions and sec01→sec02 after 4.

**The released code gives the same joins as the test harness** that produced the first numbers
(the rule swapped into 1.10.0 in memory): identical join sets on all eight runs, the four stacks
on both paths. The eight runs were repeated after the changes that the code review led to; the
joins were again identical.

### 3. The stored warp of the graph-only path

How far apart the joined tips are after the warp, in ρ (median / 95th percentile per gap), with
the command line's settings. *Before* is the warp of the first search pass, which 1.10.0 stored;
*after* is the warp refitted on the decided joins. The joins are the same in both columns.

| Stack | Before | After | Warp passes its guard, before → after |
|---|---|---|---|
| Curated | 0.51 / 1.44, 0.30 / 0.83, 0.41 / 1.15, 0.37 / 1.67 | 0.30 / 1.12, 0.15 / 0.46, 0.20 / 0.65, 0.13 / 0.42 | 2 → 3 of 4 gaps |
| MaleMeiosis | 0.45 / 0.92, 0.73 / 2.56, 0.25 / 0.92, 0.84 / 2.30 | 0.06 / 0.20, 0.16 / 0.44, 0.22 / 0.66, 0.25 / 0.74 | 2 → 4 of 4 |
| FemalePN | 0.34 / 1.68, 0.87 / 1.86, 0.01 / 0.62, 0.05 / 1.65 | 0.01 / 0.03 on all four | 4 → 4 of 4 |

Before the change the stored warp hardly moved the joined tips towards each other on several gaps
(MaleMeiosis 7→8: 0.89 ρ apart without any warp, 0.84 ρ with it). The joins do not depend on this
warp, so every join count above is unchanged. Monopoles was not measured tip by tip; in its run
the stored warp passes the guard on 8 of 10 gaps (before: 2). Over the four stacks that is 19 of
22 gaps, up from 10. MaleMeiosis without images is now accepted as a whole, with all four gaps
passing the QC (before: two). The three gaps that still fail are curated 06→07 and the two
Monopoles gaps on which the decision loop also ended on a refused warp.

### 4. Search cost on distance alone: not shipped

Measured on top of the changes above (1.11.0 → distance only):

| Stack, path | 1.11.0 | Distance only |
|---|---|---|
| Curated, image path (correct / false / to deleted) | 1,207 / 5 / 129 | 1,206 / 4 / 130 |
| Curated, graph-only | 1,207 / 4 / 129 | 1,206 / 4 / 128 |
| MaleMeiosis, images | 1,053 | 1,051 (both inside the 1,053) |
| FemalePN, images and graph-only | 162, 129 | identical |
| MaleMeiosis, graph-only | 1,053 (1,042 shared) | 1,049 (1,040 shared) |
| Monopoles, graph-only | 10,323 (10,255 shared) | 10,278 (10,207 shared); last gap 908 → 869 |
| Monopoles, images | 10,552 | 10,548 (10,546 of them in the 10,552) |

It loses one curated join on each path and gains none (image path: 145→430 on gap 06→07 lost, the
no-evidence join 201→614 gone; graph-only: 459→558 on gap 07→08 lost), and on no stack does it
find more joins. The direction part is at
most 0.04 of a cost that reaches 0.7, so it only breaks near-ties between partners at almost the
same distance, and there it helps slightly. The weight stays as it is.
On 1.10.0, before the changes above, the same test had looked mixed: no curated join lost, false
joins 6 → 4 on the image path and 4 → 5 graph-only.

### 5. A limit on the growth of the offset spread: not shipped

The decision lets the offset spread grow with the tips' summed depth below the faces, by a factor
fitted per gap between 0 and 1. On the curated stack it is 0.13, 0.05, 0.89 and 0.07; three of
the six false joins of 1.10.0 are on the gap with 0.89 (08→09). A fixed upper limit, tested on
1.10.0:

| Limit | Curated image path (correct / false) | Curated graph-only |
|---|---|---|
| 1.0 (as shipped) | 1,207 / 6 | 1,207 / 4 |
| 0.5 | 1,207 / 4 | 1,208 / 2 |
| 0.3 | 1,207 / 4 | 1,207 / 1 |
| 0.15 | 1,207 / 4 | 1,208 / 1 |

With limit 0.3 on the other stacks: MaleMeiosis identical on both paths; FemalePN 162 → 161 with
images, but 73 → 57 without (all 16 joins of the first gap gone); Monopoles without images
10,026 → 9,647, every gap from the sixth on losing 22 to 100 joins. Without images the leftover
misalignment is larger and deep tips really are further apart. The gain shows only on the stack
the limit was chosen on.

### Cost

Time of the microtubule stage, 1.10.0 (an unpacked copy of the tag) against the release code, run
one after the other on the same machine; two runs each, except Monopoles (one). The copy of 1.10.0
gave 1.10.0's joins and the release code gave the joins above.

| Stack, path | Stage | 1.10.0 | 1.11.0 |
|---|---|---|---|
| Curated, graph-only | pose and joins | 15.0, 15.2 s | 30.7, 28.8 s |
| MaleMeiosis, graph-only | pose and joins | 9.2, 9.4 s | 20.1, 18.7 s |
| FemalePN, graph-only | pose and joins | 0.8, 0.9 s | 1.6, 1.3 s |
| Monopoles, graph-only | pose and joins | 293.5 s | 559.8 s |
| Curated, images | microtubule warp and joins | 13.9, 14.2 s | 17.6, 17.2 s |
| MaleMeiosis, images | microtubule warp and joins | 10.2, 9.9 s | 12.5, 12.1 s |

Without images the stage takes about twice as long: it now runs the search loop (up to six
matches) and 2 to 5 decisions, where it ran one match and two decisions. With images the stage
takes about 23% longer, from the extra decisions; the whole run with images, which is mostly
image work, took 50.5 → 55.8 s on the curated stack and 51.7 → 50.7 s on MaleMeiosis (second
runs; the first run of 1.10.0 was a cold start). Monopoles with images was timed only on a busy
machine and not back to back: 512 s → 662–689 s for the stage. Peak memory was not measured.

### Code review

An agent that did not write the code reviewed the change. It found no place where a warp is fitted
from, or applied to, ends that were already moved. What it did find, and what was done:

- **The stored warp of the graph-only path** did not follow the joins (section 3). Fixed.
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
  identical to 1.10.0 on the curated stack, MaleMeiosis and FemalePN, and on nine of the ten
  Monopoles interfaces. On the tenth, sec01→sec02, the one interface whose rotation the rescue
  takes from the microtubules, the rescue now recovers a different stretch (1.016 × 0.937 →
  1.029 × 0.925) and the pose moves by about 520 Å. Against the hand-recorded pose its error falls
  from 829 to 539 Å; the hand poses are themselves right to within 160–640 Å (EXP-005). Without
  images the poses are identical on all four stacks, as that path solves them before the joins.
- **An older bug in the search matcher's crossing repair** (`uncross_pairs`), outside this change.
  When the repair swaps the partners of two crossed pairs, it goes on comparing the first pair with
  its old moving tip. A second swap in the same sweep then gives that old tip to a third pair: one
  moving tip is in two pairs and another in none. Counted in runs without images: curated stack, 7
  of 19 calls of the repair, 11 of 8,104 pairs; MaleMeiosis 5 of 18 calls, 5 of 5,839 pairs;
  FemalePN none. These are search pairs, which pin the warp; the join decision is made separately
  and gives each tip one partner at most. With the one-line fix (tested in memory, the release
  code unchanged) the joins are identical on the curated stack, FemalePN (both paths) and
  MaleMeiosis with images. MaleMeiosis without images changes on one gap: 3 joins gone, none of
  them made by the run with images, and 2 new, both made by it. Not measured on Monopoles. **Not
  fixed in 1.11.0**: it was not part of this change, and the numbers above were measured without
  the fix.

## Conclusion

The one-warp rule is the correct form of the loop: with it, repeating the decision until the joins
repeat is safe (2 to 5 decisions, no drift), where repeating with stacked warps lost up to 9
curated joins. On the curated stack it changes nothing on balance. Its measurable effect is on
runs without images, where the join stage had no repetition at all: 7% more joins on MaleMeiosis,
3% on Monopoles and 77% on FemalePN, almost all of them joins that the image-aligned run also
makes. Those joins are not scored against a truth.

What stays open:

- **Not confirmed by a truth outside the curated stack.** "Shared with the image run" says the two
  alignments agree, not that a join is right. The joins that are not shared rise on FemalePN
  (6 → 15) and MaleMeiosis (9 → 11) and fall on Monopoles (97 → 68).
- **Monopoles sec10→sec11 without images** is 19 joins below 1.10.0 and 81 below what the rule
  alone gives. The loop ends there on a refused warp after the second decision. Not addressed.
- **FemalePN without images** still finds 129 joins against 162 with images.
- **The wide offset spread on curated gap 08→09** remains, with three of the five false joins left
  on the image path. A fixed limit is not a safe fix.
- **A near-flat microtubule** is expected to travel up to 6 × its depth (the cap on tan(tilt)).
  One case was seen in the false joins; not measured.
- **The crossing-repair bug** (see the code review above) is still in the code.
