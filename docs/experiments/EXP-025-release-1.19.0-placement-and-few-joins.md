# EXP-025 — 1.19.0: placements found again, cuts with few joins, a second truth

- **Date:** 2026-12-23 to 2026-12-24
- **Status:** done. A to E ship in 1.19.0 (B and C at the maintainer's decision), G is left out. The FemalePN
  truth was corrected twice after the release, on 2026-12-24 (see *The FemalePN truth, corrected*); the FemalePN numbers here
  are the corrected ones, with the first ones where they led to a decision.
- **Data kind:** real. The four test stacks and the four shared cases (101 cuts), as in EXP-022, plus one new
  truth: FemalePN, all its joins judged by the maintainer. Cases are named by number only.
- **Code:** branch `release/1.19.0` from `main` at `76f654a` (1.18.1) and the working tree after it; every
  check ran on a frozen copy. Machine: Apple M1 Pro, 10 cores, 32 GB; data on an external spinning disk.
  Scripts (local, not in git): `scratch-workspace/quickcheck/` (the check),
  `scratch-workspace/release-1.19.0/` and `scratch-workspace/v2-phase0/`.
- **Design:** `docs/superpowers/specs/2026-12-23-1.19.0-phase0-fixes-design.md`.

## Question

Research for a possible 2.0.0 found faults in 1.18.1 that need no new method: rotations turned by half a turn
without images, real ends taken for duplicates, a check that misses a wrong stretch, placements a little
off, and cuts placed right but left out by the 30 % rule. Does each fix hold up alone?

## Setup

- **The full check** is that of EXP-022 (four stacks stitched, four cases replayed, each cut compared with the
  state before), with three new measures: joins gained and lost per cut, cuts newly connected or no longer
  connected, and the FemalePN joins against the new truth.
- **The FemalePN truth.** An earlier review had covered every end near a cut that was not joined. For this one
  the maintainer judged, blind to the version, the 171 joins that 1.12.0, 1.15.0, 1.18.1 or a research
  prototype makes and that no review had covered: 158 right, 13 wrong. Together: 174 joins, 536 ends that end
  for real; after the corrections 179 and 532.
- **Blind placements.** For the two cuts of case 2 that were in doubt he chose among three placements shown
  without names. He chose neither time that of 1.18.1.

## Result

| Change | Compared with | Verdict | What changed |
|---|---|---|---|
| A. The continuity step confirms a rotation, never turns it | 1.18.1 | identical | Acts only without images: 42 of 42 cuts with a known rotation right, 34 before |
| B. Duplicate radius at most 250 Å | A | mixed | FemalePN 163 → 168 right, 1 wrong before and after. Case 2: 13 joins gained, 8 lost, on its first four cuts |
| C. Stretch check against the image's own pose, before the rescue | A | mixed | Case 2, 18→19 connected (314 joins; faces agree 0.013 → 0.058). Case 2, 15→16: 765 → 770 joins, faces 0.110 → 0.100 |
| D. Placement refitted from its own joins | C | better | Case 2, 19→20 connected (467 joins; 0.035 → 0.101) and 18→19 314 → 405 joins (0.058 → 0.080). Case 3, 34→35 33 → 43 joins (0.001 → 0.091) |
| E. Cuts with 10 to 30 % of the ends joined | D | better | Five more cuts connected with 233 joins: case 1, 6→7, 8→9, 11→12, 13→14; case 3, 6→7. The faces agree better on four of them |

The curated stack, MaleMeiosis and Monopoles are byte-identical under A to E, FemalePN under all but B.

- **C's loss on 15→16** is not in the joins or the warp (faces with the warp alone 0.0938 → 0.0944). Both
  versions repair a wrong stretch there, 1.18.1 with the rescue, C with the image's own pose. The image fill
  then misses its bar (2.45 against 2.47; before 2.55 against 1.65), and with it 0.010 of agreement.
- **B's "worse" marks** are a larger tip gap on the FemalePN cut where three of the added right joins lie,
  and joined pairs pulled further apart on two cuts of case 2 whose joins changed.

### The 30 % rule

- 760 wrong placements of 95 cuts, scored: 99 % join under 4.3 % of the ends, none more than 9.5 %, none
  with 12 joins more than 9.1 %.
- 188 runs of faces that do not belong together (the upper one mirrored) through the whole stitch, rescue and
  refit included, with an image pose and without: none connected. One reached 10.3 % with 51 joins, 6 of them
  sure.
- 172 runs of a section on the one after next: 9 connected, all at the true place (0.4 to 4.2 end spacings
  off, turned by at most 5°).
- Joins right at a right placement, on the curated stack with its partners thinned out: 74 % at 10 to 20 %
  joined, 85 % at 20 to 30 %, 97 % above; with odds of 9 to 1 or better 84 % and 93 %.
- At least half of the joins were sure on each of 35 right placements under 30 %. Three cuts of case 3 have 7,
  16 and 25 %: they stay unconnected.

### A sample of joins, judged by eye

The maintainer judged 81 joins of the shared cases on 2026-12-24, shuffled and without being told where each
came from: 60 from the seven newly connected cuts (8 a cut, all 12 of the cut in case 3) and the 21 that B
adds or takes away.

| Joins | Right | Wrong | Cannot tell |
|---|---|---|---|
| Five cuts with few ends joined (E) | 36 | 4 | 4 |
| Two cuts of case 2 (C and D) | 15 | 1 | 0 |
| Added by B | 7 | 5 | 1 |
| Taken away by B | 3 | 3 | 2 |

- **E passes the bar set before the build** (about 85 %): 36 of the 40 he could judge, 90 %. Counting the four
  unclear ones as wrong it is 82 %. The wrong ones are on two cuts: case 1, 11→12 (2 of 8) and case 3, 6→7
  (2 of 12).
- **B on case 2 is close to even.** Four more right joins and two more wrong ones, but in two places he called
  both the join B takes away and the ones that replace it right, and they share an end, so they cannot all
  be. Without those two places: 3 right and 5 wrong added, 1 right and 3 wrong taken away.
- Of the joins he judged, G takes away four right ones and two wrong ones, and adds one wrong one. Joins
  that only G makes were not on the page.
- For ten joins he answered "cannot tell" or asked for a wider view, to see whether the microtubules and the
  tissue around the join line up. The pictures of 30 of the 44 joins on the five cuts were blurred:
  the cases hold no full-resolution image there.

### The final state

A to E together, with the fixes of the code review, against the same without B: mixed, with exactly what B
did alone. FemalePN 163 / 1 → 168 / 1; the four cuts of case 2 gain 13 joins and lose 8, and their faces agree
0.105 → 0.108, 0.140 → 0.141, 0.149 → 0.144 and 0.053 → 0.065 (a fill passes there that did not). No other cut
changes. Case 2 takes as long as without B (360 and 361 s); the slower run seen when B was checked alone
did not come back. The maintainer kept B on 2026-12-24, and this state is the new baseline.

Against 1.18.1: seven more cuts connected with 1,105 joins, no cut lost; FemalePN five more right joins; the curated
stack, MaleMeiosis and Monopoles byte-identical.

### The neighbourhood of the join decision (G)

Measured on the first FemalePN truth, the choice of the neighbourhood per cut (1.17.0) seemed to cost joins.
The corrected truth says the opposite. Right and wrong joins, one decision per cut under 1.18.1's placements:

| | FemalePN, first truth | FemalePN, corrected | Curated |
|---|---|---|---|
| Chosen per cut (1.17.0 to 1.18.1) | 155 / 9 | 163 / 1 | 1,199 / 4 |
| Chosen per cut, with B | 160 / 9 | 168 / 1 | 1,199 / 4 |
| Fixed: 2,000 Å, shrink 2 | 157 / 4 | 157 / 4 | 1,201 / 5 |
| Fixed, with B | 161 / 4 | 161 / 4 | 1,201 / 5 |

The fixed neighbourhood scores the same on both truths, but with other joins: three that counted as wrong are right,
and three that counted as right are wrong. The same holds for 1.12.0, 158 / 4 on both.

The fifth wrong join on the curated stack links two ends its truth says nothing about, at even odds.

In whole runs, on top of E: mixed. Curated 1,199 → 1,201 right; FemalePN 163 / 1 → 157 / 4 (on the first truth
155 / 9 → 157 / 4). On the shared
cases the faces agree less at 17 of 79 cuts and better at 6 (changes over 0.005; mean −0.0021, standard error
0.0010), and 518 of 41,673 joins are lost, 139 of them on one cut of case 3 that falls under 30 %.

The two differ on one FemalePN cut, sec10→sec11. There the choice per cut takes one shift for the whole face (a
width of 138,500 Å at a spacing of 4,328 Å), and the fixed 2,000 Å is in effect no neighbourhood. The maintainer
left G out on 2026-12-24, before the correction. The choice per cut stays.

### The FemalePN truth, corrected

The search for the cause of the "five wrong joins 1.12.0 did not make", all on sec10→sec11, found them right and
the truth wrong.

- **The pictures were not neutral.** The review of the 171 joins used pictures cut from the volume 1.15.0 had
  stitched, and its warp makes 1.15.0's own joins meet. Of the joins 1.15.0 had made 157 were judged right and 4
  wrong, of the others 1 and 9.
- **The disputed joins.** Eight joins at two spots, where each microtubule takes its neighbour's partner. Apart from
  them, 1.12.0, 1.15.0 and 1.19.0 make the same wrong joins on this stack.
- **At the seam.** Each piece was extended along its own direction to the face and the upper face placed by a smooth
  warp from the 35 undisputed joins (none within 3,000 Å). Undisputed joins miss their neighbours' prediction by a
  median of 136 Å (90 %: 288 Å), the five current joins by 24 to 170 Å, the three joins the truth had by 453, 513
  and 736 Å, more than any undisputed join.
- **In the image.** With the microtubules masked, the faces correlate better at the current joins' shift at both
  spots, in all three window sizes. The method finds the shift of undisputed joins to within 300 Å at 31 of 35.
- **By eye.** The maintainer judged 14 joins again on pictures from the raw sections, the eight and six others. At
  the first spot he found the three current joins right and the two old ones wrong: three microtubules run side by
  side from one section to the next, and only these joins keep their order. At the second he called both current joins
  and the old one right; the old one shares an end with each of them, so it was taken out. A join every version
  makes (sec10→sec11, 3→38), first judged wrong, he now found right.
- **The last three.** Every version makes the three joins still called wrong, and they had been judged on the first
  pictures only. The maintainer judged them again later the same day, on pictures from the raw sections, in random
  order among 131 places of another stack. Two are right (sec11→sec12, 82→19, and sec12→sec13, 37→83). The third is
  wrong again (sec11→sec12, 14→17): its two pieces lean opposite ways.

The truth now has 179 joins and 532 ends that end for real. 1.12.0 and 1.15.0 make 4 wrong joins on it, 1.18.1 and
1.19.0 make 1. The five joins B adds are not affected: 1.15.0 had made none of them.

## Limits

- The joins of the shared cases have no truth. How right those of the newly connected cuts are rests on the
  thinned curated stack and on the 60 joins judged by eye. Their pictures were placed by the same run's other joins
  nearby, which could favour a group of joins that are wrong together.
- The other joins of the FemalePN truth were judged on the first pictures only.
- On synthetic stacks of evenly spread, vertical microtubules about half of the ends join whatever the
  placement: any partner is as good as the next. The 10 % and the 30 % say nothing there. 1.18.1 has the same
  limit.
- The wrong placements tried are grossly wrong. One a few end spacings off can pass 10 %; C and D come
  first for that.
