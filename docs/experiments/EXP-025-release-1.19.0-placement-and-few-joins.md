# EXP-025 — 1.19.0: placements found again, cuts with few joins, a second truth

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-23 to 2026-12-24
- **Status:** done. A to E ship in 1.19.0 (B and C at the maintainer's decision), G is left out. The
  second truth was corrected twice after the release, on 2026-12-24 (see *The second truth,
  corrected*); the numbers here are the corrected ones, with the first ones where they led to a
  decision.
- **Data kind:** real. The test stacks and the shared cases, as in EXP-022, plus one new truth: a
  second checked stack, all its joins judged by the maintainer.
- **Code:** branch `release/1.19.0` from `main` at `76f654a` (1.18.1) and the working tree after it;
  every check ran on a frozen copy. Machine: Apple M1 Pro, 10 cores, 32 GB; data on a spinning
  disk. Scripts (local, not in git): `scratch-workspace/quickcheck/` (the check),
  `scratch-workspace/release-1.19.0/` and `scratch-workspace/v2-phase0/`.
- **Design:** `docs/superpowers/specs/2026-12-23-1.19.0-phase0-fixes-design.md`.

## Question

Research for a possible 2.0.0 found faults in 1.18.1 that need no new method: rotations turned by half a turn
without images, real ends taken for duplicates, a check that misses a wrong stretch, placements a little
off, and cuts placed right but left out by the 30 % rule. Does each fix hold up alone?

## Setup

- **The full check** is that of EXP-022 (the test stacks stitched, the shared cases replayed, each
  cut compared with the state before), with three new measures: joins gained and lost per cut, cuts
  newly connected or no longer connected, and the joins of the second checked stack against the new
  truth.
- **The second truth.** An earlier review had covered every end near a cut that was not joined. For
  this one the maintainer judged, blind to the version, the joins that 1.12.0, 1.15.0, 1.18.1 or a
  research prototype makes and that no review had covered: about 92% were right, the rest wrong.
  Together with the earlier review this was the first form of the truth; after the corrections it
  was a little larger.
- **Blind placements.** For cuts that were in doubt he chose among three placements shown without
  names. He never chose that of 1.18.1.

## Result

| Change | Compared with | Verdict | What changed |
|---|---|---|---|
| A. The continuity step confirms a rotation, never turns it | 1.18.1 | identical | Acts only without images: every cut with a known rotation is right now, about 80% were before |
| B. Duplicate radius at most 250 Å | A | mixed | Second checked stack: 91% → 94% of the truth's joins right, one wrong before and after. Shared cases: a few more joins gained than lost |
| C. Stretch check against the image's own pose, before the rescue | A | mixed | One more cut connected (its faces agree clearly better). At another cut a few more joins, but a lower agreement of the faces |
| D. Placement refitted from its own joins | C | better | More cuts connected or with more joins, and the faces agree better at each |
| E. Cuts with 10 to 30 % of the ends joined | D | better | Several more cuts connected; the faces agree better on most of them |

The other test stacks are byte-identical under A to E, the second checked stack under all but B.

- **C's loss at one cut** is not in the joins or the warp (faces with the warp alone barely change).
  Both versions repair a wrong stretch there, 1.18.1 with the rescue, C with the image's own pose.
  The image fill then narrowly misses its bar, and with it a little agreement.
- **B's "worse" marks** are a larger tip gap on the cut of the second checked stack where some of
  the added right joins lie, and joined pairs pulled further apart on two other cuts whose joins
  changed.

### The 30 % rule

- Many deliberately wrong placements of real cuts, scored: 99 % join under 4.3 % of the ends, none
  more than 9.5 %, none with 12 joins more than 9.1 %.
- Runs of faces that do not belong together (the upper one mirrored) through the whole stitch,
  rescue and refit included, with an image pose and without: none connected. One reached 10.3 % of
  the ends joined, with only a small part of its joins sure.
- Runs of a section on the one after next: a few connected, all at the true place (a few end
  spacings off, turned by at most 5°).
- Joins right at a right placement, on the checked stack with its partners thinned out: 74 % at 10
  to 20 % joined, 85 % at 20 to 30 %, 97 % above; with odds of 9 to 1 or better 84 % and 93 %.
- At least half of the joins were sure on every right placement under 30 % that was tried. A few
  cuts whose joins were mostly unsure stay unconnected.

### A sample of joins, judged by eye

The maintainer judged a sample of joins of the shared cases on 2026-12-24, shuffled and without
being told where each came from: joins of the newly connected cuts (the same number from each, all
of them for the smallest) and the joins that B adds or takes away.

| Joins | Result |
|---|---|
| Cuts with few ends joined (E) | 90 % of those he could judge right; a tenth of the sample unclear |
| Cuts that C and D change | nearly all right |
| Added by B | about as many wrong as right |
| Taken away by B | as many wrong as right |

- **E passes the bar set before the build** (about 85 %): 90 % of the joins he could judge were
  right. Counting the unclear ones as wrong it is 82 %. The wrong ones are on two cuts only.
- **B on the shared cases is close to even.** A few more right joins and a few more wrong ones, but
  in two places he called both the join B takes away and the ones that replace it right, and they
  share an end, so they cannot all be. Without those two places B adds more wrong joins than right
  ones, and takes away more wrong ones than right ones.
- Of the joins he judged, G takes away more right ones than wrong ones, and adds one wrong one.
  Joins that only G makes were not on the page.
- For a few joins he answered "cannot tell" or asked for a wider view, to see whether the
  microtubules and the tissue around the join line up. Most pictures of the joins on the newly
  connected cuts were blurred: the shared cases hold no full-resolution image there.

### The final state

A to E together, with the fixes of the code review, against the same without B: mixed, with exactly
what B did alone. The second checked stack goes from 91 % to 94 % of its joins right with one wrong
before and after; a few cuts of the shared cases gain more joins than they lose, and their faces
agree better more often than worse, by little. No other cut changes. The run takes as long as
without B; the slower run seen when B was checked alone did not come back. The maintainer kept B on
2026-12-24, and this state is the new baseline.

Against 1.18.1: several more cuts connected, no cut lost; the second checked stack about 3 points
more of its truth right; the other test stacks byte-identical.

### The neighbourhood of the join decision (G)

Measured on the first form of the second truth, the choice of the neighbourhood per cut (1.17.0)
seemed to cost joins. The corrected truth says the opposite. One decision per cut under 1.18.1's
placements:

| Share of the truth's joins right (wrong joins) | Second stack, first truth | Second stack, corrected | Checked stack |
|---|---|---|---|
| Chosen per cut (1.17.0 to 1.18.1) | 89 % (twice as many wrong as fixed) | 91 % (a quarter as many wrong as fixed) | 97.8 % |
| Chosen per cut, with B | 92 % | 94 % | 97.8 % |
| Fixed: 2,000 Å, shrink 2 | 90 % | 88 % | 98.0 % |
| Fixed, with B | 92 % | 90 % | 98.0 % |

The fixed neighbourhood scores the same on both truths, but with other joins: some that counted as
wrong are right, and as many that counted as right are wrong. The same holds for 1.12.0.

One wrong join on the checked stack links two ends its truth says nothing about, at even odds.

In whole runs, on top of E: mixed. The checked stack gains a few right joins; the second stack
falls from 91 % to 88 % (on the first truth it rose from 89 % to 90 %). On the shared cases the
faces agree less at about three times as many cuts as they agree better (changes over 0.005; mean
−0.0021, standard error 0.0010), and about 1 % of the joins are lost, a quarter of them on one cut
that falls under 30 %.

The two differ on one cut of the second stack. There the choice per cut takes one shift for the
whole face (a very wide neighbourhood), and the fixed 2,000 Å is in effect no neighbourhood. The
maintainer left G out on 2026-12-24, before the correction. The choice per cut stays.

### The second truth, corrected

The search for the cause of some "wrong joins" that 1.12.0 did not make, all at one cut, found
them right and the truth wrong.

- **The pictures were not neutral.** The review of the joins used pictures cut from the volume
  1.15.0 had stitched, and its warp makes 1.15.0's own joins meet. Of the joins 1.15.0 had made
  nearly all were judged right, of the others most were judged wrong.
- **The disputed joins.** A few joins at two spots, where each microtubule takes its neighbour's
  partner. Apart from them, 1.12.0, 1.15.0 and 1.19.0 make the same wrong joins on this stack.
- **At the seam.** Each piece was extended along its own direction to the face and the upper face
  placed by a smooth warp from the undisputed joins (none within 3,000 Å). The current joins at the
  two spots miss their neighbours' prediction no more than undisputed joins do; the joins the
  truth had miss it by more than any undisputed join.
- **In the image.** With the microtubules masked, the faces correlate better at the current joins'
  shift at both spots, in all three window sizes. The method finds the shift of about 90 % of the
  undisputed joins to within 300 Å.
- **By eye.** The maintainer judged a few joins again on pictures from the raw sections. At the
  first spot he found the current joins right and the two old ones wrong: neighbouring microtubules
  run side by side from one section to the next, and only these joins keep their order. At the
  second he called both current joins and the old one right; the old one shares an end with each of
  them, so it was taken out. A join every version makes, first judged wrong, he now found right.
- **The last joins.** Every version makes the joins still called wrong, and they had been judged on
  the first pictures only. The maintainer judged them again later the same day, on pictures from the
  raw sections, in random order among places of another stack. Most are right. One is wrong again:
  its two pieces lean opposite ways.

The truth now holds a few more joins and a few fewer ends that end for real. 1.12.0 and 1.15.0 make
a few wrong joins on it, 1.18.1 and 1.19.0 make one. The joins B adds are not affected: 1.15.0 had
made none of them.

## Limits

- The joins of the shared cases have no truth. How right those of the newly connected cuts are rests
  on the thinned checked stack and on the joins judged by eye. Their pictures were placed by the
  same run's other joins nearby, which could favour a group of joins that are wrong together.
- The other joins of the second truth were judged on the first pictures only.
- On synthetic stacks of evenly spread, vertical microtubules about half of the ends join whatever the
  placement: any partner is as good as the next. The 10 % and the 30 % say nothing there. 1.18.1 has the same
  limit.
- The wrong placements tried are grossly wrong. One a few end spacings off can pass 10 %; C and D come
  first for that.
