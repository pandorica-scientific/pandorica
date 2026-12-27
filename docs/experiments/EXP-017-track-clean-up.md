# EXP-017 — Track clean-up and the crossing guard (shipped in 1.13.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-13
- **Status:** done. Shipped in pandorica 1.13.0. `--refine-tracks` (on by default) cleans the
  section graphs before the joins and the stitched graph after them; a crossing guard, always on,
  corrects joins that make an X with a parallel neighbour before the final warp. The checked score
  does not change on either path; the joins that the maintainer's review found missing are partly
  made.
- **Data kind:** real: test stacks, one of them checked, with images at full resolution and
  graphs only; the maintainer's seam reviews of two stacks' 1.12.0 output, and his labels of
  crossing cases.
- **Code:** `main` at `ce25c4a` with the 1.13.0 changes, run from a frozen copy of the code.
  Design: `docs/superpowers/specs/2026-12-12-refine-tracks-design.md`. Machine: Apple M1 Pro,
  10 cores, 32 GB. The scripts are local and not in git.

## Question

The maintainer's review of the 1.12.0 output found tracing breaks inside a section, microtubules
that skip one section, exact copies, short bits and pieces lying on another, and joins that cross a
parallel neighbour at the cut. Does a clean-up before and after the joins fix these without losing
a join of 1.12.0 that is right, and without removing a piece the checked truth joins? And can the
jerk smoothing run before the matcher, or must it run only at the end?

## Setup

- **The rules** come from the maintainer's labels: crossings at the join step in a first round,
  more cases in a second (overlaps, pieces that are too short, the rest correct), and the marked
  pairs of his seam reviews. The X rule and the overlap rule agree with every label
  (`rules_on_labels.py`).
- **Smoothing before the matcher or not:** the test stacks with images at half resolution, once
  with jerk smoothing at the start (`SMOOTH_AT_START = True`) and once with all smoothing at the
  end; and the same without images at full resolution.
- **Against 1.12.0:** the test stacks with images at full resolution and without images
  (graph-only folders), with the default settings. The checked stack is scored against its truth;
  the two reviewed stacks are compared with the maintainer's marks (`marks_eval.py`: a new join is
  *confirmed* when both its ends are marked to connect to each other, *against* when an end is
  marked as a real end).
- **Off means off:** `--no-refine-tracks` without images against 1.12.0, record value by value
  and graph data (`compare_runs.py`).
- **Anti-goal:** every piece the clean-up removes and every end a clean-up join uses, checked
  against the checked truth's joins and the pieces the curator deleted (`antigoal_final.py`).
- **Guard alone:** the cut stage re-run with the 1.12.0 poses on all cuts of the test stacks
  (`guard_check.py`).

## Result

**Smoothing before the matcher does no harm.** At half resolution the two arms make the same joins
on all stacks but the largest, where they differ by one join. The checked score is the same in both
arms. Without images, the same, with one join each way on the largest. Jerk smoothing stays at the
start; the threshold, set from each stack's own jerks, sits at its 30 Å floor on every stack.

**The checked score does not change.** With images F1 is 0.940 and graphs only 0.941, in 1.12.0 and
in 1.13.0 alike; every count (predicted, correct, none with a wrong partner, ignored pieces, no
evidence, missed) is the same.

**Joins between neighbouring sections, against 1.12.0 (with images).** The checked stack loses and
gains no join. On the other stacks the difference is a handful of joins at most: the guard refuses
or swaps a join at the crossing the maintainer reported and at one crossing on the largest stack;
on one stack two joins move from a removed exact copy to the piece it lay on; and two joins of
two-point pieces, removed at the start, are lost. Without images the same, with one more join each
way on the largest stack.

**What the clean-up did (with images).** Per stack the clean-up removed none to a few copies, short
pieces and pieces on another, smoothed hundreds to tens of thousands of points, and at the end made
a few to a few dozen break joins and gap joins and a few short chains. The guard acted on a stack
only where it refuses or swaps a crossing: on two stacks, once or twice each.

No break join is made at the start on any of the test stacks: it takes only ends more than 1,000 Å
from both faces of their section, and the traced sections are so shallow that almost every break
lies near a face and is joined at the end. No chain was removed for lying on another at the end,
and no join between sections was lost with a removed chain.

**Against the maintainer's marks (with images).** Of his marked pairs, none was joined in 1.12.0;
about a seventh on one reviewed stack and about a fifth on the other are joined now. Of the new
clean-up joins that his marks speak to, more than half are confirmed (break joins and gap joins) and
about a quarter go against a mark; one is disputed (one end marked to connect, the other a real
end), and two are the moves to a twin piece described above. The joins against a mark lie partly
across a section the graph skips and partly inside one section. Their two points carry `RefineJoin`
in the graph. Without images the first reviewed stack improves further, while the second stays where
it was, because its graph-only frame is too poor for gap joins: the maintainer's pairs lie far
sideways and many degrees apart in it.

**The gap-join check was tightened after the first full runs.** As first built, a gap join was
refused when the skipped section had rows within 150 Å of half the step. On the first runs the
confirmed gap joins passed far from anything traced in the skipped section; two joins against a
mark, and one checked join that passes a short stub the truth joins to the same end, passed close to
it. A row within 300 Å (`gap_clear_A`) now refuses the join: there the section is not
missing, the joins at its cuts were. That removes those two and two unjudged checked gap joins, and
keeps all the confirmed ones. On the largest stack most gap joins pass close to something in
the skipped section; they are not judged.

**Anti-goal (checked stack).** With images, the clean-up removes some pieces (one at the start, the
rest short chains); the truth joins none of them, and the curator deleted about half. No end a
clean-up join uses is joined by the truth. Each break join attaches a piece the curator deleted; the
checked score cannot see that, and the maintainer's own marks confirm about two thirds of the break
joins on the two reviewed stacks. Without images, one removed piece, a short stub under 250 Å, is
one the truth joins: the stitcher misses that join, in 1.12.0 too, so the stub is a chain of its own
under 250 Å. It is kept in `stitched_spatialGraph_removed.am`.

**Off means off.** With `--no-refine-tracks` and no images, the record and the graph data are
identical to 1.12.0 on the checked stack and on the other stacks without a crossing to guard. On
the largest stack they differ only where the guard acts, because the guard is always on.

**The guard alone** (1.12.0 poses, all cuts): it acts on two cuts only. On one it refuses a join
whose swap would itself be an X; on the other it swaps two joins and hands one end to a free tip. On
the synthetic stacks of the tests, whose tracks lie about 10 Å apart, it acts about 200 times and
the tests still pass; one test takes 11.3 s in place of 1.8.

**Run time.** The clean-up takes a few seconds at most; the guard runs inside the decision. The
export takes what it took in EXP-016. Without images the largest stack takes about 6% longer than
with the clean-up off.

## Decisions

- Jerk smoothing runs before the matcher; seam smoothing at the end.
- Break joins run at the start only far from the faces (more than 1,000 Å from both), so a break
  join never takes an end the matcher would join across a cut; the rest run at the end on free
  chain ends. This came from the first graph-only runs: at the start, near a face, two break joins
  on one stack took ends that 1.12.0 had joined across a cut.
- The guard tests tracks within 150 Å of a join's step (in the decision's frame the warp pulls
  joined tips together, so a reported crossing passes at a smaller distance there) and calls two
  tracks side by side up to 900 Å. Chosen from the labelled cases: all labelled crossings lie
  closer than 900 Å and the nearest labelled non-crossing farther. A swap is kept when the new pair
  is not an X.
- A gap join needs 300 Å of clear space in the skipped section (above).

## Open

- The new joins that go against the maintainer's marks, and the pair where his two marks
  differ.
- The checked break joins all attach pieces the curator deleted: are those pieces junk, or
  fragments the curator removed in place of joining?
- The largest stack's gap joins are not judged.
- Gap joins without images need a better graph-only frame.
