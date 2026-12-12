# EXP-017 — Track clean-up and the crossing guard (shipped in 1.13.0)

- **Date:** 2026-12-13
- **Status:** done. Shipped in pandorica 1.13.0. `--refine-tracks` (on by default) cleans the
  section graphs before the joins and the stitched graph after them; a crossing guard, always on,
  corrects joins that make an X with a parallel neighbour before the final warp. The curated score
  does not change on either path; the joins Robert's review found missing are partly made.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images at full resolution and graphs only; Robert's seam reviews of FemalePN
  (49 pairs) and MaleMeiosis (43 pairs) of the 1.12.0 output, and his labels of 51 crossing cases.
- **Code:** `main` at `ce25c4a` with the 1.13.0 changes, run from a frozen copy of the code
  (`scratch-workspace/refine-1.13.0/final_code`). Design:
  `docs/superpowers/specs/2026-12-12-refine-tracks-design.md`. Machine: Apple M1 Pro, 10 cores,
  32 GB; output on an external USB drive. Scripts (local, not in git):
  `scratch-workspace/refine-1.13.0/` (`run_set.sh`, `marks_eval.py`, `antigoal_final.py`,
  `gap_features.py`, `guard_check.py`, `rules_on_labels.py`) and
  `scratch-workspace/speed/compare_runs.py`.

## Question

Robert's review of the 1.12.0 output found tracing breaks inside a section, microtubules that skip
one section, exact copies, short bits and pieces lying on another, and joins that cross a parallel
neighbour at the cut. Does a clean-up before and after the joins fix these without losing a join of
1.12.0 that is right, and without removing a piece the curated truth joins? And can the jerk
smoothing run before the matcher, or must it run only at the end?

## Setup

- **The rules** come from Robert's labels: 26 join-step crossings in the first round, 25 more
  cases in the second (overlaps 1, 8, 19, 22; too short 2, 3, 6, 9; the rest correct), and the
  marked pairs of his seam reviews. The X rule and the overlap rule agree with every label
  (`rules_on_labels.py`).
- **Smoothing before the matcher or not:** the four stacks with images at half resolution, once
  with jerk smoothing at the start (`SMOOTH_AT_START = True`) and once with all smoothing at the
  end; and the same without images at full resolution.
- **Against 1.12.0:** the four stacks with images at full resolution (`<stack>/output_1.13.0`
  against `<stack>/output_1.12.0`) and without images (graph-only folders), with the default
  settings. The curated stack is scored against `truth_reviewed_2026-12-05.json`; FemalePN and
  MaleMeiosis are compared with Robert's marks (`marks_eval.py`: a new join is *confirmed* when
  both its ends are marked to connect to each other, *against* when an end is marked as a real
  end).
- **Off means off:** `--no-refine-tracks` without images against 1.12.0, record value by value
  and graph data (`compare_runs.py`).
- **Anti-goal:** every piece the clean-up removes and every end a clean-up join uses, checked
  against the curated truth's joins and the pieces the curator deleted (`antigoal_final.py`).
- **Guard alone:** the cut stage re-run with the 1.12.0 poses on all 22 cuts of the four stacks
  (`guard_check.py`).

## Result

**Smoothing before the matcher does no harm.** At half resolution the two arms make the same
joins on the curated stack (1,343), FemalePN (161) and MaleMeiosis (1,051); on Monopoles 10,552
against 10,553, one join apart. The curated score is the same in both arms (1,207 correct, 0
wrong partners). Without images, the same on three stacks and one join each way on Monopoles.
Jerk smoothing stays at the start; the threshold, set from each stack's own jerks, is at its
30 Å floor on all four.

**The curated score does not change.**

| Path | Version | Predicted | Correct | Wrong partner | Ignored piece | No evidence | Missed | F1 |
|---|---|---|---|---|---|---|---|---|
| Images | 1.12.0 | 1,341 | 1,207 | 0 | 129 | 5 | 19 | 0.940 |
| Images | 1.13.0 | 1,341 | 1,207 | 0 | 129 | 5 | 19 | 0.940 |
| Graphs only | 1.12.0 | 1,340 | 1,207 | 0 | 129 | 4 | 19 | 0.941 |
| Graphs only | 1.13.0 | 1,340 | 1,207 | 0 | 129 | 4 | 19 | 0.941 |

**Joins between neighbouring sections, against 1.12.0 (with images).**

| Stack | 1.12.0 | 1.13.0 | Lost | New | Why |
|---|---|---|---|---|---|
| Curated | 1,343 | 1,343 | 0 | 0 | |
| FemalePN | 162 | 161 | 1 | 0 | the guard refuses 67 → 85 at sec12→sec13, the crossing Robert reported |
| MaleMeiosis | 1,053 | 1,051 | 4 | 2 | 2 move from the removed copy (3, 354) to the piece it lay on (3, 541); 2 joined two-point pieces of 57 and 87 Å, removed at the start |
| Monopoles | 10,553 | 10,552 | 4 | 3 | the guard at sec12→sec13 (1 swap, 1 handed to the free tip: 3 lost, 3 new); 1 lost after the start clean-up |

Without images: curated 1,342 = 1,342; FemalePN 129 = 129; MaleMeiosis 1,052 → 1,050 (the same
4 lost and 2 new); Monopoles 10,322 = 10,322 (the guard's 3 and 3, and one more each way).

**What the clean-up did (with images).**

| Stack | Start: copies / short / on another / smoothed points | End: break joins / gap joins / short chains / smoothed points | Guard |
|---|---|---|---|
| Curated | 0 / 1 / 0 / 315 | 8 / 1 / 9 / 3,779 | none |
| FemalePN | 0 / 0 / 0 / 66 | 2 / 8 / 0 / 445 | 1 refused |
| MaleMeiosis | 2 / 3 / 1 / 171 | 10 / 1 / 7 / 3,570 | none |
| Monopoles | 0 / 0 / 2 / 4,131 | 26 / 14 / 1 / 37,449 | 1 swapped, 1 handed over |

No break join is made at the start on any of the four stacks: it takes only ends more than
1,000 Å from both faces of their section, and the traced sections are 1,600–3,200 Å deep, so almost
every break lies near a face and is joined at the end. No chain was removed for lying on another at
the end, and no join between sections was lost with a removed chain.

**Against Robert's marks (with images).** His marked pairs joined: FemalePN 0 → 7 of 49,
MaleMeiosis 0 → 8 of 43.

| Stack | New joins | Confirmed | Against | Disputed | Other |
|---|---|---|---|---|---|
| FemalePN | 10 | 7 (gap 6, break 1) | 3 (gap 2, break 1) | | |
| MaleMeiosis | 13 | 7 (break 7) | 3 (break 2, gap 1) | 1 ((0, 134) + (0, 216): one end marked to connect, the other a real end) | 2 moved to the twin piece, see above |

The six joins against a mark: FemalePN (0, 9) + (2, 72), (2, 55) + (4, 31) across a missing
section and (0, 94) + (0, 103) inside section 0; MaleMeiosis (0, 221) + (2, 383) across a missing
section, (3, 466) + (3, 565) and (4, 105) + (4, 545) inside a section. Their two points carry
`RefineJoin` in the graph. Without images MaleMeiosis goes 2 → 10 of 43; FemalePN stays at 3 of 49,
because the graph-only frame there is too poor for gap joins (Robert's pairs lie 1,000–6,000 Å
sideways and 24–138° apart in it).

**The gap-join check was tightened after the first full runs.** As first built, a gap join was
refused when the skipped section had rows within 150 Å of half the step. On the first runs the
confirmed gap joins passed 658 Å or more from anything traced in the skipped section; two
against a mark passed 165 and 205 Å from it, and a curated one, (2, 250) → (4, 356), passed
164 Å from the 247 Å stub (3, 634) that the truth joins to (2, 250). A row within 300 Å
(`gap_clear_A`) now refuses the join: there the section is not missing, the joins at its cuts
were. That removes those two and two unjudged curated gap joins (42 and 284 Å) and keeps all six
confirmed ones. On Monopoles 10 of its 14 gap joins pass 300–500 Å from something in the skipped
section; they are not judged.

**Anti-goal (curated).** With images, the clean-up removes 10 pieces (1 at the start, 9 short
chains); the truth joins none of them, and the curator deleted 5. No end a clean-up join uses is
joined by the truth. Each of the 8 break joins attaches a piece the curator deleted; the curated
score cannot see that, and Robert's own marks confirm 8 of the 12 break joins on FemalePN and
MaleMeiosis. Without images, 11 pieces are removed, and one of them, the 247 Å stub (3, 634), is
one the truth joins: the stitcher misses that join, in 1.12.0 too, so the stub is a chain of its
own under 250 Å. It is kept in `stitched_spatialGraph_removed.am`.

**Off means off.** With `--no-refine-tracks` and no images, the record and the graph data are
identical to 1.12.0 on the curated stack, FemalePN and MaleMeiosis. On Monopoles they differ only
where the guard acts (sec12→sec13), because the guard is always on.

**The guard alone** (1.12.0 poses, all 22 cuts): it acts on 2 cuts. FemalePN sec12→sec13 refuses
67 → 85 (the swap would itself be an X); Monopoles sec12→sec13 swaps 1067 → 375 and 548 → 1304 to
1067 → 1304 and 548 → 375 and hands 1349 → 1448 to 1048 → 1448. On the synthetic stacks of the
tests, whose tracks lie about 10 Å apart, it acts about 200 times and the tests still pass; one
test takes 11.3 s in place of 1.8.

**Run time.** The clean-up takes 0.1–3.1 s (Monopoles the most); the guard runs inside the
decision. Full runs with images: curated 59 s, MaleMeiosis 64 s, FemalePN 212 s, Monopoles 557 s.
The export (41, 47, 160 and 300 s) takes what it took in EXP-016 (41, 49, 164 and 310 s). Without
images Monopoles takes 114 s, against 108 s with the clean-up off.

## Decisions

- Jerk smoothing runs before the matcher; seam smoothing at the end.
- Break joins run at the start only far from the faces (more than 1,000 Å from both), so a break
  join never takes an end the matcher would join across a cut; the rest run at the end on free
  chain ends. This came from the first graph-only runs: at the start, near a face, two break joins
  on MaleMeiosis took ends that 1.12.0 had joined across a cut.
- The guard tests tracks within 150 Å of a join's step (in the decision's frame the warp pulls
  joined tips together: Robert's FemalePN case passes at 127 Å there) and calls two tracks side
  by side up to 900 Å (the FemalePN case measures 802 Å in that frame; labelled crossings at most
  755 Å, the nearest labelled non-crossing 924 Å). A swap is kept when the new pair is not an X.
- A gap join needs 300 Å of clear space in the skipped section (above).

## Open

- Six new joins against Robert's marks (listed above), and the MaleMeiosis pair where his two
  marks differ.
- The curated break joins all attach pieces the curator deleted: are those pieces junk, or
  fragments the curator removed in place of joining?
- Monopoles' gap joins are not judged.
- Gap joins without images need a better graph-only frame.
