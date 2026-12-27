# Whole-stack join decision — design

- **Date:** 2026-12-07
- Edited on 2026-12-27: figures and details of the data are not published; the design is
  unchanged.
- **Release:** 1.9.0, item 3 of the roadmap ("loop-closure / multi-gap MT constraints"), reframed
  by Robert as a join-decision change.
- **Branch:** `release/1.9.0` (item 4, lazy input slabs, is committed there as `cd55004`).
- **Recon:** `scratch-workspace/item3/NOTES.md`, scripts and captured data in
  `scratch-workspace/item3/`.

## Intent

In dense regions, and where bundles of microtubules run close together, joining an end to a
neighbour's partner is an easy mistake. Robert wants the join decision to use two kinds of evidence
it does not use today:

1. **The path over several sections.** A microtubule continues through more than one gap. Its
   course over two or more sections says more about where it goes next than the last 100 nm of
   one tip.
2. **Neighbouring connections.** A join that makes it look as if neighbouring microtubules moved
   differently across the gap, or that breaks up a bundle, is suspect. Robert used this cue
   himself in an earlier review: joins that would deform neighbours are wrong.

Robert has no concrete example of a mix-up in pandorica's output. The measure of success is
therefore a comparison: stitch before and after, and let Robert judge every join that changed on a
shareable review page, without knowing which version made which choice.

## Current behaviour

Per interface (top face of section `k` against bottom face of section `k + 1`), in
`pandorica/stitch/pipeline/core.py`:

- `face_endpoints` takes each microtubule tip within 100 nm of the face, with a direction measured
  along the path over 100 nm, skipping the last 15 nm.
- Stage 1 searches a warp (`_find_joins`). Stage 2 (`_decide_in_frame`) calls `decide_joins`
  twice: it decides, fits a guarded warp on its own pairs, and decides again in that frame.
- `decide_joins` (`matching/matcher.py`) fits a two-component mixture (same microtubule against
  unrelated) on that interface alone. It gives a log likelihood ratio `LR(a, b)` for every
  candidate pair. The terms are:
  - the in-plane offset, measured after removing the shift shared by the neighbours (a Gaussian
    neighbourhood 2,000 Å wide);
  - a spread that grows with the tips' depth from the face;
  - extra slack along the microtubule's direction;
  - the 3D angle between the two tip directions (capped at 60°);
  - a prior on continuing, by face distance;
  - the background density of candidates.

  It then picks one-to-one pairs that maximise the summed positive `LR`. An end with no good
  partner stays unjoined.
- Afterwards the export warp is refitted from the joins in the coarse frame. QC runs, and
  `_cut_vertical_jog` removes near-vertical pairs with a large sideways jog.
- The image path runs this in `register_warps_to_coarse`; the graph-only path runs it in
  `register_section_stack`.
  - In the graph-only path, the pose solve (`global_pose_refine`) and the warp come from the
    search matcher's pairs. The decided joins feed only the joins written out, QC and the
    vertical-jog cut.
  - The image path refits the export warp from the decided joins.
- `stitch_sections` (`pipeline/stitcher.py`) re-runs single interfaces after the rotation rescue
  and the scale gate.

Measured on the checked stack (reviewed truth):
- About 90% of the decided joins are correct and one has the wrong partner.
- Swaps between two decided joins are never close calls.
- A few percent of the joins are close calls (margin under 2 in log units). In all of them the
  runner-up is an end that was left unjoined, well apart from the chosen partner.

## Goals

- **One score for the whole stack**, maximised exactly. The score is the sum over chosen joins of
  three things:
  - today's `LR`;
  - a **path term** for every two chosen joins that run through the same piece, at consecutive
    gaps;
  - a **neighbour term** for every two chosen joins at one gap whose ends are close on both faces.
- **The new terms are fitted, not set by hand.** Each is a log likelihood ratio (same microtubule
  against unrelated) fitted from the stack's own candidates, so it is on the same scale as today's
  `LR` and the terms can be added. The hand-set weight of the shape-context term in EXP-004 had
  its best value next to one that hurt; that is the failure to avoid.
- **The new terms see only what today's score does not.** They must not count the same evidence
  twice (see *Neighbour term* below). Today's per-candidate score is used unchanged.
- **Each new term has its own switch** (path, neighbour), so that ablation runs can tell their
  effects apart.
- **Both paths** get it: image and graph-only.
- **No option: one decision.** If the comparison shows the whole-stack decision is as good as
  today's or better, it replaces today's final choice of joins and becomes the only way (Robert,
  2026-12-07). The old choice stays only as an internal building block (see *Where it runs*).
- **The comparison and the review page.** Stitch before and after on the checked stack (scored
  against the reviewed truth) and on other test stacks. Put every changed join on a blind,
  shareable review page.

## Non-goals

- Changing the alignment: the image coarse pose, the stage 1 warp search, and the frames stage 2
  decides in.
- Hard angle or "kink" rules. On the checked stack most of the correct joins bend more than 30° at
  the joint itself, and some more than 60°. The true gap is wider than the tips suggest, and tips
  bend at the very end. Robert asked about this; it is answered in the recon notes. Smoothness
  enters only as the fitted path term.
- A term for bundle persistence across sections (four or more joins at once). The path and
  neighbour terms together cover part of it. Revisit only if the review shows bundle mix-ups that
  survive.
- Compiled code. Python with NumPy and SciPy's built-in solver is enough: measured below.

## Anti-goals (a failure even if it runs)

- A weight or threshold that has to be retuned per dataset.
- A run that can hang. The solver has a time limit and reports how far its answer could be from
  the best.
- With both new terms switched off (internal switch), any change to today's output. It must stay
  byte-identical to `cd55004`.
- Changed joins that Robert judges worse more often than better. If that happens, the change does
  not ship, and the result is written up as an experiment either way.

**Ship rule:** the whole-stack decision ships if the checked-stack F1 is at least 0.937 and Robert's
review finds it right at least as often as today's decision.

## Approaches

| | What | Trade-off |
|---|---|---|
| **A** | Decide every interface as today, link joins into paths, then re-decide each interface using the neighbouring interfaces' joins as fixed context; repeat until stable. | Little new machinery. But a mistake at one gap feeds wrong context into the next, and neighbour terms at one gap couple joins at that gap, so a per-gap pass cannot pick them exactly. |
| **B (chosen)** | One integer program over all interfaces: today's `LR` per candidate, plus the path and neighbour terms on pairs of candidates, solved exactly. | The proven best answer for the score, with no first pass, and neighbours handled jointly. Needs an exact solver; measured to be fast enough. |
| **C** | Keep today's joins; use path and neighbours only to break close calls. | Smallest change, but it needs a threshold and cannot fix a confident mistake. |

Robert picked B after asking what it gives beyond A. A hybrid was considered (B's score, solved one
interface at a time). It was dropped once it was clear that per-gap passes cannot handle the
neighbour terms exactly.

**Feasibility, measured** with SciPy 1.18.1 `optimize.milp` (HiGHS). The pair terms were stand-ins;
the per-candidate scores are today's real `LR`. Candidates are the pairs with `LR > −3`.

- On the checked stack with the pair terms off, the exact solve takes a fraction of a second and
  gives **the same joins as today**. With the stand-in pair terms it still takes well under a
  second.
- Larger stacks were built from the checked stack: six overlaid copies with several gaps, and a
  100-section stack with chains through all 99 gaps. Their candidates and pair terms were tens of
  times as many, and the solve took from tens of seconds to about a minute and a half.

A real stack can be much larger than the checked one, so a solve of about a minute or two is
expected for the largest.

## Design

### Where it runs

The per-interface work stays as it is up to the final frame of stage 2: `_decide_in_frame`'s last
round. Instead of keeping that round's one-to-one choice, each interface hands on its inputs: the
deduplicated ends in the final frame, the `LR` matrix, `rho`, and the fitted along/sideways ratio.
`InterfaceResult` gains these fields; they are not written to the record.

Once all interfaces are done, including the rotation rescue and scale-gate re-runs in
`stitch_sections`, `decide_stack_joins` chooses the joins for the whole stack. It is one step at
the end of `stitch_sections`, the same for both paths. Each changed interface then does the tail
it does today:
- **image path:** refit the export warp from the new joins, then QC and `_cut_vertical_jog`;
- **graph-only path:** QC and `_cut_vertical_jog` only. Poses and warp stay as they are, since
  they come from the search pairs.

The rescue and scale gate's internal re-runs keep using the per-interface decision.

**What stays of today's decision, and why.** None of it is a user option.
- **Inside the alignment:** stage 2's first decision (to fit its warp), and the rescue and scale
  gate's single-gap re-runs.
- **An internal switch for the two new terms:** `decide_stack_joins(..., terms=("path",
  "neighbour"))`. With both off, the result must equal today's joins; that is the plumbing test.
  The same switch runs the single-term ablations.
- **A fallback if the solver raises:** log a loud warning and keep each gap's own choice. A
  failure would be a bug, so it must be visible, but it must not lose a long stitch.

### Candidates

Every pair with today's `LR > −3` is a candidate. That is wider than today's `LR > 0`, so the path
and neighbour terms can rescue a weakly scored true join. On the checked stack this gives about
one and a half times as many candidates as joins. Each end is joined at most once.

### Path term (two joins through one piece)

**Applies to:** a candidate join `q → p` at gap `k − 1` and a candidate join `p → r` at gap `k`,
where `p` is the same piece in section `k`. Together they say that `q`, `p` and `r` are one
microtubule.

**Measurement:** how smoothly that microtubule runs through `p`. Compare the direction of `q` at
its top face with the direction of `r` at its bottom face, after removing `p`'s own bend between
its bottom and top tips. Directions are compared in the absolute coarse frame, with each section's
coarse pose (rotation and L-matrix) applied. For a long piece this mostly repeats what the per-gap
angle terms already see. For a short piece, whose own direction is poorly defined, the long
baseline from `q` to `r` is new information. That is the case it is for.

**Fitting:** a two-component mixture over candidate triples in which both joins are plausible by
today's score (`LR > 0`). One component is "one microtubule"; the other is "two plausible joins
that are not one microtubule". Because the background is conditioned on plausibility, the term
measures only what the per-gap scores do not already see. It is fitted once per stack, from all
its triples. The family (for example a von Mises–Fisher or Student-t on the angle) is the
builder's call.

### Neighbour term (two joins at one gap)

**Applies to:** candidate joins `a → b` and `c → d` at the same gap, with `a` and `c` within the
neighbour radius on the reference face and `b` and `d` within it on the moving face. The radius is
1,000 Å by default; a fixed value is acceptable, and it is recorded in the log.

**Measurement:** the difference of their offsets, `|(Q_b − P_a) − (Q_d − P_c)|`. Neighbours that
moved together across the gap give a small difference. A join to a neighbour's partner gives about
one microtubule spacing.

**Fitting:** a two-component mixture per gap over candidate pairs of plausible joins, like the
path term.

**Counting once:**
- Today's score already removes the neighbours' shared shift (a smooth average over 2,000 Å) from
  each offset, and it stays unchanged. The pair term's background is "two plausible neighbouring
  joins that are not consistent with each other". So it measures what the shared shift does not
  see: whether these two particular joins agree.
- **Normalised by density:** each neighbour term's log ratio is divided by the larger of the two
  joins' numbers of neighbour terms. A join's neighbour evidence then adds up to about one
  observation however dense the region. Without this, a join in a bundle with 5–10 neighbours
  would collect 5–10 terms, and the term's real weight would depend on density.
- A join with no neighbour within the radius (common in sparse stacks) gets no neighbour term and
  keeps today's score.

**Watch item:** if a whole bundle is off by one microtubule, every join agrees with its
neighbours. Neither the shared shift nor this term can see that. Look for it in the review.

### Solver

`decide_stack_joins` builds one integer program:
- one variable per candidate, weighted by its score;
- one variable per pair term, weighted by the term's log ratio, standing in for the product of the
  two candidate variables;
- "at most one join per end" constraints.

A pair term with a positive weight needs only the two "at most" links. A negative weight also needs
the "both chosen" link. Each term's log ratio is clipped to ±10, so that no single badly fitted
term can dominate; that is a safety bound, not a tuned weight.

It is solved with `scipy.optimize.milp` (HiGHS). The time limit defaults to 600 s and is an
option. On the limit, the run takes the best answer found and logs the remaining gap. The empty
choice is always feasible, so a run never fails for lack of a solution.

With both new terms switched off, stack mode gives exactly today's joins: the per-candidate scores
are today's, and the one-to-one choice is the same.

### Output

- The record and the stitched graph carry the joins as today.
- The log gains, per stack:
  - candidates, pair terms, solve time and gap;
  - the fitted path and neighbour models;
  - joins added, removed and re-partnered against the per-interface choice, per gap.
- For each changed join, the run keeps its score breakdown (per-gap score, path, neighbour) in a
  file outside the review page. The breakdown would reveal which option is which, so Robert sees
  it only on the results page, after he has finished.

### Comparison and review page

**Runs:** before (a frozen copy of `release/1.9.0` at `cd55004`, run as for EXP-007) and after on
the checked stack (`--downscale 2`, scored with `pandorica score` against the reviewed truth) and
on other test stacks. On the checked stack, also two ablation runs (path term only,
neighbour term only), so that EXP-008 can tell their effects apart. Join decisions do not need
the export, so the comparison may run without writing volumes. The page uses each stack's input
volumes directly.

**A case** is one connected group of differing joins. Ends are linked when either decision
joins them, and a group counts as a case if its joins differ between the two runs, including a
join against no join. One re-partnering changes three or four ends, and the stack decision can
move several neighbouring joins together, so per-end cases would show the same choice several
times. Each option shows its whole set of joins for the group. If there are more than about 150
cases, take a stratified sample per stack and say so on the page.

**Each case shows:**
- the two options as **A** and **B** in random order, with the mapping kept out of the page;
- for each option, the joined microtubule drawn across the gap together with its neighbours'
  joins;
- a **depth slider** through a crop of both sections' tomograms around the joint, with the
  microtubules drawn on top. Robert asked for a depth slider in December, not static slices.

**Answers:** "A is right", "B is right", "both wrong", "can't tell", plus a note. The page must say
plainly that the joins are what is being judged. Answers are kept between visits and can be
exported. The page holds no mapping and no score breakdown, so it stays blind for anyone Robert
shares it with.

**Publishing:** a private web page that Robert can share. Image crops are stored as
files, within 64 MB in all.

**Analysis:** after Robert exports his answers, unblind them from the mapping kept outside the
page. Publish a results page that shows, for each case, which option was which, his answer and
the score breakdown. Count, per stack, how often the stack decision was right, the per-interface
decision was right, both were wrong, or Robert couldn't tell. Together with the
checked-stack score and the timings, this goes into EXP-008. The ship rule above decides from it.

## Verification

- **Solver identity.** With the pair terms off, the solver reproduces today's joins exactly: on
  the captured curated decisions, and in a unit test on a small made-up interface.
- **Neighbour flip.** A made-up gap where today's score prefers joining a neighbour's partner, and
  the neighbour term flips it to the consistent choice. Also a case where a lone, consistent join
  is not changed.
- **Path rescue.** A short piece whose own direction is ambiguous; the path term picks the smooth
  continuation.
- **Time limit.** A forced tiny limit returns the best answer found and logs the gap.
- **Terms off.** With both new terms switched off, the outputs of the test stacks are
  byte-identical to `cd55004`.
- **Fallback.** A solver that raises leaves each gap's own choice and a warning in the log.
- **Density normalisation.** A join in a made-up bundle with many neighbours gets no more total
  neighbour weight than one with a single neighbour.
- **Speed.** The time of the whole-stack step is reported for the test stacks, and for a
  synthetic 100-section stack as in the feasibility test.

## Calls made after the builder check (2026-12-07)

1. The neighbour term is normalised by density (see *Neighbour term*). A plain sum would give the
   term a weight that depends on density, which the anti-goals forbid.
2. Today's per-candidate score stays unchanged in stack mode. An earlier draft refitted it without
   the shared shift. That would have changed joins even with no pair terms, and Robert would have
   judged mostly the effect of dropping the shift.
3. Graph-only path: the new joins replace only the joins written out, QC and the cut. Poses and
   warp come from the search pairs and stay as they are. The earlier draft was wrong that the
   joins feed the pose solve there.
4. Review cases are connected groups of changed joins, not single ends.
5. The page stays blind. Which option was which, and the score breakdowns, appear only on a
   results page after Robert has finished.
6. Separate switches for the path and neighbour terms, with two ablation runs on the checked
   stack.
7. No user option (Robert): if it passes the ship rule, the whole-stack decision is the only one.
   The old per-gap choice remains only inside the alignment, as the terms-off test, and as a loud
   fallback if the solver raises.

## Left to the builder

- The exact form of the path measurement, and the mixture families.
- How the mixtures are initialised and iterated.
- The internal structure of `decide_stack_joins` and of the shared per-interface tail.
- Test fixtures.
- The review page's layout, within the requirements above.
