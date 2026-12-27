# Refine tracks (`--refine-tracks`) and the crossing guard — design

Date: 2026-12-12. Version: 1.13.0. Owner: Robert Kiewisz.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

Robert reviewed every microtubule end near a seam in the 1.12.0 outputs of two test stacks (the
seam end inspector in `napari_general`) and every join step that passes within 100 Å of another
track, then some more close pairs. He found:

* tracks that one section traced twice, or traced as a tiny fragment;
* one track lying on another (the shorter one is a tracing error and should go);
* microtubules broken inside one section (a tracing break; common in one stack, rare in the
  other);
* microtubules that skip one section because that section's segmentation is missing there (the
  larger share of the pairs reviewed in one of the stacks);
* a few real crossings, all on a join step: two parallel microtubules whose joins were swapped,
  so the two chains cross each other at the cut;
* small jerks along the traces.

He asked for a clean-up that runs by default and can be switched off with one flag, with every
change reviewable in Amira, and for crossings at the seams to be corrected inside the matching so
that the warp is fitted on the corrected joins. Nothing may require a second stitch run.

## Goals

1. A `--refine-tracks/--no-refine-tracks` flag on `pandorica stitch`, on by default.
2. With the flag on, one stitch run cleans the section graphs before the joins are decided, and the
   stitched graph after them; nothing has to be run again.
3. A crossing guard in the join decision, on always (it is part of joining, not of the clean-up),
   that corrects or refuses a join that makes an X with a parallel neighbour, before the final
   warp is fitted, on both paths (with images and graphs only).
4. Every change is visible: Amira fields on the stitched graph, the removed tracks in their own
   graph file, and the full change list in `stitch_record.json` and `stitch_log.txt`.

## Non-goals

* No uncrossing inside a section. Robert's most parallel close passes inside a section held no
  crossing, and the crossing rule finds none among all the close pairs inside sections. Every real
  crossing found is on a join step, which the guard handles. Added when a real case appears.
* No change to how joins between neighbouring sections are scored or decided, apart from the guard.
* No new viewer; `napari_general` stays a separate project.

## Anti-goals (a failure even if it works)

* Losing correct joins on the curated truth. The guard must touch none of the curated joins
  that are right, and the clean-up must not remove a piece the truth joins (see the measurements).
* Silent edits. A change the user cannot find in Amira or in the record is a failure.
* `pandorica score` breaking on a refined output. The record keeps the original Amira edge ids and
  ends.

## Constraints

* Python through the project's uv environment; CI runs `uv run pytest -q`, `flake8`, `black --check`,
  `ruff check` (line length 100) and `scripts/sync_version.py --check`.
* With `--no-refine-tracks`, the output must equal 1.12.0's wherever the guard does not act
  (checked byte for byte on the checked stack, graphs only, where the guard is expected to do
  nothing).
* `export_stitched` keeps its present behaviour when it is not given refine settings, so
  `tests/test_amira_golden.py` and the other export tests stay as they are.
* Changes to the join decision are judged on all the test stacks, with and without images.
* Units are Å throughout.

## What Robert decided

* The clean-up runs in two places inside one stitch run (approach C, mixed):
  * **before the joins are decided**, on each section graph: remove exact copies, remove very short
    pieces, remove a piece lying on another in the same section, join tracing breaks inside one
    section, and smooth jerks (see the smoothing test below);
  * **after the stitch**, on the stitched graph: join chains across one missing section, remove
    chains shorter than 250 Å, remove a chain lying on another across a seam, and smooth the seam
    regions.
* Very short pieces at the start: under 50–100 Å ("the very very short ones").
* Short chains at the end: 250 Å (500 Å was mentioned as an alternative).
* Overlaps: the shorter track goes.
* Gap joins across one missing section and joins inside a section are labelled, so the user can
  always review them in Amira.
* Jerk smoothing: measure, over all tracks of the dataset, how far points lie from a local smooth
  line, set the threshold from that, and smooth only the outliers, gently.
* Smoothing before stitching only if it does not damage the joins; otherwise all smoothing moves to
  the end.
* Crossings at a seam are corrected inside the matching, before the warp is fitted.
* Release: design → rubber-duck review → build → code review → fixes → compare with 1.12.0 →
  version 1.13.0 → documentation and code clean-up → one commit pushed to `main`.

## Measurements the rules rest on (all read-only, 2026-12-12)

| What | Result |
|---|---|
| Pieces under 50 / 100 / 150 / 250 Å | Very few pieces fall under 100 Å in any test stack; more under 250 Å |
| Curated truth joins using such a piece | None under 150 Å; a very small number under 250 Å |
| Exact copies in the input | In one test stack only; none in the others |
| Overlap rule v2 on Robert's labelled pairs | Matches all labels (the overlaps found, the others kept). Thin margin: the median distances of the overlaps and of the kept pairs lie close together |
| Breaks inside a section, rule gap ≤ 800 Å, facing ≤ 30°, sideways ≤ 250 Å, mutual best | About a third of the marked pairs found in both stacks checked; very few proposals against a mark |
| Same, gap ≤ 1000 Å, facing ≤ 35°, sideways ≤ 300 Å | About half of the marked pairs in one stack, a third in the other; a few more proposals against a mark |
| Gaps across one missing section, gap ≤ 5000 Å, facing ≤ 40°, sideways ≤ 600 Å, mutual best | About a third of the marked pairs found, with very few against a mark; in a stack with no such marked pairs, a couple of proposals, both against marks |
| Crossing rule (angle ≤ 12° over ±3000 Å, side by side ≤ 800 Å both sides, sides swap) | On all reviewed join-step cases: exactly Robert's real crossings; on all close pairs: no crossing inside a section |
| The real crossings | Two joined chains crossing at a cut (both chains joined at that cut); in one case a join crossing a piece that is not joined at that cut |

## Approaches considered

* **A. A step inside the export only.** Simplest, but the start-of-run steps change what the join
  decision sees, which an export-only step cannot do, and the crossings must be fixed before the
  warp.
* **B. A separate `pandorica refine OUTPUT` command on a finished output.** Rules could be retuned
  without stitching, but Robert wants one run and the start steps must come before the joins.
* **C (chosen, mixed).** Start steps on the section graphs in `run_stitch`, the guard inside the
  join decision, end steps inside `export_stitched`. One run; no re-stitching.

## The design

### Where each part runs

```
run_stitch
  load_dataset
  refine_sections(ds, settings)            # start steps, in place on ds.sections[*].coords  [flag]
  coords = ds.coords_list()
  ... stitch (both paths) ...
      _decide_in_frame: rounds ... then guard_crossings(...)  # always on
      caller fits the final warp on the guarded joins
  export_stitched(..., refine=settings or None, refine_start=report)
      merged_arr built as today, plus a per-row flag column when refine is given
      refine_merged(...)                    # end steps                                   [flag]
      fields + removed-tracks graph + record["refine"]
```

### Start steps (`refine_sections`), per section, in this order

1. **Exact copies.** Two pieces with the same points (rounded to 0.1 Å) → keep the lower id.
2. **Very short pieces.** Arc length under `start_min_length_A = 100` → removed.
3. **Overlap inside a section.** For a pair of pieces, the shorter lies on the longer when, with the
   shorter resampled every 20 Å: at least 75% of its points lie within 150 Å of the longer, the
   median distance is at most 100 Å, and the chord of its overlapping stretch is within 10° of the
   longer piece's chord over the same stretch. The shorter is removed.
4. **Joins of tracing breaks inside a section.** Free piece ends of the same section (every piece
   has two). For ends a and b of different pieces, with `v = b - a` and each end's outward direction
   (from its last 150–1150 Å, as the face tips use): gap `|v|` ≤ 800 Å; facing angle
   `acos(-(d_a·d_b))` ≤ 30°; sideways (the larger of b's distance from a's line and a's from b's)
   ≤ 250 Å; and each end lies ahead of the other (`v·d_a > 0` and `-v·d_b > 0`). Score
   `gap + 2·sideways`; a pair is joined only when each end is the other's best. The two pieces
   become one piece with the lower id, ordered so the joined ends meet; the point list is the two
   point lists back to back (the join is the straight segment between them). One end may join only
   once; a piece cannot join itself. Joins are made in order of score. Only ends farther than
   1000 Å (`FACE_ZONE_A`) from both faces of the section (its lowest and highest z after steps 1–3)
   take part. The join decision never sees such ends, so a break join here cannot take an end that
   would join across a cut. A break nearer a face is left to the end steps (step 1 there).
Jerk smoothing (if the smoothing test below allows it here; see "Smoothing") runs after step 3
and before step 4, so the straight segment of a break join is not smoothed at the start (the seam
smoothing at the end covers it). The threshold is measured after steps 1–3.

The section keeps, beside its coords:
* `flags`: an int per row (bit 1: moved by smoothing; bit 2: one of the two points of a join inside
  the section);
* `piece`: an int per row, the original Amira edge index the row came from (a merged piece holds
  rows of two original pieces);
* `origin`: for each merged piece, a map `(id, end) → (original id, original end)`, so that the
  record and `pandorica score` keep naming the original Amira edges and ends;
* `removed`: the removed pieces with their reason (1 copy, 2 very short, 3 overlap in a section).

Removing pieces can move a section's face (its highest or lowest z) when the removed piece held it.
Accepted; logged when it happens. `run_stitch` decides whether every section has a graph before the
start steps, so a section emptied by them does not switch the run to image-only.

### The crossing guard (always on)

Runs once at the end of `_decide_in_frame`, on the last decision and the frame it was made in,
before the caller fits the final warp; so it covers the path with images and the graphs-only path.

Data: each face tip carries its trace, the first 3000 Å of its path from the tip, resampled every
100 Å (31 points, NaN-padded), in the section's frame (`FaceEnds.trace`). `moved` maps the traces
like the tips; `with_xy` shifts each trace by its tip's shift. In the guard, z is taken relative to
the cut: a reference trace's z minus its face (tip z + zgap), a moving trace's z minus its face
(tip z − zgap).

For every join i (step = straight segment from its reference tip to its moving tip), its polyline
`P_i` = reference trace (far to tip) + moving trace (tip to far), resampled every 20 Å. For every
other polyline O (another join's polyline, or the trace of a tip with no join) that comes within
150 Å of join i's step (`guard_near_A`; in the decision's frame the warp has pulled each joined pair
together, so a crossing step passes further from the other track there than in the output; one
real crossing passes close to this limit):

* angle between the chords of `P_i` and of O over ±3000 Å around their closest points ≤ 12°;
* side by side: the mean distance from `P_i`'s points 1000–3000 Å before, and 1000–3000 Å after, the
  closest point to their nearest points on O is ≤ 900 Å on both sides (set at 800 Å from the
  labels, raised to 900 Å because one real crossing measures just over 800 Å in the decision's
  frame; the other labelled crossings measure below 800 Å, the nearest labelled non-crossing
  lies just beyond 900 Å);
* sides swap: the offsets to O, perpendicular to `P_i`'s direction, 600 Å before and after the
  closest point point in opposite directions.

All three → an X. Correction:
* O is another join j → swap partners: (ref_i, mov_j) and (ref_j, mov_i). Kept when both new joins
  pass the decision's gates (in-plane distance ≤ 2500 Å, angle between tip directions ≤ 60°) and
  the new pair of polylines is not an X itself (Robert's rule is about the X, and stacked flat
  microtubules legitimately pass close at the face). The swapped pair's cost is the mean
  of the two.
* O is a free tip t on the reference side → (t, mov_i), ref_i left free; on the moving side →
  (ref_i, t), mov_i left free. Same checks.
* Otherwise join i is refused (both ends left free).

Repeated until no X is left (at most 3 passes). The actions are kept in the decision's confidence
(`join_guard`: lists of swapped, reassigned and refused joins) and go to the record and the log.
After acting, the guard rebuilds `ref_xy`, `mov_xy` and `id_pairs` row for row and recomputes
`n_matches`, `mean_cost` and `match_fraction` (scaled by new/old count), which the quality check
reads. `matches` (rows into the decision's deduplicated ends) is not used after the decision; the
guard keeps the untouched rows only. When it finds nothing it returns the decision unchanged.

Limits: a tip has a trace only if its piece has an end within 1000 Å of the face (the face tips);
a crossing of a piece with no such end is not seen. Without traces (`FaceEnds` built by hand) the
guard does nothing.

### End steps (`refine_merged`), on the stitched graph, in this order

Beside the merged array (column 0 the chain id) the export carries, row for row, the section, the
original piece id, the row's index in its section's coords, and the flags (bits as above, plus
bit 4: one of the two points of a join across a missing section), through the sort,
`orient_chain_blocks`, the single-point drop and the end steps, so every end-step change is
reported in original section, piece and end. Rows of one chain stay contiguous and in path order
(re-sorted stably by chain id after merges); the extra columns are stripped before writing, and
`compute_chain_labels` runs after the end steps. A section's faces are the lowest and highest z of
its rows in the stitched frame (the faces `face_endpoints` uses).

1. **Joins of tracing breaks inside a section.** Chain ends still free after the joins between
   sections, two ends of different chains in the same section: the break-join rule of the start
   (gap ≤ 800 Å, facing ≤ 30°, sideways ≤ 250 Å, each ahead of the other, score
   `gap + 2·sideways`, mutual best, each end once, no rings), without the face limit. These are the
   breaks the start left because an end lies near a face. The two chains become one chain (the
   lower id), flag bit 2 on the two join points, counted in `BreakJoins` and `RefineJoin` = 1 like
   the start's.
2. **Joins across one missing section.** Chain ends (first and last point of each chain) at the top
   face of section k (within 1000 Å of it) and at the bottom face of section k+2 (within 1000 Å),
   with nothing of the chain in section k+1, and only when cuts k→k+1 and k+1→k+2 were both
   chained (an untrusted cut is not bridged). Same geometry as the break joins with gap ≤ 5000 Å,
   facing ≤ 40°, sideways ≤ 600 Å, mutual best. A pair is not a candidate when the straight step
   between the ends passes near anything traced in section k+1: a row of section k+1 within
   `gap_clear_A = 300` Å of the step's points (every 20 Å) in that section's z range. There the
   section is not missing, even where only a short stub was traced; the joins at its cuts were.
   (First built as "within 150 Å of half the step"; tightened after EXP-017: the gap joins
   Robert's marks confirm pass well clear of any such row, the ones he rejects pass close to
   one, and a curated join ran close past a short stub that the truth joins.) The two chains
   become one chain (the lower id), joined by a straight step.
3. **Short chains.** Arc length under `end_min_length_A = 250` → removed (reason 4).
4. **Overlaps.** The overlap rule of step 3 at the start, on whole chains → the shorter removed
   (reason 5). Catches a flat microtubule that was traced in two sections. A chain with rows in a
   section where the longer chain has none is never removed for it (it could lie only along the
   longer chain's straight step across a missing section).
5. **Seam smoothing.** The jerk smoothing, on points within 1000 Å of arc length of a joint (a join between
   sections, a break join or a gap join), with the threshold measured at the start. If the smoothing
   test moves jerk smoothing to the end, it runs on whole chains here instead.

### Smoothing

* Each track (piece or chain) with at least 5 points and 500 Å: the smooth line is a Gaussian
  average of its points over arc length (σ = 200 Å, cut at 3σ). A point's deviation is its distance
  from the smooth line. Points within 200 Å of a track end are not measured and never move.
* The threshold is measured once per dataset on the input pieces: median + 5 × 1.4826 × MAD of all
  deviations, at least 30 Å. It goes to the log and the record.
* A point above the threshold starts a jerk; the stretch is widened by 200 Å each side. Points in it
  move toward the smooth line by 70% at the jerk, tapering to 0 at the stretch's edges, never more
  than 125 Å. Point count and order do not change.

**The smoothing test.** Before the release, the test stacks are stitched with and without jerk
smoothing at the start, with and without images. If, on the curated truth, the correct joins fall
or the wrong partners rise on either path, jerk smoothing moves to the end for everything.

### Output

Amira graph (`stitched_spatialGraph.am`), new fields when refining:
* point int `Smoothed` (1 where smoothing moved the point);
* point int `RefineJoin` (1 at the two points of a join inside a section, 2 at those of a join
  across a missing section);
* edge int `BreakJoins` and `GapJoins` (counts per chain);
* point int `PieceId`: the original Amira edge index (in its section, see `SectionIdx`) of each
  point, so every chain can be traced back to the input.

Removed tracks: `stitched_spatialGraph_removed.am`, in the stitched frame (start-removed pieces are
placed with the same pose, warp and offsets as their section, using the kept rows' z range, without
changing how kept rows are computed), edge int field
`RemovedReason` (1 copy, 2 very short, 3 overlap in a section, 4 short chain, 5 overlap) and point
int `SectionIdx`. With IMOD output only the record and the log list them.

`stitch_record.json`: a top-level `"refine"` with the settings, the jerk threshold, and every
change in original ids and ends; each interface gets `"guard"` with the guard's actions.
`pandorica score` ignores both and keeps working. A join between sections whose chain the end steps
removed is taken out of that interface's `"joins"` (so the score counts only joins in the graph) and
listed under `refine.end`. Joins across a missing section and the end's break joins are listed only
under `refine.end`; one whose chain a later end step removed moves to
`refine.end.removed_with_chain`.

### CLI

`run_stitch(..., refine_tracks: bool = True)` → `--refine-tracks/--no-refine-tracks`. Ignored (and
said so in the log) when there are no section graphs. The thresholds are module constants in
`pandorica/stitch/refine/settings.py`, recorded in the record, not flags.

## Testing and release checks

* Unit tests per rule on small synthetic graphs (copies, short, overlap, break joins, gap joins,
  smoothing, the guard's swap, reassign and refuse, the record's original ids).
* `--no-refine-tracks` on the checked stack, graphs only: identical to 1.12.0 where the guard does
  nothing (points, fields, and the record without `pandorica_version`).
* Anti-goal check: curated truth joins that touch a piece removed at the start, an end used by a
  break join, or a chain removed at the end. Expected 0.
* The guard data check runs on the path with images (the three crossings come from that run): the
  cut stage with the 1.12.0 record's poses, then graphs-only as a second check.
* EXP-017: the test stacks, with and without images, 1.12.0 against 1.13.0: the checked stack's
  score (correct, wrong partner, unmatched), the two stacks with hand marks (how many of Robert's
  pairs are now joined, how many proposals go against his marks), the guard's actions (expected:
  the known crossings, nothing on the checked stack), counts of each clean-up action, run time.

## Left to the builder

* Module layout inside `pandorica/stitch/refine/`.
* Exact data structures for `origin`, `removed` and the record entries, as long as original ids and
  ends are kept.
* Speed: a large stack has very many pieces; neighbour searches use KD-trees.
