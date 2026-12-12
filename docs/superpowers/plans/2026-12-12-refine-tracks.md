# Refine tracks and the crossing guard — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pandorica stitch --refine-tracks` (on by default) cleans the section graphs before the joins
and the stitched graph after them, and the join decision corrects crossing joins before the final
warp; released as 1.13.0.

**Architecture:** a new package `pandorica/stitch/refine/` (pure functions on point arrays), called
from `run_stitch` before the stitch (start steps) and from `export_stitched` after the merge (end
steps); a crossing guard in `pandorica/stitch/matching/cross_guard.py`, called at the end of
`_decide_in_frame`, using a trace carried on each face tip.

**Tech stack:** Python 3, numpy, scipy (`cKDTree`), pytest; uv environment at the project root.

**Spec:** `docs/superpowers/specs/2026-12-12-refine-tracks-design.md` (read it first; its values are
binding).

## Global constraints

* Run everything through the project's environment: `uv run pytest -q`, `.venv/bin/python`.
* **No git commits by implementers.** Robert asked for one commit at the end, made by the lead.
* CI checks: `uv run pytest -q`, `uv run flake8 pandorica tests scripts`, `uv run black --check pandorica tests scripts`,
  `uv run ruff check pandorica tests scripts` (line length 100). Keep all four clean.
* Units: Å. Arrays: `[N, 4]` `[id, x, y, z]` per section; rows of one id contiguous, in path order.
* `Section` already has a field `origin` (the volume origin). New fields are named `refine_flags`,
  `refine_origin`, `refine_removed`.
* Never renumber piece ids; the record and `pandorica score` use the Amira edge index.
* `export_stitched` without `refine` behaves exactly as now (golden tests unchanged).
* Byte-identical: code paths not touched by the guard or the refine steps must produce the same bits
  as now (no reordering of float sums in existing code; see `FaceEnds.moved`'s docstring).
* Plain language in docstrings and messages; spell out abbreviations.
* Values (from the spec): start minimum length 100 Å; end minimum length 250 Å; overlap: resample
  20 Å, within 150 Å for ≥ 75% of the shorter, median ≤ 100 Å, ≤ 10°; break joins: gap ≤ 800 Å,
  facing ≤ 30°, sideways ≤ 250 Å; gap joins: gap ≤ 5000 Å, facing ≤ 40°, sideways ≤ 600 Å, ends
  within 1000 Å of their faces; end direction window 150–1150 Å; crossing: closest approach < 100 Å,
  angle ≤ 12° over ±3000 Å, side by side ≤ 800 Å over 1000–3000 Å both sides, side swap at ±600 Å;
  guard gates: in-plane distance ≤ 2500 Å, tip angle ≤ 60°, at most 3 passes; tip trace 3000 Å at
  100 Å (31 points); smoothing: σ 200 Å cut at 3σ, ends 200 Å fixed, tracks ≥ 5 points and ≥ 500 Å,
  threshold median + 5 × 1.4826 × MAD, floor 30 Å, stretch widened 200 Å, 70% at the jerk, cap
  125 Å; seam smoothing within 1000 Å of a joint.

## Review focus

1. A piece that takes part in two start steps (a copy that is also short; a break join whose piece
   is later found lying on another) — steps run in the spec's order on the current coords, and a
   removed piece never appears in a later step.
2. A section left empty, or with one piece, after the start steps — face tips, export Z thickness
   and the record must not fail.
3. A merged piece's ends in the record — the record must name the original edge and end
   (`refine_origin`), including when the merged piece is reversed.
4. The guard on an interface with fewer than two joins, with tips whose trace is shorter than
   3000 Å (NaN padding), and on the image path (the frame there is warped tips only).
5. End steps on a chain that is joined across a gap and then is short or overlapping; and the
   per-row section, piece, row-index and flag arrays staying in step through the sort,
   `orient_chain_blocks`, the single-point drop and every end-step merge or removal.

Rubber-duck review (2026-12-12) settled: column 0 after the merge is the chain id, so the export
carries per-row piece id, row index and flags beside `sec_arr`; extra columns are stripped before
`write_spatial_graph` (it accepts exactly 4); `compute_chain_labels` runs after the end steps; gap
joins need both cuts chained; faces are per-section z min/max of the stitched rows; record joins of
end-removed chains move to `refine.end`; guard rebuilds confidence counts; `FaceEnds.trace` may be
`None`; `use_mt` is decided before the start steps; `refine/__init__.py` imports nothing (no
matching↔refine import cycle); start smoothing runs before break joins, threshold after removals;
"within 1000 Å of a joint" is arc length.

Each of these gets a test in the task that owns the code.

---

### Task 1: Settings, geometry and smoothing

**Files:**
- Create: `pandorica/stitch/refine/__init__.py`, `settings.py`, `geometry.py`, `smooth.py`
- Test: `tests/test_refine_geometry.py`, `tests/test_refine_smooth.py`

**Interfaces (produces):**
- `pandorica/stitch/refine/__init__.py` is a docstring only (no imports).
- `RefineSettings` (frozen dataclass in `settings.py`) holding every value above, with
  `to_dict() -> dict`; module constant `SMOOTH_AT_START: bool = True`.
- `geometry.track_length(p: ndarray[n,3]) -> float`
- `geometry.resample(p, step_A) -> ndarray[m,3]` (by arc length, keeps both ends)
- `geometry.end_direction(p, end: int, skip_A=150, len_A=1000) -> ndarray[3]` — unit vector pointing
  out of the track at `p[0]` (end 0) or `p[-1]` (end 1); falls back to the whole chord.
- `geometry.pair_geometry(a_xyz, a_dir, b_xyz, b_dir) -> tuple[gap, facing_deg, sideways, ahead]`
  where `ahead = min(v·a_dir, -v·b_dir)`.
- `geometry.mutual_best(cands: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]` —
  keys are end indices; returns pairs where each is the other's best (lowest score), sorted by
  score, each end used once.
- `geometry.lies_on(short, long, s: RefineSettings) -> bool` (overlap rule v2)
- `geometry.x_crossing(red, other, at, s) -> bool` — `red`, `other` resampled at 20 Å; `at` is
  red's index of the closest approach; implements angle, side by side and side swap.
- `smooth.deviations(p, s) -> ndarray[n]` (NaN where not measured)
- `smooth.jerk_threshold(tracks: Iterable[ndarray], s) -> float`
- `smooth.smooth_jerks(p, threshold, s, only=None) -> tuple[ndarray, ndarray[bool]]` — `only` is a
  boolean mask of points allowed to move (seam regions); returns new points and the moved mask.

- [ ] Write tests first: a straight line has zero deviation and nothing moves; a single 150 Å kink
  in a 3000 Å line is found above a threshold measured on 50 straight noisy lines and is pulled
  back by at most 125 Å while ends stay fixed; `lies_on` true for a 1000 Å piece 50 Å beside a
  5000 Å piece, false at 300 Å offset and false at 20° (Robert's cases: median 95 Å kept as overlap,
  107 Å not); `x_crossing` true for two parallel lines that swap sides through a 40 Å pass, false
  for a 30° crossing and for parallel lines that do not swap; `mutual_best` drops a one-sided pair;
  `end_direction` points outward at both ends.
- [ ] Run: `uv run pytest tests/test_refine_geometry.py tests/test_refine_smooth.py -q` → FAIL
  (module missing).
- [ ] Implement. Use `scipy.spatial.cKDTree` for nearest distances.
- [ ] Run the same command → PASS; then `uv run pytest -q` → all pass.

### Task 2: Start steps and original ids in the record

**Files:**
- Create: `pandorica/stitch/refine/start.py`
- Modify: `pandorica/stitch/dataset.py` (`Section`: `refine_flags`, `refine_origin`,
  `refine_removed`, `refine_piece`, all default `None`), `pandorica/stitch/stitch.py`
  (`write_stitch_record` maps ends through `refine_origin`)
- Test: `tests/test_refine_start.py`

**Interfaces:**
- Consumes Task 1.
- Produces `start.refine_sections(dataset, s: RefineSettings, smooth: bool) -> StartReport`;
  `StartReport` (dataclass) with `copies`, `short`, `overlaps` (lists of `[section, id]`, original
  ids), `break_joins` (list of `[section, id_a, end_a, id_b, end_b]`, original ids and ends),
  `smoothed_points: int`, `threshold_A: float`, `face_moved: list[int]`, and `to_dict()`.
  The threshold is measured on all pieces after removals, before joins. `face_moved` compares the
  section's z range before and after the removals (smoothing is not counted). Break joins take
  only ends farther than `FACE_ZONE_A` (1000 Å) from both faces (z range after the removals);
  breaks nearer a face are left to Task 4's end steps.
- `Section.refine_origin: dict[(int, int), (int, int)] | None` maps `(id, end)` of a merged piece
  to the original `(id, end)`; `Section.refine_removed: list[tuple[int, ndarray, int]] | None` —
  `(original id, points [n, 3] in section frame, reason)`; `Section.refine_flags: ndarray[int] |
  None` row-aligned with `coords` (bit 1 smoothed, bit 2 break-join point);
  `Section.refine_piece: ndarray[int] | None` row-aligned, the original Amira edge index per row.
- Order inside a section: copies, very short, overlaps, then (when `smooth`) the threshold over all
  sections' remaining pieces and the smoothing, then break joins. So `refine_sections` works in two
  passes over the sections (removals everywhere, then threshold, smoothing and joins).

- [ ] Tests first: copies (lower id kept), pieces under 100 Å removed and 100 Å kept, overlap in a
  section removes the shorter, a break with 300 Å gap joins and keeps the lower id, a break at 40°
  does not, three collinear pieces join into one in score order, a piece never joins itself,
  `refine_flags` marks the two join points, `refine_removed` reasons, a section emptied by the
  steps does not fail, and `write_stitch_record` names the original id and end of a merged
  piece's far end (including when the lower-id piece had to be reversed).
- [ ] Run `uv run pytest tests/test_refine_start.py -q` → FAIL.
- [ ] Implement; the break-join candidates come from a KD-tree on end positions (radius = gap limit).
- [ ] Run → PASS; `uv run pytest -q` → all pass.

### Task 3: The crossing guard

**Files:**
- Modify: `pandorica/stitch/matching/mt_endpoints.py` (`FaceEnds.trace` optional field, default
  `None`, carried by `take`, `with_xy` (shifted by each tip's shift), `moved` (mapped like
  positions), `__reduce__`, `empty`; `face_endpoints` fills it: 3000 Å from the tip at 100 Å,
  31 points, NaN-padded)
- Create: `pandorica/stitch/matching/cross_guard.py`
- Modify: `pandorica/stitch/pipeline/core.py` (`_decide_in_frame` calls the guard on its last
  decision and frame; the result replaces `out`, confidence gains `join_guard`)
- Modify: where the CLI collects per-interface results (`pandorica/stitch/cli.py:436-450`) so
  `join_guard` reaches `export_stitched` and the record (`interfaces[k]["guard"]`)
- Test: `tests/test_cross_guard.py`

**Interfaces:**
- Consumes Task 1 (`x_crossing`, `resample`).
- Produces `cross_guard.guard_crossings(ref_eps: FaceEnds, mov_eps: FaceEnds, out: MatchResult,
  s: RefineSettings) -> tuple[MatchResult, dict]`; the dict is
  `{"swapped": [[ref_a, mov_a, ref_b, mov_b], ...], "reassigned": [[ref, mov_old, mov_new] or
  [ref_old, ref_new, mov]], "refused": [[ref, mov], ...]}` in microtubule ids; the returned
  `MatchResult` keeps `matches`, `ref_xy`, `mov_xy`, `id_pairs` row for row.
- Byte-identical requirement: when the guard finds nothing, `out` is returned unchanged (same
  object), and `face_endpoints`' existing outputs are unchanged bit for bit.
- `FaceEnds.trace` defaults to `None`; `__post_init__` leaves `None` alone; `__reduce__` passes it;
  `take`/`with_xy`/`moved` accept `None`; the guard returns `out` unchanged when either side has no
  traces. `face_endpoints(..., with_trace: bool = False)`; only the two `_find_joins` call paths
  (the worker task builders in `core.py`) ask for traces, so the record, coarse, image-warp and
  score callers do no extra work.
- After acting, rebuild `ref_xy`/`mov_xy`/`id_pairs` row for row from the tips; recompute
  `n_matches`, `mean_cost`, and `match_fraction` scaled by new/old count; keep only untouched rows
  in `matches` (first check that nothing after `_find_joins` reads `.matches`).

- [ ] Tests first (synthetic `FaceEnds` with traces, `tests/ends.py` style): two flat parallel
  tracks stacked 300 Å apart whose joins are swapped → guard swaps them back; same with one track
  unjoined at the face → reassigned; an X whose swap fails the gates → refused; two joins that pass
  50 Å apart at 40° → untouched; fewer than two joins → untouched; traces shorter than 3000 Å
  (NaN) → no error; `FaceEnds.moved` and `with_xy` move the traces; pickling keeps the traces.
- [ ] Run `uv run pytest tests/test_cross_guard.py -q` → FAIL.
- [ ] Implement.
- [ ] Run → PASS; `uv run pytest -q` → all pass.
- [ ] Data check (lead runs, not CI): `scratch-workspace/refine-1.13.0/guard_check.py` runs the
  cut stage of the path with images (`_warp_cut` with the relative pose from the 1.12.0 record's
  poses and the run's settings) on FemalePN cut 3, Monopoles cut 7 and every curated cut, then the
  graphs-only path as a second check; expected: FemalePN 67→85/37→83 swapped, Monopoles
  1067→375/548→1304 swapped, 1349→1448 corrected or refused, nothing on curated.

### Task 4: End steps in the export

**Files:**
- Create: `pandorica/stitch/refine/end.py`
- Modify: `pandorica/stitch/stitch.py` (`export_stitched(..., refine: RefineSettings | None = None,
  refine_start: StartReport | None = None, interface_guard: Sequence[dict] | None = None)`; when
  `refine` is given: carry per-row piece id, row index and flags beside `sec_arr` through the merge,
  sort, `orient_chain_blocks` and the single-point drop (e.g. as extra columns of the array given
  to `orient_chain_blocks`, stripped before writing); call `refine_merged`; run
  `compute_chain_labels` after it; write the new fields (including `PieceId`) and
  `stitched_spatialGraph_removed.am`; place start-removed pieces with a helper that applies the
  section's pose, warps and offsets using the kept rows' z range, extracted from the inline code
  without changing the float operations for kept rows; pass the reports and `interface_guard` to the
  record; take joins of end-removed chains out of `"joins"`)
- Test: `tests/test_refine_end.py`

**Interfaces:**
- Consumes Tasks 1–3.
- Produces `end.refine_merged(merged: ndarray[N,4], rows: RowInfo, faces: dict[int, tuple[float,
  float]], chained: Sequence[bool], s: RefineSettings, threshold_A: float, smooth_all: bool) ->
  tuple[ndarray, RowInfo, EndReport, list[tuple[ndarray, RowInfo, int]]]` — `RowInfo` (dataclass
  of row-aligned arrays `section`, `piece`, `row`, `flags`, with `take(index)`); `faces[k] =
  (z_low, z_high)` of section k's rows in the stitched frame; `chained[k]` whether cut k→k+1 was
  chained; the list holds removed chains as `(points [n,3], their RowInfo, reason)`. An end of a
  chain is named `(section, piece, end)` with `end` 0 when its row is the piece's first row in the
  section coords, else 1, then mapped through `refine_origin`. `EndReport` has `break_joins` (as
  `[section, id_a, end_a, id_b, end_b]`), `gap_joins` (as
  `[section_a, id_a, end_a, section_b, id_b, end_b]`), both in original section ids and ends and
  only the joins still in the graph, `removed_with_chain` (`{"kind", "join"}` for a join whose
  chain a later step removed), `short`, `overlaps` (chain ids and lengths), `smoothed_points`, and
  `to_dict()`.
- End steps in order: break joins inside a section (the start rule without the face limit, on
  free chain ends of one section), gap joins (not over a piece traced in the missing section),
  short chains, overlaps (never for a chain with rows in a section the longer chain lacks), seam
  smoothing.
- Record: top-level `"refine": {"settings", "threshold_A", "start", "end"}`; `interfaces[k]["guard"]`
  when the guard acted there.
- Fields when refining (spec, "Output").

- [ ] Tests first (use `tests/test_export_joins.py`'s `_section` / `_steep_piece` pattern with
  `write_volume=False`): two chains ending at the top of section 0 and the bottom of section 2 with
  nothing in section 1 → one chain, `GapJoins` 1, `RefineJoin` 2 at the two points; a 200 Å chain
  removed with reason 4 and present in the removed graph; an overlapping chain removed with reason
  5; a kink at a joint smoothed and flagged; without `refine` the written graph is byte-identical
  to today's for the same inputs; the record carries `"refine"` and original ids.
- [ ] Run `uv run pytest tests/test_refine_end.py -q` → FAIL.
- [ ] Implement.
- [ ] Run → PASS; `uv run pytest -q` → all pass (including `tests/test_amira_golden.py`).

### Task 5: The CLI flag and the wiring

**Files:**
- Modify: `pandorica/stitch/cli.py` (`run_stitch(..., refine_tracks: bool = True)` with its
  `:param:` line; after `load_dataset` and before `coords = ds.coords_list()` call
  `refine_sections` when the flag is on and every section has a graph; settings echo; log lines
  with the counts; pass `refine`, `refine_start`, `interface_guard` to `export_stitched`)
- Test: `tests/test_cli_refine.py`

- [ ] Decide `use_mt` (every section has a graph) before the start steps; the "Loaded" lines show
  the counts before refining; one log line per step with its counts.
- [ ] Tests first (`workers=1`): `--no-refine-tracks` and `--refine-tracks` are accepted by the stitch command
  parser; a small synthetic stack run through `run_stitch` with the flag on writes
  `stitched_spatialGraph_removed.am` when a copy is planted and a record with `"refine"`; with the
  flag off no `"refine"` key and no removed graph.
- [ ] Run → FAIL; implement; run → PASS; `uv run pytest -q` → all pass; lint clean.

### Task 6 (lead): review, fixes, measurement (EXP-017)

- [ ] Whole-change code review by a fresh reviewer; fix Critical and Important findings with tests.
- [ ] Baseline: a snapshot of `main` (1.12.0) and of the working tree; run the four stacks with and
  without images, downscale 2, through `scratch-workspace/speed/run_set.sh`, graphs-only from
  folders holding only the graphs.
- [ ] Smoothing test: the working tree with `SMOOTH_AT_START` True and False; decide by the curated
  score on both paths (spec); set the constant.
- [ ] `--no-refine-tracks`, curated, graphs only: identical to 1.12.0 (points, fields, record
  without `pandorica_version`; the guard is expected to do nothing there).
- [ ] Anti-goal check: curated truth joins touching a start-removed piece, an end used by a break
  join, or an end-removed chain (expected 0).
- [ ] Measure: curated score; Robert's marks (pairs now joined, proposals against marks); guard
  actions; clean-up counts; run time. Write `docs/experiments/EXP-017-refine-tracks.md` and its
  `index.yaml` row.

### Task 7 (lead): release 1.13.0

- [ ] `pandorica/_version.py` → 1.13.0; `uv run python scripts/sync_version.py`.
- [ ] `CHANGELOG.md` 1.13.0 block (style of 1.12.0: 📊 paragraph with EXP-017, then ✨/🔧 bullets).
- [ ] Docs: `README.md` (flag), `pandorica/stitch/README.md` (method steps, output files, record),
  `pandorica/stitch/HOW_IT_WORKS.md`, `docs/stitch-workflow.html`, `docs/stitch-map.html`
  (defaults table), `docs/SDLC.md` (code flow).
- [ ] Code clean-up pass on the new code (`/simplify`-style: dead code, names, docstrings).
- [ ] Full checks: pytest, flake8, black, ruff, sync_version `--check`.
- [ ] One commit on `main`, pushed (Robert's request).
