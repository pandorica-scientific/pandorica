# Density in the track clean-up — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-centre joins across one missing section on the tomogram density, flag the ones with no visible microtubule, and remove a short chain only when another chain lies within 150 Å.

**Architecture:** A new module `pandorica/stitch/refine/density.py` ports the measured method (template cross-correlation of cross-sections, a dynamic-programming path within ±100 Å). The export opens the stitched volume it has just written, through a new memory-mapped `RawVolume.crop`, and hands a probe to `refine_merged`, which gains a density step after the overlap step and a changed short-chain step.

**Tech Stack:** Python 3.14, numpy, scipy (`ndimage.map_coordinates`, `spatial.cKDTree`), pytest; uv environment.

**Spec:** `docs/superpowers/specs/2026-12-13-density-cleanup-design.md`

## Global Constraints

- Run everything with `uv run` / `.venv/bin/python`; CI: `uv run pytest -q`, `flake8`, `black --check`, `ruff check` (line length 100), `scripts/sync_version.py --check`.
- No Git commit (Robert commits). Work on branch `release/1.14.0`.
- `export_stitched` without `refine` unchanged; `--no-refine-tracks` output equals 1.13.0's; golden tests unchanged.
- Deterministic (template windows from `numpy.random.default_rng(0)`).
- Settings values exactly as the spec's Settings section.
- Plain-language docstrings in the project's style (full sentences, units in Å).

## Review Focus

1. A gap join whose chain was turned (rows in reverse path order) — inserted rows must still sit between the two joined rows in path order.
2. A chain with two gap joins, and a gap join next to a break join — counts in `GapJoins`, flags on shared rows.
3. Slabs outside the data (canvas padding = 0, outside the volume = NaN) at the stack's edges.
4. MRC output (rows flipped on disk) — the crop must match the slab read.
5. Removed-graph and IMOD writers given rows with `piece == -1`.

---

### Task 1: Cropped read of a raw lattice

**Files:** Modify `pandorica/io/_raw.py` (class `RawVolume`); Test `tests/test_lazy_volume.py`.

**Interfaces:** Produces `RawVolume.crop(lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]` — the block `[lo, hi)` clipped to `shape`, native byte order, signed bytes shifted as reads are, rows flipped as reads are; returns `(block, clipped_lo)`. Raises `ValueError` when `downscale != 1`.

- [ ] Write tests: Amira and MRC (flipped) files written by the project's writers; `crop` equals `np.asarray(vol)[lo:hi]` for an inside box, a box over an edge (clipped), a box fully outside (empty array); `downscale=2` raises.
- [ ] Run: `uv run pytest tests/test_lazy_volume.py -q` — Expected: the new tests FAIL (no `crop`).
- [ ] Implement with `numpy.memmap(path, dtype=file_dtype, mode="r", offset=offset, shape=dims)`; for flipped rows map `y → ny-1-y` and reverse the block in Y.
- [ ] Run the tests — Expected: PASS.

### Task 2: The density method

**Files:** Create `pandorica/stitch/refine/density.py`; Test `tests/test_refine_density.py`.

**Interfaces:** Consumes `RawVolume.crop` (any object with `crop(lo, hi)` and `shape`). Produces:
- `frame(d) -> (d, u, v)` unit vectors, `v[2] >= 0`.
- `class Probe(volume, origin_xyz, voxel_A, s: RefineSettings)` with `cross_section(crop, lo, axis_pts, u, v) -> np.ndarray | None` and `crop_around(points, margin_A)`.
- `build_templates(probe, runs: list[np.ndarray], s, seed=0) -> Templates | None` (`Templates.flat`, `.steep`, `.counts`), `runs` the traced point arrays of one piece each.
- `score_step(probe, templates, p0, p1, s) -> StepScore | None` with `straight`, `recentred` (floats, medians), `points` (`[n, 3]` re-centred slab points in path order from p0 to p1), `shifts_A` (`[n]`), `slabs` (int).

- [ ] Write tests on a synthetic volume (a tube: dark wall radius 100–125 Å, lumen and background lighter, Gaussian noise; voxel 25 Å) along a known line: templates from runs on the tube (counts ≥ 20); `score_step` on the tube line: straight ≥ 0.5; on a line 600 Å away: recentred < 0.3; on a line 60 Å off: re-centred points within 25 Å of the tube axis; every shift ≤ 100 Å·√2 and neighbouring slabs differ by ≤ 3 voxels per axis; a step running outside the volume returns `None` when fewer than 3 slabs are usable; same input twice gives identical output.
- [ ] Run: `uv run pytest tests/test_refine_density.py -q` — Expected: FAIL (module missing).
- [ ] Implement per the spec's "New module" section (port `scratch-workspace/density-1.13.0/measure.py` / `sim_gaps.py`).
- [ ] Run — Expected: PASS.

### Task 3: Settings

**Files:** Modify `pandorica/stitch/refine/settings.py`; Test `tests/test_settings.py` (or the refine settings test that lists fields).

- [ ] Add the spec's settings with comments; test that `RefineSettings().to_dict()` (or the record writer) carries them.
- [ ] Run the settings tests — Expected: PASS after the change.

### Task 4: Short chains removed only next to another chain

**Files:** Modify `pandorica/stitch/refine/end.py` (step 3, `EndReport`); Test `tests/test_refine_end.py`.

**Interfaces:** `EndReport.short` entries gain `near_A` (float); `EndReport.short_kept: int`.

- [ ] Change `test_a_200_A_chain_is_removed_into_the_removed_graph` into two tests: an isolated 200 Å chain is kept (and counted in `short_kept`); a 200 Å chain 100 Å beside a long chain is removed into the removed graph with `near_A` ≈ 100. Add: two short chains 100 Å apart, nothing else near — the shorter is removed, the longer kept. Check `test_a_chain_joined_across_a_gap_and_then_short_is_removed` still describes the rule (adjust its geometry so the chain lies near another, or change its expectation, with a comment).
- [ ] Run — Expected: new expectations FAIL.
- [ ] Implement (shortest first; distance from the short chain's path resampled every `overlap_step_A` to the rows of every other kept chain, also resampled).
- [ ] Run `uv run pytest tests/test_refine_end.py -q` — Expected: PASS.

### Task 5: Density step at the gap joins

**Files:** Modify `pandorica/stitch/refine/end.py` (`refine_merged` gains `density: Probe | None = None`, `density_skipped: str | None = None`; new `FLAG_GAP_PATH = 8`, `FLAG_GAP_WEAK = 16`; `_Chains` row insertion; `EndReport.gap_density`, `.density`; `refine_fields`); Test `tests/test_refine_end.py` and `tests/test_refine_density.py`.

**Interfaces:** Consumes Task 2. `refine_fields` returns `RefineJoin` values 1–4, `PieceId` −1 at inserted rows, edge fields `GapJoins`, `WeakGapJoins`.

- [ ] Tests calling `refine_merged` directly with a synthetic tube volume probe: a gap join along the tube is re-centred (rows inserted between the joined rows, in path order, section k+1, piece −1, flag 8; `gap_density[0]["moved"]`); the same join over empty background is flagged weak (two rows, flag 16, `weak`); with `density=None` the result equals today's apart from `density.skipped`; `refine_fields`: `RefineJoin` 3 and 4, `GapJoins` 1 per chain, `WeakGapJoins`; a chain with two gap joins counts 2; a gap join turned in reverse path order inserts its rows in the right order.
- [ ] Run — Expected: FAIL.
- [ ] Implement per the spec (step 5 after overlaps, before smoothing; templates from the kept chains' runs of one piece).
- [ ] Run `uv run pytest tests/test_refine_end.py tests/test_refine_density.py -q` — Expected: PASS.

### Task 6: Export wiring, record and log

**Files:** Modify `pandorica/stitch/stitch.py` (`export_stitched`, `_refine_record`, `_refine_log`); Test `tests/test_refine_end.py` (export-level).

- [ ] Tests: export with `refine` and `write_volume=True` on a small synthetic stack whose middle section holds an untraced tube → record `refine.end.density` has `volume`, `voxel_A`, `templates`; `gap_density` has one entry; the log has the gap-density and short-chain lines. `write_volume=False` → `density == {"skipped": "no volume written"}`. Removed graph and IMOD output accept inserted rows.
- [ ] Run — Expected: FAIL.
- [ ] Implement.
- [ ] Run the full suite `uv run pytest -q` — Expected: PASS; `flake8`, `black --check`, `ruff check` clean.

### Task 7: Validation on the four stacks

- [ ] Run 1.14.0 on the four stacks as 1.13.0 was run (scratch `run_set.sh`, outputs `output_1.14.0` on the data drive).
- [ ] Compare with 1.13.0 (scratch script): joins identical; `pandorica score` curated identical; Robert's 8 real short pieces kept, 7 junk-near-track removed; gap joins re-centred / weak / not measured, curated case 8 weak; added run time.
- [ ] Write `docs/experiments/EXP-018-density-cleanup.md` (measurement + validation).

### Task 8: Docs and version

- [ ] Version 1.14.0 (`scripts/sync_version.py`), CHANGELOG block (project style), `pandorica/stitch/README.md` (steps, fields), `HOW_IT_WORKS.md`, `docs/stitch-workflow.html`, `docs/stitch-map.html`, `docs/SDLC.md` if it lists releases.

### Task 9: Final review and fixes

- [ ] Fresh reviewer on the whole branch diff; re-grade; fix Critical/Important with a failing test first; full suite green.
