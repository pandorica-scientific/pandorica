# The density step without reading the volume back — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The density step of the track clean-up takes its crops from the slices as the export writes the volume, so it reads nothing back from the file, with every output byte-identical to 1.14.0.

**Architecture:** The export runs the end steps 1–5 before the volume is written, asks them for the list of crops step 6 will read (computed by the same functions that do the reads), keeps those crops from the slices on their way to the writer (`KeptCrops` behind a `CopyingWriter`), and runs step 6 on the kept crops after the write. A crop not kept is read from the file as now.

**Tech Stack:** Python 3.14, numpy, scipy, pytest; uv environment (`.venv`).

**Spec:** `docs/superpowers/specs/2026-12-13-density-speed-design.md`

## Global Constraints

- Run everything with `uv run` / `.venv/bin/python`; CI: `uv run pytest -q`, `uv run flake8`, `uv run black --check .`, `uv run ruff check .` (line length 100), `uv run python scripts/sync_version.py --check`.
- No Git commit (Robert commits). Branch `release/1.14.0`; the version stays 1.14.0, the changelog block stays "Unreleased".
- No change of method, setting (`RefineSettings` and its `to_dict`), template, threshold or result: graph, removed graph, record and volume byte-identical to `output_1.14.0` on all four stacks.
- `export_stitched` without `refine`, without a volume, or with `--downscale` above 1: outputs unchanged. The export's progress messages change order on every path (the microtubules are merged before the volume is warped); the new sequence is pinned by a test and named in the changelog.
- The log keeps its order of lines; only times change, plus `, N crops read back from the file` on the density line when N > 0.
- Memory kept by the crops: at most 256 MiB (module constant), whatever the stack.
- Plain-language docstrings in the project's style (full sentences, units in Å).
- Heavy outputs only under `/Volumes/Home Drive/pandorica_data/scratch-workspace/density-speed/`; `output_1.14.0` is not touched.

## Review Focus

1. A section without a volume between sections with one: it adds no slices (`z_thickness` 0), its Z origin stays 0, it is not on slices (its rows are blended over their own Z range), and the kept crops' slice counter follows the file (no slices for that section). The values set from the headers must equal those the warp loop set. Test in Task 4.
2. Buffers of one slice (CPU warp) and of several slices with a shorter last one (GPU warp): the same kept crops. Test in Task 1.
3. MRC output (rows flipped on disk, `uint8` stored as signed bytes): kept values, type and first voxel equal the file crop. Test in Task 1.
4. Template windows lost to empty data (canvas padding) beyond the spare windows: those crops are read back from the file and the result is unchanged. Covered by Task 1's read-back tests and Task 4's export with every crop read back.
5. A float volume or many joins: the 256 MiB budget holds and crops past it are read back. Test in Task 1.

---

### Task 1: Crops kept while a volume is written

**Files:**
- Modify: `pandorica/io/_raw.py` (after `BackgroundWriter`)
- Test: `tests/test_kept_crops.py` (new)

**Interfaces:**
- Produces:
  - `KeptCrops(shape_zyx, dtype, path: str, budget_bytes: int = 256 << 20)`; `dtype` is the reader's type of the volume (the export's `vol_dtype`; the slices arrive as `out_dtype`, the same type little-endian); attributes `shape` (tuple), `read_back: int` (crops read from the file), `kept_bytes: int`.
  - `KeptCrops.keep(boxes: Iterable[tuple[array, array]]) -> None`: `(lo, hi)` as `crop` takes them (unclipped), in order of priority; each box is kept if it still fits the budget, else skipped (a later, smaller box may still fit); a box given twice is kept once. May be called before any slice is written only.
  - `KeptCrops.write(buf) -> None`: one or more whole slices (`[ny, nx]` or `[k, ny, nx]`), in Z order from slice 0; copies the parts inside kept boxes. A buffer that is not whole slices raises `ValueError`.
  - `KeptCrops.crop(lo_zyx, hi_zyx) -> tuple[np.ndarray, np.ndarray]`: a kept box (exact `(lo, hi)` match) whose slices were all written comes from memory (a copy), clipped exactly as `RawVolume.crop` clips it, values in the native byte order of `dtype`; any other box is read with `open_volume_file(path).crop(...)` (imported inside the method, at call time: `pandorica.io.volume` imports `_raw`, and Task 4's test patches it there; opened once, on the first such crop) and counted in `read_back`.
  - `CopyingWriter(writer, kept: KeptCrops)` with `write(buf)` (hands `buf` to `kept.write`, then to `writer.write`) and `end_slab()` (to `writer.end_slab`).

- [ ] **Step 1: Write the failing tests**
  - `test_kept_crops_equal_the_file_crops` — parametrized over the Amira and MRC volume writers (`AmiraVolumeWriter`, `MrcVolumeWriter`) and each type that writer accepts among `uint8`, `int16`, `uint16`, `float32`, `float16` (MRC mode 12); a random `[7, 9, 11]` volume written through `CopyingWriter(BackgroundWriter(sink), kept)`; boxes inside, across each face, wholly outside and empty. For each: `np.array_equal`, equal `dtype`, equal first voxel to `open_volume_file(path).crop(lo, hi)`; `kept.read_back == 0`.
  - `test_buffers_of_one_slice_and_of_several_keep_the_same_crops` — the same volume written slice by slice and in chunks of 3 (last chunk 1): equal crops.
  - `test_a_crop_not_kept_is_read_from_the_file` — equals the file crop; `read_back == 1`.
  - `test_a_crop_not_completely_written_is_read_from_the_file` — slices written to `kept` stop before the box's last slice; `crop` reads the (complete) file; `read_back == 1`.
  - `test_part_of_a_slice_is_refused` — `ValueError`.
  - `test_the_kept_crops_stay_within_the_budget` — `budget_bytes` smaller than all boxes: `kept_bytes <= budget_bytes`, a box that does not fit is skipped while a later smaller one is kept, the skipped ones read back, all crops equal the file's.
  - `test_the_copying_writer_writes_the_same_file` — file bytes equal to a write without it.

- [ ] **Step 2: Run them, expect FAIL** — `uv run pytest -q tests/test_kept_crops.py` → ImportError on `KeptCrops`.
- [ ] **Step 3: Implement `KeptCrops` and `CopyingWriter`.** Boxes stored by `(tuple(lo), tuple(hi))` of the unclipped request; each holds the clipped array and a count of slices filled.
- [ ] **Step 4: Run them, expect PASS**; then `uv run pytest -q tests/test_lazy_volume.py`.
- [ ] **Step 5: No commit** (Robert commits).

### Task 2: The list of crops the density step reads

**Files:**
- Modify: `pandorica/stitch/refine/density.py`
- Test: `tests/test_refine_density.py`

**Interfaces:**
- Produces:
  - `Probe.crop_box(points, margin_A) -> tuple[np.ndarray, np.ndarray]` (the `(lo, hi)` `crop_around` reads; `crop_around` reads through it).
  - `Probe.crop_box_for(a, b, u, v) -> tuple[np.ndarray, np.ndarray]` (`crop_for` reads through it).
  - `template_windows(probe, runs, s, seed=0) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]`: `(kind, axis points, u, v)` of every window `build_templates` draws, in draw order, whether or not its kind is full; independent of the image. It makes exactly `s.density_max_draws` draws, counting those it does not yield (a run too short for a window, a window of zero length), so it stops where the draw loop stops now. `build_templates` takes its windows from it (same draws, same result).
  - `step_box(probe, p0, p1, s) -> tuple[np.ndarray, np.ndarray] | None`: the crop `score_step` reads for the step `p0 → p1` (`None` where it reads none); `score_step` reads through the same geometry.
  - `density_crops(probe, runs, steps, s, seed=0) -> list[tuple[np.ndarray, np.ndarray]]`, in order of priority: the crops of the first `density_windows` windows of each kind, then of each step `(p0, p1)` in `steps` (always read), then of the spare windows up to `ceil(1.5 · density_windows)` per kind. It ends when `template_windows` ends (a kind with no windows, or the draw limit, never loops). Module constant `_SPARE_WINDOWS = 1.5`.

- [ ] **Step 0: Freeze the current templates** — a scratch script (`scratch-workspace/density-speed/templates_before.py`) saves `build_templates` of the test fixture's runs and `score_step` of three steps to `templates_before.npz`, before `density.py` changes.
- [ ] **Step 1: Write the failing tests**
  - `test_the_density_crops_hold_every_crop_the_step_reads` — probe over `_CountingVolume(tube_volume(...))`; `crops = density_crops(probe, runs, steps, S)`; then `build_templates` and `score_step` per step; every recorded `(lo, hi)` is in `crops`.
  - `test_spare_windows_cover_windows_lost_to_empty_data` — a volume with a zero (padding) block that rejects some windows (fewer than half): the same check.
  - `test_the_window_list_does_not_depend_on_the_image` — `template_windows` on the same runs over two different volumes: equal sequences.
  - `test_the_window_list_stops_at_the_draw_limit` — with a small `density_max_draws` (by `dataclasses.replace`) and runs of one kind only (flat): `template_windows` makes no more draws than the limit, `density_crops` ends, and every crop `build_templates` reads is in the list.
  - `test_the_joins_come_before_the_spare_windows` — in `density_crops`, every step's crop lies before the first spare window's.
- [ ] **Step 2: Run, expect FAIL** (no `density_crops`).
- [ ] **Step 3: Implement.** Move the draw loop of `build_templates` into `template_windows`; `build_templates` keeps the counts and the `density_windows` stop.
- [ ] **Step 4: Run, expect PASS**; `uv run pytest -q tests/test_refine_density.py`; the scratch script's check: templates and step scores equal `templates_before.npz` exactly.
- [ ] **Step 5: No commit.**

### Task 3: End steps in two parts

**Files:**
- Modify: `pandorica/stitch/refine/end.py`
- Test: `tests/test_refine_density.py`

**Interfaces:**
- Consumes: `density_crops`, `build_templates`, `score_step` (Task 2).
- Produces:
  - `prepare_merged(merged, rows, faces, chained, s, threshold_A, smooth_all, name_end=None) -> MergedRefine`: steps 1–5.
  - `MergedRefine.density_crops(probe) -> list[tuple[np.ndarray, np.ndarray]]`: `[]` without a join across a missing section; else `density_crops(probe, _traced_runs(chains), steps, s)` with the steps in the order and direction `_density_at_gap_joins` scores them (one helper gives both).
  - `MergedRefine.finish(density=None, density_skipped=None) -> (merged, rows, report, removed)`: step 6 and the output, exactly as `refine_merged` returns.
  - `refine_merged(...)` unchanged in signature and result: `prepare_merged(...).finish(density, density_skipped)`.

- [ ] **Step 1: Write the failing tests**
  - `test_the_end_steps_list_every_crop_their_density_step_reads` — on the gap-join fixture: `run = en.prepare_merged(...)`, `crops = run.density_crops(probe)`, `run.finish(counting probe)`: every recorded crop in `crops`; the result equals `refine_merged(...)` (rows, fields, report `to_dict`).
  - `test_no_crops_without_a_join_across_a_missing_section`.
- [ ] **Step 2: Run, expect FAIL** (no `prepare_merged`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS**; `uv run pytest -q tests/test_refine_end.py tests/test_refine_density.py tests/test_refine_geometry.py`.
- [ ] **Step 5: No commit.**

### Task 4: The export keeps the crops while it writes

**Files:**
- Modify: `pandorica/stitch/stitch.py` (`export_stitched`, `_density_probe`, `_density_log`), `pandorica/stitch/refine/end.py` (`EndReport.density_read_back: int | None = None`, log only, not in `to_dict`)
- Test: `tests/test_refine_density.py` (export section), plus the export tests already in the suite.

**Interfaces:**
- Consumes: `KeptCrops`, `CopyingWriter` (Task 1); `prepare_merged`, `MergedRefine` (Task 3).
- Produces: `_density_probe(vol_path, shape_zyx, dtype, px, downscale, on_slices, s) -> tuple[Probe | None, KeptCrops | None, str | None]` (probe, kept, reason skipped); the reasons keep their order: `vol_path is None` gives "no volume written" before the downscale test.

Order of `export_stitched` after the change:
1. Headers and formats (as now).
2. With a volume: canvas (`hc`, `wc`, `offset`), the log lines of pixel size, canvas, offset and GPU (same place in the log), `out_pts`, `grid`, `full_z`, `vol_path`; and `z_thickness[i] = n_slices[i]`, `z_origin[i] = s.origin[2]`, `on_slices[i] = True` for each section with a volume (set from the headers, which the header loop opened); a section without one keeps 0, 0.0 and False. Without a volume: as now, and `vol_path = None` (`z_origin` is set only in the volume branch: without a volume the header loop opens the first section only). The sink and the `BackgroundWriter` are not created here.
3. Microtubules: chaining, merge, orientation, single points dropped; with refining, `prepare_merged(...)` and `_density_probe(...)`; when a probe exists, `kept.keep(run.density_crops(probe))`.
4. With a volume: the sink and the `BackgroundWriter` created here, just before `with writer:` (an error in steps 1–3 must leave no `.partial` file and no thread); the warp loop, as now, writing through `CopyingWriter(writer, kept)` when `kept` exists; `written["volume"]` and its log line.
5. With refining: `run.finish(probe, skipped)`; `end_report.density_read_back = kept.read_back`; labels, fields, the graph and its log line; the rest as now.
Progress: `"merging microtubules"` at 0.0 before step 3, the warps as now, `"writing the graph"` at 0.95 before step 5.

- [ ] **Step 0: Snapshot the export before the change** — a scratch script (`scratch-workspace/density-speed/export_before.py`) runs `_export_stack` (Amira) and the same stack with MRC output (`stack_volume_type` patched to `("mrc", uint8)`), each with refining, and the four-section stack with a section without a volume; it saves the graph and removed-graph bytes, the record, the volume bytes, the log with times and paths masked, and the progress messages. After the change the same script checks all of them equal, except the progress order (expected to change as pinned below).
- [ ] **Step 1: Write the failing tests**
  - `test_the_export_reads_nothing_back_for_the_density_step` — wrap `pandorica.io.volume.open_volume_file` to record paths; `_export_stack(write_volume=True)`: the output volume's path never opened; the gap join drawn as in `test_the_export_draws_a_gap_join_along_the_volume_it_wrote`; no "read back" in the log.
  - `test_the_export_is_the_same_when_every_crop_is_read_back` — a second export with `KeptCrops.keep` patched to keep nothing: graph file bytes and record equal to the first; the log says `, N crops read back from the file` with N ≥ 1.
  - `test_the_log_lists_the_volume_before_the_graph` — `stitched volume:` before `merged graph:`.
  - `test_a_section_without_a_volume_is_placed_as_before` (a guard: it passes before the change too, and must still pass after) — a four-section stack whose section 1 has no volume, exported with refining: section 1 adds no slices, its rows keep their traced Z (its Z origin is 0) plus the slices of section 0 times the voxel size, and its rows are blended over their own Z range; sections 2 and 3 sit on the slices of sections 0 and 2 below them; the volume has the slices of sections 0, 2 and 3 only.
  - `test_the_export_s_progress_merges_before_it_warps` — the progress messages in order: "merging microtubules" (0.0), "warping s0" …, "writing volume" (0.9), "writing the graph" (0.95), "done" (1.0); and without a volume: "merging microtubules", "writing the graph", "done".
  - `test_an_mrc_export_reads_nothing_back` — `stack_volume_type` patched to `("mrc", uint8)`: the output volume is `stitched_volume.mrc`, never opened by the density step, and the result equals the same export with every crop read back.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** (the warp loop moves into a nested function `_write_volume(kept)`; nothing in it changes but the writer it hands slices to and the per-section `z_thickness`/`z_origin`/`on_slices` lines, now set in step 2).
- [ ] **Step 4: Run, expect PASS**; `uv run pytest -q` (whole suite), `flake8`, `black --check`, `ruff check`.
- [ ] **Step 5: No commit.**

### Task 5: Validation on the four stacks

- [ ] Freeze the code: copy `pandorica/` to `scratch-workspace/density-speed/code/`.
- [ ] Run the four stacks as `scratch-workspace/density-1.14.0/run_all.sh` does (`stitch --refine-tracks`, defaults), outputs to `/Volumes/Home Drive/pandorica_data/scratch-workspace/density-speed/<stack>/`, in the background, one after another.
- [ ] Compare with `output_1.14.0` (`scratch-workspace/density-speed/compare.py`): `cmp` of `stitched_spatialGraph.am` and `stitched_spatialGraph_removed.am`; the records equal byte for byte; volume SHA-256 equal to `scratch-workspace/density-speed/sha_1.14.0.txt`; the whole log equal with times and output paths masked (so the order of lines is checked); the density log line without "read back"; its time and the run's total.
- Expected: all identical; the density step at most about 2 s on every stack; Monopoles total about 585 s (1.13.0: 557 s), FemalePN about 210 s.

### Task 6: Final review and fixes

- [ ] Fresh reviewer (most capable model) on the branch's changes of this plan, with this plan, the spec, the Review Focus and the ledger's rulings. Critical and Important: one fix pass, each fix with a test that failed first, whole suite green. Minor: ledgered.

### Task 7: Docs

- [ ] `CHANGELOG.md` Unreleased block: the 📊 line's time ("the step takes 0.7–78 s, almost all of it reading the volume") replaced by the new times; one ⚡ item (the export keeps the density step's crops while it writes the volume: Monopoles 78 → N s, outputs byte-identical).
- [ ] `docs/experiments/EXP-019-density-speed.md` (Question, Setup, Result: drive latency, reads per stack, times before and after, byte-identity; Decisions; Open) and its `docs/experiments/index.yaml` entry.
- [ ] `pandorica/stitch/README.md` (density step: crops kept while the volume is written), `docs/stitch-workflow.html` (log row: the time and the crops read back), `docs/stitch-map.html` (the clean-up item), any text that says the graph is written after the volume or that the step reads the written volume back.
- [ ] Memory `release-1.14.0-density.md`; the overview page ("Track clean-up overview") time figures.

### Task 8: Production code clean-up

- [ ] Clean-up pass over the production code changed in 1.14.0 (`pandorica/`, not tests): reuse, simplification, dead code, names, docstrings; no behaviour change.
- [ ] Whole suite and lint green; repeat Task 5's run and comparison if the clean-up touched `pandorica/stitch/` or `pandorica/io/`.
