# The run report and the run log — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every stitch run leaves `stitch_report.html` (a readable page with seam pictures and
resource use) and `stitch_log.txt` (the full log, written as the run goes), also when it fails.

**Architecture:** a new package `pandorica/stitch/report/` (journal, resources, seams, view,
render, template). `run_stitch` drives a `RunJournal`; the export sends its lines to it and feeds
a `SeamKeeper` through guarded hooks; a `ResourceMonitor` thread samples memory, processor,
graphics memory and the system's per-process disk counters; the page is rendered with Jinja2
after each step, at the end and on failure.

**Tech Stack:** Python ≥ 3.11.5, numpy, OpenCV (JPEG), psutil (new), Jinja2 (new, already
installed with torch), ctypes `libproc` on macOS, plain HTML/CSS/JS in one template.

**Spec:** `docs/superpowers/specs/2026-12-13-run-report-design.md` (reviewed; rulings in the
ledger `.superpowers/sdd/2026-12-13-run-report/progress.md`)

## Global Constraints

- Run everything with the project's uv environment: `.venv/bin/python`, `uv add`, `uv sync`.
- Lint as CI does: `uv run flake8 pandorica tests scripts`, `uv run black --check pandorica tests scripts`, `uv run ruff check pandorica tests scripts`. Line length 100.
- Every user-facing sentence (page, log, terminal) in plain English, no unexplained
  abbreviations, sentence case.
- No change of any stitching result: volume, graph and removed graph byte-identical on the four
  stacks; the record differs only by `interfaces[i].image_fill`. Validation before the version
  bump (headers carry the version).
- The export alone (`export_stitched` without `log`) writes its own `stitch_log.txt` as today.
- Every report hook inside the export is guarded; the report never stops a run or changes its
  exit status, and nothing on the failure path replaces the original error.
- Files written in UTF-8.
- No git commit inside the tasks (Robert's rule); commits happen after the final review.
- Heavy validation output goes under `/Volumes/Home Drive/pandorica_data/scratch-workspace/run-report/`; never write into the input folders or any `output_*`.
- Constants: log time prefix `[H:MM:SS.s] `; sample interval 0.25 s; at most 3,000 samples;
  face slices 9; face long side ≤ 1000 px; JPEG quality 82; arrows about 18 across; free-end zone
  600 Å; extension from the point 300 Å back, at most 1000 Å, Z part ≥ 0.1; page refresh while
  running 15 s.

## Review Focus

1. An output folder that already holds an earlier run, and a new run that fails while loading:
   the earlier log and page survive as `*.previous.*`, the new log says it stopped. (Task 6.)
2. An image-only run and a graphs-only run: the page renders without ends, or without faces.
   (Tasks 4, 5.)
3. A failure inside the export after the volume writer started, and a seam keeper that raises:
   the first leaves the log and page saying where it stopped, the second only a warning, the
   volume written byte for byte as without it. (Tasks 4, 6.)
4. SIGTERM while worker processes run a cut: the run stops within seconds and says so. (Tasks 3,
   6, 7.)
5. A section name or path holding `<`, `&` or `</script>`: escaped in the page; the JSON blocks
   cannot close their script tag. (Task 5.)

---

### Task 1: Dependencies and the pool's worker list

**Files:**
- Modify: `pyproject.toml` (dependencies `psutil>=6.0`, `jinja2>=3.1`; `[tool.setuptools.package-data]` `"pandorica.stitch.report" = ["template.html"]`), `uv.lock` (by `uv sync`), `pandorica/stitch/pipeline/parallel.py`
- Test: `tests/test_parallel.py`

**Interfaces:**
- Produces: `CutPool.worker_pids() -> list[int]`: the live pids of the executor's processes; `[]` for the serial pool and when the executor's table is gone (`_processes` is `None` after shutdown).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_running_pool_lists_its_worker_processes():
    with cut_pool(2) as pool:
        pool.map(_square, [(1,), (2,), (3,)])     # module-level task
        pids = pool.worker_pids()
    assert 1 <= len(pids) <= 2 and os.getpid() not in pids

def test_the_serial_pool_and_a_closed_pool_list_none():
    assert SERIAL.worker_pids() == []
    # after leaving cut_pool(2): the pool object's worker_pids() == []
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_parallel.py -q` — Expected: the two tests FAIL (no method).
- [ ] **Step 3: Implement**; add the dependencies and package data; `uv sync`.
- [ ] **Step 4: Run** the same command — Expected: PASS.

### Task 2: Resource monitor

**Files:**
- Create: `pandorica/stitch/report/__init__.py`, `pandorica/stitch/report/resources.py`
- Test: `tests/test_report_resources.py`

**Interfaces:**
- Consumes: `pids: Callable[[], list[int]]` (Task 1's `worker_pids`).
- Produces: `ResourceMonitor(pids=lambda: [], device="cpu", output_dir=None, interval=0.25, max_samples=3000)`; `start()`, `stop()` (idempotent, never raises), context manager; `sample_now()`; `set_pids(pids)`; `samples: list[dict]` with `t, mem, cpu_s, gpu, read, written` (`t` seconds from `start()`, `gpu` `None` when not measured); `summary() -> dict` with `peak_mem, peak_t, cpu_s, wall_s, cores, ram, gpu_peak, read, written, drive_free, own_cpu_s`; `per_step(steps: list[tuple[str, float, float]]) -> list[dict]` (`mem, cores, read, written, gpu`); `series() -> dict` of equal-length lists `t, mem, cores, read, write, gpu` (rates over 1 s, MB/s for the disk, GB for memory).
- Produces: `process_io(pid) -> tuple[int, int] | None` (bytes read, written; macOS `proc_pid_rusage` `RUSAGE_INFO_V2` through ctypes, elsewhere `psutil.Process(pid).io_counters()`), `process_memory(pid) -> int | None` (macOS physical footprint, elsewhere resident size).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_busy_second_shows_about_one_core():          # summary()["cpu_s"] >= 0.8
def test_memory_is_measured():                         # summary()["peak_mem"] > 10 MB
def test_bytes_written_by_this_process_are_counted(tmp_path):
    # write 20 MB and os.fsync inside the run: summary()["written"] >= 20 MB (skip if
    # process_io(os.getpid()) is None on this system)
def test_a_child_process_s_reads_and_time_are_counted(tmp_path):
    # pids=lambda: [child.pid] of a subprocess burning 0.5 s: cpu_s grows by >= 0.4
def test_a_long_run_keeps_at_most_max_samples():       # max_samples=20, interval=0.005, 0.5 s
def test_sample_now_marks_step_boundaries_exactly():
    # per_step on steps whose ends are sample_now() times splits the written bytes as written
def test_no_graphics_card_is_queried_on_the_processor(monkeypatch)   # gpu_peak is None
def test_a_failing_sample_is_skipped_and_stop_never_raises(monkeypatch, tmp_path):
    # process_io patched to raise; output_dir that does not exist: stop() returns, summary works
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_report_resources.py -q` — Expected: FAIL (no module).
- [ ] **Step 3: Implement.** Per-pid `psutil.Process` cached; a vanished pid keeps its last values; the thread's own processor time from `time.thread_time()` inside it.
- [ ] **Step 4: Run** — Expected: PASS.

### Task 3: Run journal

**Files:**
- Create: `pandorica/stitch/report/journal.py`
- Test: `tests/test_report_journal.py`

**Interfaces:**
- Produces: `RunJournal(terminal: Callable[[str], None], dev: bool = False, clock=time.perf_counter)`; `open(folder: str)` (renames an existing `stitch_log.txt` / `stitch_report.html` to `stitch_log.previous.txt` / `stitch_report.previous.html`, writes held lines; idempotent); `say`, `detail`, `clean`, `warn`, `export_line` (each takes a message, split at line breaks); `hold_terminal()` context manager (terminal lines kept until it ends); `step(key, title)` context manager, `begin(key, title)`, `end()`; `steps: list[Step]` (`key, title, start, end`; seconds from creation; `end` `None` while running); `current_step()`; `warnings: list[str]`; `facts: dict`; `monitor` (optional, gets `sample_now()` at step boundaries); `on_change: Callable[[], None] | None` (called when a step ends; an exception in it becomes one `warn` line); `fail(exc: BaseException)`; `finish()` (deletes the `*.previous.*` files); `close()`; `status` in `{"running", "finished", "failed", "stopped by the user", "stopped by the system"}`; `started_at` (wall-clock time).
- Produces: `strip_time(line: str) -> str`; `class RunTerminated(BaseException)`; `terminate_raises(forward: Callable[[], list[int]])` context manager: installs a SIGTERM handler only in the main thread and only when the current handler is `SIG_DFL`; the handler sends SIGTERM to `forward()`'s pids and raises `RunTerminated`; `journal.fail` ignores SIGTERM while it writes; the old handler is restored on exit.

- [ ] **Step 1: Write the failing tests**

```python
def test_lines_before_the_folder_exists_are_written_when_it_opens(tmp_path)
def test_each_line_is_on_disk_as_soon_as_it_is_logged(tmp_path)
def test_every_line_after_the_banner_starts_with_the_time()   # r"^\[\d:\d\d:\d\d\.\d\] "
def test_a_message_with_line_breaks_becomes_several_timed_lines()
def test_detail_and_export_lines_reach_the_terminal_only_with_dev()
def test_held_terminal_lines_come_out_when_the_hold_ends()
def test_a_step_records_its_times_samples_and_calls_on_change()
def test_begin_and_end_mark_a_step_from_a_callback()
def test_a_failing_on_change_becomes_a_warning_not_an_error()
def test_an_earlier_run_s_files_become_previous_and_go_when_this_run_finishes(tmp_path)
def test_fail_writes_where_the_run_stopped_and_the_traceback(tmp_path)
    # in step("export", "Export"): fail(ValueError("boom")) -> "--- Stopped ---", "Export",
    # "ValueError: boom", "Traceback"; status == "failed"
def test_ctrl_c_and_sigterm_have_their_own_status()
def test_sigterm_becomes_run_terminated_and_reaches_the_workers(tmp_path):
    # subprocess (skip on Windows): a sleeping grandchild pid given as forward(); SIGTERM to the
    # child -> it prints "RunTerminated"; the grandchild is gone
def test_a_host_s_own_sigterm_handler_is_left_alone()
def test_outside_the_main_thread_no_handler_is_installed()
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_report_journal.py -q` — Expected: FAIL (no module).
- [ ] **Step 3: Implement**; `open(..., "w", encoding="utf-8", buffering=1)`.
- [ ] **Step 4: Run** — Expected: PASS.

### Task 4: Seam keeper and the export's hooks

**Files:**
- Create: `pandorica/stitch/report/seams.py`
- Modify: `pandorica/io/_raw.py` (`CopyingWriter(writer, *taps)`), `pandorica/stitch/stitch.py` (`export_stitched` arguments `log`, `warn`, `seams`, `interface_fill`; one `_log` that splits lines and calls `log` or keeps the list; the clean-up header line; the guarded hooks; cut planes; `write_stitch_record(..., interface_fill=...)`; the export's own log file in UTF-8), `pandorica/stitch/cli.py` (remove `_end_lines`)
- Test: `tests/test_report_seams.py`, `tests/test_export_writing.py`, `tests/test_kept_crops.py`

**Interfaces:**
- Produces: `SeamKeeper(names: Sequence[str], face_slices=9, max_side=1000)` with `begin(shape_zyx, block_starts, dtype)`, `write(buf)`, `keep_field(k, field, x_step, y_step)`, `keep_joins(points [N, 4] id,x,y,z Å, section [N], cut_z_A)`, `keep_graph(points, section, piece, traced, removed_sections)`, `section_counts() -> list[dict]` (`neighbour, skip, none, removed`), `graph_numbers() -> dict` (`filaments, points, across, through_all`), `seam_data() -> dict` (`w, h, seams: [ {label, lower, upper, a, b, pairs [[x1,y1,x2,y2,dist_A]], ends_a, ends_b, arrows [[x,y,dx,dy]], arrow_gain, arrow_max, warp_median_A, warp_max_A, dist_median_A, dist_p90_A, hist, over} ]`), `enabled` (False after a guarded failure), `seconds` (time spent in it).
- Produces: `export_stitched(..., log=None, warn=None, seams=None, interface_fill=None)`; record `interfaces[i]["image_fill"]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_face_is_the_mean_of_its_outermost_slices():
    # begin((24, 40, 80), [0, 12], uint8); slices of value = Z index written in chunks;
    # decoded "a" of cut 0 ~ normalised mean(3..11), "b" ~ mean(12..20)
def test_faces_of_a_float16_volume_are_taken()
def test_uncovered_canvas_stays_black()
def test_the_extended_ends_give_the_distance_at_the_cut()     # ± 1 Å
def test_an_end_past_the_plane_or_far_or_flat_uses_the_end_point()
def test_free_ends_are_traced_ends_within_600_A_of_the_cut()
def test_section_counts_use_traced_rows_and_removed_sections()
    # a skip join whose added rows lie in section k+1 still counts as "skip"
def test_arrows_lie_inside_the_covered_face_only()
def test_without_a_volume_seams_have_ends_and_no_pictures()
def test_copying_writer_feeds_every_tap_a_read_only_view()          # tests/test_kept_crops.py
def test_with_a_log_the_export_sends_its_lines_and_writes_no_log(tmp_path, monkeypatch):
    # _export_stack (tests/test_refine_density.py) with log=lines.append, write_volume=True:
    # no stitch_log.txt; lines hold "stitched volume:", "merged graph:",
    # "--- Track clean-up after the joins ---"; no line holds "\n"
def test_the_export_alone_still_writes_its_log(tmp_path, monkeypatch)
def test_the_inverse_warning_goes_to_warn(tmp_path, monkeypatch):
    # stitch._SliceInverse replaced by a subclass whose converged stays False; warps from
    # tests/test_export_inverse._Field so the inverse runs: warn got "did not converge"
def test_the_record_names_each_cut_s_image_fill(tmp_path, monkeypatch)
def test_the_export_feeds_the_seam_keeper(tmp_path, monkeypatch):
    # warps=[_Field(w0), _Field(w1)]: two cuts with faces, fields, at least one joined pair
def test_a_seam_keeper_that_raises_changes_nothing_but_a_warning(tmp_path, monkeypatch):
    # SeamKeeper.write patched to raise: volume bytes equal a run without seams; one warning;
    # seams.enabled is False
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_report_seams.py tests/test_export_writing.py tests/test_kept_crops.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** (shrink factor `ceil(max(ny, nx) / max_side)`; `cv2.resize(..., INTER_AREA)` on float32; JPEG by `cv2.imencode`). Cut planes: with a volume `(z_off[k+1] - 0.5) * px`; without, midway between the export's `faces[k][1]` and `faces[k+1][0]`.
- [ ] **Step 4: Run** the three files, then `.venv/bin/python -m pytest -q tests/test_refine_density.py tests/test_refine_end.py tests/test_export_*.py tests/test_kept_crops.py` — Expected: PASS.

### Task 5: The page (view, render, template)

**Files:**
- Create: `pandorica/stitch/report/view.py`, `pandorica/stitch/report/render.py`, `pandorica/stitch/report/template.html` (a rewrite of `scratch-workspace/report-mockup/template.html`: its look, controls and scripts; every number and sentence from the view; no mock banner)
- Test: `tests/test_report_page.py`

**Interfaces:**
- Consumes: `RunJournal` (steps, warnings, facts, status, started_at), `ResourceMonitor` (summary, per_step, series), `SeamKeeper` (seam_data, section_counts, graph_numbers), the record dict (or `None`), the written paths, the output folder.
- Produces: `build_view(journal, monitor=None, seams=None, record=None, written=None, folder=None) -> dict`; `render_page(view: dict) -> str`; `write_page(path: str, view: dict) -> None` (temporary file in the same folder + `os.replace`).
- Facts `run_stitch` puts in `journal.facts` (Task 6): `stack`, `sections` (`name, mts, describe`), `mode`, `cuts` (per cut: `label, chained, match_frac, warp_ok, coarse_deg, flagged, pairs, guard, image_fill`), `rescues`, `scale_gates`, `load_errors`, `settings`, `environment`, `image_lines`, `poses`, `clean_up` (start and end lines), `outputs`.

- [ ] **Step 1: Write the failing tests** (fabricated journal, monitor and keeper stand-ins)

```python
def test_a_finished_run_shows_its_verdict_and_counts()
    # 4 chained cuts, 4 weak gap joins, 1 refusal -> "All 4 cuts joined.", "2 things to check"
def test_a_flagged_rotation_the_microtubules_confirmed_is_checked_not_to_check()
def test_a_cut_not_joined_is_to_check()
def test_an_image_only_run_says_cuts_aligned_from_the_images()
def test_a_running_page_refreshes_names_the_step_and_its_update_time()
def test_a_failed_page_says_where_it_stopped_and_lists_only_this_run_s_files(tmp_path)
def test_names_are_escaped_and_json_cannot_close_its_script()
def test_a_page_without_seams_or_resources_has_no_such_sections()
def test_one_section_has_no_cuts_or_seams()
def test_every_number_in_the_graph_section_comes_from_the_keeper()
def test_the_page_is_written_whole(tmp_path)        # no temporary file left
def test_the_template_is_shipped_with_the_package()
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_report_page.py -q` — Expected: FAIL (no module).
- [ ] **Step 3: Implement.** Jinja2 `Environment(autoescape=True, undefined=StrictUndefined)`, template through `importlib.resources`, script data with `|tojson`. Verdict rules as the spec's list.
- [ ] **Step 4: Run** — Expected: PASS.

### Task 6: `run_stitch` with the journal, the monitor, the seams and the page; the command line

**Files:**
- Modify: `pandorica/stitch/cli.py`, `pandorica/cli.py`, `pandorica/stitch/dataset.py` (`Dataset.load_errors`)
- Test: `tests/test_report_run.py`, `tests/test_dataset_formats.py`; update `tests/test_cli_refine.py` (lines through `strip_time`)

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `run_stitch` (same signature) writing `stitch_log.txt` and `stitch_report.html`; `written["page"]`; `Dataset.load_errors: list[str]`.

- [ ] **Step 1: Write the failing tests** (on `_graph_stack` from `tests/test_cli_refine.py`, `workers=1`, `use_gpu=False`, unless noted)

```python
def test_a_run_writes_the_page_and_the_log(tmp_path)
    # page holds "All 2 cuts joined."; written["page"]; timed log lines; "--- Export ---",
    # "merged graph:", "--- Resources ---"; written["report"] is still the log text
def test_the_settings_list_every_run_stitch_argument(tmp_path)
def test_the_log_names_pairs_per_cut_and_the_worker_processes(tmp_path)
def test_the_default_terminal_view_gets_no_new_lines(tmp_path)
def test_a_failing_step_leaves_a_log_and_a_page_and_raises(tmp_path, monkeypatch)
    # stitch_sections patched to raise RuntimeError("boom")
def test_ctrl_c_is_written_down_and_raised(tmp_path, monkeypatch)
def test_a_failed_rerun_keeps_the_earlier_run_s_log_as_previous(tmp_path, monkeypatch)
    # out/ holds an old stitch_log.txt; load_dataset patched to raise ValueError
def test_a_graph_that_cannot_be_read_is_kept_as_a_load_error(tmp_path)   # dataset test
def test_load_errors_become_warnings_and_items_to_check(tmp_path, monkeypatch)
    # _memory_stack-style Dataset with load_errors=["sec02_spatialGraph.am: bad"]
def test_method_mi_says_the_rotation_step_uses_ncc(tmp_path, monkeypatch)
def test_some_sections_without_a_volume_are_named(tmp_path, monkeypatch)
def test_a_page_that_cannot_be_built_does_not_stop_the_run(tmp_path, monkeypatch)
def test_the_command_exits_143_when_terminated(monkeypatch, tmp_path)
def test_the_done_panel_names_the_page(monkeypatch, tmp_path)
```

- [ ] **Step 2: Run**: `.venv/bin/python -m pytest tests/test_report_run.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement.** Journal and monitor first; `journal.open(out)` at once when `out` exists, else right after `makedirs`; the body inside `terminate_raises(pool pids)` and `try`/`except BaseException` (`journal.fail`, page rebuilt, monitor stopped, re-raise); steps `load`, `clean-up before the joins`, `rotation and shift from the images` / `pose solve from the microtubules` / `image-only poses`, `microtubule warp`, `image fill`, `export` (sub-steps from the progress messages), `report`; `monitor.set_pids(pool.worker_pids)` inside the pool; `journal.facts` filled as each part finishes; `on_change` rebuilds the page; the export's terminal lines held during the progress bar. CLI: `RunTerminated` → panel "stopped by the system", exit 143; the done panel lists `page`.
- [ ] **Step 4: Run**: `.venv/bin/python -m pytest tests/test_report_run.py tests/test_cli_refine.py tests/test_cli_options.py tests/test_entry.py tests/test_parallel.py tests/test_dataset_formats.py -q` — Expected: PASS; then `.venv/bin/python -m pytest -q` — Expected: all pass; then the three lint commands — Expected: clean.

### Task 7: Validation on the four stacks

**Files:**
- Create: `scratch-workspace/run-report/validate.py` (scratch), `docs/experiments/EXP-020-run-report.md` and its `index.yaml` entry

- [ ] **Step 1:** Run each stack with `--refine-tracks` into `/Volumes/Home Drive/pandorica_data/scratch-workspace/run-report/<stack>`, one at a time, with the code before the version bump.
- [ ] **Step 2:** Compare with `output_1.14.0`: volume SHA-256, graph and removed graph bytes equal; record equal after dropping `pandorica_version` and `interfaces[i].image_fill`. Expected: equal on four stacks.
- [ ] **Step 3:** From each log's Resources block: seam keeper time under 1 % of the export, sampling thread under 0.1 % of the run; run times beside EXP-019 run2 (59.9, 67.4, 213.1, 586.7 s).
- [ ] **Step 4:** Look at each page (local server, browser screenshots, light and dark).
- [ ] **Step 5:** FemalePN with `kill -TERM` during the image fill, and again during the export. Expected each time: exit 143 within a few seconds, the log ends with `--- Stopped ---` naming the step, the page says "Did not finish", no `*.partial` file left, no worker process left.
- [ ] **Step 6:** `uv build --wheel -o <scratch>`; `unzip -l` lists `pandorica/stitch/report/template.html`.
- [ ] **Step 7:** Write EXP-020; delete the scratch outputs on the data drive.

### After the tasks (Robert's release flow, not part of the build)

Final whole-branch review by a fresh agent → one fix pass → version 1.14.1 (`pandorica/_version.py`, `scripts/sync_version.py`, CITATION `date-released`), CHANGELOG block `1.14.1 (2026-12-13)` with "1.14.0 was not released: its changes are part of 1.14.1" → commit and push → docs (README, stitcher README and HOW_IT_WORKS, docs/SDLC.md, docs/stitch-workflow.html, docs/stitch-map.html) → production scan → commit and push → PR #49 title and text updated.
