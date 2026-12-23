# Sharing a case (`--share`), replay and bench — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pandorica stitch --share` asks for agreement to the data-sharing terms, saves a case
bundle (a ZIP of the graphs, the image pieces the run read and margins around them) and opens
the upload form; `pandorica replay` reruns a bundle exactly without the volumes; `pandorica
bench` reruns a folder of bundles; `pandorica truth` turns seam-inspector marks into a truth
file; the seam inspector opens a bundle.

**Architecture:** a recorder behind `open_volume_file` copies what the image steps read; taps
on the export's own slice reads cut the full-resolution boxes and a quarter-resolution copy;
pieces are Zarr version 2 arrays written by our own code into an uncompressed ZIP. A replay
puts a stand-in volume behind the same function and runs the export "as if" writing the volume,
with the density blocks served from the bundle. A stitched-box builder shares the export's
per-slice warp code.

**Tech Stack:** Python 3.11+, numpy, scipy, Rich, click, zipfile/json (standard library). No
new runtime dependency.

**Spec:** `docs/superpowers/specs/2026-12-14-share-case-bundle-design.md` (read it whole before
any task; it is the authority).

## Global Constraints

- Project-local uv environment: `uv run pytest …`; never conda or a global Python.
- Lint as CI does: `uv run flake8 pandorica tests scripts`, `uv run black --check pandorica tests scripts`, `uv run ruff check pandorica tests scripts`.
- No new runtime dependency in `pyproject.toml`.
- Every new file starts with the repository's five-line licence header (copy it from `pandorica/stitch/report/seams.py`).
- `pandorica/stitch/cli.py` keeps real annotations (no `from __future__ import annotations`): the command-line options are built from them.
- A run without `--share` writes the same bytes as before (volume, graphs, record). A failure inside sharing code never fails a run: it turns sharing off with one warning `the case bundle was left out: <Type>: <message>`.
- `stitch_record.json` never gains a share field.
- Tests never open a browser, never open a window, never read `/Volumes/Home Drive`.
- User-facing text in plain English as the spec words it; the terms are copied word for word from the spec ("The terms").
- **No commits before Task 12** (Robert: "Never create a Git commit. I make all commits."; his
  "commit and push same branch" covers the release commits only). Work stays in the working tree
  of `release/1.14.0`. Each task ends with a snapshot instead of a commit:
  `rsync -a --delete pandorica tests scratch-workspace/share-build/snap_<N>/` (Task 10: of
  `napari_general/src`, `tests`, `pyproject.toml` to `snap_10/`); the task's diff for review is
  `diff -ruN scratch-workspace/share-build/snap_<N-1> <the same folders now>` (`snap_0` is taken
  before Task 1).
- Bundles from users are untrusted: entries are read by names checked against the manifest
  (never extracted by their own path), `.npy` files with `np.load(allow_pickle=False)`, every
  `.zarray` checked (Zarr format 2, no compressor, a numeric type from `u1 i1 u2 i2 f2 f4`,
  three positive dimensions, chunks no larger than 64 MiB).

## Review Focus

1. `--share` with standard input not a terminal (a cluster job): no prompt, no hang, one line, run without sharing. Test in Task 1.
2. `--share` with `--downscale 2`: the `full` boxes are left out with a manifest note, the replay still matches. Test in Task 5.
3. An IMOD stack (MRC volumes, `.mod` models) with `--share`: the bundle holds the Amira copy of the stitched graph with `SectionIdx`. Test in Task 4.
4. A run that fails during the export with `--share`: a finished ZIP with `"status": "failed"`, no `.partial` left; SIGTERM leaves no ZIP. Test in Task 5.
5. A bundle over its budget: pieces dropped in the spec's order, each with a note. Test in Task 4.

---

### Task 1: Terms, the prompt, the browser and the flag

**Files:**
- Create: `pandorica/share/__init__.py`, `pandorica/share/errors.py`, `pandorica/share/terms.py`, `pandorica/share/browser.py`
- Modify: `pandorica/stitch/cli.py` (`run_stitch` signature and docstring), `pandorica/cli.py` (`_stitch_callback`, `_summary_panel`)
- Test: `tests/test_share_terms.py`, `tests/test_share_browser.py`

**Interfaces:**
- Produces:
  - `pandorica.share.errors.MissingBundleData(LookupError)` with attributes `section: str | None`, `what: str`; `str()` is the full message.
  - `pandorica.share.terms`: `TERMS_VERSION = 1`, `UPLOAD_FORM_URL = ""`, `CONTACT = ""`, `available() -> bool`, `terms_text() -> str`, `terms_panel() -> rich.panel.Panel`, `Consent` (frozen dataclass: `terms_version: int`, `answer: str`, `agreed_at: str`; `to_dict() -> dict`), `ask(console, stdin=None) -> Consent | None`.
  - `pandorica.share.browser`: `has_desktop(env=None, system=None) -> bool`, `open_form(url, opener=None) -> bool`.
  - `run_stitch(..., share: bool = False, share_consent=None, replay=None, log=print)`: `share_consent` and `replay` without annotations (not command-line options); Task 1 only stores them in `args`; later tasks use them.
  - `_summary_panel` shows `written["bundle"]`, `written["bundle_bytes"]` (as MB) and `written["upload"]` when present, after `log`.

**Also (plan review):**
- `ask` prompts only when standard input *and* standard output are terminals, the process is in
  the terminal's foreground (POSIX: `os.tcgetpgrp(stdin.fileno()) == os.getpgrp()`), and
  `sys.stdin` is not `None`; otherwise the "needs an answer typed in a terminal" line. The
  question is flushed before reading.
- The log's Settings block: `share` is printed as `share          : yes (terms version 1, agreed
  2026-12-14 09:12)` or `no`; `share_consent` and `replay` are not printed (a replay prints
  `replay         : <bundle file name>`). Update
  `tests/test_report_run.py::test_the_settings_list_every_run_stitch_argument` to the annotated
  parameters.
- The browser opens after the done panel is printed, from a daemon thread; the command waits at
  most 5 s for it (`webbrowser.GenericBrowser` waits for the browser to exit).

- [ ] **Step 1: Write the failing tests**

```python
def test_the_panel_holds_the_terms_word_for_word():  # render at width 80 into a string
    text = render(terms_panel())
    for lead, _ in TERMS: assert lead in text
    assert "PolyForm Noncommercial 1.0.0" in text and "Czech law applies." in text

def test_the_panel_fills_the_console_width():  # widths 60 and 140: every border line == width

@pytest.mark.parametrize("answers, agreed", [(["y"], True), (["YES "], True), (["no"], False),
    (["n"], False), (["maybe", "y"], True), ([""], False)])
def test_ask_takes_y_yes_n_no_and_asks_again(answers, agreed):  # fake tty stdin
    consent = ask(console, stdin=FakeTty(answers))
    assert (consent is not None) == agreed
    if agreed: assert consent.terms_version == 1 and consent.answer == "yes"

def test_end_of_input_declines():                       # FakeTty raises EOFError -> None
def test_without_a_terminal_there_is_no_prompt_and_one_line():  # isatty False -> None, the
    # console output is exactly the spec's line and holds no panel border
@pytest.mark.parametrize("case", ["stdout redirected", "background job", "stdin is None"])
def test_no_prompt_when_the_answer_could_not_be_seen_or_typed(case, monkeypatch):
def test_terms_text_is_plain_and_names_the_contact(monkeypatch):  # CONTACT set -> in text,
    # no Rich markup, the version line first

@pytest.mark.parametrize("system, env, desktop", [
    ("Darwin", {}, True), ("Darwin", {"SSH_TTY": "/dev/ttys001"}, False),
    ("Windows", {}, True), ("Linux", {}, False), ("Linux", {"DISPLAY": ":0"}, True),
    ("Linux", {"WAYLAND_DISPLAY": "w", "SSH_CONNECTION": "x"}, False)])
def test_has_desktop(system, env, desktop):
def test_open_form_does_not_wait_for_a_browser_that_never_returns():  # opener blocks
    # forever -> open_form returns within 6 s
def test_open_form_refuses_text_browsers():  # opener whose get() returns a controller named
    # "lynx" -> False and nothing opened; a GUI controller -> True, opened once with new=2

def test_share_is_a_flag_and_consent_and_replay_are_not_options():  # --share/--no-share in
    # `pandorica stitch --help`; no --share-consent, no --replay
def test_share_when_not_set_up_says_so_and_runs_without(monkeypatch, tmp_path):
    # UPLOAD_FORM_URL = "" -> CliRunner output holds the spec's "not available" line and
    # run_stitch got share=False
def test_the_stitch_command_asks_before_the_startup_panel(monkeypatch):
    # available() True, ask patched to record order -> ask before _startup_panel;
    # declined -> run_stitch(share=False)
def test_ctrl_c_at_the_prompt_is_the_aborted_panel_and_exit_130(monkeypatch):
def test_the_done_panel_shows_the_bundle_size_and_upload():
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_share_terms.py tests/test_share_browser.py -q`
Expected: errors on importing `pandorica.share`.

- [ ] **Step 3: Implement**

Text and layout from the spec ("What the user sees", "The terms"); `ask` reads lines with
`stdin.readline()` (EOF: empty string with no newline, or `EOFError`) and checks
`stdin.isatty()`; `sys.stdin` by default. The CLI asks inside the same `try` that maps
`KeyboardInterrupt` to the aborted panel. When agreed, the CLI calls
`run_stitch(share=True, share_consent=consent, ...)`.

- [ ] **Step 4: Run the tests and the whole suite**

Run: `uv run pytest -q`
Expected: all pass (1069 + the new ones; 3 skipped).

- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 2: Arrays in a ZIP and the bundle file

**Files:**
- Create: `pandorica/share/store.py`, `pandorica/share/bundle.py`
- Test: `tests/test_share_store.py`, `tests/test_share_bundle.py`

**Interfaces:**
- Consumes: `MissingBundleData`, `Consent`, `terms_text` (Task 1).
- Produces:
  - `store.CHUNKS_PLANE = (1, 256, 256)`, `store.CHUNKS_FULL = (16, 64, 64)`.
  - `store.ArrayWriter(zf, name, shape, chunks, dtype, attrs=None)`: `write_chunk(index, block)` (block = one whole chunk; edge chunks are given padded to the chunk shape with 0), `write_region(lo_zyx, data)` (only for arrays whose chunks it fills completely: used for plane arrays, one plane at a time; chunks past the array's edge are padded with 0 by `write_region` itself), `nbytes`, `chunks_written`, `close()` (writes `.zarray` as Zarr version 2: `zarr_format` 2, `compressor` null, `fill_value` 0, `order` "C", `filters` null, `dimension_separator` "."; and `.zattrs`). A chunk is never written twice.
  - `store.ArrayReader(zf, name)`: `shape`, `dtype`, `chunks`, `attrs`, `has_chunk(index) -> bool`, `read(lo, hi) -> ndarray` (raises `MissingBundleData` naming the array and the missing chunk index ranges), `read_lenient(lo, hi) -> (ndarray, coverage: bool ndarray)`.
  - `bundle.BUNDLE_FORMAT = 1`, `bundle.BUNDLE_BUDGET_BYTES = 8_000_000_000`, `bundle.redact_home(text) -> str`: the user's home folder (`os.path.expanduser("~")` and its real path) replaced by `~` in every written form: `/`, `\`, JSON's `\\`, forward slashes on Windows, case-insensitive on Windows; only at path boundaries (`/Users/jane2` is not `/Users/jane`).
  - `bundle.BundleWriter(path, consent)`: writes `<path>.partial` with `ZIP_STORED` and zip64; `array(name, shape, chunks, dtype, attrs=None) -> ArrayWriter`; `add_bytes(name, data)`, `add_text(name, text, redact=True)`, `add_file(name, src, redact=False)`; `note(text)`; `manifest` (dict, filled by callers); `size_by_kind` (dict kind -> bytes; arrays register their kind through `attrs["kind"]`); `finish(status) -> int` (writes `manifest.json`, `terms.txt`, `README.txt`, closes all arrays, renames to `path`, returns bytes); `abort()` (closes and deletes the partial).
  - `bundle.Bundle(path)` (context manager): `manifest`, `names()`, `read_bytes(name)`, `array(name) -> ArrayReader`, `close()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_written_array_reads_back_box_by_box(tmp_path):  # 3-D random uint16, chunks
    # (4, 8, 8), every chunk written -> read(lo, hi) equals the source for 20 random boxes
def test_edge_chunks_are_stored_whole_as_zarr_wants(tmp_path):  # shape (5, 9, 9), chunks
    # (4, 8, 8): the stored edge chunk file has 4*8*8 values
def test_the_zarray_is_zarr_version_2_without_compression(tmp_path):  # json equals spec
def test_a_missing_chunk_raises_naming_the_array_and_the_chunk(tmp_path):
    with pytest.raises(MissingBundleData, match=r"volumes/sec01/full.*chunk"): ...
def test_lenient_reads_fill_zero_and_return_the_coverage(tmp_path):
def test_a_chunk_written_twice_is_refused(tmp_path):
def test_the_bundle_appears_only_when_finished(tmp_path):  # .partial during, renamed after
def test_abort_leaves_nothing(tmp_path):
def test_the_manifest_holds_the_consent_and_the_status(tmp_path):
def test_text_copies_replace_the_home_folder(tmp_path, monkeypatch):  # HOME=tmp_path/home
@pytest.mark.parametrize("form", ["C:\\Users\\Jane\\data", "C:\\\\Users\\\\Jane", "C:/Users/Jane/x",
    "c:\\users\\jane\\x"])
def test_windows_home_forms_are_replaced_and_a_longer_name_is_not(form):
def test_a_crafted_zarray_is_refused(tmp_path):  # object dtype, a compressor, chunks of 1 GiB
def test_terms_txt_is_the_agreed_text(tmp_path):
def test_entries_are_stored_uncompressed(tmp_path):  # every ZipInfo.compress_type == ZIP_STORED
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_share_store.py tests/test_share_bundle.py -q`
Expected: import errors.

- [ ] **Step 3: Implement** (`README.txt` text: what each top-level entry holds, per the spec's table, and that the arrays open with any Zarr version 2 reader.)

- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass.

- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 3: The read recorder

**Files:**
- Create: `pandorica/share/capture.py` (recorder part)
- Modify: `pandorica/io/volume.py` (`open_volume_file`: the recording hook and, for Task 6, an overlay registry)
- Test: `tests/test_share_recorder.py`

**Interfaces:**
- Consumes: `BundleWriter.array`, `CHUNKS_PLANE` (Task 2).
- Produces:
  - In `pandorica/io/volume.py`: `recording(recorder)` (context manager; nested use refused), `volume_overlay(resolver)` (context manager; `resolver(path, downscale) -> object | None` is asked first by `open_volume_file`; used by Task 6). `open_volume_file` behaviour is unchanged when neither is installed.
  - `capture.header_attributes(reader) -> dict`: JSON-safe copies of `format`, `dtype` (as `numpy.dtype.str`), full-resolution shape (`dims` when the reader has it, else `shape` × downscale undone from the file), `pixel_size`, `origin`, and when present `dims`, `spacing`, `imod_origin`, `tilt_angles`, `flipped_rows`, `physical_size`.
  - `capture.header_stub(path, reader) -> bytes` per the spec's `inputs/` row.
  - `capture.RecordingVolume(reader, path, downscale, recorder)`: every attribute forwarded; `__getitem__(int | slice)` returns exactly what the reader returns and reports `recorder.on_read(path, downscale, ks, planes)` with `ks` the decimated indices read; `__len__`, `__array__` as the reader's.
  - `capture.ReadRecorder(writer, section_of_path: dict[str, str])`: `on_open(path, downscale, reader)` (headers kept at the first open, in `headers[path]`), `on_read(...)`; `phase` is `"image"` or `"export"`; in `"image"` each plane goes once into array `volumes/<section>/read_d<d>` (shape = the decimated volume, `CHUNKS_PLANE`, kind `read`); in `"export"` planes go to every object in `taps` (`tap.planes(section, downscale, ks, planes)`) and are not stored.

**Also (plan review):**
- A path not in `section_of_path` (the stitched volume read back by `KeptCrops`, the written
  volume described at the end) gets the plain reader, never a `RecordingVolume`.
- Every recorder callback runs inside a guard owned by the share session: an exception turns
  sharing off with the one warning, aborts the writer (the `.partial` is deleted) and returns
  normally to the reader's caller.
- Full-resolution header attributes come from opening the file again at downscale 1 (headers
  only), not from the decimated shape.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_recording_volume_reads_what_the_reader_reads(tmp_path):  # make_mrc 9x40x40;
    # vol[3], vol[:2], vol[-2:] equal the plain reader's, at downscale 1 and 2
def test_the_image_planes_are_stored_once_at_their_downscale(tmp_path):  # read [-5:] twice
    # at d=2 -> read_d2 holds 5 planes, chunks_written == 5 * chunks per plane
def test_export_planes_go_to_the_taps_and_are_not_stored(tmp_path):
def test_headers_are_kept_at_the_first_open(tmp_path):  # MRC: dims, spacing, imod_origin,
    # tilt_angles, pixel_size; Amira: pixel_size, origin, physical_size
def test_header_stub_of_an_amira_file_is_its_header_only(tmp_path):  # ends before the data
def test_header_stub_of_an_mrc_file_is_1024_bytes_plus_extended(tmp_path):
def test_without_a_recorder_open_volume_file_is_unchanged(tmp_path):  # type(...) is the
    # format's reader class
def test_an_overlay_answers_first(tmp_path):
def test_a_volume_that_is_not_a_section_is_not_recorded(tmp_path):
def test_a_recorder_that_fails_turns_sharing_off_and_the_read_succeeds(tmp_path):
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_share_recorder.py -q`, import errors.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 4: The export's share hooks, the box planner, the taps and the geometry

**Files:**
- Create: `pandorica/share/_demo.py` (`make_demo_stack`, see Task 5; this task needs it first: the basic stack, without the gap-join assertion Task 5 adds)
- Modify: `pandorica/share/capture.py` (planner, taps, `ExportGeometry`, `ShareHooks`), `pandorica/stitch/stitch.py` (`export_stitched(..., share=None)`; calls through a `_share(hook, *args)` guard like `_seam`), `pandorica/io/_raw.py` (`KeptCrops(on_crop=None)`: called with `(lo, block)` for every block `crop` returns, kept or read back)
- Test: `tests/test_share_capture.py`

**Interfaces:**
- Consumes: Task 2 writer, Task 3 recorder.
- Produces:
  - `capture.ExportGeometry` (dataclass): `px`, `downscale`, `hc`, `wc`, `offset` (2,), `n_slices` (list), `section_hw` (list of (h, w)), `frames` (list of 3×3 pixel poses as the export applies them, `_frame_off(i)`), `coarse_px`, `fields` (list per interface: node array or None, as `_face_field(k)`), `dtype`, `device`; `save(writer)` writes `geometry/export.json` and `geometry/fields.npz`; `ExportGeometry.load(bundle)`.
  - `capture.source_footprint(geometry, lo_zyx, hi_zyx) -> list[tuple[int, tuple, tuple]]` (section index, section-frame full-resolution `lo`, `hi`): the spec's rule (corners through the inverse frame, widened by the largest node displacement inside, plus 2 voxels; z cut to each section).
  - `capture.end_boxes(section_coords, face_lo_z, face_hi_z, px, origin) -> list[(lo, hi)]` (kind 1) and `capture.seam_end_boxes(stitched_rows, section_of_row, seams_z, px) -> list[(lo, hi)]` stitched-frame boxes (kind 2: degree-1 vertices within 1000 Å of a seam, ±1000 Å across, ±1500 Å in depth).
  - `capture.apply_budget(plan, fixed_bytes, budget) -> (plan, notes)` dropping kinds 1, 2, 3 in the spec's order.
  - `capture.QuarterTap(writer, sections)` and `capture.FullTap(writer, chunks_by_section)`: `planes(section, downscale, ks, planes)`; `finish()`.
  - `capture.ShareHooks(writer, recorder)`: `enabled`, `warned`; export hooks `plan(merged_rows, section_of_row, geometry, density_boxes)`, `reading_export(on: bool)`, `keep_density(lo, block)`, `keep_amira_graph(rows, write_fields)` (IMOD stacks only: writes `run/stitched_spatialGraph.am` through `write_spatial_graph` into the bundle).
  - `export_stitched(share=None)`: hooks called at the points the spec names; `write_volume=False` runs never call `plan`.

**Also (plan review):**
- Modify also `pandorica/stitch/refine/end.py`: `watch_volume(..., crops=None, on_crop=None)`
  (a given `crops` object is used instead of building `KeptCrops`; Task 6 passes `BundleCrops`).
- The warp fields (`_face_field(k)`, `stitch.py:713-721`) are evaluated once before the `plan`
  hook and reused by `_write_volume` (same bytes); `_seam("keep_field")` stays after
  `_seam("begin")`.
- Kind 2 is planned from the chains before the end steps (`stitch.py:989-1010`): their free
  ends include the final ones (the end steps join or remove ends, never add one). Each box is
  widened by 250 Å for the seam smoothing, and rounded as `_tomo_box` rounds
  (`napari_general/inspect_seams.py:792-796`: centre rounded, half widths `ceil`, `hi + 1`).
- `on_crop` keys each block by the clipped box `crop` returns; a box already stored is skipped.
- `ExportGeometry` stores the frame poses and their inverses as the export's `Pose` fields, not
  rebuilt matrices. The footprint uses the grid nodes of every cell the box touches and scales
  the displacement through the inverse pose's linear part.
- The budget counts whole chunks of the input's type. Order of drops: kind 1, kind 2, kind 3,
  then `quarter`; still over: the bundle is kept and the log warns that the form takes at most
  10 GB a file. Before the export, free space on the output drive is checked: when less than the
  planned size plus 1 GB, pieces are dropped the same way, with a note.
- The `full` tap writes a section's last, partial chunks at the end of the section (the export's
  `end_slab`), padded with 0.
- `keep_amira_graph` writes through a temporary file (`write_spatial_graph` takes a path), then
  adds it to the ZIP.

- [ ] **Step 1: Write the failing tests**

```python
def test_end_boxes_reach_from_each_end_to_its_nearer_face_plus_ten_slices():
def test_seam_end_boxes_are_the_inspectors_crop_around_free_ends_near_a_seam():
    # a vertex of degree 2 or 1500 Å from the seam gets none; half widths 1000/1500 Å
def test_a_footprint_follows_the_frame_pose_and_widens_by_the_warp():
def test_the_budget_drops_end_boxes_then_seam_boxes_then_density_then_quarter_with_notes():
def test_too_little_free_space_drops_pieces_with_a_note(tmp_path, monkeypatch):
def test_a_block_read_twice_is_stored_once_by_its_clipped_box(tmp_path):
def test_the_quarter_tap_averages_four_by_four_by_four_and_rounds():
def test_the_full_tap_writes_each_planned_chunk_once_when_its_last_slice_passed():
def test_the_export_writes_the_same_bytes_with_and_without_share(tmp_path):
    # small MRC stack exported twice (share=None, share=ShareHooks(...)) -> volume, graph,
    # record identical; the bundle holds read_d? none, quarter and full arrays, geometry
def test_a_failing_share_hook_turns_sharing_off_with_one_warning(tmp_path):
def test_kept_crops_report_every_block_to_on_crop(tmp_path):
def test_an_imod_stack_gets_an_amira_copy_with_section_idx(tmp_path):  # Review Focus 3
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_share_capture.py -q`.
- [ ] **Step 3: Implement** (the stitched graph's degree-1 vertices come from `merged_arr` and its edges as written; seams are midpoints between sections, as `napari_general/seam_ends.py:46-59` finds them.)
- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 5: Sharing in the run

**Files:**
- Modify: `pandorica/stitch/cli.py` (`run_stitch`, `_run_stitch`), `pandorica/cli.py` (bundle rows on success and after the error panel; the browser)
- Extend: `pandorica/share/_demo.py` (made in Task 4; in the package, so `napari_general`'s tests can use it): `make_demo_stack(folder, fmt="mrc"|"amira"|"tiff") -> Path` writes 3 sections, 48 slices × 256 × 256 uint8 at 25 Å (1200 Å thick), dark tubes 250 Å across along the graphs' microtubules on a noisy background, Amira graphs; one microtubule untraced in the middle section so the clean-up makes a gap join; `demo_consent() -> Consent`. `tests/share_helpers.py` re-exports them and builds a bundle once per session (a fixture).
- Test: `tests/test_share_run.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: with `share=True` and a consent, `run_stitch` opens `BundleWriter(<out>/pandorica_case_<YYYY-MM-DD_HHMM>.zip)` once the output folder exists, installs `recording(recorder)` for the rest of the run, passes `ShareHooks` to `export_stitched`, and at the end copies the inputs (graphs and header stubs), the run files and the manifest (settings, sections, device, machine: platform, processor, numpy's linear-algebra library and version, thread variables, workers) and calls `finish("finished")`. `written` gains `bundle`, `bundle_bytes`. Failures: exception → `finish("failed")`; `KeyboardInterrupt` → `finish("stopped")`; `RunTerminated` → `abort()`. The log: the Settings `share` line and the `--- Case bundle ---` block (spec). `share=True` without a consent asks through `terms.ask`. The CLI: rows `bundle`, `size`, `upload`; `open_form` after a finished or failed run, not after Ctrl-C.

**Also (plan review):**
- The name is `pandorica_case_<YYYY-MM-DD_HHMMSS>.zip` (seconds: two runs in one minute).
- The end of a run, in this order: the `--- Case bundle ---` block written to the log from the
  sizes known so far; `journal.close()`; the run files copied; `finish()`. On a failure: the
  journal's failure lines, `journal.close()`, the copies, `finish("failed" | "stopped")`, all
  inside the share guard so that nothing replaces the run's own error.
- The bundle's facts (path, bytes, status) are attached to the raised exception as
  `exc.share_bundle`; the CLI prints the `bundle` / `size` / `upload` rows in a `finally` for
  every error type, including those it does not catch.
- The manifest's `settings` holds the annotated `run_stitch` parameters only, JSON-safe.
- The log's Environment block gains the processor and numpy's linear-algebra library (the
  manifest records nothing about the machine the log does not list).
- The demo stack helper asserts that its run joined every cut and measured one gap join
  (`record["refine"]["end"]["density"]`), so later tests do not pass on an empty case.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_shared_run_writes_one_bundle_with_every_kind_of_piece(tmp_path):
    # manifest status finished; arrays read_d2, read_d4 (or as the fill used), quarter, full;
    # inputs/ holds the graphs byte for byte and the stubs; run/ the five files
def test_sharing_changes_no_output_byte(tmp_path):  # volume, graph, record equal to a run
    # without share; Review Focus: goal 6
def test_the_log_says_share_and_lists_the_bundle(tmp_path):
def test_a_run_that_fails_in_the_export_leaves_a_failed_bundle(tmp_path, monkeypatch):
    # Review Focus 4: status failed, no .partial
def test_ctrl_c_leaves_a_stopped_bundle_and_sigterm_none(tmp_path, monkeypatch):
def test_downscale_two_leaves_the_full_boxes_out_with_a_note(tmp_path):  # Review Focus 2
def test_the_bundle_copies_have_no_home_folder(tmp_path, monkeypatch):
def test_the_cli_opens_the_form_after_a_finished_run_and_not_after_ctrl_c(monkeypatch):
def test_the_cli_prints_the_bundle_after_an_error_it_does_not_catch(monkeypatch):
def test_a_disk_full_while_sharing_turns_sharing_off_and_the_run_finishes(tmp_path, monkeypatch):
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_share_run.py -q`.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass; the run tests finish in under 30 s together.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 6: Replay

**Files:**
- Create: `pandorica/share/replay.py`
- Modify: `pandorica/stitch/cli.py` (`replay` passed to the export), `pandorica/stitch/stitch.py` (`export_stitched(replay=None)`: as-if mode), `pandorica/cli.py` (`replay` subcommand)
- Test: `tests/test_share_replay.py`

**Interfaces:**
- Consumes: Tasks 2–5; `volume_overlay` (Task 3).
- Produces:
  - `replay.BundleVolume(bundle, section, downscale)`: the attributes the spec lists; `__getitem__(int | slice)` from `read_d<d>` (planes absent → `MissingBundleData`); `crop(lo, hi)` from `full` at downscale 1 only (returns `(block, clipped_lo)` like `RawVolume.crop`).
  - `replay.BundleCrops(bundle, builder=None)`: `crop(lo, hi)` (same arguments and return as `KeptCrops.crop`) from `stitched/density/`, else `builder.render(lo, hi)` when a builder is given (Task 7), else `MissingBundleData`.
  - `replay.replay(bundle_path, output_dir, log=print, **overrides) -> dict` (`written` plus `comparison`).
  - `replay.compare(bundle, output_dir) -> Comparison` (`same: bool`, `lines: list[str]`, `to_dict()`), writing `replay_check.txt`; the machine note when the manifest's machine differs from this one.
  - `export_stitched(replay=None)`: with a replay source, everything as with a volume (header pass on the stand-ins, canvas, z mapping) but `_write_volume` is not called, density reads `replay.crops`, seams are off; `written` has no `volume`.
  - `pandorica replay BUNDLE OUTPUT [--json]`, declared like `score`; prints the verdict line; exit 0; on `MissingBundleData` the `cannot replay` panel with the message and exit 1. `OUTPUT/.bundle_inputs` is emptied first.

**Also (plan review):**
- `BundleCrops` has what `MergedRefine` and `Probe` use: `shape`, `dtype`, `keep(boxes)`
  (checks early that each box is stored or can be built), `read_back` (0), `crop`; stored
  blocks are found by the clipped box.
- `replay` runs `run_stitch` with the manifest's settings, `input_dir` and `output_dir`
  replaced, `share=False`, `share_consent=None`, `replay=<bundle>`; a setting the current
  `run_stitch` no longer takes is dropped with a note in `replay_check.txt`.
- `compare` adds, per cut, the largest change of the pose (Å and degrees).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_replay_gives_the_same_graphs_and_record(tmp_path):  # bundle from share_helpers
    # -> comparison.same; graph bytes and record bytes equal the bundle's run/ copies
def test_a_plane_the_bundle_lacks_stops_the_replay_naming_it(tmp_path):  # delete one
    # read_d2 chunk from the ZIP copy -> MissingBundleData naming the section and plane
def test_a_tiff_stack_replays(tmp_path):  # same stack as TIFF files
def test_the_check_reports_joins_added_and_removed_per_cut(tmp_path):  # edit the bundle's
    # run/stitch_record.json copy -> lines name the cut and the counts
def test_another_machine_is_named_in_the_verdict(tmp_path):  # manifest machine edited
def test_the_replay_command_prints_the_verdict(tmp_path):
def test_a_bundle_made_at_downscale_two_replays(tmp_path):  # Review Focus 2
def test_a_bundle_entry_with_a_crafted_path_is_never_written_outside(tmp_path):
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_share_replay.py -q`.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 7: The stitched-box builder

**Files:**
- Create: `pandorica/share/stitched.py`
- Modify: `pandorica/stitch/stitch.py` (the per-slice body of `_warp_volume_zblend` becomes `_warp_window(src_k, inv_pose, out_pts, grid, e, window, dtype)` called by both; the export's output unchanged), `pandorica/share/replay.py` (`BundleCrops` gets the builder)
- Test: `tests/test_share_stitched.py`

**Interfaces:**
- Consumes: `ExportGeometry` (Task 4), `ArrayReader` (Task 2).
- Produces: `stitched.StitchedView(geometry, source)` where `source(section_index, lo, hi, lenient) -> (ndarray, coverage)` (full-resolution section box) or `stitched.bundle_source(bundle)`; `render(lo_zyx, hi_zyx, lenient=False) -> ndarray | (ndarray, coverage)`. CPU semantics of the export, bit for bit.

**Also (plan review):**
- The inverse field is warm-started slice by slice as the export does; the builder keeps the
  field of every 16th slice and of the last one per section, and recomputes others from the
  nearest kept one (the same sequence, so the same bits). A lock makes `render` safe from two
  threads (the inspector reads in the background).
- `_warp_window` takes the source box's offset and keeps the export's coordinate cache explicit
  (a section without a warp builds its sampling grid once, as now).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_rendered_box_equals_the_written_volume_to_the_bit(tmp_path):  # small stack with
    # an MT warp and an image warp, exported on CPU to MRC; 10 boxes across seams and edges
# The export's own output staying the same is checked by the existing export tests
# (tests/test_export_*.py) and on the four stacks in Task 11.
def test_lenient_rendering_blacks_out_what_the_source_lacks(tmp_path):
def test_missing_source_data_raises(tmp_path):
def test_a_replay_rebuilds_a_density_block_the_bundle_lacks(tmp_path):
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_share_stitched.py -q`.
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run the tests and the whole suite** — `uv run pytest -q`, all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 8: The bench

**Files:**
- Create: `pandorica/share/bench.py`
- Modify: `pandorica/cli.py` (`bench` subcommand)
- Test: `tests/test_share_bench.py`

**Interfaces:**
- Consumes: `replay.replay`, `replay.compare` (Task 6); `score.load_truth`, `score.score_joins`, `score.load_record` (`pandorica/stitch/score.py`).
- Produces: `bench.bench(folder, out=None, against=None, log=print) -> dict` and `pandorica bench FOLDER [--out DIR] [--against PREVIOUS] [--json]`; table and `bench.json` as the spec says. Settings an old bundle names that the current `run_stitch` does not take are dropped with a note (through `replay`).

- [ ] **Step 1: Write the failing tests**

```python
def test_the_bench_replays_every_bundle_and_reports_per_cut(tmp_path):  # two bundles
def test_a_truth_file_next_to_a_bundle_is_scored_before_and_now(tmp_path):
def test_a_bundle_lacking_data_is_reported_and_the_bench_goes_on(tmp_path):
def test_against_takes_the_before_columns_from_an_earlier_bench(tmp_path):
```

- [ ] **Step 2–4:** fail, implement, `uv run pytest -q` all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 9: Truth from marks

**Files:**
- Create: `pandorica/share/truth.py`
- Modify: `pandorica/cli.py` (`truth` subcommand)
- Read first: `scratch-workspace/missed-joins-1.12.0/marks_to_truth.py`, its `map_vertices.py`, `scratch-workspace/refine-1.13.0/marks_eval.py`
- Test: `tests/test_share_truth.py`

**Interfaces:**
- Consumes: `Bundle` (Task 2); the bundle's `run/stitched_spatialGraph.am` and `run/stitch_record.json`; the inputs in `inputs/` (loaded with `load_dataset` from an extracted folder under the overlay of Task 6).
- Produces: `truth.marks_to_truth(marks_path, bundle_path, out=None) -> dict` writing `<bundle stem>.truth.json` (the `pandorica score` truth format plus `made_from` with the home folder as `~` and `review`); `pandorica truth MARKS BUNDLE [--out FILE]`. Vertices map to (section, original edge, end) through the graph's piece ids where a chain holds two pieces of one section.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_connect_mark_becomes_a_join_in_section_terms(tmp_path):
def test_a_real_end_becomes_an_unmatched_end(tmp_path):
def test_a_tip_used_twice_and_a_contradicted_join_are_skipped(tmp_path):
def test_a_chain_with_two_pieces_of_one_section_maps_by_piece_id(tmp_path):
def test_marks_on_another_graph_are_refused(tmp_path):  # sha1 of vertices differs
def test_the_truth_scores_with_pandorica_score(tmp_path):
```

- [ ] **Step 2–4:** fail, implement, `uv run pytest -q` all pass.
- [ ] **Step 5: Snapshot** (see Global Constraints)

### Task 10: The seam inspector opens a bundle (`napari_general`)

**Repository:** `/Users/robertkiewisz/Desktop/GitHub/napari_general` (no commits, no remote: **do not commit there**; a backup is in `pandorica/scratch-workspace/napari_general_backup_2026-12-14/`). Its tests: `uv run pytest` in that folder (`-m 'not gui'` by default). **Never run `pytest -m gui` or start the inspector: it opens windows.**

**Files:**
- Create: `src/napari_general/bundle_volume.py`
- Modify: `src/napari_general/inspect_seams.py` (`resolve_inputs`: a `.zip` path is a bundle; graph from the ZIP; marks default `<bundle stem>_seam_review.json`), `src/napari_general/spatial_graph.py` (read from bytes as well as a path, if it does not already), `pyproject.toml` (optional dependency `bundle = ["pandorica"]`, `[tool.uv.sources] pandorica = { path = "../3_pandorica_scientific/pandorica", editable = true }`)
- Test: `tests/test_bundle_volume.py`

**Interfaces:**
- Consumes: `pandorica.share.bundle.Bundle`, `pandorica.share.stitched.StitchedView`, `bundle_source(bundle)` with `render(lo, hi, lenient=True)`, `ExportGeometry.load` (Tasks 2, 4, 7).
- Produces: `bundle_volume.BundleStitchedVolume(path)` with every `AmiraVolume` member the inspector uses (at least `crop(lo, hi)`, `to_voxel(xyz)`, `voxel_zyx`, `origin_zyx`, `dtype`, `shape`, `path`; check `scene.py`, `straighten.py`, `inspect_seams.py` for any other), `open_bundle(path) -> (graph_bytes, BundleStitchedVolume)`; without pandorica installed, `open_bundle` raises `RuntimeError("opening a bundle needs pandorica: uv sync --extra bundle")`. `SeamInspector.__init__` (`inspect_seams.py:205-224`) takes the bundle's graph bytes and volume as well as paths. The bundle for the tests comes from `pandorica.share._demo` (Task 5). Tests run with `uv run --extra bundle pytest`; without pandorica they are skipped.

- [ ] **Step 1: Write the failing tests** (a bundle made by pandorica's `tests/share_helpers.py`, imported through the path dependency)

```python
def test_a_bundle_volume_crops_like_the_stitched_volume(tmp_path):  # equal to the written
    # stitched volume inside what the bundle holds; zero outside
def test_resolve_inputs_takes_a_bundle_and_puts_the_marks_next_to_it(tmp_path):
def test_without_pandorica_the_message_says_how_to_install_it(monkeypatch):
```

- [ ] **Step 2–4:** fail, implement, `uv run pytest` in `napari_general` all pass (not gui).
- [ ] **Step 5: Snapshot** (see Global Constraints; nothing is committed in `napari_general`).

### Task 11: Validation on the four stacks (EXP-021) — main session, not a subagent

**Data:** `/Volumes/Home Drive/pandorica_data/` (read only; outputs under `/Volumes/Home Drive/pandorica_data/scratch-workspace/share/`, never in an `output_*` folder). Frozen code copy run with `PYTHONPATH`, starting inside the copy's folder.

- [ ] Run each of the four stacks of EXP-020 (`amira_stitch_gt` (curated), `C.elegans_MaleMeiosis`, `C.elegans_FemalePN`, `Monopoles_test`) without `--share` and with sharing (consent passed by a script), compare with `output_1.14.0` (volume, graphs; the record without `image_fill`) and with each other: byte-identical.
- [ ] Replay each bundle: `comparison.same` true.
- [ ] Record sizes per kind, the extra time and peak memory, the zip write time.
- [ ] Builder against the written volume: 20 boxes per stack across seams, equal to the bit on volumes written on the processor (`--no-use-gpu` runs of curated and FemalePN); on the default MPS-made ones at most one grey level.
- [ ] Open one bundle in the seam inspector (the main session opens the window and looks; then closes it).
- [ ] Write `docs/experiments/EXP-021-share-case-bundle.md` and its `index.yaml` entry.

### Task 12: Docs, version, release commits

- [ ] `pandorica/_version.py` → `1.15.0`; `uv run python scripts/sync_version.py`; `CITATION.cff` `date-released`.
- [ ] `CHANGELOG.md`: a `<details open>` block `1.15.0 (<date>)` in the house style (see the 1.14.1 block): the share line, the four commands, the sizes, the known issues (the two addresses must be set before release; a GPU-made bundle's builder differs by one grey level; whole faces not kept); if PR #49 is unmerged, the opening line from the spec's Release section; the 1.14.1 block closed (`<details>`).
- [ ] `README.md` (a short "Sharing a case" section with the terms' gist and the commands), `pandorica/stitch/README.md` (share, replay, bench, truth; module map), `pandorica/stitch/HOW_IT_WORKS.md` (a section "Sharing a case"), `docs/SDLC.md` (the release on the gitGraph, the bundle check in Tests and evidence, a `share` node in the code map), `docs/stitch-map.html` and `docs/stitch-workflow.html` (the commands, the bundle row in "What you get"), version mentions to 1.15.0.
- [ ] Production scan: no debug code, no secrets, no `/Volumes` or `/Users` paths outside docs that already have them.
- [ ] On `release/1.14.0`, after the final review's fixes: one code commit "1.15.0: share a case (--share, replay, bench, truth), EXP-021" (code, tests, version, changelog, spec and plan), then the docs, then one docs commit "Docs for 1.15.0: sharing a case, EXP-021, SDLC"; push; retitle PR #49 and update its body. Each message ends with the attribution lines of the session.
