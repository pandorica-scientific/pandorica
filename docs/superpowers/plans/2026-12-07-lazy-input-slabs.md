# Lazy Input Slabs and Footprint Warp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read section volumes only where and when the stitcher needs them, and warp each section
only over its own canvas window, with byte-identical output and measured savings.

**Architecture:** A lazy, array-like Amira volume (`LazyAmiraVolume`) reads only requested Z-slices
and decimates on read; `Section.open_volume` hands it to the coarse pose, image-fill and export,
which already index by face, slice or chunk. A second, separately measured change restricts each
section's warp to the canvas window its posed frame can reach.

**Tech Stack:** Python ≥ 3.11.5, NumPy, SciPy (`map_coordinates`), PyTorch (GPU warp, optional),
pytest; `psutil` only in the scratch measuring script.

**Spec:** `docs/superpowers/specs/2026-12-07-lazy-input-slabs-design.md`

## Global Constraints

- Never create a Git commit; Robert makes all commits. Every "Checkpoint" step leaves changes
  uncommitted.
- Work on branch `release/1.9.0`, created from `origin/main` (`d6e3000`, tag v1.8.1).
- No new project dependency.
- Stitch output must not change: the stitched volume's data block, the stitched graph's data and
  `stitch_record.json` (ignoring `pandorica_version`) are identical to 1.8.1.
- A slower stitch on the usual data (binary volumes on the external drive) is a failure.
- ASCII volumes are still read whole; the napari plugin's loading is unchanged.
- Heavy outputs go to `/Volumes/Home Drive/pandorica_data/scratch-workspace/release-1.9.0/`
  (shell variable `D` below); scripts go to `scratch-workspace/release-1.9.0/` in the repo.
- New source files carry the PANDORICA SPDX header used by every module. Line length 100
  (black, flake8).
- Run tests with `.venv/bin/python -m pytest`.

## Review Focus

1. **A truncated or short volume file** — the reader should fail when it is opened
   (`AmiraFormatError`, as `read_amira_volume` does today), not halfway through an export.
   Test in Task 1.
2. **Dimensions that downscale does not divide** (75 slices at downscale 2 → 38) — the lazy shape
   and every slice must equal `[::d, ::d, ::d]` of the whole read. Odd test shapes in Task 1.
3. **Sections with different frame sizes in one stack** — the canvas is sized from the first
   section, but each section's window must use its own height and width. Test in Task 5.
4. **In-memory sections** (`Section._volume` set, `image_path="mem"`, used across the test suite
   and by napari) — `open_volume` must return the loaded array and not touch the path. Test in
   Task 2.
5. **A face asked for with more slices than the section has** — `face_slab` returns the whole
   section, as today. Test in Task 2.

---

### Task 0: Branch, measuring scripts and the 1.8.1 baseline

Runs before any code change, so the baseline is the current tree (1.8.1).

**Files:**
- Create: `scratch-workspace/release-1.9.0/measure_run.py`
- Create: `scratch-workspace/release-1.9.0/compare_outputs.py`

**Interfaces:**
- Produces: `measure_run.py --out DIR -- STITCH_ARGS...` writes `DIR/memory.json`
  (`{"samples": [[t_s, rss_bytes], ...], "lines": [[t_s, text], ...], "peak_bytes", "wall_s",
  "stage_peaks": {stage: bytes}}`) and prints overall and per-stage peaks.
  `compare_outputs.py DIR_A DIR_B` prints `IDENTICAL` and exits 0, or prints each difference
  and exits 1.

- [ ] **Step 1:** `git switch -c release/1.9.0 origin/main`; confirm `git log -1 --oneline` shows
  `d6e3000`. The untracked spec and plan move along.
- [ ] **Step 2: Write `measure_run.py`.** Runs `.venv/bin/pandorica stitch --output-dir DIR
  STITCH_ARGS...` as a subprocess, samples the summed RSS of the process and all its children
  every 0.2 s with `psutil`, and timestamps every stdout line as it arrives. Per-stage peaks:
  read the `--- Compute time ---` durations from `DIR/stitch_log.txt` (load, img-coarse, mt-warp,
  image-fill, export/warp), lay them end to end in that order, ending at process exit, and take
  the peak sample in each window.
- [ ] **Step 3: Write `compare_outputs.py`.**
  - Volume: find the data start (`"\n@1\n"`) in each `stitched_volume.am` header and compare the
    data bytes in 64 MB blocks. On a difference, report the differing voxel count and the largest
    absolute difference.
  - Graph: `read_spatial_graph` both `stitched_spatialGraph.am` files and compare every array
    with `np.array_equal`.
  - Record: compare `stitch_record.json` as dicts, with `pandorica_version` removed.
  - Headers are not compared, because they carry the version and the year.
- [ ] **Step 4: Baseline runs** (the curated stack twice for repeatability, FemalePN and
  MaleMeiosis at full resolution twice each; run in the background, they take minutes each):

```bash
D="/Volumes/Home Drive/pandorica_data/scratch-workspace/release-1.9.0"
P="/Volumes/Home Drive/pandorica_data"
S=scratch-workspace/release-1.9.0
for r in a b; do
  .venv/bin/python $S/measure_run.py --out "$D/base/curated_$r" -- --input-dir "$P/amira_stitch_gt" --downscale 2 --workers 8
  .venv/bin/python $S/measure_run.py --out "$D/base/femalepn_$r" -- --input-dir "$P/C.elegans_FemalePN" --downscale 1 --workers 8
  .venv/bin/python $S/measure_run.py --out "$D/base/malemeiosis_$r" -- --input-dir "$P/C.elegans_MaleMeiosis" --downscale 1 --workers 8
done
```

- [ ] **Step 5: Repeatability.** `compare_outputs.py` on each `_a`/`_b` pair. Expected:
  `IDENTICAL` for all three. If a volume differs (graphics-processor warp not bit-repeatable),
  repeat the curated pair with `--no-use-gpu` at `--downscale 2`. From then on the identity check
  uses CPU runs, and GPU volumes are compared by their largest difference against the
  baseline's own run-to-run difference. Write down which applies.
- [ ] **Step 6: Score.** `.venv/bin/pandorica score "$D/base/curated_a"
  "$P/scratch-workspace/amira-gt/truth_reviewed_2026-12-05.json"`. Expected: F1 0.937.
- [ ] **Step 7:** Note the peaks, stage peaks and stage times of every `_b` run (warm file cache),
  plus the `_a` runs as cold-cache numbers, in `scratch-workspace/release-1.9.0/NOTES.md`.

---

### Task 1: `LazyAmiraVolume`

**Files:**
- Modify: `pandorica/io/amira.py` (`read_amira_volume` at 677–716, `__all__` at ~1317)
- Test: `tests/test_lazy_volume.py` (new)

**Interfaces:**
- Produces: `class LazyAmiraVolume` in `pandorica.io.amira`, exported in `__all__`:
  - `LazyAmiraVolume(path: str, downscale: int = 1)`. It reads only the header (and checks the
    file size) when constructed.
  - Attributes: `shape: tuple[int, int, int]` (after downscale, `ceil(n / d)` per axis),
    `dtype: np.dtype` (`uint8` for an `sbyte` lattice), `ndim == 3`, `pixel_size: float` (Å, of
    the full-resolution lattice, not multiplied), `physical_size: np.ndarray`,
    `origin: np.ndarray`, `downscale: int`.
  - `__len__() -> int` gives `shape[0]`.
  - `__getitem__(key: int | slice) -> np.ndarray`. An int gives `[Y', X']` and a slice gives
    `[n, Y', X']`; Python semantics apply on the decimated Z axis (negative indices, steps). An
    out-of-range int raises `IndexError`; any other key type raises `TypeError`.
  - `__array__(dtype=None, copy=None) -> np.ndarray` gives the whole decimated volume.
- Produces: private `_volume_layout(p: str) -> tuple` (nx, ny, nz, dtype, pixel size, physical
  size, origin, is_ascii, data offset), shared by `read_amira_volume` and `LazyAmiraVolume`.
  `read_amira_volume`'s results are unchanged.

- [ ] **Step 1: Write the failing tests** in `tests/test_lazy_volume.py`, with a helper that writes
  a binary lattice of a given dtype (`byte`, `sbyte`, `float`) and an ASCII one. Odd shape
  `(11, 13, 17)`.

```python
KEYS = [0, 5, -1, 10, slice(None), slice(2, 5), slice(-3, None), slice(None, 3),
        slice(None, None, 2), slice(1, 9, 3)]

@pytest.mark.parametrize("kind", ["byte", "sbyte", "float"])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_lazy_volume_equals_whole_read(tmp_path, kind, d):
    p = _write_lattice(tmp_path, kind, shape=(11, 13, 17))
    ref = read_amira_volume(p)[0][::d, ::d, ::d]
    lv = LazyAmiraVolume(p, downscale=d)
    assert lv.shape == ref.shape and lv.dtype == ref.dtype and len(lv) == ref.shape[0]
    for key in KEYS:
        if isinstance(key, int) and not -ref.shape[0] <= key < ref.shape[0]:
            continue
        got = lv[key]
        assert got.dtype == ref.dtype and np.array_equal(got, ref[key])
    assert np.array_equal(np.asarray(lv), ref)

def test_lazy_volume_header_matches_read_amira_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    _, px, phys, origin = read_amira_volume(p)
    lv = LazyAmiraVolume(p)
    assert lv.pixel_size == px
    np.testing.assert_array_equal(lv.physical_size, phys)
    np.testing.assert_array_equal(lv.origin, origin)

def test_lazy_volume_reads_one_slab_not_the_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(64, 256, 256))  # 4 MB
    tracemalloc.start()
    lv = LazyAmiraVolume(p)
    _ = lv[3]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 1_000_000

def test_lazy_volume_ascii_equals_whole_read(tmp_path):
    p = _write_lattice(tmp_path, "ascii", shape=(5, 6, 7))
    ref = read_amira_volume(p)[0]
    lv = LazyAmiraVolume(p, downscale=2)
    assert np.array_equal(np.asarray(lv), ref[::2, ::2, ::2])
    assert np.array_equal(lv[-1], ref[::2, ::2, ::2][-1])

def test_lazy_volume_truncated_file_fails_on_open(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 500)
    with pytest.raises(AmiraFormatError):
        LazyAmiraVolume(p)

def test_lazy_volume_bad_keys(tmp_path):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)))
    with pytest.raises(IndexError):
        lv[11]
    with pytest.raises(TypeError):
        lv[0, 1]
```

- [ ] **Step 2:** `.venv/bin/python -m pytest tests/test_lazy_volume.py -v`. Expected: FAIL,
  `ImportError: cannot import name 'LazyAmiraVolume'`.
- [ ] **Step 3: Implement** `_volume_layout` and `LazyAmiraVolume` in `pandorica/io/amira.py`.
  - Binary: on open, check `file size >= data offset + nx·ny·nz·itemsize`.
  - Each access opens the file and reads with `np.fromfile(f, dtype, count, offset)` per slice. A
    contiguous run (`d == 1`, step 1) is one read. Slices are decimated `[::d, ::d]` after reading.
  - The `sbyte` → `uint8` shift is the one `read_amira_volume` uses.
  - ASCII: the whole read on first access, kept on the object.
- [ ] **Step 4:** Run the new tests and `tests/test_io_amira.py`. Expected: all PASS.
- [ ] **Step 5: Checkpoint.** Full suite passes; no commit.

---

### Task 2: `Section.open_volume` and a lazy-safe `face_slab`

**Files:**
- Modify: `pandorica/stitch/dataset.py` (`Section`, near `load_volume` at 141–168)
- Modify: `pandorica/stitch/geometry.py:115-130` (`face_slab`)
- Test: `tests/test_lazy_volume.py`

**Interfaces:**
- Consumes: `LazyAmiraVolume` (Task 1).
- Produces: `Section.open_volume(downscale: int = 1) -> LazyAmiraVolume | np.ndarray`.
  - If `self._volume` is set, it returns it unchanged and does not touch `pixel_size`, as
    `load_volume` does today.
  - Otherwise it returns a `LazyAmiraVolume` and sets `self.origin` and
    `self.pixel_size = lv.pixel_size * downscale`, exactly as `load_volume` does.
  - It raises `ValueError` when `image_path is None`.
- Produces: `face_slab(volume, face, n_slices=10, invert_z=False) -> np.ndarray`. Same signature;
  it now slices before converting, so a lazy volume reads only the face.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("face", ["top", "bottom"])
@pytest.mark.parametrize("invert_z", [False, True])
@pytest.mark.parametrize("n", [1, 3, 100])
def test_face_slab_lazy_equals_array(tmp_path, face, invert_z, n):
    lv = LazyAmiraVolume(_write_lattice(tmp_path, "byte", shape=(11, 13, 17)), downscale=2)
    got = geo.face_slab(lv, face, n, invert_z)
    assert np.array_equal(got, geo.face_slab(np.asarray(lv), face, n, invert_z))

def test_open_volume_sets_pixel_size_and_origin_like_load_volume(tmp_path):
    p = _write_lattice(tmp_path, "byte", shape=(11, 13, 17))
    a = io.Section(name="a", index=0, image_path=p, coord_path=None, coords=np.zeros((0, 4)))
    b = io.Section(name="b", index=0, image_path=p, coord_path=None, coords=np.zeros((0, 4)))
    lv = a.open_volume(downscale=2)
    ref = b.load_volume(downscale=2)
    assert np.array_equal(np.asarray(lv), ref)
    assert a.pixel_size == b.pixel_size
    np.testing.assert_array_equal(a.origin, b.origin)

def test_open_volume_returns_in_memory_array(tmp_path):
    vol = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    s = io.Section(name="m", index=0, image_path="mem", coord_path=None,
                   coords=np.zeros((0, 4)), pixel_size=7.0)
    s._volume = vol
    assert s.open_volume(downscale=2) is vol and s.pixel_size == 7.0
```

- [ ] **Step 2:** Run them. Expected: FAIL (`AttributeError: ... 'open_volume'`).
- [ ] **Step 3: Implement** `Section.open_volume`, and change `face_slab` to use `volume.shape[0]`
  and `np.asarray(volume[-n:])` / `np.asarray(volume[:n])` without converting first.
- [ ] **Step 4:** Run the new tests plus `tests/test_image_pose_affine.py` and
  `tests/test_boundary.py`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** Full suite passes; no commit.

---

### Task 3: Coarse pose and image-fill read only faces

**Files:**
- Modify: `pandorica/stitch/image_pose.py:483,486` (`prev`, `cur`)
- Modify: `pandorica/stitch/image_warp.py:93` (`_faces`)
- Test: `tests/test_lazy_volume.py`

**Interfaces:**
- Consumes: `Section.open_volume`, `face_slab` (Task 2). `zmax_face` goes through `face_slab`, so
  it needs no change.

- [ ] **Step 1: Write the failing tests.** Build a two-section dataset whose sections point at
  real lattice files written by `_write_lattice` (textured faces, as in
  `tests/test_image_pose_affine.py`).
  - `test_coarse_and_image_fill_do_not_load_whole_volumes`: monkeypatch
    `io.Section.load_volume` to raise `AssertionError("whole volume loaded")`. Then call
    `image_pose.image_only_poses(ds, ...)` and `image_warp._faces(ds, 10, 4, False)`; both must
    run.
  - `test_coarse_poses_same_from_lazy_and_whole`: the poses from the file-backed dataset equal,
    exactly, the poses from the same dataset with every section's `_volume` preloaded through
    `load_volume`.
- [ ] **Step 2:** Run them. Expected: the first FAILS with "whole volume loaded".
- [ ] **Step 3: Implement.** Replace those `load_volume(...)` calls with `open_volume(...)`. The
  existing `drop_volume()` calls stay.
- [ ] **Step 4:** Run the new tests plus `tests/test_image_pose_affine.py`. Expected: PASS.
- [ ] **Step 5: Checkpoint.** Full suite passes; no commit.

---

### Task 4: Export reads the header and slabs; CPU warp streams per slice; measure

**Files:**
- Modify: `pandorica/stitch/stitch.py:419-428` (frame size), `:515` (volume),
  `:285-324` (`_warp_volume_zblend`), `:555-557` (CPU branch)
- Test: `tests/test_export_inverse.py`

**Interfaces:**
- Consumes: `Section.open_volume` (Task 2).
- Produces: `_warp_volume_zblend(volume, inv_pose, out_pts, grid, slice_inverse,
  dtype=np.uint8, out=None)`. With `out` being something with `.write`, each slice's bytes are
  written in order and nothing larger than one slice is kept; it then returns `out`. Without
  `out`, it behaves as today. (This is the planner's call; see the handoff note. The CPU branch
  held a whole warped section in memory before writing it.)

- [ ] **Step 1: Write the failing tests.**
  - `test_export_does_not_load_whole_volumes`: two file-backed sections; monkeypatch
    `io.Section.load_volume` to raise; then `export_stitched(ds, poses, out, write_volume=True)`
    writes `stitched_volume.am`.
  - `test_cpu_warp_streamed_equals_returned`: on a synthetic volume, the bytes written with
    `out=BytesIO()` equal `_warp_volume_zblend(...)` without `out`, as `.tobytes()`.
  - `test_export_volume_same_from_lazy_and_whole`: the stitched volume's data bytes are equal for
    file-backed sections and for the same sections preloaded (`_volume` set).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Frame size and pixel size come from `s.open_volume(downscale)` (header only).
  - The warp loop uses `vol = s.open_volume(downscale)`.
  - The CPU branch calls `_warp_volume_zblend(..., out=fout)`.
  - `z_thickness`, `z_origin` and `drop_volume` stay as they are.
- [ ] **Step 4:** Run the new tests plus `tests/test_export_inverse.py`,
  `tests/test_export_joins.py` and `tests/test_napari_stitch.py`. Expected: PASS.
- [ ] **Step 5: Gate run (slab reader alone).** Repeat Task 0 Step 4 into `$D/slabs/` with one run
  per dataset (`_b` only, warm cache). Then `compare_outputs.py "$D/base/X_a" "$D/slabs/X_b"` for
  all three datasets. Expected: `IDENTICAL` (or within the baseline's own difference, if Task 0
  Step 5 found the GPU not repeatable). Score the curated run: F1 0.937. The `TOTAL` compute time
  may not exceed the matching `base/X_b` run's by more than 5% (the anti-goal: no slower stitch).
  The peak and stage times go in `NOTES.md`. Any difference or slowdown stops the work: report it
  to Robert before going on.
- [ ] **Step 6: Checkpoint.** Full suite passes; no commit.

---

### Task 5: Footprint-only warp (kept only if its gate passes)

**Files:**
- Modify: `pandorica/stitch/stitch.py` (`_CanvasGrid.upsample` 184–197, `_warp_volume_zblend`,
  export loop 462–575)
- Modify: `pandorica/stitch/accel.py:132-215` (`warp_volume_torch`)
- Test: `tests/test_export_inverse.py`, `tests/test_auto_gpu_chunk.py` if a signature it uses
  changes

**Interfaces:**
- Consumes: `_warp_volume_zblend(..., out=None)` (Task 4).
- Produces: `_CanvasGrid.upsample(field, window: tuple[int, int, int, int] | None = None)`. A
  window `(r0, r1, c0, c1)` gives `[(r1−r0)·(c1−c0), 2]`, equal to the full result cropped. It
  slices the full-axis `_axis_weights`, so the arithmetic is identical.
- Produces: `_section_window(frame_pose: Pose, h: int, w: int, out_hw: tuple[int, int],
  max_disp_px: float, margin_px: float = 4.0) -> tuple[int, int, int, int]`.
  - Start from the bounding box of the corners `(−1, −1)`, `(w, −1)`, `(−1, h)`, `(w, h)` mapped
    by `frame_pose`.
  - Widen it by `max_disp_px + margin_px`, then clip it to `[0, Hc] × [0, Wc]`.
- Produces: `_warp_volume_zblend(volume, inv_pose, grid, slice_inverse, window,
  dtype=np.uint8, out=None)` and `warp_volume_torch(volume, inv_pose, grid, slice_inverse,
  window, device=None, chunk=4, dtype=np.uint8, vmax=255.0, out=None)`.
  - `out_pts` is gone: each builds the window's points itself.
  - Output slices are still the full `Hc × Wc`, zero outside the window.
  - GPU: interpolate the node field to the full canvas as today, then crop to the window, so
    values match the full-canvas path.
- Export:
  - `max_disp_px` is the largest node displacement magnitude in that section's `bottom` and `top`
    fields (0 when both are `None`). The inverse field is a lookup of `D_k`, which is a blend of
    the two, so it cannot exceed that.
  - `h, w` are this section's own `vol.shape[1:]`.
  - Log per section: `window r0:r1 × c0:c1 (NN% of canvas)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_upsample_window_equals_full_crop():
    grid = st._CanvasGrid((37, 53), 8)
    f = np.random.default_rng(0).normal(size=(*grid.shape, 2))
    full = grid.upsample(f).reshape(37, 53, 2)
    got = grid.upsample(f, window=(5, 30, 7, 50)).reshape(25, 43, 2)
    assert np.array_equal(got, full[5:30, 7:50])

@pytest.mark.parametrize("with_warp", [False, True])
def test_window_warp_equals_full_canvas_warp(with_warp):
    # 20x30 frame of ones, rotated 30° and shifted into a larger canvas; with_warp adds
    # non-zero bottom/top node fields of a few pixels.
    ...
    full = st._warp_volume_zblend(vol, inv, grid, inverse_full, (0, hc, 0, wc))
    win = st._section_window(frame, 20, 30, (hc, wc), max_disp)
    got = st._warp_volume_zblend(vol, inv, grid, inverse_win, win)
    assert np.array_equal(got, full)
    r0, r1, c0, c1 = win
    assert (r1 - r0) * (c1 - c0) < hc * wc and 0 <= r0 < r1 <= hc and 0 <= c0 < c1 <= wc

def test_section_window_uses_the_sections_own_frame():
    # same pose, a 20x30 and a 40x60 frame: the second window is strictly larger
    ...

@pytest.mark.skipif(not _has_torch_device(), reason="no torch GPU device")
def test_gpu_window_warp_equals_full_canvas_warp():
    # the same comparison through warp_volume_torch on the available device
    ...
```

- [ ] **Step 2:** Run them. Expected: FAIL (`upsample() got an unexpected keyword argument
  'window'`).
- [ ] **Step 3: Implement** the `upsample` window, `_section_window`, both warp functions'
  `window` argument, and the export loop's per-section window and log line.
- [ ] **Step 4:** Run the new tests plus all export, napari and GPU-chunk tests. Expected: PASS.
- [ ] **Step 5: Gate run (slabs + footprint).** As in Task 4 Step 5, into `$D/footprint/`, against
  `$D/base/X_a`. Expected: `IDENTICAL` for all three datasets, F1 0.937, and export/warp time
  lower than `$D/slabs/` on at least MaleMeiosis (48% fill in 1.6.0). If the output differs or
  nothing is saved, revert the Task 5 changes (`git restore` on the Task 5 files, then re-apply
  Task 4's `out=` streaming if it was lost) and record why in `NOTES.md`.
- [ ] **Step 6: Checkpoint.** Full suite passes; no commit.

---

### Task 6: Experiment note, changelog and docs

**Files:**
- Create: `docs/experiments/EXP-007-lazy-input-slabs-and-footprint-warp.md`
- Modify: `docs/experiments/index.yaml`, `CHANGELOG.md`, `pandorica/stitch/README.md:366-386`,
  `docs/stitch-map.html` (roadmap paragraph, ~line 1200)

- [ ] **Step 1: EXP-007**, in the layout of EXP-004 (Date, Status, Data kind, Code, Question,
  Setup, Result table, Conclusion). The result table has one row per dataset and run (base,
  slabs, footprint), with peak memory, per-stage peaks, stage times, identity result and curated
  F1. It notes which runs were cold-cache, and which device produced the identity check. Add the
  `index.yaml` row like the existing ones.
- [ ] **Step 2: CHANGELOG.** Open an `Unreleased` block in the collapsible style:
  - 🧵 Stitcher ✨/🔧 bullets for the slab reader and, if kept, the footprint warp.
  - A 📊 one-line headline with the measured peak-memory and warp-time change.
  - Keep the `<summary><b>` layout that the CI release job reads.
- [ ] **Step 3: README future work.**
  - Tick "Lazy input slabs" with its measured saving.
  - Rewrite "Large-rotation canvas efficiency": the warp-time half is done (or tried and dropped,
    with why), and the disk half is not possible with a dense `.am`.
  - Update the matching sentence in `docs/stitch-map.html`.
- [ ] **Step 4:** Run `.venv/bin/black --check pandorica tests`, `.venv/bin/flake8 pandorica tests`
  and the full suite. Expected: clean, all pass.
- [ ] **Step 5: Hand over** to Robert: the measured numbers, the identity results and the list of
  changed files. No commit.
