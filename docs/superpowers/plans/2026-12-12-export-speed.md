# A faster volume export, with the same bytes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The stitched volume is written once, straight into its final file, on a background thread, with each interface field computed once and the integer types converted on the GPU, with byte-identical output.

**Architecture:** Two volume writers (Amira, MRC) on a shared partial-file base write raw bytes as they come and rename `<path>.partial` to `path` when complete. A one-worker executor wraps a writer so the warp never waits on the drive. `export_stitched` streams every section into one writer, caching each interface's node field.

**Tech Stack:** Python 3.11+, numpy, torch (MPS/CUDA/CPU), pytest. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-12-export-speed-design.md`

## Global Constraints

- Byte-identical output on macOS: volume (whole file, header included), graph, record, log without its times.
- No change to the warp arithmetic, the GPU chunking (`gpu_chunk`, `auto_gpu_chunk`, `_per_slice_bytes`), the CLI, output names, formats or log lines.
- A `stitched_volume.*` exists only when complete; an earlier one stays until the rename.
- Never hang on a writer failure; the original exception reaches the caller.
- black (line length 100), flake8 and ruff clean on `pandorica tests scripts`.
- No commit per task: one commit after the whole-branch code review and its fixes (Robert's flow).

## Review Focus

1. A full disk mid-export (writer raises `OSError` on a write): the run stops with that error, no hang, no `stitched_volume.*`, no `.partial` left — Task 4 `test_export_stops_cleanly_when_the_writer_fails`.
2. Re-running into a folder with an earlier output, and the run failing: the earlier file is unchanged — Task 2 `test_failed_export_keeps_the_earlier_output`.
3. A stack with a section without a volume in the middle: the field cache and `end_slab` stay right — Task 2 `test_export_skips_a_section_without_volume`.
4. An in-memory volume that is a reversed view or big-endian on the GPU path — Task 3 `test_torch_warp_of_views_and_foreign_byte_order`.
5. MRC 8-bit output with slabs not aligned to 1 MiB: header statistics identical — Task 1 `test_writers_match_the_slab_functions_of_before`.

---

### Task 1: Volume writers with a partial file

**Files:**
- Modify: `pandorica/io/_raw.py` (add `PartialFileWriter`)
- Modify: `pandorica/io/amira.py` (`AmiraVolumeWriter`; `write_amira_volume_streamed` becomes a loop over it; add to `__all__`)
- Modify: `pandorica/io/mrc.py` (`MrcVolumeWriter`; `write_mrc_volume_streamed` becomes a loop over it)
- Test: `tests/test_volume_writers.py` (new)

**Interfaces:**
- Produces: `PartialFileWriter(path: str, nbytes: int)`, base class; context manager; `write(buf) -> None` (any C-contiguous buffer: bytes, memoryview, numpy array; raises `ValueError` if the total passes `nbytes`), `end_slab() -> None`, `close() -> None` (raises `ValueError` naming the counts if short; renames with `os.replace`; on a rename `OSError`, keeps the partial and raises `OSError` naming it), `abort() -> None` (closes and removes the partial; safe to call twice), `partial_path: str`. Subclasses implement `_begin(f)`, `_data(view: memoryview)`, `_slab_end()`, `_finish(f)`.
- Produces: `AmiraVolumeWriter(path: str, shape: tuple[int, int, int], pixel_size_A: float, *, dtype=np.uint8, header: list[str] | None = None)`; `MrcVolumeWriter(path: str, shape, pixel_size_A: float, *, dtype, label: str | None = None)`. Both check the type (`_lattice_type_name`, `_write_mode`) before creating the partial file.

- [ ] **Step 1: Write the failing tests** in `tests/test_volume_writers.py`. Keep verbatim copies of `write_amira_volume_streamed` and `write_mrc_volume_streamed` from commit `2ff5844` as `_old_amira` and `_old_mrc` (the reference). Tests:
  - `test_writers_match_the_slab_functions_of_before[fmt, dt]` for Amira `u1 i2 u2 f4` and MRC `u1 i2 u2 f4 f2`: shape `(5, 300, 701)`, data `rng.standard_normal * 300 + 100` cast to the type (float types keep fractions), two slab files of 2 and 3 slices (sizes not multiples of 1 MiB, the f4 slabs 1.7 and 2.5 MiB). The new writer is fed the same bytes in writes of sizes cycling `[1, 777, (1 << 20) + 3, 65_536]` with `end_slab()` after each slab. `Path(new).read_bytes() == Path(old).read_bytes()`.
  - `test_streamed_functions_unchanged[fmt]`: `write_*_volume_streamed` on the same slabs gives the same whole-file bytes as the old copy.
  - `test_no_file_after_an_error_inside_the_writer`: `with pytest.raises(RuntimeError)` around a `with AmiraVolumeWriter(...)` that writes half and raises → neither `path` nor `path + ".partial"` exists.
  - `test_short_and_long_byte_counts_are_refused[fmt]`: short → `close()` raises `ValueError` matching `"expected"`; one byte too many → `write` raises `ValueError`; no file and no partial in both.
  - `test_earlier_output_stays_until_the_rename`: `path` holds `b"old"`; mid-write it still reads `b"old"`; after `close()` it holds the new file.
  - `test_failed_rename_keeps_the_partial`: monkeypatch the module's `os.replace` to raise `OSError`; `close()` raises `OSError` whose message contains the partial path; the partial exists with all bytes.
  - `test_type_checked_before_the_partial_file`: `MrcVolumeWriter(..., dtype=np.int32)` raises `ValueError` matching `"int32"`; no partial; same for `AmiraVolumeWriter(..., dtype=np.int8)`.
  - `test_empty_slab_adds_nothing`: MRC `u1`, `end_slab()` called twice in a row and once before any data: same bytes as without the extra calls.
  - `test_amira_header_has_unix_line_ends`: `b"\r" not in header bytes` (before `@1`).
- [ ] **Step 2: Run** `uv run pytest tests/test_volume_writers.py -q`. Expected: FAIL (`ImportError: AmiraVolumeWriter`).
- [ ] **Step 3: Implement** the base in `_raw.py` and the two writers. Amira: `_begin` writes the header lines joined with `"\n"` plus `"\n"`, encoded UTF-8 (binary mode); `_data` writes the view; `_finish` writes `b"\n"`. MRC: `_begin` writes `bytes(1024)`; statistics exactly as `write_mrc_volume_streamed` at `2ff5844` in pieces of `chunk = (1 << 20) - ((1 << 20) % itemsize)` bytes counted from each slab's start; a leftover shorter than a piece is carried across `write` calls and processed by `_slab_end` (nothing when empty); 8-bit pieces XOR `0x80` before stats and writing; `_finish` processes any leftover, then seeks to 0 and writes `_header_bytes(...)`. `close()` calls `_slab_end` first, so a caller that never calls `end_slab` gets one slab. The two `write_*_volume_streamed` functions open the writer and copy each slab file in 1 MiB reads, `end_slab()` after each.
- [ ] **Step 4: Run** the new file plus `tests/test_io_mrc.py tests/test_io_amira_types.py tests/test_amira_golden.py tests/test_volume_dispatch.py tests/test_dataset_formats.py`. Expected: PASS.

### Task 2: Export writes once, with each interface field computed once (A, C)

**Files:**
- Modify: `pandorica/stitch/stitch.py` (`export_stitched`; `_warp_volume_zblend` hands over the slice array)
- Modify: `pandorica/stitch/accel.py` (`warp_volume_torch` hands over the chunk array)
- Test: `tests/test_export_writing.py` (new)

**Interfaces:**
- Consumes: `AmiraVolumeWriter`, `MrcVolumeWriter` (Task 1).
- Produces: the warp functions call `out.write(np.ascontiguousarray(arr))` with a fresh array per slice or chunk, never reused (the contract the background writer of Task 4 relies on). `export_stitched` signature unchanged.

- [ ] **Step 1: Write the failing tests** on a synthetic three-section in-memory stack with two accepted guarded warps (reuse the helpers of `tests/test_export_inverse.py`: `_mem_section`, `_smooth_tps`), CPU path:
  - `test_export_volume_same_as_before[fmt]` (Amira 8-bit and MRC 16-bit): the reference is built in the test from the unchanged pieces, as the code of `2ff5844` did: per section `grid.field(FramedWarp(...))` for bottom and top, `_SliceInverse`, `_warp_volume_zblend(..., out=file)`, then `_old_amira` / `_old_mrc` (import them from `tests/test_volume_writers.py`). Whole files equal.
  - `test_each_interface_field_is_evaluated_once`: spy on `_CanvasGrid.field`: 2 calls (was 4).
  - `test_export_writes_no_temporary_files`: spy on `builtins.open` during the export: no path containing `_tmp_sec`; the files opened for writing are only the outputs and `stitched_volume.am.partial`.
  - `test_failed_export_keeps_the_earlier_output`: the folder holds an earlier `stitched_volume.am`; `_warp_volume_zblend` patched to raise on the second section; the export raises, the earlier file is byte-for-byte unchanged and no `.partial` remains.
  - `test_export_skips_a_section_without_volume`: the middle section has no volume: output equals the reference built the same way (sections 0 and 2 only, fields of interfaces 0 and 1 as today).
  - `test_gpu_export_same_as_before` (skip without CUDA or MPS): `use_gpu=True`; the reference uses `warp_volume_torch` per section with the same device and chunk.
- [ ] **Step 2: Run** `uv run pytest tests/test_export_writing.py -q`. Expected: FAIL on the field count, the temporary files and the failed export (the byte tests may already pass).
- [ ] **Step 3: Implement.** In the first pass over the sections (which already opens every volume), record each section's slice count, so the shape `(sum of z, hc, wc)` is known before the first warp. Open one writer for `stitched_volume.am` or `.mrc` (same names, label and dtype as today), pass it as `out=`, `end_slab()` after each written section, `close()` after the last; on any exception `abort()` and re-raise. Field cache: a local dict keyed by interface index holding `grid.field(FramedWarp(_iface_warp(k), _frame_off(k), px))`; bottom `0.5 * F(i-1)`, top `-0.5 * F(i)`. Progress message `"writing volume"` in place of `"assembling volume"`. Log lines unchanged.
- [ ] **Step 4: Run** the new file plus `tests/test_export_inverse.py tests/test_export_formats.py tests/test_stitch_core.py tests/test_amira_golden.py`. Expected: PASS.

### Task 3: Convert integer types on the device (D)

**Files:**
- Modify: `pandorica/stitch/accel.py` (`warp_volume_torch`, a module table `_DEVICE_CASTS`)
- Test: `tests/test_export_writing.py`

**Interfaces:**
- Produces: `_DEVICE_CASTS: dict[np.dtype, str]` mapping `uint8`, `int16`, `uint16` to the torch type name. A type in the table is uploaded as `np.ascontiguousarray(chunk, dtype=chunk.dtype.newbyteorder("="))`, turned into float32 on the device, and the clamped samples are turned into the type on the device before `.cpu().numpy()`. Others keep today's processor conversion. `_per_slice_bytes`, `auto_gpu_chunk` and the chunk loop are unchanged.

- [ ] **Step 1: Write the failing tests:**
  - `test_device_conversion_same_bytes[dt]` for `u1 i2 u2`: a volume holding each type's limits, zero and values one apart, sampled half a pixel off (identity pose, `out_pts + 0.5`) so samples fall on and around half steps; device = MPS or CUDA when present, else CPU. Result equals the same call with `monkeypatch.setattr(accel, "_DEVICE_CASTS", {})`. Also asserts, with a spy on `torch.as_tensor`, that the uploaded chunk has the input's type (fails before the change).
  - `test_torch_warp_of_views_and_foreign_byte_order`: `vol[::-1]` and `vol.astype(">u2")` give the same bytes as their native contiguous copies.
- [ ] **Step 2: Run** them. Expected: FAIL on the upload type.
- [ ] **Step 3: Implement.** If the `uint16` cast fails the test on MPS, leave `uint16` out of the table (ledger a ruling).
- [ ] **Step 4: Run** the new tests plus `tests/test_export_formats.py tests/test_stitch_core.py tests/test_export_inverse.py`. Expected: PASS.

### Task 4: Background writing (B)

**Files:**
- Modify: `pandorica/io/_raw.py` (`BackgroundWriter`)
- Modify: `pandorica/stitch/stitch.py` (wrap the export's writer)
- Test: `tests/test_volume_writers.py`, `tests/test_export_writing.py`

**Interfaces:**
- Produces: `BackgroundWriter(sink, max_pending_bytes: int = 512 << 20)`; context manager; `write(buf)`, `end_slab()`, `close()`, `abort()`. One-worker `ThreadPoolExecutor`; before submitting, wait on the oldest futures while pending bytes plus the new buffer would pass the bound and something is pending; a finished future's exception is raised in the caller. On error or `abort()`: cancel pending futures, `shutdown(wait=True)`, then `sink.abort()`. `close()`: wait for all, shut down, `sink.close()`.

- [ ] **Step 1: Write the failing tests:**
  - `test_background_writer_keeps_the_order`: a recording sink; 50 writes of different sizes with `end_slab` between some; the sink's calls equal the sequence.
  - `test_background_writer_raises_the_sink_error_without_hanging`: the sink raises `OSError("No space left on device")` on its third write; 20 more writes; the caller gets that `OSError` within 5 s (run in a thread, `join(5)`, assert it finished), `sink.abort` was called after the worker stopped, `sink.close` was not.
  - `test_background_writer_holds_at_most_the_bound`: bound 250 bytes, the sink blocks on an `Event`; three writes of 100 bytes from a thread: after 0.3 s the third has not returned; after `set()` all return. A single 1,000-byte write returns at once when nothing is pending.
  - `test_export_stops_cleanly_when_the_writer_fails`: `AmiraVolumeWriter._data` patched to raise `OSError` on its second call; `export_stitched` raises that `OSError` within the test's time; no `stitched_volume.am`, no `.partial`.
- [ ] **Step 2: Run** them. Expected: FAIL (`ImportError: BackgroundWriter`).
- [ ] **Step 3: Implement**, and wrap the export's writer: `BackgroundWriter(AmiraVolumeWriter(...))`.
- [ ] **Step 4: Run** the whole suite: `uv run pytest -q`. Expected: all pass (722 + new).

### Task 5: Measure on the real stacks (EXP-016 numbers)

- [ ] **Step 1:** Lint: `uv run black --check -q pandorica tests scripts && uv run flake8 pandorica tests scripts && uv run ruff check -q pandorica tests scripts`. Expected: clean.
- [ ] **Step 2:** `zsh scratch-workspace/export/bench_export.sh` (four stacks at full resolution against `output_1.12.0`). Expected: every stack `RESULT: identical` and every `stitched_*` "whole file identical"; no leftover files; Monopoles export time down.
- [ ] **Step 3:** The MRC stacks `formats_acceptance/mrc8`, `mrc16` with the working tree against `pandorica_data/scratch-workspace/export/ref_2ff5844/`. Expected: whole files identical.
- [ ] **Step 4:** Monopoles export with `BackgroundWriter` replaced by a pass-through (scratch script that patches it), timed against Step 2. Keep B only if it saves time (ledger the ruling either way).

After the tasks: whole-branch code review (fresh reviewer, most capable model), one fix pass with tests seen failing first, then one commit. Then docs (CHANGELOG 1.12.0 block, EXP-016 record and `index.yaml`, `pandorica/stitch/README.md` line 508, `docs/stitch-map.html` export panel, SDLC diagram), production scan, second commit.
