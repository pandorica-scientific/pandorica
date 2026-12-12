# MRC volumes, TIFF stacks and IMOD models — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The stitcher reads MRC volumes, TIFF stacks and IMOD models besides Amira files, and writes
its output in the input's format and data type.

**Architecture:** One reader per format behind the slab-by-slab volume interface the pipeline
already uses (`LazyAmiraVolume`), one dispatch function by file type, and IMOD models turned into
the same `[N, 4]` Å array as Amira graphs. The pipeline between loading and export does not change;
the export picks the writer and the data type from the inputs.

**Tech Stack:** Python ≥ 3.11.5, numpy, scipy, OpenCV (already dependencies); IMOD 5.1 programs
only for making test fixtures and for tests that skip without IMOD.

**Spec:** `docs/superpowers/specs/2026-12-10-file-formats-design.md` (read it first; this plan does
not repeat its rules, it says where each one goes).

## Global Constraints

- No new dependency. No change in tardis_em.
- Existing Amira data: same stitched voxel bytes, graph, joins and record as before (golden test,
  Task 0). Checks on new formats are not applied to Amira-only stacks.
- No silent fallbacks: every refusal raises an error that names the file and the problem; every
  refusal of an IMOD model that IMOD can fix names `imodtrans -i <volume> in.mod out.mod`.
- Readers return native byte order; writers write explicit little-endian (`<`) types.
- Placeholder pixel size: 0, negative or below 2.5 Å (`PLACEHOLDER_PX_A = 2.5`) counts as no
  calibration for MRC, TIFF and IMOD; tolerances: pixel spacing 1%, MINX offset 0.01 voxel,
  rotation 0.01°, points inside the volume ±1 voxel.
- black and flake8 with line length 100; every new file starts with the project's licence header
  (copy from `pandorica/io/amira.py` lines 1–5).
- Robert's rule: **no commits per task**. The work is committed once, after the whole-branch code
  review and its fixes (he authorized that commit). Throwaway files go in `scratch-workspace/`.
- Heavy acceptance outputs go to `/Volumes/Home Drive/pandorica_data/formats_acceptance/`.
- IMOD programs need `export IMOD_DIR=/Applications/IMOD PATH=/Applications/IMOD/bin:$PATH`.

## Review Focus

1. File names with upper-case extensions (`SEC01.MRC`, `sec01.TIF`, `sec01.MOD`) load like
   lower-case ones (the scan already lowers the extension; the dispatchers must too). Test in
   Task 5 and Task 8.
2. `--imod-objects 4` on a model with three objects stops with a message listing the objects the
   model has (number, name, open/closed/scattered, contour count). Test in Task 7.
3. A model whose objects are all closed or scattered (no microtubules) loads as zero microtubules
   with a note in the log naming the model, never silently. Test in Task 8.
4. `--downscale 2` on an MRC + IMOD stack: the pairing check uses full-resolution sizes, the section
   pixel size becomes 2 × the header value, and the written model lines up with the written
   volume. Test in Task 9.
5. A stack where some MRC sections have IMOD models and some have no graph writes an IMOD model
   (sections without a graph do not count). Test in Task 8.

---

### Task 0: Golden digest of today's Amira output (before any code change)

**Files:**
- Create: `tests/test_amira_golden.py`

**Interfaces:**
- Produces: `_synthetic_amira_stack(tmp_path) -> str` (folder with 3 sections: 8-bit `.am` volumes
  `sec01.am`… of shape (6, 48, 64) with a deterministic pattern from `np.random.default_rng(7)`,
  pixel size 10 Å, BoundingBox z-origin 20 Å, and `secNN_spatialGraph.am` graphs of 5 microtubules
  each), and `_stitched_digests(folder, out, downscale) -> (volume_sha1, graph_sha1)`.

- [ ] **Step 1: Write the test.** Build the stack with today's writers
  (`write_amira_volume_streamed` from raw slabs, then patch the BoundingBox z-origin in the text
  header to 20; `write_spatial_graph`), load it with `load_dataset`, export with
  `export_stitched(ds, poses, out, downscale=d, write_volume=True)` on fixed poses
  `[IDENTITY, make_pose(3.0, 25.0, -40.0, 1.0), make_pose(-2.0, -15.0, 30.0, 1.0)]` (and
  `use_gpu=False`). Digest the volume as the SHA-1 of the bytes after the first `"\n@1\n"`; digest
  the graph as the SHA-1 of `np.round(read_segmented_points(graph), 3).tobytes()`.

```python
GOLDEN = {1: ("<sha1 volume d=1>", "<sha1 graph d=1>"), 2: ("<sha1 volume d=2>", "<sha1 graph d=2>")}

@pytest.mark.parametrize("d", [1, 2])
def test_amira_8bit_output_unchanged(tmp_path, d):
    folder = _synthetic_amira_stack(tmp_path)
    assert _stitched_digests(folder, str(tmp_path / f"out{d}"), d) == GOLDEN[d]
```

- [ ] **Step 2: Record.** Run once with today's code, paste the four digests into `GOLDEN`, run
  again. Expected: 2 passed. This test must stay green, unchanged, through every later task.

---

### Task 1: Shared slab reader; Amira types, byte order and refusals; Amira writer with types

**Files:**
- Create: `pandorica/io/_raw.py`
- Modify: `pandorica/io/amira.py` (`_parse_volume_header`, `_volume_layout`, `read_amira_volume`,
  `LazyAmiraVolume`, `_lattice_header_lines`, `write_amira_volume_streamed`)
- Test: `tests/test_io_amira_types.py`

**Interfaces:**
- Produces in `_raw.py`:
  - `class ZIndexedVolume`: `ndim = 3`; `shape`, `dtype`, `downscale`, `path`, `format`;
    `__len__`, `__getitem__(int | slice)`, `__array__`; subclasses implement
    `_read(ks: range) -> np.ndarray` (`[len(ks), Y', X']`, native order). Index and error rules as
    in today's `LazyAmiraVolume.__getitem__`.
  - `class RawVolume(ZIndexedVolume)`: `__init__(self, path, offset, dims, file_dtype, *,
    downscale=1, flip_rows=False, shift_signed_bytes=False, error=ValueError)`. Reads raw C-order
    slices from `offset`; `file_dtype` may be big-endian, output is native (`dtype` attribute
    native; `uint8` when `shift_signed_bytes`); with `flip_rows`, each full slice is reversed in Y
    **before** `[::d, ::d]`; a short file raises `error` on opening.
- `LazyAmiraVolume(RawVolume)` keeps its public attributes and gains `format = "amira"`.
- `write_amira_volume_streamed(p, slabs, shape, pixel_size_A, *, dtype=np.uint8, header=None)`.
- Header parse returns the data type with byte order: `byte` → `u1`, `sbyte` → `i1`, `short` →
  `i2`, `ushort` → `u2`, `float` → `f4`, prefixed `<` for `BINARY-LITTLE-ENDIAN` and `>` for
  `BINARY`, from the first line for `AmiraMesh` and `Avizo` banners.

- [ ] **Step 1: Write the failing tests** (Amira files built as text header + bytes in the test):

```python
def test_reads_ushort_and_short_little_endian(tmp_path): ...   # values 0..65535 / -32768..32767 round-trip
def test_reads_big_endian_short_as_native(tmp_path):            # header "# AmiraMesh BINARY 2.1"
    v = LazyAmiraVolume(p); assert v.dtype == np.dtype("int16") and v.dtype.isnative
    np.testing.assert_array_equal(v[:], data)
def test_reads_avizo_banner(tmp_path): ...                      # "# Avizo BINARY-LITTLE-ENDIAN 2.1"
def test_reads_field_name_other_than_data(tmp_path): ...        # "Lattice { float ScalarField } @1"
def test_refuses_label_field(tmp_path):                         # "Lattice { byte Labels } @1"
    with pytest.raises(AmiraFormatError, match="label"): LazyAmiraVolume(p)
def test_refuses_two_lattices(tmp_path): ...                    # match="more than one"
def test_refuses_compressed_lattice(tmp_path): ...              # "@1(HxZip,1234)", match="compressed"
def test_refuses_int_and_double(tmp_path): ...                  # match="int"
def test_raw_volume_flip_rows_then_decimate(tmp_path):          # ny = 7, d = 2 (ny not ≡ 1 mod d)
    v = RawVolume(p, 0, (4, 7, 6), np.dtype("u1"), downscale=2, flip_rows=True)
    np.testing.assert_array_equal(v[:], data[::2, ::-1, :][:, ::2, ::2])
def test_writer_states_type(tmp_path):                          # each of u1, i2, u2, f4
    write_amira_volume_streamed(p, [slab], shape, 10.0, dtype=dt)
    assert f"Lattice {{ {name} Data }} @1" in head and f" {name}, uniform" in head
    np.testing.assert_array_equal(LazyAmiraVolume(p)[:], data)
def test_writer_byte_header_unchanged(tmp_path): ...            # dtype=uint8 header lines equal today's, version line aside
```

- [ ] **Step 2: Run.** `pytest tests/test_io_amira_types.py -v` — Expected: FAIL (types not read).
- [ ] **Step 3: Implement.** `_raw.py`; move the slab logic out of `LazyAmiraVolume._read` into
  `RawVolume._read` (ASCII stays in `LazyAmiraVolume`); extend the header parse; refuse
  int/double, labels (`Labels` field name or a `Materials` block), more than one `Lattice`
  declaration, and `@1(` compression, each with its own message. Writer: type name in the `Lattice`
  and `Content` lines; `DataWindow "0.000000 255.000000"` kept for byte and left out for other types
  *[call: Amira computes its own window]*; data always written little-endian.
- [ ] **Step 4: Run.** `pytest tests/test_io_amira_types.py tests/test_io_amira.py
  tests/test_lazy_volume.py tests/test_amira_golden.py -v` — Expected: all pass.

---

### Task 2: MRC reader

**Files:**
- Create: `pandorica/io/mrc.py`, `tests/mrc_helpers.py`
- Test: `tests/test_io_mrc.py`

**Interfaces:**
- Consumes: `RawVolume` (Task 1).
- Produces in `mrc.py`:
  - `class MrcFormatError(ValueError)`.
  - `@dataclass(frozen=True) class MrcHeader`: `nx, ny, nz, mode, mx, my, mz, cell (3 floats),
    axes (mapc, mapr, maps), amin, amax, amean, next, ext_type (bytes), nversion, imod_stamp,
    imod_flags, tilt_current (3 floats), origin_stored (3 floats), byte_order ("<" | ">")`.
  - `read_mrc_header(path: str) -> MrcHeader`.
  - `class LazyMrcVolume(RawVolume)`: `__init__(self, path, downscale=1)`; attributes `format =
    "mrc"`, `header`, `dims` (nz, ny, nx), `spacing` (cell / (mx, my, mz), Å), `pixel_size`
    (`spacing[0]`, or `None` when a placeholder or `mx == 0`), `origin` (zeros: index frame),
    `imod_origin` (Å, IMOD sign), `tilt_angles` (`tilt_current`), `flipped_rows: bool`.
- `tests/mrc_helpers.py`: `make_mrc(path, data, *, mode=None, byte_order="<", stamp=b"DD\0\0",
  cell=None, axes=(1, 2, 3), ext=b"", ext_type=b"", nversion=20140, imod=True, imod_flags=0,
  origin=(0, 0, 0), tilt=(0, 0, 0), amin=None, truncate=0) -> None` — writes a header by
  `struct` at the offsets in `scratch-workspace/formats/imod-docs/mrc_format.txt`.

- [ ] **Step 1: Write the failing tests:**

```python
@pytest.mark.parametrize("mode,dt", [(0, "u1"), (1, "i2"), (2, "f4"), (6, "u2"), (12, "f2")])
@pytest.mark.parametrize("bo", ["<", ">"])
def test_reads_every_mode_in_both_byte_orders(tmp_path, mode, dt, bo): ...  # values equal, dtype native
def test_stamp_4441_is_little_endian(tmp_path): ...
def test_zero_stamp_detected_by_sizes(tmp_path): ...            # big-endian file, stamp 0 → read right
def test_odd_extended_header_offset(tmp_path): ...              # next = 131: first voxel right
def test_pixel_size_from_cell_over_mx(tmp_path):                # nx=40, mx=20, cell x=400 → 20.0
def test_placeholder_pixel_size_is_none(tmp_path): ...          # cell = size × 1.0 → pixel_size None; spacing kept
def test_axis_map_000_read_as_123(tmp_path): ...
@pytest.mark.parametrize("axes", [(2, 1, 3), (1, -2, 3), (3, 2, 1)])
def test_refuses_other_axis_orders(tmp_path, axes): ...          # match="axis order"
@pytest.mark.parametrize("mode", [3, 4, 16, 101])
def test_refuses_modes(tmp_path, mode): ...
def test_refuses_packed_4bit(tmp_path): ...                      # mode 0, imod_flags 16
def test_signed_bytes_by_imod_flag(tmp_path): ...                # stored int8 -128..127, flag 1 → uint8 0..255
def test_signed_bytes_by_amin_without_stamp(tmp_path): ...       # imod=False, amin=-5 → shifted
def test_fei_rows_reversed_only_with_valid_nversion(tmp_path):   # ext_type b"FEI1", imod=False
    assert LazyMrcVolume(p20140).flipped_rows and not LazyMrcVolume(p0).flipped_rows
    np.testing.assert_array_equal(LazyMrcVolume(p20140)[:], data[:, ::-1, :])
def test_imod_origin_sign(tmp_path):                             # stored (100, 50, 20), flags 4 → (-100, -50, -20)
def test_short_file_refused_on_opening(tmp_path): ...            # truncate=10, match="expected"
def test_warns_when_y_smaller_than_z(tmp_path): ...              # (4, 3, 20) volume: warning names `clip rotx`, still loads
def test_slab_reads_equal_whole_read(tmp_path): ...              # v[2:5], v[3], downscale 2
def test_reads_imod_written_signed_bytes(): ...                  # tests/data/imod/full.mrc (Task 6 fixture) — skip until it exists
```

- [ ] **Step 2: Run.** `pytest tests/test_io_mrc.py -v` — Expected: FAIL (`pandorica.io.mrc` missing).
- [ ] **Step 3: Implement** `read_mrc_header` and `LazyMrcVolume` per the MRC table of the spec.
  Byte order: stamp `44 44`/`44 41` → `<`, `11 11` → `>`, else try both and keep the one whose
  mode is in {0,1,2,3,4,6,12,16,101} and whose sizes are positive and fit the file; both or
  neither → `MrcFormatError`. Data start `1024 + next`. Warn (via `warnings.warn`) when Y or Z
  spacing differs from X by more than 1%; the dataset layer turns the warning into a log note.
- [ ] **Step 4: Run.** `pytest tests/test_io_mrc.py -v` — Expected: all pass (the IMOD-fixture test
  skipped until Task 6).

---

### Task 3: MRC writer

**Files:**
- Modify: `pandorica/io/mrc.py`
- Test: `tests/test_io_mrc.py`

**Interfaces:**
- Produces: `write_mrc_volume_streamed(p: str, slabs: Iterable[str], shape: tuple[int, int, int],
  pixel_size_A: float, *, dtype, label: Optional[str] = None) -> None`. Same calling pattern as
  `write_amira_volume_streamed` (raw little-endian slabs of `dtype`, concatenated in Z order).

- [ ] **Step 1: Write the failing tests:**

```python
@pytest.mark.parametrize("dt", ["u1", "i2", "u2", "f4", "f2"])
def test_write_read_back(tmp_path, dt): ...                      # LazyMrcVolume(p)[:] == data, pixel_size == 12.5
def test_8bit_written_as_signed_with_flag(tmp_path):
    h = read_mrc_header(p); assert h.mode == 0 and h.imod_flags & 1 and h.nversion == 20140
    assert raw_first_byte == np.int8(data.flat[0] - 128)
def test_header_statistics(tmp_path): ...                         # amin/amax/amean/rms equal numpy's (stored values)
def test_label_names_pandorica(tmp_path): ...                     # "pandorica" and the version in label 1
@needs_imod
def test_imod_agrees_with_header_and_stats(tmp_path): ...         # `header -size -mode -pixel` and `clip stats`
```

- [ ] **Step 2: Run** — Expected: FAIL (`write_mrc_volume_streamed` missing).
- [ ] **Step 3: Implement.** Write a placeholder header, copy slabs in 1 MiB chunks (a multiple of
  8 bytes) while accumulating min, max, sum and sum of squares in float64 over the stored values
  (8-bit: stored as `value − 128` in `int8`), then seek to 0 and write the final header: mode from
  the type (0, 1, 2, 6, 12), `mx, my, mz` = size, cell = size × pixel size, axes 1, 2, 3, origin 0,
  `imod_stamp` 1146047817, `imod_flags` 1 for 8-bit else 0, `nversion` 20140, map `"MAP "`, machine
  stamp `44 44 00 00`, `nlabl` 1. `needs_imod` = `pytest.mark.skipif(shutil.which("header") is None
  and not os.path.isdir("/Applications/IMOD/bin"), ...)`, defined once in `tests/conftest.py`
  together with a helper `run_imod(*args) -> str` that sets `IMOD_DIR` and `PATH`.
- [ ] **Step 4: Run** `pytest tests/test_io_mrc.py -v` — Expected: all pass.

---

### Task 4: TIFF reader

**Files:**
- Create: `pandorica/io/tiff.py`
- Test: `tests/test_io_tiff.py`

**Interfaces:**
- Consumes: `ZIndexedVolume` (Task 1).
- Produces: `class TiffFormatError(ValueError)`; `class LazyTiffVolume(ZIndexedVolume)`:
  `__init__(self, path, downscale=1)`; attributes `format = "tiff"`, `dims`, `spacing = (1.0, 1.0,
  1.0)`, `pixel_size = None`, `origin` zeros, `imod_origin` zeros, `tilt_angles` zeros.

- [ ] **Step 1: Write the failing tests** (TIFF files written with `cv2.imwritemulti`):

```python
@pytest.mark.parametrize("dt", ["u1", "u2", "i2", "f4"])
def test_type_kept(tmp_path, dt): ...                             # values equal after the row flip
def test_rows_reversed_like_imod(tmp_path):
    np.testing.assert_array_equal(LazyTiffVolume(p)[:], pages[:, ::-1, :])
def test_int8_shifted(tmp_path): ...                              # → uint8, value + 128
@pytest.mark.parametrize("bad", ["i4", "f8", "rgb"])
def test_refuses_other_pages(tmp_path, bad): ...                  # match names the type
def test_refuses_single_page(tmp_path): ...                       # match="one page"
def test_refuses_imagej_images_mismatch(tmp_path): ...            # description "ImageJ=1.54\nimages=40\n", 2 pages
def test_page_ranges_and_downscale(tmp_path): ...                 # v[1:4], v[2], downscale=2 equals flipped[::2, ::2, ::2]
def test_upper_case_extension(tmp_path): ...                      # SEC01.TIF via open_volume_file (after Task 5)
@needs_imod
def test_same_way_up_as_tif2mrc(tmp_path): ...                    # LazyTiffVolume(t)[:] == LazyMrcVolume(tif2mrc(t))[:]
```

- [ ] **Step 2: Run** — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.** `cv2.imcount(path, flags=cv2.IMREAD_UNCHANGED)`; read a contiguous
  page run with `cv2.imreadmulti(path, start=a, count=n, flags=cv2.IMREAD_UNCHANGED)` (flags by
  keyword only); page-by-page when decimating. First page checked on opening (size, type, 2-D).
  The ImageJ `images=N` check reads only tag 270 of the first directory with `struct` (classic TIFF,
  `II`/`MM`, magic 42; BigTIFF, magic 43, is not checked).
- [ ] **Step 4: Run** `pytest tests/test_io_tiff.py -v` — Expected: all pass.

---

### Task 5: Volume dispatch and the section's volume

**Files:**
- Create: `pandorica/io/volume.py`
- Modify: `pandorica/stitch/dataset.py` (`Section`: new fields; `load_volume`, `open_volume`)
- Test: `tests/test_volume_dispatch.py`

**Interfaces:**
- Produces in `volume.py`: `VOLUME_EXTS = {".am", ".mrc", ".rec", ".tif", ".tiff"}`,
  `PLACEHOLDER_PX_A = 2.5`, `is_placeholder(px: Optional[float]) -> bool`,
  `volume_format(path: str) -> str` ("amira" | "mrc" | "tiff", by lower-cased extension; unknown →
  `ValueError`), `open_volume_file(path: str, downscale: int = 1)` → the lazy volume of Tasks 1, 2
  or 4.
- `Section` gains `volume_format: Optional[str] = None`, `graph_format: Optional[str] = None`,
  `pixel_size_full: Optional[float] = None` (resolved full-resolution Å for MRC, TIFF and IMOD
  sections; `None` keeps today's behaviour). `open_volume` and `load_volume` use
  `open_volume_file`; pixel size = `pixel_size_full or vol.pixel_size`, × downscale; a non-Amira
  volume with neither raises `ValueError` naming `--pixel-size`. `load_volume` returns
  `np.asarray(open_volume_file(path, downscale))`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_dispatch_by_extension(tmp_path): ...       # .am/.mrc/.rec/.tif/.tiff and upper case → right class, .format
def test_unknown_extension(tmp_path): ...           # .png → ValueError
def test_section_open_volume_mrc_sets_pixel_size(tmp_path): ...   # header 15 Å, downscale 2 → 30.0, origin zeros
def test_section_tiff_needs_pixel_size(tmp_path):
    with pytest.raises(ValueError, match="--pixel-size"): s.open_volume()
def test_section_uses_resolved_pixel_size(tmp_path): ...          # pixel_size_full=8.0 on a TIFF → 8.0
def test_load_volume_equals_open_volume(tmp_path): ...            # for each format, downscale 1 and 2
```

- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** as in the Interfaces block.
- [ ] **Step 4: Run** `pytest tests/test_volume_dispatch.py tests/test_lazy_volume.py
  tests/test_amira_golden.py -v` — Expected: all pass.

---

### Task 6: IMOD model reader and writer, and the IMOD fixtures

**Files:**
- Create: `pandorica/io/imod.py`, `tests/data/imod/make_fixtures.sh`, the fixture files it makes,
  `tests/data/imod/README.md` (what each fixture is and the IMOD version used)
- Test: `tests/test_io_imod.py`

**Interfaces:**
- Produces in `imod.py`:
  - `class ImodFormatError(ValueError)`.
  - Dataclasses `ImodContour(points: np.ndarray [P, 3] float64, flags: int)`,
    `ImodObject(name: str, flags: int, contours: list[ImodContour])` with properties
    `is_open` (flag bit 3) and `is_scattered` (bit 9), `ImodMinx(oscale, otrans, orot, cscale,
    ctrans, crot)` (each `np.ndarray` (3,)), `ImodModel(name, xmax, ymax, zmax, flags, pixsize,
    units, objects: list[ImodObject], minx: Optional[ImodMinx])`.
  - `read_imod_model(path: str) -> ImodModel`.
  - `write_imod_model(p: str, coords_A: np.ndarray, pixel_size_A: float, size_xyz: tuple[int, int,
    int], *, name: str = "microtubules") -> None`.
- Fixtures (all small; made by `make_fixtures.sh` with IMOD 5.1 from a Python-written pattern
  volume of 50 × 40 × 12 at 10 Å): `full.mrc`, `sub.mrc` (`trimvol -x 11,40 -y 6,35 -z 3,10`),
  `rot.mrc` (`clip rotx full.mrc`), `bin2.mrc` (`newstack -bin 2`), `pattern.tif` and
  `pattern_tif2mrc.mrc`; models from `point2model` on known points: `on_full.mod`, `on_sub.mod`
  (`-image sub.mrc`), `sub_on_full.mod` (`imodtrans -i full.mrc on_sub.mod`), `on_rot.mod`
  (`-image rot.mrc`), `flip.mod` (`imodtrans -Y -T`), `on_tif.mod` (`-image pattern.tif`),
  `objects.mod` (`imodjoin` of an open, a closed and a scattered model), `nobit10.mod` (bit 10
  cleared with Python), the half-pixel trio `half.mrc`, `half.mod`, `half_painted.mrc`
  (`imodmop -3dscat -mask 255 -mode 0`), and the point lists as `.txt`.

- [ ] **Step 1: Make the fixtures.** Write and run `make_fixtures.sh`; commit-size check:
  `du -sh tests/data/imod` below 1 MB.
- [ ] **Step 2: Write the failing tests:**

```python
def test_reads_objects_and_contours(): ...      # objects.mod: 3 objects, flags open/closed/scattered, points equal the .txt
def test_reads_minx_of_subvolume_model(): ...   # on_sub.mod: cscale (10,10,10), ctrans (-100,-50,-20)
def test_skips_mesh_and_unknown_chunks(): ...   # a model with a MESH chunk and an unknown sized chunk added by the test
def test_refuses_not_imod(tmp_path): ...        # b"IMODV1.1" / random bytes, match="IMOD"
def test_writer_round_trip(tmp_path):
    write_imod_model(p, coords, 10.0, (64, 48, 6)); m = read_imod_model(p)
    assert len(m.objects) == 1 and m.objects[0].is_open and m.objects[0].name == "microtubules"
    np.testing.assert_allclose(m.objects[0].contours[0].points[0], [x/10 + .5, y/10 + .5, z/10], atol=1e-4)
    assert m.units == -10 and m.pixsize == 10.0 and (m.xmax, m.ymax, m.zmax) == (64, 48, 6)
    assert all(c.flags & 16 for c in m.objects[0].contours)   # "wild", as point2model sets
@needs_imod
def test_writer_read_by_imod(tmp_path): ...     # `model2point -contour` gives the same points; `imodinfo` reads it
```

- [ ] **Step 3: Run** `pytest tests/test_io_imod.py -v` — Expected: FAIL (module missing).
- [ ] **Step 4: Implement** per `scratch-workspace/formats/imod-docs/binspec.txt`: big-endian;
  `IMOD` `V1.2`; 232-byte header; `OBJT` 176 bytes, `CONT` 16 bytes + 12 per point, `MESH` 20-byte
  header then `vsize` × 12 and `lsize` × 4 bytes (no size field); every other chunk id is followed
  by its byte size and skipped unless it is `MINX` (72 bytes); `IEOF` ends. A file that ends before
  `IEOF` raises. Writer: header flags bits 10, 12, 13, 15 set (Z from −0.5, tilt angles stored
  correctly), one `OBJT` with flag bit 3, contours with flag bit 4, `MINX` with oscale = cscale =
  pixel size and zero translations and rotations, `IEOF`.
- [ ] **Step 5: Run** `pytest tests/test_io_imod.py tests/test_io_mrc.py -v` — Expected: all pass
  (the IMOD-written MRC test of Task 2 now runs).

---

### Task 7: IMOD frame and the model-on-volume checks

**Files:**
- Modify: `pandorica/io/imod.py`
- Test: `tests/test_imod_frame.py`

**Interfaces:**
- Consumes: `read_imod_model` (Task 6); a volume with `dims`, `spacing`, `imod_origin`,
  `tilt_angles` (`LazyMrcVolume`, `LazyTiffVolume`).
- Produces:
  - `UNIT_TO_A = {-12: 0.01, -10: 1.0, -9: 10.0, -6: 1e4, -3: 1e7, -2: 1e8, 1: 1e10, 3: 1e13}`.
  - `microtubule_contours(model, objects: Optional[Sequence[int]] = None) -> list[np.ndarray]` —
    open, not scattered, ≥ 2 points; `objects` numbered from 1; a number the model lacks raises
    with the list of the model's objects (number, name, kind, contour count).
  - `model_points_A(model, pixel_size_A, objects=None) -> np.ndarray` — `[N, 4]`
    `[id, (x − 0.5)·px, (y − 0.5)·px, z·px]`, ids from 0 in contour order.
  - `model_pixel_size_A(model) -> Optional[float]` — header `pixsize × UNIT_TO_A[units]` when
    units ≠ 0, else MINX `cscale[0]`; placeholder → `None`.
  - `check_model_on_volume(model, vol, model_path: str, volume_path: str) -> List[str]` — raises
    `ImodFormatError` in the cases of the spec's IMOD section (bit 10 missing *[call: refuse,
    "save the model again in 3dmod"]*; flip flag; MINX offset; MINX rotation when flag bit 15 is set
    *[call: without bit 15 the rotation is not compared and a note says so]*; MINX spacing vs
    `vol.spacing[0]` unless either is a placeholder; points more than 1 voxel outside `vol.dims`).
    Returns a list of notes (strings) for the log.

- [ ] **Step 1: Write the failing tests** (fixtures of Task 6; expected coordinates from IMOD):

```python
def test_half_pixel_rule_matches_imodmop():
    idx = model_points_A(read_imod_model(HALF_MOD), 1.0)[:, 1:]
    centres = ball_centroids(LazyMrcVolume(HALF_PAINTED)[:])        # from IMOD's painting
    np.testing.assert_allclose(idx, centres, atol=0.15)
def test_model_on_its_subvolume_accepted(): check_model_on_volume(m_sub, LazyMrcVolume(SUB), ...)
def test_subvolume_model_on_full_volume_refused():
    with pytest.raises(ImodFormatError, match="imodtrans -i"): check_model_on_volume(m_sub, full, ...)
def test_converted_model_matches_imodtrans():                    # sub_on_full.mod on full.mrc accepted,
    ...                                                          # points = on_sub points + (10, 5, 2) voxels
def test_rotated_volume_model_accepted(): ...                    # on_rot.mod + rot.mrc
def test_rotated_model_on_unrotated_volume_refused(): ...        # on_rot.mod + full.mrc, match="imodtrans -i"
def test_flip_flag_refused(): ...                                # flip.mod, match="flipped"
def test_spacing_mismatch_refused(): ...                         # on_full.mod + bin2.mrc
def test_tiff_placeholder_spacing_accepted(): ...                # on_tif.mod + pattern.tif
def test_points_outside_refused(tmp_path): ...                   # a written model shifted by 3 voxels
def test_missing_bit10_refused(): ...                            # nobit10.mod, match="3dmod"
def test_objects_selection_and_missing_object(): ...             # objects.mod: default → 1 contour set;
    # microtubule_contours(m, [4]) raises, message lists "1", "2", "3" and their kinds   (Review Focus 2)
def test_model_pixel_size_units(): ...                           # units -9, pixsize 1.2 → 12.0; placeholder → None
```

- [ ] **Step 2: Run** `pytest tests/test_imod_frame.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement.** MINX offset: start = (`vol.imod_origin` − ctrans) / cscale, refused
  when any |start| > 0.01; checked only when the model has MINX. Rotation: |crot − tilt| > 0.01°.
- [ ] **Step 4: Run** `pytest tests/test_imod_frame.py tests/test_io_imod.py -v` — Expected: all pass.

---

### Task 8: Loading a stack: graph dispatch, pixel sizes, pairing checks, folder scan, options

**Files:**
- Modify: `pandorica/stitch/dataset.py` (`Dataset.notes`, `load_dataset`, new
  `stack_volume_type`, `graph_output_format`), `pandorica/io/amira.py` (`sort_tomogram_files`),
  `pandorica/stitch/cli.py` (`run_stitch` parameters, notes, early type check)
- Test: `tests/test_dataset_formats.py`

**Interfaces:**
- Consumes: Tasks 5 and 7.
- Produces:
  - `load_dataset(folder: str, *, pixel_size: Optional[float] = None, imod_objects:
    Optional[Sequence[int]] = None) -> Dataset`; `Dataset.notes: List[str]`.
  - `stack_volume_type(dataset) -> Tuple[Optional[str], Optional[np.dtype]]` — ("amira" | "mrc",
    common native dtype) over sections with a volume (an in-memory array counts as "amira");
    raises `ValueError` naming the sections when Amira and MRC/TIFF volumes are mixed or data
    types differ.
  - `graph_output_format(dataset) -> str` — "imod" when every section that has a graph has
    `graph_format == "imod"`, else "amira".
  - `run_stitch(..., pixel_size: Optional[float] = None, imod_objects: Optional[str] = None, ...)`
    (docstring `:param:` lines become the command-line help; `imod_objects` is "1,3").
  - `sort_tomogram_files`: graphs are `.am` spatial graphs and `.mod`; `.csv` no longer listed;
    two volumes with the same stem raise `ValueError` naming both.

- [ ] **Step 1: Write the failing tests** (folders built from Task 2/4/6 helpers and fixtures):

```python
def test_mrc_with_imod_models(tmp_path): ...            # 2 sections; coords = model_points_A; formats set
def test_imod_with_amira_volume_refused(tmp_path): ...  # match="MRC it was drawn on"
def test_amira_graph_outside_mrc_volume_refused(tmp_path): ...   # graph offset beyond 1 voxel
def test_amira_graph_on_tiff_noted(tmp_path): ...       # note mentions row order
def test_pixel_size_override(tmp_path): ...             # TIFF + --pixel-size 9 → pixel_size_full 9
def test_pixel_size_conflict_refused(tmp_path): ...     # MRC at 15 Å, --pixel-size 12 → ValueError
def test_pixel_size_ignored_for_amira(tmp_path): ...    # note says ignored; coords and volume as without it
def test_placeholder_needs_pixel_size(tmp_path): ...    # MRC at 1.0 Å, no option → match="--pixel-size"
def test_imod_graph_only_pixel_size(tmp_path): ...      # .mod alone: header units → Å; none → error
def test_mixed_volume_formats_refused(tmp_path): ...    # sec01.am + sec02.mrc
def test_mixed_types_refused(tmp_path): ...             # stack_volume_type on u1 + u2 MRC
def test_duplicate_stem_refused(tmp_path): ...          # sec01.mrc + sec01.rec
def test_unpaired_graph_noted(tmp_path): ...            # extra.mod pairs nothing
def test_csv_not_listed(tmp_path): ...
def test_upper_case_extensions(tmp_path): ...           # SEC01.MRC + SEC01.MOD   (Review Focus 1)
def test_model_without_microtubules_noted(tmp_path): ...   # closed-only model → 0 MTs + note   (Review Focus 3)
def test_graph_output_format_ignores_sections_without_graph(tmp_path): ...   # (Review Focus 5)
def test_amira_stack_loads_as_before(tmp_path): ...     # golden stack: coords equal read_segmented_points, no notes
def test_cli_exposes_new_options(): ...                 # `pandorica stitch --help` lists --pixel-size, --imod-objects
```

- [ ] **Step 2: Run** `pytest tests/test_dataset_formats.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement.** In `load_dataset`, for each section: set `volume_format` and
  `graph_format` by extension; for MRC/TIFF volumes open the header, resolve the pixel size (spec
  "Pixel size") into `pixel_size_full`, turn reader warnings into notes; read graphs (`.am` as
  today; `.mod` by `read_imod_model`, refused with an Amira volume, checked with
  `check_model_on_volume` with an MRC/TIFF volume, else pixel size from the option or
  `model_pixel_size_A`); run the inside-box check for Amira graphs on MRC/TIFF volumes; refuse
  mixed Amira and MRC/TIFF volumes by extension. Amira-only stacks take exactly today's path.
  `run_stitch` parses `imod_objects`, passes both options, prints `ds.notes` with `_say`, and calls
  `stack_volume_type` before the image steps when the stack has volumes.
- [ ] **Step 4: Run** `pytest tests/test_dataset_formats.py tests/test_entry.py tests/test_smoke.py
  tests/test_amira_golden.py -v` — Expected: all pass.

---

### Task 9: Export in the input's format and data type

**Files:**
- Modify: `pandorica/stitch/stitch.py` (`_warp_volume_zblend`, `export_stitched`),
  `pandorica/stitch/accel.py` (`warp_volume_torch`)
- Test: `tests/test_export_formats.py`

**Interfaces:**
- Consumes: `stack_volume_type`, `graph_output_format` (Task 8), `write_mrc_volume_streamed`
  (Task 3), `write_amira_volume_streamed(..., dtype=)` (Task 1), `write_imod_model` (Task 6).
- Produces: `_warp_volume_zblend(..., dtype=np.uint8, ...)` keeps its signature (16-bit float is
  warped as 32-bit float and cast back); `warp_volume_torch(..., dtype=np.uint8, ...)` loses
  `vmax` and clamps to `np.iinfo(dtype)` for integer types, not at all for float. `export_stitched`
  writes `stitched_volume.mrc` or `.am` and `stitched_model.mod` or `stitched_spatialGraph.am`;
  `written` keys stay `"volume"` and `"graph"`; the log names the formats read and written and the
  data type. Raw slabs are written as `np.dtype(dtype).newbyteorder("<")`.

- [ ] **Step 1: Write the failing tests:**

```python
@pytest.mark.parametrize("dt", ["i2", "u2", "f4", "f2"])
def test_cpu_export_keeps_type_and_values(tmp_path, dt): ...    # MRC stack in → .mrc out, same dtype; identity
    # poses reproduce the input voxels exactly (negative int16, values above 255, float fractions)
def test_amira_16bit_in_amira_16bit_out(tmp_path): ...         # .am ushort → stitched_volume.am "ushort"
def test_big_endian_input_written_little_endian(tmp_path): ... # big-endian MRC in → values right in output
def test_tiff_in_mrc_out(tmp_path): ...                        # same way up as the TIFF reader shows it
def test_imod_in_imod_out(tmp_path):                           # stitched_model.mod; identity poses: points
    ...                                                        # equal the input model's (pixel frame, ±1e-3)
def test_downscale_2_mrc_imod(tmp_path): ...                   # Review Focus 4: model lines up with volume
@needs_gpu   # torch with CUDA or MPS; skipped otherwise
def test_gpu_keeps_negative_values(tmp_path): ...              # int16 −1000..1000 survive the clamp
@needs_imod
def test_overlay_matches_imodmop(tmp_path): ...                # one section, identity pose: imodmop of input
    # model on input volume == imodmop of output model on output volume (painted masks equal)
```

- [ ] **Step 2: Run** `pytest tests/test_export_formats.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement** per the spec's Export section; the pixel size for an IMOD model without
  a written volume is the sections' `pixel_size_full`.
- [ ] **Step 4: Run the whole suite and the linters:**
  `pytest -q` — Expected: all pass (today 347 passed, 3 skipped, plus the new tests; the golden test
  unchanged). `black --check pandorica tests` and `flake8 pandorica tests` — Expected: clean.

---

### Task 10: Acceptance on real data (outside CI)

**Files:**
- Create: `scratch-workspace/formats/acceptance/run.sh`, `.../RESULTS.md`

- [ ] **Step 1: Convert the curated stack** (Amira volumes on the external drive) to 8-bit MRC with
  pandorica's writer (checked with IMOD's `header` and `clip stats`), and the graphs to IMOD
  models with IMOD's `point2model -image <volume.mrc>` from the points in pixels (x/px + 0.5,
  y/px + 0.5, (z − z-origin)/px); also to 16-bit MRC (values × 257).
- [ ] **Step 2: Run** the stitcher on the Amira, the 8-bit MRC + IMOD and the 16-bit stacks
  (outputs under `/Volumes/Home Drive/pandorica_data/formats_acceptance/`), CPU path.
- [ ] **Step 3: Compare** against the spec's acceptance list: joins equal (any difference
  explained); poses within 0.01 pixel and 0.001° (16-bit) or equal (8-bit); 16-bit stitched volume
  within 129 grey levels of 8-bit × 257; Amira output voxel bytes equal to the output of `8f7b342`.
  Write the numbers and timings into `RESULTS.md`.

---

After Task 10: whole-branch code review by a fresh reviewer, fixes, the full suite and linters
again, then the commit Robert authorized. The documentation pass, the production scan and the pull
request follow as separate steps of his release flow.
