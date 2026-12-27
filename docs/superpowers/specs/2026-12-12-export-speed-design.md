# 1.12.0: a faster volume export, with the same bytes — design

Date: 2026-12-12. Branch `release/1.11.0` (PR #48), on top of `2ff5844`.
Robert asked to "look at export and see how can it be sped up". From the profile below I proposed
four changes (A to D); he answered "yes": build A, B and C, try D and keep it only if the bytes
match, in 1.12.0 on the same branch.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

After the speed-up of EXP-014 the export is about three quarters of a full-resolution run on a
large stack. A profile of that export (default settings, GPU on MPS) shows where the time goes:

| Part | Share of the export | Cause |
|---|---|---|
| Copying the temporary files into the final file | about two fifths | `write_amira_volume_streamed` reads the whole volume back and writes it again |
| Writing the temporary files and closing them | about a quarter | each section warped into `_tmp_secNN.dat` on the output drive |
| Warp fields on the node grid (`_CanvasGrid.field`) | about an eighth | one spline evaluation per interface and side; each interface's field is computed twice, for the top of one section and the bottom of the next, from the same warp in the same frame |
| GPU chunks: sampling grid, upload, download | about an eighth | building the sampling grid for each 4-slice chunk is slow; the input goes up as 32-bit floats and the output comes down as 32-bit floats and is converted on the processor |
| Inverting the fields slice by slice (`_SliceInverse`) | a few percent | fixed-point iteration on the node grid |
| Reading the inputs | about two percent | |

The output drive (USB, exFAT) writes about 100 MB/s (4 GB in 43 s), so writing the volume once
takes about half as long as the copy step costs. Today the export writes the volume twice and
reads it once.

A measurement on MPS (`scratch-workspace/export/mps_d.py`): uploading 8-bit data and converting on
the device, and converting to the output type on the device before downloading, give the same
bytes as today for every output type (8- and 16-bit integers, signed or not, 16-bit float), and
cut upload plus download per chunk by about a factor of nine: about a fifth of the GPU line
of the table on a large stack.

## Goals

1. A faster export: to about a quarter of today's time on a large stack, bounded by the drive.
2. No more than one output's size of free space needed in a fresh output folder (today two). A
   re-run into a folder that holds an earlier output still needs two: the earlier file stays until
   the new one is complete.
3. Byte-identical output on macOS: volume, graph, record and log.

## Non-goals

- No change to the warp arithmetic: the sampling grid is built with the same operations in the
  same order (a faster grid, folding the pose into the field, would change the last bit of some
  coordinates and so some voxels).
- No change to the CLI flags, the output names or formats, or the log's lines.
- No change to the GPU chunking: `gpu_chunk`, `auto_gpu_chunk` and `_per_slice_bytes` stay as
  they are (on MPS a different batch size could round the batched sampling grid differently).
- No new dependency.

## Anti-goals

- A partly written `stitched_volume.*` that looks complete after a failed or interrupted run.
- More memory than today beyond a few chunks.
- Output that depends on timing (thread scheduling).
- A run that hangs when the drive fills up or the writer fails.

## Approaches

Chosen by Robert from the four options above; each saves time independently.

- **A. Write each section straight into the final file.** The header needs only the shape
  (known before the first section: every section is opened at the start) and the pixel size.
  Removes the copy and the second volume's worth of disk space.
- **B. Write on a background thread** while the next chunk is warped. The main thread then waits
  on the drive only when the writer falls behind by more than a fixed number of bytes. Built
  last and kept only if the full-resolution run shows it saves time (macOS may already overlap
  some writing through its file cache).
- **C. Compute each interface's field once** and reuse it for the next section.
- **D. Convert on the device**, both ways, for the integer types only.

Considered and left out: a faster sampling grid on the device (changes bits, see Non-goals);
overlapping the field inversion with the GPU work (a few percent of the export at most, and the
drive is the bound once B is in); a free-space check before writing (not asked).

## Design

**Volume writers (A).** `pandorica/io/amira.py` gets `AmiraVolumeWriter(path, shape,
pixel_size_A, *, dtype, header=None)` and `pandorica/io/mrc.py` gets `MrcVolumeWriter(path, shape,
pixel_size_A, *, dtype, label=None)`. Both are context managers with `write(buf)` (raw C-order
little-endian bytes of `dtype`, in Z order), `end_slab()` and `close()`.

- They write to `<path>.partial` and rename it to `path` (`os.replace`) only when `close()`
  finds every byte of the shape written. An error inside the `with`, or a byte count that does
  not match, removes the partial file and raises; an existing file at `path` stays until the
  rename. If the rename itself fails (on Windows, an earlier output open in a viewer), the
  partial file is kept and the error names it. The data type is checked before the partial file
  is created.
- Amira: the header lines of `_lattice_header_lines`, the data, then `"\n"`, as
  `write_amira_volume_streamed` writes them, but the header in binary mode with `"\n"` line
  ends. The bytes on macOS and Linux do not change; on Windows the header was written in text
  mode with `"\r\n"` line ends, and pandorica's own reader (which looks for `"\n@1\n"`) could not
  read its output back.
- MRC: a 1,024-byte placeholder header, the data (8-bit flipped to signed as today), and the
  header rewritten at the end. The minimum, maximum, mean and standard deviation are gathered as
  `write_mrc_volume_streamed` gathers them today: in pieces of 1 MiB (less the remainder of the
  item size) counted from the start of each slab, the last piece of a slab shorter. `end_slab()`
  marks a slab's end; an empty slab adds nothing. That keeps the float64 sums, and so the header,
  byte-identical.
- `write_amira_volume_streamed` and `write_mrc_volume_streamed` stay (public; the tests use them)
  and become loops that feed each slab file into the writer, with `end_slab()` after each. The
  Amira one now also checks the byte count, as the MRC one already does.

**Background writing (B).** `pandorica/io/_raw.py` gets `BackgroundWriter(sink,
max_pending_bytes=512 MiB)`: a `ThreadPoolExecutor` with one worker, and a list of the futures not
yet finished. `write(buf)` and `end_slab()` submit the sink's call; before submitting,
the caller waits for the oldest futures (`result()`) while the pending bytes would pass the
bound, so at least one buffer is always allowed. A failed write raises its own exception in the
caller at the next `write`, `end_slab` or `close` (an `OSError` such as a full disk still reaches
the command line's error box); the caller never blocks on a dead thread, because it waits on
futures, not on a queue. On an error, or leaving the context manager with one, the pending
futures are cancelled and the worker is waited for before the sink is closed as failed, so the
partial file is never removed while it is open. One worker keeps the order, so the bytes cannot
depend on timing. A buffer handed to `write` belongs to the writer from then on: the warp
functions hand over each fresh, contiguous slice or chunk array instead of a `.tobytes()` copy,
so the memory stays about what it is today (the chunk being built plus up to 512 MiB waiting,
or one chunk when a chunk is larger).

**Export (A, B, C).** `export_stitched` opens one writer for the stitched volume (shape from the
section volumes opened at the start) wrapped in `BackgroundWriter`, passes it as `out=` to
`_warp_volume_zblend` / `warp_volume_torch` for each section, calls `end_slab()` after each
section, and closes it after the last. No temporary files. The interface fields are computed by
a small cache keyed by interface index: section `i`'s bottom is `0.5 · F(i−1)` and its top
`−0.5 · F(i)`, each `F(k)` evaluated once, with the same `FramedWarp(warp, frame_off(k), px)`
as today. The progress message "assembling volume" becomes "writing volume", shown while the
writer drains.

**Device conversion (D).** In `warp_volume_torch`, for the integer types (`uint8`, `int8`,
`int16`, `uint16`) only, from a fixed table: the input chunk goes to the device in its own type
(`np.ascontiguousarray` in this machine's byte order, as `torch.as_tensor` refuses negative
strides and foreign byte order) and is turned into float32 there, which is exact for these
types; the clamped samples are turned into the output type on the device and downloaded, a
plain truncation as numpy's cast. 16- and 32-bit float data keep today's processor conversion:
the measurement did not cover 16-bit subnormals, infinities or NaN, and Metal may treat them
differently. A type whose device cast fails the per-type test on MPS is left out of the table.

## Verification

- Unit tests (each seen failing first; whole files compared, headers included):
  - the writers give the same bytes as a copy of today's slab-file functions kept in the test,
    for every output type, with non-integer float data in slabs of 1–3 MiB whose sizes are not
    multiples of 1 MiB, and with writes that cut across pieces;
  - no `stitched_volume.*` after an error inside the writer, a short or long byte count, or an
    error in the background thread; an existing output stays until the rename;
  - `BackgroundWriter` keeps order, re-raises a failed write's own exception in the caller
    without hanging (a sink that fails on its third write, with more writes after it), and holds
    no more than the bound;
  - `export_stitched` writes no temporary files and evaluates each interface field once, with the
    same volume bytes as the code before (CPU path, and the torch path on the CPU device);
  - `warp_volume_torch` with device conversion gives the same bytes as the processor
    conversion for each integer type, with values at and around every half step and the type's
    limits (on MPS when present, otherwise on the CPU device), and for an in-memory volume that
    is a reversed view or big-endian.
- The test stacks at full resolution, as in EXP-014: record, log (without its times), graph and
  volume compared byte for byte, whole files, with `output_1.12.0` (EXP-015's run), and the export
  timed. The MRC copies of the checked stack at 8 and 16 bits (`formats_acceptance/mrc8`, `mrc16`)
  the same way against a run of `2ff5844`, which covers the MRC writer and its statistics. The
  export of a large stack also timed with B switched off, to show what B adds. Recorded as EXP-016.
- `pandorica/stitch/README.md` describes the export's writing (it names the temporary files).

## Left to the builder

The names of private helpers; where the field cache lives inside `export_stitched`; the test
fixtures.

## Rubber-duck review (2026-12-12)

An agent that did not write the design read it against the code. Folded in: the writer thread
must not hang when it fails (futures in place of a queue); D for the integer types only; the
MRC writer checked on real MRC stacks, with whole files and float data in the tests; the GPU
chunking frozen; the partial file kept when the rename fails; the memory bound in bytes with
buffers handed over, not copied; the Amira header in binary mode (a Windows fix); an empty slab
adds nothing; the data type checked before the partial file; the README. Its suggestion to build
B only after measuring A, C and D is taken as: B is built last and measured on and off.
Left out: an `fsync` before the rename (protects only against pulling the drive out mid-run, and
would add the cache flush to the export's time).
