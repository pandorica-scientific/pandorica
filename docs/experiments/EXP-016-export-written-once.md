# EXP-016 — The stitched volume written once (shipped in 1.12.0)

- **Date:** 2026-12-12
- **Status:** done. Shipped in pandorica 1.12.0. The export writes each warped chunk straight into
  the output file on a background thread, evaluates each interface's warp field once, and converts
  integer volumes on the graphics device. On Monopoles the export takes 310 s in place of 765. On
  macOS the output is byte-identical to the code before on every stack tested.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images and graphs; the curated stack converted to MRC with IMOD models, at 8 and
  at 16 bits (the files of EXP-011).
- **Code:** branch `release/1.11.0`, base `2ff5844`. Machine: Apple M1 Pro, 10 cores, 32 GB, export
  on the MPS graphics device; output on an external USB drive (exFAT) that writes about 100 MB/s.
  Scripts (local, not in git): `scratch-workspace/export/` (`bench_export.sh`, `run_without_b.py`,
  `mps_d.py`, `ref_mrc.sh`) and `scratch-workspace/speed/` (`profile_export.py`,
  `compare_runs.py`).

## Question

After EXP-014 the export was three quarters of a full-resolution Monopoles run: 765 s of 17
minutes. Where does that time go, and can it be cut without changing a byte of the output?

## Setup

- **Profile:** one full-resolution Monopoles export of `2ff5844` under `cProfile` (776 s under
  the profiler).
- **Identity:** each stack stitched at full resolution with the default settings, each run alone on
  the machine, and compared with the run of the code before: the stitch record value by value, the
  log line by line, and the stitched volume and graph as whole files, headers included (`cmp`).
  The four Amira stacks are compared with their EXP-015 runs (`<stack>/output_1.12.0/`, made from
  the same code as `2ff5844`); the two MRC stacks with runs of `2ff5844` made the same day.
- **The background thread on and off:** Monopoles once more with the background writer replaced by
  direct writing (`run_without_b.py`), the rest of the new code unchanged.
- **Bit for bit in the tests:** the writers of before are kept as references in
  `tests/test_volume_writers.py`; the new writers must give the same files for every data type and
  for writes that cut across the MRC statistics' pieces, including a float32 case whose statistics
  change if the pieces are summed in another order. `tests/test_export_writing.py` rebuilds the
  export of before (two field evaluations per interface, temporary files) and compares it with the
  new one on the CPU and the GPU, for Amira and MRC, and with a section without a volume.

## Result

**Where the time went (`2ff5844`, Monopoles, profiled).** Most of it was the disk. Each section was
warped into a temporary file, and the files were then copied into the output file: 16.6 GB written
twice and read once on a drive that writes about 100 MB/s.

| Part of the export | Time |
|---|---|
| Copying the temporary files into the output file | 322 s |
| Writing and closing the temporary files | about 200 s |
| Warp fields (radial basis functions) | 99 s |
| Graphics device (mostly building the sampling grid) | about 90 s |
| Inverting the fields | 31 s |
| Reading the sections | 12 s |

The warp field of each interface was evaluated twice: once as the top of the section below it and
once as the bottom of the section above, with the same arguments.

**What changed.**
- **Written once.** The warp hands each slice (CPU) or chunk (GPU) to a writer that streams it into
  the output file (`AmiraVolumeWriter`, `MrcVolumeWriter`). The MRC writer gathers its header
  statistics in the same 1 MiB pieces as before, restarted at each section, so the float64 sums
  are taken in the same order. The file is written as `stitched_volume.am.partial` (or `.mrc.partial`)
  and renamed when complete; a run that fails removes it and leaves an earlier output in place.
- **In the background.** One worker thread writes while the next chunk is warped, with at most
  512 MiB waiting (`BackgroundWriter`). An error in the worker stops the export in the main thread.
- **Each field once.** The field of an interface is kept from the section below for the section
  above, then dropped.
- **Integer types converted on the graphics device.** 8- and 16-bit volumes are sent to the device
  as they are and converted to float32 there, and the warped values come back in the output type;
  before, the processor converted both ways. Only `uint8`, `int16` and `uint16`, the types checked
  byte for byte on MPS and on the processor; float volumes keep the conversion of before.
- Not changed: the sampling grid on the graphics device and the size of its chunks. Building the
  grid another way changes the last bits of the sample positions.

**The same bytes.** Every stack gives whole files identical to the run before: the four Amira
stacks (volume and graph), and the 8- and 16-bit MRC stacks (volume and IMOD model). The record and
the log do not differ. No `.partial` or temporary file is left in any output folder.

**Faster.** Export time (the `export/warp` line of the log), before and after:

| Stack | Volume | Before | After |
|---|---|---|---|
| Curated (Amira, 8-bit) | 2.3 GB | 91.5 s | 41.1 s |
| MaleMeiosis | 3.3 GB | 125.5 s | 48.7 s |
| FemalePN | 9.8 GB | 390.0 s | 163.7 s |
| Monopoles | 16.6 GB | 765.4 s | 310.2 s |
| Curated, MRC 8-bit | 2.3 GB | 77.3 s | 44.9 s |
| Curated, MRC 16-bit | 4.7 GB | 184.6 s | 87.1 s |

The whole Monopoles run takes 9.6 minutes in place of 17.1 (576.6 s against 1,023.1 s); the other
steps take the same time within run-to-run variation (registration 192.0 and 196.7 s). The export
is still half of the run, and writing 16.6 GB once at 100 MB/s alone takes about 166 s.

**The background thread.** Without it, the Monopoles export takes 408.7 s in place of 310.2 s, and
the volume is the same. The thread is kept.

The other three changes were not timed one by one.

## Conclusion

- The export was limited by the disk. Writing the volume once, while the next chunk is warped,
  takes 55 to 61% off the export on the four Amira stacks and 42 to 53% on the MRC copies, with
  the same bytes.
- On a faster disk the saving from writing once is smaller and the warp's share larger; this was
  measured only on the drive described above.

## Not tried

- **Writing to the disk with `fsync` before the rename.** It would add the operating system's
  flush to the export time; a full disk is already reported, and the partial file is removed.
- **Converting float volumes on the graphics device.** float16's very small values, infinities
  and NaN were not checked against the processor's conversion.
- **A different sampling grid on the graphics device**, which would save part of its 90 s but
  change the last bits of the output.
