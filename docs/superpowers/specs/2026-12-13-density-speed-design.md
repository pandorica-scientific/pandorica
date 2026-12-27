# The density step without reading the volume back — design

Short design (a speed change with no change of result). Robert chose option 1 on 2026-12-13.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

The density step of the track clean-up (1.14.0, `pandorica/stitch/refine/density.py`) reads the
stitched volume back from the file the export has just written. On Robert's data drive, a USB
spinning hard disk (measured: about 11 ms per separate read whatever its size, no gain from
threads, 105 MB/s streaming), each box it reads costs about 11 ms per slice the box spans.

Measured on the 1.14.0 outputs (`scratch-workspace/density-speed/count_reads.py`): every
stack needs several thousand template reads and, depending on its gap joins, from about a
hundred to more than a thousand join reads. On this disk that is tens of seconds per stack when
the volume is not in memory any more. On a large stack the step took about an eighth of the whole
run. Where the volume was still in memory (a small stack) the step took under a second.

The computing itself takes under a second. The export already holds every slice of the volume in
memory once, while it writes it, in Z order.

## Goals

- The density step reads nothing back from the file on every test stack: its log time drops
  from tens of seconds to about 1 s where the volume is not in memory any more.
- Every output is byte-identical to `output_1.14.0` on every test stack: graph, removed graph,
  record, volume. Only the log's times change (and its new count of crops read back).
- Correct in every case: a crop the step asks for that was not kept is read from the file, as now.

## Non-goals

- No change of method, setting, template count, threshold or result.
- No speed work on the other phases (registration, and warping and writing the volume, each take
  several times as long as the density step on a large stack).
- No change when the density step does not run (no `--refine-tracks`, no volume, `--downscale`
  above 1, no join across a missing section).

## Anti-goals

- A record or graph that differs from 1.14.0 in any byte.
- Memory that grows without bound with the stack (a stack with thousands of gap joins, or a
  float volume).
- A log whose order of lines changes.

## Approaches

1. **Keep the crops while the volume is written (chosen).** The export cleans up the graph (end
   steps 1–5) before the volume is written, lists the crops the density step will ask for (the
   template windows are drawn with a fixed seed, so they are known without the image; the joins'
   crops follow from their two rows), keeps those crops from the slices as they pass to the
   writer, and runs step 6 on the kept crops after the write. Byte-identical by construction;
   the cost is reordering the export.
2. Fewer and smaller templates (40 windows per kind, the template's own square only): about 3×
   fewer reads, so much of the time saved; changes the templates, so scores and possibly decisions.
   Not chosen.
3. Reads in the order they lie on the disk: at most a fifth faster (measured). Not chosen.

## Design

- **I/O** (`pandorica/io/_raw.py`): `KeptCrops`, the crops of a volume kept while it is written,
  served as `RawVolume.crop` serves them (same clipping, same first voxel, same values and type),
  reading from the written file only a crop it did not keep (counted). `CopyingWriter` hands each
  buffer to a `KeptCrops` and then to the real writer.
- **Density** (`refine/density.py`): the crop boxes are computed by functions shared with the
  reads, so the list and the reads cannot drift: `Probe.crop_box`, `Probe.crop_box_for`, the
  template windows in draw order (`template_windows`, consumed by `build_templates`), the step's
  crop (`step_box`, used by `score_step`), and `density_crops`, the list: the first
  `density_windows` windows of each kind and each join's crop first, then spare windows up to
  `density_windows` × 1.5 per kind, kept in that order of priority within a memory budget of
  256 MiB.
- **End steps** (`refine/end.py`): `prepare_merged` runs steps 1–5 and returns a `MergedRefine`
  with `density_crops(probe)` and `finish(density, density_skipped)` (step 6 and the output).
  `refine_merged` keeps its signature and result: `prepare_merged(...).finish(...)`.
- **Export** (`stitch.py`): the canvas, the slice counts, the Z origins and which sections are on
  slices are set from the headers before the graph; the graph is merged and the end steps 1–5
  run; the volume is written, through a `CopyingWriter` when the density step will run; step 6
  and the graph writing follow. The log keeps its order of lines. The density log line gains
  the number of crops read back from the file. The progress messages change order on every path
  (the microtubules are merged before the volume is warped): named in the changelog.

## Decided by the builder, to be checked by Robert

- The spare windows (×1.5 per kind) and the 256 MiB budget are module constants, not settings:
  settings go to the record, and these change no result.
- The log counts crops read back only when there are some: `, N crops read back from the file`.
- A crop is served from memory only on an exact match of the box asked for (not any box inside a
  kept one): the list and the reads come from the same functions, and a mismatch costs a read,
  counted in the log.
- The end steps are split in two (`prepare_merged`, `finish`) rather than run twice.
- One export order on every path (merge before the volume), not a second order for the case
  where the density step runs.
