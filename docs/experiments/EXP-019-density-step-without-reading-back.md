# EXP-019 — The density step without reading the volume back (1.14.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-13
- **Status:** done. Built into pandorica 1.14.0, which was not published: released in 1.14.1.
  The export lists the boxes of the stitched volume the density step of the clean-up will read,
  keeps them from the slices as it writes the volume, and runs the step afterwards from memory.
  The step takes under a second, about 1% of its former time on the large stacks; every output is
  byte-identical.
- **Data kind:** real: the test stacks, with images at full resolution, `stitch --refine-tracks`
  with defaults.
- **Code:** `release/1.14.0` working tree, run from a frozen copy of the code. Design:
  `docs/superpowers/specs/2026-12-13-density-speed-design.md`. Machine: Apple M1 Pro, 10 cores,
  32 GB; output on an external USB drive (a spinning disk). Scripts (local, not in git):
  `scratch-workspace/density-speed/`.

## Question

The density step of 1.14.0 (EXP-018) spent almost all of its time on the large stacks reading the
volume the export had just written. The maintainer asked whether it can be made faster. Where
exactly does the time go, and can it go without changing a byte of any output?

## Setup

- **The drive** (page cache off): random reads of 4 KB and of 160 KB, one at a time and from 4 and
  16 threads; one streamed read of 400 MB.
- **The reads:** the step's inputs rebuilt from each 1.14.0 output graph (the traced runs and the
  joins across a missing section), and every box it asks the volume for recorded, the templates
  apart from the joins.
- **The change** (chosen by the maintainer from three options: the other two were fewer and
  smaller template windows, about 3 times fewer reads but different templates; and reads sorted
  by their place on the disk, at most a fifth faster, measured in EXP-018):
  - the export merges the microtubules and runs the clean-up's end steps 1–5 before it warps the
    volume (the graph does not depend on the volume);
  - the boxes step 6 will read are listed before the volume exists, by the same functions that
    read them: the template windows are drawn with a fixed seed from the traced runs, so they do
    not depend on the image, and a join's box follows from its two rows. The list holds the first
    100 windows of each kind and every join first, then 50 spare windows of each kind (a window
    on empty padding is not used and the next one drawn), within 256 MiB;
  - while the volume is written, each slice on its way to the file gives these boxes their part;
  - step 6 runs after the write on the kept boxes. A box it asks for that was not kept is read
    from the file, as before, and counted in the log.
- **Checks:** the templates, step scores and end-step output of the test stacks compared value
  for value before and after; three small exports (Amira, MRC, a stack with a section without a
  volume) compared file by file before and after; every test stack run with the frozen code and
  compared with the 1.14.0 output: graph, removed graph and record byte for byte, the volume by
  SHA-256, the log line by line with the date, paths and times masked.

## Result

**The drive is a spinning disk.** A separate read costs about 11 ms whatever its size; 4 or 16
threads give no gain. Streamed, it reads 105 MB/s. So a box costs one seek per slice it spans.

**Reads of the 1.14.0 step.** The step asks for about 200 template boxes, which together span
several thousand slices, so several thousand seeks. The join boxes add more where joins cross a
missing section. On the stacks whose volume was still in memory after the write, the step was
fast; on the largest stacks it was not, and it took most of a minute or more.

**After the change:**

- On every test stack the step now takes under a second. The export is about 20–25% faster on the
  two largest stacks, and the whole run about 10–20% faster there. On the small stacks the whole
  run does not change.
- No box was read back on any stack: the spare windows covered every window lost to padding.
- Every output is identical to the 1.14.0 output: graph, removed graph and record byte for byte,
  the volume by SHA-256, the log line by line apart from the date, the paths and the times.
- The templates, step scores and end-step results of the test stacks are equal value for value;
  the three small exports are equal file by file.
- The only visible change besides the times: the export's progress messages now name the merge
  of the microtubules first and end with "writing the graph".
- The largest stack still takes about 6% longer than in its 1.13.0 run, in phases this release
  does not touch (registration about 7% longer, image fill about 14%), and its export 4% longer.
  One run each, so how much of this is run-to-run spread is not known.

## Decisions

- A box is served from memory only on an exact match with a listed box: the list and the reads
  come from the same functions, and a mismatch costs one read, counted in the log.
- The end steps are split in two (`prepare_merged`, `MergedRefine.finish`) rather than run twice.
- One export order on every path, the merge before the volume, so the progress messages change
  order on every path too.
- The 1.5 spare windows per window wanted and the 256 MiB budget are constants, not settings:
  settings go to the record, and these change no result.

## Open

- The other phases: registration, and warping and writing the volume. On a large stack writing
  the volume to this drive needs about half of the export's time at the drive's streaming speed.
- On a large stack the progress bar stays at 0% while the end steps 1–5 run (a few seconds at
  most).
