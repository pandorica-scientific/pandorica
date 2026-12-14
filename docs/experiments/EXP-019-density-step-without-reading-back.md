# EXP-019 — The density step without reading the volume back (1.14.0)

- **Date:** 2026-12-13
- **Status:** done. Built into pandorica 1.14.0, which was not published: released in 1.14.1.
  The export lists the boxes of the stitched volume the density step of the clean-up will read,
  keeps them from the slices as it writes the volume, and runs the step afterwards from memory.
  The step takes 0.3–0.8 s in place of up to 78 s; every output is byte-identical.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images at full resolution, `stitch --refine-tracks` with defaults.
- **Code:** `release/1.14.0` working tree, run from a frozen copy of the code
  (`scratch-workspace/density-speed/code`). Design:
  `docs/superpowers/specs/2026-12-13-density-speed-design.md`; plan:
  `docs/superpowers/plans/2026-12-13-density-speed.md`. Machine: Apple M1 Pro, 10 cores, 32 GB;
  output on an external USB drive. Scripts (local, not in git):
  `scratch-workspace/density-speed/` (`drive_latency.py`, `count_reads.py`, `run_all.sh`,
  `compare.py`, `templates_before.py`, `export_before.py`).

## Question

The density step of 1.14.0 (EXP-018) took 58 s on FemalePN and 78 s on Monopoles, almost all of
it reading the volume the export had just written. Robert asked whether it can be made faster.
Where exactly does the time go, and can it go without changing a byte of any output?

## Setup

- **The drive** (`drive_latency.py`, page cache off): random reads of 4 KB and of 160 KB from the
  16.6 GB Monopoles volume, one at a time and from 4 and 16 threads; one streamed read of
  400 MB.
- **The reads** (`count_reads.py`): the step's inputs rebuilt from each 1.14.0 output graph (the
  traced runs and the joins across a missing section), and every box it asks the volume for
  recorded, the templates apart from the joins.
- **The change** (chosen by Robert from three options: the other two were fewer and smaller
  template windows, about 3 times fewer reads but different templates; and reads sorted by their
  place on the disk, at most a fifth faster, measured in EXP-018):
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
  for value before and after (`templates_before.py`); three small exports (Amira, MRC, a stack
  with a section without a volume) compared file by file before and after
  (`export_before.py`); the four stacks run with the frozen code and compared with
  `output_1.14.0`: graph, removed graph and record byte for byte, the volume by SHA-256, the log
  line by line with the date, paths and times masked (`compare.py`).

## Result

**The drive is a spinning disk.** A separate read costs about 11 ms whatever its size (4 KB:
median 10.9 ms; 160 KB: 11.0 ms); 4 or 16 threads give 9.3–11 ms per read, no gain. Streamed, it
reads 105 MB/s. So a box costs one seek per slice it spans.

**Reads of the 1.14.0 step** (read cold, so the small stacks are not helped by memory):

| Stack | Template boxes | Their slices (seeks) | Join boxes | Their slices | Step in the 1.14.0 run |
| --- | --- | --- | --- | --- | --- |
| Curated | 200 | 7,058 | 1 | 117 | 0.7 s (volume still in memory) |
| MaleMeiosis | 208 | 7,284 | 1 | 119 | 0.8 s (volume still in memory) |
| FemalePN | 205 | 6,591 | 8 | 1,022 | 58.1 s |
| Monopoles | 201 | 6,755 | 14 | 1,422 | 77.9 s |

Read cold, the curated and MaleMeiosis steps took 42 s and 71 s: in the runs their 2–3 GB volumes
were still in memory after the write; the 9.7 GB FemalePN and 16.6 GB Monopoles volumes were not.

**After the change** (four stacks, full resolution):

| Stack | Step | Export | Whole run | 1.13.0 run |
| --- | --- | --- | --- | --- |
| Curated | 0.7 → 0.3 s | 41.4 → 40.4 s | 61.1 → 60.1 s | 59.0 s |
| MaleMeiosis | 0.8 → 0.3 s | 49.3 → 49.6 s | 67.7 → 68.1 s | 64.4 s |
| FemalePN | 58.1 → 0.5 s | 215.7 → 161.8 s | 268.3 → 214.3 s | 212.0 s |
| Monopoles | 77.9 → 0.8 s | 387.8 → 310.9 s | 661.4 → 590.0 s | 557.2 s |

- No box was read back on any stack: the spare windows covered every window lost to padding.
- Every output is identical to `output_1.14.0`: graph, removed graph and record byte for byte,
  the volume by SHA-256, the log line by line apart from the date, the paths and the times.
- The templates, step scores and end-step results of the test stacks are equal value for value;
  the three small exports are equal file by file.
- The only visible change besides the times: the export's progress messages now name the merge
  of the microtubules first and end with "writing the graph".
- Monopoles still takes 33 s more than its 1.13.0 run: registration 199.0 s in place of
  186.7 s and image-fill 73.5 s in place of 64.4 s (phases this release does not touch), the
  export 310.9 s in place of 300.0 s. One run each, so how much of this is run-to-run spread is
  not known.

## Decisions

- A box is served from memory only on an exact match with a listed box: the list and the reads
  come from the same functions, and a mismatch costs one read, counted in the log.
- The end steps are split in two (`prepare_merged`, `MergedRefine.finish`) rather than run twice.
- One export order on every path, the merge before the volume, so the progress messages change
  order on every path too.
- The 1.5 spare windows per window wanted and the 256 MiB budget are constants, not settings:
  settings go to the record, and these change no result.

## Open

- The other phases: registration (about 200 s on Monopoles) and warping and writing the volume
  (about 310 s, of which streaming 16.6 GB to this drive needs about 158 s).
- On a large stack the progress bar stays at 0% while the end steps 1–5 run (0.1–3 s here).
