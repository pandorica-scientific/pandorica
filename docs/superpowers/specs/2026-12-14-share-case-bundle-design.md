# Sharing a case: `pandorica stitch --share`, replay and bench — design

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

Robert asked on 2026-12-13 and 2026-12-14 whether the run's output (the log, the record, the
page; `--dev` only mirrors the log to the terminal) lets us find what went wrong in a user's run
and improve the stitcher, given that users cannot send gigabytes of volumes per case. The answer
was: it shows *where* a run went wrong, not *why*, and it cannot be rerun. He then approved
building, as **1.15.0**, on the branch `release/1.14.0` (1.14.1 is not merged yet):

- a flag `--share` (his name; not `--dev`);
- before the run starts, the data-sharing terms in the console, read and agreed by typing `y` or
  `yes`; `n` or `no` runs as normal and saves nothing extra;
- at the end, a case bundle in the output folder and the default browser opened at an upload
  form;
- everything proposed to make a bundle useful: a recorder of what the run reads, the bundle
  writer, a stand-in volume that serves only what the bundle holds, a builder of stitched-volume
  boxes from section boxes, a check on our test stacks, and a bench runner;
- the extra data he agreed to: boxes of ±1000 Å around every unconnected end near a seam (the
  crop his seam inspector shows), so a bundle can be marked the way he marked a test stack.

His words, kept: "Just --share would be enough"; the terms "smaller just a main part about
sharing data and that this not constitute to software ownership"; "This will be display in
consol so need to be printed friendly to read"; "Console width should be adapted to a size of
console"; upload option A (a Google Form); "build the plan, review, develop, review fix,
documentation, commit and push same branch".

## Why

- Every improvement so far (EXP-009 to EXP-019) came from rerunning the stitch on the inputs
  and comparing with a truth. A user's log cannot be rerun.
- Users cannot send their volumes. But the stitch reads little of them: the image steps read the
  two faces of each cut at half or quarter resolution, the joins depend on the graphs (megabytes),
  and judging a join needs only the image near each end.
- A case we can rerun becomes a regression test, the way the curated stack is today.

## Goals

1. `pandorica stitch IN OUT --share` shows the terms, asks, and with a typed yes writes one zip
   file, the **case bundle**, next to the other outputs; then opens the upload form.
2. The bundle reruns today's stitch exactly: `pandorica replay BUNDLE OUT` gives the same
   stitched graph, removed graph and record (fields that are times, paths or the machine
   excepted) as the run that made it, without the volumes.
3. The bundle holds margin for research: the warp from images, joins judged from images,
   marking unconnected ends the way the seam inspector shows them.
4. `pandorica bench FOLDER` reruns every bundle in a folder with the current code and reports,
   per bundle and per cut, what changed against the bundle's own result, and the score against a
   truth file when one is there.
5. The seam inspector (`napari_general`, a local project) opens a bundle.
6. Nothing changes for a run without `--share`: same outputs byte for byte, no measurable extra
   time.

## Non-goals

- Sending anything. The user uploads the zip by hand, through the form.
- Whole faces at full resolution (several gigabytes more; Robert chose no). Microtubules the tracing
  missed on both sides of a cut stay out of reach.
- Writing the stitched volume in a replay: the bundle cannot hold it.
- Asking for consent without a terminal (a cluster job script, a pipeline): that run goes on
  without `--share` (Robert's option A).
- A licence, assignment or signature: the terms are a typed agreement only.

## Anti-goals

- A bundle that silently holds less than the run read: a rerun would differ and we would not
  know why. A read outside the bundle stops with a message naming the missing box.
- Personal details the user did not mean to send: the home folder in paths is replaced by `~` in
  the bundle's copies; nothing about the machine beyond what the log already lists.
- A prompt that hangs or a browser that takes over the terminal on a cluster.
- Slowing every run: the bundle is cut from reads the run makes anyway.

## Approaches considered

1. **Capture during the run (chosen by Robert).** A recorder wraps the section volumes; what the
   image steps read is copied as they read it; the full-resolution boxes, face stacks and
   overviews are cut from the slices the export already reads to write the stitched volume (as
   the seam pictures and the density boxes are today). Extra cost: writing the zip. The
   byte-identical rerun proves the bundle complete.
2. **A separate command after the run** (`pandorica share OUT`). Leaves the stitch untouched but
   reads the volumes a second time (tens of thousands of scattered boxes on a large stack, minutes
   on a spinning disk at 11 ms a read), cannot know what the run read, and the consent belongs to
   the run.
3. **Work out the pieces in advance** from the graphs and poses, without a recorder. Same reads
   as 1, but completeness rests on a prediction; a later change that reads a new region breaks
   the rerun silently until the check catches it.

## Design

### What the user sees

**The flag.** `run_stitch(share: bool = False)` gives `--share/--no-share` through the options
built from the signature (`pandorica/cli.py:209-246`). A second parameter, `share_consent=None`,
has no annotation, so it is not a command-line option (`_is_exposable`).

**The terms**, before anything else. In `_stitch_callback`, before `_startup_panel`, when
`share` is true:

- `pandorica.share.terms.ask(console)` prints a panel the full width of the console (Rich
  `Panel(expand=True)`, padding 1 × 2, yellow border, title `--share: data-sharing terms,
  version 1`). Layout as in `scratch-workspace/share/preview.py`: the lead words bold, the
  numbers yellow, the terms in a two-column grid so wrapped lines hang under the text, a blank
  row between terms. It is printed as `Text`, never as markup. Version 1 is the preview's
  wording, the one Robert saw last and approved ("rest is ok"), word for word; `{contact}` is
  `CONTACT`:

  > **This run will also save a case bundle:** your microtubule graphs and the file headers; a
  > copy of every section at a quarter of its resolution, and the image slices the stitch read;
  > full-resolution boxes around microtubule ends near each cut (on a dense stack, up to about
  > half of your volume); and the run's log, record and report. A bundle can be several
  > gigabytes.
  >
  > **Nothing is sent.** You decide whether to upload the bundle. By uploading it you agree
  > that:
  >
  > 1. **Your data stay yours.** You keep all rights in them.
  > 2. **Use.** You give Robert Kiewisz, the author and owner of pandorica, a non-exclusive,
  >    royalty-free right to use them only to develop, test and validate pandorica and its
  >    future extensions, including keeping them as a test case.
  > 3. **Confidential.** Only people who work on pandorica and are bound by the same
  >    confidentiality see your data. Results are shown only in a way that does not reveal your
  >    unpublished data.
  > 4. **No software rights.** Sharing gives you no ownership of pandorica or of changes made
  >    using your data, and no rights beyond its licence (PolyForm Noncommercial 1.0.0). Your
  >    right to publish your own results is not affected.
  > 5. **Deletion.** Ask at any time and your data are deleted: {contact}. Copies in routine
  >    backups go when those backups expire.
  > 6. **Personal data** (your name or e-mail from the upload, user names in file paths) are
  >    handled under the GDPR, only for this purpose.
  > 7. **Law.** Czech law applies.

  `terms.txt` in the bundle is this text as plain lines (no styling), with the contact filled
  in. Any change to the wording is a new version number.

  The first paragraph was corrected in the final review, before release: the preview said
  "small parts of your images near each cut" and "Your full volumes are not included", but a
  bundle holds a quarter-resolution copy of every section, the slices the image steps read and
  full-resolution boxes that on a dense real stack came to about half of the volume. Version 1
  had never been shown to anyone, so it stays version 1. The `--share` help and the bundle's
  `README.txt` list the same pieces.
- Below the panel: `  Agree and save the bundle? Type y or yes, or n or no: `. The answer is
  stripped and lowercased. `y`/`yes` agree; `n`/`no` decline; anything else asks again; an empty
  line or the end of input (EOF) declines.
- When standard input or standard output is not a terminal, or the process is not in the
  terminal's foreground (a cluster job script, a pipeline, a job started with `&`), the panel is not printed; one yellow line says `--share needs an answer typed in a
  terminal: this run goes on without it.` and the run goes on without `--share`.
- Ctrl-C at the prompt ends the command as Ctrl-C does during a run: the `aborted` panel, exit
  130.
- Agreeing returns a `Consent(terms_version=1, answer="yes", agreed_at=<local ISO time with
  offset>)`; declining returns `None` and the CLI calls `run_stitch(share=False)`.
- `run_stitch(share=True)` called from Python without `share_consent` asks the same way through
  `ask`. Tests and our own validation scripts pass `share_consent=Consent(...)`; this is
  documented in the docstring as the way for code that has asked for agreement itself.

**When sharing is not set up.** The upload form's address and the contact address live in
`pandorica/share/terms.py` (`UPLOAD_FORM_URL`, `CONTACT`). While either is empty, `--share`
prints `--share is not available in this build: no upload form is set.` and the run goes on
without it. Robert fills both before the release; a build without them never shows a broken
link.

**The end of the run.** The done panel (`_summary_panel`) gets three rows after `log`:

```
bundle   <out>/pandorica_case_2026-12-14_0912.zip
size     300 MB
upload   the upload form is open in your browser
```

The size is in whole megabytes below 1 GB and in gigabytes with one decimal from 1 GB up
(`size     7.5 GB`).

The browser is opened by `pandorica.share.browser.open_form(url) -> bool` only on a desktop:
macOS and Windows unless the session is over SSH (`SSH_CONNECTION`, `SSH_CLIENT` or `SSH_TTY`
set); Linux and other systems only with `DISPLAY` or `WAYLAND_DISPLAY` set and not over SSH.
It asks `webbrowser.get()` and refuses the text browsers that would take over the terminal
(`lynx`, `links`, `elinks`, `w3m`, `www-browser`). When it does not open, the row reads
`open <url> to upload the bundle`. Tests never open a browser (the opener is injected).

**A run that fails.** A failure (an exception) still writes the bundle from what was captured,
marked `"status": "failed"` in its manifest; the error panel is followed by the bundle line and
the upload link (the browser opens as for a finished run). Ctrl-C writes the bundle too but does
not open the browser (the user stopped on purpose); the link is printed. SIGTERM (usually a time
limit) deletes the partial bundle: there is no time to write it.

**The log.** At the start, under Settings: `share       : yes (terms version 1, agreed
2026-12-14 09:12)`. At the end, a `--- Case bundle ---` block: the path, the size, the size of
each kind of piece, and the seconds the bundle cost. Nothing is added to `stitch_record.json`:
the record stays identical with and without `--share`.

### The bundle

One ZIP file, entries stored without compression (images barely compress; reading a box must
not need decompressing a whole entry), written as `<name>.zip.partial` while the run goes and
renamed when complete. Name: `pandorica_case_<YYYY-MM-DD_HHMMSS>.zip` in the output folder. Bundles from users are
untrusted: entries are read only by names the manifest lists, `.npy` without pickles, every
`.zarray` checked, and a bundle with any compressed entry is refused naming it (pandorica stores
every entry; this closes deflate bombs).

| Entry | What |
|---|---|
| `manifest.json` | format version 1, pandorica version, consent, status (finished / failed / stopped), the run's settings (the `run_stitch` arguments; paths with the home folder as `~`), the device, each section (name, input file names, the volume's header attributes, full-resolution shape and type), the list of arrays below, the size of each kind of piece, notes (for example "full-resolution boxes left out: the run used --downscale 2") |
| `terms.txt` | the terms as agreed |
| `README.txt` | what is inside, in plain words, and how to open the arrays |
| `inputs/` | each graph file, byte for byte; for each volume a **header stub**: the file's own header bytes and nothing else (Amira: up to the data, at most the first 32 KB the reader reads; MRC: 1024 bytes plus the extended header; TIFF: an empty file, the attributes are in the manifest) |
| `volumes/<section>/<array>/` | image arrays in the Zarr version 2 layout, uncompressed, written by our own code (no new dependency): `.zarray` (shape, chunks, dtype, fill 0, no compressor) and one raw file per chunk present, named `z.y.x`. Absent chunks were not saved. Any Zarr reader (Python, napari, Fiji) opens them. |
| `stitched/density/` | the blocks of the stitched volume the density step read, one `.npy` file each, listed in the manifest with their boxes |
| `geometry/` | what the stitched-box builder needs: `export.json` (pixel size, canvas size and offset, each section's slice count and frame pose, the coarse grid's spacing, the type of the volume, the device) and `fields.npz` (the warp field at the grid nodes of each cut, as the export evaluated it) |
| `run/` | copies of `stitch_log.txt`, `stitch_record.json`, `stitch_report.html`, `stitched_spatialGraph.am` and `stitched_spatialGraph_removed.am` (or the IMOD outputs), whichever exist; the home folder is replaced by `~` in the text files, and in the report page also where it is written HTML-escaped (`O'Brien` as `O&#39;Brien`). For an IMOD stack the bundle also holds `run/stitched_spatialGraph.am`, an Amira copy of the stitched graph with its point fields (`SectionIdx` and the others), written by the export's own Amira graph writer from the same rows, so the seam inspector and `pandorica truth` work on IMOD stacks too |

**The arrays of each section** (index space and origin in the manifest):

| Array | Holds | For |
|---|---|---|
| `read_d<d>` | every plane the image steps read at downscale `d`, exactly as read (every d-th plane, row and column); shape = the decimated volume, chunks (1, 256, 256) | rerunning the rotation, shift and image fill exactly |
| `quarter` | the whole section averaged over blocks of 4 × 4 × 4 voxels (rounded back to the input type); chunks (1, 256, 256) | the warp from images, an overview of the section (flips, order, missing material) |
| `full` | full-resolution boxes, sparse; chunks (16, 64, 64); a chunk any box touches is stored whole | joins judged from images, marking, the density step after a change |

**The full-resolution boxes** (`full`), planned before the volume is written (from the chains
before the clean-up's end steps, which only join or remove ends, never add one; kind 2 widened
by 250 Å for the seam smoothing):

1. Every microtubule end of the section, from the end to the nearer face of the section plus 10
   slices beyond the end, ±500 Å across.
2. Every *unconnected* end within 1000 Å of a seam in the stitched graph (a vertex of degree 1,
   as the seam inspector lists them, `napari_general/seam_ends.py`): the inspector's crop in
   the stitched volume, ±1000 Å across and ±1500 Å in depth (`_tomo_box`,
   `inspect_seams.py:792-796`), mapped back to the sections it covers (its *source footprint*:
   the box's corners through each section's inverse frame pose, widened by the largest warp
   displacement at the grid nodes inside it, plus 2 voxels; its z range cut to each section's
   slices).
3. The source footprint of every block the density step read (a run that changes the joins can
   then rebuild its own blocks, as far as they fall inside).

**How the pieces are captured.** Measured on our stacks: the image steps read whole planes
(`ZIndexedVolume.__getitem__` takes an int or a slice of z, `pandorica/io/_raw.py:396-407`);
the export reads every slice of every section once, in order (CPU `vol[k]`, GPU `vol[z0:z1]`).
So:

- `pandorica/io/volume.py` gains a recording hook: while a `ReadRecorder` is installed
  (`with recording(recorder):`), `open_volume_file` returns a `RecordingVolume` that forwards
  every attribute to the reader and reports each `__getitem__` to the recorder with the path,
  the downscale and the planes read. Header attributes are captured at the first open of each
  path.
- Outside the export, the recorder stores the planes in `read_d<d>` (a plane already stored is
  not stored again).
- During the export (the export says when, through a share hook), the planes are not stored as
  reads; they pass to two taps: the `quarter` tap (block means, 4 slices at a time) and the
  `full` tap (copies the planned boxes' chunks; a chunk is written when its last slice has
  passed). With `--downscale` other than 1 the export reads decimated planes: the `quarter` tap
  averages what it gets to the same quarter grid when the factor divides 4, and the `full` boxes
  are left out with a note.
- The export gains a `share` hook object, called like the seam keeper (`_seam`,
  `stitch.py:520-536`): any exception in a share hook turns sharing off for the run with one
  warning (`the case bundle was left out: …`) and never fails the run. Hooks: `plan` (the final
  stitched graph and the export geometry, before `_write_volume`), `reading_export` (on, off),
  `keep_density` (each block `KeptCrops.crop` returns, kept or read back from the file, through a
  new optional `on_crop` callback).
- Chunks go into the ZIP as they are complete, so memory holds only the chunks in progress.

**A size limit.** The form takes at most 10 GB a file. The bundle has a budget of 8 GB
(`BUNDLE_BUDGET_BYTES`). The planner knows each piece's size before the export writes the volume
(`read_d<d>` is already captured; `quarter` and the boxes follow from the shapes and the chunks
planned). Over budget, pieces are dropped in this order until it fits, each drop a note in the
manifest and a warning in the log: the every-end boxes (kind 1) from the most crowded section
down, then the unconnected seam-end boxes (kind 2) cut by cut from the last, then the density
footprints (kind 3), then `quarter`; if it is still over, the bundle is kept and the log warns
that the form takes at most 10 GB a file. Sizes count whole chunks of the input's type. The same
drops apply when the output drive has less free space than the planned size plus 1 GB. `read_d<d>`, the density blocks, the geometry, the inputs and the run copies
are never dropped: without them the bundle cannot be rerun.

**The machine.** Bundles come from other machines (Linux clusters, Windows, x86 processors)
and are rerun on ours. OpenBLAS rounds fits differently by processor and thread count
(`pandorica/stitch/pipeline/parallel.py:22-26`), so poses may differ in the last digits and,
rarely, a join. The manifest records what decides this: the platform and processor, numpy's
linear-algebra library and its version (from `numpy.show_config`), the thread variables
already in the log, the number of workers the run used. The replay's check says, beyond
"byte for byte": per cut, the joins added and removed and the largest change of each pose (Å
and degrees); and when the bundle's machine differs from this one, the verdict says so
(`differs; the bundle was made on Linux x86_64 with OpenBLAS: differences in the last digits are
expected`). The bench judges by joins and scores, not bytes, and `--against PREVIOUS_BENCH`
takes the "before" column from an earlier bench run on this machine (for example of the last
release), so a change the machine made is not blamed on the code.

### Rerunning a bundle: `pandorica replay BUNDLE OUT`

1. Read the manifest; extract `inputs/` to `OUT/.bundle_inputs/`.
   An OUT folder that holds a stitch run's results (`stitch_record.json` without a
   `replay_check.txt`) is refused before anything is written: `OUTPUT holds a stitch run's
   results: choose an empty folder`. An earlier replay's folder may be used again.
2. Install a **bundle overlay** in `pandorica/io/volume.py` (`with bundle_volumes(bundle,
   folder):`): `open_volume_file(path)` for a header stub returns a `BundleVolume` instead of
   reading the stub.
3. `BundleVolume` has what the stitch reads (measured: `shape` as `ceil(n/d)` per axis, `dtype`,
   `format`, `pixel_size` at full resolution, `origin`, and for MRC and TIFF `dims`, `spacing`,
   `imod_origin`, `tilt_angles`; `flipped_rows`, `physical_size` when the reader had them).
   `__getitem__` serves planes from `read_d<d>`; `crop(lo, hi)` (full resolution) from `full`.
   A plane or chunk not in the bundle raises `MissingBundleData` naming the section, the
   downscale, the planes or the box. No read is ever filled with zeros silently.
4. Run the stitch with the bundle's settings, the device setting included, through
   `run_stitch(..., replay=<bundle>)` (`replay` has no annotation: not a command-line option).
   With `replay` set, the export does everything it does when it writes a volume (same canvas,
   same z mapping, same graph) but skips `_write_volume`; the density step reads its blocks from
   `stitched/density/` (`BundleCrops`), and a block the bundle lacks is built by the stitched-box
   builder from `full`, or raises `MissingBundleData`. The seam keeper is off (no seam pictures).
5. Compare with the bundle's `run/` copies and write `OUT/replay_check.txt`: graphs byte for
   byte, the record byte for byte after setting `pandorica_version` equal when the versions
   differ, and per cut the joins added and removed. The command prints the verdict line
   (`same as the bundle` or what differs) and exits 0 either way; `--json` prints the comparison.

### The stitched-box builder

`pandorica/share/stitched.py`: `StitchedView(geometry, source)` with `render(lo_zyx, hi_zyx,
lenient=False) -> ndarray` gives a box of the stitched volume:

- It uses the export's own code, not a copy: the per-slice part of `_warp_volume_zblend`
  (`stitch.py:300-356`) moves into a function the export and the builder both call, taking an
  output window. The export's output stays byte-identical (checked on the test stacks).
- The inverse field of each slice is found as the export finds it, warm-started from the
  section's previous slice (`_SliceInverse`, `stitch.py:248-297`): the builder runs the slices of
  a section from its first in order, caching what it needs.
- It matches the CPU export to the bit. A bundle made on a graphics card (CUDA or MPS: the export
  truncates instead of rounding, `accel.py:25-30`) differs by at most one grey level; the density
  blocks stored in `stitched/density/` keep the exact rerun exact on every device.
- `source` is any full-resolution box reader: the bundle's `full` array, or a real volume.
  Missing source data raises `MissingBundleData`; with `lenient=True` (the inspector) it is
  filled with 0 and a coverage mask is returned with the box.

### The bench: `pandorica bench FOLDER`

For each `*.zip` bundle in `FOLDER`: replay it into `OUT/<bundle stem>/` (default `OUT` =
`FOLDER/bench_<version>_<YYYY-MM-DD_HHMM>`), compare with the bundle's own result, and when a
truth file `<bundle stem>.truth.json` lies next to it, score both the bundle's record and the
replay's against it (`score_joins`, `pandorica/stitch/score.py:142-194`). A table per bundle and
cut: joins before and now, added, removed, and recall, precision and F1 before and now. A bundle
that needs data it does not hold shows `needs data the bundle does not hold: <message>` and the
bench goes on. `bench.json` holds everything, each replay's record included; `--json` prints it.
With `--against PREVIOUS_BENCH` the "before" columns come from that earlier bench (see The
machine).

### Truth from marks: `pandorica truth MARKS BUNDLE`

The scratch script `scratch-workspace/missed-joins-1.12.0/marks_to_truth.py` moves into the
package (`pandorica/share/truth.py`): it turns the seam inspector's marks on a bundle's stitched
graph into a truth file in the `pandorica score` format, next to the bundle as
`<bundle stem>.truth.json`. Rules as in the script (a `connect` across one seam is a join,
deduplicated; `real_end` an unmatched end; a tip used twice is skipped; a join contradicted by a
hand mark is skipped; `unsure` and `not_traced` are counted under `review`). It must handle the
refined outputs that the script could not: a chain may hold two pieces of one section, which
`scratch-workspace/refine-1.13.0/marks_eval.py` resolves with the graph's piece ids. The marks'
graph check (the SHA-1 of the vertices) is kept.

### The seam inspector on a bundle (`napari_general`)

`inspect-seams BUNDLE.zip`: the graph is the bundle's `run/stitched_spatialGraph.am` (read from
the ZIP); the volume is a `BundleStitchedVolume` with the same methods as `AmiraVolume` that the
inspector uses (`crop`, `to_voxel`, the voxel size, origin and shape), rendering through
`pandorica.share.stitched.StitchedView` in lenient mode (outside what the bundle holds the
picture is black). The marks file defaults to `<bundle stem>_seam_review.json` next to the
bundle; its graph path names the bundle and the entry. pandorica becomes an optional dependency
of `napari_general`, imported only for a bundle, with a clear message when it is missing.
`napari_general` has no commits and no remote: its files are copied to
`pandorica/scratch-workspace/napari_general_backup_2026-12-14/` before any change, and nothing
there is committed.

### Package

`pandorica/share/`: `terms.py` (text, version, `ask`, `Consent`, the two addresses), `browser.py`,
`store.py` (Zarr version 2 arrays in a ZIP: write chunks, read boxes, list what is present),
`bundle.py` (`BundleWriter`: the ZIP, the manifest, the copies; `Bundle`: opening one),
`capture.py` (`ReadRecorder`, `RecordingVolume`, the taps, the box planner, the export hooks),
`replay.py` (`BundleVolume`, the overlay, `BundleCrops`, `replay`, the comparison), `stitched.py`
(the builder), `bench.py`, `truth.py`. Subcommands `replay`, `bench` and `truth` in
`pandorica/cli.py`, declared like `score`.

## Sizes

Measured on our test stacks before the build (uncompressed, uint8; scripts in
`scratch-workspace/bundle-sizing/`); the build measures them again (EXP-021).

| Piece | Share of a bundle |
|---|---|
| `read_d2` + `read_d4` (what the image steps read) | about a third on a small stack, about a seventh on a large one |
| `quarter` (whole sections) | about a fifth on a small stack, about a fifteenth on a large one |
| `full`: every end, ±500 Å | a few percent on a small stack, about a quarter on a large dense one |
| `full`: unconnected seam ends, inspector crops (measured with ±1000 Å in depth, the inspector's ±1500 Å adds more) | the largest piece: about two fifths on a small stack, more than half on a large one |
| graphs, run copies, geometry, density blocks | a few percent |
| **total** | **about 7% of the volume on a small sparse stack, about a quarter on a large dense one** |

## Validation

- Unit tests for each part, with small volumes written to temporary MRC and Amira files.
- An end-to-end test on a small synthetic stack: stitch with `--share` (consent passed in code),
  replay the bundle, graphs and record identical; a bundle with one plane removed fails with
  `MissingBundleData` naming it.
- The builder against the CPU export, to the bit, on the synthetic stack and on boxes of a
  test stack.
- On the test stacks, recorded as EXP-021:
  1. without `--share`: volume, graphs and record byte-identical to `output_1.14.0` (the record
     apart from `image_fill`, which 1.14.1 added), as in EXP-020;
  2. with `--share`: the same outputs byte-identical to the run without it;
  3. the replay of each bundle: graphs and record byte-identical to its run;
  4. the bundle's size per piece, the run's extra time and memory;
  5. the inspector opening one bundle (run by the main session, which opens the window; a reviewer does not).
- Without `--share`, the run's time unchanged within noise.

## Release

Robert asked for the whole flow including "commit and push same branch": the build commits on
`release/1.14.0` and pushes, as for 1.14.1 (a code commit, then a docs commit). `_version.py`
becomes 1.15.0. If PR #49 is still unmerged at the commit, 1.14.1 is not released on its own: the
1.15.0 changelog block opens with "1.14.1 was not released: its changes, under 1.14.1 below, are
part of 1.15.0.", and PR #49 is retitled to name 1.15.0. `napari_general` is not committed (no
commits, no remote; his rule stands there).

## Left to the builder

- Names inside the package, the exact wording of the log block and `README.txt`.
- How `RecordingVolume` forwards attributes, as long as every attribute the stitch reads works.
- How the tests build their small volumes.
- The order of the tasks.
