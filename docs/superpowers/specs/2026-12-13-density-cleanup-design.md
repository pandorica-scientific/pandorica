# Density in the track clean-up: re-centred gap joins, a review flag, a kinder short-track rule — design

Date: 2026-12-13. Version: 1.14.0 (assumed; Robert decides the number). Owner: Robert Kiewisz.
Updated after the design review and the build: the calls are listed as rulings in
`.superpowers/sdd/2026-12-13-density-cleanup/progress.md`.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

Robert judged all review cases of 1.13.0 against 1.12.0 (napari viewer, 2026-12-13): about 87%
were right, about 13% wrong. Two of his findings drive this change:

* The short-track rule of the clean-up (a chain under 250 Å is removed) removed a real piece in
  about two fifths of its cases (plus one tiny piece in the start rule). Removing a real piece
  loses data; a short junk track costs little.
* A join across one missing section ("gap join") is a straight step between the two ends. Robert:
  "along the new drawn connection … take a 3D cut along that line and refine the position based on
  MT density to fit MT better in the center, as sometimes it can be just a bit off." One gap join
  on the checked stack was wrong.

He asked for the ideas to be measured first. The measurement
(`docs/experiments/EXP-018-density-cleanup.md`, scratch scripts in
`scratch-workspace/density-1.13.0/`) found, on the test stacks:

* **Re-centring works.** On microtubules traced through sections k, k+1, k+2 with k+1 hidden, the
  straight step lies a median of about 60 Å from the true centre; re-centred within ±100 Å by the
  density, less than half of that. The same on every stack. A curve that leaves each end along its
  own direction is no better than the straight step. On lines already on a traced microtubule
  re-centring makes them slightly worse, so it is applied only to the untraced step.
* **Density cannot refuse a gap join.** The wrong join of the checked stack scores about the same
  (re-centred median) as lines 600 Å off any microtubule, and a join judged right on another
  stack scores lower than both. A refusal at 0.3 would drop about half of the joins judged right
  on that stack to catch the wrong one. So low density is a review flag.
* **Short pieces: the neighbour matters, not the density.** Every short piece Robert called junk
  that lies within 150 Å of another track sits on that track's density; every one he called real
  lies farther than 150 Å from any track. Density separates the remaining ones only weakly.
  *Correction (design review):* one of the real pieces and two of the near junk pieces belong to
  the start rule, which does not change. Of the short pieces the end rule judged, the new rule
  should keep the real ones, remove the near junk ones, and keep the junk pieces that lie far
  from any track: about 70% right in place of about 60%. (Measured in EXP-018: about 75%. One
  far junk piece is removed after all: it lies close to a shorter junk chain, which is still
  there when the piece is decided.)

Robert chose all three (2026-12-13): re-centre the gap joins, flag the ones with no visible
microtubule, and remove a short track only when another track lies within 150 Å. Then build,
review, fix and update the docs, with no commit (he commits).

## Goals

1. **Re-centre** every kept gap join whose step shows a microtubule: points every 100 Å along
   the density's path, within ±100 Å of the straight step, joining the two traced ends.
2. **Flag** every kept gap join whose step shows no visible microtubule (re-centred median score
   under 0.3): kept straight, marked in the graph and the record, for review in Amira. The flag is
   a weak screen, not a test of the partner (measured): lines 600 Å from any microtubule reach
   0.3 re-centred in about a quarter of the cases, real microtubule chords fall under it in about
   a tenth, and the simulated wrong partners score clearly above 0.3, so they would be drawn,
   not flagged.
3. **Short chains:** a chain under 250 Å is removed only when another kept chain comes within
   150 Å of it; an isolated short chain stays.
4. Every change is visible: Amira fields, `stitch_record.json`, `stitch_log.txt`.

## Non-goals

* No change to which gap joins are made: the flag never removes a join (anti-goal below).
* No re-centring of traced stretches or of joins between neighbouring sections.
* No change to the start rule (pieces under 100 Å). Robert's one contrary verdict (on a very
  short piece) is unconfirmed: asked, no answer yet.
* No smoothing of the kink at a join (Robert's note on one join): a separate request.
* No density step without a written volume (graph-only export, no section volumes) or at
  `--downscale` above 1 (not measured there): then goals 1–2 are skipped and the reason logged;
  goal 3 needs no density. With IMOD output and an MRC volume the step runs; IMOD models have no
  fields, so the flag then shows in the record and the log only (ruling, see the ledger).
* No new command-line option. The steps run with `--refine-tracks` (on by default) whenever the
  export writes the stitched volume.

## Anti-goals

* Losing or changing joins. Topology (which ends are joined) must equal 1.13.0's on all test stacks;
  only the path between the two ends of a gap join and the set of removed short chains may differ.
  `pandorica score` reads the interfaces' joins, from which the joins of removed chains are taken
  out: a short chain that is now kept and spans a cut brings its join back. So the checked stack's
  score stays the same only when no kept short chain spans a cut; validation checks `removed_joins`.
* Moving traced points. Traced rows stay exactly as in 1.13.0 (the density step runs after the
  smoothing and only adds rows). Expected differences in the chain labels at every re-centred
  join: `ChainLength` grows by the inserted points, `NJoints` by one (the inserted points lie in
  section k + 1), and `AtJoint` and `JointAngleDeg` change around it.
* Moving a path onto plain background. A step with a weak score stays straight.
* Silent edits (as in 1.13.0).

## Constraints

* As 1.13.0: uv environment; CI runs `uv run pytest -q`, `flake8`, `black --check`, `ruff check`
  (line length 100) and `scripts/sync_version.py --check`.
* `export_stitched` without refine settings behaves as before (golden tests unchanged).
* With `--no-refine-tracks` the output equals 1.13.0's.
* Deterministic: the same input gives the same output (fixed random seed for template windows).
* Memory: the stitched volume is large; read only small crops (memory-mapped).

## Approaches considered

* **A. Sample the stitched volume the export has just written** (chosen). The clean-up runs in
  `export_stitched` after the volume is written, and the volume and graph share one frame
  (`(xyz − origin) / pixel_size`). This is exactly what was measured. Needs a cropped read of a raw
  lattice (memory map). Cost: only when the volume is written; at `--downscale > 1` the voxels
  are coarser (not measured; see risks).
* **B. Sample each section's own tomogram through the inverse of its stitched map.** Works without
  the volume export and at full resolution, but needs a point-wise inverse of the Z-blended warp
  (the export inverts it only as canvas node fields per slice). More new geometry, more risk, and
  not what was measured. Left for later if graph-only runs need density.
* **C. A second pass after the export** (read the written graph and volume, rewrite the graph).
  Writes the graph twice and splits the clean-up in two places. Rejected.

## Design

### New module `pandorica/stitch/refine/density.py`

The measurement's method, as code (scratch `measure.py` / `sim_gaps.py` are the reference):

* **Probe** over a lazy volume with a cropped read: `voxel_A`, `origin` (x, y, z in Å), `crop`.
  `xyz → voxel (z, y, x) = (xyz − origin)[::-1] / voxel_A`. Sampling is trilinear
  (`scipy.ndimage.map_coordinates`, order 1) inside a crop; outside the volume gives NaN.
* **Frame** of a direction `d`: `u = d × ẑ` normalised (or `d × x̂` when `d` is within ~12° of
  z), `v = d × u`, signs chosen so `v·ẑ ≥ 0`. For a flat microtubule u is sideways, v mostly depth.
* **Cross-section** at axis points: a square grid in (u, v) of half width 400 Å (template 300 Å +
  search 100 Å), one voxel spacing, averaged along the axis. Rejected (None) when more than 5% of
  it is NaN or exactly 0 (outside the data or padding); else standardised (mean 0, sd 1), the bad
  cells set to 0.
* **Templates**: the mean cross-section of traced microtubules, cut to ±300 Å, one for flat
  (|d_z| ≤ 0.7) and one for steep tracks. Windows of 300 Å inside traced runs of one piece at least
  1000 Å long, starting at least 300 Å from either end of the piece, drawn with a fixed seed
  (`numpy.random.default_rng(0)`) until 100 per bin or 2000 draws. A bin with fewer than 20 windows
  uses the other bin's template; both under 20: density is skipped ("too few traced windows").
* **Score map**: normalised cross-correlation of the template with every window of the
  cross-section (`sliding_window_view`), so index (r, r) is no shift. One rule at every voxel
  size (design review): r = round(100 Å / voxel), t = round(300 Å / voxel), cross-section half
  width t + r voxels.
* **Path through the slabs**: slabs every 100 Å along the straight step (centres at 50, 150, …),
  each a cross-section averaged over ±100 Å along the step. Dynamic programming over the slabs'
  score maps: maximise the sum of scores minus 0.02 per voxel of shift change between neighbouring
  slabs, at most 3 voxels change per slab (per axis). **Pinned at both ends** (design review: the
  unpinned path started 80–145 Å off the traced ends on real joins, a hook): the first and last
  slab, half a slab step from the traced ends, lie at most ceil(3 / 2) = 2 voxels per axis from
  the step, paying the same penalty. Returns per slab the shift (du, dv) in Å and the score.
  Scores: **straight** = median score at no shift; **re-centred** = median score along the path.

### End steps (`refine/end.py`)

Order after the change (new or changed in bold):

1. joins of tracing breaks inside a section (as 1.13.0);
2. joins across one missing section (as 1.13.0);
3. **short chains**: chains under `end_min_length_A` (250 Å), shortest first, each removed only
   when a chain still kept comes within `end_short_near_A` (150 Å) of it (both resampled every
   `overlap_step_A`, 20 Å); the report lists the removed ones as before plus the nearest distance,
   and counts the short chains kept;
4. a chain lying on another (as 1.13.0);
5. seam smoothing (as 1.13.0);
6. **density at the gap joins** (only with a probe and templates), **after** the smoothing
   (design review: inserted rows would otherwise change the smoothing of traced rows): for each
   gap join still in a kept chain, score the straight step between its two rows, taken in the
   chain's own order. Re-centred score ≥ `gap_density_min` (0.3): insert one row per slab at the
   re-centred point, between the two joined rows. Under 0.3: no rows inserted; the join is
   flagged weak. A slab that is rejected (outside the data) is left out of the path; fewer than
   3 usable slabs, or one of sections k, k+1, k+2 not written to the volume: the join is reported
   as "not measured" and left as it is (neither moved nor flagged). Inserted rows are not
   smoothed.

**Inserted rows** (`RowInfo`): `section` = k + 1 (they lie in the skipped section), `piece` = −1
(no original piece), `row` = −1, `flags` = new `FLAG_GAP_PATH` (8). The two joined rows keep
`FLAG_GAP_JOIN`; a weak join's two rows also get new `FLAG_GAP_WEAK` (16).

**Report** (`EndReport`): `gap_density` — one entry per gap join still kept, in the order of
`gap_joins`: `{"join": [...same 6 ints...], "straight": float, "recentred": float,
"moved": bool, "weak": bool, "slabs": int, "edge_slabs": int, "median_shift_A": float,
"max_shift_A": float}` (`edge_slabs`: slabs whose path point lies at the search limit), or
`{"join": [...], "measured": false}`. `short_kept`: the short chains kept, listed like `short`,
each with `near_A` (the nearest kept chain, `null` when none is left); `short` entries gain
`near_A` too.
`density`: `{"volume": file name, "voxel_A", "templates": {"flat": n, "steep": n}}` or
`{"skipped": reason}`. The `gap_joins` and `short` formats stay as they are (scratch tools and
`pandorica score` read them).

**Fields** (`refine_fields`): `RefineJoin` per point: 1 break join, 2 gap join end, **3 gap join
end flagged weak**, **4 inserted point of a re-centred gap join**. `PieceId` is −1 at inserted
points. `GapJoins` per chain counts gap joins as half the rows flagged `FLAG_GAP_JOIN` (their two
rows are no longer neighbours); **`WeakGapJoins`** per chain counts the weak ones.
`SectionIdx` at inserted points is k + 1, so a re-centred gap join crosses two section boundaries
in the chain labels (`NJoints`, `AtJoint`); this is true to where the points lie.

### Export (`stitch.py`) and I/O

* `RawVolume.crop(lo_zyx, hi_zyx)` (new, `io/_raw.py`): the block `[lo, hi)` clipped to the
  volume, through `numpy.memmap` (full resolution, `downscale == 1` views only; honours
  `flip_rows` and `shift_signed_bytes`), returned in native byte order with its clipped `lo`.
  The MRC and Amira lazy volumes inherit it.
* `export_stitched`: when refining and the volume was written in this call at `--downscale 1`,
  open it (`open_volume_file`), build the probe (origin 0, voxel = the export's pixel size, the
  sections written) and pass it to `refine_merged(..., density=probe)`; otherwise pass `None` and
  the reason ("no volume written", "downscale N: measured at full resolution only").
* Record (`_refine_record`) and log (`_refine_log`): the new report parts; log lines such as
  `joins across a missing section: 20 re-centred (median shift 100 Å), 2 with no visible
  microtubule (RefineJoin 3), 0 not measured` and `short chains: 10 removed next to a track,
  10 kept`.

### Settings (`refine/settings.py`, written to the record)

`end_short_near_A = 150.0`, `gap_density_min = 0.3`, `density_slab_step_A = 100.0`,
`density_slab_half_A = 100.0`, `density_search_A = 100.0`, `density_template_half_A = 300.0`,
`density_max_jump_vox = 3`, `density_jump_penalty = 0.02`, `density_windows = 100`,
`density_window_len_A = 300.0`, `density_min_windows = 20`, `density_steep_dz = 0.7` (named
for what it decides), and `density_min_piece_A = 1000.0`, `density_window_margin_A = 300.0`,
`density_max_draws = 2000` (values from the text above, now in the record). Note: the measurement
used 300 template windows and cross-sections ±600 Å wide; the build uses 100 and ±400 Å (the area
the score uses). The normalised cross-correlation re-normalises each window, so only rejection
near data edges differs; the hidden-section check is rerun with the product code instead of
matching the scratch numbers.

## Tests (TDD)

* Synthetic volume with a tube (dark wall at radius ~110–125 Å, lighter lumen) along a known line
  in noise: templates from a traced line on it; straight score high on the tube, low 600 Å off;
  re-centring a line moved 60 Å off recovers the tube within one voxel; shifts never exceed
  ±100 Å and change by at most 3 voxels per slab; outside the volume → rejected slabs.
* `RawVolume.crop` equals the slab read for Amira and MRC (flipped rows), with clipping at edges.
* End steps: isolated short chain kept, short chain within 150 Å removed, shortest first;
  re-centred gap join inserts rows with section k+1, piece −1, flag 8, in order between the two
  joined rows; weak join keeps two rows and gets flag 16; `refine_fields` values 3 and 4, counts
  `GapJoins` and `WeakGapJoins`; no probe → steps 1–4, 6 as before and `density.skipped`.
* Export: refine with a written volume → record has `density` and `gap_density`; graph only →
  `skipped`.
* Existing tests: the 1.13.0 short-chain test changes with the rule (an isolated short chain
  now stays); all others unchanged.

## Validation on the test stacks

Run 1.14.0 as 1.13.0 was run (same settings), against 1.13.0:

* joins identical (topology); `pandorica score` on the checked stack identical;
* of the labelled short pieces of the end rule: the real ones kept, the junk near a track
  removed, the junk far from any track kept (as expected; see the correction above), with the
  distances the new rule measures;
* the hidden-section check rerun with the product code (pinned path): distance to the true
  centre of the straight step and of the path, the end angle of the path, slabs at the limit;
* every gap join either re-centred or flagged or not measured; the wrong gap join of the checked
  stack flagged; the gap joins of a large stack re-centred; median shift reported;
* run time added by the density steps (target: a small share of the run time of a large
  stack).

Written up as EXP-018 (measurement and validation).

## Risks

* `--downscale 2` or more gives voxels about twice as coarse: the method was measured only at full
  resolution. The flag threshold may not hold. The log states the voxel size; EXP-018 notes the
  limit.
* Inserted rows with `PieceId −1` may surprise tools that read `PieceId` (scratch review tools in
  napari_general and `scratch-workspace`). Product code must accept them (checked by tests).
* Templates from a stack with few long traced pieces fall back or skip; logged.

## Left to the builder

Names of private helpers, how the probe caches crops, the exact log wording, and test fixtures.
