<p align="center">
  <img alt="pandorica.stitch" src="../../resources/assets/pandorica-tile-512.png" width="120">
</p>

# `pandorica.stitch` — serial-section tomogram stitcher

Automatic, no-landmark, whirlpool-safe stitching of a stack of serial-section
electron tomograms into one volume with a merged microtubule (MT) network.

> **New to the tool?** Start with [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) — a
> plain-language tour of the pipeline, no math required. This README is the
> dense reference.

The pipeline is **image-driven coarse→fine** when section volumes are present (the
common case): the **image** fixes each section's global pose — rotation, shift, and
anisotropic (knife-compression) stretch — and that one pose is applied to both the
volume and the microtubules; the **microtubules** then drive only the *fine residual
warp* on top of it. With only graphs (no volumes) it falls back to an **MT-pose
solve** (coarse MT-endpoint rotation search → relative rigid fits → poses chained
from section 0). It is self-contained (no GUI) and runs headless on a workstation, a
Mac (MPS), or a CUDA box.

```python
from pandorica.stitch.cli import run_stitch

if __name__ == "__main__":  # in a script: each worker process re-runs its top level
    run_stitch("path/to/sections")  # writes <input_dir>/stitched_output/
```

---

## Data model and units

* A section is an `[N, 4]` spatial graph of `[id, x, y, z]` points (microtubule
  centerlines); the in-plane warp acts on `(x, y)`, while `id` and `z` pass
  through untouched.
* Coordinates are in **Å**. Gates that depend on how densely microtubules are
  sampled (search distances, outlier residuals, warp safety) are expressed in
  **ρ**, the median nearest-neighbour spacing between the boundary ends of a face
  (`geometry.endpoint_rho`), which keeps them **portable across voxel sizes**. Lengths that describe
  microtubule *geometry* are physical constants in Å: the boundary zone (100 nm),
  the direction window behind a tip (15–115 nm), the join model's candidate
  radius (250 nm), and the thresholds of the track clean-up and the
  crossing guard (`refine/settings.py`, written to the record, not command-line options).
* Convention (**Z-up**): a section's *top face* = high-Z, *bottom face* = low-Z;
  the physically-adjacent pair across the gap between section *n* and *n+1* is
  `top(n) ↔ bottom(n+1)`.

## Input and output formats

A folder holds one volume per section and, optionally, one graph whose file-name stem contains
the volume's (`sec01.mrc` + `sec01.mod`; `sec01.am` + `sec01_spatialGraph.am`). Extensions are
matched in any letter case; files starting with `.` are skipped. The readers live in
`pandorica.io` and all return the same lazy `[Z, Y, X]` volume, read slab by slab.

| Input | Read | Pixel size | Frame |
|---|---|---|---|
| Amira volume `.am` | byte, sbyte, short, ushort, float; binary (either byte order) or ASCII, ASCII slab by slab after one scan of the file (`io/amira.py`) | header (BoundingBox) | Å from the BoundingBox corner (unchanged) |
| MRC `.mrc` `.rec` | modes 0, 1, 2, 6, 12; byte order from the machine stamp; signed bytes; extended header; FEI row order (`io/mrc.py`) | cell / grid; a value below 2.5 Å counts as none | index: voxel *i* at *i* × pixel size, from 0 |
| TIFF stack `.tif` `.tiff` | one page per slice; u1, i1, u2, i2, f4; rows in IMOD's order (`io/tiff.py`) | none: `--pixel-size` | index |
| Amira spatial graph `.am` | `read_segmented_points`: ASCII or binary, AmiraMesh or Avizo, either byte order | Å | Amira: the volume's frame, moved on loading by minus the volume's x, y origin (the BoundingBox corner), with a note when that origin is not 0; MRC/TIFF: the index frame |
| IMOD model `.mod` | open objects, one microtubule per contour (`io/imod.py`); `--imod-objects` picks objects | the paired volume's; alone: the model's, or `--pixel-size` | index = model coordinate − 0.5 in x and y |

Rules (each refusal names the file and, where one exists, the fix):

* **One volume format and one data type per stack.** Amira with MRC or TIFF, or sections of
  different types, stop before matching (`stack_volume_type`).
* **Pixel size.** A file's own calibration wins; `--pixel-size` fills in where there is none, and
  a calibration that differs from it by more than 1% stops the run. Amira files ignore the option.
  `--force-pixel-size` replaces every file's own value instead (MRC and TIFF headers, the Amira
  BoundingBox with its origin kept, the IMOD conversion), with a note per file whose value differs
  by more than 1%; Amira graphs are in Å and are never rescaled. The two options exclude each
  other. Both are kept in `stitch_record.json` (`load_options`) for `pandorica score --data`.
  32-bit header values are read as the shortest decimal that stores to them (23.2, not
  23.2000008).
* **One pixel size for the stack.** The pixel size most volumes share is the stack's (a tie: the
  finest); two sizes count as one when they put the volume's far edge less than half a voxel
  apart. A volume of another size, or whose voxels are not cubes (an MRC header's z spacing, an
  Amira BoundingBox's z extent), is read through `io/resample.ResampledVolume`: each axis that
  differs is resampled to cubes of the stack's size as slices are read (a tent over the old
  voxels, centred on each new one; voxel 0 stays at the origin). The section's `pixel_size_full`
  is then the stack's and its `describe()` names the old size; a note goes to the log, and a
  warning (`Dataset.warnings`) for voxels that are not cubes, naming the axis that differs, for
  z with the section's thickness both ways and its graph's z span, and what to do:
  `--force-pixel-size`, or the header when another axis differs from the stack's size too (a
  wrong spacing stretches the section). An MRC axis the header leaves uncalibrated is taken as
  x's, with a note. `stitch_record.json` lists the resampled sections (`"resampled"`). Graphs
  are in Å and stay as they are; the checks on loading use each axis's own spacing. A shared
  case's bundle keeps the volume's own planes (the replay resamples them again) and leaves the
  stitched-volume parts of such a section out.
* **Contrast** (`contrast.py`). Before the image step, each face it reads gets the
  asymmetry `(q99 + q01 − 2 q50) / (q99 − q01)` of its nonzero grey values: negative where dense
  matter is dark (a survey of the test stacks and shared cases counted 109 sections, 218 faces:
  210 have a dark tail, −0.37 to −0.16, 8 are too uniform to measure, asymmetry 0, and none
  leans bright). The sign
  most sections have is the stack's (a tie: dark). A section whose faces all have the other
  sign is read mirrored only when the rotation sweep finds more support at its cuts with it
  mirrored; a warning says so. Mirrored, a value `v` reads `c − v` (`Section.contrast_pivot`),
  the exact undo of an inversion made the same way (no value clipped; padding 0 again): `c` is
  one of `contrast.MIRRORS` (0, 1, 255, 1023, 4095, 16383, 32767, 65535, at least the section's
  largest face value unless 0; an integer type's own `min + max`; for half precision only
  those it holds exactly, 0 to 1023), the one that puts the
  section's median face grey value nearest the other sections' (`mirror_constant`). So 12-bit
  values in a 16-bit file inverted as `4095 − v` keep their level. `stitch_record.json` names
  the section with `c` (`"contrast_flipped"`). A shared case's
  bundle keeps its planes as the file holds them (the replay finds the flip again) and its
  stitched-volume parts as the stitch read them.
* **A model must be drawn on its paired volume.** An IMOD model is refused when its Z convention is
  the old one (flag bit 10), when it was saved flipped, when its `MINX` record shows another pixel
  size (>1%), rotation (>0.01°) or subvolume offset (>0.01 voxel), and next to an Amira volume. The
  message names `imodtrans -i <volume> <model> converted.mod`; models are not converted here.
* **Points against the volume.** With an MRC or TIFF volume, an Amira graph point more than
  one voxel outside in X or Y, or more than a quarter of the thickness beyond a Z face, stops
  the run (`io/volume.points_outside`); so does an IMOD model with a point outside. An Amira
  graph that fits its MRC only when moved by the header origin stops the run, naming the
  origin; one that fits only with cubes of the x spacing stops it naming
  `--force-pixel-size`. With an Amira volume there is no such stop: the graph is placed at the
  volume's BoundingBox origin, as Amira places it, or from its first voxel when more points
  fit so (a graph made for a copy without the origin; a note says which), and points outside
  are removed (next rule). A section that loses more than half its microtubules this way gets
  a warning: its graph may belong to another volume.
* **Points outside the volume are removed** (`dataset.clip_to_volume`): the tomogram has no
  data there, so they are tracing artifacts. Each microtubule ends where its line crosses the
  volume's face (half a voxel past the outermost voxel centres), and one wholly outside is
  removed. One that leaves the volume and comes back keeps its longest part inside; a
  neighbouring part is joined back to it, the stretch outside laid on the face, when it is
  longer than 95% of the stack's overshoots (`rejoin_length`: the 95th percentile of their
  lengths; the longest overshoot when there are fewer than 20; with no overshoot every part
  is joined back). A point without a position (NaN) is dropped on its own. Counts per section
  go to the log, the record (`outside_volume`, with `voxels_beyond`: how far the farthest point
  lay past a face, in voxels of that axis) and the report.
* **No data.** The image steps read 0 as no data. NaN and infinite values of a floating-point
  volume are read as 0 (`geometry.face_slab`).
* **Pairing.** Two volumes with one name stem, or an IMOD model and another graph for one
  volume, stop the run; an IMOD model beside an Amira volume that has an Amira graph is left out
  with a note.

| Output | When | Written as |
|---|---|---|
| `stitched_volume.am` | Amira volumes | the input's lattice type, little-endian |
| `stitched_volume.mrc` | MRC or TIFF volumes | MRC2014, little-endian, the input's mode; 8-bit stored signed with IMOD's flag |
| `stitched_spatialGraph.am` | any Amira graph | binary, little-endian, in Amira's layout |
| `stitched_model.mod` | every graph is an IMOD model | one open object, contours in index + 0.5, `MINX` and pixel size of the stitched volume |
| `stitched_spatialGraph_removed.am` | `--refine-tracks` removed a track, Amira graph output | binary; one edge per removed track, in the stitched frame; edge field `RemovedReason` (1 exact copy, 2 very short piece, 3 piece lying on another in its section, 4 short chain, 5 chain lying on another), point fields `SectionIdx` and `PieceId`. With IMOD output the removed tracks are listed in the record and the log only |
| `pandorica_case_<YYYY-MM-DD_HHMMSS>.zip` | `--share`, and the terms agreed | the case bundle: one ZIP, entries stored without compression (see *Sharing a case* below) |

With `--refine-tracks` (the default) `stitched_spatialGraph.am` carries, beside its usual fields
(`SectionIdx`, `AtJoint`, `JointAngleDeg`, `ChainLength`, `NJoints` and others), the point fields
`PieceId` (the original Amira edge index of the point in its section), `Smoothed` (1 where jerk
smoothing moved the point) and `RefineJoin` (1 at the two points of a join inside a section, 2 at
those of a join across a missing section, 3 at those of such a join where no microtubule showed in
the volume, 4 at the points drawn along the microtubule through the missing section, which have
`PieceId` −1), and the edge fields `BreakJoins`, `GapJoins` and `WeakGapJoins` (such joins per
chain), so every change can be found in Amira. A join drawn through a missing section has its new
points labelled with that section (`SectionIdx` k + 1), so `NJoints` counts it twice. The label
names the missing section, not where each point lies: a joined end may sit up to 1,000 Å from
its face, so the first and last new points can lie inside section k or k + 2.

An 8-bit `stitched_volume.mrc` follows the MRC standard and IMOD (since 4.9): signed bytes, the
value minus 128, with IMOD's signed-byte flag and `NVERSION` 20140. IMOD, `mrcfile` (napari),
TARDIS and Fiji's Bio-Formats Importer read it correctly. Fiji's File > Open does not: its MRC
reader takes every 8-bit file as unsigned, so the darker values wrap to the top of the range.
Open 8-bit MRC in Fiji with Plugins > Bio-Formats > Bio-Formats Importer. 16-bit and float MRC
open correctly either way.

Limits: Amira's row order for TIFF is not checked (an Amira graph on a TIFF stack gets a note);
a stack whose sections are all inverted is not noticed (the contrast check compares each section
with the majority); floating-point data with negative values was checked on one altered demo
copy (EXP-022), signed integer data was not. Measured on the curated stack in EXP-011; the
binary graph, the ASCII slabs and `--force-pixel-size` in EXP-012.

## Method

Two coarse modes share the same fine-warp + QC machinery: **(a) image-coarse →
MT-fine** (default with volumes — the image coarse of step 7 is the *primary* pose
source and the MTs fit only the residual warp of step 5; the MT pose-solve of steps
1 & 4 does **not** run), and **(b) microtubule poses** (the no-volume fallback — steps
1–4). Steps 0, 2, 3, 6, 8 are shared. End to end, for a stack of *n* sections
(`pipeline/stitcher.py` → `pipeline/core.py`):

0. **Track clean-up of the section graphs** (`--refine-tracks`, on by default;
   `refine_sections` in `refine/start.py`, called by `run_stitch` before any matching, and only
   when every section has a graph; the path is chosen before, so a section the clean-up empties
   does not switch the run to image-only). In each section, in this order: **exact copies**
   (the same points to 0.1 Å, in either direction; the lower id stays), **pieces under 100 Å**,
   and **pieces lying on a longer piece** of the same section (resampled every 20 Å: at least 75%
   of the points within 150 Å of the longer piece, median distance at most 100 Å, chords within
   10° over the shared stretch; decided from the longest down) are removed. **Jerks** are then
   smoothed (`refine/smooth.py`): a track's smooth line is a Gaussian average of its points over
   arc length (σ 200 Å, cut at 3σ), and a point's deviation is its distance across the track from
   that line. One threshold per dataset, measured on the pieces left: the median plus 5 × 1.4826 ×
   the median absolute deviation of all deviations, at least 30 Å. A point above it starts a jerk;
   the stretch is widened by 200 Å each side and moved towards the smooth line by 70% at the jerk,
   tapering to 0 at its edges, never more than 125 Å. Points within 200 Å of a track end, and
   tracks under 5 points or 500 Å, never move; the point count does not change. Last,
   **tracing breaks inside a section** are joined: two piece ends at most 800 Å apart, facing
   within 30°, at most 250 Å sideways of each other's line, each ahead of the other, and each the
   other's best by `gap + 2 × sideways`. Only ends farther than 1000 Å (`FACE_ZONE_A`) from both
   faces of the section take part, so a break join never takes an end that step 3 could join
   across a cut; breaks nearer a face are left to step 8. The two pieces become one under the
   lower id, joined by a straight step. Every row keeps the original Amira edge it came from
   (`Section.refine_piece`, `refine_origin`), so the record and `pandorica score` keep naming the
   input's edges and ends.

1. **Coarse rotation (per interface).** By default (`--cpd-coarse`) a rigid
   **Coherent Point Drift** (CPD) matcher (`coarse/cpd.py`), started from 12 seed
   angles, finds the rotation from the microtubule ends alone: it needs no gates, is
   robust to decoys and recovers ±90° from a cold start. With `--no-cpd-coarse` a
   *global* MT-endpoint rotation search sweeps θ ∈ [0, 360°) instead and takes the
   angle with the most matched ends, recovering large rotations including sign — where
   a local PCA seed cannot (`coarse/rotation_search.py`). The search reports **degeneracy
   diagnostics** (±180° flip-ratio, PCA anisotropy, angular uniformity) so an
   ambiguous interface is *known* to be ambiguous.

2. **Sign resolution + ABSTAIN.** Bundled/symmetric endpoint constellations have
   a 180° flip ambiguity the point clouds can't resolve. An interface whose search
   is not confident **abstains** (is flagged) rather than silently mis-signing. A
   stack-wide **continuity** pass confirms a flagged interface when its own angle fits the
   trend of the confident ones and the opposite one does not. It never turns an angle: where
   only the opposite one fits, the angle stays and so does the flag
   (`coarse/coarse_hybrid.py`).

3. **Boundary ends, then two matchers.** A microtubule's **tip** at a face is the end
   of its traced path nearer that face, found along the path (sorting points by Z
   picks an interior point of a wavy microtubule); it counts when it lies within
   100 nm of the face, and its direction is the chord over 15–115 nm of path behind
   the tip, skipping the last bit that manual tracing often bends
   (`matching/mt_endpoints.py`). The ends are then paired twice, for two jobs
   (`matching/matcher.py`):

   * **Search matcher** (`match_sections`), for *alignment*: an *enhanced Hungarian*
     one-to-one assignment with **ρ-normalised gates**, a **von Mises–Fisher**
     tangent term (`1 − |cos Δθ|`, sign-agnostic since MT polarity is ambiguous),
     crossing repair, a smoothness filter, and **outlier/duplicate rejection** via a
     robust rigid-fit residual gate. It pairs as many ends as the gates allow, which
     is what fitting a pose or a warp needs.
   * **Join decision** (`decide_joins`), for *which microtubules continue*: every
     candidate pair (within 250 nm in-plane and 60° in 3D) is scored by a
     two-component mixture, *same microtubule* vs *unrelated end nearby*, fitted on
     each interface by soft expectation-maximisation. The *same* component is a
     Student-t (ν = 4) in-plane offset whose spread grows with the tips' summed
     distance from the face, with more slack along the microtubule's in-plane
     direction than across it (the ratio is learned, 1–4); the partner of a
     tilted microtubule is expected further along it, by a fitted fraction (0–1)
     of `tan(tilt)` × that summed distance (the *depth slope*; tilt is measured
     from the section normal; the fraction stays 0 unless the fit is precise and
     its evidence is spread over the equivalent of at least 20 likely pairs);
     offsets are measured
     against the neighbours' shared shift (a Gaussian-kernel average whose width,
     1 to 32 end spacings, and whose shrink towards zero, 0.5 to 8, are chosen per cut
     as the pair that best predicts each candidate's offset from the others');
     and the 3D angle between the directions is half-normal. The *unrelated*
     component is the local density of candidates and the observed angle
     histogram. A continuation prior per face-distance bin (Beta-smoothed toward
     a starting curve) enters as each end's log-odds. Pairs are chosen by a
     maximum-weight assignment on the positive log likelihood ratios, so an end
     stays unmatched unless joining it is more likely than not.

   * **Crossing guard** (`guard_crossings` in `matching/cross_guard.py`, always on, on both
     paths), run once on the last decision, in its frame, before the final warp is fitted. Two
     parallel microtubules a few hundred Å apart can be joined the wrong way round, each to the
     other's partner; the two chains then swap sides at the cut and make an X. Each face tip
     carries its trace, the first 3000 Å of its path every 100 Å (`FaceEnds.trace`). A join's
     track (reference trace, the straight step between the tips, moving trace) is tested against
     every track its step passes within 150 Å of: another join's track or a free tip's trace. It
     is an X when the two run within 12° over 3000 Å either side of their closest points, stay
     side by side (mean distance at most 900 Å over 1000–3000 Å before and after) and swap sides
     between 600 Å before and 600 Å after. The guard then swaps the two joins' partners, or gives
     the join's end on that side to the free tip, when the new joins keep the decision's gates
     (in-plane at most 2500 Å, directions within 60°) and make no X themselves; otherwise it
     refuses the join. Joins are taken from the least sure (highest cost) down, in at most 3
     passes. Closeness alone is no fault: stacked flat microtubules pass close at a face. A tip
     whose piece has no end within 1000 Å of the face has no trace, so its crossings are not
     seen.

   The search matcher reports the confidence record used by the rotation search and
   the rescue (match fraction, shift coherence); the decided joins, after the crossing guard,
   feed the final warp, the QC certificate and the exported network.

4. **Relative rigid fit + pose chain.** The search matcher starts from the
   coarse rotation twice, in place and with the two faces' centres of ends aligned,
   and keeps the start that matches more ends (identity is the last fallback): the
   matcher reaches at most 2,500 Å, and section frames can be offset by more
   (1.5–4.9 µm on Monopoles). Each interface yields a relative
   rigid transform, and the absolute section poses chain them from section 0
   (`transform/solver.greedy_chain`). The cuts share no landmark, so this chain is already
   the best fit of all poses together.

5. **Guarded non-rigid warp.** A regularised **thin-plate-spline** displacement
   field is fit from the correspondences and **guarded by a diffeomorphism
   invariant** (`transform/warp.py`, `transform/diagnostics.py`): the field is
   sampled on a 48 × 48 grid and at every correspondence, edge midpoint and
   triangle centre of the correspondences' Delaunay mesh (a spline can twist
   between two close correspondences inside one grid cell), and accepted only if **det J ≥ ε AND |curl u| ≤ Ω**, both in
   ρ units. If it violates the invariant, smoothing is escalated and re-fit; if
   no allowed smoothing yields a safe field, the warp is **rejected** — an unsafe
   field is never applied. The curl bound matters as much as det J: a swirl can
   keep det J > 0 yet still be pathological.

   **The exported warp** of a cut (`_final_warp` in `pipeline/core.py`) has three more parts.
   *Fitted at the faces* (`_joins_at_faces`): a tip lies below its face and most microtubules
   cross the cut at a slant, so each joined tip is first moved to its face along the pair's
   slant, by a share fitted per cut with an affine map between the pairs (clipped to 0–1.5).
   The slope is capped at 4:1 (`_FACE_MIN_Z`), so a pair lying nearer the face is moved along
   4:1, in a direction the sign of its small z part sets (two fixes came out mixed and were
   dropped, EXP-022).
   *Smoothing by cross-validation* (`warp.cross_validated_smoothing`): the ladder starts at
   the smoothing that predicts held-out joins best (3 folds; 0, 1, 5, 20, 100, 500, then five
   times more each step while the miss still falls). *Softening* (`_soften_locally`): where
   the ladder refuses the field, each check point over the limit picks, among its nearest
   pairs, the one that differs most from its own neighbours, and that pair gets ten times
   more smoothing; at most 10 refits, and at most 5% of the pairs (20 at most), before the
   warp is rejected. With volumes, the warp is then checked against the image
   (`image_warp.check_mt_warps`, `pipeline/stitcher.refuse_warps`): the two faces are compared
   aligned by the pose alone and by the pose and the warp, and a warp that makes them agree
   worse by more than 1.645 times the noise of the difference is refused, as one the guard
   refuses; a check that cannot be scored keeps the warp. The check undoes the warp exactly,
   as the export does.

6. **QC certificate.** Each interface gets a certificate (`pipeline/qc.py`) fusing
   the warp diffeomorphism gate and the decided-join confidence (match fraction and
   shift coherence). The gate is conservative — an interface is **accepted only if
   every gating check passes**, otherwise **flagged with reasons**, never silently
   stitched.

7. **Image-only fallback.** Sections without MT graphs are coarsely posed from
   image content alone (`image_pose.py`). Both rotation and translation come from one
   large-window block-match plus a **confidence-weighted RANSAC** rigid fit: each swept
   angle is block-matched onto the reference and a rigid transform (rotation +
   translation) is fitted on the most matchable cells, keeping the angle with the most
   weighted inlier **support** (a wrong 180° flip leaves few rigidly consistent cells, so
   its support collapses), and that angle carries its RANSAC pose. A cell is matched only
   where its texture is at least 0.3 of the face's own pixel noise (`match.face_noise`), so
   8-bit, 16-bit and floating-point faces are judged alike; a cell with no pixels of the
   moving section is skipped, and the two sections may differ in size. Cell **geometry**
   (`contour_rotation.py` — nuclear-envelope contour + organelle constellation) runs as
   an independent cross-check. An interface is **flagged for review** when the two 180°
   branches tie in weighted support (a central-disk NCC then breaks the tie, but the
   flag stays), when geometry disagrees, or when too few cells are rigid inliers to trust
   the shift (it then keeps a rotation-only rigid) — never silently committed.

8. **Volume export.** Solved poses and the guarded warps are applied slice-wise
   into a shared canvas (the box around every section's own corners under its pose, so
   sections of different sizes are held whole) — each interface warp is split half-and-half
   between the two sections it joins and blended linearly through Z — with optional image-fill of
   MT-free regions (`stitch.py`, `transform/applier.py`, `image_warp.py`). The fill's window,
   search and mask are scaled to the pixel size so they cover the same physical size on every
   stack. Matches that disagree with their neighbours are dropped before the fit
   (`match.disagreeing_matches`); both ends of every chained join are pinned (a cut that is
   not chained has no pins; without graphs for every section, every microtubule end is
   pinned; the pins are met exactly on the guard's first rung, and a pair the fill pulls apart
   further than 3.73 times the cut's fitted offset spread, where right joins lie 1 time in 20,
   is held exactly on every rung and the fill refitted until none is left: `_hold_far_joins`,
   the half-fits and scrambled fills holding the same pairs, the last fill kept if the guard
   refuses a refit, with a warning in the log when a pair is left beyond); and
   a fill is kept only when, fitted on half of its matches, it makes the other half of the face
   agree better, by more than 1.645 times the noise and by more than 4 fills fitted to the same
   matches with scrambled directions reach at the same cut (their mean plus a margin;
   `_fill_cut`; otherwise "not shown to help"). A kept fill is then held at zero where it does
   harm: groups of neighbouring matches whose areas agree worse with it, where the held-out
   fills lose too by more than 1.645 times the noise of that loss, become pins and the fill is
   refitted once (`_harmful_matches`; kept as it was if the guard refuses the refit or fewer
   than 4 matches would remain; a group whose area is too small to measure that noise in is left
   alone; the refit is not checked again). The GPU is
   picked automatically (`--no-use-gpu` forces the CPU) and memory-bounded (`accel.py`).
   Outputs, in the input's format and data type (see *Input and output formats*): the stitched volume (`stitched_volume.am` or
   `stitched_volume.mrc`), the merged graph (`stitched_spatialGraph.am` or
   `stitched_model.mod`), `stitch_record.json`, the log `stitch_log.txt` and the report page
   `stitch_report.html` (see *The run report* below).

   **Track clean-up of the stitched graph** (`--refine-tracks`; `prepare_merged` and
   `MergedRefine.finish` in `refine/end.py`, inside `export_stitched` once the chains are built
   and before the graph is written; it needs a chained graph). In this order: (1) **tracing breaks** on the chain ends
   still free, by the rule of step 0 without its face limit; (2) **joins across one missing
   section**: a chain ending within 1000 Å of section k's top face and one starting within
   1000 Å of section k + 2's bottom face, neither with a row in section k + 1, both cuts
   k → k + 1 and k + 1 → k + 2 chained, at most 5000 Å apart, facing within 40°, at most 600 Å
   sideways, each the other's best; not when the straight step passes within 300 Å of
   anything traced in section k + 1; (3) **chains under 250 Å** removed when a chain still kept
   comes within 150 Å of them (the shortest decided first; a short chain on its own stays); (4) a
   **chain lying on a longer chain** removed,
   by the overlap rule of step 0, but never a chain with rows in a section where the longer one
   has none; (5) **seam smoothing**: the jerks within 1000 Å of arc length of a joint (a join
   between sections, a break join or a gap join), with the threshold measured at the start;
   (6) **density at the gap joins** (`refine/density.py`), only with the stitched volume this
   export writes at `--downscale 1` (steps 1–5 run before the volume is warped; the boxes step 6
   reads are listed then and kept as the slices are written, so it reads nothing back from the
   disk, and a box not kept is read from the file): templates are the mean cross-sections of
   the traced microtubules (flat and steep), and each gap join's straight step is cut every
   100 Å (each cut averaged over ±100 Å) and scored by normalised cross-correlation within
   100 Å of the step; a path through the cuts (at most 3 voxels of change per cut, pinned to
   the traced ends) with a median score of at least 0.3 replaces the step by one new row per cut
   (`PieceId` −1, `SectionIdx` k + 1); under 0.3 the step stays and the join is flagged; with
   fewer than 3 cuts in imaged data, or one of its three sections not written, the join is not
   measured. Traced rows are never moved by this step. A
   joined chain keeps the lower chain id. A join between sections whose chain was removed is taken
   out of its interface's `joins` in the record. The removed tracks, with those removed in step 0
   placed like the kept rows of their section, go to `stitched_spatialGraph_removed.am`.

   Two export kwargs (both surfaced as `run_stitch` and CLI flags) tune cost vs
   fidelity:

   | kwarg | default | what it does |
   |---|---|---|
   | `warp_coarse_px` | `8` | TPS displacement is sampled on an `(Hc/N) × (Wc/N)` coarse grid and bilinearly upsampled to canvas pixels (`_CanvasGrid`); the exact inverse of each slice's warp is solved on the same grid (`_SliceInverse`). The guarded TPS is smooth by construction, so sub-pixel error scales ~ `coarse_px² · field_curvature`. Set to `0` for full per-pixel RBF eval. ~21× faster on a full-res canvas. |
   | `gpu_chunk` | `None` → auto | Z-slices per `grid_sample` call in `accel.warp_volume_torch`. `None` budgets ~50 % of free CUDA memory (`accel.auto_gpu_chunk`); MPS has no free-memory API so it falls back to 4. Hard-coded `4` left ~10× throughput on the table on 24 GB+ cards. |

   They are independent, and the `Settings (every value, for reproducing the run)` block of
   `stitch_log.txt` records the values actually used, so a re-run with the same flags is exact.

**Cuts side by side.** A cut needs only the ends of its two faces, its relative pose and the
settings. The microtubule search and join decision with the rescue and the scale gate, the
graph-only registration and the image fill therefore run one cut per process
(`pipeline/parallel.py`), `workers` processes in all (`--workers`; the CPU count minus 2 by
default), each with one thread for linear algebra and OpenCV. One worker runs everything in the
main process. The image coarse pose matches its cells in `workers` threads. On macOS the results
do not depend on the number of workers, to the last bit (EXP-014). With OpenBLAS (Linux,
Windows) the main process's linear algebra uses every core and a worker's one thread, which can
change the last bits of a fit; `OPENBLAS_NUM_THREADS=1` makes them equal. A Python script must call
`run_stitch` under `if __name__ == "__main__":`, because each worker process starts by running
the script's top level; without it the run stops with an error that says so.

**The run report** (`report/`). `run_stitch` keeps a `RunJournal` (`report/journal.py`):
each line goes to `stitch_log.txt` as it is written, with the time since the start
(`[0:01:23.4]`), and to the terminal by its kind (`say` both; `detail` the file, and the terminal
with `--dev`; `clean` the terminal without `--dev`; `warn` both, marked `!`, and the page's list
of things to check). The run is a list of steps (the keys of `report/view.py`'s `SHORT`); the
export's progress messages mark its sub-steps. After each step `report/view.py` builds the page's
data and `report/render.py` writes `stitch_report.html` (Jinja2, `report/template.html`; one file,
its data and pictures inside, no network), through a temporary file and a rename. A rerun into the
same folder renames the earlier log and page to `*.previous.*`, deleted when it finishes; a
`*.previous.*` already there is kept, so failed reruns never replace the log of the last finished
run. A
`ResourceMonitor` (`report/resources.py`) samples the run's processes, the main one and the
workers, every 0.25 s on a thread (the interval doubles past 3,000 samples), and at every step
boundary: memory (the footprint on macOS, resident memory elsewhere), processor time, bytes read
and written as the operating system counts them (`proc_pid_rusage` on macOS, psutil elsewhere;
no administrator rights) and graphics memory (CUDA, MPS). A `SeamKeeper` (`report/seams.py`)
takes the mean of the 9 slices each side of every cut as the export writes them (through
`CopyingWriter`, read-only, shrunk by whole blocks to at most 1,000 pixels), each cut's warp field
and the joined and free ends at the cut; its hooks are guarded, so an error in them leaves the
seams off the page and the outputs as they are. An error, Ctrl-C or SIGTERM (turned into
`RunTerminated` and passed on to the workers; exit 143 from the command) ends the log with
`--- Stopped ---`, the step, the error and the traceback, rebuilds the page, and is raised again.
The report changes no output: on the four test stacks the volume, the graphs and the record
(apart from `image_fill`) are byte-identical to a run without it (EXP-020).

## Coarse→fine specifics (the image-coarse default)

When volumes are present the global pose is the **image coarse** and the MTs add only
the residual. Each interface is handled in two stages (`pipeline/core.py`,
`_find_joins`):

```mermaid
flowchart TB
    E[Boundary ends of both faces<br/>tip within 100 nm, path-chord direction] --> P[Apply the image-coarse pose<br/>to the moving ends]
    P --> S1[Stage 1 · search<br/>match_sections → refit the guarded TPS → re-match<br/>up to 6 passes, keep the best frame]
    S1 -->|search match fractions| R[Scale gate, rescue, refit<br/>of the coarse pose]
    S1 -->|best frame| S2[Stage 2 · decide<br/>decide_joins → refit the warp on the joins → decide_joins<br/>until the joins repeat, 25 decisions at most]
    S2 --> G[Crossing guard<br/>swap, reassign or refuse<br/>a join that makes an X]
    G --> W[Refit one warp<br/>in the coarse frame]
    W --> Q[QC certificate<br/>diffeomorphism gate + decided-join confidence]
    Q --> C[Near-vertical jog cut]
    C --> X[Export: joins chain the networks,<br/>then the track clean-up of the stitched graph]
```

Stage 1 wants many pins for the warp. Stage 2 decides the joins in the frame stage 1
found, refits the warp on them and decides again, until a decision returns joins that an
earlier one returned: nothing changes any more, or the joins go round in a loop. It also
stops on fewer than four joins, which cannot pin a warp, and when no safe warp exists on
the joins. It makes 25 decisions at most (`_JOIN_MAX_ROUNDS`; 2 to 5 per interface on the
four test stacks). The number per interface is in the joints line of the log (`rounds=`)
and in `interface_rows` (`join_rounds`), with what ended the loop (`join_stop`: `repeat`,
`few joins`, `warp refused` or `limit`). The log names the reason when it is not `repeat`,
for example `rounds=2 (warp refused)`: on such an interface the joins were decided in a
frame that could not follow them any further.

**One warp at a time.** Every refit, in both stages, is fitted from the moving ends as
the pose left them, onto the partners of the moment (`_refit_frame`). A new warp
therefore replaces the one before it and is never applied on top of it: an end that is
newly paired, or no longer paired, changes the whole field. Warps laid on top of each
other would pull the paired ends together a little more with every pass, and the join
decision would then read a tighter offset spread than the data have (EXP-010).

The final warp, the QC and the exported joins all use stage 2, after the crossing guard. The
pose rescue is triggered by stage 1's *first* pass, before any warp could mask a wrong
rotation, or by the decided joins, and it compares its candidates by their decided joins;
the scale gate and the rescue's stretch recovery read stage 1's best pass. The
graph-only path (no volumes) takes the poses from search matches, chained from section 0,
then runs both stages from each interface's posed ends. The warp it keeps for the export
and the QC is refitted on the decided joins, as on the image-coarse path.

A few further behaviours are specific to the image-coarse path:

* **Anisotropic stretch in the global pose.** The image coarse commits a per-axis
  `(sx, sy)` stretch (knife compression), not just a similarity — carried as an
  L-matrix through the chain of poses to the final per-section poses (`image_pose.py`,
  `transform/solver.py`). The per-section log prints one `scale = √det L`, which
  *summarises* the L-matrix; it does not flatten the anisotropy.
* **MT pose rescue + anisotropy recovery.** On an interface where the image coarse
  pose fails (the first-pass MT match or the decided joins fall below the gate — e.g. a
  near-circular MT-bundle face with no nuclear contour to cross-check), or where too few image
  patches agreed for the image step to trust its pose (whatever the match), three candidates
  are tried (`rescue_coarse_poses`, `_rescue_cut`): the MTs' own pose (rotation search, rigid
  fit; `_rescue_relative`), and the image pose and the MT pose each moved by a **shift vote**
  (`_shift_vote`: a histogram of all end-to-end offsets within 15,000 Å in 100 Å bins; the
  shift is the vote-weighted centre of the 3 × 3 bins around the peak; used when the peak is
  at least 3 times the background, a cheap first filter that two unrelated faces also pass: the
  margins below decide). A candidate is adopted when its decided
  joins beat the image pose's by 0.10 of the ends, number at least 4 and, for a voted shift,
  beat the pose it was moved from by 0.05. With at least 12 joins the rescue also fits the
  residual `(sx, sy)`; it is tried only where an affine map predicts held-out joins better
  than rotation and shift alone (`mt_transform.stretch_predicts_better`), and kept when the
  match does not drop.
* **Scale gate.** A stretch the image step fitted wrongly also turns and moves the pose. The
  gate (`gate_coarse_scale`) compares the stretched pose with the image step's own rotation and
  shift, as they were before the stretch, and drops the stretch where the MTs match clearly
  better without it. It runs before the rescue. A caller of `stitch_sections` that does not pass
  those poses (`plain_rels`) gets the older check after the rescue: the ends turned in place by the
  stretched pose's angle, leaving out a cut whose shift the vote moved.
* **Placement refit.** A cut the gate or the rescue changed, or one still under the match gate,
  is placed again on the joins it made and decided again, while the share of ends joined rises,
  at most 5 times (`refit_placements`). It needs 12 joins; a stretch is fitted only where it
  predicts held-out joins better. A cut that nothing corrected takes the new placement only when
  it joins 0.10 of the ends more. On wrong placements the share does not climb.
* **Only the changed interfaces are re-warped** — the rest are reused from the first pass,
  since their relative pose is invariant to the correction.
* **Chaining is decoupled from the warp.** Whether two sections are *connected* (their
  MT networks linked) is judged on **join quality** (`InterfaceQC.chainable`: coherent
  decided joins above the fraction gate), independent of whether the pixel warp passed its
  diffeomorphism gate. A too-twisty warp is rejected (that gap keeps the coarse
  alignment) without blocking a clean connection.
* **Few ends joined.** The match gate is 30% of the ends (of the face with fewer). From 10% up to
  it a cut is still connected when it has at least 12 joins and at least a third of them are
  sure (odds of 9 to 1 or better, the decision's own score), but only the sure joins are kept
  and the cut is marked "few ends joined" in the terminal, the log, the record (`weak`) and the
  report (`InterfaceQC.weak`). No wrong placement tried joined as many; of the joins fewer are
  right than on a well joined cut, so check them. Joins across a missing section are not made
  beside such a cut.
* **Gentle warp shaping.** The fine warp adds an optional **tangent-continuity** term
  (`warp_tangent_weight`) that nudges matched shallow-MT stubs to continue smoothly
  across the seam (minimises "stairs"), staying subordinate to the diffeomorphism
  guard; and a **near-vertical jog cut** (`cut_vertical_jog_rho`) that drops from chaining a
  near-vertical pair whose residual displacement is a local outlier (a wrong join
  that has no reliable in-plane direction to judge it by): it differs from the median of
  its 8 nearest pairs by more than a limit taken from the cut itself. The limit is about 11
  times the offset spread the join decision fitted on that cut, at the pair's depth (a jog
  that large has a 1-in-1,000 chance), and never below 2 ρ, the fixed limit used before: the
  jog is measured before the warp, the spread after it. So the rule can only allow longer
  jogs than the fixed limit did, and it changed no join on the four test stacks. `None`, the
  default, is this rule; a number sets the limit in ρ; `0` turns the cut off.

**Measured accuracy.** On a curated five-section stack (an Amira Serial Section
Aligner stitch, expert-reviewed; 1,226 joins) the image-coarse path finds 1,199 of the
curated joins (recall 0.98); 1,199 of the 1,320 joins it makes are curated ones (precision
0.91), F1 0.94, measured with
`pandorica score`. The scores of each version, those of the graph-only path and the
counts on the stacks without a ground truth are in `docs/stitch-map.html` and
`CHANGELOG.md`. On FemalePN, a sparse *C. elegans* stack of five sections whose joins were
judged one by one (174 joins), it finds 160 and makes 9 wrong ones (EXP-025).
Learned along/across slack ratios on that stack: 1.3–2.3; fitted depth slopes: 1.00 on the
first gap, 0.14–0.24 on the other three (EXP-009, EXP-010).

**Scoring a run.** Every export writes `stitch_record.json` (section names, poses, each
exported join as Amira edge ends, per section what was cut outside its volume,
`outside_volume`, the sections read resampled, `resampled`, or flipped, `contrast_flipped`,
and per interface the values the join decision fitted,
`join_fit` (`along_ratio`, `depth_slope`, `offset_sd`, `offset_growth`), and what the image
fill did there, `image_fill`). `pandorica score OUTPUT TRUTH [--data DIR]` compares the record
with a curated truth — an Amira `SerialSectionStack` file or a truth JSON (`score.py`) — and reports
recall, precision, F1, the wrong joins by kind (wrong partner, unmatched end, outside the
curation, no evidence), and with `--data` the pose error against `coarse_gt.json` (each pose is
read about the rotation centre it was recorded with, stored as `cx`, `cy`).

Two more keys, which `pandorica score` does not read, name every edge and end by the input's
original Amira edge index and end, even where the clean-up merged pieces (a section is its
position in the stack, from 0):

* **`guard`**, per interface, only where the crossing guard acted: `swapped` (the two joins before
  the swap), `reassigned` (the join before and after) and `refused`, each tip as `[edge, end]`.
* **`refine`**, at the top level, with `--refine-tracks`: `settings` (every threshold of
  `RefineSettings`), `threshold_A` (the jerk threshold used), `start` (`copies`, `short`,
  `overlaps` as `[section, edge]`; `break_joins` as `[section, edge_a, end_a, edge_b, end_b]`;
  `smoothed_points`; `face_moved`, the sections whose lowest or highest point a removed piece
  held) and `end` (`break_joins`; `gap_joins` as `[section_a, edge_a, end_a, section_b, edge_b,
  end_b]`; `short` and `overlaps` as removed chains with their length and `[section, edge]`
  pieces, a short chain also with `near_A`, the distance to the nearest chain kept, an overlap
  with the chain it lay on; `short_kept`, the short chains kept, the same way (`near_A` `null`
  when no other chain was left); `gap_density`, one entry per gap join in the order of
  `gap_joins`: `straight` and `recentred` (median scores along the step and along the path),
  `moved`, `weak`, `slabs`, `edge_slabs` (cuts whose path point lies at the 100 Å search limit),
  `median_shift_A` and `max_shift_A`, or `measured: false`; `density`, the volume, voxel size and
  template window counts used, or `skipped` with the reason; `removed_joins`, the joins between sections
  whose chain was removed, taken out of their interface's `joins` so the score counts only joins
  in the graph; `removed_with_chain`, the end steps' own joins whose chain a later end step
  removed; `smoothed_points`, `threshold_A`). The same counts are in
  `stitch_log.txt`.

`join_fit.depth_slope` is the correction applied in the last decision round, after the warp
refitted between the rounds took up its share. It is not a property of the specimen and should not be
compared between stacks. The fit cannot go below 0, so noise shows only as positive values: a
slope of 0.1–0.3 on a gap with few joins is not evidence of an effect.

## Sharing a case: `--share`, replay, bench and truth

A user's log shows where a run went wrong but cannot be rerun, and users cannot send their
volumes. **`--share`** (`run_stitch(share=True)`) saves a case bundle that reruns here
without them. Its help, the approved description of the bundle: "also save a case bundle (a ZIP
file in the output folder) that you can upload: your microtubule graphs and the file headers; a
copy of every section at a quarter of its resolution, and the image slices the stitch read;
full-resolution boxes around microtubule ends near each cut (on a dense stack, up to about half of
your volume); and the run's log, record and report. A bundle can be several gigabytes. Nothing is
sent. The data-sharing terms are shown first and need your agreement." How the pieces are
captured, budgeted and replayed: [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) (*Sharing a case*).

* **The form and the contact.** `UPLOAD_FORM_URL` (a Google Form; attaching the bundle needs a
  Google account) and `CONTACT` (named in the terms for deletion requests) are set in
  `pandorica/share/terms.py`. A build with either left empty prints
  `--share is not available in this build: no upload form is set.` and the run goes on without
  it, from Python too.
* **The terms** (`share/terms.py`, `TERMS_VERSION = 1`) are printed the width of the console before
  the start panel, then `Agree and save the bundle? Type y or yes, or n or no:`. `y`/`yes` agrees;
  `n`/`no`, an empty line or the end of input declines; anything else asks again; Ctrl-C ends the
  command (exit 130). When standard input or output is not a terminal, or the process is not in
  the terminal's foreground (a cluster job, a pipeline, `&`), nothing is asked: one line,
  `--share needs an answer typed in a terminal: this run goes on without it.` Code that has
  asked itself passes `share_consent=Consent(...)`; `run_stitch(share=True)` without one asks the
  same way. The log's Settings block says `share : no` or
  `share : yes (terms version 1, agreed <date> <time>)`.
* **The bundle**, `pandorica_case_<YYYY-MM-DD_HHMMSS>.zip` in the output folder, written as
  `.partial` and renamed when complete. Arrays are in the Zarr version 2 layout, no compressor,
  written by our own code (no new dependency); `README.txt` inside says how to open them.

  | Entry | Holds |
  |---|---|
  | `manifest.json` | format 1, the pandorica version, the consent, the status (`finished`, `failed`, `stopped`), the run's settings, the device, the machine (platform, processor, numpy's linear-algebra library, thread variables, workers), each section's header attributes and shape, the arrays, the size of each kind of piece, notes on what was left out |
  | `terms.txt`, `README.txt` | the terms as agreed; what is inside, in plain words |
  | `inputs/` | each graph byte for byte; each volume's header stub (Amira: up to the data, at most 32 KB; MRC: 1,024 bytes and the extended header; TIFF: empty) |
  | `volumes/<section>/read_d<d>` | every plane the image steps read at downscale d, as read; chunks 1 × 256 × 256 |
  | `volumes/<section>/quarter` | the whole section averaged over blocks of 4 × 4 × 4 voxels |
  | `volumes/<section>/full` | full-resolution boxes, sparse; chunks 16 × 64 × 64 |
  | `stitched/density/` | the blocks of the stitched volume the density step read (`.npy`) |
  | `geometry/` | `export.json` (pixel size, canvas, each section's slices and pose, grid spacing, type, device) and `fields.npz` (each cut's warp at the grid nodes) |
  | `run/` | the log, record, report page and graphs; for an IMOD stack also an Amira copy of the stitched graph with `SectionIdx`; the home folder written as `~` |

  Bundles from users are read as untrusted: entries only by the names the manifest lists, `.npy`
  without pickles, every `.zarray` checked, a compressed entry refused.
* **The end of the run.** The done panel gains `bundle`, `size` and `upload`: the form opened in the
  default browser on a desktop (not over SSH: macOS, Windows, or Linux with a display; text
  browsers refused), else the address to open. The log ends with a `--- Case bundle ---` block: the file,
  its size, the size of each kind of piece, the notes and the seconds it cost. The record gains
  nothing. A failure or Ctrl-C still finishes the bundle (`failed`, `stopped`; the browser opens
  only after a failure); SIGTERM deletes it. An error in the sharing code never fails the run: it
  turns sharing off with one warning, `the case bundle was left out: <Type>: <message>`.
* **Measured** (EXP-021, the four test stacks). With `--share` the volume, graph, removed graph
  and record are byte-identical to the run without it, and every bundle replays to
  byte-identical graphs and record. Bundles: curated 1.4 GB, MaleMeiosis 1.4 GB, FemalePN 1.9 GB,
  Monopoles 7.7 GB (at the 8 GB budget: the every-end boxes of all sections and then one cut's
  seam-end boxes left out, each with a note). Extra time of a shared run, with nothing else
  running: FemalePN 36 s (14 %), Monopoles 178 s (27 %).

**`pandorica replay BUNDLE OUTPUT [--json]`** reruns a bundle with its own settings (a setting this
version does not take is dropped, a missing one takes its default, and `use_gpu` recorded as
`None` is read as on; each is a note) and prints a
`replay` panel: the verdict (`same as the bundle`, or what differs), the check file, the report and
the log. OUTPUT gets the graphs, `stitch_record.json`, `stitch_log.txt`, `stitch_report.html` and
`replay_check.txt`, never a volume; the bundle's inputs are extracted to `OUTPUT/.bundle_inputs/`
(emptied first). `replay_check.txt` compares the graphs byte for byte, the record byte for byte once
`pandorica_version` is set equal, and per cut lists the joins added and removed and the largest
move of the pose (Å and degrees); when the bundle was made on another machine (system, processor,
linear-algebra library, thread settings) the verdict says that last-digit differences are expected.
The command exits 0 whether or not the result differs; `--json` prints the comparison instead. A
folder holding a stitch run's results (`stitch_record.json` without `replay_check.txt`) is refused
before anything is written; an earlier replay's folder may be reused. A read of anything the bundle
does not hold stops the replay (`cannot replay`, exit 1) naming the section and the planes or box.

```bash
pandorica replay ~/cases/pandorica_case_2026-12-14_091200.zip ~/cases/replay_FemalePN
```

**`pandorica bench FOLDER [--out DIR] [--against EARLIER] [--json]`** replays every `*.zip` of
FOLDER into `OUT/<bundle name>/` (default OUT: `FOLDER/bench_<version>_<YYYY-MM-DD_HHMM>`) and
prints one table per bundle: per cut the joins `before → now`, added and removed; with
`<bundle name>.truth.json` next to the bundle, a second table of recall, precision and F1
`before → now` per cut and for all cuts (`score_joins`, as `pandorica score`). "Before" is the
bundle's own record, or with `--against` that of an earlier bench on this machine (its folder or
`bench.json`), so a difference the machine makes is not blamed on the code. A bundle that needs
data it does not hold is one line, `needs data the bundle does not hold: …`, and the bench goes
on. Everything, each replay's record included, goes to `OUT/bench.json`; `--json` prints it.

```bash
pandorica bench ~/cases               # writes ~/cases/bench_1.18.1_<date>_<time>/
pandorica bench ~/cases --against ~/cases/bench_1.17.0_2026-12-22_1012
```

**`pandorica truth MARKS BUNDLE [--out FILE] [--force]`** turns the seam inspector's marks on a
bundle's stitched graph into a truth file in the `pandorica score` format, by default
`<bundle name>.truth.json` next to the bundle, where `bench` finds it (an existing file is replaced
only with `--force`). The seam inspector is a separate local tool (`napari_general`, not part of
pandorica); `inspect-seams CASE.zip` opens a bundle there after `uv sync --extra bundle`, rendering
the crops with the builder below. Rules (`share/truth.py`): `connect` across one seam is a join,
once; `real_end` an unmatched end; a tip used twice, or a join its partner's own mark contradicts,
is skipped with the reason; `connect` inside one section, `not_traced` and `unsure` are listed
under `review`. Ends are named as the record names them, also where a chain holds two pieces of one
section (the graph's `PieceId`). Marks made on another graph are refused (the SHA-1 of its
vertices). The command prints the file, the counts of joins and real ends, the review counts and
each skipped mark.

```bash
pandorica truth ~/cases/pandorica_case_2026-12-14_091200_seam_review.json \
    ~/cases/pandorica_case_2026-12-14_091200.zip
```

**The stitched-box builder** (`share/stitched.py`):
`StitchedView(geometry, source).render(lo, hi, lenient=False)` gives any box of the stitched
volume from full-resolution section boxes (a bundle's `full` arrays, `bundle_source`, or real
volumes, `volume_source`) through the export's own per-slice step (`_warp_window`, shared with
`_warp_volume_zblend`). An inspector box takes about 0.5–0.7 s on the curated stack; on Monopoles
(4,096-pixel sections) the first box in a section takes about 5 s and the next ones near it under
1 s, because the builder keeps the inverse warp of every slice it works out, up to
`FIELD_CACHE_BYTES` (256 MiB) a section, and always every `KEEP_EVERY`-th (16th). It is exact
on the machine and linear-algebra library that made the bundle: against a volume written on the
processor (`--no-use-gpu`) 0 of 8.76 million voxels differ (macOS, Accelerate); against one
written on the graphics processor, voxels differ by at most one grey level (the card truncates
where the processor rounds). With OpenBLAS the tests check at most one grey level in at most
0.1 % of voxels. Strict, a voxel the source lacks raises `MissingBundleData`; `lenient=True` (the
inspector) fills it with 0 and returns a coverage mask.

## Module map

```
cli              headless run_stitch orchestration + reporting
dataset          dataset discovery / loading (Dataset, load_dataset)
stitch           result accessors + stitched-output export
chain            cross-section MT chaining for the merged network
score            score a stitch record against a curated ground truth (pandorica score)
image_pose       image-coarse poses (primary with volumes; sole pose source with no MTs)
contrast         a section stored with inverted contrast, found and read mirrored
contour_rotation image-only rotation cross-check (nuclear contour + organelle constellation)
image_warp       image-fill residual warps for MT-free regions
geometry         endpoint, face-slab and pose helpers (ρ, centroid pose, pose -> pixel)
match            image block-matching metrics (multiprocessing-safe)
accel            GPU/CPU device selection, memory-capped warp
coarse/          rotation search (CPD, sweep, hybrid)
matching/        boundary ends (mt_endpoints, FaceEnds with their traces), search matcher + join
                 decision (matcher), crossing guard on the decided joins (cross_guard),
                 point-pair rigid / affine fits (mt_transform)
refine/          track clean-up (--refine-tracks): thresholds (settings), shared track geometry and
                 the overlap and crossing rules (geometry), jerk smoothing (smooth), section graphs
                 before the joins (start), stitched graph after them (end), the image check of the
                 joins across a missing section (density)
report/          the run report: log written as the run goes (journal), resource sampling
                 (resources), seam pictures and counts (seams), page data (view), page (render,
                 template.html)
transform/       pose algebra (Pose) + pose chain, guarded TPS warp, slice applier, diagnostics
pipeline/        registration core, serial-section orchestrator, QC, process pool over the cuts
                 (parallel)

pandorica.io (file formats, shared with other tools):
amira            Amira volumes (every image type), spatial graphs, SerialSectionStack
mrc              MRC reader and writer (no library)
tiff             TIFF stack reader (OpenCV)
imod             IMOD binary model reader and writer, model-on-volume checks
resample         a volume read on cubes of the stack's pixel size (ResampledVolume)
volume           extension -> reader dispatch; graph points against a volume; the read recorder
                 (recording) and the bundle overlay (volume_overlay) behind open_volume_file
_raw             shared lazy slab reader (RawVolume), placeholder pixel size, 32-bit header values

pandorica.share (the case bundle of --share):
terms            the data-sharing terms, the question, Consent, the upload form and contact address
browser          the upload form opened only on a desktop
session          ShareSession: one run's bundle, from opening it to finishing it
capture          ReadRecorder and RecordingVolume, the box planner and budget, the taps, the
                 export's hooks (ShareHooks), the export geometry
store, bundle    Zarr version 2 arrays in an uncompressed ZIP; BundleWriter and Bundle
replay           BundleVolume, BundleCrops, replay and the comparison (pandorica replay)
stitched         the stitched-box builder (StitchedView)
bench, truth     pandorica bench; seam-inspector marks to a truth file (pandorica truth)
```

## Related work

`pandorica.stitch` is a from-scratch Python reimplementation in the serial-section
EM lineage; it does not include code from any of the projects listed below.
Each entry combines the citation with what `pandorica.stitch` does differently.
Citing any of these is a scholarly courtesy for positioning context, not a
legal obligation imposed by pandorica's license.

### Direct predecessor — SerialSectionAligner

Lindow, Brünig, Dercksen, Fabig, Kiewisz, Redemann, Müller-Reichert &
Prohaska, *"Semi-automatic stitching of filamentous structures in image
stacks from serial-section electron tomography,"* *Journal of Microscopy*
(2021), [doi:10.1111/jmi.13039](https://doi.org/10.1111/jmi.13039) —
[`zibamira/SerialSectionAligner`](https://github.com/zibamira/SerialSectionAligner).

The direct ancestor: per-interface MT ends + 3D directions → 2D
corresponding-point pairs → non-rigid alignment — the same core recipe used
here. SerialSectionAligner is *semi-automatic* (operator validates and
corrects); `pandorica.stitch` automates that workflow.

| | SerialSectionAligner (Amira rigid-MLS) | `pandorica.stitch` |
|---|---|---|
| Deformation | rigid Moving Least Squares — can fold/swirl ("whirlpools") | regularised TPS guarded by `det J ≥ ε ∧ \|curl\| ≤ Ω`; unsafe fields rejected, never applied |
| Thresholds | hard-coded pixel constants | sampling gates in **ρ** (median end spacing) → voxel-size portable; microtubule geometry in physical Å |
| Bad correspondences | clustered/duplicate matches triggered whirlpools | explicit outlier/duplicate rejection before warping |
| Which ends join | operator decides | per-interface mixture model (same microtubule vs unrelated end); ends may stay unmatched |
| Section poses | greedy chaining → exponential scale drift | chained from the first section, with no scale per section: rigid without volumes, with the image's x/y stretch with volumes; with no shared landmark the chain is the global optimum |
| Coarse rotation | local seed; large/ambiguous rotations missed | global endpoint search + rigid CPD with degeneracy diagnostics |
| Sign ambiguity | resolved implicitly / can mis-stitch | ABSTAIN + stack-wide continuity (never silently mis-signs) |
| Trust | operator review | per-interface QC certificate (warp guard + join confidence) |

### Earlier ZIB tool — microtubulestitching

Weber et al., *PLoS ONE* (2014) —
[`zibamira/microtubulestitching`](https://github.com/zibamira/microtubulestitching).

The boundary MT-endpoint **projection** approach in
`matching/mt_endpoints.py` follows this paper — the only external method
referenced in source.

### Dominant existing baseline — IMOD `etomo --join`

Mastronarde & Held, *"Automated tilt series alignment and tomographic
reconstruction in IMOD,"* *Journal of Structural Biology* **197**(2),
102–113 (2017),
[doi:10.1016/j.jsb.2016.07.011](https://doi.org/10.1016/j.jsb.2016.07.011) —
[bio3d.colorado.edu/imod](https://bio3d.colorado.edu/imod/). License: GPL-2.0.

The dominant serial-section tomogram joining workflow today. Image-only:
`xfalign` for cross-correlation coarse alignment, `midas` for manual GUI
fix-up, `tomojoin` for rigid join with optional linear stretch.
`pandorica.stitch` adds an MT-graph prior (biology-aware, not only image-driven),
a regularised TPS warp
guarded by the diffeomorphism invariant (rather than rigid + linear stretch),
and ABSTAIN + per-interface QC instead of relying on operator review in `midas`.

### Contemporary Python sibling — msemalign

Watkins, Jelli & Briggman, *"msemalign: a pipeline for serial section
multibeam scanning electron microscopy volume alignment,"* *Frontiers in
Neuroscience* (2023),
[doi:10.3389/fnins.2023.1281098](https://doi.org/10.3389/fnins.2023.1281098)
— [`mpinb/msemalign`](https://github.com/mpinb/msemalign). License: GPL-3.0.

The most prominent contemporary Python serial-section aligner. Image-only,
petabyte-scale mSEM — different EM modality and scale from `pandorica.stitch`'s
tomograms. Shares the "register then refine" structure; does not address the
rotational sign degeneracies that motivate `pandorica.stitch`'s ABSTAIN
machinery, since those don't arise in mSEM imaging the same way.

### Slice alignment in napari — Okapi-EM

Perdigão, Ho, Cheng, Yee, Glen, Wu, Grange, Dumoux, Basham & Darrow,
*"Okapi-EM: A napari plugin for processing and analyzing cryogenic serial
focused ion beam/scanning electron microscopy images,"* *Biological Imaging*
**3**, e9 (2023),
[doi:10.1017/S2633903X23000119](https://doi.org/10.1017/S2633903X23000119) —
[`rosalindfranklininstitute/okapi-em`](https://github.com/rosalindfranklininstitute/okapi-em).
License: Apache-2.0.

A napari plugin for a neighbouring problem. Handles cryo-FIB/SEM
slice-to-slice alignment via SIFT plus charging-artefact filters specific to
FIB-SEM. The alignment problem (consecutive ablated FIB-SEM slices, microns
thick) is upstream of serial-section tomogram stitching — slice spacing,
deformation modes, and biological priors all differ.

### Algorithmic ingredients

- **Coherent Point Drift** — Myronenko & Song, 2010. `coarse/cpd.py` is an
  independent NumPy reimplementation of the *rigid* CPD core (GMM-EM with
  an explicit uniform-outlier term — no external CPD code is used). It is
  used here only as a robust, gate-free coarse *matcher*; the non-rigid
  stage is the guarded TPS, not the CPD/BCPD non-rigid extension (Hirose,
  2021), so the matching keeps CPD's probabilistic robustness while the
  deformation is made provably safe rather than only smooth.
- **Thin-plate splines** — Bookstein, 1989. The non-rigid warp basis.
- **scipy primitives** — `optimize.linear_sum_assignment` (Hungarian matching), `ndimage`
  (resampling).

## Future work

- [ ] **Resolve flagged interfaces beyond ABSTAIN** — add a stronger sign
  authority and/or an operator-assisted path so a genuinely ambiguous large
  rotation is corrected, not just flagged.
- [ ] **Large-rotation canvas efficiency** — a genuine large rotation between sections (about
  90°, when tomograms are mounted or imaged rotated) is *correct*, but it gives a large, partly
  empty output canvas. The uncompressed `.am` or `.mrc` that pandorica writes stores every
  voxel; only a compressed encoding (for example AmiraMesh `HxZip`) or another output format
  could save disk, and whether Amira and other readers accept that is untested.
- [ ] **Loop-closure / multi-gap MT constraints** — the poses are chained cut by
  cut (no shared landmarks across gaps); coupling MTs that span several sections
  would let all poses be fitted together.
- [ ] **Sign vote of the image-only rotation** — the cross-check from cell geometry
  (`contour_rotation.py`) votes on the 180° sign with the organelle constellation, which is
  weak on near-circular faces; such interfaces are flagged for review. Tuning the vote and
  the segmentation on more specimens is open.
- [ ] **Broader validation** — exercise across more datasets, voxel sizes, and
  section counts; expand the regression suite with real-data fixtures. Two
  reviewed stacks exist (see *Measured accuracy*); more are needed.
- [ ] **Automatic end classification** — read from the image whether a tip is a
  real microtubule end (open or flared) or a cut end, and feed it to the join
  decision as evidence. Needs more labelled examples first.
