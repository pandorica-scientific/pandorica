<p align="center">
  <img alt="pandorica.stitch" src="../../resources/assets/pandorica-tile-512.png" width="120">
</p>

# `pandorica.stitch` — serial-section tomogram stitcher

Automatic, no-landmark stitching of a stack of serial-section electron tomograms into one volume
with a merged microtubule (MT) network, which says where it is not sure.

> **New to the tool?** Start with [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) — a
> plain-language tour of the pipeline, no math required. This README is the
> dense reference.

With a graph for every section, each cut goes through one path, with or without volumes:

1. **Place** the upper section on the lower one from two witnesses, the microtubule ends and the
   pictures of the two faces. A cut for which they say too little is **not placed**, and marked.
2. **Decide** which microtubules continue. **Sure** joins are drawn, and no other join shapes the
   stitch; **possible** joins get a number, a level and a reason, and change nothing.
3. **Warp** by the smooth field of the sure joins. Regions without microtubules are then aligned
   from the images (the image fill).

Without a graph for every section the stitch is **image-only**: poses and warp from the images
alone. The package is self-contained (no GUI) and runs headless on a workstation, a Mac (MPS), or a
CUDA box.

```python
from pandorica.stitch.cli import run_stitch

if __name__ == "__main__":  # in a script: each worker process re-runs its top level
    run_stitch("path/to/sections")  # writes <input_dir>/stitched_output/
```

Contents: [Data model](#data-model-and-units) · [Formats](#input-and-output-formats) ·
[Method](#method) · [Options](#options) · [Reading a result](#reading-a-result) ·
[Known limits](#known-limits) · [Accuracy](#measured-accuracy) ·
[Record and score](#the-record-and-the-score) ·
[Sharing a case](#sharing-a-case---share-replay-and-bench) · [Module map](#module-map) ·
[Related work](#related-work) · [Future work](#future-work)

---

## Data model and units

* A section is an `[N, 4]` spatial graph of `[id, x, y, z]` points (microtubule
  centerlines); the in-plane pose and warp act on `(x, y)`, while `id` and `z` pass
  through untouched.
* Coordinates are in **Å**. Lengths that depend on how densely microtubules are sampled (the reach
  of the placement's fit, the neighbourhoods of the join decision, the scale of the warp) are in
  **ρ**, the median nearest-neighbour spacing between the boundary ends of the denser face, at least
  a microtubule's width (`geometry.endpoint_rho`), which keeps them **portable across voxel sizes**. Lengths that describe
  microtubule *geometry* are physical constants in Å: the boundary zone (100 nm), the direction
  window behind a tip (15–115 nm), the candidate radius of a join (250 nm), and the thresholds of
  the track clean-up (`refine/settings.py`, written to the record, not command-line options).
* Convention (**Z-up**): a section's *top face* = high-Z, *bottom face* = low-Z;
  the physically-adjacent pair across the cut between section *k* and *k+1* is
  `top(k) ↔ bottom(k+1)`.
* A **pose** is a 2-D affine map `x' = L x + t` (`transform.solver.Pose`). Section 0 stays where it
  is; every other section's pose is composed cut by cut. With no landmark shared between cuts, this
  chain is already the best fit of all poses together.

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
| Amira spatial graph `.am` | `read_spatial_graph`: ASCII or binary, AmiraMesh or Avizo, either byte order; the possible joins in a graph pandorica stitched are left out, with a note | Å | Amira: the volume's frame, moved on loading by minus the volume's x, y origin (the BoundingBox corner), with a note when that origin is not 0; MRC/TIFF: the index frame |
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
* **Contrast** (`contrast.py`). Before anything is placed, each face gets the asymmetry `(q99 + q01
  − 2 q50) / (q99 − q01)` of its nonzero grey values: negative where dense matter is dark (so it was
  in every real face surveyed that was not too uniform to measure). The sign most sections have is
  the stack's (a tie: dark). A section whose faces all have the other sign is read mirrored only
  when the rotation sweep finds more support at its cuts with it mirrored; a warning says so.
  Mirrored, a value `v` reads `c − v` (`Section.contrast_pivot`), the exact undo of an inversion
  made the same way (no value clipped; padding 0 again): `c` is one of `contrast.MIRRORS` (0, 1,
  255, 1023, 4095, 16383, 32767, 65535, at least the section's largest face value unless 0; an
  integer type's own `min + max`; for half precision only those it holds exactly, 0 to 1023), the
  one that puts the section's median face grey value nearest the other sections'
  (`mirror_constant`). So 12-bit values in a 16-bit file inverted as `4095 − v` keep their level.
  `stitch_record.json` names the section with `c` (`"contrast_flipped"`). A shared case's bundle
  keeps its planes as the file holds them (the replay finds the flip again) and its stitched-volume
  parts as the stitch read them.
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

Beside these, every run writes `stitch_record.json`, `stitch_log.txt` and `stitch_report.html`. A
`stitched_spatialGraph_removed.am` of an earlier run into the same folder is deleted.

**The segments (edges) of `stitched_spatialGraph.am`** (a graph stitched with microtubules). First
come the microtubules, one edge each; between neighbouring sections they run through sure joins
only. Then comes one two-point edge per possible join, from the lower end to the upper one, on the
nodes of the two microtubules (`possible.draw_possible`). Its points repeat the two ends with
their point fields, and its other edge fields are 0. The microtubules and the nodes are the same as
without it. A program that counts or measures microtubules takes the edges with `PossibleJoin` = 0
(`possible.microtubules_only`). With IMOD output the possible joins are listed in the record only.

| Field | On | Holds |
|---|---|---|
| `SectionIdx` | point | the section, from 0 |
| `AtJoint` | point | 1 at the two points where a chain passes from one section to another |
| `Joins` | edge | an Amira label group: the level of a possible join, 3 `Possible_level_3` (best), 2 `Possible_level_2`, 1 `Possible_level_1`; 0, no label, for a microtubule |
| `PossibleJoin` | edge | the number of the possible join, 1, 2, 3 … over the whole stack; 0 for a microtubule |
| `JointAngleDeg`, `JointOverallDeg` | point | at a joint, the 3D angle between the direction before the cut and the direction after it: over up to 5 points on each side, and over the whole pieces. 0° runs straight on. The step between the two tips is not a direction and is left out: it crosses the missing height |
| `ChainLength`, `NJoints` | edge | how many pieces of sections the chain runs through, and that number less 1 |
| `MaxJointAngleDeg`, `MaxJointOverallDeg` | edge | the largest joint angles of the chain |
| `PieceId` | point | with the clean-up: the original Amira edge index of the point in its section, −1 at a point drawn through a missing section |
| `Smoothed` | point | with the clean-up: 1 where jerk smoothing moved the point |
| `RefineJoin` | point | with the clean-up: 1 at the two points of a join inside a section, 2 at those of a join across a missing section, 3 at those of such a join where no microtubule showed in the volume, 4 at the points drawn along the microtubule through the missing section |
| `BreakJoins`, `GapJoins`, `WeakGapJoins` | edge | with the clean-up: how many such joins (`RefineJoin` 1; 2 and 3; 3) the chain has |

A join drawn through a missing section has its new
points labelled with that section (`SectionIdx` k + 1), so `NJoints` counts it twice. The label
names the missing section, not where each point lies: a joined end may sit up to 1,000 Å from
its face, so the first and last new points can lie inside section k or k + 2.

**Labels of your own.** Any graph can get named and coloured labels, as Amira's Label Editor
makes them: on nodes (the ends), on segments, on points, or on entire segments with their nodes
and points. The labels a graph came with stay; those that lie inside other labels in Amira become
one flat list.

```python
from pandorica.io.amira import LabelGroup, read_spatial_graph, write_spatial_graph

graph = read_spatial_graph("stitched_spatialGraph.am")
red, blue, grey = (1, 0, 0), (0, 0, 1), (0.8, 0.8, 0.8)
poles = LabelGroup({"Pole1": (1, red), "Pole2": (2, blue)}, color=grey)  # 0: no label, grey
graph = graph.with_labels("KMT", poles, segments=per_segment, whole=True)  # entire segments
graph = graph.with_labels("Tip", poles, nodes=per_node, points=per_point)  # one value for each
write_spatial_graph("labelled.am", graph, binary=True)
```

Amira deletes a segment together with either of its nodes. The possible joins share their nodes with
the microtubules, so their label `Joins` is on the segments only. Labels on points are written the
same way as on nodes and segments; no file saved by Amira with such labels was at hand to compare.

An 8-bit `stitched_volume.mrc` follows the MRC standard and IMOD (since 4.9): signed bytes, the
value minus 128, with IMOD's signed-byte flag and `NVERSION` 20140. IMOD, `mrcfile` (napari),
TARDIS and Fiji's Bio-Formats Importer read it correctly. Fiji's File > Open does not: its MRC
reader takes every 8-bit file as unsigned, so the darker values wrap to the top of the range.
Open 8-bit MRC in Fiji with Plugins > Bio-Formats > Bio-Formats Importer. 16-bit and float MRC
open correctly either way.

Limits: Amira's row order for TIFF is not checked (an Amira graph on a TIFF stack gets a note);
a stack whose sections are all inverted is not noticed (the contrast check compares each section
with the majority); floating-point data with negative values was checked on one altered demo
copy (EXP-022), signed integer data was not. Measured in EXP-011; the
binary graph, the ASCII slabs and `--force-pixel-size` in EXP-012.

## Method

The steps of a stack with a graph for every section. Steps 1 to 5 work on one cut at a time and know
nothing of the other cuts (`cuts.stitch_sections`).

```mermaid
flowchart TB
    C0[0 · Track clean-up of the section graphs] --> E[1 · Boundary ends of both faces<br/>tip within 100 nm, path-chord direction]
    E --> P[2 · Placement<br/>ends + face pictures → pose, missing height, score]
    P -->|score below 1| N[Not placed<br/>rotation and shift only, no joins, no warp, no fill]
    P -->|score 1 or more| D[3 · Decision<br/>every pair: one microtubule or two?<br/>one-to-one, lead of each join]
    D -->|sure joins only| S[4 · Seam law and field<br/>g, b and the smooth field]
    S -->|five decisions| D
    S --> W[5 · Pose takes the plain part,<br/>the warp keeps the bending]
    W --> F[7 · Image fill<br/>zero at the sure joins, guarded, checked]
    F --> X[8 · Export: sure joins chain the graph,<br/>possible joins are labelled segments,<br/>then the clean-up after the joins]
    N --> X
```

### 0. Track clean-up of the section graphs

`--refine-tracks`, on by default (`refine_sections` in `refine/start.py`, called by `run_stitch`
before anything is placed, and only when every section has a graph; the path is chosen before, so a
section the clean-up empties does not switch the run to image-only). In each section, in this order:
**exact copies** (the same points to 0.1 Å, in either direction; the lower id stays), **pieces under
100 Å**, and **pieces lying on a longer piece** of the same section (resampled every 20 Å: at least
75% of the points within 150 Å of the longer piece, median distance at most 100 Å, chords within 10°
over the shared stretch; decided from the longest down) are removed. (A copy that stayed would be
the original's equal rival, and their joins only possible.) **Jerks** are then smoothed
(`refine/smooth.py`): a track's smooth line is a Gaussian average of its points over arc length (σ
200 Å, cut at 3σ), and a point's deviation is its distance across the track from that line. One
threshold per dataset, measured on the pieces left: the median plus 5 × 1.4826 × the median absolute
deviation of all deviations, at least 30 Å. A point above it starts a jerk; the stretch is widened
by 200 Å each side and moved towards the smooth line by 70% at the jerk, tapering to 0 at its edges,
never more than 125 Å. Points within 200 Å of a track end, and tracks under 5 points or 500 Å, never
move; the point count does not change. Last, **tracing breaks inside a section** are joined: two
piece ends at most 800 Å apart, facing within 30°, at most 250 Å sideways of each other's line, each
ahead of the other, and each the other's best by `gap + 2 × sideways`. Only ends farther than 1000 Å
(`FACE_ZONE_A`) from both faces of the section take part, so a break join never takes an end that
step 3 could join across a cut; breaks nearer a face are left to step 8. The two pieces become one
under the lower id, joined by a straight step. Every row keeps the original Amira edge it came from
(`Section.refine_piece`, `refine_origin`), so the record and `pandorica score` keep naming the
input's edges and ends.

### The seam step

A layer is missing at every cut: material is lost and a tracer stops short of the face. So the two
ends of one microtubule lie apart *along* the microtubule. With `s` its slope, the in-plane travel
per Å of height,

```
upper end − lower end = (g + b · depth) · s        depth = depth_lower + depth_upper
```

`g` is the height missing between the faces, `depth` how far the two ends lie below their faces, and
`b` the share of that depth which counts (1 by geometry alone; how much it really is depends on the
tracing). This is geometry, not a shift or a bend of the section. Taken for either, it moves the
section and brings wrong partners close. So before anything is fitted or decided, `joins.carry`
moves every end half way:

```
P_i = lower_i + (g/2 + b · depth_i) · s_i          Q_j = upper_j − (g/2 + b · depth_j) · s_j
```

A slope is the direction's `(x, y)` over its z part, the z part taken as at least 0.25 (`MIN_RISE`),
so at most 4 Å sideways per Å of height.

### 1. Boundary ends

`matching/mt_endpoints.face_endpoints`. A microtubule's **tip** at a face is the path end nearer
that face, found along the path: sorting points by Z picks an interior point of a wavy microtubule.
It counts when it lies within 100 nm of the face (`FACE_ZONE_A`). Its direction is the chord over
15–115 nm of path behind the tip, skipping the last bit that manual tracing often bends
(`DIR_SKIP_A`, `DIR_LEN_A`). The end is carried through every later step as `(piece, end)`, `end` 0
for the piece's first point and 1 for its last.

### 2. Placement

`matching/placement.place`: rotation, shift and stretch of the upper section, and the missing
height, from the ends and the pictures. The pictures are the two faces the image fill reads
(`image_warp.read_faces`: a maximum projection of the outer 232 Å, in face pixels near 92.8 Å). They
are read once for both. They are used only when *every* section has a volume; a cut with a face
under 64 pixels, or without faces, is placed by the ends alone.

* **Proposals.** From the ends: for every rotation in 2° steps, a vote over all pairs of ends whose
  directions are within 30° (`_LIKE_DEG`), on a grid of ρ/2, for the shift at which most of them
  meet; the best three rotations at least 6° apart are refined to 0.25° on a grid of ρ/4. From the
  pictures: a masked correlation over all rotations in 3° steps at 400 Å pixels, refined in 0.5°
  steps at 200 Å; the best one.
* **Improvement** (`_pull`). Every pair of like ends within reach pulls with the weight
  `exp(−d² / 2σ²)`, σ going from ρ/2 over ρ/4 to ρ/8 (never under 150 Å), at most 12 weighted fits
  each: once rotation and shift, then once with a stretch, whose two factors must stay within
  0.75–1.33. The stretch is held near none, as loosely as a placement may be off
  (`transform/pair_fits.fit_placed_2d`: 150 Å at 1 µm): ends spread over the section overrule that,
  ends along a line do not. No join is decided here.
* **Missing height.** Each of the best three candidates is improved for `g` = 0, 150, 300 and 450 Å
  (`SEAM_HEIGHTS_A`, `b` = 1). Where all microtubules lean the same way, the ends alone cannot tell a missing height
  from a slide of the section along that lean; the pictures can.
* **Two scores.** `joins`: the summed log odds of the *sure* joins one decision (step 3) makes at
  the candidate. The others do not count: in a dense bundle nearly every end finds some partner at any
  placement, and another one as good. `pictures`: `z`, the correlation of the band-passed pictures at the candidate, in
  standard deviations above its mean over 30 wrong placements of the same two pictures (random
  rotation, shifted by up to a fifth of the picture). Pixels without data (exactly 0) are left out,
  and the mean is taken out first, so the black frame of an aligned tomogram does no harm.
* **Choice.** Among the candidates that pass the limit below, or among all when none does, the one
  with the largest `max(joins, 0) + max(z, 0)² / 2`. It is then moved to the shift, at most 2,500 Å
  away, at which the pictures agree best, and pulled by the ends again, up to five times, while that makes it better.
* **Placed** when

  ```
  max(joins, 0) / JOINS_LIMIT + max(z, 0) / PICTURES_LIMIT ≥ 1        JOINS_LIMIT = 61, PICTURES_LIMIT = 22
  ```

  Each limit is twice the highest value on faces that cannot match (EXP-026): for the joins whole
  faces with one of them mirrored, small dense windows of them, and made faces; for the pictures
  the mirrored faces. This is `Placement.score`; `Placement.placed` says whether it reaches 1. On an
  artificial cut (`tests/cut_maker.py`; 200 microtubules cross, noisy pictures) the score is 21.2
  with everything, 0.57 with 8 microtubules alone, 0.62 with the pictures alone, 1.25 with these
  two together, and 0.17 with the upper section mirrored.

A cut that is **not placed** keeps the rotation and shift of its best candidate, without a stretch.
It gets no joins, no warp and no image fill.

### 3. Decision: which microtubules continue

`matching/joins.join_log_odds` and `assign`, on carried ends. Candidates are the pairs within 2,500
Å in the plane and 60° in 3D (`REACH_A`, `MAX_TURN_DEG`). Each gets the log odds of "one
microtubule" against "two unrelated ones":

```
log odds =  ln t₄(offset; σ(depth), slack) + ln halfnormal(turn; τ)            as one microtubule
          − ½ (ln n_lower + ln n_upper) − ln h(turn)                           as two: density of ends, histogram of turns
          + ½ (logit c_lower + logit c_upper)                                  how often ends at these depths go on
          + ½ (ln c_lower/c̄_lower + ln c_upper/c̄_upper)
σ(depth)² = spread² + (growth · depth)²
```

* The offset is a 2-D Student-t with 4 degrees of freedom. It is measured against the shift the
  neighbours share: a Gaussian-kernel average whose width (1 to 32 ρ) and shrink towards zero (0.5
  to 8) are the pair that best predicts each candidate's offset from the others'. Along the
  microtubule's in-plane direction it counts `slack` times less than across it.
* `c` is the chance that an end continues, per depth below the face (under 150, 300, 500, 750 Å, and
  more), started at 0.8, 0.75, 0.15, 0.05, 0.05 with the weight of 20 ends.
* `spread` (30–600 Å), `growth` (0–1), `slack` (1–4), τ (3–30°) and `c` (0.02–0.98) are fitted on
  the cut itself by 15 rounds of expectation-maximisation.
* The joins are the one-to-one set of pairs with the largest summed log odds
  (`linear_sum_assignment`), only pairs above 0, so an end stays unmatched unless joining it is more
  likely than not.

Five pairs of the same artificial cut (200 Å missing, a turned, stretched and bent upper section, 60
unrelated ends a face), with the log odds split into the offset with the density of ends, the turn,
and the depth. *Offset* is what is left after the seam step and the field:

| Pair | Apart as placed | Offset | Turn | Offset, density | Turn | Depth | Log odds | Best alternative | Lead |
|---|---|---|---|---|---|---|---|---|---|
| ordinary | 230 Å | 72 Å | 3° | 3.7 | 2.2 | 1.2 | 7.1 | 0 | 7.1, sure |
| leaning 68° | 2,014 Å | 9 Å | 3° | 4.6 | 2.2 | −0.2 | 6.6 | 0 | 6.6, sure |
| near, but turning | 91 Å | 106 Å | 17° | 1.8 | −0.6 | 1.2 | 2.3 | 0 | 2.3, level 3 |
| with a rival | 160 Å | 153 Å | 5° | 0.4 | 1.7 | 1.2 | 3.4 | 2.2 | 1.2, level 2 |
| a real end, its best candidate | 387 Å | 445 Å | 12° | −5.3 | 0.7 | 1.2 | −3.3 | – | no join |

The program finds `g` = 193 Å and `b` = 1.01 there, and all 200 right pairs: 196 sure, 4 possible, none
wrong.

**Sure and possible.** A join's **lead** is its log odds less those of the best alternative: another
partner of either end, or no join (0).

| Lead | Group | In the graph |
|---|---|---|
| ≥ 3 (`SURE_LEAD`, e³ ≈ 20 to 1) | **sure** | drawn; shapes the seam law, the warp, the pose, the fill's pins |
| 2 to 3 | **possible**, level 3 | a labelled segment, no part of a chain |
| 1 to 2 | **possible**, level 2 | the same |
| 0 to 1, or below 0 when another set of pairs gains more in all | **possible**, level 1 | the same |

The level ranks the joins of a stack; it is not a probability. The reason of a possible join is
`another partner is nearly as good` (some other partner has log odds above 0) or
`hardly better than unrelated ends`, with `; an end lies deep below its face` added when an end is
more than 300 Å (`DEEP_A`) below it.

### 4. The frame: seam law and field, from the sure joins only

`joins.decide` makes five decisions (`DECISIONS`). The first uses the placement, its missing height
and no field. After each one:

* **The seam law** (`fit_seam_law`). `g` and `b` are fitted beside one linear map of the cut,
  robustly (Huber weights), on the sure joins. The map is held near none (150 Å of shift, and as
  much 1 µm away) and the law near the placement's (150 Å for `g`, 0.5 for `b` around 1), as loosely
  as a placement may be off. Joins that lean different ways overrule both; joins that all lean one
  way cannot, and the placement's height stands. Slopes are measured with an error, which would pull
  `g` and `b` towards 0. It is estimated from how much the slopes of a pair's two ends differ, and
  taken out.
* **The field** (`fit_field`, `JoinWarp`). One shift plus one term per sure join with the kernel
  `−r`, `r` in ρ. The terms cancel far away, so outside its joins the field levels off instead of
  running on as a thin-plate spline does. The smoothing is the one of 0, 1, 5, 20, 100, 500, 2,500 and 12,500 with
  the smallest median miss at a join when the field is fitted without it.

With fewer than 8 sure joins (`MIN_FRAME_JOINS`) both go back to the placement's. The field of the
last decision is the warp of the cut.

### 5. The pose takes the plain part

`cuts.join_cut` splits the last field at its sure joins (`JoinWarp.split`) into the best plain map
(rotation, shift and stretch, held near none as in the placement's pull), which is composed onto the
placement's pose, and the bending that is left, which is the cut's warp. One after the other they are the field. The reason is the export: it
gives half of a warp to each of the two faces and fades it out through the section, so a plain shift
left in the warp would shear both sections.

This warp has **no guard against folds**: it rests on sure joins only, the seam step is out of it,
and its smoothing is chosen by prediction. The export warns where a warp is too steep to be inverted
exactly.

A piece offers one end to each face of its section, never the same one, so no end can be joined at two
cuts. Possible joins are numbered 1, 2, 3 … over the stack (`number_possible`).

`stitch_sections` returns a `Stitch`: `poses`, and per cut a `CutResult` with `placement`, `pose`,
`sure`, `possible`, `warp`, `law` (`g`, `b`), `spread`, `ends`, and `placed`, `chained` (placed,
with a sure join) and `few` (placed, with fewer than 8 sure joins).

```python
from pandorica.stitch.cuts import stitch_sections
from pandorica.stitch.dataset import load_dataset
from pandorica.stitch.image_warp import read_faces

if __name__ == "__main__":
    ds = load_dataset("path/to/sections")
    result = stitch_sections(ds.coords_list(), read_faces(ds), section_names=ds.names, workers=4)
    for cut in result.cuts:
        print(cut.placed, len(cut.sure), len(cut.possible), cut.placement.score)
```

### 6. Image-only poses

When not every section has a graph, all poses come from the images alone (`image_pose.py`); steps 1
to 5 do not run, and nothing is joined. Both rotation and translation come from one large-window
block-match plus a **confidence-weighted RANSAC** rigid fit: each swept angle is block-matched onto
the reference and a rigid transform (rotation + translation) is fitted on the most matchable cells,
keeping the angle with the most weighted inlier **support** (a wrong 180° flip leaves few rigidly
consistent cells, so its support collapses), and that angle carries its RANSAC pose. A cell is
matched only where its texture is at least 0.3 of the face's own pixel noise (`match.face_noise`),
so 8-bit, 16-bit and floating-point faces are judged alike; a cell with no pixels of the moving
section is skipped, and the two sections may differ in size. Cell **geometry**
(`contour_rotation.py` — nuclear-envelope contour + organelle constellation) runs as an independent
cross-check. An interface is **flagged for review** when the two 180° branches tie in weighted
support (a central-disk NCC then breaks the tie, but the flag stays), when geometry disagrees, or
when too few cells are rigid inliers to trust the shift (it then keeps a rotation-only rigid) —
never silently committed. With the angle fixed, a per-axis stretch `(sx, sy)` is fitted with a small
window and taken over when the two factors differ by more than 2% (`_ANISO_GATE`) and lie within
0.75–1.33; one outside is refused and the cut flagged. The image fill then does the local warp over
the whole face.

### 7. Image fill

`image_warp.image_residual_warps`, for the regions without microtubules (`--no-image-fill` turns it
off; it needs a volume for every section). The faces, the upper one placed by its pose and the cut's
warp, are block-matched where no microtubule ends lie, and a second warp is fitted to the matches.
The fill's window, search and mask are scaled to the pixel size so they cover the same physical size
on every stack.

* **Guard** (`transform/warp.fit_guarded_warp`, `transform/diagnostics.py`). The fill is a
  regularised **thin-plate spline**, sampled on a 48 × 48 grid and at every match, edge midpoint and
  triangle centre of the matches' Delaunay mesh (a spline can twist between two close matches inside
  one grid cell). It is accepted only if **det J ≥ 0.05 and |curl u| ≤ Ω** (`--warp-omega`, 0.3),
  both in ρ units. Else the smoothing goes up the ladder 0, 1, 5, 20, 100; if none is safe, the fill
  is refused. The curl bound matters as much as det J: a swirl can keep det J > 0 yet still be
  pathological.
* **Matches that disagree** with their neighbours are dropped before the fit
  (`match.disagreeing_matches`).
* **Pins.** The fill is zero at both ends of every sure join (image-only stitching: at every
  microtubule end there is). The pins are met exactly on the guard's first rung. A pair the fill
  pulls apart further than 3.73 times the cut's fitted `spread`, where right joins lie 1 time in 20,
  is held exactly on every rung and the fill refitted until none is left (`_hold_far_joins`; the
  half-fits and scrambled fills hold the same pairs). If the guard refuses a refit, the last fill
  stays, with a warning when a pair is left beyond.
* **Kept only when it helps.** Fitted on half of its matches, it must make the other half of the
  face agree better, by more than 1.645 times the noise and by more than 4 fills fitted to the same
  matches with scrambled directions reach at the same cut (their mean plus a margin; `_fill_cut`;
  otherwise "not shown to help").
* **Held at zero where it does harm.** Groups of neighbouring matches whose areas agree worse with
  the kept fill, where the held-out fills lose too by more than 1.645 times the noise of that loss,
  become pins and the fill is refitted once (`_harmful_matches`; kept as it was if the guard refuses
  the refit or fewer than 4 matches would remain; a group whose area is too small to measure that
  noise in is left alone; the refit is not checked again).
* A cut whose section is not placed is not filled (`section not placed`).

### 8. Export

`stitch.export_stitched`. Poses and warps are applied slice-wise into a shared canvas (the box
around every section's own corners under its pose, so sections of different sizes are held whole).
The warp of a cut and its fill are added. The sum is split half-and-half between the two sections
and blended linearly through Z. The graph is moved by it forwards; the volume is sampled through its
exact inverse (`_SliceInverse`), so a microtubule and its image land on the same pixel. Sections are
stacked face to face. The GPU is picked automatically (`--no-use-gpu` forces the CPU) and
memory-bounded (`accel.py`).

The sure joins chain the pieces into filaments (`chain.chain_filaments`); each piece is turned to
run up through the stack. Each possible join becomes an edge of its own between two chains
(`possible.py`).

**Track clean-up of the stitched graph** (`--refine-tracks`; `prepare_merged` and
`MergedRefine.finish` in `refine/end.py`, inside `export_stitched` once the chains are built and
before the graph is written; it needs a chained graph). An end of a possible join is not free: it is
never joined to anything else here. In this order: (1) **tracing breaks** on the chain ends still
free, by the rule of step 0 without its face limit; (2) **joins across one missing section**: a
chain ending within 1000 Å of section k's top face and one starting within 1000 Å of section k + 2's
bottom face, neither with a row in section k + 1, both cuts k → k + 1 and k + 1 → k + 2 with at
least 8 sure joins, at most 5000 Å apart, facing within 40°, at most 600 Å sideways, each the
other's best; not when the straight step passes within 300 Å of anything traced in section k + 1;
(3) **chains under 250 Å** removed when a chain still kept comes within 150 Å of them (the shortest
decided first; a short chain on its own stays); (4) a **chain lying on a longer chain** removed, by
the overlap rule of step 0, but never a chain with rows in a section where the longer one has none;
(5) **seam smoothing**: the jerks within 1000 Å of arc length of a joint (a join between sections, a
break join or a gap join), with the threshold measured at the start; (6) **density at the gap
joins** (`refine/density.py`), only with the stitched volume this export writes at `--downscale 1`
(steps 1–5 run before the volume is warped; the boxes step 6 reads are listed then and kept as the
slices are written, so it reads nothing back from the disk, and a box not kept is read from the
file): templates are the mean cross-sections of the traced microtubules (flat and steep), and each
gap join's straight step is cut every 100 Å (each cut averaged over ±100 Å) and scored by normalised
cross-correlation within 100 Å of the step; a path through the cuts (at most 3 voxels of change per
cut, pinned to the traced ends) with a median score of at least 0.3 replaces the step by one new row
per cut (`PieceId` −1, `SectionIdx` k + 1); under 0.3 the step stays and the join is flagged; with
fewer than 3 cuts in imaged data, or one of its three sections not written, the join is not
measured. Traced rows are never moved by this step. A joined chain keeps the lower chain id. A join
between sections, sure or possible, that lost an end with a removed chain is taken out of its
interface in the record and listed under `refine.end`. The removed tracks, with those removed in
step 0 placed like the kept rows of their section, go to `stitched_spatialGraph_removed.am`.

Two export kwargs (both surfaced as `run_stitch` and CLI flags) tune cost vs fidelity:

| kwarg | default | what it does |
|---|---|---|
| `warp_coarse_px` | `8` | The warp fields are sampled on an `(Hc/N) × (Wc/N)` coarse grid and bilinearly upsampled to canvas pixels (`_CanvasGrid`); the exact inverse of each slice's warp is solved on the same grid (`_SliceInverse`). The fields are smooth, so the sub-pixel error scales ~ `coarse_px² · field_curvature`. Set to `0` for full per-pixel evaluation, which is much slower. |
| `gpu_chunk` | `None` → auto | Z-slices per `grid_sample` call in `accel.warp_volume_torch`. `None` budgets ~50 % of free CUDA memory (`accel.auto_gpu_chunk`); MPS has no free-memory API so it falls back to 4. |

They are independent, and the `Settings (every value, for reproducing the run)` block of
`stitch_log.txt` records the values actually used, so a re-run with the same flags is exact.

### Cuts side by side

A cut needs only the ends and pictures of its two faces. Placing, joining and warping, and then the
image fill, therefore run one cut per process (`parallel.py`), `workers` processes in all
(`--workers`; the CPU count minus 2 by default), each with one thread for linear algebra and OpenCV.
One worker runs everything in the main process. The image-only poses match their cells in `workers`
threads. On macOS the results do not depend on the number of workers, to the last bit. With OpenBLAS
(Linux, Windows) the main process's linear algebra uses every core and a worker's one thread, which
can change the last bits of a fit; `OPENBLAS_NUM_THREADS=1` makes them equal. A Python script must
call `run_stitch` under `if __name__ == "__main__":`, because each worker process starts by running
the script's top level; without it the run stops with an error that says so.

### The run report

`report/`. `run_stitch` keeps a `RunJournal` (`report/journal.py`): each line goes to
`stitch_log.txt` as it is written, with the time since the start (`[0:01:23.4]`), and to the
terminal by its kind (`say` both; `detail` the file, and the terminal with `--dev`; `clean` the
terminal without `--dev`; `warn` both, marked `!`, and the page's list of things to check). The run
is a list of steps (the keys of `report/view.py`'s `SHORT`); the export's progress messages mark its
sub-steps. After each step `report/view.py` builds the page's data and `report/render.py` writes
`stitch_report.html` (Jinja2, `report/template.html`; one file, its data and pictures inside, no
network), through a temporary file and a rename. A rerun into the same folder renames the earlier
log and page to `*.previous.*`, deleted when it finishes; a `*.previous.*` already there is kept, so
failed reruns never replace the log of the last finished run. A `ResourceMonitor`
(`report/resources.py`) samples the run's processes, the main one and the workers, every 0.25 s on a
thread (the interval doubles past 3,000 samples), and at every step boundary: memory (the footprint
on macOS, resident memory elsewhere), processor time, bytes read and written as the operating system
counts them (`proc_pid_rusage` on macOS, psutil elsewhere; no administrator rights) and graphics
memory (CUDA, MPS). A `SeamKeeper` (`report/seams.py`) takes the mean of the 9 slices each side of
every cut as the export writes them (through `CopyingWriter`, read-only, shrunk by whole blocks to
at most 1,000 pixels), each cut's warp field and the sure joins, the possible joins and the free
ends at the cut; its hooks are guarded, so an error in them leaves the seams off the page and the
outputs as they are. An error, Ctrl-C or SIGTERM (turned into `RunTerminated` and passed on to the
workers; exit 143 from the command) ends the log with `--- Stopped ---`, the step, the error and the
traceback, rebuilds the page, and is raised again. The report changes no output (EXP-020).

## Options

The options of `pandorica stitch` are the keyword arguments of `run_stitch`, with dashes; `--help`
prints them in full.

| Option | Default | What it does |
|---|---|---|
| `--input-dir` | required | the folder of volumes and graphs |
| `--output-dir` | `<input_dir>/stitched_output` | where the outputs go |
| `--image-fill / --no-image-fill` | on | align the regions without microtubules from the images (needs volumes) |
| `--method` | `ncc` | the image fill's matching: `ncc`, `grad` (on edge maps) or `mi` (mutual information, slower) |
| `--warp-omega` | `0.3` | the largest local twist the *image fill* may have |
| `--refine-tracks / --no-refine-tracks` | on | the track clean-up before and after the joins |
| `--downscale` | `1` | take every N-th voxel of the volumes |
| `--use-gpu / --no-use-gpu` | on | warp on the first GPU found, else the CPU |
| `--gpu-chunk` | auto | slices per GPU call (see step 8) |
| `--warp-coarse-px` | `8` | spacing of the warp grid (see step 8) |
| `--workers` | CPU count − 2 | processes for the cuts |
| `--pixel-size` | none | pixel size (Å) for files that carry none |
| `--force-pixel-size` | none | pixel size (Å) that replaces every file's own |
| `--imod-objects` | all open contours | IMOD objects to read as microtubules, e.g. `1,3` |
| `--dev / --no-dev` | off | show in the terminal everything the log gets |
| `--share / --no-share` | off | also save a case bundle (see *Sharing a case*) |

There is no option for the placement or the join decision: their numbers are constants of
`matching/placement.py` and `matching/joins.py`.

## Reading a result

**Terminal.** One line per cut (`stitch/cli._cut_line`):

| Line | Meaning |
|---|---|
| `✓ a → b   joined · N sure, M possible` | placed, at least 8 sure joins |
| `! a → b   joined · N sure, M possible · few sure joins: look at this seam` | placed, 1 to 7 sure joins: the joins are drawn, there is no warp |
| `! a → b   not joined · 0 sure, M possible · few sure joins: look at this seam` | placed, no sure join |
| `✗ a → b   not placed · its position is a guess: look at this seam` | `Placement.score` below 1 |

A console that cannot print the marks shows `ok`, `!`, `x`. Under the lines the cuts that are not
placed and those with few sure joins are listed again, with the number of sure and possible joins in
all.

**Log.** Per cut one line more (`_cut_detail`): the rotation, the two stretch factors, the ends of
the lower and the upper face, `placed` with the score, its two parts (`joins`, `images`) and where
the winning candidate came from, the sure joins, the possible ones by level, the seam law (`g` Å +
`b` x depth) and the smoothing of the warp (`none` without one). `--dev` shows it in the terminal.

**Report page.** The same states (`joined`, `few sure joins`, `not joined`, `NOT PLACED`), the
numbers of sure and possible joins per cut, and in the seam pictures sure joins as lines with dots,
possible ones as dashed lines with diamonds (number and level on pointing), and ends without any
partner as circles.

**What to do.** A cut that is **not placed**: every section above it sits on a guess. Look for a
missing, swapped or turned-over section; run with volumes if you ran on graphs alone; trace more
microtubules near the two faces; or stitch the two parts as separate stacks. A cut with **few sure
joins**: the pose passed the limit and the joins are sure, but without a warp the seam may be off
away from the middle, so look at it. **Possible joins**: colour the stitched graph by its label
group `Joins`; `PossibleJoin` is the number the report and the record use. The longer version is in [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md#reading-the-result).

## Known limits

* **A handful of microtubules without images is not placed.** Even perfect pairs reach `JOINS_LIMIT`
  only from about 12 joins on (made faces: 10 rarely, 14 always).
* **Microtubules traced twice have only possible joins**: each copy is the other's equal rival. The
  clean-up removes copies before the joins (on by default), but only exact ones and pieces that lie
  on another.
* **Traces are cut at the volume's box** (`dataset.clip_to_volume`), which widens the gap at the
  seam. The seam law takes out most of what this costs, since the gap runs along the microtubules.
* **Sections are stacked face to face.** The missing height `g` is known per cut (`seam` in the
  record), but no empty slices are put in, so a slanted microtubule makes a small step at each cut
  and the stitched volume is thinner than the specimen was.
* **A level is a rank, not a probability.**
* **Crossing joins are not looked for.** Two sure joins of parallel neighbours could swap partners; none
  that do were found (EXP-026). Joins that cross only when seen from above are no fault: microtubules
  at different heights do. A whole bundle joined one microtubule further along would not be noticed.
* **The warp of the sure joins has no fold guard** (step 5).
* **One section without a graph makes the whole run image-only**, and one without a volume leaves
  out the pictures, the image fill and the stitched volume for all.

## Measured accuracy

Measured with version 1.20.0 (EXP-026):

| Stacks whose joins a person checked one by one | Sure joins | With the possible joins |
|---|---|---|
| many microtubules cross | recall 0.94, precision 0.92, no wrong partner | recall 0.98, precision 0.91, a wrong partner in under 1% |
| few microtubules cross | recall 0.79, none wrong | recall 0.92, 2% wrong |

What lowers the precision on the first stack is sure joins at ends for which the truth names no
partner: they are not known to be wrong.

| Placement | Result |
|---|---|
| real cuts placed | 98% |
| the same without images | 90% |
| exchanged or turned-over pairs of faces, which cannot match, placed | none |

The scores of earlier versions are in `CHANGELOG.md`.

## The record and the score

Every export writes `stitch_record.json` (`stitch.write_stitch_record`): what it did, in the terms
of the input. An edge is the original Amira edge index in its section's graph and an end is 0 (the
edge's first point) or 1 (its last), also where the clean-up merged pieces; a section is its
position in the stack, from 0.

| Key | Holds |
|---|---|
| `pandorica_version`, `sections` | the version; the section names in stack order |
| `poses` | per section `Angle`, `Tx`, `Ty` (Å), `Scale` and the linear part `L00`, `L01`, `L10`, `L11` |
| `load_options` | `pixel_size`, `force_pixel_size`, `imod_objects` as given, for `pandorica score --data` |
| `outside_volume`, `resampled`, `contrast_flipped` | only when they apply: per section what was cut outside its volume, read resampled, or read flipped |
| `interfaces` | one entry per cut (next table) |
| `refine` | the track clean-up (below) |

| Key of an interface | Holds |
|---|---|
| `label` | `"<section k>-><section k+1>"` |
| `placed` | whether the upper section was placed |
| `chained` | `true` when it is placed and has a sure join: microtubules are drawn across the cut |
| `joins` | the **sure** joins in the graph, `[edge_a, end_a, edge_b, end_b]` |
| `possible` | the possible joins, `{"number", "join", "level", "reason"}`; the number and level are those of the graph's labels |
| `seam` | the seam law, `{"g_A", "b"}`; at a cut that is not placed, the best candidate's height and 1 |
| `image_fill` | what the fill did: `filled`, `too few matches`, `refused by the guard`, `not shown to help`, `no faces`, `too small for the window`, `section not placed` |
| `image_fill_check` | the fill's held-out check: `gain`, `noise`, `z`, `null_z`, `centre`, `bar`, `kept`, `pinned`, `held`, `pull_left` |

An image-only run has only `label`, `chained` (false), `joins` (empty) and the fill's two keys. New
in 1.20.0: `placed`, `possible`, `seam`, and `refine.end.removed_possible`. Gone: `join_fit`,
`guard`, `weak`, `warp` and `warp_softened`. `joins` held all joins before 1.20.0; it now holds the
sure ones.

**`refine`**, with `--refine-tracks`: `settings` (every threshold of `RefineSettings`),
`threshold_A` (the jerk threshold used), `start` (`copies`, `short`, `overlaps` as
`[section, edge]`; `break_joins` as `[section, edge_a, end_a, edge_b, end_b]`; `smoothed_points`;
`face_moved`, the sections whose lowest or highest point a removed piece held) and `end`
(`break_joins`; `gap_joins` as `[section_a, edge_a, end_a, section_b, edge_b, end_b]`; `short` and
`overlaps` as removed chains with their length and `[section, edge]` pieces, a short chain also with
`near_A`, the distance to the nearest chain kept, an overlap with the chain it lay on; `short_kept`,
the short chains kept, the same way (`near_A` `null` when no other chain was left); `gap_density`,
one entry per gap join in the order of `gap_joins`: `straight` and `recentred` (median scores along
the step and along the path), `moved`, `weak`, `slabs`, `edge_slabs` (cuts whose path point lies at
the 100 Å search limit), `median_shift_A` and `max_shift_A`, or `measured: false`; `density`, the
volume, voxel size and template window counts used, or `skipped` with the reason; `removed_joins`,
the sure joins between sections whose chain was removed, as
`[interface, edge_a, end_a, edge_b, end_b]`, taken out of their interface's `joins` so the score
counts only joins in the graph; `removed_possible`, the possible joins that lost an end so, the same
with the number in front; `removed_with_chain`, the end steps' own joins whose chain a later end
step removed; `smoothed_points`, `threshold_A`). The same counts are in `stitch_log.txt`.

**`pandorica score OUTPUT TRUTH [--data DIR] [--json]`** compares the record with a curated truth,
an Amira `SerialSectionStack` file or a truth JSON (`score.py`). It reports recall, precision and F1
of the **sure** joins, the wrong ones by kind (wrong partner, unmatched end, outside the curation,
no evidence), and on a line of their own the **possible** joins: how many are right and wrong, and
recall and precision of both groups together. A record from before 1.20.0 has one group and is
scored as it was. With `--data` it gives the pose error against `coarse_gt.json` (each pose is read
about the rotation centre it was recorded with, stored as `cx`, `cy`). With `--json` the result has
the possible joins under `possible` and both groups under `with_possible`.

## Sharing a case: `--share`, replay and bench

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
  | `run/` | the log, record, report page and graphs (the removed tracks' too); for an IMOD stack also an Amira copy of the stitched graph with `SectionIdx`; the home folder written as `~` |

  Bundles from users are read as untrusted: entries only by the names the manifest lists, `.npy`
  without pickles, every `.zarray` checked, a compressed entry refused.
* **The end of the run.** The done panel gains `bundle`, `size` and `upload`: the form opened in the
  default browser on a desktop (not over SSH: macOS, Windows, or Linux with a display; text browsers
  refused), else the address to open. The log ends with a `--- Case bundle ---` block: the file, its
  size, the size of each kind of piece, the notes and the seconds it cost. The record gains nothing.
  A failure or Ctrl-C still finishes the bundle (`failed`, `stopped`; the browser opens only after a
  failure); SIGTERM deletes it. An error in the sharing code never fails the run: it turns sharing
  off with one warning, `the case bundle was left out: <Type>: <message>`.
* **The full-resolution boxes** hold at most half of the volumes (`BOXES_SHARE`, `keep_to_share`),
  and the bundle at most 8 GB (`BUNDLE_BUDGET_BYTES`, `apply_budget`). They are of four kinds,
  dropped in this order where they do not fit: 1 around every microtubule end (`every_end`), 2
  around the ends near a cut without a join (`seam_ends`), 3 around the ends of possible joins
  (`possible_ends`), 4 what the density step reads (`density`). The manifest counts them under
  `full_boxes`.
* **Cost.** The volume, the graphs and the record are the same bytes with and without `--share`
  (EXP-021). A bundle has one to several gigabytes, and the run takes about a third longer. The
  bundles of our test stacks replay to the same bytes.

**`pandorica replay BUNDLE OUTPUT [--json]`** reruns a bundle with its own settings and prints a
`replay` panel: the verdict (`same as the bundle`, or what differs), the check file, the report and
the log. Settings this version no longer has (a bundle made before 1.20.0 holds three) are
ignored, with one note that names them; a missing one
takes its default, and `use_gpu` recorded as `None` is read as on, each with a note. OUTPUT gets the
graphs, `stitch_record.json`, `stitch_log.txt`, `stitch_report.html` and `replay_check.txt`, never a
volume; the bundle's inputs are extracted to `OUTPUT/.bundle_inputs/` (emptied first).

`replay_check.txt` compares the graphs (`stitched_spatialGraph.am`, `_removed.am`,
`stitched_model.mod`) byte for byte, and the record byte for byte once `pandorica_version` is set
equal. Per cut it says what became of the bundle's joins (still sure, now possible, now sure, gone),
what is new, and the largest move of the pose (Å and degrees). A record from before 1.20.0 has one
group of joins: each is looked for in both of the replay's groups, and a new possible join is not
counted as a change. When the bundle was made on another machine (system, processor, linear-algebra
library, thread settings) the verdict says that last-digit differences are expected.

The command exits 0 whether or not the result differs; `--json` prints the comparison instead. A
folder holding a stitch run's results (`stitch_record.json` without `replay_check.txt`) is refused
before anything is written; an earlier replay's folder may be reused. A read of a plane or a box the
bundle does not hold stops the replay (`cannot replay`, exit 1) naming the section and what is
missing. Only the density step goes on: other joins across a missing section may ask for blocks the
bundle's run never read, so it leaves such a join unmeasured, or is skipped when the templates'
blocks are missing, and the check says so.

```bash
pandorica replay ~/cases/pandorica_case_2026-12-14_091200.zip ~/cases/replay_case_1
```

**`pandorica bench FOLDER [--out DIR] [--against EARLIER] [--json]`** replays every `*.zip` of
FOLDER into `OUT/<bundle name>/` (default OUT: `FOLDER/bench_<version>_<YYYY-MM-DD_HHMM>`) and
prints one table per bundle. Per cut:

| Column | Holds |
|---|---|
| `sure joins` | before → now (for a record from before 1.20.0, all its joins) |
| `new` | sure now, in neither group before |
| `now sure`, `now possible` | joins that changed group |
| `gone` | sure before, in neither group now |
| `possible joins` | before → now (`–` for a record with one group) |

With `<bundle name>.truth.json` next to the bundle, a second table gives recall, precision and F1 of
the sure joins, before → now, per cut and for all cuts (`score_joins`, as `pandorica score`), and
`possible right`, how many of the possible joins are right. "Before" is the bundle's own record, or
with `--against` that of an earlier bench on this machine (its folder or `bench.json`), so a
difference the machine makes is not blamed on the code. A bundle that needs data it does not hold is
one line, `needs data the bundle does not hold: …`, and the bench goes on. Everything, each replay's
record included, goes to `OUT/bench.json`; `--json` prints it.

```bash
pandorica bench ~/cases               # writes ~/cases/bench_<version>_<date>_<time>/
pandorica bench ~/cases --against ~/cases/bench_<earlier version>_<date>_<time>
```

**The stitched-box builder** (`share/stitched.py`): `StitchedView(geometry, source).render(lo, hi,
lenient=False)` gives any box of the stitched volume from full-resolution section boxes (a bundle's
`full` arrays, `bundle_source`, or real volumes, `volume_source`) through the export's own per-slice
step (`_warp_window`, shared with `_warp_volume_zblend`). A box around an end takes under a second;
on very large sections the first box in a section takes a few seconds and the next ones near it
under 1 s, because the builder keeps the inverse warp of every slice it works out, up to
`FIELD_CACHE_BYTES` (256 MiB) a section, and always every `KEEP_EVERY`-th (16th). It is exact on the
machine and linear-algebra library that made the bundle: against a volume written on the processor
(`--no-use-gpu`) 0 of 8.76 million voxels differ (macOS, Accelerate); against one written on the
graphics processor, voxels differ by at most one grey level (the card truncates where the processor
rounds). With OpenBLAS the tests check at most one grey level in at most 0.1 % of voxels. Strict, a
voxel the source lacks raises `MissingBundleData`; `lenient=True` fills it with 0 and returns a
coverage mask.

## Module map

```
cli              headless run_stitch orchestration + reporting
dataset          dataset discovery / loading (Dataset, load_dataset)
cuts             each cut placed and joined, and the sections' poses: stitch_sections, Stitch,
                 CutResult, Join, PossibleJoin, the numbers of the possible joins
matching/        boundary ends (mt_endpoints, FaceEnds), where a section lies on the one below
                 (placement), which microtubules continue, the seam law and the field (joins)
chain            the pieces of a microtubule as one filament, their direction, the joint angles
possible         the possible joins in the stitched graph: labelled segments of their own
stitch           stitched-output export (export_stitched), stitch_record.json
score            score a stitch record against a curated ground truth (pandorica score)
image_pose       image-only poses
contour_rotation image-only rotation cross-check (nuclear contour + organelle constellation)
image_warp       the faces (read_faces) and the image fill of the regions without microtubules
contrast         a section stored with inverted contrast, found and read mirrored
geometry         end spacing ρ, face-slab and pose helpers (centroid pose, pose -> pixel)
match            image block-matching metrics (multiprocessing-safe)
accel            GPU/CPU device selection, memory-capped warp
refine/          track clean-up (--refine-tracks): thresholds (settings), shared track geometry and
                 the overlap rule (geometry), jerk smoothing (smooth), section graphs before the
                 joins (start), stitched graph after them (end), the image check of the joins
                 across a missing section (density)
report/          the run report: log written as the run goes (journal), resource sampling
                 (resources), seam pictures and counts (seams), page data (view), page (render,
                 template.html)
transform/       pose algebra (solver, Pose), the image fill's guarded TPS warp (warp), its
                 diagnostics, slice applier, least-squares fits of point pairs (pair_fits)
parallel         the process pool over the cuts

pandorica.io (file formats, shared with other tools):
amira            Amira volumes (every image type), spatial graphs and their label groups,
                 SerialSectionStack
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
replay           BundleVolume, BundleCrops, replay and the comparison of joins, poses and files
                 (pandorica replay)
stitched         the stitched-box builder (StitchedView)
bench            pandorica bench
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
| Deformation | rigid Moving Least Squares — can fold/swirl ("whirlpools") | a smooth field of the sure joins, with the seam step taken out and the smoothing that predicts left-out joins best; for image matches a TPS guarded by `det J ≥ ε ∧ \|curl\| ≤ Ω` |
| Thresholds | hard-coded pixel constants | sampling lengths in **ρ** (median end spacing) → voxel-size portable; microtubule geometry in physical Å |
| Which ends join | operator decides | per-cut mixture model (one microtubule vs two); sure joins drawn, possible ones labelled with a level and a reason; ends may stay unmatched |
| Bad correspondences | clustered/duplicate matches triggered whirlpools | only sure joins shape the warp; doubtful ones never do |
| Section poses | greedy chaining → exponential scale drift | chained from the first section, each with its own x/y stretch; with no shared landmark the chain is the global optimum |
| Rotation | local seed; large/ambiguous rotations missed | every rotation tried, from the ends and from the images |
| Ambiguous placement | resolved implicitly / can mis-stitch | "not placed" below a limit set on faces that cannot match |
| Trust | operator review | per cut: placed or not, sure and possible joins, and a report page that says what to check |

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

The dominant serial-section tomogram joining workflow today. Image-only: `xfalign` for
cross-correlation coarse alignment, `midas` for manual GUI fix-up, `tomojoin` for rigid join with
optional linear stretch. `pandorica.stitch` adds an MT-graph prior (biology-aware, not only
image-driven), a smooth local warp (rather than rigid + linear stretch), and says per cut whether
the placement can be trusted, instead of relying on operator review in `midas`.

### Contemporary Python sibling — msemalign

Watkins, Jelli & Briggman, *"msemalign: a pipeline for serial section
multibeam scanning electron microscopy volume alignment,"* *Frontiers in
Neuroscience* (2023),
[doi:10.3389/fnins.2023.1281098](https://doi.org/10.3389/fnins.2023.1281098)
— [`mpinb/msemalign`](https://github.com/mpinb/msemalign). License: GPL-3.0.

The most prominent contemporary Python serial-section aligner. Image-only, petabyte-scale mSEM —
different EM modality and scale from `pandorica.stitch`'s tomograms. Shares the "register then
refine" structure; does not address sections of unknown rotation, which motivate
`pandorica.stitch`'s "not placed", since those don't arise in mSEM imaging the same way.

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

- **Coherent Point Drift** — Myronenko & Song, 2010. The improvement in the placement step
  (`placement._pull`) is a simpler relative: there too all pairs pull at once, each with a weight
  that falls off with its distance.
- **Thin-plate splines** — Bookstein, 1989. The basis of the image fill's warp.
- **scipy primitives** — `optimize.linear_sum_assignment` (the one-to-one joins), `ndimage`
  (resampling).

## Future work

- [ ] **Cuts that are not placed** — an operator-assisted path, so that a cut for which ends and
  images say too little can be placed by hand and joined from there.
- [ ] **Traces beyond the volume's box** — keep them for the joins instead of cutting them on
  loading. This needs another way to find the face and to stack the sections.
- [ ] **A gap between stacked sections** — the missing height is known per cut; empty slices would
  show microtubules without a step, but change the volume's size.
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
