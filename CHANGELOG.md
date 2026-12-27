# Changelog

All notable changes to pandorica, newest first. Click a version to open it. Versions follow
[Semantic Versioning](https://semver.org/).

📊 measured result · ✨ new · 🔧 changed · 🐛 fixed · 🗑️ removed · ⏳ deprecated · ⚠️ known issue · 📝 docs

<!-- Unreleased changes go in a block like the ones below, with the summary <b>Unreleased</b>,
     above the newest release. At release, rename it to <b>X.Y.Z (YYYY-MM-DD)</b>: CI publishes a
     version only if its block is here, and uses the block as the GitHub release notes. -->

<details open>
    <summary><b>1.20.1 (2026-12-27)</b></summary>

The same program as 1.20.0: only documents, comments and tests changed, so every stitch stays the
same.

* **📝 Docs:**
  * *🔧 Changed*: the README, `HOW_IT_WORKS.md`, the stitcher README, the workflow page and the stitch
    map explain more simply how a cut is placed, how a pair of ends becomes a sure or a possible join,
    and how the joins bend a section. The worked examples come from artificial cuts.
  * *🔧 Changed*: results on real data are given as shares and scores, without details of the data.
    This also holds for this changelog, the experiment records and the design notes; their outcomes
    and decisions are unchanged.
* **📦 General:**
  * *🗑️ Removed*: two old notebooks, the step-by-step build plans and an unused logo; the developer
    tools no longer include jupyter and notebook. The repository is 8 MB smaller.
  * *🔧 Changed*: the tests use made-up file and section names.

</details>

<details>
    <summary><b>1.20.0 (2026-12-26)</b></summary>

The step that joins microtubules is rewritten. Joins that are nearly certain come first: they alone
bend the sections. Every other join is labelled as possible and changes nothing. Most of the old
guards made up for one overlooked fact: at a cut some height is missing, so the two ends of a
leaning microtubule lie apart along it. 1.19.0 took that for a shift and warped the section to close
it. The missing height is now worked out for every cut (EXP-026).

📊 Against 1.19.0, on the test stacks and the shared cases: 98% of the real cuts are placed. On the
checked stack where many microtubules cross, the sure joins reach recall 0.94 and precision 0.92,
none with a wrong partner (1.19.0 drew 98% of the right joins, also none wrong); with the possible
joins recall is 0.98 and a wrong partner is under 1%. On the checked stack where few cross, the sure
joins reach recall 0.79, none wrong (1.19.0: 94% and one wrong); with the possible joins recall is
0.92 and 2% are wrong. The faces of the sections agree about 5% better on average: better at 57% of
the cuts, and worse at 18%. Without images 90% of the cuts are placed (1.19.0: 81%), and nine in ten
of them lie close to the run with images, where 1.19.0 was often far off. A run takes about half the
time.

* **🧵 Stitcher:**
  * *✨ New*: **two groups of joins**. *Sure* joins (odds of 20 to 1 or better against any other
    partner and against two separate microtubules) are drawn as one microtubule. *Possible* joins
    get a level (3 best, 1 weakest) and a reason. In the Amira graph each is a short segment of its
    own between the two ends, in the label group `Joins` by its level, so they can be coloured,
    hidden or deleted together; the microtubules stay as they are. A program that counts segments
    must leave out those with a number in `PossibleJoin`; pandorica does so when it reads a
    stitched graph as input.
  * *✨ New*: **one placement for every stack with microtubules**, from two witnesses: the ends at
    the two faces and, where every section has a volume, the pictures of the faces. It can say **not
    placed**. Such a section keeps its best guess of rotation and shift, gets no joins, no warp and
    no fill, and stands in red in the terminal and at the top of the report. Look at it yourself.
    None of the pairs of faces that do not belong together was placed.
  * *🔧 Changed*: **the warp of the microtubules only bends**: its plain rotation, shift and stretch
    go into the section's pose. It comes from the sure joins, needs at least 8 of them and levels
    off outside them. No real cut has a fold.
  * *🔧 Changed*: **the clean-up after the joins respects possible joins**: an end with one is not
    joined to anything else, a short piece with one is not removed as junk, and joins across a
    missing section are made only between two cuts with at least 8 sure joins.
  * *🔧 Changed*: joint angles (`MaxJointAngleDeg` and the others) are measured in space between the
    directions before and after the cut. Before, the step at the cut itself was counted as a kink.
  * *🗑️ Removed*: the image pose, rotation search, rescue, refit and stretch check for stacks with
    microtubules, the crossing guard, the microtubule warp's fold guard, softening and image check,
    the share of matched ends and its 30% and 10% limits.
  * *⚠️ Known issues*: fewer right joins are drawn than in 1.19.0, because those that are not nearly
    certain are now labelled instead. Sure does not mean never wrong: of the joins of the shared
    cases judged by eye, most of the right ones and all the wrong ones found are sure. Without
    images a cut needs about 12 clear joins to be placed. A microtubule traced twice has two equal
    partners, so its joins are only possible; the clean-up before the joins removes such copies (on
    by default).
* **💻 Command line:**
  * *🗑️ Removed*: `--warp-tangent-weight`, `--cut-vertical-jog-rho` and `--cpd-coarse`: they steered
    steps that are gone. A command that still has one stops and says so.
  * *🗑️ Removed*: `pandorica truth`. It only read marks made in a separate viewer that was never
    published. `pandorica bench` still scores a bundle against a truth file beside it.
  * *🔧 Changed*: the run shows for every cut how many joins are sure and possible instead of a
    percentage: ✓ joined, ! few sure joins, ✗ not placed. `pandorica score` counts the two groups
    apart.
* **📦 General:**
  * *🔧 Changed* (record): `stitch_record.json` gains `placed`, `possible` and `seam` for every cut
    and loses `join_fit`, `guard`, `weak`, `warp` and `warp_softened`.
  * *🔧 Changed* (Python): `stitch_sections` now lives in `pandorica.stitch.cuts` and returns the
    poses and one `CutResult` for every cut; `export_stitched` takes them as `cuts`.
    `pandorica.stitch.pipeline`, `pandorica.stitch.coarse` and `matching.matcher` are gone.
  * *✨ New* (Python): **labels for any Amira graph**, with names and colours: on nodes, on
    segments, on points or on entire segments (`SpatialGraph.with_labels`). The labels a graph was
    read with are kept when it is written; before, their names and colours were lost.
  * *🔧 Changed* (sharing): the full-resolution boxes of a case bundle never hold more than half of
    your volume, as the terms say. Older bundles still replay; the replay says which joins are now
    sure, possible, gone or new.

</details>

<details>
    <summary><b>1.19.0 (2026-12-24)</b></summary>

Faults found while researching a possible 2.0.0, each fixed and measured on its own on the test
stacks and the shared cases (EXP-025). A second stack whose joins were checked is now used, so the
joins are measured on more than one stack. Some joins of the shared cases were judged by eye.

📊 Against 1.18.1: a few more cuts of the shared cases are connected, and no cut is lost. The two
sections' faces agree better at those of them that gained a fill or a placement and worse at one
cut. On the second checked stack 94% of the joins are found (91% before), and one is wrong, as
before. The first checked stack (F1 0.942) and the other test stacks are byte-identical.

* **🧵 Stitcher:**
  * *🐛 Fixed*: **a wrong stretch is found and dropped**: the stretch check compared the stretched
    pose with the same pose turned in place, but a wrong stretch also turns and moves it, so
    both joined few ends and the check never acted. It now compares with the image step's own
    rotation and shift, as they were before the stretch, and runs before the rescue. `on_interface`
    hands that pose on (`plain`), and `stitch_sections` takes it (`plain_rels`); without it the
    check works as before.
  * *✨ New*: **a corrected placement is fitted again on its own joins** while more ends join, at
    most 5 times: a pose the rescue or the stretch check changed, or one still under 30%. A wrong
    placement gains nothing (wrong placements were tried). The log has a "Placement refit" block,
    and the cut's line says so.
  * *✨ New*: **a cut with few joins is connected by its surest ones**: under 30% of the ends joined
    a cut was left out, though no wrong placement tried joined a tenth of its ends with 12 joins.
    From 10% on, with at least 12 joins and a third of them at odds of 9 to 1 or better, it is now
    connected by those joins only and marked "few ends joined" in the terminal, the log, the report
    and the record (`weak`). Check these cuts: judged by eye, about 90% of such joins are right,
    against an estimated 97% elsewhere. No join across a missing section is made beside such a cut.
  * *🐛 Fixed*: **without images, a right rotation is no longer turned by half a turn**: the step
    that keeps rotations consistent along the stack turned an unsure one when the opposite fitted
    the trend better, and with no sure cut the trend was 0°. It now only confirms. At every cut with
    a known rotation it is now right (about four in five before).
  * *🐛 Fixed*: **two microtubule ends are one only within 250 Å**, a microtubule's width: the
    distance was a tenth of the ends' spacing, several hundred Å on sparse faces, and hid real ends.
    On the second checked stack: a few more right joins, no new wrong one. On some sparse cuts of
    the shared cases it adds some joins and takes some away; judged by eye, a little over half of
    the added joins are right, and half of those taken away.
  * *⚠️ Known issues*: on evenly spread microtubules that all stand upright, about half of the ends
    join whatever the placement, so the share of joined ends says little there.
* **📦 General:**
  * *🔧 Changed* (Python): `gate_coarse_scale` and `stitch_sections` take `plain_rels`;
    `assess_interface` takes the cut's `joins`; `SerialStitchResult` gains `refits` and
    `InterfaceQC` gains `weak`.
  * *📝 Corrected after the release*: these notes first gave 92% of the joins found and 5% wrong ones
    on the second checked stack. Judged again on pictures from the raw sections, most of the
    supposed wrong ones are right (EXP-025). The stitcher is unchanged.

</details>

<details>
    <summary><b>1.18.1 (2026-12-23)</b></summary>

1.18.0 was not released: its changes are part of 1.18.1, with a clean-up of the tests and of the
package code that only the tests used (no change to what a run does: the full check of the test
stacks and the shared cases came out byte-identical).

The five items 1.17.0 left open, each studied on single cuts and each change measured on its own on
the full tier: the test stacks and the shared cases (EXP-023, EXP-024).

📊 Against 1.17.0: the two sections' faces agree better at about 5% of the seams and worse at 3% (a
seam counts when it moves by more than 0.005). The three losses: one where holding three joined
pairs moved the fill to a smoother rung; one where a fill that only just passed its check is no
longer kept; one small. Measured one after the other, the region step and the vote centre made a few
seams better and one worse, and the pins one better and a few worse; the pins' third loss undoes a
small gain of the first step and ends within 0.005 of 1.17.0. On the shared cases no kept fill now
pulls a joined pair apart further than right joins are (before: far further). The joins are the same
but one. Curated stack: F1 0.942, unchanged, its graph byte-identical; the other test stacks move by
a tiny amount in a seam's median tip gap.

* **🧵 Stitcher:**
  * *✨ New*: **a kept image fill is held at zero where it does harm**: a fill that helps the face as
    a whole can spoil one part of it, around a false match whose neighbours disagree among
    themselves. Groups of neighbouring matches whose areas agree worse with the kept fill, where the
    held-out half-fits also lose by more than 1.645 times the noise of that loss, become pins and
    the fill is refitted once (kept as it was if the guard refuses the refit). No new fixed number;
    it acted at half of the kept fills of the shared cases (around a handful of matches each) and a
    sixth of those of the test stacks; finding the regions adds little time per fill, plus the
    refit. The record's `image_fill_check` gains `pinned`, and the log says around how many matches
    the fill was held at zero.
  * *🐛 Fixed*: **the shift vote's shift sits on its votes**: it was the centre of the highest summed
    bin, and when the votes fall in one bin the nine sums around it tie, so the first in row order
    won: on synthetic faces up to 140 Å to one side. It is now the vote-weighted centre of the 3 × 3
    bins around the peak; the rule that a voted shift lies more than 100 Å from zero now measures a
    true distance. On the shared cases it moves the adopted shifts by a small amount and keeps their
    joins but one; the fill of one cut, which had only just passed, is no longer kept. Kept at the
    maintainer's decision.
  * *🐛 Fixed*: **a kept fill no longer pulls a joined pair far apart**: both ends of every chained
    join are pins, but they were met exactly only on the guard's first rung, and a fill that needed
    smoothing pulled joined pairs far apart on the shared cases. A pair pulled apart further than
    right joins lie in 19 of 20 cases (3.73 times the cut's fitted offset spread) is now held
    exactly on every rung, and the fill is refitted until none is left; the held-out check holds the
    same pairs. On the shared cases it held a few pairs at some cuts. Where it held pairs, the
    largest pull left is much smaller than before; at a cut where no pair was beyond that cut's
    limit, the largest pull stays under it; the faces agree worse at 3% of the seams and better at
    1%, where a fill that did not pass its check now does (holding every pin exactly made 7% of the
    seams worse, EXP-023). The record's `image_fill_check` gains `held` and `pull_left`;
    `image_residual_warps` takes each cut's join fit (`join_fit`; an offset spread that is not a
    positive number is refused). The log warns where the guard refused to hold a pair, so it stays
    beyond (on none of the data here). Kept at the maintainer's decision.
  * *🐛 Fixed*: a fill's near points are merged by distance: rounding to a 1 Å grid kept two
    points 0.02 Å apart on either side of a grid line, which can make the first rung fail.
  * *📝 Docs*: the shift vote's gate: its docstring gives the measured share of mismatched faces
    that pass it (55 to 61%) and what decides after it.
  * *⚠️ Known issues*: where a cut's images carry no information (seen at a few cuts), the contrast
    check's image confirmation can go either way; it runs only for a section whose faces lean bright
    among dark ones, which no stack here has.
  * *📊 Studied, not changed*: the fill's smoothing chosen by its held-out gain (differences under
    the noise), an image check on a pose the shift vote moved (it would refuse none of the adopted
    ones), a stricter vote gate, a margin for the contrast flip (EXP-023).
* **📦 General:**
  * *🗑️ Removed* (Python; nothing in pandorica, its commands or its scripts called them):
    * `Section.load_volume`: `np.asarray(section.open_volume(d))` reads a section whole.
    * `pandorica.io.amira.read_amira_volume`: `np.asarray(LazyAmiraVolume(path))` gives the same
      array, and the lazy volume's `pixel_size`, `physical_size` and `origin` the same header
      values.
    * `write_amira_volume_streamed`, `write_mrc_volume_streamed` and `copy_slab_files`: write
      with `AmiraVolumeWriter` or `MrcVolumeWriter`, the export's writers, which give the same
      bytes.
    * `refine.end.refine_merged`: `prepare_merged(...).finish(density)` runs the same steps, as
      the command line does.
    * `applier.warp_volume_slicewise(output=)`; its result is `float32` unless `dtype` says
      otherwise (was `uint8`).
    * `qc.tangent_discontinuity_deg`, `InterfaceQC.tangent_discontinuity_deg`, the two
      direction arguments of `qc.assess_interface` and the `tangent_deg` key of
      `stitch.interface_rows`: advisory since 1.8.0, in no log and no file.
  * *🔧 Changed* (Python): parameters that moved up a place when one before them was removed
    are now passed by name only, so an older call fails with an error instead of setting the
    wrong one: `assess_interface(..., *, min_match_fraction, max_shift_incoherence_rho)`,
    `InterfaceQC(..., *, reasons)` and `warp_volume_slicewise(..., out_hw, *, order, dtype,
    cval)`.
    * `diagnostics.okubo_weiss` and `FieldCertificate.ow_min`: computed for every warp
      certificate and read by nothing.
  * *🔧 Changed*: **the tests take about a quarter less time, and on GitHub they run on every
    core** (`pytest -n auto --dist loadfile --no-loadscope-reorder`; `pytest-xdist` joins the
    dev dependencies). 1,592 tests → 1,489: tests that repeated another's check, the tests of
    the test harness, and the tests of the removed code went; slow tests share their runs or
    run on smaller inputs where that reaches the same code. Each removed or merged test was
    mapped to the test that now covers it, each made smaller or merged was checked to fail with
    its bug put back where one can be, and the tests run the same package lines as before, but
    those of the removed code. Python 3.14 on a Mac: 284 s → 216 s in one process, 72 s on four
    workers.
  * *🐛 Fixed*: a half-precision volume no longer prints numpy's "overflow encountered in cast"
    warning when its contrast mirror is chosen; the mirrors too large for the type were already
    refused, and still are.
  * *🐛 Fixed* (tests): two tests that were to show that no volume is ever read whole guarded a
    method nothing calls, so they could not fail; they now fail on any read of all of a
    volume's slices at once. The resource monitor's tests assumed the process got most of a core,
    which a machine busy with other tests does not give; they now compare the monitor with the
    processor time the process really got.

</details>

<details>
    <summary><b>1.17.0 (2026-12-22)</b></summary>

1.16.0 was not released: its changes, the fixes from the cases that users shared with `--share`, are
part of 1.17.0. Each change was measured on its own (a quick or a full check) and the kept state on
the full tier, the test stacks and the shared cases (EXP-022).

📊 Against 1.15.0: the two sections' faces agree better at 88% of the seams of the test stacks and
the shared cases, and worse at 5%. Curated stack: F1 0.940 → 0.942. On 30 altered copies of a demo
specimen with known poses and joins, the inputs that stopped 1.15.0 or stitched wrongly (sections of
other sizes or pixel sizes, NaN values, Amira origins, voxels taller than wide, inverted contrast)
now stitch right, apart from a small section followed by a much larger one, whose cut stays "not
joined".

* **🧵 Stitcher:**
  * *✨ New*: **pose rescue with a shift vote**: a cut whose decided joins are too few also gets
    candidates shifted by a vote of all end-to-end offsets; a candidate is adopted only with a
    clear margin of decided joins.
  * *✨ New*: **a refused microtubule warp is softened where it folds or twists**: the joins
    there are followed less, step by step, instead of the whole warp being dropped.
  * *✨ New*: **one pixel size for the stack**: the pixel size most volumes share (a tie: the
    finest). A volume of another pixel size, or with voxels that are not cubes (Z spacing unlike X
    and Y), is read resampled to cubes of it, with a note in the log; two sizes count as the same
    when they put the volume's far edge less than half a voxel apart. Voxels that are not cubes also
    get a warning with the section's thickness both ways beside its graph's and what to do
    (`--force-pixel-size`), since a wrong Z spacing in a header stretches the section. An MRC axis
    the header leaves uncalibrated is taken as X, with a note. Graphs are in Å and stay as they are.
    Before, the first section's pixel size was used for all. On the altered demo copies (output
    against the truth, correlation): a 30 Å middle section in a 25 Å stack 0.00 → 0.98; a 25.5 Å one
    0.09 → 0.97, pose error 174 → 11 Å; a 2× binned one −0.01 → 0.99; an Amira volume with Z
    stretched by 1.3: 149 microtubules no longer cut at its top. Stacks that already had one pixel
    size and cubic voxels: unchanged.
  * *✨ New*: **a section stored with inverted contrast is found and read flipped**: the grey values
    of a face have a long tail on the dense side, dark where dense matter is dark. A survey of the
    test stacks and shared cases found a dark tail on 96% of the faces, the rest too uniform to
    measure, and none leaning bright. A section whose faces lean the other way than most sections'
    is flipped only when the images then agree better at its cuts, with a warning. A value v is read
    as c − v, which undoes an inversion made the same way exactly (no value clipped, padding 0
    again): c is one of the constants files are inverted with (0, 255, 4095, 65535 and the other
    bit-depth maxima, at least the largest value on the section's faces), the one that brings the
    section nearest the other sections' grey level. `stitch_record.json` names the flipped sections,
    with c, and the resampled ones; a shared case keeps a flipped section's planes as the file holds
    them and its stitched-volume parts as the stitch read them. On the demo copy with an inverted
    middle section the first cut was 176° off yet marked joined (0 of 149 joins right); now 149 of
    149, and the output matches the normal copy's (0.98). No microtubule profile is used.
  * *🔧 Changed*: **microtubule points outside their own volume are removed on loading**: the
    tomogram has no data there, so they are tracing artifacts. Each microtubule ends where it
    crosses the volume's face (half a voxel past the outermost voxel centres). One that leaves
    and comes back is joined back along the face if the returning part is longer than 95% of the
    stack's overshoots (the 95th percentile of their lengths); otherwise only its longest part
    is kept. Counts per section in the log, the record (`outside_volume`, with `voxels_beyond`,
    how far the farthest point lay past a face in voxels of that axis) and the report.
  * *🔧 Changed*: **the final warp is fitted at the faces**: each joined tip is moved to its face
    along its own slant (a share fitted per cut). Its smoothing is chosen by how well it predicts
    held-out joins, with no cap at 500 (on the curated stack some seams agree better). A warp that
    makes the faces agree worse than the pose alone, by more than the cut's own noise, is refused.
  * *🔧 Changed*: **image fill**: disagreeing block matches are dropped before the fit; both ends
    of every chained join are pinned; a fill is kept only when it improves the half of the face
    it was not fitted on by more than fills with scrambled directions reach at the same cut.
  * *🔧 Changed*: **the jog limit of near-vertical joins comes from each cut**: such a join is cut
    from chaining when its sideways jog is more than about 11 times the offset spread the join
    decision fitted on that cut, at the pair's depth (a 1-in-1,000 chance), and never below the old
    fixed 2 spacings. So the rule can only allow longer jogs than before; no join changed on the
    test stacks. `cut_vertical_jog_rho` now defaults to `None` (this rule); a number fixes the
    limit, `0` turns it off. Stacks without volumes use it too. The record's join fit adds
    `offset_sd` and `offset_growth`.
  * *🔧 Changed*: **the join decision's neighbourhood is chosen at each cut** (how far other joins'
    shared shift reaches, and how strongly it is shrunk): the one that best predicts each
    candidate's offset from the others' (leave one out), not a fixed 2,000 Å and 2. Over the test
    stacks and the shared cases together, 16% of the seams agree better and 13% worse (mean
    +0.0009); the curated stack keeps 99.8% of its correct joins.
  * *🔧 Changed*: **pose rescue**: a stretched fit is tried only where a stretch predicts held-out
    joins better than rotation and shift alone, not where the two stretch factors differ by a fixed
    share (unchanged on the test stacks and shared cases). A cut where too few image patches agreed
    for the image step to trust its pose is always tried, whatever its match: on the demo specimen a
    rotation 78° off still decided half its ends as joins (1 of 149 right). No real cut is one (the
    limit is 12%).
  * *🐛 Bugfixes*: the image checks undo a warp exactly, as the export does (they used a first
    approximation, off by up to 36 px on strongly warped faces); the band-pass filter no longer
    carries the jump to padding into the data; a check with no finite score keeps the warp.
  * *🐛 Bugfixes*: the image matcher's texture test is relative to each face's own pixel noise,
    not 5 raw grey values, so 16-bit and floating-point faces are matched as 8-bit ones are (a
    face scaled to 0–1 got no match at all). Unchanged on 8-bit data.
  * *🐛 Bugfixes*: **inputs unlike the test stacks**, found on the 30 altered demo copies. Sections
    of different sizes no longer stop the run with "operands could not be broadcast together"
    (reported on 1.15.0), and a section much smaller than the one before it (binned or cropped) no
    longer stops it with an OpenCV error. The stitched volume holds every section whole: its size
    came from the first section's, so a larger later section was cut at the edge (nothing lost). NaN
    or infinite values in a floating-point volume are read as no data, as zero lost). NaN or
    infinite values in a floating-point volume are read as no data, as zero padding is: one NaN
    pixel left a face with no match, and the cut was placed 78° off yet marked joined. An Amira
    graph is moved by minus its volume's x, y origin on loading (the BoundingBox corner, away from 0
    when the volume was cropped in Amira), with a note: 1.15.0 joined no cut of a section with its
    own origin. A graph drawn from the volume's first voxel instead (made for a copy without the
    origin) is read as drawn, and a section that loses more than half its microtubules as outside
    its volume gets a warning. A point without a position (NaN) is dropped on its own, not with its
    microtubule. A graph that fits its MRC only with cubes of the x spacing stops the run naming
    `--force-pixel-size`, and the warning about voxels that are not cubes names the axis that
    differs. A half-precision volume is flipped only with a constant it holds exactly (0 to 1023).
  * *🗑️ Removed*: the `allow_scale` and `lambda_scale` settings of `run_stitch` and their flags
    `--allow-scale/--no-allow-scale` and `--lambda-scale` (a scale per section in the pose
    solve, off by default and never used): drop them from scripts, as `pandorica stitch` now
    stops on them. The poses of a stack without volumes are rigid (no scale per section); with
    volumes the image's x/y stretch is kept as before. A bundle that names the two settings
    still replays: the replay drops a setting it does not know, with a note. Also rules behind
    switches nothing turned on: smoothing whole chains at the end (`SMOOTH_AT_START = False`),
    the fixed join neighbourhood (`decide_joins(neighbour_width_A=...)`), the fixed stretch gate
    of the rescue, and the least-squares pose solve of stacks without volumes (it returned the
    chained poses unchanged); and code nothing used: the scale option of the rotation search,
    four helpers and six unused return values. `--use-gpu` is a plain on/off flag, on by default
    (`--use-gpu` and no flag already did the same); a bundle from an older version that records
    `use_gpu = None` replays with it on, with a note.
  * *⚠️ Known issues*: removing the points outside the volume raises the tip gap at the seams by
    about 14% on some stacks (that change alone), and on the curated stack loses about 0.5% of its
    true joins while dropping a few predictions. Not yet explained. A joined pair lying near the
    face (rising less than 1 in 4) is moved to its face along a slope capped at 4:1, in a direction
    its tiny z part sets, and weighs more than a slanted pair in the fit of the share; two fixes,
    measured alone, came out mixed and were dropped (EXP-022).
  * *📝 Docs*: the READMEs, the plain-language tour, the workflow page, the stitch map and the
    development life cycle describe 1.17.0; the measurements are in EXP-022.

</details>

<details>
    <summary><b>1.15.0 (2026-12-14)</b></summary>

1.14.0 and 1.14.1 were not released: their changes are part of 1.15.0.

📊 Sharing a case (EXP-021): on the test stacks the volume, the graphs and the record are the same,
byte for byte, with and without `--share`, and every bundle replays to the same graphs and record. A
bundle has a budget of 8 GB; on a large stack that reaches it, boxes are left out, each named. A
shared run took 14% to 27% longer. The stitched-box builder matches a volume warped on the processor
bit for bit, and one warped on the graphics processor to one grey level.

* **🗂️ Sharing a case:**
  * *✨ New*: **`pandorica stitch --share`** shows the data-sharing terms (version 1) and asks for
    `y`/`yes` or `n`/`no`, only in a terminal with the run in the foreground. With yes the run
    also writes `pandorica_case_<YYYY-MM-DD_HHMMSS>.zip` in the output folder: the microtubule
    graphs and the file headers; a copy of every section at a quarter of its resolution, and the
    image slices the stitch read; full-resolution boxes around microtubule ends near each cut (on
    a dense stack, up to about half of the volume); the run's log, record and report. Then it
    opens the upload form (a Google Form; attaching the bundle needs a Google account) in the
    browser, or prints its address. pandorica sends nothing itself.
    Without `--share`, or with a no, nothing changes.
  * *✨ New*: a failed run keeps its bundle (`"status": "failed"`); a run stopped with SIGTERM
    leaves none. Sharing never fails a run: an error in it leaves one warning and the run as
    without it. The home folder is written as `~`. Over the 8 GB budget, boxes are left out in a
    fixed order, each named in the log and the manifest.
  * *✨ New*: **`pandorica replay BUNDLE OUTPUT`** reruns the case from the bundle, without the
    volumes, and checks the graphs and the record byte for byte (`replay_check.txt`, with the
    joins added and removed per cut). It refuses an output folder that holds a run's results.
  * *✨ New*: **`pandorica bench FOLDER`** replays every bundle in a folder with the current code:
    the joins per cut before → now, and recall, precision and F1 when `<bundle>.truth.json` lies
    beside the bundle; `--against` an earlier bench; `bench.json`.
  * *✨ New*: **`pandorica truth MARKS BUNDLE`** turns the seam inspector's marks on a bundle into
    a truth file in the `pandorica score` format, naming each end as the run record names it.
  * *✨ New*: a stitched-box builder (`pandorica.share.stitched`) renders any box of the stitched
    volume from a bundle; the seam inspector (napari_general, a separate tool) opens a bundle
    with it.
  * *🔧 Changed*: every log's settings name `share` (`no`, or the terms version and when they
    were agreed), and its Environment block names the processor and the linear-algebra library.
  * *⚠️ Known issues*: the builder is exact only on the machine and linear-algebra library that made the bundle (measured on macOS with
    Accelerate; elsewhere a rare voxel may differ by one grey level), and differs by one grey
    level from a volume warped on the graphics processor. A bundle made with `--downscale` above
    1 holds no full-resolution boxes. On a large stack the first inspector crop in a section
    takes a few seconds.

📊 Run report (EXP-020): on the test stacks every output is the same, byte for byte, as without the
report (volume, graph, removed graph; the record gains only `image_fill`). It adds no measurable
time to a run (the seam pictures and page builds take a thread of its own): runs with and without it
on the same drive differ by no more than runs do from one another. A run stopped with SIGTERM ends
within seconds, exit 143.

📊 Density in the clean-up (EXP-018): with a section hidden, a join lies about 2.4 times closer to
the traced microtubule (median, over the test stacks). Joins between sections and the curated score
unchanged; of the joins across a missing section three quarters are drawn and a quarter flagged
(among them the one judged wrong by hand); short chains handled right 59% → 76%. The step takes
under a second and reads nothing back from the disk (EXP-019; it took far longer while it read the
volume back), so a run takes about as long as with 1.13.0 (within 6%).

* **⌨️ CLI:**
  * *✨ New*: **a report page, `stitch_report.html`**, in the output folder, rebuilt as each step
    starts and ends, so it can be opened while the run goes and names the step running. It opens
    with what to check (cuts not joined, image rotations flagged for review, joins across a missing
    section left straight, warnings) and what the run checked itself, beside a bar per section of
    its microtubules: joined to a neighbouring section, joined across a skipped section, not joined,
    removed by the clean-up. Then the cuts; the seams (the top of one section and the bottom of the
    next, from the stitched volume, with the joined ends, free ends and the warp marked, and a
    histogram of the distance between joined ends); the stitched graph and both clean-ups; the files
    written; the time of each step; the resources used; and the settings, environment, poses and
    full log. One file, no network, light and dark.
  * *✨ New*: **the resources a run used**: memory at most (all pandorica processes together),
    processor time and cores busy, graphics memory, bytes read and written, free space on the
    output drive; a chart over the run and a table per step. The disk counts are the operating
    system's own for the run's processes (`proc_pid_rusage` on macOS, psutil elsewhere), so they
    need no administrator rights and include what the worker processes read.
  * *🔧 Changed*: **`stitch_log.txt` is written as the run goes**, each line starting with the
    time since the start (`[0:01:23.4]`). It lists every setting under its argument's full name
    (the shortened names such as `warp_tan_weight` are gone), an `Environment` block (command,
    versions, machine, device, thread settings), the pairs joined at each cut, the export's own
    lines and a `Resources` block. Warnings start with `!` and also show in the terminal's yellow
    panel and on the page. A rerun into the same folder keeps the earlier log and page as
    `*.previous.*` until it finishes.
  * *✨ New*: **a run that fails or is stopped still leaves its log and page**: an error, Ctrl-C
    or SIGTERM (a cluster's time limit). The log ends with `--- Stopped ---`, the step, the error
    and the traceback; the page says it did not finish. On SIGTERM the worker processes are
    stopped too and the command exits with 143. The error is raised again, as before.
  * *🔧 Changed*: **the terminal is easier to read on a first run.** Each cut's line starts with a
    mark: ✓ joined, ! joined with something worth knowing (the microtubules' rotation used, the warp
    left out, joins refused by the crossing guard), ✗ not joined; its matched % is green from 50 %,
    yellow from 30 % and red under 30 % (the join gate). A rotation the image step was unsure of is
    marked !; agree is shown dim, as it says nothing of right or wrong by itself (right rotations
    also had low values). A dim line under each heading says what its numbers mean. At the end a
    **Result** panel repeats the page's verdict: what to check, what the run checked itself, and
    where the page is (`run_stitch` returns it as `verdict`). Without ✓ and ✗ in the console's
    encoding the marks are `ok` and `x`. The log does not change.
  * *🔧 Changed*: the done panel names the report page. `run_stitch` returns it as `page`;
    `written["report"]`, the log's text, now has the time at the start of each line
    (`pandorica.stitch.report.journal.strip_time` removes it).
* **🧵 Stitcher:**
  * *🔧 Changed*: warnings that were only in the log now reach the terminal and the page: a warp
    inverse that did not converge everywhere, a graph file that could not be read (kept in
    `Dataset.load_errors`), and sections without a volume when others have one (no volume is
    written then).
  * *✨ New*: **a join across one missing section is checked against the image** when the export
    writes the stitched volume at full resolution. The mean cross-section of the stack's traced
    microtubules (a ring about 250 Å across) is compared with the volume across the straight step,
    every 100 Å, within 100 Å of it; where the best path through these cuts (at most 3 voxels of
    change per cut, starting and ending on the traced ends) has a median match of at least 0.3,
    the join is drawn along it, one new point per cut. Otherwise the step stays straight and the
    join is flagged for review. Traced points never move in this step. At `--downscale` above 1,
    or without the volume, the step is skipped and the log says why. The parts of the volume the
    step looks at are listed before the volume is written and kept as its slices are written, so
    it reads nothing back from the disk.
  * *🔧 Changed*: **the export merges the microtubules before it warps the volume**, so its
    progress messages start with "merging microtubules" and end with "writing the graph". The
    outputs are the same.
  * *🔧 Changed*: **a chain under 250 Å is removed only when another chain comes within 150 Å** (the
    shortest decided first). A short chain on its own stays: in the maintainer's review of 1.13.0
    the real short pieces lay far from any track, the junk ones next to a track within 150 Å of it.
  * *⚠️ Known issues*: the image check finds a missing microtubule, not a wrong partner: a join to
    the wrong microtubule nearby can match well. Short junk pieces far from any track are now kept
    (about a quarter of the short pieces judged by hand).
* **💾 Output:**
  * *✨ New*: `stitch_record.json` gains, per interface, `image_fill`: what the image fill did at
    that cut.
  * *✨ New*: graph fields `RefineJoin` 3 (the two points of a join across a missing section where
    no microtubule showed) and 4 (the points drawn through the missing section, with `PieceId`
    −1 and `SectionIdx` of that section), and per chain `WeakGapJoins`. A drawn join adds one to
    the chain's `NJoints`.
  * *✨ New*: `stitch_record.json` gains, under `refine.end`, `gap_density` (each join's match
    along the step and along the path, whether it was drawn or flagged, and how far the path
    moved), `density` (the volume and templates used, or why the step was skipped),
    `short_kept`, and the distance to the nearest track of every short chain.
  * *🔧 Changed*: the log has a `refine density` line (with the seconds the step took, and the
    parts of the volume read back from the disk when there were any), and the short-chain count
    names the kept ones.
* **💾 File formats:**
  * *✨ New*: cropped reads of an Amira or MRC volume (`RawVolume.crop`, memory-mapped), so a
    small block of a stitched volume of many gigabytes can be read.
* **📦 General:**
  * *✨ New*: dependencies psutil (≥ 6.0) and Jinja2 (≥ 3.1).
  * *⚠️ Known issues*: memory is the memory footprint on macOS (as Activity Monitor shows it) and
    the resident memory elsewhere, so the two do not compare one to one. The graphics memory on
    CUDA is the peak of the whole process, so a second run in the same Python process reports
    the first one's peak if it was higher.

</details>

<details>
    <summary><b>1.13.0 (2026-12-13)</b></summary>

📊 Track clean-up and crossing guard (EXP-017): the curated score does not change on either path (98%
of the curated joins found, no wrong partner; F1 0.940 with images, 0.941 without). Of the pairs
marked by hand as missing in the 1.12.0 output, about a seventh are now joined on one stack and
about a fifth on another. Of the new joins on these stacks, 61% match the hand marks, 26% join an
end marked as a real end (listed in EXP-017), one meets marks that disagree, and two are joins moved
from a removed copy to the piece it lay on. The crossing guard acts at about one cut in eleven of
the test stacks: it refuses one crossing reported by hand and corrects two crossed joins on a large
stack. Jerk smoothing before the matcher changes no join on most stacks and one in about ten
thousand on the last. The clean-up takes a few seconds at most.

* **🧵 Stitcher:**
  * *✨ New*: **`--refine-tracks`** (on by default; `--no-refine-tracks` turns it off) cleans the
    section graphs before the joins: exact copies, pieces under 100 Å and pieces lying on a longer
    piece (at least 75% of the shorter within 150 Å, median at most 100 Å, within 10°) are removed;
    small jerks are smoothed, with a threshold set from each stack's own jerks (at least 30 Å, a
    point moved at most 125 Å); and breaks deep inside a section (more than 1,000 Å from both
    faces) are joined when the ends are at most 800 Å apart, face each other within 30° and lie at
    most 250 Å sideways.
  * *✨ New*: after the joins, the stitched graph is cleaned once more: breaks still open (near a
    face) are joined by the same rule on free chain ends; a chain ending at section k and one
    starting at section k + 2 are joined across the missing section when nothing is traced within
    300 Å of the step in it, both cuts around it were trusted, and the ends are at most 5,000 Å
    apart, within 40° and at most 600 Å sideways; chains under 250 Å and chains lying on a longer
    chain are removed; and jerks within 1,000 Å of a joint are smoothed.
  * *✨ New*: **a crossing guard**, always on, after the last join decision of each cut and before
    the final warp: a join whose track runs within 12° of a neighbour's, side by side (at most
    900 Å apart) and swapping sides at the cut, makes an X. The guard swaps the two partners, hands
    the tip to the free neighbour, or refuses the join; a swap is kept only when the new pair is
    not an X itself.
  * *⚠️ Known issues*: the joins inside a section and across a missing section are less sure than
    the joins at a cut: 30% of the judged new joins go against the hand marks. Each carries
    `RefineJoin` in the graph. On the curated stack every break join attaches a piece the curator
    deleted. Without images, gap joins are rarely made: the graph-only frame leaves the ends too far
    apart.
* **💾 Output:**
  * *✨ New*: `stitched_spatialGraph_removed.am` holds every removed piece and chain, placed like
    the rest, with `RemovedReason` (1 copy, 2 very short, 3 on another piece, 4 short chain, 5 on
    another chain).
  * *✨ New*: graph fields `PieceId` (the original traced piece of each point), `Smoothed`,
    `RefineJoin` (1 a break join, 2 a join across a missing section), and per chain `BreakJoins`
    and `GapJoins`.
  * *✨ New*: `stitch_record.json` gains `refine` (the settings, and every change in original
    piece ids and ends) and, per interface, `guard` (swaps, hand-overs and refusals). A join
    between sections whose chain is later removed leaves the interface's joins, so `pandorica
    score` counts only joins that are in the graph.
  * *🔧 Changed*: the run log lists the clean-up counts and the guard's actions; the final summary
    names the removed-tracks graph.

</details>

<details>
    <summary><b>1.12.0 (2026-12-11)</b></summary>

1.11.0 was not released: its changes are part of 1.12.0.

📊 Speed (EXP-014): on a large stack the microtubule warp takes about a tenth of the time and the
image fill about a quarter, and the full-resolution run about 40% less; the export was then three
quarters of it. On macOS the speed-up leaves the output of the test stacks byte-identical to the
code before: at full resolution with 8 workers, and at a quarter of it with 8 workers and with one.

📊 Export (EXP-016): the stitched volume is written once, straight into its file, while the next
chunk is warped. On a large stack the export takes 60% less time, and the full-resolution run 44%
less; on smaller stacks the export takes 55 to 61% less, and on the curated stack's MRC copies 42%
less (8-bit) and 53% less (16-bit). The output files are byte-identical on macOS. Without the
background writing the export of the large stack takes a third longer.

📊 Rescue and stretch check with the run's warp (EXP-015): all but one of the test stacks do not
change. On a large stack the one rescued cut keeps its joins and its match; the stretch it recovers
changes by a few thousandths, so the section moves by a small amount. The new pose is no closer to
the joins (its error against the affine fitted to them is 6% higher), and the joins themselves are
scattered more widely than that. The change is for consistency, not accuracy. Measured at full
resolution and at a quarter of it, with the same result.

📊 Curated stack: 98% of the curated joins on both paths, the same share as in 1.10.0 (one curated
join lost and one gained on each path); the image path's last wrong-partner join is gone (false
joins down by a sixth; F1 0.940, graph-only 0.941). Without images, more joins on the stacks without
ground truth (a few percent more on two of them, about three quarters more on a sparse one), and 88%
to 99% of them are joins that the run with images also makes. These are not scored (EXP-010).

📊 New file formats: the curated stack converted to MRC volumes with IMOD models (made by IMOD's own
`point2model`), at 8 and at 16 bits, gives the same joins and the same poses as the Amira files. The
stitched Amira volume is byte-for-byte the same as before the format work (EXP-011).

📊 Later additions (EXP-012): the curated and one more stitched volume do not change. The stitched
graph, now binary, reads back point for point equal to the text graph of before and is 4.4 times
smaller. A large ASCII section is read with a peak of memory about a quarter of what it was. The
crossing-repair fix leaves the curated joins and score as they were.

📊 Image fill (EXP-013): a fit pulled by a few false matches is no longer applied. At one cut a
structure lines up across the faces again, as without the fill (the distance between the faces is a
third to a half of what the fit gave). On the curated stack without graphs two such fills are
refused, and both cuts come closer to the alignment the microtubules give (the median distance falls
by more than half). No other filled cut changes on the test stacks.

* **💾 File formats:**
  * *✨ New*: **MRC volumes** (`.mrc`, `.rec`), read without a library and slab by slab: byte order
    from the machine stamp, modes 0, 1, 2, 6 and 12 (8-bit, 16-bit signed and unsigned, 32-bit and
    16-bit float), signed 8-bit, extended headers, FEI's reversed row order, IMOD's origin and tilt
    angles. Complex, colour and 4-bit files are refused with a message.
  * *✨ New*: **TIFF stacks** (`.tif`, `.tiff`, one page per slice; 8- and 16-bit, signed or not,
    32-bit float), read with OpenCV one page at a time, rows in IMOD's order. TIFF has no pixel
    size: pass `--pixel-size`.
  * *✨ New*: **Amira volumes of every image type**: byte, sbyte, short, ushort and float (before:
    byte only), in either byte order. Label fields, compressed lattices and files with more than
    one lattice are refused with a message.
  * *✨ New*: **ASCII Amira volumes are read slab by slab.** The first read scans the file once and
    records where each slice starts; every read after it parses only its own slices. Before, the
    whole volume was parsed and held in memory. Scanning still takes as long as one whole read;
    re-saving as binary stays much faster. Text in the data that is not a number stops the run with
    the file named.
  * *✨ New*: **Avizo and big-endian binary graphs** are read (`# Avizo BINARY-LITTLE-ENDIAN`,
    and the plain `BINARY` banner, which means big-endian, of AmiraMesh and Avizo).
  * *✨ New*: **IMOD models** (`.mod`) as microtubule graphs: each contour of an open object is one
    microtubule; closed and scattered objects are skipped. A model must be drawn on the volume it is
    paired with: its Z convention, flip, pixel size, rotation, subvolume offset and points are
    checked, and a model drawn on another image stops with the IMOD command that converts it
    (`imodtrans -i`).
  * *✨ New*: **the output keeps the input's format and data type.** Amira volumes give
    `stitched_volume.am`, MRC and TIFF volumes `stitched_volume.mrc`; Amira graphs give
    `stitched_spatialGraph.am`, IMOD models `stitched_model.mod` (IMOD's `imodmop` places it on the
    stitched MRC where the input model sat on its section). 16-bit, signed and float values keep
    their range on the CPU and the GPU; the GPU warp used to clip to 0–255. An 8-bit MRC is stored
    as signed bytes, as the MRC standard and IMOD do: open it in Fiji with the Bio-Formats
    Importer, as Fiji's File > Open reads 8-bit MRC as unsigned and wraps the darker values.
  * *🐛 Fixed*: on Windows the header of a stitched Amira volume was written with Windows line ends
    (`\r\n`); it is now `\n` on every system, as on macOS and Linux.
  * *✨ New* (Python): `io.amira.AmiraVolumeWriter` and `io.mrc.MrcVolumeWriter` stream a volume into
    its file a slice or a chunk at a time (`write`, `end_slab` at each section's end, `close`), and
    `io._raw.BackgroundWriter` runs either on a worker thread. `write_amira_volume_streamed` and
    `write_mrc_volume_streamed` keep their arguments and now stop with a `ValueError` when the slab
    files hold more or fewer bytes than the shape.
  * *🔧 Changed*: **the stitched Amira graph is binary** (little-endian, in Amira's own layout),
    about 4.4 times smaller than the text graph of before, with the same points and fields. Tools
    that read the graph as text cannot read it any more; Amira and pandorica read both.
  * *🔧 Changed*: **one format and one data type per stack.** Amira volumes mixed with MRC or TIFF
    volumes, or sections of different data types (Amira-only stacks too), stop the run before
    matching; an Amira stack of float sections used to be written as 8-bit garbage. Two volumes
    with one name stem, or an IMOD model and another graph for one volume, stop with the file
    names. An IMOD model next to an Amira volume is refused (3dmod cannot open Amira files), or left
    out with a note when that volume has its own Amira graph.
  * *🔧 Changed*: a graph more than one voxel outside its MRC or TIFF volume in X or Y, or more than
    a quarter of the thickness beyond a Z face, stops the run; points beyond a Z face by less are
    kept with a note. An Amira graph that fits its MRC only when moved by the MRC's header origin
    stops the run, with the origin named.
  * *⚠️ Known issues*: not checked: Amira's row order for TIFF (an Amira graph on a TIFF stack gets
    a note), contrast polarity, and the image steps on signed or float data with negative values.
    IMOD models are not converted between images; that is `imodtrans -i`'s job.
  * *⚠️ Known issues*: the same stack in another format can give a slightly different stitched
    volume. IMOD stores points as 32-bit floats, and that alone flips one smoothing choice of the
    image-fill warp at one cut; the Amira files with their points rounded the same way flip it too.
    Joins and poses do not change.
* **⌨️ CLI:**
  * *🐛 Fixed*: an error message with square brackets (a folder named `[sec]`, say) lost them in
    the error box, and a `[/…]` in it raised a second error that hid the first; messages are now
    printed as they are.
  * *🔧 Changed*: `--workers` (default: the number of processors less two) also sets how many cuts
    are aligned and filled at once, one process each. With more than one worker the terminal reports
    each cut as it finishes, so in any order; `stitch_log.txt` does not change.
  * *✨ New*: `--pixel-size` (Å) for files without a calibration (TIFF, uncalibrated MRC, IMOD
    models in pixels without a volume); a file whose own value differs by more than 1% stops the
    run. `--imod-objects 1,3` reads only those objects of each IMOD model.
  * *✨ New*: `--force-pixel-size` (Å) for files whose own value is wrong: it replaces every file's
    value (MRC and TIFF headers, the Amira BoundingBox with its origin kept, and the IMOD model
    conversion), with a note per file whose own value differs by more than 1%. Amira graphs are in
    Å and are never rescaled. It cannot be given together with `--pixel-size`.
  * *🔧 Changed*: `stitch_record.json` keeps the loading options (`load_options`: `--pixel-size`,
    `--force-pixel-size`, `--imod-objects`), and `pandorica score --data` reloads the stack with
    them and names them.
  * *🔧 Changed*: the log lists each section's formats and pixel size with its source, the notes
    from loading, and a `formats:` line with the formats and data type read and written.
* **🧵 Stitcher:**
  * *🔧 Changed*: **the cuts run side by side.** The microtubule warp with its rescue and scale
    check, the graph-only registration and the image fill each run one cut per process, with one
    thread per process. One worker runs everything in the main process as before. On macOS the
    results are the same, to the last bit, for every number of workers and as when the cuts ran
    one after another. A Python script must call `run_stitch` under `if __name__ == "__main__":`, because
    each worker process starts by running the script's top level; without it the run stops with an
    error that says so. A stitch run inside a daemon process (a `multiprocessing.Pool` worker)
    runs its cuts in that process, and on Windows at most 61 workers start.
  * *🔧 Changed*: **the export writes the volume once.** Each warped slice (CPU) or chunk (GPU) is
    written straight into the output file on a background thread, with at most 512 MiB waiting, in
    place of a temporary file per section copied into the output afterwards. Each interface's warp
    field is evaluated once, not twice, and 8- and 16-bit volumes are converted to and from float
    on the graphics device. The output is the same, byte for byte, on macOS (EXP-016).
  * *🔧 Changed*: the volume is written as `stitched_volume.am.partial` (or `.mrc.partial`) and
    renamed when it is complete. An export that fails (a full disk, Ctrl-C) removes the partial file
    and leaves an earlier `stitched_volume` in place; it used to leave the temporary files of the
    sections written so far. If the rename itself fails, the error names the partial file, which
    holds the complete volume.
  * *🔧 Changed*: **faster matching, same numbers.** Duplicate ends, the search matcher's cost
    matrix, its crossing repair and its smoothness filter work on arrays with a k-d tree; the join
    decision fits its model on the candidate pairs (a few per end) in place of every pair of ends,
    which makes a cut of a large stack about six times faster. Every sum is taken in the same order
    as before.
  * *🔧 Changed*: **the rotation rescue and the stretch check warp as the run does.** Both judge a
    pose by warping with it and counting the pairs; they used the library's default warp settings
    (`warp_omega_max` 1.0, `warp_tangent_weight` 0, `cut_vertical_jog_rho` 2.0) while the run used
    its own (the command line's `--warp-omega` 0.3 and `--warp-tangent-weight` 0.4). The stretch
    check even compared a full-pose score made with the run's settings with a rotation-only score
    made with the defaults. Now every microtubule warp of a run uses the run's settings. (Python)
    `rescue_coarse_poses` and `gate_coarse_scale` take the warp settings of
    `register_warps_to_coarse`.
  * *⚠️ Known issues*: with OpenBLAS, numpy's library on Linux and Windows, the last bits are not
    guaranteed. 1.12.0 writes out a few products that 1.11.0 took from the library, which fuses
    multiply and add on newer processors, so a moved end can differ from 1.11.0's by one unit in
    the last place (1.11.0 itself differed between processors). A cut aligned in the main process,
    with every core for linear algebra, can round differently from one aligned in a worker, with
    one: set `OPENBLAS_NUM_THREADS=1` for results that do not depend on `--workers`. Measured in
    Linux containers: the decisions were the same.
  * *🔧 Changed* (Python): `face_endpoints` returns a `FaceEnds` (arrays `ids`, `end`, `pos`, `dir`,
    `zgap`: read-only copies of the arrays given; `xy`, `moved(pose)`, `take`) in place of a list of
    dicts. Poses are frozen `Pose` objects (`angle`, `tx`, `ty`, `scale`, `l00`–`l11`; `apply`,
    `compose`, `inverse`, `to_pixel`, `to_dict`, `from_dict`) in place of dicts; `make_pose`,
    `compose_poses` and the other pose functions stay and return a `Pose`, and the record stores the
    same dicts as before. Settings travel as `MatchSettings` and `WarpSettings`, bundled per cut in
    `CutSettings`; `match_sections` and `decide_joins` return a `MatchResult` (a named tuple, so
    unpacking still works); the image-fill outcomes are the string enum `FillOutcome`.
  * *🔧 Changed* (Python): `stitch_sections` takes `workers` and `pool`; `register_section_stack` and
    `register_warps_to_coarse` take `pool`; their `progress` callbacks fire as a cut finishes, in
    any order with several workers. `stitch_sections`, `register_section_stack`,
    `register_warps_to_coarse`, `warp_cuts`, `rescue_coarse_poses` and `gate_coarse_scale` take
    `section_names` (one per section, or a `ValueError`): an error raised in a cut then names it as
    the log does (`sec01->sec02`), and the command line shows that name in its error box.
    `image_residual_warps(workers=)` counts processes; an interface filled in the main process uses
    as many threads. `score.pose_errors` takes `Pose` objects.
  * *🗑️ Removed* (Python): `geometry.endpoints_xy` and `geometry.transform_endpoints`; use
    `FaceEnds.xy` and `FaceEnds.moved`.
  * *🔧 Changed*: **one warp at a time.** The warp search and the join decision refit their warp from
    the ends as the pose left them, onto the partners of the moment, so a new warp replaces the one
    before it. Up to 1.10.0 each pass moved the already moved ends again: the paired ends crept
    together with every pass, and the decision read a tighter offset spread than the data have (with
    25 such rounds the curated joins found fell by under 1%).
  * *🔧 Changed*: the join decision repeats **until the joins repeat.** It stops when a decision
    returns joins that an earlier one returned, on fewer than four joins, on a refused warp, or
    after 25 decisions (`_JOIN_MAX_ROUNDS`, in place of the fixed two of `_JOIN_ROUNDS`). It took 2
    to 5 decisions per gap on the test stacks, and ended on repeating joins at 95% of the gaps. The
    private `_decide_in_frame` takes the unwarped ends as a new argument.
  * *🔧 Changed*: the **graph-only path** finds its joins as the image path does, with the warp
    search and the decision from the posed ends; it used to pair once, fit one warp and decide
    twice. The warp it stores for the export and the QC is now refitted on the decided joins. After
    that warp, joined tips lie closer together (the largest per-gap median is about two thirds
    smaller than with the warp stored before), and it passes the warp guard at 86% of the gaps of
    the test stacks (before: 45%). The section poses of this path do not change.
  * *✨ New*: the number of decisions per gap and what ended them (`repeat`, `few joins`,
    `warp refused` or `limit`), as `confidence["join_rounds"]` and `confidence["join_stop"]`, as
    two columns of `interface_rows`, and as `rounds=` in the joints line of the log.
  * *🔧 Changed*: joins with images on the stacks without ground truth, so the changes are not
    scored. On one stack the same joins; on the others changes of well under 1% (a few dozen joins
    new and as many gone). Every interface is still accepted and chained. The section poses are the
    same, with one exception: at one cut, whose rotation the rescue takes from the microtubules, the
    rescue recovers a different stretch, and the pose error against the hand-recorded pose falls by
    about a third. These figures are from EXP-010, when the change was made; the later changes of
    this version move the stretch a little further (EXP-015).
  * *🔧 Changed*: the one-warp loop makes the microtubule stage take longer (measured before the
    speed-up of this version). Without images about twice as long, as it now runs the search loop
    and more decisions. With images about 23% longer, which is a small part of a run with images.
    Peak memory was not measured.
  * *⚠️ Known issues*: no ground truth confirms the change. On the curated stack it finds no more
    curated joins. "Also made by the run with images" is agreement between two alignments, not a
    score, and the joins that the run with images does not make rise on some stacks while they fall
    on a large one.
  * *⚠️ Known issues*: at one cut of a large stack, without images, there are about 2% fewer joins
    than in 1.10.0. No safe warp exists on the joins of its second decision, so the loop ends there;
    the log shows `rounds=2 (warp refused)`.
  * *🐛 Fixed*: the search matcher's crossing repair (`uncross_pairs`) could give one moving tip to
    two search pairs after swapping two crossed pairs, and leave another unpaired. It did so for
    about 0.1% of the search pairs on the curated stack and more on a large stack; now none. The
    curated joins and score do not change. On the stacks without ground truth a handful of joins
    change per run, not scored (EXP-012).
  * *🔧 Changed*: **the image-fill settings follow the pixel size.** The face resolution step is the
    whole number that brings the face pixels closest to 92.8 Å, and the window, search radius,
    microtubule mask and projection depth are scaled to cover the same physical size on every stack;
    the 16 x 16 cells stay. At 23.2 Å pixels, where the settings were tuned, they keep the values of
    before (step 4, 10 slices, window and search 64, mask 24), so that output does not change; at 25
    Å pixels they are 4, 9 slices, 59, 59 and 22. The log prints the settings.
  * *🐛 Fixed*: the image-fill log counted an interface with too few matches as filled. It now
    counts the interfaces filled and names the others: too few matches, refused by the guard, with
    disagreeing matches, no faces, or too small for the window.
  * *🔧 Changed*: faces smaller than one window and its search on both sides (a small field of view
    at fine pixels, for example 2048 pixels of 8 Å) get no image fill, with a note in the log; they
    used to get a wrong warp or stop the run. The block matcher places its cells only where a window
    and its search fit, for the coarse pose too. An uncalibrated volume (pixel size under 2.5 Å) gets
    the image-fill settings of before, with a note.
  * *🐛 Fixed*: **the image fill applied a fit pulled by a few false matches.** The guard only checks
    that a warp does not fold or twist; at one cut it accepted a smoothed fit through a handful of
    false matches that each moved far in another direction, which put a structure of the section out
    of line. A fit the guard accepts is now not applied when one of its image matches is a peak on
    the edge of the search region, or disagrees with its 8 nearest matches after the whole-face
    shift, rotation, scale and shear are taken out (the normalised median test of particle image
    velocimetry, threshold 3, noise allowance 2 face pixels at 92.8 Å, scaled with the face pixel).
    The log names it: "with disagreeing matches". Matches whose windows nearly coincide count as
    one.
  * *🔧 Changed* (Python): `image_residual_warps` returns a `FillResult` (`warps`, `settings`,
    `outcomes`, `note`) in place of a list of warps, and takes `disagreement_threshold` (3.0;
    `None` turns the check off). New: `match.disagreeing_matches`, the outcome `DISAGREE` and
    `FillSettings.match_tolerance`, which the log's settings line shows.
  * *⚠️ Known issues*: at other pixel sizes the guard accepts other cuts than before, and which cuts
    it accepts changes with settings 10% apart. The check for disagreeing matches is weaker with few
    matches: with 6 to 9 it can miss a false match now and then, and with 4 or 5, where the
    whole-face fit is not taken out, it can refuse a good fill on a strongly curved field.
* **📦 General:**
  * *🔧 Changed*: ruff checks the code in CI next to flake8 and black (newer syntax, explicit
    `zip(strict=...)`, needless copies); type hints use `list[int]` and `int | None`. The tests run
    on Python 3.11 too, where `int | None` on a `stitch` option is now read as an optional `int`.
* **📝 Docs:** EXP-010, which also holds what was measured and left out: more decision rounds with
  stacked warps (worse with every round), a search cost on distance alone (under 0.1% of the curated
  joins lost on each path, none gained), and a limit on the growth of the offset spread (good on the
  curated stack, harmful without images on two others). New page `docs/stitch-workflow.html`: the
  workflow step by step, with the settings of every step. EXP-011 (the formats on the curated
  stack). The READMEs, `HOW_IT_WORKS.md`, the workflow page and the stitch map describe the formats.
  New `docs/SDLC.md`: how pandorica is designed, built, checked and released, with diagrams. EXP-012
  (the later additions on the test stacks). EXP-013 (false matches in the image fill). EXP-014 (the
  speed-up on the test stacks at full resolution, with the output compared byte for byte). The
  READMEs, `HOW_IT_WORKS.md`, the workflow page and the stitch map describe the cuts run side by
  side and the `workers` setting. EXP-015 (the rescue and stretch check with the run's warp).
  EXP-016 (the export written once). 426 new tests (336 → 762), 192 for the formats and 37 for the
  export writing, with fixtures made by IMOD's own programs (`tests/data/imod/make_fixtures.sh`),
  and tests that check the speed-up against the code it replaced: bit for bit on macOS, the
  decisions exactly and the numbers to a tolerance with OpenBLAS (`tests/rounding.py`).

</details>

<details>
    <summary><b>1.10.0 (2026-12-09)</b></summary>

📊 Curated stack, image path: 98.4% of the curated joins found (1.9.0: 97.6%; some gained, none
lost), and false joins (wrong partner or no evidence) fall by a third. Recall 0.976 → 0.985, F1
0.937 → 0.940; precision 0.900 → 0.899, because a few more joins go to pieces the curator deleted
(5% more). Graph-only path: correct joins up 0.8%, F1 0.935 → 0.941. One of the eight release checks
failed, on one gap of a large stack, by less than its noise (see the known issue; EXP-009).

* **🧵 Stitcher:**
  * *✨ New*: the join decision fits a **depth slope** on each gap. A microtubule that crosses the
    cut at a slant, with its tips below the two cut faces, comes out further along its own
    direction on the other side. Its partner is now expected there: moved along by a fitted share
    (0 to 1) of tan(tilt) × the two tips' summed depth. The share is used only where the gap's
    likely joins determine it (standard error under 0.25, evidence spread over the equivalent of
    20 pairs). Where they do not, the decision is the same as in 1.9.0, bit for bit.
  * *✨ New*: each gap's fitted values are written out as `join_fit` (`along_ratio`,
    `depth_slope`) in `stitch_record.json`, as two columns of `interface_rows`, as
    `confidence["depth_slope"]` and in the joints line of the log. `export_stitched` and
    `write_stitch_record` take `interface_join_fit`.
  * *🔧 Changed*: joins on the stacks without ground truth, so the changes are not scored. On one
    stack the slope is 0 at every gap, so its joins are the same. On another the slopes are moderate
    and the joins change by under 1%; on a large stack the slopes are small and as many joins are
    new as are gone. Every interface is still chained, with the same acceptance flags.
  * *🔧 Changed*: one join decision takes about 7% longer; the peak memory of a run does not rise.
    The private `matcher._continuation_log_ratio` returns three values instead of two.
  * *⚠️ Known issues*: the depth slope is a fitted correction, not a property of the specimen and
    not a general law: it differs strongly from gap to gap even on the curated stack. It was chosen
    and measured on the one curated stack, so the gain is not confirmed on any other. The fit cannot
    go below 0, so a small positive slope on a gap with few joins may be noise.
  * *⚠️ Known issues*: the check that the correction narrows the spread of the offset along the
    fibre (on 1.9.0's own tilted joins) failed as written. The spread fell at 94% of the gaps with a
    slope above 0 and rose at one gap of a large stack (a very small slope) by about 2%, within the
    noise: the 95% range of the change spans zero. The check had no allowance for noise and was not
    changed; on that stack the correction is too small to show in it either way.
* **📝 Docs:** EXP-009. A re-examination of EXP-008 found that the first joint of a path explains
  about 1% of the second, and confident joins nearby explain none of a join, so the best
  whole-stack decision is the set of per-gap decisions; EXP-008's recommendation to test a path
  term that can only add joins is withdrawn. The record also holds the depth slope's eight
  release checks and their results. 33 new tests (303 → 336).

</details>

<details>
    <summary><b>1.9.0 (2026-12-08)</b></summary>

📊 Stitch output is byte-identical to 1.8.1 on the test stacks measured (curated F1 0.937). Peak
memory falls to about a third on one stack and to about half on another at full resolution, and to
41% on the curated stack at downscale 2. Total time, one run per version: from 18% less to 3% more
(EXP-007).

* **📦 General:**
  * *🗑️ Removed*:
    * The napari plugin (`pandorica.napari`: the validator widgets, the Coarse GT Recorder, the
      Warp / Match Inspector and the `.am` reader), the `napari` extra and the `napari`
      dependency group. Existing `coarse_gt.json` files still score with `pandorica score --data`.
    * `run_stitch(save_inspect=...)` and `--save-inspect`, with their `stitch_inspect.npz`, which
      only the Warp / Match Inspector read; and `stitch.accel.gpu_available`, which only the
      plugin used.
    * The eight napari and inspect tests (308 → 300); `tests/test_napari_stitch.py`, which
      mostly tests the stitcher, is now `tests/test_stitch_core.py`.
  * *🔧 Changed*: OpenCV comes as `opencv-python-headless` instead of `opencv-python`. The code
    opens no OpenCV windows, and on Linux the headless package bundles no Qt and needs no system
    `libGL`. Upgrading with pip keeps an old `opencv-python` next to it, and both install `cv2`;
    if you had it only for pandorica, run `pip uninstall -y opencv-python opencv-python-headless`
    and then `pip install opencv-python-headless`.
  * *🐛 Fixed*: CI reports the `test` check that `main`'s branch rule requires again. Since 1.7.0
    the tests ran once per Python and reported only `test (3.11)` and so on, so a pull request
    could not be merged without an admin override.
* **💾 Amira I/O:**
  * *✨ New*: `LazyAmiraVolume` reads an image lattice slice by slice. Opening it reads only the
    header; `vol[k]` and `vol[a:b]` read only those slices, with downscale applied while reading.
    ASCII volumes are read whole on first access. A binary file cut short, when it is opened
    or later, raises `AmiraFormatError`.
* **🧵 Stitcher:**
  * *🔧 Changed*: the coarse pose and the image-fill read only the top and bottom slices of each
    section, once each. Export reads each section a slab at a time and takes the frame size from the header.
    Before, each step loaded every volume whole, and a downscaled volume kept the
    full-resolution copy in memory. New `Section.open_volume`.
  * *🔧 Changed*: export on the CPU writes each warped slice as it goes, instead of holding a whole
    warped section in memory.
  * *🔧 Changed*: when it writes a volume, export opens every section's header before it warps
    any, so a bad volume file stops the export at the start instead of after earlier sections.
  * *🐛 Fixed*: export of in-memory sections (a `Section` with its volume set and no file) failed
    with `FileNotFoundError: 'mem'`, as it did in 1.8.1.
  * *⚠️ Known issues*: the CPU and GPU warps give slightly different volumes, as in 1.8.1. The GPU
    truncates where the CPU rounds (1 grey level), and a one-pixel band along each section's edge
    is black on the CPU. Microtubules and joins are not affected.
* **📝 Docs:** EXP-007. Roadmap: lazy input slabs done. A footprint-only warp was tried and dropped
  because it saved no time; an uncompressed `.am` cannot skip empty regions on disk.
  EXP-008: deciding all joins of a stack at once (path and neighbour terms) was tried and not
  shipped. It lowered the curated F1 from 0.937 to 0.923–0.931, mostly by removing true joins. The
  code is kept on branch `item3/whole-stack-decision` until there is more ground truth. Side
  finding: the 15 nm tip-direction skip, never swept before, is as good as any start from 0 to
  30 nm; starting the window further from the tip, whether measured along the path or as depth
  below the cut face, is worse.

</details>

<details>
    <summary><b>1.8.1 (2026-12-07)</b></summary>

📊 Stitching results are the same as in 1.8.0. Two stitches of the same data now write byte-identical
files (checked on a test stack).

* **💾 Amira I/O:**
  * *🐛 Bugfixes*: a written spatial graph lists its point fields in a fixed order in the header.
    The order came from a Python set, which changes between runs, so two identical stitches wrote
    files with different checksums (the data was the same).
* **🧵 Stitcher:**
  * *🐛 Bugfixes*: a mistyped or empty input folder stops the run before anything is written.
    `run_stitch` made `<input>/stitched_output` first, so a mistyped folder was created and then
    reported as empty. This also fixes `pandorica stitch` and tardis_em's `tardis_stitch`.
    `load_dataset` now says a missing folder does not exist, not "No such file or directory".

</details>

<details>
    <summary><b>1.8.0 (2026-12-07)</b></summary>

📊 Curated joins, now measured with `pandorica score`: image-coarse path F1 0.937 (recall 0.976,
precision 0.900, under 0.1% wrong partners), as in 1.7.0; graph-only path F1 0.935 (1.7.0: 0.936),
the same correct joins, under 0.2% wrong partners plus one join to a piece the curator deleted.

⚠️ Breaking: CLI flags, options and public functions are removed (listed below), and a pose must
carry its 2×2 linear part. Scripts that use them need updating. `coarse_gt.json` entries must
carry their rotation centre (`cx`, `cy`); the recorder and `pandorica score` refuse a file
written before 1.8.0.

* **📦 General:**
  * *🗑️ Removed*:
    * Six dependencies: pandas, tifffile, imagecodecs, scikit-image and imreg, which the code
      never imports, and scikit-learn, whose nearest-neighbour searches now use SciPy's k-d tree.
    * `pandorica.utils`, and the `TARDIS_TEST_DATA` variable (use `PANDORICA_TEST_DATA`).
  * *🔧 Changed*:
    * Importing pandorica no longer sets `PYTORCH_ENABLE_MPS_FALLBACK`; the warp gives the same
      volume on Apple MPS without it.
    * The `napari` extra needs napari 0.7.0 or newer.
    * Code style is checked in CI: flake8, and black for Python 3.11.
* **💾 Amira I/O:**
  * *✨ New*: `read_serial_section_stack` reads the joins and end states of an Amira Serial
    Section Aligner `SerialSectionStack` file.
  * *🐛 Bugfixes*:
    * Reading a spatial graph no longer warns `invalid value encountered in cast`. Amira marks
      missing values in optional fields with signalling NaNs; they still read as NaN.
    * A binary file with a `byte`, `short`, `ushort` or `double` field is read past it; reading
      stopped at the first such field, and the fields after it were missing.
  * *🗑️ Removed*: `SpatialGraph.coordinate_unit` (coordinates are always Å after reading).
* **🧵 Stitcher:**
  * *✨ New*: every export writes `stitch_record.json`: section names, poses, and each exported
    join as Amira edge ends.
  * *🐛 Bugfixes*:
    * The stitched graph joins the microtubule ends the join decision chose. The export turned each
      piece of a chain by whichever end lay nearest the next piece, so a short, slanted piece could
      be attached by its far end and the line doubled back in Z (about 0.2% of the joins on the
      curated stack's graph-only path, none on its image path). Pieces are now turned by the Z rule
      that picks the face tips.
    * The image coarse pose keeps the x/y stretch it fits. A clamp held the area change to 0.90–1.10
      but kept the shift fitted for the unclamped stretch, which moved the pose by micrometres; real
      sections can differ in area by more than the clamp allowed. A cut that the microtubule stage
      did not recover now decides about 70% more joins, and about 90% of those decided from the
      hand-recorded pose are among them (before: under half). The other test stacks are unchanged
      (curated F1 0.937). A stretch outside 0.75–1.33 (per axis or in area), far beyond any real
      section, is refused: the rigid pose is kept and the interface flagged for review (`stretch`).
      On the microtubule path the scale gate also checks it.
    * The graph-only path connects every cut of a large stack (before: 4 in 10; the others had
      almost no joins). Its rotation seed turned the moving face in place, with no shift, and the
      matcher reaches only 2,500 Å, but that stack's section frames are offset by far more. The seed
      is now tried in place and with the two faces' centres of ends aligned, and the one that
      matches more ends is kept. That stack now has most of its ends matched at every cut, and 95%
      of the joins of the image path are shared. A cut of a sparse stack goes from no joins to some.
      The image path does not use this seed.
    * The export carries the fine warp into the output frame by the section pose's full 2×2 part. It
      used the pose's mean rotation and scale, so on a stretched pose the warp's correction was off
      by that stretch. Graph and volume still agree.
  * *🗑️ Removed*:
    * Options: `zblend` (the Z-blend is always on), `trim_to_mts` / `mt_pad_frac`,
      `qc_max_tangent_deg`, the pose-smoothness prior (`lambda_smooth`) and the affine pose solve
      (`allow_affine`, `init_poses`).
    * The shape-context (constellation) term of the search matcher, with `constellation_weight`,
      `constellation_k` and `constellation_r_max_rho`. Measured first (EXP-004): at its best weight,
      0.3, it adds 0.2–0.3% more curated joins; at 0.5, inside its suggested range, the image path
      gets worse.
    * Checks the default stitch never called: A–P polarity and its fusion, the dense-intensity
      QC, the image and microtubule cross-check (`reconcile_image_mt`), and the PCA coarse seed;
      `register_section_stack` now needs the coarse angles.
    * Unused or test-only code: `eggshell_rotation.py`, `transform/scale.py`, `block_match_ncc`,
      `cpd.correspondences`, `displacement_grid`, `inverse_consistency`, `total_residual`.
    * A pose without its `L00`…`L11` keys is no longer read as a similarity; build poses with
      `make_pose` or `pose_from_matrix`.
  * *🔧 Changed*: duplicated helpers are merged into one each: rotation matrix, nearest-neighbour
    spacing ρ, rigid and affine point-pair fits (now weighted), centroid pose, endpoint transform
    and face slab.
* **🔬 napari plugin:**
  * *🐛 Bugfixes*: the Coarse GT Recorder stores each pose's rotation centre (`cx`, `cy`) in
    `coarse_gt.json` and shows a saved pose about it. It turned a saved pose about the centroid of
    today's face ends, which since 1.6.0 are not the ends it was recorded with: far off on a large
    rotation, by much less elsewhere (EXP-005). A `coarse_gt.json` that cannot be read is refused;
    it was read as empty, so the next save overwrote every pose in it.
  * *🗑️ Removed*: the face-image checks of *Run stitch*, the *Z-blend warp* checkbox (always
    on), the WasSplit filter, and reading the `scale` key of `coarse_gt.json` (it holds `sx`, `sy`).
* **⌨️ CLI:**
  * *✨ New*: `pandorica score OUTPUT TRUTH [--data DIR] [--json]` scores a stitch against a curated
    truth (a `SerialSectionStack` file or a truth JSON): join recall, precision and F1, the wrong
    joins by kind, and with `--data` the pose error against `coarse_gt.json`, each pose read about
    its stored rotation centre. Every interface is listed, also one without joins. Joins the
    curator marked as unsure, and temporary matches of a `SerialSectionStack`, are counted apart
    and left out of the score. A truth JSON may list its `sections`; a stitch of other sections,
    or with fewer interfaces than the truth, is refused.
* **📝 Docs**: the READMEs, `HOW_IT_WORKS.md` and the stitch map describe only what the code does;
  experiment EXP-004 records the shape-context measurement, EXP-005 the check of the hand-recorded
  poses, EXP-006 the comparison of 1.8.0 with 1.7.0 on the ground truth.
* **⚠️ Known issues** (none is new in 1.8.0):
  * The hand-recorded poses of one test stack are all off by a large distance, so the 1.7.0 entry
    (one cut far from its hand-recorded pose) is not a stitch error. Those of other stacks are right
    to within a small distance.
  * On the graph-only path the warp is often rejected as too twisty and the coarse alignment is kept
    (at 80% of the cuts of a large stack, 50% of the curated stack's). It is fitted on the search
    matcher's pairs; refitted on the decided joins it passes at 80% of the cuts of the large stack.
    Joins are not affected.
  * The graph-only path is weak on a sparse stack, which gets few joins per cut and a low share of
    ends matched (under half), as in 1.7.0.

</details>

<details>
    <summary><b>1.7.0 (2026-12-06)</b></summary>

📊 The stitched volume now lies on the stitched microtubules: on the test stacks 99% of microtubule
points are within 0.08 px of the graph (1.6.1: up to 6.6 px, worst 21.6 px). Curated joins: F1 0.930
→ 0.937, wrong-partner joins from 0.5% to under 0.1% of the curated joins.

* **📦 General:**
  * *🔧 Changed*:
    * Python 3.11.5 or newer is required (was 3.10), and 3.12 is no longer excluded. Development uses
      3.14; the tests on GitHub run on 3.11, 3.12 and 3.14, and the suite also passes on 3.15.
    * Every locked dependency is upgraded to its newest release, which clears the open security
      alerts (Pillow 13.0.0, tornado 6.6.2, filelock 4.3.3, soupsieve 4.1.4, nbconvert 7.17.2,
      setuptools 84.2.1). Larger steps: numpy 2.5.5, scipy 1.18.1, torch 2.15.0, OpenCV 5.1.0,
      pandas 3.1.2, napari 0.10.0.
    * Section naming no longer uses `os.path.commonprefix`, which Python 3.15 deprecates.
    * GitHub Action `setup-uv` v7 → v10.4.2, pinned to that release.
* **💾 Amira I/O:**
  * *🐛 Bugfixes*:
    * 8-bit volumes were read one voxel off in x, because Amira files end with a newline after the
      data. `read_amira_volume` now reads from the `@1` data marker.
    * `read_amira_volume` returns the BoundingBox corners in Å (they were in the file's unit).
* **🧵 Stitcher:**
  * *🐛 Bugfixes*:
    * Export: the volume undid the warp with the first-order guess `y − D(y)`. It now solves
      `x + D(x) = y` exactly on the canvas grid for every slice, on CPU and GPU, uses less memory, and
      logs a warning if a folding warp does not converge.
    * Export: the graph now uses the volume's Z-blend weight and measures Z from each volume's
      BoundingBox Z-origin (which is not zero on some stacks).
    * The warp guard missed folds between close matches that disagree (1.6.1 accepted a few folding
      warps on a large stack). It now also checks det J and curl at every match and on their
      Delaunay mesh.
    * The image coarse stretch depended on the random seed: only a small share of its matches are
      right, and 300 fixed tries often drew no clean sample. The fit now draws as many as a 99.9%
      chance of a clean sample needs (up to 30,000), so the stretch varies by at most 0.04 across
      seeds. On a large stack the pose error against the hand-recorded poses falls: median by 16%,
      worst by 29%.
  * *⚠️ Known issues*:
    * One cut of a test stack lies about twice as far from its hand-recorded pose as in 1.6.1 (see
      1.8.0: the hand-recorded pose itself is off).
* **🔬 napari plugin:**
  * *🐛 Bugfixes*:
    * Volumes are placed at their BoundingBox origin instead of Z = 0, so they overlay their own
      spatial graph.

</details>

<details>
    <summary><b>1.6.1 (2026-12-05)</b></summary>

📊 Curated joins: recall 0.958 → 0.970, F1 0.928 → 0.930.

* **🧵 Stitcher:**
  * *🗑️ Removed*:
    * The export joint split (`split_chains_at_joints`, `chain_split_max_angle_deg`, the `WasSplit`
      edge field). It cut decided joins on the test stacks, none of them wrong on the curated stack.
      Every decided join is now one continuous filament. The napari inspector still reads `WasSplit`
      from older files.

</details>

<details>
    <summary><b>1.6.0 (2026-12-05)</b></summary>

📊 First release measured against a curated ground truth (an Amira stitch, its joins after expert
review): F1 0.787 → 0.928, wrong-partner joins from 6.7% to 0.5% of the curated joins; graph-only
path F1 0.574 → 0.936.

* **📦 General:**
  * *🔧 Changed*:
    * Project standard v1: SPDX headers, URLs point to `github.com/pandorica-scientific/pandorica`,
      `CITATION.cff` kept in step by `scripts/sync_version.py`; this file renamed from `HISTORY.md`.
    * Data tests read `PANDORICA_TEST_DATA` (`TARDIS_TEST_DATA` still works) and skip without it.
    * CI runs the tests on every push and pull request; Dependabot groups minor and patch updates.
* **🧵 Stitcher:**
  * *✨ New*:
    * Join decision (`matching.matcher.decide_joins`): a mixture model, fitted per interface, weighs
      "same microtubule" against "unrelated end nearby", so an end may stay unmatched.
    * Two stages per interface: the warp search as before, then joins decided in the best frame,
      re-warped once and decided again. The graph-only path uses the same decision.
  * *🔧 Changed*:
    * Boundary ends are read along the path (`face_endpoints`): the real tip, with its direction taken
      15–115 nm behind it, and its distance from the face (`zgap`).
    * Boundary zone: 100 nm from the face (`face_zone_A=1000`) instead of 15% of the section depth.
      Lengths are in Å, so graph coordinates must be in Å.
    * The QC match fraction and the chainable verdict describe the decided joins; the rescue and the
      scale gate still read the search matcher (`match_fraction_search`).
  * *🗑️ Removed*:
    * `transform.scale.boundary_landmarks`, `geometry.face_endpoints`, `core._face` and the
      `z_band_fraction` keyword. Use `face_endpoints(coords, "top" | "bottom", zone_A)` and
      `face_zone_A`; the face labels are no longer reversed.
  * *🐛 Bugfixes*:
    * The moving section's end directions were rotated twice before the tangent term and the QC
      tangent check. They now follow the pose's linear part and are renormalised.
    * Dataset loading skips hidden files, such as the `._` copies macOS makes on some drives, which
      loaded as sections with no microtubules.

</details>

<details>
    <summary><b>1.5.0 (2026-06-09)</b></summary>

📊 Stitched output identical to 1.4.0; warp phase 28% faster on a large stack.

* **🧵 Stitcher:**
  * *✨ New*:
    * `--dev` flag: the terminal shows a short stage-by-stage summary by default and the full detail
      with `--dev`. `stitch_log.txt` always keeps the full detail.
  * *🔧 Changed*:
    * After a rescue or scale gate, only the changed interfaces are warped again; the warps are
      identical.
  * *🗑️ Removed*:
    * Research notes in production comments (`image_pose.py`, `contour_rotation.py`, `core.py`).
* **📦 General:**
  * *📝 Docs*:
    * README, `stitch/README.md` and `HOW_IT_WORKS.md` describe the image-driven coarse → fine
      default, the rescue, the tangent term, the jog cut and the Warp / Match Inspector.

</details>

<details>
    <summary><b>1.4.0 (2026-06-07)</b></summary>

* **🧵 Stitcher:**
  * *✨ New*:
    * The rescue also recovers a failed interface's anisotropic stretch, when it is above 5% and
      improves the match. The worst cut's matched share more than doubles, and its warp is now
      accepted.
    * Gentle tangent-continuity term in the fine warp (`--warp-tangent-weight`, default 0.4). One
      cut's mean tangent break fell by about 60%; it never newly rejects a warp.
    * Near-vertical pairs whose displacement is a local outlier are cut (`--cut-vertical-jog-rho`,
      default 2ρ).

</details>

<details>
    <summary><b>1.3.0 (2026-06-07)</b></summary>

* **🧵 Stitcher:**
  * *🐛 Bugfixes*:
    * Microtubules chain across an interface whose warp is rejected, as long as its matches are good
      (`InterfaceQC.chainable`). At the worst cut: from none to many connected filaments.
* **🔬 napari plugin:**
  * *✨ New*:
    * Warp / Match Inspector widget, fed by `pandorica stitch --save-inspect` (`stitch_inspect.npz`:
      matches, warp field, |curl| and QC for every interface).

</details>

<details>
    <summary><b>1.2.2 (2026-06-06)</b></summary>

* **🧵 Stitcher:**
  * *🐛 Bugfixes*:
    * An overfit image-coarse stretch no longer throws a section's far corner off. The committed
      affine is clamped to a physical band, and a microtubule scale gate (`gate_coarse_scale`) drops
      a scale that hurts the match. At one real cut the matched share rose by half and the corner
      error went to 0.

</details>

<details>
    <summary><b>1.2.1 (2026-06-06)</b></summary>

* **🧵 Stitcher:**
  * *🔧 Changed*:
    * The fine warp bootstraps its matches (match → warp → match again). Two weak cuts rose by 40%
      and 50% in their matched share. The rescue reads the first, single-pass match.
  * *🐛 Bugfixes*:
    * Microtubule-only exports no longer collapse into one plane: each section's thickness comes from
      its microtubules' Z-extent.

</details>

<details>
    <summary><b>1.2.0 (2026-06-05)</b></summary>

* **🧵 Stitcher:**
  * *🔧 Changed*:
    * `pandorica stitch` is image-driven coarse → fine: the image sets each section's pose
      (translation, rotation, anisotropic scale) for both volume and graph, and the microtubules fit
      only the residual warp. The microtubule pose solve remains for stacks without volumes.
    * Block-match windows scale with the face size, and the image-fill search radius rose from 16 to
      64 px. On a real stack the matched share rose from under half to about two thirds, and the
      image fill works at every cut (before: at almost none).
  * *✨ New*:
    * Anisotropic affine pose: the full 2 × 2 linear part (`L00`–`L11`) is carried end to end.
    * `register_warps_to_coarse` and `stitch_sections(coarse_poses=...)`.
  * *⏳ Deprecated*:
    * The microtubule global pose (`global_pose_refine`, `reconcile_image_mt`) runs only on stacks
      without volumes.

</details>

<details>
    <summary><b>1.1.6 (2026-06-05)</b></summary>

* **🧵 Stitcher:**
  * *🔧 Changed*:
    * The coarse rotation search runs its seeds in parallel, with identical results: about 4.5 times
      faster per cut, and the full microtubule solve about 3 times faster.
  * *✨ New*:
    * Live per-interface progress (`progress` callback; the CLI prints `[coarse]` and `[register]
      interface k/n`).

</details>

<details>
    <summary><b>1.1.5 (2026-06-04)</b></summary>

* **🧵 Stitcher:**
  * *✨ New*:
    * Cross-section filament chaining (`chain.py`): one connected spline per microtubule.
    * Image ↔ microtubule rotation cross-check (`reconcile_image_mt`) and a contour-based estimate.
    * Register time breakdown and progress lines for the cross-check.
  * *🔧 Changed*:
    * Image-pose stage rewritten, about 5× faster: confidence-weighted RANSAC rigid fit; the block
      matcher runs on threads.
  * *🐛 Bugfixes*:
    * `pandorica stitch` without arguments crashed; it now prints help.
* **🔬 napari plugin:**
  * *✨ New*:
    * Spatial-graph inspector for filtering filaments and joints.

</details>

<details>
    <summary><b>1.1.0 (2026-05-31)</b></summary>

* **🔬 napari plugin:**
  * *✨ New*:
    * Reader for `.am` files: spatial graphs open as connected paths, volumes as images.
    * `Browse files…` button to pick single files; spatial graphs render as splines by default.
* **🧵 Stitcher:**
  * *✨ New*:
    * `allow_scale` and `lambda_scale` on `run_stitch`; a live progress bar for the export warp.
  * *🗑️ Removed*:
    * Section flip support, prototyped and removed before release as too unreliable on real data.

</details>

<details>
    <summary><b>1.0.3 (2026-05-30)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Modules moved; only import paths change:
      * `pandorica.stitch.amira` → `pandorica.io.amira` (with `sort_tomogram_files`)
      * `pandorica.stitch._pointcloud` → `pandorica.utils.pointcloud`
      * `pandorica.stitch.io` → `pandorica.stitch.dataset`

</details>

<details>
    <summary><b>1.0.2 (2026-05-30)</b></summary>

* **💾 Amira I/O:**
  * *✨ New*:
    * Native AmiraMesh reading and writing of spatial graphs (ASCII and binary) and volumes,
      bit-equal with the `tardis_em` readers.
  * *🔧 Changed*:
    * Float values round-trip exactly (`%.17e` on write, float64 on read).
* **⌨️ CLI:**
  * *✨ New*:
    * `pandorica` console script; `pandorica stitch` flags come from the `run_stitch` signature.
    * `stitch_log.txt` header with version, citation and every setting.
* **📦 General:**
  * *🗑️ Removed*:
    * Runtime dependencies on `tardis_em` and `tardis_em_analysis` (`pc_median_dist` ported).
  * *📝 Docs*:
    * Citing prior work is a scholarly courtesy, not a licence requirement.

</details>

<details>
    <summary><b>1.0.0 (2026-05-30)</b></summary>

* **🧵 Stitcher:**
  * *✨ New*:
    * GPU chunk auto-sizing; a coarse warp grid (`warp_coarse_px=8`, about 21× faster export);
      `trim_to_mts` to fit the canvas to the microtubules.
* **📦 General:**
  * *🔧 Changed*:
    * PEP 621 `pyproject.toml`.

</details>

<details>
    <summary><b>Initial commit (2026-05-28)</b></summary>

* Forked from `tardis_em_analysis.serial_stitch` and relicensed under PolyForm Noncommercial 1.0.0.

</details>
