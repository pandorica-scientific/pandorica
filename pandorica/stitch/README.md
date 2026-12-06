<p align="center">
  <img alt="pandorica.stitch" src="../../resources/assets/pandorica-tile-512.png" width="120">
</p>

# `serial_stitch` — serial-section tomogram stitcher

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
solve** (coarse MT-endpoint rotation search → relative rigid fits → global pose
solve). It is self-contained (no napari / Qt) and runs headless on a workstation, a
Mac (MPS), or a CUDA box.

```python
from pandorica.stitch.cli import run_stitch
run_stitch("path/to/sections")          # writes <dir>/stitched_output/
```

---

## Data model and units

* A section is an `[N, 4]` spatial graph of `[id, x, y, z]` points (microtubule
  centerlines); the in-plane warp acts on `(x, y)`, while `id` and `z` pass
  through untouched.
* Coordinates are in **Å**. Gates that depend on how densely microtubules are
  sampled (search distances, outlier residuals, warp safety) are expressed in
  **ρ**, the median nearest-neighbour spacing between the boundary ends of a face
  (`pipeline/core.py`, `_endpoint_rho`), which keeps them **portable across voxel sizes**. Lengths that describe
  microtubule *geometry* are physical constants in Å: the boundary zone (100 nm),
  the direction window behind a tip (15–115 nm), and the join model's candidate
  radius (250 nm) and neighbour width (200 nm).
* Convention (**Z-up**): a section's *top face* = high-Z, *bottom face* = low-Z;
  the physically-adjacent pair across the gap between section *n* and *n+1* is
  `top(n) ↔ bottom(n+1)`.

## Method

Two coarse modes share the same fine-warp + QC machinery: **(a) image-coarse →
MT-fine** (default with volumes — the image coarse of step 7 is the *primary* pose
source and the MTs fit only the residual warp of step 5; the MT pose-solve of steps
1 & 4 does **not** run), and **(b) MT-pose solve** (the no-volume fallback — steps
1–4). Steps 2, 3, 6, 8 are shared. End to end, for a stack of *n* sections
(`pipeline/stitcher.py` → `pipeline/core.py`):

1. **Coarse rotation (per interface).** A *global* MT-endpoint rotation search
   sweeps θ ∈ [0, 360°) and takes the angle maximising the matched fraction,
   recovering large rotations including sign — where a local PCA seed cannot
   (`coarse/rotation_search.py`). A rigid **Coherent Point Drift** matcher
   (`coarse/cpd.py`) provides a decoy-robust, gate-free multi-seed search that
   recovers ±90° from a cold start. The search reports **degeneracy diagnostics**
   (peak margin, ±180° flip-ratio, PCA anisotropy, angular uniformity) so an
   ambiguous interface is *known* to be ambiguous.

2. **Sign resolution + ABSTAIN.** Bundled/symmetric endpoint constellations have
   a 180° flip ambiguity the point clouds can't resolve. The biological
   **anterior–posterior polarity** of the specimen — a signed, every-section
   density asymmetry (`coarse/ap_polarity.py`) — is used as the sign authority
   to pick the correct branch (`coarse/coarse_fusion.py`). When neither the MT
   search nor the A–P hint resolves an interface confidently, it **abstains**
   (is flagged) rather than silently mis-signing. A stack-wide **continuity**
   pass resolves a flagged interface toward the trend of the confident ones only
   when one of its branches clearly fits (`coarse/coarse_hybrid.py`).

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
     direction than across it (the ratio is learned, 1–4); offsets are measured
     against the neighbours' shared shift (a Gaussian-kernel average over 200 nm);
     and the 3D angle between the directions is half-normal. The *unrelated*
     component is the local density of candidates and the observed angle
     histogram. A continuation prior per face-distance bin (Beta-smoothed toward
     a starting curve) enters as each end's log-odds. Pairs are chosen by a
     maximum-weight assignment on the positive log likelihood ratios, so an end
     stays unmatched unless joining it is more likely than not.

   The search matcher reports the confidence record used by the rotation search and
   the rescue (match fraction, shift coherence); the decided joins feed the final
   warp, the QC certificate and the exported network.

4. **Relative rigid fit + global pose solve.** Each interface yields a relative
   rigid transform; absolute section poses come from a **global least-squares
   solve** (`transform/solver.py`, gauge-anchored at section 0) rather than
   greedy center-out chaining. Greedy chaining drifts — most damagingly in
   **scale**, which it multiplies section-to-section. The global solve adds a
   **scale→1 prior** and an optional **pose-smoothness prior** that couple the
   sections and beat greedy on accumulated drift.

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

6. **Verification + QC certificate.** Each interface gets a certificate
   (`pipeline/qc.py`) fusing the warp diffeomorphism gate and the matcher
   confidence, plus an **independent dense-intensity check** ("splines match,
   intensity verifies", `pipeline/intensity_qc.py`): the proposed rotation is
   applied to the moving boundary-face image and accepted only if it improves
   image agreement with the reference *and* beats the 180° flip. The gate is
   conservative — an interface is **accepted only if every gating check passes**,
   otherwise **flagged with reasons**, never silently stitched.

7. **Image-only fallback.** Sections without MT graphs are coarsely posed from
   image content alone (`image_pose.py`). Both rotation and translation come from one
   large-window block-match plus a **confidence-weighted RANSAC** rigid fit: each swept
   angle is block-matched onto the reference and a rigid transform (rotation +
   translation) is fitted on the most matchable cells, keeping the angle with the most
   weighted inlier **support** (a wrong 180° flip leaves few rigidly consistent cells, so
   its support collapses), and that angle carries its RANSAC pose. Cell **geometry**
   (`contour_rotation.py` — nuclear-envelope contour + organelle constellation) runs as
   an independent cross-check. An interface is **flagged for review** when the two 180°
   branches tie in weighted support (a central-disk NCC then breaks the tie, but the
   flag stays), when geometry disagrees, or when too few cells are rigid inliers to trust
   the shift (it then keeps a rotation-only rigid) — never silently committed.

   **Dual-chain cross-check (MT *and* volumes present).** When a stack has both MT
   graphs and volumes the same image path runs a *second* time, now as an independent
   check on the solved MT poses rather than a fallback (`reconcile_image_mt`). Per
   interface it keeps the MT pose **unless** the image disagrees and is the more certain
   side, deciding rotation and translation separately. **Rotation/sign:** agreement
   within tolerance keeps MT; on disagreement the sign-confident side wins (MT: QC-clean
   and not hybrid-flagged; image: shift-trusted and not branch-ambiguous), tie-broken by
   inlier fraction and defaulting to MT — the 180° sign is where the image RANSAC support
   is a strong independent vote. **Translation:** *gated on the image's own confidence* —
   if the image abstained across the gap the check stays silent (keeps MT, raises no
   flag), so a decorrelated gap can't inject noise; only a confident image shift that
   differs by more than a drift-scaled tolerance can override, and only when MT is itself
   weak or the image has the larger inlier fraction. A good MT result is therefore never
   made worse by a low-confidence image guess; genuine disagreements are **flagged for
   visual review**. The image and MT poses are compared in the same Å frame on *where
   each moves the shared face-centre point* (`_pose_center_shift`), so the comparison is
   invariant to how each side parametrised its translation.

8. **Volume export.** Solved poses (and the guarded warps) are applied
   slice-wise into a shared canvas with optional Z-blended warp and image-fill of
   MT-free regions (`stitch.py`, `transform/applier.py`, `image_warp.py`); GPU is
   auto-selected and memory-bounded (`accel.py`). Outputs: a stitched `.am`
   volume, a merged `*_spatialGraph.am`, and a detailed log.

   Three export kwargs (all surfaced as `run_stitch` and CLI flags) tune cost vs
   fidelity:

   | kwarg | default | what it does |
   |---|---|---|
   | `warp_coarse_px` | `8` | TPS displacement is sampled on an `(Hc/N) × (Wc/N)` coarse grid and bilinearly upsampled to canvas pixels (`_CanvasGrid`); the exact inverse of each slice's warp is solved on the same grid (`_SliceInverse`). The guarded TPS is smooth by construction, so sub-pixel error scales ~ `coarse_px² · field_curvature`. Set to `0` for full per-pixel RBF eval. ~21× faster on a full-res canvas. Applies to both the Z-blend and uniform-warp branches. |
   | `gpu_chunk` | `None` → auto | Z-slices per `grid_sample` call in `accel.warp_volume_torch`. `None` budgets ~50 % of free CUDA memory (`accel.auto_gpu_chunk`); MPS has no free-memory API so it falls back to 4. Hard-coded `4` left ~10× throughput on the table on 24 GB+ cards. |
   | `trim_to_mts` (+ `mt_pad_frac`) | `False` (5 %) | Sizes the canvas to the MT-bbox + padding (`_mt_bbox`) instead of every section's corners. Drops empty-corner pixels — warp + disk-write scale with output area. Opt-in: a no-MT or sparse-MT section's volume would lose pixels otherwise. Falls back to corner-bbox when no section has MTs. |

   All three are independent (any subset can be set), and the `Settings (full
   kwargs for reproduction)` block of `stitch_log.txt` records the values
   actually used, so a re-run with the same flags is exact.

## Coarse→fine specifics (the image-coarse default)

When volumes are present the global pose is the **image coarse** and the MTs add only
the residual. Each interface is handled in two stages (`pipeline/core.py`,
`_find_joins`):

```mermaid
flowchart TB
    E[Boundary ends of both faces<br/>tip within 100 nm, path-chord direction] --> P[Apply the image-coarse pose<br/>to the moving ends]
    P --> S1[Stage 1 · search<br/>match_sections → guarded TPS → re-match<br/>up to 6 passes, keep the best frame]
    S1 -->|search match fractions| R[Rescue / scale gate<br/>of the coarse pose]
    S1 -->|best frame| S2[Stage 2 · decide<br/>decide_joins → warp on the joins → decide_joins]
    S2 --> W[Refit one warp<br/>in the coarse frame]
    W --> Q[QC certificate<br/>diffeomorphism gate + decided-join confidence]
    Q --> C[Near-vertical jog cut]
    C --> X[Export: joins chain the networks]
```

Stage 1 is unchanged from earlier releases: it wants many pins for the warp. Stage 2
decides the joins in the frame stage 1 found, re-warps once on them and decides
again; the final warp, the QC and the exported joins all use stage 2. The alignment
checks read stage 1, on which they were tuned: the rotation rescue its *first* pass,
before any warp could mask a wrong rotation, and the scale gate and the rescue's stretch
recovery its best pass. The
graph-only path (no volumes) solves the poses from search matches as before, then
runs the same stage-2 decision in each interface's final frame.

A few further behaviours are specific to the image-coarse path:

* **Anisotropic stretch in the global pose.** The image coarse commits a per-axis
  `(sx, sy)` stretch (knife compression), not just a similarity — carried as an
  L-matrix through the global solve to the final per-section poses (`image_pose.py`,
  `transform/solver.py`). The per-section log prints one `scale = √det L`, which
  *summarises* the L-matrix; it does not flatten the anisotropy.
* **MT rotation rescue + anisotropy recovery.** On an interface where the image coarse
  rotation fails (the MT match collapses below the gate — e.g. a near-circular
  MT-bundle face with no nuclear contour to cross-check), the dense MTs re-estimate the
  rotation and, from the bootstrapped correspondences, the residual `(sx, sy)` — adopted
  only when it clearly beats the image's match (`rescue_coarse_poses`,
  `_rescue_relative`). A symmetric **scale-gate** drops an image stretch the MTs reject
  (rotation-only matches better), so neither can make an interface worse
  (`gate_coarse_scale`). Only the rescued/gated interfaces are re-warped — the rest are
  reused from the first pass, since their relative pose is invariant to the correction.
* **Chaining is decoupled from the warp.** Whether two sections are *connected* (their
  MT networks linked) is judged on **join quality** (`InterfaceQC.chainable`: coherent
  decided joins above the fraction gate), independent of whether the pixel warp passed its
  diffeomorphism gate. A too-twisty warp is rejected (that gap keeps the coarse
  alignment) without blocking a clean connection.
* **Gentle warp shaping.** The fine warp adds an optional **tangent-continuity** term
  (`warp_tangent_weight`) that nudges matched shallow-MT stubs to continue smoothly
  across the seam (minimises "stairs"), staying subordinate to the diffeomorphism
  guard; and a **near-vertical jog cut** (`cut_vertical_jog_rho`) that drops a
  near-vertical pair whose residual displacement is a local outlier (a wrong join
  that has no reliable in-plane direction to judge it by).

**Measured accuracy.** On a curated five-section stack (an Amira Serial Section
Aligner stitch, expert-reviewed; 1,226 joins) the image-coarse path in 1.7.0 reaches
recall 0.976, precision 0.900 and F1 0.937 (1.6.1: 0.970 / 0.894 / 0.930; 1.6.0:
0.958 / 0.900 / 0.928, which cut 26 decided joins at export; 1.5.0: 0.749 / 0.829 /
0.787); wrong-partner joins fall from 82 (1.5.0) to 1, and 124 of the 133 joins outside
the curation go to pieces the curator deleted. The graph-only path reached F1 0.936 on
1.6.1 (1.5.0 matcher: 0.574); it has not been measured again on 1.7.0.
Learned along/across slack ratios on that stack: 1.2–2.7.

**Inspecting a run.** `run_stitch(..., save_inspect=True)` (CLI `--save-inspect`) writes
`stitch_inspect.npz` — per-interface MT match lines, the warp field, `|curl|`, and QC —
which the napari **Warp / Match Inspector** overlays without re-running the stitch.

## Module map

```
cli              headless run_stitch orchestration + reporting
io               dataset discovery / loading (Dataset, load_dataset)
stitch           result accessors + stitched-output export
inspect          per-interface match + warp bundle for the napari inspector (--save-inspect)
image_pose       image-coarse poses (primary with volumes; sole pose source with no MTs)
contour_rotation image-only rotation cross-check (nuclear contour + organelle constellation)
image_warp       image-fill residual warps for MT-free regions
geometry         pose <-> pixel math
match            image block-matching metrics (multiprocessing-safe)
accel            GPU/CPU device selection, memory-capped warp
coarse/          rotation search (CPD, sweep, A–P polarity, fusion, hybrid)
matching/        boundary ends (mt_endpoints), search matcher + join decision (matcher)
transform/       rigid solve, guarded TPS warp, slice applier, scale, diagnostics
pipeline/        registration core, serial-section orchestrator, QC + verification
```

## Related work

`serial_stitch` is a from-scratch Python reimplementation in the serial-section
EM lineage; it does not include code from any of the projects listed below.
Each entry combines the citation with what `serial_stitch` does differently.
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
corrects); `serial_stitch` automates that workflow.

| | SerialSectionAligner (Amira rigid-MLS) | `serial_stitch` |
|---|---|---|
| Deformation | rigid Moving Least Squares — can fold/swirl ("whirlpools") | regularised TPS guarded by `det J ≥ ε ∧ \|curl\| ≤ Ω`; unsafe fields rejected, never applied |
| Thresholds | hard-coded pixel constants | sampling gates in **ρ** (median end spacing) → voxel-size portable; microtubule geometry in physical Å |
| Bad correspondences | clustered/duplicate matches triggered whirlpools | explicit outlier/duplicate rejection before warping |
| Which ends join | operator decides | per-interface mixture model (same microtubule vs unrelated end); ends may stay unmatched |
| Section poses | greedy chaining → exponential scale drift | global least-squares solve with scale→1 + smoothness priors |
| Coarse rotation | local seed; large/ambiguous rotations missed | global endpoint search + rigid CPD with degeneracy diagnostics |
| Sign ambiguity | resolved implicitly / can mis-stitch | biological A–P-polarity authority + ABSTAIN (never silently mis-signs) |
| Trust | operator review | per-interface QC certificate + independent dense-intensity verification |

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
`serial_stitch` adds an MT-graph prior (biology-aware, not only image-driven),
a global pose solve instead of per-section chaining, a regularised TPS warp
guarded by the diffeomorphism invariant (rather than rigid + linear stretch),
A–P-polarity as sign authority, and ABSTAIN + per-interface QC instead of
relying on operator review in `midas`.

### Contemporary Python sibling — msemalign

Watkins, Jelli & Briggman, *"msemalign: a pipeline for serial section
multibeam scanning electron microscopy volume alignment,"* *Frontiers in
Neuroscience* (2023),
[doi:10.3389/fnins.2023.1281098](https://doi.org/10.3389/fnins.2023.1281098)
— [`mpinb/msemalign`](https://github.com/mpinb/msemalign). License: GPL-3.0.

The most prominent contemporary Python serial-section aligner. Image-only,
petabyte-scale mSEM — different EM modality and scale from `serial_stitch`'s
tomograms. Shares the "register then refine" structure; does not address the
rotational sign degeneracies that motivate `serial_stitch`'s A–P-polarity
and ABSTAIN machinery, since those don't arise in mSEM imaging the same way.

### napari-EM precedent — Okapi-EM

Perdigão, Ho, Cheng, Yee, Glen, Wu, Grange, Dumoux, Basham & Darrow,
*"Okapi-EM: A napari plugin for processing and analyzing cryogenic serial
focused ion beam/scanning electron microscopy images,"* *Biological Imaging*
**3**, e9 (2023),
[doi:10.1017/S2633903X23000119](https://doi.org/10.1017/S2633903X23000119) —
[`rosalindfranklininstitute/okapi-em`](https://github.com/rosalindfranklininstitute/okapi-em).
License: Apache-2.0.

Closest napari-EM precedent for `pandorica.napari`. Handles cryo-FIB/SEM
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
- **scipy primitives** — `optimize.least_squares` (global pose solve),
  `optimize.linear_sum_assignment` (Hungarian matching), `ndimage`
  (resampling).

## Future work

- [ ] **Tune A–P-polarity on real EM volumes** — the density definition
  (`dense_is_dark`), frame/nucleus masking, and low-pass scale in
  `coarse/ap_polarity.py` are still calibrated on limited data and need
  validation across stains/contrasts.
- [ ] **Resolve flagged interfaces beyond ABSTAIN** — add a stronger sign
  authority and/or an operator-assisted path so a genuinely ambiguous large
  rotation is corrected, not just flagged.
- [ ] **Large-rotation canvas efficiency** — a genuine large inter-section
  rotation (e.g. ~90°, when tomograms are mounted/imaged rotated) is *correct*,
  but it produces a large, partly-empty output canvas. This is **not** an error to
  guard against — large rotations are often real. The streaming export already
  keeps RAM bounded; the remaining cost (disk + warp time over empty regions)
  could be cut by allocating/writing only the occupied canvas tiles instead of the
  full bounding box.
- [ ] **Loop-closure / multi-gap MT constraints** — the global pose solve
  currently decouples per interface (no shared landmarks across gaps); coupling
  MTs that span multiple sections would let the solve do more than priors.
- [x] **Stream volume writing** — the warp output streams to raw temps via
  `f.write` and the `.am` is assembled with `to_am_streamed` (`copyfileobj`), so
  the full stitched volume is never held in RAM (export peak ~3.5 GB at full res,
  down from ~11 GB). The remaining peak is the input section volume (loaded whole)
  + canvas grids — see "lazy input slabs" below.
- [ ] **Lazy input slabs** — load each section volume in Z-slabs aligned to the
  warp chunk instead of the whole multi-GB volume up front, removing the
  input-volume term from peak memory.
- [x] **Image-only fallback rotation** — recover rotation from cell *geometry*
  instead of dense intensity (`contour_rotation.py`): the nuclear-envelope contour
  gives the magnitude (≈5–13° of the MT truth on FemalePN, where the old NCC search
  was wrong by 120–170°), and the organelle constellation votes on the 180° sign.
  The sign vote is weak on near-circular faces, so weak-flip interfaces are **flagged
  for review**, never silently committed. (Tuning the flip vote / segmentation across
  more specimens remains open.) Rotation is now chosen primarily by a confidence-weighted
  RANSAC rigid fit (max weighted inlier support) over the block-match sweep in
  `image_pose.py`; this geometry estimate is kept as the independent cross-check (the
  review flag) — on abstain the RANSAC rotation is retained and only the shift is dropped.
- [ ] **Broader validation** — exercise across more datasets, voxel sizes, and
  section counts; expand the regression suite with real-data fixtures. One
  curated ground truth exists (see *Measured accuracy*); more are needed.
- [ ] **Automatic end classification** — read from the image whether a tip is a
  real microtubule end (open or flared) or a cut end, and feed it to the join
  decision as evidence. Needs more labelled examples first.
