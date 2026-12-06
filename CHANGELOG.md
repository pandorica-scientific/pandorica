# Changelog

All notable changes to pandorica, newest first. Click a version to open it. Versions follow
[Semantic Versioning](https://semver.org/).

📊 measured result · ✨ new · 🔧 changed · 🐛 fixed · 🗑️ removed · ⏳ deprecated · ⚠️ known issue · 📝 docs

<!-- Unreleased changes go in a block like the ones below, with the summary <b>Unreleased</b>,
     above the newest release. At release, rename it to <b>X.Y.Z (YYYY-MM-DD)</b>: CI publishes a
     version only if its block is here, and uses the block as the GitHub release notes. -->

<details open>
    <summary><b>1.7.0 (2026-12-06)</b></summary>

📊 The stitched volume now lies on the stitched microtubules: on four stacks 99% of microtubule points
are within 0.08 px of the graph (1.6.1: up to 6.6 px, worst 21.6 px). Curated joins: F1 0.930 → 0.937,
wrong-partner joins 6 → 1.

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
      BoundingBox Z-origin (0–186 Å on the curated and MaleMeiosis stacks).
    * The warp guard missed folds between close matches that disagree (1.6.1 accepted 3 folding warps
      on Monopoles). It now also checks det J and curl at every match and on their Delaunay mesh.
    * The image coarse stretch depended on the random seed: only 11–14% of its matches are right, and
      300 fixed tries often drew no clean sample. The fit now draws as many as a 99.9% chance of a
      clean sample needs (up to 30,000), so the stretch varies by at most 0.04 across seeds. Monopoles
      pose error against the hand-recorded poses: median 501 → 422 Å, worst 1,176 → 831 Å.
  * *⚠️ Known issues*:
    * FemalePN sec11→sec12 is 1,861 Å from its hand-recorded pose (1.6.1: 939 Å).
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
      edge field). It cut 266 decided joins on four stacks, none of them wrong on the curated stack.
      Every decided join is now one continuous filament. The napari inspector still reads `WasSplit`
      from older files.

</details>

<details>
    <summary><b>1.6.0 (2026-12-05)</b></summary>

📊 First release measured against a curated ground truth (a 5-section Amira stitch, 1,226 joins after
expert review): F1 0.787 → 0.928, wrong-partner joins 82 → 6; graph-only path F1 0.574 → 0.936.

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
    * Dataset loading skips hidden files, such as the macOS `._` copies on external drives, which
      loaded as sections with no microtubules.

</details>

<details>
    <summary><b>1.5.0 (2026-06-09)</b></summary>

📊 Stitched output identical to 1.4.0; warp phase 463.6 s → 332.0 s (−28%) on an 11-section stack.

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
      improves the match. Worst interface: 37% → 83% matched, and its warp is now accepted.
    * Gentle tangent-continuity term in the fine warp (`--warp-tangent-weight`, default 0.4). One
      interface's mean tangent break fell from 10.6° to 4.4°; it never newly rejects a warp.
    * Near-vertical pairs whose displacement is a local outlier are cut (`--cut-vertical-jog-rho`,
      default 2ρ).

</details>

<details>
    <summary><b>1.3.0 (2026-06-07)</b></summary>

* **🧵 Stitcher:**
  * *🐛 Bugfixes*:
    * Microtubules chain across an interface whose warp is rejected, as long as its matches are good
      (`InterfaceQC.chainable`). Worst interface: 0 → 759 connected filaments.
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
      a scale that hurts the match. One real interface: 49% → 76% matched, corner error ~5,200 Å → 0.

</details>

<details>
    <summary><b>1.2.1 (2026-06-06)</b></summary>

* **🧵 Stitcher:**
  * *🔧 Changed*:
    * The fine warp bootstraps its matches (match → warp → match again). Two weak interfaces rose
      from 35% → 49% and 42% → 63% matched. The rescue reads the first, single-pass match.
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
      64 px. On a real stack: 26–43% → 60–68% matched, image fill on 4 of 4 interfaces (was ~0).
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
    * The coarse rotation search runs its seeds in parallel, with identical results: 33.2 → 7.3 s per
      interface, full microtubule solve 391 → 134 s.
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
