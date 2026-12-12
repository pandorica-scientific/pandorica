# Image fill: refuse a cut whose matches disagree — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an accepted image-fill warp whose image matches disagree with their neighbours is not applied (outcome "with disagreeing matches").

**Architecture:** a pure function `disagreeing_matches` in `match.py` flags matches (search-edge peaks, and the normalised median test after removing a robust affine fit); `image_residual_warps` calls it only when the guard accepted, with a tolerance stored in `FillSettings`.

**Tech Stack:** Python 3.11+, NumPy; pytest.

**Spec:** docs/superpowers/specs/2026-12-11-fill-disagreeing-matches-design.md

## Global Constraints

- Branch `release/1.11.0` (PR #48); base 61f15b4. Never merge; never push to main.
- No commit per task: one commit after the whole-branch review and its fixes (Robert's rule); a second after docs and clean-up. Messages end with the session's attribution lines.
- Plain English in code comments, log text and docs; no abbreviations where practical.
- Face pixels in `match.py`; tolerance 2 face pixels at 92.8 Å, scaled `2 * s` with `s = 92.8 / (d * px)`; `2.0` without a pixel size.
- k = 8 neighbours, threshold 3, search-edge rule `max(|dx|, |dy|) >= search - 0.5`.
- Outcome text exactly `"with disagreeing matches"`; summary order TOO_FEW, REFUSED, DISAGREE, NO_FACES, FACE_TOO_SMALL.
- Heavy outputs on `/Volumes/Home Drive/pandorica_data/scratch-workspace/`; scripts in `scratch-workspace/`.
- **Ruling (plan):** the affine step is skipped below 6 unique matches (the spec kept the first fit). Measured: with 4–5 matches the affine fit absorbs a 680 nm false match (score 0.5 and 2.7), the plain test scores it 31. Cost if wrong: a 4–5 match cut under a rotation of about 3° or more is refused.

## Review Focus

1. Image-only stacks (no microtubule anchors), where the fill is the only fine warp: a smooth field must not be refused — the image-only acceptance run (Task 3).
2. Collinear matches (one row of cells on a narrow face): the affine fit is rank-deficient; no crash, no flag for a uniform shift — test in Task 1.
3. A face barely larger than the minimum repeats grid cells: a false match must still be flagged — test in Task 1.
4. An uncalibrated stack (placeholder pixel size): the tolerance is the tuned 2.0, the test stays on — test in Task 1 (`fill_settings(None)`).
5. Very few matches (4–5): a false match must be flagged — test in Task 1.

---

### Task 1: `disagreeing_matches` and the tolerance setting

**Files:**
- Modify: `pandorica/stitch/match.py` (new function after `block_match`)
- Modify: `pandorica/stitch/image_warp.py` (`FillSettings.match_tolerance`, `fill_settings`, `describe`)
- Test: `tests/test_image_fill.py` (new section "disagreeing matches")

**Interfaces:**
- Produces: `disagreeing_matches(src: np.ndarray, dst: np.ndarray, *, search: float, tolerance: float, neighbours: int = 8, threshold: float = 3.0) -> np.ndarray` — bool array, one entry per input row (copies of a repeated source position share the first copy's flag); fewer than 2 unique positions → all False.
- Produces: `FillSettings.match_tolerance: float = 2.0` (last field, default keeps old constructors working); `fill_settings` sets `2.0 * s` (2.0 without a pixel size); `describe()` ends `..., 16 x 16 cells, match tolerance 1.8 pixels` (`{:.1f}`).

- [ ] **Step 1: Write the failing tests** (helper `_lattice(n_side, spacing, origin)` → grid points as float array):
  - `test_disagreeing_matches_flags_a_lone_false_match`: 7×7 lattice, spacing 60; d = (1.0, −0.5) plus seeded noise of σ 0.3; centre match d = (40, −30); `search=64, tolerance=2.0` → `np.flatnonzero(flags) == [centre index]`.
  - `test_disagreeing_matches_ignore_rotation_and_scale_of_sparse_matches`: 8 matches within 20 px of (100, 100) plus 1 isolated at (700, 700); d = (R − I)(src − c) for 3° and for scale 1.05 → no flag. (Without the affine step the isolated match scores about 12.)
  - `test_disagreeing_matches_flags_a_peak_on_the_search_edge`: 5×5 lattice, all d = 0 except one d = (3.0, 0) and one d = (2.4, 0); `search=3, tolerance=10.0` → only the first flagged.
  - `test_disagreeing_matches_tests_repeated_positions_once`: 6×6 lattice, d = 0; a false match d = (40, 30) whose row appears 3 times → all three copies flagged, nothing else.
  - `test_disagreeing_matches_few_matches`: 5 random points (seed 0) in [100, 900]², noise σ 0.3, one d = (55, −40) → it alone flagged; 4 points with a uniform shift (2, 2) → none.
  - `test_disagreeing_matches_collinear_uniform_shift`: 10 points on y = 50, d = (3, 1) each → none, no warning raised as error.
  - `test_fill_settings_match_tolerance`: `fill_settings(23.2).match_tolerance == 2.0`; `fill_settings(25.72).match_tolerance == pytest.approx(2 * 92.8 / 102.88)`; `fill_settings(None).match_tolerance == 2.0`; `"match tolerance 1.8 pixels" in fill_settings(25.72).describe()`.

- [ ] **Step 2: Run them; expect failures** — `ImportError`/`AttributeError` for the function and the field.
  Run: `.venv/bin/python -m pytest tests/test_image_fill.py -q -k "disagreeing or match_tolerance"`

- [ ] **Step 3: Implement.** In `disagreeing_matches`, in order: unique source rows (`np.unique(..., axis=0, return_index=True, return_inverse=True)`, keep first); edge flags from `d = dst - src`; if 6 or more unique, subtract a least-squares affine of `d` on `[x, y, 1]`, refit once without residuals above `3 * median` (keep all when the median is 0); neighbours by a distance matrix and `np.argsort(kind="stable")`, `k = min(neighbours, n - 1)`; per-component median; score as in the spec; flags = edge or score > threshold; map back through the inverse index. Use `np.linalg.lstsq(..., rcond=None)`.

- [ ] **Step 4: Run them; expect PASS**, then the whole file and `tests/test_stitch_core.py`.

### Task 2: the fill refuses an accepted warp with disagreeing matches

**Files:**
- Modify: `pandorica/stitch/image_warp.py` (`DISAGREE`, `__all__`, `FillResult` docstring and `summary`, `image_residual_warps`)
- Test: `tests/test_image_fill.py`

**Interfaces:**
- Consumes: `disagreeing_matches` and `FillSettings.match_tolerance` (Task 1).
- Produces: `DISAGREE = "with disagreeing matches"`; `image_residual_warps(..., disagreement_threshold: Optional[float] = 3.0)`; `None` = test off.

- [ ] **Step 1: Write the failing tests:**
  - `test_image_fill_disagreeing_matches_is_no_fill`: `block_match` → 36 grid matches over a 512 face with one d = (40, 30); `fit_guarded_warp` patched to return an accepted identity warp; capture the kwargs of `iw.disagreeing_matches` with a wrapper → `res.outcomes == [iw.DISAGREE]`, `res.warps[0].accepted is False`, captured `tolerance == res.settings.match_tolerance` and `search == res.settings.search`.
  - `test_image_fill_guard_refusal_is_not_tested`: same matches, guard refuses → `[iw.REFUSED]` and the wrapper was not called.
  - `test_image_fill_disagreement_test_can_be_turned_off`: same as the first with `disagreement_threshold=None` → `[iw.FILLED]`, accepted.
  - `test_fill_summary_counts_disagreeing_matches`: outcomes `[FILLED, REFUSED, REFUSED, DISAGREE]` → `"1/4 interfaces filled (2 refused by the guard, 1 with disagreeing matches)"`.
- [ ] **Step 2: Run; expect failures** (`AttributeError: DISAGREE`, unexpected keyword).
- [ ] **Step 3: Implement.** After `warp = fit_guarded_warp(...)`: if accepted and `disagreement_threshold is not None` and `disagreeing_matches(src, dst, search=st.search, tolerance=st.match_tolerance, threshold=disagreement_threshold).any()` → `no_fill(DISAGREE)`; `src, dst` are the image matches in face pixels (before `_dedupe` and before the anchors join). Docstring: one sentence on the test.
- [ ] **Step 4: Run; expect PASS**; then the full suite: `.venv/bin/python -m pytest -q -x -p no:cacheprovider > <workspace>/suite.txt; tail -3`.
  Expected: all pass (603 + the new tests), 3 skipped.

### Task 3: acceptance on the four stacks

**Files:** scripts only, in `scratch-workspace/fill-guard/`; outputs in `/Volumes/Home Drive/pandorica_data/scratch-workspace/fill-guard/`.

- [ ] **Step 1:** Run with images, CPU, downscale 2, working tree: curated (`amira_stitch_gt`), MaleMeiosis, FemalePN, Monopoles (as `exp012/run2.sh`). Expected log: FemalePN "2/4 interfaces filled" becomes "1/4 interfaces filled (2 refused by the guard, 1 with disagreeing matches)"; the other three logs' fill lines unchanged.
- [ ] **Step 2:** Compare volumes slice by slice and graphs point by point with EXP-012: `curated_img_fixed`, `MaleMeiosis_img_new`, `Monopoles_img_new`, `FemalePN_img_fixed`. Expected: curated, MaleMeiosis, Monopoles identical; FemalePN differs only in slices next to sec12->sec13.
- [ ] **Step 3:** Envelope offsets on FemalePN cut 4-5 (`exp012/envelope_check.py` pointed at the new run, strips `980 1180 1940 2060` and `820 960 1880 2010`). Expected: median absolute about 10 and 18 nm (the no-fill values).
- [ ] **Step 4:** Curated score: `pandorica score` on the new curated run. Expected F1 0.940.
- [ ] **Step 5:** Image-only: curated volumes linked into a folder without graphs; run the base (61f15b4, `git archive` into scratch) and the working tree. Expected: same fill outcomes; any change explained in the ledger.

### Task 4: whole-branch review, fixes, commit

- [ ] Review package from `git diff 61f15b4` (uncommitted work), fresh reviewer on the most capable model, Review Focus above verbatim.
- [ ] Critical and Important: one fix pass, each RED→GREEN, suite green. Minor → ledger.
- [ ] Code clean-up asked by Robert: dead code or stale comments in the touched modules, found by the review or the scan; behaviour unchanged, suite green.
- [ ] Commit (code and tests), push to `release/1.11.0`.

### Task 5: documentation, production scan, commit

- [ ] CHANGELOG 1.11.0 block: a 🐛 Fixed entry; replace the ⚠️ FemalePN note; outcome list; test count.
- [ ] New `docs/experiments/EXP-013-...md` (cause, test, margins, acceptance) and `index.yaml` entry; EXP-012 points to it for cut 4-5 and the corrected movement numbers.
- [ ] Fill outcome lists in `pandorica/stitch/README.md`, `HOW_IT_WORKS.md`, `docs/stitch-workflow.html`, `docs/stitch-map.html`, README; SDLC gitGraph.
- [ ] Production scan (stray prints, debug code, TODOs, secrets, private names) over the diff; commit; push; update PR #48 body.

### Task 6: scratch clean-up

- [ ] Inventory `scratch-workspace/` (repository) and the drive's `scratch-workspace/` with sizes; keep what docs, memory or open questions point to; delete finished experiment outputs; report what was kept and why.
