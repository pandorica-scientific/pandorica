# Depth-Slope Term (pandorica 1.10.0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The join decision predicts the offset along a tilted microtubule as a fitted fraction of `tan(tilt) × tip depth`, reports the fraction it applied, and ships as 1.10.0 if it beats 1.9.0 on counts.

**Architecture:** One new fitted parameter (`slope`) inside the existing expectation-maximisation of `matcher._continuation_log_ratio`, estimated by a small pure helper from the pairs the model takes for joins. It stays 0 until enough pairs determine it and is then used to the last round. `decide_joins` reports it in `confidence`; the export writes it to `stitch_record.json` and the joints lines of the log.

**Tech Stack:** Python 3.11+, NumPy, SciPy (`linear_sum_assignment`), pytest, black (line length 100), flake8.

**Spec:** `docs/superpowers/specs/2026-12-09-depth-slope-term-design.md`

Revised 2026-12-09 after two reviews (`scratch-workspace/item3/duck-plan-review-model.md`, `duck-plan-review-plan.md`).

## Global Constraints

- No Git commit, push or pull request. Robert makes all commits. Review works from the working tree against `ac3ea21` (`git diff ac3ea21` plus `git status` for new files).
- Branch `release/1.10.0` (local). `docs/superpowers/` stays untracked.
- Lengths in Å. Plain English in docstrings and docs; spell out an abbreviation at first use.
- Constants, verbatim: `_REACH_MAX_TAN = 6.0`, `_SLOPE_BOUNDS = (0.0, 1.0)`, `_SLOPE_MIN_RESP = 0.5`, `_SLOPE_MAX_SE = 0.25`, `_SLOPE_MIN_PAIRS = 20.0`.
- The slope is 0 until a round finds it determined, and is then fitted in every remaining round. If no round finds it determined, the output of `_continuation_log_ratio` is bit-identical to 1.9.0's.
- No other behaviour changes: the search matcher, warp, QC, chaining and the meaning of existing record keys stay as they are.
- Docs must not call the term general, call the slope a property of a stack, or say the effect is absent on FemalePN (it is undetermined there).
- Heavy outputs go to `/Volumes/Home Drive/pandorica_data/scratch-workspace/item3/final/` (`$F`); scripts to `scratch-workspace/item3/` (`$S`). `$D` is `/Volumes/Home Drive/pandorica_data/scratch-workspace/item3`; `$TRUTH` is `/Volumes/Home Drive/pandorica_data/scratch-workspace/amira-gt/truth_reviewed_2026-12-05.json`.
- Tests: `.venv/bin/python -m pytest -q`. Lint, as CI: `.venv/bin/black --check pandorica tests scripts && .venv/bin/flake8 pandorica tests scripts`.

## Review Focus

1. **Every joined tip on its face** (`zgap` 0): only unrelated candidates carry reach. Expected: slope exactly 0 and the 1.9.0 decision. Unit tests in Task 1 (helper level and interface level); real gaps in Task 4 Step 3.
2. **Few pairs carry the evidence** (a sparse gap, one deep strongly tilted pair): expected slope exactly 0. Helper tests in Task 1; FemalePN in Task 4.
3. **A direction lying in the section plane** (z component near 0): no division by zero, finite results. Test in Task 1. The cap's value is not unit-tested; its effect is measured (spec, variants table).
4. **A stack with little or no effect** (Monopoles, FemalePN): the term must not widen what is accepted. Task 4 Steps 7 and 8.
5. **Readers of `stitch_record.json`**: `score` must read a record with and without `join_fit`. Test in Task 2.

---

### Task 1: The depth-slope term in the join decision

**Files:**
- Modify: `pandorica/stitch/matching/matcher.py` (constants after `_NEIGHBOUR_START`; new `_depth_slope`; `_continuation_log_ratio` and its `:return:` line; `decide_joins`; module docstring)
- Test: `tests/test_matcher.py`

**Interfaces:**
- Produces: `_depth_slope(reach, along, weight, ratio) -> (fitted: float, determined: bool)`; `_continuation_log_ratio(...) -> (log_ratio, along_ratio, depth_slope)`; `decide_joins(...)[3]["depth_slope"]: float` (absent, like `along_ratio`, when a side has no ends).

- [ ] **Step 1: Give the synthetic interface a depth effect.** In `_interface` add `depth_slope=0.0` and `tilt_deg=(10.0, 35.0)`. Leave the `off = …` line and the `shift` lines where they are; after them draw `zgap_ref`, the moving direction and `zgap_mov` into local variables, in that order; then `off = off + u * depth_slope * np.tan(tilt) * (zgap_ref + zgap_mov)`; then build the two dicts. Check: with default arguments the helper returns the same ends as before the edit (compare against the tracked file for seeds 0–3 in a scratch script).

- [ ] **Step 2: Write the failing tests.**

```python
def _pairs(n, seed=0, slope=0.6, noise=40.0):
    rng = np.random.default_rng(seed)
    reach = rng.uniform(50.0, 600.0, n)
    return reach, slope * reach + rng.normal(0.0, noise, n), np.full(n, 1.0 / 40.0**2)


def test_depth_slope_recovers_a_planted_slope():
    fitted, determined = mt._depth_slope(*_pairs(200), ratio=1.0)
    assert determined and fitted == pytest.approx(0.6, abs=0.03)


@pytest.mark.parametrize("planted, want", [(-0.5, 0.0), (2.0, 1.0)])
def test_depth_slope_is_clipped_to_its_bounds(planted, want):
    assert mt._depth_slope(*_pairs(200, slope=planted), ratio=1.0)[0] == want


def test_depth_slope_needs_more_than_a_few_pairs_with_reach():
    reach, along, weight = _pairs(5, slope=1.0)
    reach, along = np.r_[np.zeros(100), reach], np.r_[np.zeros(100), along]
    assert not mt._depth_slope(reach, along, np.full(105, weight[0]), ratio=1.0)[1]


def test_depth_slope_needs_enough_lever():
    reach, along, weight = _pairs(200)
    assert not mt._depth_slope(reach * 1e-3, along * 1e-3, weight, ratio=1.0)[1]


def test_depth_slope_without_lever_is_zero_and_undetermined():
    assert mt._depth_slope(np.zeros(50), np.ones(50), np.ones(50), ratio=2.0) == (0.0, False)
    assert mt._depth_slope(np.zeros(0), np.zeros(0), np.zeros(0), ratio=2.0) == (0.0, False)


_DEEP = dict(side=50.0, along=50.0, cont_zgap=(0.0, 400.0))


@pytest.mark.parametrize("true_slope, lo, hi", [(0.6, 0.45, 0.75), (1.0, 0.85, 1.0)])
def test_decide_joins_fits_the_depth_slope(true_slope, lo, hi):
    # Tips up to 40 nm below each face: a tilted microtubule's partner lies further along it.
    ref, mov = _interface(seed=1, depth_slope=true_slope, **_DEEP)
    *_, conf, id_pairs = mt.decide_joins(ref, mov, rho=500.0)
    true, false = _true_false(id_pairs)
    assert lo <= conf["depth_slope"] <= hi
    assert true >= 76 and false <= 3
    assert conf["along_ratio"] <= 1.6  # the offset is explained, not counted as slack


def test_decide_joins_depth_slope_stays_small_without_a_depth_effect():
    ref, mov = _interface(seed=1, **_DEEP)
    assert mt.decide_joins(ref, mov, rho=500.0)[3]["depth_slope"] <= 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cont_zgap=(0.0, 0.0), depth_slope=1.0),  # every continuing tip on its face
        dict(n_cont=8, n_end=4, cont_zgap=(0.0, 400.0), depth_slope=1.0),  # too few pairs
        dict(tilt_deg=(0.0, 5.0), cont_zgap=(0.0, 400.0), depth_slope=1.0),  # no in-plane direction
    ],
)
@pytest.mark.parametrize("seed", [2, 16])
def test_decide_joins_undetermined_depth_slope_changes_nothing(kwargs, seed, monkeypatch):
    ref, mov = _interface(seed=seed, **kwargs)
    *_, conf, got = mt.decide_joins(ref, mov, rho=500.0)
    monkeypatch.setattr(mt, "_SLOPE_BOUNDS", (0.0, 0.0))  # the term disabled
    assert conf["depth_slope"] == 0.0 and got == mt.decide_joins(ref, mov, rho=500.0)[4]


def test_decide_joins_with_directions_in_the_section_plane():
    # A direction with no z component: the tilt's tangent is capped, nothing divides by zero.
    ref, mov = _interface(seed=0, depth_slope=0.5, **_DEEP)
    for e in ref[:10] + mov[:10]:
        e["dir"] = _unit(np.r_[e["dir"][:2], 0.0])
    *_, conf, id_pairs = mt.decide_joins(ref, mov, rho=500.0)
    assert 0.0 <= conf["depth_slope"] <= 1.0  # not a not-a-number
    assert _true_false(id_pairs)[0] >= 75
```

- [ ] **Step 3: Run them and see them fail.** `.venv/bin/python -m pytest tests/test_matcher.py -q -k "depth_slope or section_plane"` → all fail (`AttributeError: … '_depth_slope'` for the helper tests, `KeyError: 'depth_slope'` for the others). `-k "decide_joins and not depth_slope and not section_plane"` → 11 passed.

- [ ] **Step 4: Implement.**

`_depth_slope(reach, along, weight, ratio)`: `lever = weight * reach**2`; `total = lever.sum()`; no lever → `(0.0, False)`; `fitted = clip((weight * reach * along).sum() / total, *_SLOPE_BOUNDS)`; `determined = ratio / sqrt(total) < _SLOPE_MAX_SE and total**2 / (lever**2).sum() >= _SLOPE_MIN_PAIRS`. It reads `_SLOPE_BOUNDS` at call time (the tests patch it).

In `_continuation_log_ratio`:
- name the raw offset `disp_raw`; `disp0 = disp_raw`; `reach = where(tilted, minimum(md_norm / maximum(|mean z direction|, 1e-3), _REACH_MAX_TAN) * depth, 0.0)`; `slope, use_slope = 0.0, False`; `shift = zeros((n, 2))` before the loop;
- in the loop, after the responsibilities and before the neighbour-shift block, for `it >= 1`:

```python
i, j = np.nonzero(cand & tilted & (resp >= _SLOPE_MIN_RESP))
var = s0**2 + (kappa * depth[i, j]) ** 2
weight = resp[i, j] * (nu + 2) / (nu + dist[i, j] ** 2 / var) / var
along = ((disp_raw[i, j] - shift[i]) * along_unit[i, j]).sum(1)
fitted, determined = _depth_slope(reach[i, j], along, weight, ratio)
use_slope = use_slope or determined
if use_slope:
    slope = fitted
    disp0 = disp_raw - slope * reach[..., None] * along_unit
```

- leave the neighbour-shift block as it is (it reads `disp0`) and add `else: disp = disp0`;
- both `return` statements gain the slope (`0.0` in the early return); the `:return:` line lists three values.

`decide_joins` unpacks three values and sets `out[3]["depth_slope"]`; its docstring names it and says the two fitted values are absent when a side has no ends. The module docstring's offset bullet gains: what the term predicts; that the fraction is fitted per interface (0–1) from the pairs the model takes for joins; and that it stays 0 unless at least 20 pairs' worth of evidence determines it.

- [ ] **Step 5: Run the tests.** `.venv/bin/python -m pytest tests/test_matcher.py -q` → all pass, the existing `decide_joins` tests with their thresholds unchanged. Then over seeds 0–19 in a scratch script, check the margins of the new thresholds and tighten or loosen any that sit within 20% of a bound.

- [ ] **Step 6: Whole suite and linters** (Global Constraints). Expect 300 passed and 3 skipped before this plan, plus the new tests.

### Task 2: The fitted values in the record and the log

**Files:**
- Modify: `pandorica/stitch/stitch.py` (`interface_rows`, `export_stitched`, `write_stitch_record`), `pandorica/stitch/cli.py` (joints line near 394; `chain_fit` next to `chain_pairs`; the `export_stitched` call)
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `iface.confidence["along_ratio"]`, `iface.confidence["depth_slope"]` (Task 1).
- Produces: `export_stitched(..., interface_join_fit: Optional[Sequence[Optional[Dict[str, float]]]] = None)` (last argument; length `n - 1` when given; passed to the record whether or not the graph is chained); `write_stitch_record(path, dataset, poses, interface_id_pairs=None, interface_accepted=None, interface_join_fit=None)`; an interface entry carries `"join_fit": {key: float}` when its dict is non-empty; `interface_rows` rows carry `along_ratio` and `depth_slope` (`nan` when the interface has none).

- [ ] **Step 1: Write the failing tests** (next to `test_export_writes_record_with_edge_ends`).

```python
@pytest.mark.parametrize(
    "fit, want",
    [
        ([{"along_ratio": np.float32(2.5), "depth_slope": 0.25}], {"along_ratio": 2.5, "depth_slope": 0.25}),
        ([{}], None),
        ([None], None),
    ],
)
def test_record_carries_the_join_fit_when_given(tmp_path, fit, want):
    ds = _two_sections(tmp_path)
    export_stitched(
        ds,
        [make_pose(), make_pose()],
        str(tmp_path / "out"),
        write_volume=False,
        interface_id_pairs=[[(0, 0, 0.1), (1, 1, 0.2)]],
        interface_accepted=[True],
        interface_join_fit=fit,
    )
    record = sc.load_record(str(tmp_path / "out"))
    assert record["interfaces"][0].get("join_fit") == want
    truth = sc.Truth(joins={(0, 0, 1, 0, 0), (0, 1, 0, 1, 1)})
    assert sc.score(record, truth)["correct"] == 2
```

(wrap the long parametrize line as black does) and in `test_export_writes_record_with_edge_ends` add `assert "join_fit" not in record["interfaces"][0]`. Check `sc.Truth`'s constructor and `sc.score`'s result keys before writing; use what they are.

- [ ] **Step 2: Run and see them fail.** `.venv/bin/python -m pytest tests/test_score.py -q -k "join_fit or edge_ends"` → 3 failed (`TypeError: … unexpected keyword argument 'interface_join_fit'`), 1 passed.

- [ ] **Step 3: Implement.** As the Interfaces block says. `export_stitched` asserts the length next to its assert on `poses`. `write_stitch_record`'s docstring names the key and says it is the last decision round's fit and is present for unchained interfaces too. In `cli.py`: `chain_fit = None` once before the branch that builds `chain_pairs`; in that branch `chain_fit = [{key: float(iface.confidence[key]) for key in ("along_ratio", "depth_slope") if key in iface.confidence} for iface in result.base.interfaces]`; pass `interface_join_fit=chain_fit`; the dense joints line gains `along={row['along_ratio']:.2f}  depth_slope={row['depth_slope']:.2f}` after `match=`.

- [ ] **Step 4: Tests, suite, linters.**

### Task 3: Version

- [ ] `pandorica/_version.py`: `version = "1.10.0"`. Run `.venv/bin/python scripts/sync_version.py` (exit code 1 with "Updated …" is the expected result when it rewrites), then `--check` (exit 0). `CITATION.cff`: `date-released: "2026-12-09"`.

### Task 4: Final test against 1.9.0

**Files (scratch):** `$S/final_identity.py`, `$S/final_frames.py`, `$S/final_compare.py`, `$S/run_compare.sh` (exist); create `$S/run_pinned.py` (sets `matcher._SLOPE_BOUNDS = (0.0, 0.0)`, then runs `pandorica stitch` with the arguments after `--`), `$S/final_onface.py`, `$S/final_spread.py`.

Baselines: `$D/before/{curated,femalepn,malemeiosis,monopoles}` (the 1.9.0 code; their records say 1.8.1 because they predate the version bump; same joins as the 1.9.0 rerun `$D/kill2/curated_plain_w1`). `run_compare.sh` uses `--workers 8`; joins do not depend on it.

- [ ] **Step 0: Code identity.** `shasum pandorica/stitch/matching/matcher.py pandorica/stitch/stitch.py pandorica/stitch/cli.py > $F/code.sha`. If any of the three changes later, rerun Steps 1, 2 and 4.
- [ ] **Step 1: Suite and linters**, and the three data tests: `PANDORICA_TEST_DATA="/Volumes/Home Drive/pandorica_data/C.elegans_FemalePN" .venv/bin/python -m pytest -q`.
- [ ] **Step 2: Slope pinned to 0.** `final_identity.py curated malemeiosis femalepn monopoles` → "ALL IDENTICAL" (22 gaps). `run_pinned.py -- --input-dir "/Volumes/Home Drive/pandorica_data/amira_stitch_gt" --output-dir $F/curated_pinned --downscale 2 --workers 1`, then `final_compare.py $D/before/curated $F/curated_pinned` → gained 0, lost 0.
- [ ] **Step 3: Tips on the face.** `final_onface.py NAME…`: per captured gap, set `zgap` to 0 for every end 1.9.0 joins; the new score must equal 1.9.0's on that input (`np.array_equal`) and report slope 0. Gate: all gaps.
- [ ] **Step 4: Curated, full pipeline.** `run_compare.sh final curated`; `final_compare.py $D/before/curated $F/curated $TRUTH`; `.venv/bin/pandorica score $F/curated $TRUTH` for recall and precision. Gate: correct ≥ 1,201, false ≤ 9, at most 3 correct joins lost. Expected 1,207 / 6 / 0.
- [ ] **Step 5: Curated, graph-only.** Input `/Volumes/Home Drive/pandorica_data/scratch-workspace/score-check/curated_graphs_only`. Run pinned (`$F/curated_graph_pinned`) and as shipped (`$F/curated_graph`); score both. Gate: correct joins of the shipped run not below the pinned run's. Also compare the pinned run with `/Volumes/Home Drive/pandorica_data/scratch-workspace/release-1.8.0/curated_graph` (report).
- [ ] **Step 6: The other three stacks, full pipeline.** `run_compare.sh final "femalepn malemeiosis monopoles"`; `final_compare.py` against `$D/before/`. Gate: every interface chained before is chained; `warp_ok` and `qc_ok` in the joints lines of `stitch_log.txt` unchanged. Report joins gained and lost, `join_fit`, and the `mt-warp` stage time and peak from `memory.json`.
- [ ] **Step 7: Along spread.** `final_spread.py NAME…`: on 1.9.0's own joins per captured gap, the robust spread (1.4826 × median absolute value) of the along offset of tilted joins before and after subtracting `slope × reach` with the shipped slope. Gate: not larger after, on every gap where the slope is not 0.
- [ ] **Step 8: Decoy joins.** `final_frames.py shipped NAME 10` for the four stacks (extend it to print the paired differences). Gate per stack: mean of (shipped − 1.9.0) ≤ 2 × sample standard deviation of the differences ÷ √draws; where every difference is 0, any increase fails. This guards only against a wider acceptance region.
- [ ] **Step 9: Cost.** Time and peak memory per call, 1.9.0 against shipped, on one gap per stack (best of 3). Report.
- [ ] **Stop rule.** If any gate of Steps 1–8 fails: stop, report the numbers, change nothing to pass.

### Task 5: Changelog and docs, with the measured numbers

Every place that states the curated numbers or describes the join decision:

| File | What changes |
|---|---|
| `CHANGELOG.md` | fold the 1.9.0 block (`<details>`); new `<details open>` block `1.10.0 (2026-12-09)` above it, summary indented four spaces, no nested `</details>`: 📊 headline with the measured counts (say that precision does not rise because more joins go to pieces the curator deleted), 🧵 Stitcher ✨ New (the term; `confidence["depth_slope"]`; `join_fit`; the log line), 🔧 Changed (`_continuation_log_ratio` returns three values), 📝 Docs (EXP-009) |
| `README.md:12–13` | status line: date, version, the new share of curated joins found and F1 |
| `pandorica/stitch/README.md` | join-decision bullet (85–98); measured accuracy (220–227: recall, precision, F1, joins outside the curation, graph-only numbers); slack-ratio sentence (228: new range from `join_fit.along_ratio`); record description (230); roadmap whole-stack item (375–380: a second joint adds about 1%, the advice to pick it up with a path term is withdrawn) |
| `pandorica/stitch/HOW_IT_WORKS.md` | 243–268 (what the decision weighs, one sentence and the diagram node); 361–367 (the numbers) |
| `docs/stitch-map.html` | 564 (paragraph); 568 (evidence line); 877 ("3 · Decide" caption); 1159 (numbers again); 1189 (whole-stack sentence); 1238–1245 (constants table: the five new constants); 261, 1155, 1269 (version of the snapshot) |
| `docs/experiments/EXP-009-depth-slope-term.md` | new, in the layout of EXP-008: header lines Date, Status, Data kind, Code (branch, base `ac3ea21`, the checksums of Task 4 Step 0); sections Question, Setup, Result, Conclusion. Content: the re-examination (multi-section evidence, cores, angle calibration), the variants table, the gates and their results, what the slope is not, the two open findings (no test of correctness without a second curated stack; the two solutions of the spread fit) |
| `docs/experiments/EXP-008-…md` | a "Follow-up (2026-12-09)" section pointing to EXP-009 and withdrawing its last recommendation |
| `docs/experiments/index.yaml` | EXP-009 row: `id`, `date`, `intent`, `status`, `data_kind`, `refs` (the file, `CHANGELOG.md [1.10.0]`), `output`, `source: local-scratch` |

- [ ] **Step 1:** Write them from the Task 4 report. Numbers come from `pandorica score` and `final_compare.py` outputs, not from memory.
- [ ] **Step 2:** Suite, linters, `scripts/sync_version.py --check`; rerun Task 4 Step 0's checksum to confirm the three code files did not change.
