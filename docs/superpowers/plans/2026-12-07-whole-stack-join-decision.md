# Whole-stack join decision — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide every join of a section stack in one exact solve. Today's per-gap score gets two
fitted pair terms: a path term (two joins through one piece) and a neighbour term (two nearby
joins at one gap). The work ships as pandorica 1.10.0 on a pull request, with a before/after
comparison on four stacks and a blind review page for Robert.

**Architecture:**
- **Per interface:** each interface still aligns and scores its candidates as today.
  `decide_joins` is split into `score_joins` plus the assignment, with no change in behaviour.
- **Per stack:** a new module, `matching/stack_decision.py`, builds one integer program over all
  gaps and solves it with `scipy.optimize.milp` (HiGHS).
- **Hand-over:** each `InterfaceResult` carries its scores and a `refinish(matches)` closure that
  re-runs that interface's tail.
  - Image path: warp refit, QC and the vertical-jog cut.
  - Graph-only path: QC and the cut.
- **Wiring:** `stitch_sections` runs the solve once at the end, on both paths, and re-finishes
  only the interfaces whose joins changed.

**Tech stack:** Python ≥ 3.11.5, NumPy ≥ 2.0, SciPy ≥ 1.10 (already required; `milp`,
`cKDTree`), pytest, black, flake8.

**Spec:** `docs/superpowers/specs/2026-12-07-whole-stack-join-decision-design.md`. Robert approved
it on 2026-12-07 with no user option.

## Global Constraints

- **Commits:** branch `release/1.9.0`, base `cd55004`. Robert asked (2026-12-08) for this work to
  be committed and pushed to a pull request, so Task 7 commits, pushes and opens it.
  - No commits before Task 7.
  - Never merge: merging to `main` publishes to PyPI.
  - `docs/superpowers/` stays uncommitted, as for 1.9.0.
- **Version:** 1.10.0. The unpublished 1.9.0 work keeps its own changelog block. The 1.10.0 block
  says it includes 1.9.0.
- **No user option:** there is no command-line or `stitch_sections` flag. The only switch is the
  module constant `stack_decision.DEFAULT_TERMS = ("path", "neighbour")`, which tests and
  `scratch-workspace/item3/measure_run.py --terms` set for experiments.
- **Terms off means today's output:** with `DEFAULT_TERMS = ()`, the stitched volume, the graph
  and `stitch_record.json` (without `pandorica_version`) are byte-identical to `cd55004`.
  `decide_stack_joins` then returns each gap's own choice without calling the solver.
- **No hand weights:** each pair term is a fitted log likelihood ratio, clipped to ±10.
- **Constants:**
  - `MIN_LR = -3.0`
  - `NEIGHBOUR_RADIUS_A = 1000.0`
  - `TERM_CLIP = 10.0`
  - `TIME_LIMIT_S = 600.0`
  - `MIP_REL_GAP = 0.0`: optimal is exact, and the time limit is the guard.
  - `MIN_FIT_VALUES = 20`
- **Never fails a stitch:** an exception anywhere in the decision or a re-finish leaves every
  interface as it was. It is reported with `warnings.warn("whole-stack join decision failed: …")`
  and a log line.
- **Where things go:**
  - heavy data: `$D = /Volumes/Home Drive/pandorica_data/scratch-workspace/item3`;
  - scratch scripts: `scratch-workspace/item3/`;
  - measurements: `scratch-workspace/item3/NOTES.md`.
- **Checks:** black and flake8 clean. Full suite green: `.venv/bin/python -m pytest -q`,
  currently 308 passed, 3 skipped.
- **Ship gate:** before the commit, the curated F1 must be ≥ 0.937 (`pandorica score`). If it is
  not, stop and report to Robert; nothing is committed.
- **Merge gate:** the pull request waits for Robert's blind review. "Stack right" must be at least
  "today right". If it is not, a revert commit goes on the pull request.

## Review Focus

1. **A warp-less or failed interface in the middle of a stack.**
   - `_failed_interface`, and `len(ref_eps) < 2` at the start, have no scores (`candidates is None`).
   - The `len(ref_xy) < 2` branch after the search does have scores and keeps them.
   - Chains break cleanly at a gap with no scores, and that interface stays as it was.
2. **Interfaces re-run by the rotation rescue or the scale gate.** The re-run result brings its
   own scores and `relative`, and path terms through it use the new `relative`.
3. **A one-gap stack, or one with no candidates:** no path terms and no solver call when nothing
   is to be decided. Today's joins are kept.
4. **Graph-only stacks**, including napari's `stitch_sections(coords, warp_omega_max=...)`: the
   decision runs, and poses and warps are unchanged.
5. **The solver stops at the time limit with no answer, or with an answer worse than each gap's
   own choice:** the better of the two is used, and the log says so.

---

### Task 0: Before runs and comparison tools (done by the controller)

**Files:** `scratch-workspace/item3/measure_run.py`, `run_compare.sh` and `join_diff.py` (these
exist).

**Interfaces:**
- Produces:
  - `run_compare.sh SET "STACKS" [--src DIR | --terms none|path|neighbour|both]`. It writes
    `$D/SET/<stack>/`, with curated at downscale 2 and the other stacks at 1, the same settings
    as the 1.9.0 runs.
  - `join_diff.py A B [--json OUT]`, which reports per-interface differences and connected groups
    of pieces.
  - `$D/before/{curated,femalepn,malemeiosis}`, linked to the `cd55004` runs of 1.9.0, and
    `$D/before/monopoles`, run on the frozen copy in `$D/before-src`.

- [x] Freeze `cd55004` to `$D/before-src`; link the three earlier runs.
- [x] `join_diff.py` on two identical curated runs gives "0 differing joins in 0 groups".
- [ ] `before/monopoles` exits 0 (running).

---

### Task 1: Split `decide_joins` into scoring and assignment

**Files:**
- Modify: `pandorica/stitch/matching/matcher.py` (`decide_joins`, line 746)
- Test: `tests/test_matcher.py`

**Interfaces:**
- Produces: `score_joins(ref_endpoints, mov_endpoints, rho, *, search_radius_A=2500.0,
  max_angle_deg=60.0, neighbour_width_A=2000.0) -> Tuple[List[Dict], List[Dict], np.ndarray,
  Optional[float]]`.
  - It returns `(ref, mov, log_ratio, along_ratio)`: the deduplicated ends, today's
    `[len(ref), len(mov)]` scores, and the along ratio.
  - If either side is empty after deduplication: `log_ratio` has shape `(len(ref), len(mov))`
    and `along_ratio` is `None`.
- Produces: `decide_joins`, rebuilt as `score_joins` → `_assign_positive` → `_result`.
  `confidence["along_ratio"]` is set only when it is not `None`, as today.

- [ ] **Step 1: Write the failing tests.** Use the existing `_interface(seed)` helper, which
  returns `(ref, mov)`, with `rho = 500.0`.

```python
def test_score_joins_then_assign_equals_decide_joins():
    ref, mov = _interface(seed=3)
    ref_d, mov_d, lr, along = matcher.score_joins(ref, mov, 500.0)
    out = matcher.decide_joins(ref, mov, 500.0)
    assert out[0] == matcher._assign_positive(lr)
    assert out[3]["along_ratio"] == along and lr.shape == (len(ref_d), len(mov_d))

def test_score_joins_empty_side():
    ref, _ = _interface(seed=3)
    ref_d, mov_d, lr, along = matcher.score_joins(ref, [], 500.0)
    assert lr.shape == (len(ref_d), 0) and along is None
    assert "along_ratio" not in matcher.decide_joins(ref, [], 500.0)[3]
```

- [ ] **Step 2: Run them and check they fail.**

  Run: `.venv/bin/python -m pytest tests/test_matcher.py -q -k score_joins`

  Expected: FAIL with `AttributeError: ... 'score_joins'`.

- [ ] **Step 3: Implement it.** Move the deduplication and the `_continuation_log_ratio` call into
  `score_joins`.
- [ ] **Step 4: Run the tests and the full suite.**

  Expected: PASS, 310 passed, 3 skipped.

---

### Task 2: The solver

**Files:**
- Create: `pandorica/stitch/matching/stack_decision.py`
- Test: `tests/test_stack_decision.py`

**Interfaces:**
- Produces:

```python
DEFAULT_TERMS = ("path", "neighbour")
MIN_LR, NEIGHBOUR_RADIUS_A, TERM_CLIP, TIME_LIMIT_S, MIP_REL_GAP, MIN_FIT_VALUES = (
    -3.0, 1000.0, 10.0, 600.0, 0.0, 20)

@dataclass(eq=False)
class GapCandidates:          # what one interface hands to the stack decision
    ref: List[Dict]           # score_joins' deduplicated ends (final frame of the gap)
    mov: List[Dict]
    log_ratio: np.ndarray     # [len(ref), len(mov)]
    rho: float
    along_ratio: Optional[float]

def candidate_index(gaps, min_lr=MIN_LR) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # (gap k, ref index, mov index, today's score) for each pair with log_ratio > min_lr;
    # a gap that is None contributes nothing

def end_groups(k, r, c) -> List[np.ndarray]
    # candidate indices per (k, ref end) and per (k, mov end): each end is joined at most once

def solve_assignment(unary, groups, pair_i, pair_j, pair_w, time_limit_s=TIME_LIMIT_S)
    -> Tuple[Optional[np.ndarray], Dict]
    # chosen: bool[n], or None when the limit came before any answer;
    # info: {"status", "message", "solve_s", "mip_gap", "time_limited", "objective"}
```

- **The model.** `solve_assignment` maximises `Σ unary·x + Σ pair_w·y` subject to `Σ x ≤ 1` over
  each group.
  - `x` is binary.
  - `y` is continuous in [0, 1], with `y ≤ x_i` and `y ≤ x_j`. When `pair_w < 0` it also has
    `y ≥ x_i + x_j − 1`. With binary `x`, the optimum makes `y = x_i·x_j` exactly.
- **Solver call.** One sparse CSR constraint matrix, as in
  `scratch-workspace/item3/ilp_feasibility.py`. Options: `time_limit`, `mip_rel_gap=MIP_REL_GAP`,
  `disp=False`.
- **Edge cases.** With zero candidates it returns an empty array without calling `milp`. Any
  status other than optimal or time-limited raises `RuntimeError`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_unary_only_equals_todays_assignment():
    rng = np.random.default_rng(0)
    for _ in range(20):
        lr = rng.normal(0, 3, (30, 34)); lr[rng.random(lr.shape) < 0.7] = -np.inf
        k, r, c, w = sd.candidate_index([_gap(lr)])
        chosen, info = sd.solve_assignment(w, sd.end_groups(k, r, c), [], [], [])
        assert {(int(a), int(b)) for a, b in zip(r[chosen], c[chosen])} == \
               {(a, b) for a, b, _ in matcher._assign_positive(lr)}

def test_positive_pair_term_pulls_a_weak_pair_in():
    chosen, _ = sd.solve_assignment(np.array([2.0, -1.0]), [np.array([0]), np.array([1])],
                                    [0], [1], [3.0])
    assert chosen.tolist() == [True, True]

def test_negative_pair_term_keeps_two_good_pairs_apart():
    chosen, _ = sd.solve_assignment(np.array([2.0, 1.5]), [np.array([0]), np.array([1])],
                                    [0], [1], [-5.0])
    assert chosen.tolist() == [True, False]

def test_time_limit_is_reported_and_never_raises():
    unary, groups, pi, pj, pw = _hard_random_instance(seed=1, n=3000)
    chosen, info = sd.solve_assignment(unary, groups, pi, pj, pw, time_limit_s=0.01)
    assert info["time_limited"] and (chosen is None or chosen.dtype == bool)

def test_no_candidates_skips_the_solver(monkeypatch):
    monkeypatch.setattr(sd, "milp", None)            # would raise if called
    chosen, info = sd.solve_assignment(np.zeros(0), [], [], [], [])
    assert chosen.size == 0
```

  Test helpers:
  - `_gap(lr)` builds `GapCandidates` with dummy ends: `id` = index, positions on a 500 Å grid,
    `dir` = +z.
  - `_hard_random_instance(seed, n)` gives `n` candidates in 40 groups, with random unary scores
    and `3n` mixed-sign pair terms.

- [ ] **Step 2: Run them and check they fail.**

  Run: `.venv/bin/python -m pytest tests/test_stack_decision.py -q`

  Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests.** Expected: PASS.

---

### Task 3: The pair terms and `decide_stack_joins`

**Files:**
- Modify: `pandorica/stitch/matching/stack_decision.py`
- Test: `tests/test_stack_decision.py`

**Interfaces:**
- Produces:

```python
def path_bend(dq, db, dt, dr) -> float
    # degrees. db -> dt is piece p's own bend (bottom to top direction); apply that minimal
    # rotation to dq (section k-1's top direction) and return its angle to dr (section k+1's
    # bottom direction). All four are 3-vectors in ONE frame, signed to point +z.

def path_pairs(gaps, relatives, cand) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # (i, j, bend_deg, plausible). i is a candidate at gap k-1 whose mov end has id p;
    # j is a candidate at gap k whose ref end has id p (the same piece of section k).
    # Gap k-1's directions go into section k's frame with
    # geo.transform_endpoints(ends, invert_pose(relatives[k-1])).
    # plausible = both scores > 0. A k where gaps[k-1] or gaps[k] is None is skipped.

def neighbour_pairs(gaps, cand, radius_A=NEIGHBOUR_RADIUS_A) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # (i, j, offset_diff_A, plausible, gap). Candidates at the same gap whose REF ends are distinct
    # and within radius_A (cKDTree.query_pairs on that gap's ref positions), and whose mov ends
    # differ. value = |(Q_i - P_i) - (Q_j - P_j)| in the gap's final frame.

def fit_pair_term(values, plausible) -> Tuple[Callable[[np.ndarray], np.ndarray], Dict]
    # EM fit of a two-component Rayleigh mixture on the plausible values: same (sigma_s) and
    # other (sigma_b > sigma_s), share pi. 15 iterations. Start: sigma_s = 25th percentile / 1.177,
    # sigma_b = 75th percentile / 1.177, pi = 0.5.
    # log_ratio(x) = clip(2 ln(sigma_b/sigma_s) - x^2/2 (1/sigma_s^2 - 1/sigma_b^2), +-TERM_CLIP).
    # Fewer than MIN_FIT_VALUES plausible values: returns zeros and {"fitted": False}.
    # info: {"fitted", "sigma_same", "sigma_other", "share", "n"}

def neighbour_counts(gaps, cand, radius_A=NEIGHBOUR_RADIUS_A) -> np.ndarray
    # per candidate: the number of OTHER ref ends of its gap within radius_A of its ref end that
    # have at least one candidate. A neighbour pair's log ratio is divided by
    # max(1, count_i, count_j), so a join's summed neighbour evidence does not grow with density
    # or with MIN_LR.

@dataclass(eq=False)
class StackDecision:
    matches: List[Optional[List[Tuple[int, int, float]]]]   # per gap, as _assign_positive returns
    own: List[Optional[List[Tuple[int, int, float]]]]       # per gap: _assign_positive(log_ratio)
    changed: List[bool]       # per gap: set of (ref index, mov index) differs from own
    breakdown: List[Dict]     # per join in own and in matches: solution ("own"|"stack"), k, ref_id,
                              # mov_id, unary, path, neighbour (half of each active pair term)
    info: Dict                # n_candidates, n_path, n_neighbour, radius_A, models
                              # {"path": info, "neighbour": [info per gap]}, solve (solve info),
                              # objective_own, objective_stack, used ("stack"|"own"), fallback

def decide_stack_joins(gaps, relatives, terms=DEFAULT_TERMS, *, min_lr=MIN_LR,
                       neighbour_radius_A=NEIGHBOUR_RADIUS_A,
                       time_limit_s=TIME_LIMIT_S) -> StackDecision
```

- **Models:** one path model for the whole stack, and one neighbour model per gap.
- **Short-cuts:** with `terms == ()`, or no candidates, or no fitted pair terms, it returns
  `own` with `used = "own"` and does not call the solver.
- **Choosing the result:** after a solve, it evaluates the full objective of `own` and of the
  solver's answer, and uses the better one. With no answer, it uses `own`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_path_bend_straight_and_following_a_bend_are_zero():
    z = np.array([0, 0, 1.0]); b10 = _rot_x(10) @ z
    assert sd.path_bend(z, z, z, z) == pytest.approx(0, abs=1e-9)
    assert sd.path_bend(z, z, b10, b10) == pytest.approx(0, abs=1e-6)

def test_path_bend_measures_a_turn_after_the_piece():
    z = np.array([0, 0, 1.0])
    assert sd.path_bend(z, z, z, _rot_x(20) @ z) == pytest.approx(20, abs=1e-6)

def test_fit_pair_term_recovers_the_narrow_component():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.rayleigh(5.0, 600), rng.rayleigh(40.0, 400)])
    f, info = sd.fit_pair_term(x, np.ones(x.size, bool))
    assert info["fitted"] and 4 < info["sigma_same"] < 6 and 30 < info["sigma_other"] < 50
    assert f(np.array([1.0]))[0] > 0 > f(np.array([60.0]))[0]
    assert np.all(np.abs(f(np.linspace(0, 500, 50))) <= sd.TERM_CLIP)

def test_fit_pair_term_too_few_values_gives_no_evidence():
    f, info = sd.fit_pair_term(np.arange(5.0), np.ones(5, bool))
    assert not info["fitted"] and np.all(f(np.arange(5.0)) == 0)

def test_neighbour_counts_ignore_alternative_candidates():
    # same 3 ref ends; with 1 candidate each or 4 candidates each, every count is 2
    assert sd.neighbour_counts(*_triangle(cands_per_end=1)).tolist() == [2] * 3
    assert set(sd.neighbour_counts(*_triangle(cands_per_end=4)).tolist()) == {2}

def test_neighbour_term_flips_a_join_to_its_neighbours_partner():
    gaps, truth = _bundle_gap(n=12, spacing_A=300, wrong_bias=0.5, seed=4)
    dec = sd.decide_stack_joins(gaps, [_I], terms=("neighbour",))
    assert _n_wrong(dec.own[0], truth) == 1 and _n_wrong(dec.matches[0], truth) == 0
    assert dec.changed == [True]

def test_isolated_join_is_left_alone():
    gaps, _ = _bundle_gap(n=12, spacing_A=300, wrong_bias=0.0, seed=4, isolated=1)
    dec = sd.decide_stack_joins(gaps, [_I])
    assert dec.changed == [False]

def test_path_term_picks_the_smooth_continuation_through_a_short_piece():
    gaps, rels, smooth = _three_section_chain(seed=5)
    dec = sd.decide_stack_joins(gaps, rels, terms=("path",))
    assert smooth in {(r, c) for r, c, _ in dec.matches[1]}

def test_path_terms_use_each_gaps_relative_pose():
    a = _three_section_chain(seed=5); b = _three_section_chain(seed=5, rotate_gap0_deg=90)
    va = sd.path_pairs(a[0], a[1], sd.candidate_index(a[0]))[2]
    vb = sd.path_pairs(b[0], b[1], sd.candidate_index(b[0]))[2]
    np.testing.assert_allclose(np.sort(va), np.sort(vb), atol=1e-6)

def test_terms_off_returns_own_without_solving_and_skips_none_gaps(monkeypatch):
    monkeypatch.setattr(sd, "solve_assignment", None)    # would raise if called
    gaps = [_random_gap(seed=6), None, _random_gap(seed=7)]
    dec = sd.decide_stack_joins(gaps, [_I, _I, _I], terms=())
    assert dec.matches == dec.own and dec.matches[1] is None and not any(dec.changed)

def test_worse_time_limited_answer_falls_back_to_own(monkeypatch):
    gaps, _ = _bundle_gap(n=12, spacing_A=300, wrong_bias=0.5, seed=4)
    monkeypatch.setattr(sd, "solve_assignment", lambda u, *a, **k: (
        np.zeros(u.size, bool), {"time_limited": True, "status": 1}))
    dec = sd.decide_stack_joins(gaps, [_I])
    assert dec.matches == dec.own and dec.info["used"] == "own"
```

  Test helpers:
  - `_I` is the identity pose.
  - `_triangle(cands_per_end)` returns `(gaps, cand)` with three ref ends 300 Å apart.
  - `_bundle_gap(n, spacing_A, wrong_bias, seed, isolated=0)` returns `(gaps, truth)`:
    - `n` microtubules on a 300 Å grid share one shift, and `log_ratio` is set by hand;
    - one end's score prefers its neighbour's partner by `wrong_bias` (log units);
    - so that the per-gap neighbour model can be fitted, 40 more plausible pairs sit on extra
      ends 3,000 Å away from the bundle, with their own consistent shift;
    - `isolated` adds that many ends with no other end within 1,000 Å.
  - `_three_section_chain(seed, rotate_gap0_deg=0)` returns `(gaps, relatives, smooth)`:
    - the middle piece is 30 nm long;
    - at gap 1, two partners have the same score, and `smooth` (ref index, mov index) is the one
      that continues the section-0 course;
    - 30 filler microtubules run straight through all three sections, so the path model has more
      than 20 plausible triples;
    - `rotate_gap0_deg` rotates section 0's ends and `relatives[0]` together.

- [ ] **Step 2: Run them and check they fail.** Expected: `AttributeError` on the missing
  functions.
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests and the full suite.** Expected: PASS.

---

### Task 4: Wire it into the pipeline

**Files:**
- Modify: `pandorica/stitch/pipeline/core.py`:
  - `InterfaceResult`, `_decide_in_frame`, `_find_joins`;
  - the image-path tail in `register_warps_to_coarse` (lines 555–628);
  - the graph-only tail in `register_section_stack` (lines 355–393).
- Modify: `pandorica/stitch/pipeline/stitcher.py`: `SerialStitchResult`, `stitch_sections`.
- Modify: `pandorica/stitch/cli.py`: a log block after the scale-gate report (around line 460),
  and a `stack-join` row under `register` in "Compute time" (around line 585).
- Test: `tests/test_stack_decision.py`, plus the existing pipeline tests.

**Interfaces:**
- Consumes: `score_joins` (Task 1); `GapCandidates`, `decide_stack_joins`, `DEFAULT_TERMS`,
  `StackDecision` (Tasks 2–3).
- Produces in `core.py`:
  - **New `InterfaceResult` fields:**
    - `candidates: Optional[GapCandidates] = field(default=None, compare=False, repr=False)`
    - `refinish: Optional[Callable[[List[Tuple[int, int, float]]], InterfaceResult]] = field(default=None, compare=False, repr=False)`
  - **`refinish(matches)`:** given matches as indices into `candidates.ref` and
    `candidates.mov`, it returns the `InterfaceResult` this interface gives for those matches. The
    result also carries the same `candidates` and `refinish`.
  - **`_decide_in_frame(...) -> Tuple[result_tuple, GapCandidates]`:** every round runs
    `score_joins` → `_assign_positive` → `_result` and sets `along_ratio`. The candidates are those
    of the last round that ran, which can be round 0.
  - **`_find_joins`:** returns those candidates as a sixth element.
  - **Finisher factories `_image_finisher(...)` and `_graph_finisher(...)`:** each returns the
    `refinish` closure.
    - The image finisher includes today's `len(ref_xy) < 2 → _warpless_interface(rel)` branch,
      and that result also keeps `candidates` and `refinish`.
    - Each loop builds its interface's result by calling the finisher with today's matches, so
      the first pass and any re-finish run the same code.
    - The graph-only finisher leaves the pose solve alone: it re-finishes QC and the cut only.
- Produces in `stitcher.py`:
  - `SerialStitchResult.stack: Optional[StackDecision] = None`.
  - `_apply_stack_decision(base: StitchResult, terms) -> Tuple[StitchResult, StackDecision]`:
    - it builds the gaps from `it.candidates`, with relatives from `it.relative`;
    - it calls `decide_stack_joins`, then `refinish` for each changed gap, into a new list;
    - only when every step succeeded does it return a new `StitchResult`, with `accepted`
      recomputed;
    - on any exception it calls `warnings.warn("whole-stack join decision failed: <error>")` and
      returns `base` unchanged with `StackDecision(matches=own, own=own, changed=[False]*n,
      breakdown=[], info={..., "fallback": "<error>"})`;
    - it stores the whole step's time in `info["total_s"]`.
  - `stitch_sections` calls it once with `stack_decision.DEFAULT_TERMS`, read at call time:
    after the rescue and scale-gate re-runs on the image path, and after
    `register_section_stack` on the graph-only path.
- Produces in the CLI log:
  - `--- Whole-stack join decision ---`, with candidates, path and neighbour terms, the radius,
    the solve time, the status (optimal, or time limit with its gap), and which solution was used;
  - the path model, and the neighbour model per gap, or "not fitted";
  - per interface, `+added −removed` against that gap's own choice;
  - a `WARNING:` line on fallback;
  - `    stack-join  : <total_s>` under `register` in "Compute time".

- [ ] **Step 1: Write the failing tests.**
  - `_small_stack(n, seed, through=20, empty_section=None)` builds on
    `tests/test_warps_to_coarse._stack`:
    - it adds `through` microtubules that run from z 0 to 3000 under one id in every middle
      section, continuing the ones above and below, so path terms exist;
    - `empty_section` gives that section no microtubules.
  - `_rescue_case()` is the fixture of `test_incremental_rewarp_equals_full_repass_after_correction`:
    `_stack(gt, m=45, seed=5, spread=(60, 60))` with its `bad2` coarse.
  - `_todays_id_pairs(monkeypatch, coords, coarse)` patches `stitcher._apply_stack_decision` to
    `lambda base, terms: (base, None)`.
  - `_grid()` is a 10 × 10 grid over the face.

```python
def test_refinish_with_todays_matches_reproduces_the_interface():
    coords, coarse = _small_stack(n=3, seed=0)
    for it in core.register_warps_to_coarse(coords, coarse).interfaces:
        if it.candidates is None:
            continue
        again = it.refinish(matcher._assign_positive(it.candidates.log_ratio))
        assert again.id_pairs == it.id_pairs and again.qc == it.qc
        np.testing.assert_array_equal(again.warp.displacement(_grid()), it.warp.displacement(_grid()))

def test_graph_only_refinish_reproduces_the_interface():
    coords, _ = _small_stack(n=3, seed=1)
    it = core.register_section_stack(coords, coarse_angles=[0.0, 0.0]).interfaces[0]
    assert it.refinish(matcher._assign_positive(it.candidates.log_ratio)).id_pairs == it.id_pairs

def test_stitch_with_terms_off_equals_todays_joins(monkeypatch):
    coords, coarse = _small_stack(n=4, seed=2)
    want = _todays_id_pairs(monkeypatch, coords, coarse)
    monkeypatch.undo(); monkeypatch.setattr(sd, "DEFAULT_TERMS", ())
    off = stitch_sections(coords, coarse_poses=coarse)
    assert [it.id_pairs for it in off.base.interfaces] == want and not any(off.stack.changed)

def test_small_stack_has_path_terms():
    coords, coarse = _small_stack(n=4, seed=2)
    assert stitch_sections(coords, coarse_poses=coarse).stack.info["n_path"] > 0

def test_empty_middle_section_is_left_alone():
    coords, coarse = _small_stack(n=4, seed=3, empty_section=2)
    out = stitch_sections(coords, coarse_poses=coarse)
    assert out.base.interfaces[1].candidates is None and out.stack.matches[1] is None

def test_failure_anywhere_falls_back_with_a_warning(monkeypatch):
    coords, coarse = _small_stack(n=3, seed=4)
    want = _todays_id_pairs(monkeypatch, coords, coarse); monkeypatch.undo()
    monkeypatch.setattr(sd, "decide_stack_joins", _raise(RuntimeError("x")))
    with pytest.warns(UserWarning, match="whole-stack join decision failed"):
        out = stitch_sections(coords, coarse_poses=coarse)
    assert out.stack.info["fallback"] == "x"
    assert [it.id_pairs for it in out.base.interfaces] == want

def test_refinish_failure_also_falls_back(monkeypatch):
    coords, coarse = _small_stack(n=3, seed=4)
    monkeypatch.setattr(sd, "decide_stack_joins", _force_change)   # marks gap 0 changed
    monkeypatch.setattr(core, "assess_interface", _raise(ValueError("y")))
    with pytest.warns(UserWarning, match="whole-stack join decision failed"):
        out = stitch_sections(coords, coarse_poses=coarse)
    assert out.stack.info["fallback"] == "y"

def test_rescued_interface_brings_its_own_candidates():
    coords, coarse = _rescue_case()
    out = stitch_sections(coords, coarse_poses=coarse)
    k = (out.scale_gates or out.rescues)[0][0]
    rels = [compose_poses(invert_pose(out.poses[i]), out.poses[i + 1]) for i in range(len(out.poses) - 1)]
    assert out.base.interfaces[k].candidates is not None
    assert out.base.interfaces[k].relative == pytest.approx(rels[k])

def test_one_gap_stack_has_no_path_terms():
    coords, coarse = _small_stack(n=2, seed=6)
    out = stitch_sections(coords, coarse_poses=coarse)
    assert out.stack.info["n_path"] == 0 and len(out.stack.matches) == 1

def test_graph_only_stack_decision_keeps_poses():
    coords, _ = _small_stack(n=3, seed=5)
    a = stitch_sections(coords)
    assert a.stack is not None
    assert a.poses == core.register_section_stack(coords, coarse_angles=a.hybrid.angles).poses
```

  More helpers:
  - `_raise(e)` returns a function that raises `e`.
  - `_force_change` wraps the real `decide_stack_joins` and drops one join from gap 0's
    matches, so that `refinish` runs. Patching `assess_interface` must make only that re-finish
    fail: patch it after the first pass, through a counter, or patch the finisher's module
    reference. Take whichever the code allows, and write one line on why.
  - `pytest.approx` on a pose dict compares values key by key.

- [ ] **Step 2: Run them and check they fail.**

  Run: `.venv/bin/python -m pytest tests/test_stack_decision.py -q`

  Expected: the new tests fail with `AttributeError` (`candidates`, `stack`), and the Task 2–3
  tests still pass.

- [ ] **Step 3: Implement the core changes.**
- [ ] **Step 4: Implement the stitcher and CLI changes.**
- [ ] **Step 5: Run the full suite, black and flake8.**

  Expected: green and clean. The existing `test_warps_to_coarse.py`, `test_stitcher.py` and
  `test_napari_stitch.py` tests are unchanged and pass.

---

### Task 5: Real-data comparison (controller)

**Files:** `scratch-workspace/item3/NOTES.md`, `scratch-workspace/item3/long_stack_real.py`

- [ ] **Step 1: Terms-off identity.**

  Run: `run_compare.sh off "curated femalepn malemeiosis monopoles" --terms none`. Then run
  `scratch-workspace/release-1.9.0/compare_outputs.py $D/before/<s> $D/off/<s>` for each stack.

  Expected: IDENTICAL for all four. If not, stop: the bug is in Task 4's plumbing.

- [ ] **Step 2: After set and ablations.**
  - Run `run_compare.sh after "curated femalepn malemeiosis monopoles" --terms both`.
  - On curated only, run `run_compare.sh path curated --terms path` and
    `run_compare.sh neigh curated --terms neighbour`.

  Expected: exit 0. Every log has the whole-stack block, and the status is optimal.

- [ ] **Step 3: Score and compare.**
  - `pandorica score` on curated for before, after, path and neigh, against the truth file
    `truth_reviewed_2026-12-05.json`, the one 1.9.0 used.
  - `join_diff.py before/<s> after/<s> --json $D/diff_<s>.json` for each stack.
  - The fitted models and the solve times, from the logs.
  - The `stack-join` time, from `memory.json` or the log.
  - Record one table in `NOTES.md`.

- [ ] **Step 4: Apply the ship gate (curated F1 ≥ 0.937).** If it fails, stop and report to
  Robert.

- [ ] **Step 5: 100-section timing.**
  - `long_stack_real.py` gets the curated `GapCandidates` from an in-process
    `stitch_sections` run.
  - It cycles them to 99 gaps, linking pieces across the cycle joins as in `ilp_long.py`.
  - It times `decide_stack_joins`.

  Expected: under 5 minutes. If not, write a `Ruling:` and tell Robert.

---

### Task 6: Version 1.10.0 and docs (controller)

**Files:**
- Version: `pandorica/_version.py` → `1.10.0`, then `python scripts/sync_version.py`
  (updates `README.md` and `CITATION.cff`). Set `date-released` in `CITATION.cff` by hand.
- `CHANGELOG.md`:
  - rename the Unreleased block to `1.9.0 (2026-12-08)`;
  - add a `1.10.0 (2026-12-08)` block above it, with 📊 numbers, 🧵 Stitcher ✨ New, 🔧 Changed
    and 📝 Docs;
  - its first line says: "Includes 1.9.0, which was not published separately."
- `docs/experiments/EXP-008-whole-stack-join-decision.md` and its `index.yaml` row: the
  measurements, with "Robert's blind review: pending" (filled in by Task 8).
- `pandorica/stitch/HOW_IT_WORKS.md`: the "pipeline at a glance" diagram, the Stage 2 diagrams
  (around lines 225 and 248) and their text, the summary, and a glossary entry for
  "whole-stack join decision".
- `pandorica/stitch/README.md`:
  - Method (the join-decision item, around line 85);
  - the coarse-to-fine diagram (around line 171);
  - the module map (`matching/stack_decision.py`);
  - "Since 1.9.0" wording (lines 382 and 384);
  - Future work: remove the "joins over several sections" item if it is listed.
- `docs/stitch-map.html`:
  - the pipeline SVG and its `aria-label`;
  - the "Search the warp, then decide the joins" SVG and its `aria-label`;
  - the "Joins are decided, not forced" panel;
  - the roadmap;
  - "Since 1.9.0" (lines 657 and 1200).
- `README.md`: any line that describes how joins are decided.

- [ ] **Step 1:** Make the edits, with numbers taken from `NOTES.md`.
- [ ] **Step 2:** Check:
  - `python scripts/sync_version.py --check` passes;
  - `grep -rn "1\.8\.1\|Unreleased" README.md CITATION.cff pandorica/_version.py` finds nothing
    stale;
  - every SVG still parses (`python -c "import xml.dom.minidom,sys; ..."` on each `<svg>…</svg>`
    block);
  - the suite, black and flake8 pass.

---

### Task 7: Final review, commit, push, pull request (controller)

- [ ] **Step 1:** Run a whole-branch review on the most capable model: package `cd55004..`
  (working tree), with the plan, the spec, the Review Focus and the ledger's `Ruling:` lines.
  Fix Critical and Important findings in one pass, each with a test that failed first. Minor
  findings go to the ledger and to Robert.
- [ ] **Step 2:** Commit everything except `docs/superpowers/` and `scratch-workspace/`, as one
  commit titled `1.10.0: decide all joins of a stack at once (EXP-008)`, with the attribution
  lines.
- [ ] **Step 3:** Run `git push -u origin release/1.9.0`, then
  `gh pr create --base main --title "1.9.0 + 1.10.0: lazy section volumes, whole-stack join decision"`.
  The body summarises both versions and says "Do not merge before the blind review (EXP-008)".
  It ends with the attribution line.

---

### Task 8: Blind review page (controller), then Robert

**Files:** `scratch-workspace/item3/review/make_cases.py`, `make_page.py`; output in
`$D/review/`. `mapping.json` is never published.

- [ ] **Step 1: Read the artifact guidance.** Read `guide(topic="pages")` and
  `guide(topic="design")`, and call `describe_capabilities` to see whether answers can be kept
  between visits. If not: browser storage, plus an export file.
- [ ] **Step 2: Build the cases.**
  - One case per group from `diff_<s>.json`.
  - At most 150 cases, sampled by stack in proportion, with at least 10 per stack where
    available. The page states the sampling.
  - A/B order is random with a fixed seed, stored in `mapping.json` together with each case's
    breakdowns (`own` and `stack`).
  - Each option gets a depth-slider sheet through that run's stitched volume around the group,
    with that run's microtubules on top: the group's microtubules in colour, their neighbours in
    grey.
  - The format follows `scratch-workspace/amira-gt/make_review_viewer.py`: frames every 2 slices,
    each the mean of 3; 700 Å beyond the outermost end; images at most 480 px; WebP sheets.
  - Volumes are read with `LazyAmiraVolume`.
- [ ] **Step 3: Build the page.**
  - "Which set of joins is right?"
  - A and B side by side, with one depth slider.
  - Answers: A right, B right, both wrong, can't tell, plus a note.
  - A progress count and an export button.
  - Nothing on the page reveals which option is which.
- [ ] **Step 4: Check the page locally.**
  - The slider, two answers, export, and a reload all work.
  - The total size is under 64 MB.
  - `grep -ri "before\|after\|stack\|breakdown\|own"` finds nothing that would unblind it.
- [ ] **Step 5:** Publish it as a private artifact, and give Robert the link and how to export.
- [ ] **Step 6 (after Robert's answers):**
  - unblind, and publish a results page;
  - fill in EXP-008;
  - apply the merge gate: a follow-up commit if it passes, a revert commit if not.
