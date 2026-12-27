# How pandorica is built and released

This is pandorica's software development life cycle (SDLC): how a change goes from an idea to a
release on PyPI, which checks it passes on the way, and where each record of it is kept. It
describes the process as it ran for 1.8.0 to 1.20.1.

## Who does what

- **The maintainer** (Robert Kiewisz) decides what is built, approves every design, chooses version
  numbers, makes the commits (an assistant commits only when he says so for that task) and merges
  pull requests. Merging to `main` publishes a release.
- **Coding assistants** write designs, plans, code, tests and documentation
  under the maintainer's rules, and run the reviews and measurements described below. Every
  decision an assistant takes on the maintainer's behalf is written down as a *ruling* and reported.
- **Outside contributors** follow [CONTRIBUTING.md](../CONTRIBUTING.md): an issue first for larger
  work, one change per pull request, tests, `black`, `flake8` and `ruff`, and a Developer Certificate of
  Origin sign-off on every commit.

## The life cycle

```mermaid
flowchart TB
    subgraph S1[Design]
        direction LR
        Q[Question or idea] --> D[Design<br/>goals, anti-goals,<br/>approaches, checks]
        D --> RD[Rubber-duck review<br/>a fresh agent<br/>reads it cold]
        RD --> PL[Plan<br/>tasks and the tests<br/>that prove them]
    end
    subgraph S2[Build and check]
        direction LR
        B[Build<br/>test first, task by task,<br/>rulings in a ledger] --> M[Measure<br/>on real data;<br/>EXP record]
        M --> CR[Code review<br/>a fresh reviewer,<br/>whole branch]
        CR --> F[Fix pass<br/>a failing test<br/>per finding]
        F --> C1[Commit<br/>the code]
    end
    subgraph S3[Document and release]
        direction LR
        DOC[Documentation<br/>changelog, READMEs,<br/>pages, diagrams] --> PS[Production scan<br/>and clean-up]
        PS --> C2[Commit]
        C2 --> PR[Pull request<br/>CI on three Pythons]
        PR --> MG[Maintainer<br/>merges]
        MG --> REL[CI publishes<br/>PyPI + GitHub release]
        REL --> CL[Space clean-up<br/>scratch and drive;<br/>data always kept]
    end
    S1 --> S2 --> S3
```

The rubber-duck review sends questions that only the maintainer can answer back to him once, before the plan. Each step, and what it leaves behind:

| Step | What happens | Record |
|---|---|---|
| Design | The intent and the why, goals, non-goals, anti-goals (what would make the change a failure even if it works), two or three approaches with their costs, the acceptance checks. The maintainer approves it. | `docs/superpowers/specs/` |
| Rubber-duck review | A fresh agent, given only the design, asks what a builder could not decide alone. Its questions are answered in the design or brought to the maintainer once. | the revised design |
| Plan | Tasks small enough to test one by one, the exact names and signatures shared between tasks, the tests that prove each task, and a *Review Focus*: the inputs most likely to break that no task tests yet. | a plan in `scratch-workspace/` (local, ignored by git) |
| Build | Every task starts with a test that fails for the right reason. A conflict or gap in the plan is decided, not waited on, and written down as `Ruling: what — why — cost if wrong`. | a ledger under `.superpowers/sdd/` (local, ignored by git) |
| Measure | The acceptance checks run on real stacks, outside CI, against the version before the change. | `docs/experiments/EXP-NNN-*.md` and `docs/experiments/index.yaml` |
| Code review | A reviewer that has not seen the work reads the whole branch against the design and plan, checks the Review Focus deliberately, and lists what it set aside. Findings are graded by their effect on a person using the software. | the review report; rulings in the ledger |
| Fix pass | Critical and Important findings are fixed once, each with a test that failed first; the whole suite and the linters run after. Minor findings are listed for the maintainer, not fixed. | tests; ledger lines `Final: fixed …` |
| Documentation | The changelog block, the READMEs, `HOW_IT_WORKS.md`, the workflow page, the stitch map, the diagrams and this document describe what the code now does. | the files themselves |
| Production scan | The branch is searched for duplicated code, compatibility shims nothing uses any more, names that no longer exist, and leftovers from the work. | a clean-up commit |
| Pull request | One pull request per release, from `release/X.Y.Z` to `main`. CI must pass. The maintainer merges. | the pull request |
| Space clean-up | After the release, the outputs and copies the work made that nothing needs any more are listed with their sizes, by the rules under *Data, scratch work and privacy*. The maintainer approves the list before anything is deleted. | the list and what it freed |

1.15.0 (sharing a case) ran the build task by task. The design was approved with the maintainer's
own words kept in it (the flag's name, the wording of the terms, the upload by form). The plan was
reviewed, and before any code a check compared the names and signatures each task shares with
others; three mismatches were decided as rulings. Ten build tasks followed, each built test first
by one agent and then reviewed by another, once for what the design asks and once for code
quality; a task was complete only when its review came back clean, after one round of fixes where
one was needed, and the minor findings left were written down. A reviewer that had seen none of
the work then read the whole branch; its findings, among them that the terms understated what a
bundle holds, were fixed in one wave with a test each and reviewed again. The validation on the
four real stacks is EXP-021, and the tests of the replay and the stitched-box builder ran once in
a Linux container with OpenBLAS before CI. Nothing was committed until the release: each task left
a snapshot of the files instead, and its review read the difference between two snapshots.

1.17.0 grew from cases that users shared with `--share` (the never-published 1.16.0, built from one
design like 1.15.0) and from a list of fixed numbers in the stitcher that the maintainer went
through one by one on a private review page, deciding which should be derived from each stack's own
data. There the rule was **measure every change**: each change was built alone on top of the last
kept state and checked on its own, on a quick tier (a few test stacks, about 5 minutes) or the full
tier (all test stacks and replays of the shared cases), seam by seam: how well the
two faces agree, the joins, the curated truth. The kept state was checked on the full tier. A change
whose outputs came out identical, the same or better was kept; one that was mixed or worse was kept
as a flagged patch and decided by the maintainer at the end, with its numbers. A second check
stitched 30 altered copies of a small demo specimen whose true poses and joins are known (sections
of other sizes, pixel sizes, data types, NaN values, inverted contrast, Amira origins and voxels
taller than wide) and compared each output with the truth; five fixes and two new loading steps came
from it. Then three fresh reviewers, on another model than the one that built the code, read the
branch: two the code, in two halves, and one the reference documents against the code. Each fix that
could change an output had its own full check, and a fourth reviewer read the fixes themselves. The
suite also ran on the oldest supported Python (3.11) before the pull request: the local environment
is 3.14, which accepts a type annotation naming a class defined further down the file, and 3.11 does
not. With the pull request open, three more fresh reviewers on another model read the whole branch
again (the pipeline, the inputs, the documents). Their fixes went in the same way, each with a test
that failed first and each that could change an output with its own full check; the two that came
out mixed were dropped by the maintainer. A production scan then removed what no run reaches, and
the documents were checked against the code once more. A review comment on the pull request was
checked claim by claim before anything was changed; what it got wrong was answered in the pull
request.

1.18.0 began with the five items 1.17.0 left for the maintainer. Two investigators, each given one
area (the image fill; the pose rescue and its shift vote), studied the items on single cuts, with
each cut's exact inputs dumped and checked to reproduce its recorded outcome, and reported what to
build and what not, with numbers; the contrast item was measured over all cuts. Their findings were
checked against their own output files before use, and one proposal was changed before it was built
(it marked the wrong matches). Each change then went through the same full check, alone: one came
out better and was kept (a refactor of it came out identical); one came out mixed and waits as a
patch; one came out worse again, for a single fragile fill, and the maintainer kept it. Then two
fresh reviewers on another model than the one that built the code read the release: one the code,
running both changes on synthetic faces, and one the documents against the code and the measured
results. One code fix (no verdict on a zero noise) had its own full check; the documents' findings,
numbers that did not match their source among them, were corrected.

After that commit, while the pull request waited for its tests, the maintainer chose to build
the pins at the joins into the same release, through the same steps. The full check had scored
the shared cases by the faces only, so it saw what holding a pin costs and not what it gains: a
measure of how far the fill pulls joined pairs apart was added first, and the committed state
rerun with it came out identical. A narrower rule was designed from that measure (hold only the
pairs pulled apart further than right joins are), reviewed by a fresh reviewer on another model before
it was built (the review changed its tolerance and two parts of the check), built with its
tests, checked in full alone, reviewed again on the code by another, and the review's fixes
checked in full again (EXP-024).

While that pull request waited, the maintainer asked for a shorter test run. Four reviewers, one
per area, read every test file and the code it tests, and listed what repeats, what is slow and
what guards nothing; a design from their findings was reviewed on another model before anything was
built (the review dropped two savings that did not hold and added rules). The work went on its
own branch, to be merged into the release branch, so the release became 1.18.1 and 1.18.0 was
never published. The package code that only tests used was removed first, at the maintainer's
decision, and checked in full (identical). Four build agents then each took one area of the
test files, with rules: a test made smaller still reaches its code, a regression test made
smaller still fails with its bug put back, and every removed or merged test is mapped to the
test that covers it. Their work was checked against the package lines the tests run before and
after, and their planted faults were run again. Then the tests were spread over every core,
and two fresh reviewers on another model read the change.

1.19.0 came out of a research phase for a possible 2.0.0, which changed no package code. It compared
new methods with 1.18.1 on the same data, found none ready to replace it, and found faults in 1.18.1
that needed no new method. The maintainer chose to fix those first. Two measures were missing, and
came before the code: the full check now counts the joins gained and lost and the cuts connected,
and a second stack got a truth, from the maintainer's own judgement of every join in doubt. Where a
placement was in doubt he chose among placements shown without names. The design carried a condition
for its riskiest change, connecting cuts where few ends join: a sample of those joins, judged by eye
without knowing where they came from, had to be about 85 % right (it was 90 %). Each change was
checked alone, the kept ones together at the end. One change found on the way seemed to improve both
truths, and was left out all the same: on the shared cases it made the faces agree less at more cuts
than it helped. After the release the gain on the second truth turned out to be an error in the new
truth: its pictures came from a volume stitched by an older version, which favoured that version's
joins (EXP-025).

1.20.0 replaced the join step after the maintainer asked whether its many guards hid one fault. No package
code changed until that was answered. Assistants who did not see each other's work audited every step, then
built three designs against one test, with the bars written down before any design existed. All three missed
two bars. The bars were not moved: a page of places, answered by the maintainer without knowing which
design made what, showed that both measures were at fault. A set of judged joins had been hidden at the start
and was used once, for the design that went on. One later change, to the placement, missed its own rules; it
was reported as missed and included with the reason written down, for the maintainer to decide. Then the
design was written, read by a fresh reader and built test-first, with the old parts removed in the same
change. Two checks were new: deliberate faults were put into the new code one at a time to see whether a test
noticed (five went unnoticed at first), and every number asked of the build was written into the design
beforehand, so that a miss could not be overlooked (EXP-026).

## Branches and versions

```mermaid
gitGraph
    commit id: "1.10.0"
    branch release-1.11.0
    checkout release-1.11.0
    commit id: "one warp (EXP-010)"
    commit id: "file formats (EXP-011)"
    commit id: "docs and clean-up"
    commit id: "additions (EXP-012)"
    commit id: "docs and clean-up 2"
    commit id: "image-fill check (EXP-013)"
    commit id: "docs and clean-up 3"
    commit id: "speed and structure (EXP-014)"
    commit id: "docs and clean-up 4"
    commit id: "review clean-ups"
    commit id: "rescue warp (EXP-015)"
    commit id: "export written once (EXP-016)"
    commit id: "docs and clean-up 5"
    checkout main
    merge release-1.11.0 id: "1.12.0 on PyPI"
    commit id: "1.13.0 track clean-up (EXP-017), on PyPI"
    branch release-1.14.0
    checkout release-1.14.0
    commit id: "density in the clean-up (EXP-018, EXP-019)"
    commit id: "run report (EXP-020), 1.14.1"
    commit id: "docs 1.14.1"
    commit id: "case bundle (EXP-021), 1.15.0"
    commit id: "docs 1.15.0"
    checkout main
    merge release-1.14.0 id: "1.15.0 on PyPI"
    branch release-1.17.0
    checkout release-1.17.0
    commit id: "shared-case fixes, 1.16.0"
    commit id: "derived numbers, odd inputs (EXP-022), 1.17.0"
    commit id: "docs 1.17.0"
    commit id: "shift-vote test"
    commit id: "second review fixes"
    commit id: "docs and clean-up 1.17.0"
    commit id: "review comment fixes"
    commit id: "maintainer's decisions"
    checkout main
    merge release-1.17.0 id: "1.17.0 on PyPI"
    branch release-1.18.0
    checkout release-1.18.0
    commit id: "open items measured (EXP-023), 1.18.0"
    commit id: "pins held where the fill pulls joins apart (EXP-024)"
    commit id: "review comment fixes"
    branch tests-clean-up-1.18.1
    checkout tests-clean-up-1.18.1
    commit id: "test clean-up, 1.18.1"
    checkout release-1.18.0
    merge tests-clean-up-1.18.1
    checkout main
    merge release-1.18.0 id: "1.18.1 on PyPI"
    branch release-1.19.0
    checkout release-1.19.0
    commit id: "placements and few joins (EXP-025), 1.19.0"
    checkout main
    merge release-1.19.0 id: "1.19.0 on PyPI"
    commit id: "documents and developer tools"
    branch release-1.20.0
    checkout release-1.20.0
    commit id: "sure joins first (EXP-026), 1.20.0"
    checkout main
    merge release-1.20.0 id: "1.20.0 on PyPI"
    commit id: "files nothing needs removed"
    branch release-1.20.1
    checkout release-1.20.1
    commit id: "documents without details of real data, 1.20.1"
```

- `main` is protected: its branch rule requires the check named `test`. The maintainer can bypass
  it, and did twice at his request: 1.8.1, a bug fix, and 1.13.0, built, reviewed and measured
  in the working tree and pushed to `main` as one commit; otherwise every change arrives through a
  pull request. A push or merge to `main` publishes.
- A release is built on a branch `release/X.Y.Z` (drawn above as `release-X.Y.Z`). Finished
  earlier work on the branch gets its own commit before new work starts. A branch can end in a
  later version than its name: `release/1.11.0` grew a speed-up and was released as 1.12.0, and
  1.11.0 was never published; its changelog block became part of 1.12.0's. In the same way
  `release/1.14.0` grew the run report (1.14.1) and then the case bundle, and is released as
  1.15.0: 1.14.1 was not published on its own, and its changes ship in 1.15.0. Likewise 1.16.0,
  the fixes from the first shared cases, ships inside 1.17.0, and 1.18.0 inside 1.18.1, which
  adds a clean-up of the tests from its own branch (`tests/clean-up-1.18.1`).
- Work that was measured and not shipped stays on its own branch with its experiment record (for
  example `item3/whole-stack-decision`, EXP-008).
- The version lives in one place, `pandorica/_version.py`. `python scripts/sync_version.py` copies
  it into the README's citation and `CITATION.cff`; the release date in `CITATION.cff` is set by
  hand. The maintainer picks the number; removals have shipped as a minor version (1.8.0).
- Every version has a block in `CHANGELOG.md`:
  `<details><summary><b>X.Y.Z (YYYY-MM-DD)</b></summary> … </details>`, with emoji markers (📊
  measured, ✨ new, 🔧 changed, 🐛 fixed, 🗑️ removed, ⚠️ known issue, 📝 docs). Unreleased work
  sits in a block named `Unreleased` until the release.

## Continuous integration and release

```mermaid
flowchart LR
    E[pull request,<br/>or push to main] --> T[test on Python 3.11, 3.12, 3.14<br/>uv sync --frozen · pytest<br/>flake8 + black + ruff on 3.14<br/>sync_version --check]
    T --> G[check named test<br/>passes only if every Python passed]
    G -->|pull request| DONE[ready to merge]
    G -->|push to main| RC[release check<br/>version not on PyPI yet?<br/>changelog block present?]
    RC -->|new version| BLD[build sdist and wheel<br/>twine check]
    BLD --> PYPI[publish to PyPI]
    PYPI --> GHR[GitHub release vX.Y.Z<br/>notes = the changelog block]
    RC -->|already on PyPI| STOP[nothing to release]
```

The workflow is `.github/workflows/ci.yml`. CI installs exactly the locked packages
(`uv.lock`), so a run is reproducible; since 1.7.0 the lock pins fixed releases of every package
with a GitHub security alert.

## Tests and evidence

- **The suite runs without the large datasets.** Tests that need the private test stack are
  marked `data` and skip unless `PANDORICA_TEST_DATA` points to it. Tests that need IMOD's programs
  or a GPU skip when those are missing, so CI on Linux runs everything else.
- **Fixtures come from the reference tools.** The IMOD fixtures in `tests/data/imod/` are made by
  IMOD's own programs (`make_fixtures.sh`), so the half-pixel rule, the origin sign and the model
  checks are pinned by IMOD, not by pandorica's reading of its documentation.
- **Existing output is guarded.** A golden test (`tests/test_amira_golden.py`) stitches a small
  synthetic Amira stack and compares the bytes of the output with recorded digests, so a change
  meant to leave Amira output alone cannot change it unnoticed.
- **Accuracy is measured on real data.** `pandorica score` compares a stitch with a curated ground
  truth; the full check also counts the right and wrong joins of a second reviewed stack. Joins are
  judged on pictures cut from the raw sections: a stitched volume is bent so that its own joins
  meet, and favours them (EXP-025). Every measured change has an experiment record with its data
  kind (real or simulated), the code it ran on, the numbers, and what was tried and not shipped.
- **Style** is `black` (line length 100), `flake8` and `ruff` (rules in `pyproject.toml`), checked
  in CI.
- **Speed-ups keep the result.** A change made only for speed is checked bit for bit: the old
  code is kept as a reference inside a test (`tests/test_face_ends.py`), and the four real
  stacks are stitched with the old and the new code and their outputs compared byte for byte
  (EXP-014; the export's writers in `tests/test_volume_writers.py` and the whole files in EXP-016).
  The worker count is checked the same way, with one worker and with many. Bytes are
  compared on macOS, where numpy uses Apple's Accelerate; with OpenBLAS (CI on Linux) the tests
  compare the decisions exactly and the numbers to a tolerance (`tests/rounding.py`), because
  OpenBLAS rounds some products differently by processor and by thread count.
- **Every change is measured on its own.** A change to the stitcher is checked against the last kept
  state before the next one starts, on a quick tier (a few test stacks) or the full tier (all test
  stacks and the replayed shared cases); the kept state is checked on the full tier, and changes are
  never measured stacked. One whose result is mixed or worse waits as a patch for the maintainer's
  decision (1.17.0, EXP-022).
- **Odd inputs have a known truth.** Altered copies of a small demo specimen, whose true poses
  and joins are known, are stitched to find inputs that break the stitcher before a user does
  (EXP-022).
- **Every supported Python, on GitHub.** CI tests Python 3.11, 3.12 and 3.14 on Linux, in
  parallel jobs. Locally the suite runs on 3.14 only, on macOS, so the two together cover both
  systems; a failure on an older Python is reproduced locally when CI shows one.
- **Users' cases can be rerun** (1.15.0). A case bundle from `pandorica stitch --share` reruns
  without its volumes (`pandorica replay`), to the same bytes on the machine that made it;
  `pandorica bench` reruns a folder of bundles with the current code and scores them against a
  truth file when there is one, so a shared case can serve as a regression test the way the
  curated stack does. The tests never open a browser or a window.

## Data, scratch work and privacy

- Datasets and heavy outputs live on an external drive, never in git. The curated truth and the
  measurement scripts are referenced from the experiment records by path.
- Throwaway work goes to `scratch-workspace/` in the repository, which git ignores.
- After each release the space the work used is cleaned up (the last step of the life cycle).
  **Never deleted:** the raw datasets and their volumes, the curated ground truths and hand
  reviews, the case bundles users shared (only when the user asks), test fixtures, and any data
  that may be used to test or improve pandorica, such as altered or demo stacks that are slow to
  make again; the outputs of the current baseline of the full check and of the last published
  version, which later changes are compared with; experiment records and the result summaries
  and notes behind them. **Deleted:** outputs of runs whose results are recorded and that a
  newer baseline has replaced (their result summaries stay), copies of code now in git,
  coverage databases, and environments that can be made again in a minute. When in doubt, a
  file stays.
- Designs are kept in git with the code (`docs/superpowers/specs/`); plans and the build ledger stay
  local. The experiment records, the changelog and the pull request carry what others need.
- Case bundles that users upload hold their unpublished data under the terms they agreed to
  (`pandorica/share/terms.py`): like the datasets they never go into git, and they are deleted when
  the user asks. Nothing about data that others shared with us is published: no picture, no name,
  and no description or number that tells what a dataset is or holds (the maintainer's rule since
  2026-12-26). Documents explain the method with drawings and with artificial cuts whose answer is
  known (`tests/cut_maker.py`), and give accuracy only as shares over the checked stacks. The same
  holds for code comments, tests, designs, experiment records and the changelog: the records and
  designs older than the rule were shortened on 2026-12-27, and the full ones stay local. pandorica
  reads the bundles as untrusted files (entries only by the names the manifest lists, no pickles,
  every array header checked, compressed entries refused).

## How the code fits together

```mermaid
flowchart LR
    DIR[(section folder)] --> L[load_dataset<br/>pair volumes and graphs,<br/>one pixel size for the stack,<br/>points outside the volume cut, checks]
    subgraph IO[pandorica.io]
        RD[readers<br/>Amira · MRC · TIFF · IMOD]
        WR[writers<br/>Amira · MRC · IMOD]
    end
    RD --> L
    L --> CC[check_contrast<br/>a section stored inverted<br/>is read flipped]
    CC --> RS["refine_sections<br/>track clean-up of each section graph<br/>--refine-tracks, on by default"]
    RS --> F["read_faces, face_endpoints<br/>a picture and the microtubule ends<br/>of both faces of every section"]
    F --> ST["stitch_sections, one cut per worker process<br/>place: from ends and pictures, or 'not placed'<br/>→ decide, five times: sure and possible joins,<br/>seam law and field from the sure ones only<br/>→ pose and warp; poses chained"]
    ST --> IF["image_residual_warps<br/>image fill, with its own guard,<br/>zero at the sure joins"]
    F --> IF
    IF --> X["export_stitched<br/>poses and warps on volume and graph,<br/>sure joins chained, possible joins as labelled segments<br/>→ prepare_merged, finish: track clean-up<br/>of the stitched graph"]
    X --> WR
    X --> REC["stitch_record.json<br/>per cut: placed, joins, possible, seam;<br/>refine"]
    REC --> SC["pandorica score<br/>against a curated truth,<br/>sure and possible joins apart"]
    CC -- "a section without a graph" --> IP["image_only_poses<br/>rotation, shift and stretch<br/>from the images alone"]
    IP --> IF
    RJ["report<br/>stitch_log.txt, written as the run goes<br/>stitch_report.html, rebuilt at each step<br/>resources, seam pictures"]
    L -. steps, warnings .-> RJ
    ST -. "cuts: placed, sure, possible" .-> RJ
    X -. faces, ends, warp .-> RJ
    SH["share, with --share<br/>a recorder on the volume reads,<br/>taps on the export's slices<br/>→ case bundle, one ZIP; full-resolution<br/>boxes at most half of the volume"]
    RD -. planes read .-> SH
    X -. plan, slices, density blocks .-> SH
    SH --> RB["pandorica replay, bench<br/>rerun bundles without the volumes,<br/>stitched-box builder"]
```

The solid arrows are the run, the dotted ones what the report and a shared case read from it. One
section without a graph makes the whole run image-only. The stitcher's own stages are described in
[`HOW_IT_WORKS.md`](../pandorica/stitch/HOW_IT_WORKS.md) (plain language),
[`pandorica/stitch/README.md`](../pandorica/stitch/README.md) (reference), the workflow page
[`docs/stitch-workflow.html`](stitch-workflow.html) (each step with its settings) and
the stitch map [`docs/stitch-map.html`](stitch-map.html) (diagrams and what has been measured).

## Licence

pandorica is released under the PolyForm Noncommercial License 1.0.0; commercial licences are
available ([COMMERCIAL.md](../COMMERCIAL.md)). Contributions are accepted under a Developer
Certificate of Origin sign-off, which lets the maintainer offer them under both.
