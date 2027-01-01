# AGENTS.md

Robert Kiewisz maintains this repo. He approves designs and picks versions (`docs/SDLC.md`).

## Setup

Python `>=3.11.5` (`requires-python`). Classifiers: 3.11, 3.12, 3.13, 3.14. `.python-version` is 3.14. CI tests
3.11, 3.12, and 3.14 (not 3.13) on `ubuntu-latest` (`UV_PYTHON` per job, `.github/workflows/ci.yml`).
`uv sync --frozen`. CI uses `uv sync --frozen --quiet` after `uv python install`.
Citation hook (`.pre-commit-config.yaml`): `pre-commit install`, then `pre-commit run --all-files`. It runs
`python scripts/sync_version.py` when `pandorica/_version.py`, `README.md`, or `CITATION.cff` changes.

## Build, test, lint

Style on 3.14 only:

```bash
uv run flake8 pandorica tests scripts
uv run black --check pandorica tests scripts
uv run ruff check pandorica tests scripts
uv run pytest -q -n auto --dist loadfile --no-loadscope-reorder
python scripts/sync_version.py --check
```

`testpaths` is `tests`. CONTRIBUTING: `pytest`, `black`, `flake8`, and
`ruff check` on `pandorica`, `tests`, and `scripts`.
On `main`, when PyPI lacks the version: `uv build`, then `uvx twine check --strict dist/*`, then publish and
tag `vX.Y.Z`. `CHANGELOG.md` must contain `<summary><b>X.Y.Z (`.

## Layout

- `pandorica/cli.py`: `stitch`, `score`, `replay`, `bench`. Flags follow `run_stitch`. `pandorica/_version.py` is the only version.
- `pandorica/io/`: Amira, MRC, TIFF, IMOD, volumes. `pandorica/stitch/`: matching, transform, `refine/`, `report/`.
- `pandorica/share/`: bundles, replay, bench. `tests/`: `conftest.py`; IMOD fixtures in `tests/data/imod/`.
- `docs/`: `SDLC.md`, `experiments/`, `superpowers/specs/`, `stitch-map.html`, `stitch-workflow.html`.
  `scripts/sync_version.py` updates the README citation and `CITATION.cff`. `scratch-workspace/` is gitignored.

## Conventions

Line length 100. Black and Ruff target `py311`. isort matches Black and is not in CI. Flake8 ignores `E203` and
`W503` and excludes `.venv` and `scratch-workspace`. Ruff selects `UP`, `C4`, `B`, `SIM`, `PIE`, `RET`, `PERF`,
`RUF`; ignores `RUF001`-`RUF003` (ρ, Å, ×, —) and `RUF100` (flake8 `noqa`). Every `zip` takes `strict=`.
Keep the copyright and SPDX header on Python files. One change per PR onto `main`. Issue first for non-trivial
work. `git commit -s` (DCO; no CLA).
CHANGELOG `Unreleased` holds notes. A release renames it to `<b>X.Y.Z (YYYY-MM-DD)</b>`, sets `date-released`
in `CITATION.cff`, and runs `python scripts/sync_version.py`. Branch `release/X.Y.Z`. `main` requires the check
named `test`.

## Never

- No force-push, no `--no-verify`, no push to `main` (a push can publish).
- Do not merge. Only Robert Kiewisz merges. Do not commit unless he asked.
- Do not touch secrets. `PYPI_API_TOKEN` publishes to PyPI.
- No datasets, heavy outputs, or user bundles in git. No picture, name, description, or number from shared data
  (since 2026-12-26).
- Do not relicense, drop noncommercial use, or strip `Required Notice:` lines. Do not vendor source. Do not
  delete raw data, truths, shared bundles, or fixtures; in doubt, keep it.

## Traps

- `_default_sg_banner` and `_default_lattice_banner` (`pandorica/io/amira.py`) write `datetime.now().year` into
  `# PolyForm Noncommercial 1.0.0 * 2026-<year> * Robert Kiewisz`, beside `# pandorica v...`. Digests drop the
  version line and pin the ending year at 2026 (`_digest` in `tests/test_refine_end.py`).
  `test_amira_golden.py` omits headers. `test_io_amira_types.py` keeps the licence line as `head[2]`.
- Python 3.14 accepts an annotation of a class defined later in the file; 3.11 in CI does not (`docs/SDLC.md`).
  Exact numbers need Accelerate (`tests/rounding.py`, `EXACT`); OpenBLAS uses a tolerance. Set
  `OPENBLAS_NUM_THREADS=1` on Linux and Windows when digits must match (README).
- `@pytest.mark.data` skips without `PANDORICA_TEST_DATA`. Tests never open multi-GB `.rec` files. `needs_imod`
  skips if IMOD is missing. GPU tests skip without CUDA or MPS. `conftest.py` runs the five slowest files first
  (`--dist loadfile`) and sets `BOXES_SHARE` to `1000.0`.
- `sync_version.py` exits 1 after a rewrite (re-stage) or with `--check` (writes nothing). Exit 2 means a
  missing or unexpected source file. Call `run_stitch` only under `if __name__ == "__main__"` (workers re-run
  the top level).
