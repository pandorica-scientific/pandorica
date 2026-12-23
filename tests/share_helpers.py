# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The case bundle's test helpers: the demo stacks, a consent, and the runs several test files
share.

At the default 256 px the demo stack's default stitch already makes every true join on both
cuts and measures the gap join (:func:`assert_true_case` holds), but its image steps fail: the
image pose step places no cells (the microtubules' pose rescue sets the poses), and a section
stored inverted is not confirmed as flipped from the images. Of the sizes tried (256, 384, 512
and 640 px), 640 px is the smallest where both succeed. So one 640 px stack is made per test
session and stitched twice, with and without sharing (:func:`shared_case`, :func:`plain_case`,
registered in ``tests/conftest.py``), for the tests that need those steps or the run a user
would share. The other tests use the 256 px stack and its runs, also made once per session
(:func:`small_stack`, :func:`small_case`, :func:`small_case_at_downscale_two`), and copies of its
bundle (:func:`small_bundle_copy`).
"""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pandorica.io import volume
from pandorica.share import terms
from pandorica.share._demo import (  # noqa: F401 (re-exported)
    N_SECTIONS,
    demo_consent,
    demo_id_pairs,
    demo_poses,
    gap_mt,
    make_demo_stack,
)

TRUE_SIZE = 640  # the smallest demo tried whose image pose step and contrast check succeed
FORM_URL = "https://example.org/pandorica-upload"
CONTACT = "cases@example.org"
SECTIONS = [f"sec{k + 1:02d}" for k in range(N_SECTIONS)]


@contextmanager
def sharing_set_up():
    """This build as if its upload form and contact were set (``terms.available()``)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(terms, "UPLOAD_FORM_URL", FORM_URL)
        mp.setattr(terms, "CONTACT", CONTACT)
        yield


@dataclass
class Case:
    """One ``run_stitch`` of a demo stack."""

    folder: Path  # the input stack
    out: Path  # the output folder
    written: dict
    lines: list[str] = field(default_factory=list)  # the terminal lines

    @property
    def bundle(self) -> Path | None:
        found = sorted(self.out.glob("pandorica_case_*.zip"))
        return found[0] if found else None

    def record(self) -> dict:
        return json.loads((self.out / "stitch_record.json").read_text(encoding="utf-8"))

    def log(self) -> str:
        return (self.out / "stitch_log.txt").read_text(encoding="utf-8")


def run_case(folder, out, share: bool = False, **kw) -> Case:
    """``run_stitch`` of ``folder`` into ``out`` on one process and the processor; with
    ``share`` the demo consent is passed and the build is set up for sharing."""
    from pandorica.stitch.cli import run_stitch

    lines: list[str] = []
    if share:
        kw.setdefault("share_consent", demo_consent())
    try:
        with sharing_set_up() if share else _nothing():
            written = run_stitch(
                str(folder),
                str(out),
                workers=1,
                use_gpu=False,
                share=share,
                log=lines.append,
                **kw,
            )
    finally:  # finished, failed or stopped: the read recorder is never left installed
        assert volume._recorder is None, "the read recorder was left installed"
    return Case(Path(folder), Path(out), written, lines)


@contextmanager
def _nothing():
    yield


def assert_true_case(record: dict, size: int = TRUE_SIZE) -> None:
    """The run joined every cut with exactly the true pairs and measured the one gap join,
    so a test on it does not pass on an empty case."""
    for k, iface in enumerate(record["interfaces"]):
        want = {(m, 1, m, 0) for m, _, _ in demo_id_pairs(size)[k]}
        got = {tuple(j) for j in iface["joins"]}
        assert iface["chained"] and got == want, f"cut {k}: {len(got & want)} of {len(want)}"
    end = record["refine"]["end"]
    gap = gap_mt(size)
    join = [0, gap, 1, 2, gap, 0]
    assert end["gap_joins"] == [join]
    assert end["density"], "the density step did not run"
    assert [e["join"] for e in end["gap_density"]] == [join]


@pytest.fixture(scope="session")
def share_demo(tmp_path_factory) -> Path:
    """The 640 px MRC demo stack, made once per session."""
    return make_demo_stack(tmp_path_factory.mktemp("share_demo") / "in", "mrc", size=TRUE_SIZE)


@pytest.fixture(scope="session")
def shared_case(tmp_path_factory, share_demo) -> Case:
    """The demo stack stitched with sharing: one bundle in its output folder."""
    case = run_case(share_demo, tmp_path_factory.mktemp("shared") / "out", share=True)
    assert_true_case(case.record())
    return case


@pytest.fixture(scope="session")
def plain_case(tmp_path_factory, share_demo) -> Case:
    """The demo stack stitched without sharing."""
    case = run_case(share_demo, tmp_path_factory.mktemp("plain") / "out")
    assert_true_case(case.record())
    return case


# --------------------------------------------------------------------------- #
# The 256 px stack and its runs, made once per session
# --------------------------------------------------------------------------- #
_SESSION: dict = {}


def _once(factory, name: str, build):
    """``build(folder)`` once per test session (per worker process under pytest-xdist), in a
    folder ``name`` of the session's temporary folder, for the fixtures of every module that
    asks. A fixture of ``scope="session"`` imported into several modules would run once per
    module; only one registered in ``tests/conftest.py`` runs once."""
    key = (str(factory.getbasetemp()), name)
    if key not in _SESSION:
        _SESSION[key] = build(factory.mktemp(name))
    return _SESSION[key]


def small_stack(factory) -> Path:
    """The 256 px MRC demo stack. Read only: a test that changes a file copies the stack."""
    return _once(factory, "small_stack", lambda tmp: make_demo_stack(tmp / "in", "mrc"))


def small_case(factory) -> Case:
    """:func:`small_stack` stitched with sharing. Read only: a test that needs the bundle takes
    a copy (:func:`small_bundle_copy`)."""
    stack = small_stack(factory)
    return _once(factory, "small_case", lambda tmp: run_case(stack, tmp / "out", share=True))


def small_case_at_downscale_two(factory) -> Case:
    """:func:`small_stack` stitched with sharing at ``downscale=2``. Read only."""
    stack = small_stack(factory)
    return _once(
        factory,
        "small_case_d2",
        lambda tmp: run_case(stack, tmp / "out", share=True, downscale=2),
    )


def small_bundle_copy(factory) -> Path:
    """A copy of :func:`small_case`'s bundle, under its own name, in a new folder."""
    bundle = small_case(factory).bundle
    return Path(shutil.copy2(bundle, factory.mktemp("small_bundle") / bundle.name))
