# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The case bundle's test helpers: the demo stack, a consent, and one shared and one plain run.

The 640 px MRC demo stack stitches truly through ``run_stitch`` with its default settings (the
true joins on both cuts, the rotations within 0.1 degree, the gap join measured); at the
default 256 px the image pose step places no cells. So one 640 px stack is made per test
session and stitched twice, with and without sharing (:func:`shared_case`, :func:`plain_case`,
registered in ``tests/conftest.py``). Tests that need a case whose joins are right read those
runs; failure paths may use the 256 px demo.
"""

from __future__ import annotations

import json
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

TRUE_SIZE = 640  # the smallest demo the default stitch gets right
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
