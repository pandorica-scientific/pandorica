# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The case bundle's test helpers: the demo stacks, a consent, and the runs several test files
share.

At the default 256 px the demo stack's default stitch already makes every true join on both
cuts and measures the gap join (:func:`assert_true_case` holds), but a section stored inverted is
not confirmed as flipped from the images. Of the sizes tried (256, 384, 512 and 640 px), 640 px is
the smallest where it is. (The faces of all of them are too small for the image fill.) So one
640 px stack is made per test session and stitched twice, with and without sharing
(:func:`shared_case`, :func:`plain_case`, registered in ``tests/conftest.py``), for the tests that
need that check or the run a user would share. The other tests use the 256 px stack and its runs,
also made once per session (:func:`small_stack`, :func:`small_case`,
:func:`small_case_at_downscale_two`), and copies of its bundle (:func:`small_bundle_copy`).
:func:`doubled_case` is the run with joins that are only possible.
"""

from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from pandorica.io import volume
from pandorica.io.amira import read_segmented_points, write_spatial_graph
from pandorica.share import terms
from pandorica.share._demo import (  # noqa: F401 (re-exported)
    N_SECTIONS,
    SIZE,
    demo_consent,
    demo_joins,
    demo_poses,
    gap_mt,
    make_demo_stack,
)

TRUE_SIZE = 640  # the smallest demo tried whose contrast check succeeds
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


def demo_cuts(warps=(None, None), size: int = SIZE) -> list:
    """The demo's cuts as ``export_stitched`` takes them: every true join sure, each cut with
    its warp (``None``: none)."""
    from tests.cut_maker import make_result

    return [make_result(j, warp=w) for j, w in zip(demo_joins(size), warps, strict=True)]


def assert_true_case(record: dict, size: int = TRUE_SIZE) -> None:
    """The run joined every cut with exactly the true pairs and measured the one gap join,
    so a test on it does not pass on an empty case."""
    for iface, joins in zip(record["interfaces"], demo_joins(size), strict=True):
        got, want = {tuple(j) for j in iface["joins"]}, {tuple(j) for j in joins}
        assert iface["placed"] and iface["chained"] and iface["possible"] == []
        assert got == want, f"{iface['label']}: {len(got & want)} of {len(want)}"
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


def change_graph(path, change) -> None:
    """The Amira graph at ``path`` written again with its rows ``[id, x, y, z]`` changed by
    ``change``."""
    write_spatial_graph(str(path), change(read_segmented_points(str(path))))


DOUBLED = (2, 3)  # the microtubules traced twice in the middle section of doubled_case


def doubled_case(factory) -> Case:
    """The 256 px stack with two microtubules (:data:`DOUBLED`) traced twice in its middle
    section, the copies 40 Å aside, stitched with sharing and without the track clean-up (which
    removes such copies). Each copy is as good a partner as the other, so at both cuts these two
    have a possible join and no sure one. Read only."""

    def twice(c):
        copies = []
        for n, m in enumerate(DOUBLED):
            rows = c[c[:, 0] == m].copy()
            rows[:, 0] = c[:, 0].max() + 1 + n
            rows[:, 1] += 40.0
            copies.append(rows)
        return np.vstack([c, *copies])

    def build(tmp):
        folder = shutil.copytree(small_stack(factory), tmp / "in")
        change_graph(folder / "sec02_spatialGraph.am", twice)
        case = run_case(folder, tmp / "out", share=True, refine_tracks=False)
        for iface, joins in zip(case.record()["interfaces"], demo_joins(), strict=True):
            sure, possible = iface["joins"], [p["join"][0] for p in iface["possible"]]
            assert possible == list(DOUBLED) and len(sure) == len(joins) - 2, iface
        return case

    return _once(factory, "doubled_case", build)


# What run_stitch took up to 1.19.0 and does not take any more, as those runs recorded it.
SETTINGS_1_19 = {"warp_tangent_weight": 0.4, "cut_vertical_jog_rho": None, "cpd_coarse": True}


def record_of_1_19(record: dict) -> dict:
    """``record`` as 1.19.0 wrote it: one group of joins at each cut, and what that version
    noted instead of ``placed``, ``possible`` and ``seam``. A new dict."""
    old = json.loads(json.dumps(record))
    old["pandorica_version"] = "1.19.0"
    for it in old["interfaces"]:
        for key in ("placed", "possible", "seam"):
            it.pop(key, None)
        it["join_fit"] = {"along_ratio": 2.0, "depth_slope": 0.0, "offset_sd": 42.0}
        it["warp"] = {"face_share": 0.0, "smoothing": 100.0}
    if "refine" in old:
        del old["refine"]["end"]["removed_possible"]
    return old
