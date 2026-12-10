# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Run IMOD's programs from tests; tests that need them skip where IMOD is not installed."""

import os
import shutil
import subprocess

import pytest

_IMOD_DIR = os.environ.get("IMOD_DIR") or "/Applications/IMOD"
_IMOD_BIN = os.path.join(_IMOD_DIR, "bin")


def imod_available() -> bool:
    return os.path.isfile(os.path.join(_IMOD_BIN, "header")) or shutil.which("header") is not None


needs_imod = pytest.mark.skipif(not imod_available(), reason="IMOD is not installed")


def run_imod(*args: str) -> str:
    """Run one IMOD program and return its standard output (fails the test on an error)."""
    env = dict(os.environ, IMOD_DIR=_IMOD_DIR)
    env["PATH"] = _IMOD_BIN + os.pathsep + env.get("PATH", "")
    res = subprocess.run(list(args), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"{' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res.stdout
