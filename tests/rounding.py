# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.
"""
How exact a comparison can be when one side calls the linear-algebra library.

The 1.12.0 speed-up was checked to give the bytes of 1.11.0, and the same bytes with one worker
and with many, on macOS, where numpy uses Apple's Accelerate. Elsewhere numpy uses OpenBLAS,
which on x86 processors with fused multiply-add rounds a 2 x 2 matrix product differently from
the same products written out, and whose threaded routines can round differently with another
number of threads (the main process uses every core, a worker one). Measured in a Linux x86
container with OpenBLAS's Haswell kernels: last-bit differences only, the decisions the same.

So the tests compare exactly where the bytes were measured, and elsewhere compare the decisions
exactly and the numbers to within a tolerance far below what a real fault would change.
"""

import dataclasses
import math

import numpy as np


def _blas_name() -> str:
    try:
        return np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except Exception:  # an unusual numpy build: compare with a tolerance
        return ""


EXACT = _blas_name() == "accelerate"


def assert_same_numbers(actual, desired, *, rtol=1e-12, atol=0.0):
    """Equal to the last bit with Accelerate; elsewhere within ``rtol`` and ``atol``."""
    if EXACT:
        np.testing.assert_array_equal(actual, desired)
    else:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)


def assert_same_values(a, b, *, rtol=1e-6, atol=1e-6, path="value"):
    """Walk two results (dataclasses, named tuples, dicts, lists, arrays): everything that is
    not a float must be equal, and floats equal within ``rtol`` and ``atol``. Used where
    :data:`EXACT` is false; with Accelerate the tests compare ``repr`` instead."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            assert_same_values(
                getattr(a, f.name),
                getattr(b, f.name),
                rtol=rtol,
                atol=atol,
                path=f"{path}.{f.name}",
            )
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            assert_same_values(a[k], b[k], rtol=rtol, atol=atol, path=f"{path}[{k!r}]")
    elif isinstance(a, list | tuple):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same_values(x, y, rtol=rtol, atol=atol, path=f"{path}[{i}]")
    elif isinstance(a, np.ndarray) and a.dtype.kind == "f":
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=path)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, float | np.floating) and not isinstance(a, bool):
        assert math.isclose(a, b, rel_tol=rtol, abs_tol=atol) or (a != a and b != b), (path, a, b)
    else:
        assert a == b, (path, a, b)
