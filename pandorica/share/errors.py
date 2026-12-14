# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Errors of the case bundle."""

from __future__ import annotations


class MissingBundleData(LookupError):
    """The bundle does not hold what was asked for (a section, an array, a box)."""

    def __init__(self, what: str, section: str | None = None):
        self.what = what
        self.section = section
        message = what if section is None else f"{what} (section {section})"
        super().__init__(message)

    def __str__(self) -> str:
        return self.args[0]
