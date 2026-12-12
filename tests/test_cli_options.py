# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The ``stitch`` options derived from ``run_stitch``'s signature."""

from typing import Optional

import click

from click.testing import CliRunner

from pandorica import cli


def test_optional_annotations_unwrap_in_both_spellings():
    # On Python 3.11 and 3.12 ``int | None`` is not a ``typing.Union``.
    assert cli._unwrap_optional(int | None) is int
    assert cli._unwrap_optional(Optional[int]) is int  # noqa: UP045 (the old spelling)
    assert cli._unwrap_optional(int) is int
    assert cli._unwrap_optional(int | str | None) == int | str | None


def test_stitch_options_have_plain_types():
    options = {o.name: o for o in cli._build_stitch_options()}
    assert options["workers"].type == click.INT and options["workers"].default is None
    assert options["pixel_size"].type == click.FLOAT
    assert options["imod_objects"].type == click.STRING
    assert options["use_gpu"].is_flag


def test_stitch_help_runs():
    result = CliRunner().invoke(cli.main, ["stitch", "--help"])
    assert result.exit_code == 0, result.output
    assert "--workers" in result.output
