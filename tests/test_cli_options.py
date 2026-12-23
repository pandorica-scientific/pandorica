# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The ``stitch`` options derived from ``run_stitch``'s signature."""

from typing import Optional

import click
import numpy as np
import pytest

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
    for option in ("--workers", "--pixel-size", "--force-pixel-size", "--imod-objects"):
        assert option in result.output


def test_a_stitch_error_names_the_cut_it_happened_in(monkeypatch, tmp_path):
    def fail(**kwargs):
        err = ValueError("singular matrix")
        err.add_note("in s1->s2")
        raise err

    monkeypatch.setattr("pandorica.stitch.cli.run_stitch", fail)
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "singular matrix" in res.output and "in s1->s2" in res.output


class _Stop(Exception):
    pass


@pytest.mark.parametrize("with_volumes", [False, True])
def test_run_stitch_passes_the_section_names(monkeypatch, tmp_path, with_volumes):
    from pandorica.stitch import cli as stitch_cli
    from pandorica.stitch import contrast, image_pose
    from pandorica.stitch.dataset import Dataset, Section
    from pandorica.stitch.transform.solver import IDENTITY

    sections = [
        Section(
            name=f"sec0{i}",
            index=i,
            image_path=str(tmp_path / f"sec0{i}.am") if with_volumes else None,
            coord_path=f"sec0{i}.am",
            coords=np.array([[i, 0.0, 0.0, 0.0], [i, 0.0, 0.0, 100.0]]),
            pixel_size_full=23.2,
        )
        for i in range(3)
    ]
    seen = {}

    def capture(coords, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(
        stitch_cli, "load_dataset", lambda *a, **k: Dataset(str(tmp_path), sections)
    )
    monkeypatch.setattr(stitch_cli, "stack_formats_line", lambda ds: "amira")
    monkeypatch.setattr(stitch_cli, "stitch_sections", capture)
    monkeypatch.setattr(image_pose, "image_only_poses", lambda ds, **kw: [IDENTITY] * len(ds))
    monkeypatch.setattr(contrast, "check_contrast", lambda *a, **k: None)  # no volume files
    with pytest.raises(_Stop):
        stitch_cli.run_stitch(str(tmp_path), str(tmp_path / "out"), log=lambda line: None)
    assert seen["section_names"] == ["sec00", "sec01", "sec02"]


def test_an_error_with_square_brackets_is_printed_as_it_is(monkeypatch, tmp_path):
    # Rich reads [word] as a style and [/x] as a closing tag: a folder named like that must
    # still show in the message, and must not raise a second error over the first.
    def fail(**kwargs):
        err = ValueError("cannot read /data/[sec]/f.am [/x]")
        err.add_note("in [b]s1->s2")
        raise err

    monkeypatch.setattr("pandorica.stitch.cli.run_stitch", fail)
    res = CliRunner().invoke(cli.main, ["stitch", "--input-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "/data/[sec]/f.am [/x]" in res.output and "in [b]s1->s2" in res.output
