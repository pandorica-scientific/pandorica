# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""The ``stitch`` options derived from ``run_stitch``'s signature, and what a run hands on."""

from typing import Optional

import click
import pytest

from click.testing import CliRunner

from pandorica import cli
from pandorica.stitch import cli as stitch_cli
from pandorica.stitch.cli import run_stitch
from pandorica.stitch.cuts import Stitch
from pandorica.stitch.image_warp import FillOutcome, FillResult, fill_settings
from pandorica.stitch.transform.solver import IDENTITY
from tests.cut_maker import make_result
from tests.test_cli_refine import _line, _memory_stack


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
def test_a_run_hands_the_faces_the_names_and_the_cuts_on(monkeypatch, tmp_path, with_volumes):
    # The faces are read once, for the placement and for the fill; the cuts go to the fill and to
    # the export. Without volumes there are no faces and no fill.
    sections = [_line(i, 3000.0) for i in range(3)]
    _memory_stack(tmp_path, monkeypatch, sections, with_volumes=with_volumes)
    faces, fill = [object()], FillResult(
        ["w0", "w1"], fill_settings(23.2), [FillOutcome.FILLED] * 2
    )
    stitched = Stitch([IDENTITY] * 3, [make_result(), make_result()])
    read, seen = [], {}

    def note(what, result):
        def called(*args, **kwargs):
            seen[what] = args, kwargs
            if result is _Stop:
                raise _Stop
            return result

        return called

    monkeypatch.setattr(stitch_cli.imgwarp, "read_faces", lambda ds: read.append(ds) or faces)
    monkeypatch.setattr(stitch_cli, "stitch_sections", note("stitch", stitched))
    monkeypatch.setattr(stitch_cli.imgwarp, "image_residual_warps", note("fill", fill))
    monkeypatch.setattr(stitch_cli.stitch, "export_stitched", note("export", _Stop))
    with pytest.raises(_Stop):
        run_stitch(str(tmp_path), str(tmp_path / "out"), use_gpu=False, log=lambda line: None)

    assert len(read) == with_volumes
    (_, given), named = seen["stitch"]
    assert given is (faces if with_volumes else None)
    assert named["section_names"] == ["sec00", "sec01", "sec02"]
    (_, poses, _), export = seen["export"]
    assert poses is stitched.poses and export["cuts"] is stitched.cuts
    if with_volumes:
        (_, poses, cuts), kwargs = seen["fill"]
        assert poses is stitched.poses and cuts is stitched.cuts and kwargs["faces"] is faces
        assert export["image_warps"] is fill.warps
        assert export["interface_fill"] == ["filled", "filled"]
    else:
        assert "fill" not in seen and export["image_warps"] is None


@pytest.mark.parametrize("exists, message", [(False, "does not exist"), (True, "empty")])
def test_run_stitch_leaves_nothing_behind_when_the_input_folder_has_no_sections(
    tmp_path, exists, message
):
    # A mistyped or empty input folder must fail before any output folder is made. Making
    # <input>/stitched_output first created the mistyped folder and then called it empty.
    folder = tmp_path / "sections"
    if exists:
        folder.mkdir()
    with pytest.raises(FileNotFoundError, match=message):
        run_stitch(str(folder), use_gpu=False, log=lambda line: None)
    assert [p.name for p in tmp_path.rglob("*")] == (["sections"] if exists else [])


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
