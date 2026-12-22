# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""``pandorica replay``: a case bundle rerun from the bundle alone gives the same graphs and
record, a read the bundle cannot serve stops the replay naming it, and the check says what
differs, cut by cut."""

from __future__ import annotations

import io
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pandorica import cli
from pandorica.io import volume
from pandorica.share.bundle import Bundle
from pandorica.share.errors import MissingBundleData
from pandorica.share.replay import BundleCrops, BundleVolume, _plain_name, compare, replay
from pandorica.stitch.report.journal import strip_time
from pandorica.stitch.transform.solver import Pose
from tests.share_helpers import SECTIONS, make_demo_stack, run_case

WIDE = {"COLUMNS": "200"}  # the command's panels on one line each
# What a replay must give byte for byte (an Amira stack's outputs), when the run wrote them.
COMPARED = ("stitched_spatialGraph.am", "stitched_spatialGraph_removed.am", "stitch_record.json")
OTHER_MACHINE = {
    "platform": "Linux-6.1.0-x86_64-with-glibc2.36",
    "system": "Linux",
    "processor": "x86_64",
    "linear_algebra": {"name": "openblas", "version": "0.3.27"},
    "threads": {},
    "workers": 1,
}


def _quiet(line: str) -> None:
    """A log that keeps the terminal clean."""


def _rewrite(src, dst, *, drop=(), replace=None, add=None, manifest=None) -> Path:
    """A copy of the bundle ``src`` at ``dst``: the entries in ``drop`` left out, those in
    ``replace`` given new bytes, ``add`` appended and listed in the manifest's entries, and
    ``manifest(m)`` called to edit the manifest."""
    replace, add = dict(replace or {}), dict(add or {})
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zout:
        m = json.loads(zin.read("manifest.json"))
        m["entries"] = list(m["entries"]) + list(add)
        if manifest is not None:
            manifest(m)
        for info in zin.infolist():
            name = info.filename
            if name in drop or name == "manifest.json":
                continue
            zout.writestr(zipfile.ZipInfo(name), replace.get(name, zin.read(name)))
        for name, data in add.items():
            zout.writestr(zipfile.ZipInfo(name), data)
        zout.writestr(zipfile.ZipInfo("manifest.json"), json.dumps(m, indent=1))
    return dst


def _drop_plane(bundle, dst, section: str = "sec02", d: int = 2) -> tuple[Path, int]:
    """A copy of ``bundle`` without the first plane the run read of ``section`` at
    downscale ``d``; that plane's index."""
    with Bundle(bundle) as b:
        arr = b.array(f"volumes/{section}/read_d{d}")
        k = min(k for k in range(arr.shape[0]) if arr.has_chunk((k, 0, 0)))
        chunks = [n for n in b._zf.namelist() if n.startswith(f"volumes/{section}/read_d{d}/{k}.")]
    return _rewrite(bundle, dst, drop=set(chunks)), k


@pytest.fixture(autouse=True)
def _nothing_left_installed():
    """Whatever a replay did, the bundle overlay (and any recorder) is removed after it."""
    yield
    assert volume._overlay is None, "the bundle overlay was left installed"
    assert volume._recorder is None, "the read recorder was left installed"


@pytest.fixture(scope="module")
def replayed(shared_case, tmp_path_factory):
    """The session's shared 640 px bundle, replayed once: ``(result, output folder)``."""
    out = tmp_path_factory.mktemp("replayed") / "out"
    return replay(shared_case.bundle, out, log=_quiet), out


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> Path:
    """The 256 px demo stack (its joins are not the true ones, but every step runs)."""
    return make_demo_stack(tmp_path_factory.mktemp("small") / "in", "mrc")


@pytest.fixture(scope="module")
def small_bundle(small) -> Path:
    """A bundle of the 256 px demo stack."""
    return run_case(small, small.parent / "out", share=True).bundle


def _outputs(folder: Path) -> list[str]:
    """The outputs a replay compares that ``folder`` holds: the graph and the record at least."""
    names = [name for name in COMPARED if (folder / name).is_file()]
    assert "stitched_spatialGraph.am" in names and "stitch_record.json" in names, names
    return names


def _copy_out(out: Path, dst: Path) -> Path:
    """The replay's outputs copied, so a check can be written beside them."""
    dst.mkdir(parents=True)
    for name in _outputs(out):
        shutil.copy2(out / name, dst / name)
    return dst


def _same_outputs(run: Path, replayed: Path) -> None:
    """The replay wrote exactly the run's outputs, byte for byte."""
    assert _outputs(replayed) == _outputs(run)
    for name in _outputs(run):
        assert (replayed / name).read_bytes() == (run / name).read_bytes(), name


# --------------------------------------------------------------------------- #
# A replay
# --------------------------------------------------------------------------- #
def test_a_replay_gives_the_same_graphs_and_record(shared_case, replayed):
    result, out = replayed
    comparison = result["comparison"]
    assert comparison.same, comparison.lines
    assert comparison.verdict == "same as the bundle"
    with Bundle(shared_case.bundle) as b:
        for name in _outputs(shared_case.out):
            assert (out / name).read_bytes() == b.read_bytes(f"run/{name}"), name
    _same_outputs(shared_case.out, out)
    # as if the volume were written, without writing it, and so without seam pictures
    assert "volume" not in result and not list(out.glob("stitched_volume.*"))
    assert "data:image" in (shared_case.out / "stitch_report.html").read_text(encoding="utf-8")
    assert "data:image" not in (out / "stitch_report.html").read_text(encoding="utf-8")
    assert result["record"] == str(out / "stitch_record.json")
    assert json.loads((out / "stitch_record.json").read_text())["refine"]["end"]["gap_density"]
    # the replay read the bundle alone: its input folder holds the graphs and header stubs
    inputs = out / ".bundle_inputs"
    want = sorted([f"{s}.mrc" for s in SECTIONS] + [f"{s}_spatialGraph.am" for s in SECTIONS])
    assert sorted(p.name for p in inputs.iterdir()) == want
    assert (inputs / "sec01.mrc").stat().st_size < 48 * 640 * 640
    # the check beside the outputs, and the bundle named in the replay's own log
    check = (out / "replay_check.txt").read_text(encoding="utf-8")
    assert check == "\n".join(comparison.lines) + "\n"
    assert "  verdict  : same as the bundle" in comparison.lines
    for name in _outputs(out):
        assert any(
            line.startswith(f"  {name}") and line.endswith(": same bytes")
            for line in comparison.lines
        ), name
    log = (out / "stitch_log.txt").read_text(encoding="utf-8")
    lines = [strip_time(line) for line in log.splitlines()]
    assert any(re.fullmatch(rf"replay +: {re.escape(shared_case.bundle.name)}", x) for x in lines)
    assert comparison.to_dict()["same"] is True


def test_a_bundle_volume_serves_what_the_bundle_holds_and_nothing_else(shared_case):
    with Bundle(shared_case.bundle) as b:
        vol = BundleVolume(b, "sec02", 2)
        real = shared_case.folder / "sec02.mrc"
        from pandorica.io.mrc import LazyMrcVolume

        ref = LazyMrcVolume(str(real), downscale=2)
        assert vol.shape == ref.shape and vol.dtype == ref.dtype and len(vol) == len(ref)
        assert vol.pixel_size == ref.pixel_size == 25.0 and vol.format == "mrc"
        assert tuple(vol.dims) == ref.dims and list(vol.origin) == list(ref.origin)
        arr = b.array("volumes/sec02/read_d2")
        held = [k for k in range(arr.shape[0]) if arr.has_chunk((k, 0, 0))]
        assert held
        for k in held:
            assert (vol[k] == ref[k]).all()
        missing = next(k for k in range(arr.shape[0]) if k not in held)
        with pytest.raises(MissingBundleData, match=rf"plane {missing}\b.*downscale 2"):
            vol[missing]
        # full-resolution boxes from the full array, clipped as the reader clips them
        full = BundleVolume(b, "sec02", 1)
        ref1 = LazyMrcVolume(str(real))
        fa = b.array("volumes/sec02/full")
        iz, iy, ix = next(
            (z, y, x)
            for z in range(fa.grid[0])
            for y in range(fa.grid[1])
            for x in range(fa.grid[2])
            if fa.has_chunk((z, y, x))
        )
        assert iz == 0  # an end on the bottom face has its box from slice 0
        lo, hi = (iz * 16 - 3, iy * 64 + 5, ix * 64 + 7), (iz * 16 + 9, iy * 64 + 40, ix * 64 + 30)
        got, at = full.crop(lo, hi)
        want, want_at = ref1.crop(lo, hi)
        assert list(at) == list(want_at) and got.dtype == want.dtype and (got == want).all()
        with pytest.raises(ValueError, match="full-resolution"):
            vol.crop(lo, hi)


def test_a_plane_the_bundle_lacks_stops_the_replay_naming_it(tmp_path, small_bundle):
    lacking, k = _drop_plane(small_bundle, tmp_path / "lacking.zip")
    with pytest.raises(MissingBundleData) as info:
        replay(lacking, tmp_path / "out", log=_quiet)
    assert info.value.section == "sec02"
    message = str(info.value)
    assert re.search(rf"\bplane {k}\b", message) and "downscale 2" in message, message
    assert "sec02" in message
    # the replay's own log says where it stopped
    assert "MissingBundleData" in (tmp_path / "out" / "stitch_log.txt").read_text()


def _first_block(bundle) -> tuple[dict, tuple, tuple, str]:
    """The bundle's first density block: its manifest row, its box ``[lo, hi)`` and the box as
    an error names it (``z 0-15, y 64-127, x 0-63``)."""
    with Bundle(bundle) as b:
        block = b.manifest["density_blocks"][0]
    lo = tuple(block["lo"])
    hi = tuple(a + n for a, n in zip(lo, block["shape"], strict=True))
    text = ", ".join(f"{axis} {a}-{b - 1}" for axis, a, b in zip("zyx", lo, hi, strict=True))
    return block, lo, hi, text


def _full_chunks(bundle) -> set[str]:
    """The entries of every full-resolution chunk of ``bundle`` (what the stitched-box builder
    rebuilds a density block from)."""
    with Bundle(bundle) as b:
        return {n for n in b._zf.namelist() if re.fullmatch(r"volumes/[^/]+/full/[\d.]+", n)}


def test_a_density_block_the_bundle_lacks_stops_the_replay_naming_it(tmp_path, small_bundle):
    block, lo, hi, text = _first_block(small_bundle)

    def without(m):
        m["density_blocks"] = [b for b in m["density_blocks"] if b["name"] != block["name"]]
        m["entries"].remove(block["name"])

    # without its full-resolution chunks too, the block cannot be rebuilt (with them, it is:
    # tests/test_share_stitched.py)
    full = _full_chunks(small_bundle)
    assert full
    lacking = _rewrite(
        small_bundle, tmp_path / "lacking.zip", drop={block["name"], *full}, manifest=without
    )
    lacks = re.escape(f"the bundle lacks the block {text} of the stitched volume")
    with Bundle(lacking) as b, pytest.raises(MissingBundleData, match=lacks):
        BundleCrops(b).crop(lo, hi)
    # every block a bundle holds was read by its run: the replay reads this one too, and says
    # why it cannot rebuild it
    with pytest.raises(MissingBundleData, match=lacks) as info:
        replay(lacking, tmp_path / "out", log=_quiet)
    assert "the bundle's full-resolution boxes" in str(info.value)


def _shift_second_section(monkeypatch, dx_A: float) -> None:
    """Every export from here on places the second section ``dx_A`` Å further along x."""
    from pandorica.stitch import stitch as stitch_module

    real = stitch_module.export_stitched

    def shifted(dataset, poses, *args, **kwargs):
        poses = list(poses)
        poses[1] = poses[1].shifted(dx_A, 0.0)
        return real(dataset, poses, *args, **kwargs)

    monkeypatch.setattr(stitch_module, "export_stitched", shifted)


DIFFERS = (
    "the stitched volume's geometry differs from the bundle's: its density blocks do not apply"
)


def test_a_replay_placing_a_section_elsewhere_serves_no_stored_block(
    tmp_path, small_bundle, monkeypatch
):
    import pandorica.share.replay as replay_module

    served = []
    real_load = replay_module._load_block

    def load(bundle, name, shape):
        served.append(name)
        return real_load(bundle, name, shape)

    monkeypatch.setattr(replay_module, "_load_block", load)
    _shift_second_section(monkeypatch, 5.0)  # a fifth of a pixel: the canvas keeps its size
    # every block is then rebuilt from the full-resolution chunks (tests/test_share_stitched.py);
    # a bundle without them stops, saying why
    bare = _rewrite(small_bundle, tmp_path / "bare.zip", drop=_full_chunks(small_bundle))
    cannot = (
        r"the bundle's density blocks do not apply to this stitched volume \(differs: [^)]*"
        r"frames[^)]*\), and it cannot rebuild the block"
    )
    with pytest.raises(MissingBundleData, match=cannot):
        replay(bare, tmp_path / "out", log=_quiet)
    assert served == []


def test_with_another_geometry_every_box_goes_to_the_builder(small_bundle):
    from pandorica.share.capture import ExportGeometry

    _, lo, hi, _ = _first_block(small_bundle)

    class Builder:
        def __init__(self, dtype):
            self.dtype, self.boxes = dtype, []

        def render(self, lo, hi):
            self.boxes.append((tuple(int(v) for v in lo), tuple(int(v) for v in hi)))
            return np.zeros(np.subtract(hi, lo), self.dtype)

    with Bundle(small_bundle) as b:
        same = ExportGeometry.load(b)
        crops = BundleCrops(b)
        crops.match(same)  # the bundle's own geometry: its blocks apply
        assert crops.stored
        block, at = crops.crop(lo, hi)
        assert tuple(at) == lo and block.shape == tuple(np.subtract(hi, lo)) and block.any()

        moved = ExportGeometry.load(b)
        moved.frames[1] = moved.frames[1].shifted(0.2, 0.0)
        with pytest.raises(MissingBundleData, match=re.escape(DIFFERS)):
            BundleCrops(b).match(moved)

        builder = Builder(crops.dtype)
        rebuilt = BundleCrops(b, builder)
        rebuilt.match(moved)
        assert not rebuilt.stored
        got, at = rebuilt.crop(lo, hi)
        assert builder.boxes == [(lo, hi)] and tuple(at) == lo and not got.any()

        # the hook itself: told the stored blocks do not apply, it serves none
        _, _, _, text = _first_block(small_bundle)
        with pytest.raises(MissingBundleData, match=rf"{re.escape(text)}.*do not apply"):
            BundleCrops(b, stored=False).crop(lo, hi)


def test_a_tiff_stack_replays(tmp_path):
    folder = make_demo_stack(tmp_path / "in", "tiff")
    case = run_case(folder, tmp_path / "out", share=True, pixel_size=25.0)
    with Bundle(case.bundle) as b:
        assert b.read_bytes("inputs/sec01.tif") == b""  # a TIFF's header lives in the manifest
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")


def test_an_imod_stack_replays(tmp_path, share_demo):
    """MRC volumes with IMOD models: the bundle copies the stitched model, and the replay
    writes it again byte for byte."""
    from pandorica.io.amira import read_spatial_graph
    from pandorica.io.imod import write_imod_model
    from pandorica.io.mrc import LazyMrcVolume

    folder = tmp_path / "in"
    folder.mkdir()
    for name in SECTIONS:
        shutil.copy(share_demo / f"{name}.mrc", folder)
        g = read_spatial_graph(str(share_demo / f"{name}_spatialGraph.am"))
        starts = np.concatenate([[0], np.cumsum(g.num_edge_points)[:-1]])
        rows = np.vstack(
            [
                np.column_stack([np.full(n, e, float), g.point_coordinates[s : s + n]])
                for e, (s, n) in enumerate(zip(starts, g.num_edge_points, strict=True))
            ]
        )
        v = LazyMrcVolume(str(folder / f"{name}.mrc"))
        nz, ny, nx = v.shape
        write_imod_model(str(folder / f"{name}.mod"), rows, v.pixel_size, (nx, ny, nz))
    case = run_case(folder, tmp_path / "out", share=True)
    with Bundle(case.bundle) as b:
        assert b.manifest["status"] == "finished"
        assert {s["graph_format"] for s in b.manifest["sections"]} == {"imod"}
        assert "run/stitched_model.mod" in b.names()
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    comparison = result["comparison"]
    assert comparison.same, comparison.lines
    assert comparison.files == {
        "stitched_model.mod": "same bytes",
        "stitch_record.json": "same bytes",
    }
    for name in comparison.files:
        assert (tmp_path / "replay" / name).read_bytes() == (case.out / name).read_bytes()


def _copy_stack(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if not f.name.startswith("."):
            shutil.copy(f, dst)
    return dst


def test_a_section_stored_inverted_is_flipped_shared_as_stored_and_replays(tmp_path, share_demo):
    # the bundle holds the file's values and the replay finds the flip again (1.17.0)
    from pandorica.io.mrc import LazyMrcVolume
    from pandorica.share.capture import ExportGeometry
    from pandorica.share.stitched import StitchedView, bundle_source
    from tests.mrc_helpers import make_mrc

    folder = _copy_stack(share_demo, tmp_path / "in")
    v = LazyMrcVolume(str(folder / "sec02.mrc"))
    nz, ny, nx = v.shape
    px = v.pixel_size
    make_mrc(folder / "sec02.mrc", 255 - np.asarray(v[:]), cell=(nx * px, ny * px, nz * px))
    case = run_case(folder, tmp_path / "out", share=True)
    record = case.record()
    assert list(record["contrast_flipped"]) == ["sec02"]
    assert all(iface["chained"] and iface["joins"] for iface in record["interfaces"])
    with Bundle(case.bundle) as b:
        # the stitched volume's blocks render from the bundle as written: the gap join's
        # block crosses the flipped section, whose boxes the bundle holds as the stitch read
        view = StitchedView(ExportGeometry.load(b), bundle_source(b))
        blocks = b.manifest["density_blocks"]
        assert blocks
        for d in blocks:
            lo = tuple(d["lo"])
            hi = tuple(a + n for a, n in zip(lo, d["shape"], strict=True))
            kept = np.load(io.BytesIO(b.read_bytes(d["name"])), allow_pickle=False)
            step = np.abs(view.render(lo, hi).astype(int) - kept.astype(int))
            assert step.max() <= 1, (lo, hi, int(step.max()))
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")


def test_a_section_of_another_pixel_size_is_resampled_and_replays(tmp_path, small):
    from pandorica.io.mrc import LazyMrcVolume
    from tests.mrc_helpers import make_mrc

    folder = _copy_stack(small, tmp_path / "in")
    v = LazyMrcVolume(str(folder / "sec02.mrc"))
    nz, ny, nx = v.shape
    px = v.pixel_size * 1.2
    make_mrc(folder / "sec02.mrc", np.asarray(v[:]), cell=(nx * px, ny * px, nz * px))
    case = run_case(folder, tmp_path / "out", share=True)
    assert list(case.record()["resampled"]) == ["sec02"]
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")


def test_a_bundle_made_at_downscale_two_replays(tmp_path, small):
    case = run_case(small, tmp_path / "out", share=True, downscale=2)
    with Bundle(case.bundle) as b:
        assert not any(a["name"].endswith("/full") for a in b.manifest["arrays"])
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")


def test_a_bundle_made_at_warp_coarse_px_zero_replays(tmp_path, small):
    """The warp at every pixel: the geometry's spacing is 0 and nothing divides by it."""
    case = run_case(small, tmp_path / "out", share=True, warp_coarse_px=0)
    with Bundle(case.bundle) as b:
        assert json.loads(b.read_bytes("geometry/export.json"))["coarse_px"] == 0
    result = replay(case.bundle, tmp_path / "replay", log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    _same_outputs(case.out, tmp_path / "replay")


def test_a_replay_does_not_share(tmp_path):
    from pandorica.stitch.cli import run_stitch

    with pytest.raises(ValueError, match="does not save a bundle of its own"):
        run_stitch(str(tmp_path), share=True, replay="pandorica_case_2026-12-14_091200.zip")
    assert not list(tmp_path.iterdir())  # refused before anything was made


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #
def test_the_check_reports_joins_added_and_removed_per_cut(tmp_path, shared_case, replayed):
    _, out = replayed
    with Bundle(shared_case.bundle) as b:
        record = json.loads(b.read_bytes("run/stitch_record.json"))
    first, second = record["interfaces"]
    dropped = first["joins"].pop(0)  # the replay has this join more at the first cut
    second["joins"].append([9999, 0, 9999, 1])  # and this one fewer at the second
    record["poses"][2]["Tx"] += 10.0  # the third section 10 Å away in the bundle
    # the cut's pose (the third section on the second) then moves every point by this much
    moved = float(np.linalg.norm(Pose.from_dict(record["poses"][1]).inverse().matrix @ [10, 0]))
    edited = _rewrite(
        shared_case.bundle,
        tmp_path / "edited.zip",
        replace={"run/stitch_record.json": json.dumps(record, indent=1).encode()},
    )
    here = _copy_out(out, tmp_path / "out")
    comparison = compare(edited, here)
    assert not comparison.same
    a, b = first["label"], second["label"]
    assert comparison.verdict == (
        f"differs: stitch_record.json; joins changed at {a} (1 added, 0 removed), "
        f"{b} (0 added, 1 removed)"
    )
    line_a = next(line for line in comparison.lines if line.startswith(f"  {a}:"))
    line_b = next(line for line in comparison.lines if line.startswith(f"  {b}:"))
    n = len(first["joins"])
    assert f"{n} joins in the bundle, {n + 1} now; 1 added, 0 removed" in line_a
    assert "the pose moved at most 0.00 Å and 0.0000°" in line_a
    assert "0 added, 1 removed" in line_b
    assert f"the pose moved at most {moved:.2f} Å and 0.0000°" in line_b
    assert f"    added   {dropped}" in comparison.lines
    assert "    removed [9999, 0, 9999, 1]" in comparison.lines
    cuts = {c["label"]: c for c in comparison.to_dict()["cuts"]}
    assert cuts[a]["added"] == [dropped] and cuts[b]["removed"] == [[9999, 0, 9999, 1]]
    assert abs(cuts[b]["pose_A"] - moved) < 1e-6 and 9.9 < moved < 10.1
    assert cuts[a]["pose_A"] == 0.0 and cuts[a]["pose_deg"] == 0.0
    assert (here / "replay_check.txt").read_text(encoding="utf-8").splitlines() == comparison.lines


def test_another_machine_is_named_in_the_verdict(tmp_path, shared_case, replayed):
    _, out = replayed

    def linux(m):
        m["machine"] = OTHER_MACHINE

    other = _rewrite(shared_case.bundle, tmp_path / "linux.zip", manifest=linux)
    comparison = compare(other, _copy_out(out, tmp_path / "same"))
    assert comparison.same
    assert comparison.verdict == (
        "same as the bundle, which was made on Linux x86_64 with openblas 0.3.27"
    )
    assert comparison.to_dict()["machine"] == "Linux x86_64 with openblas 0.3.27"

    with Bundle(shared_case.bundle) as b:
        record = json.loads(b.read_bytes("run/stitch_record.json"))
    record["poses"][1]["Angle"] += 1e-12  # the last digits of a fit
    both = _rewrite(
        other,
        tmp_path / "linux-differs.zip",
        replace={"run/stitch_record.json": json.dumps(record, indent=1).encode()},
    )
    comparison = compare(both, _copy_out(out, tmp_path / "differs"))
    assert not comparison.same
    assert comparison.verdict == (
        "differs: stitch_record.json; the bundle was made on Linux x86_64 with openblas "
        "0.3.27: differences in the last digits are expected"
    )


def test_a_newer_version_is_the_same_once_the_version_is_set_equal(tmp_path, shared_case, replayed):
    _, out = replayed
    with Bundle(shared_case.bundle) as b:
        text = b.read_bytes("run/stitch_record.json").decode()
    old = json.loads(text)["pandorica_version"]
    older = text.replace(f'"pandorica_version": "{old}"', '"pandorica_version": "1.0.0"', 1)
    bundle = _rewrite(
        shared_case.bundle,
        tmp_path / "older.zip",
        replace={"run/stitch_record.json": older.encode()},
    )
    comparison = compare(bundle, _copy_out(out, tmp_path / "out"))
    assert comparison.same, comparison.lines
    line = next(line for line in comparison.lines if line.startswith("  stitch_record.json"))
    assert line.endswith(
        f"same bytes once pandorica_version is set equal (bundle 1.0.0, replay {old})"
    )


def test_a_setting_this_version_does_not_take_is_dropped_with_a_note(tmp_path, small_bundle):
    def renamed(m):
        m["settings"]["old_option"] = 3

    bundle = _rewrite(small_bundle, tmp_path / "old.zip", manifest=renamed)
    result = replay(bundle, tmp_path / "out", log=_quiet)
    comparison = result["comparison"]
    assert comparison.same, comparison.lines
    note = "setting old_option = 3 dropped: this pandorica's run_stitch does not take it"
    assert comparison.notes == [note]
    assert f"  {note}" in (tmp_path / "out" / "replay_check.txt").read_text().splitlines()


def test_an_old_use_gpu_none_replays_as_on_with_a_note(tmp_path, small_bundle):
    # before 1.17.0 use_gpu took None, which meant what True means now
    def old(m):
        m["settings"]["use_gpu"] = None

    bundle = _rewrite(small_bundle, tmp_path / "old.zip", manifest=old)
    result = replay(bundle, tmp_path / "out", log=_quiet)
    comparison = result["comparison"]
    assert comparison.same, comparison.lines
    assert "setting use_gpu = None read as True (its meaning)" in comparison.notes


def test_a_stale_file_in_the_output_folder_does_not_change_the_verdict(tmp_path, small_bundle):
    out = tmp_path / "out"
    out.mkdir()
    removed = "stitched_spatialGraph_removed.am"
    stale = out / removed  # an earlier run's; neither this bundle nor its replay has one
    stale.write_bytes(b"an earlier run's removed tracks")
    with Bundle(small_bundle) as b:
        assert f"run/{removed}" not in b.names()
    result = replay(small_bundle, out, log=_quiet)
    assert "removed" not in result
    comparison = result["comparison"]
    assert comparison.same, comparison.lines
    assert removed not in comparison.files
    assert stale.read_bytes() == b"an earlier run's removed tracks"  # left as it was

    # a file the replay did not write is never taken for its output, though it is there
    partial = compare(small_bundle, out, written={"graph": result["graph"]})
    assert partial.files["stitch_record.json"] == "in the bundle, not written by the replay"
    assert not partial.same


# --------------------------------------------------------------------------- #
# The command and untrusted bundles
# --------------------------------------------------------------------------- #
def test_the_replay_command_prints_the_verdict(tmp_path, small_bundle):
    out = tmp_path / "out"
    stale = out / ".bundle_inputs" / "old.mrc"  # an earlier replay's: emptied first
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    res = CliRunner().invoke(cli.main, ["replay", str(small_bundle), str(out)], env=WIDE)
    assert res.exit_code == 0, res.output
    assert "verdict  same as the bundle" in res.output
    assert str(out / "replay_check.txt") in res.output
    assert not stale.exists()

    res = CliRunner().invoke(
        cli.main, ["replay", str(small_bundle), str(tmp_path / "json"), "--json"], env=WIDE
    )
    assert res.exit_code == 0, res.output
    facts = json.loads(res.output)
    assert facts["same"] is True and facts["verdict"] == "same as the bundle"
    assert [c["label"] for c in facts["cuts"]] == ["sec01->sec02", "sec02->sec03"]

    lacking, k = _drop_plane(small_bundle, tmp_path / "lacking.zip")
    res = CliRunner().invoke(cli.main, ["replay", str(lacking), str(tmp_path / "x")], env=WIDE)
    assert res.exit_code == 1
    assert "cannot replay" in res.output and f"plane {k}" in res.output
    assert "sec02" in res.output


def test_the_replay_command_refuses_a_broken_bundle_in_a_panel(tmp_path, small_bundle, monkeypatch):
    def refused(path, *words) -> None:
        res = CliRunner().invoke(cli.main, ["replay", str(path), str(tmp_path / "x")], env=WIDE)
        assert res.exit_code == 1 and isinstance(res.exception, SystemExit), res.output
        assert "cannot replay" in res.output, res.output
        for word in words:
            assert word in res.output, res.output

    junk = tmp_path / "junk.zip"
    junk.write_bytes(b"not a ZIP file at all")
    refused(junk, "BadZipFile")

    def text(m):
        m["settings"]["warp_coarse_px"] = "8"

    def word(m):
        m["settings"]["refine_tracks"] = "yes"

    refused(_rewrite(small_bundle, tmp_path / "text.zip", manifest=text), "warp_coarse_px", "'8'")
    refused(_rewrite(small_bundle, tmp_path / "word.zip", manifest=word), "refine_tracks", "'yes'")

    # whatever else a bundle's values break deep in the run
    import pandorica.share.replay as replay_module

    def deep(*args, **kwargs):
        raise TypeError("'<=' not supported between instances of 'str' and 'int'")

    monkeypatch.setattr(replay_module, "replay", deep)
    refused(small_bundle, "TypeError", "not supported")


@pytest.mark.parametrize(
    "error", [KeyError("field_1"), IndexError("index 9 is out of bounds"), ZeroDivisionError()]
)
def test_the_replay_command_puts_a_lookup_or_arithmetic_error_in_its_panel(
    tmp_path, monkeypatch, error
):
    """What a crafted bundle's values break deep in the run is a "cannot replay" panel, not a
    traceback."""
    import pandorica.share.replay as replay_module

    def deep(*args, **kwargs):
        raise error

    monkeypatch.setattr(replay_module, "replay", deep)
    bundle = tmp_path / "case.zip"
    bundle.write_bytes(b"")
    res = CliRunner().invoke(cli.main, ["replay", str(bundle), str(tmp_path / "x")], env=WIDE)
    assert res.exit_code == 1 and isinstance(res.exception, SystemExit), res.output
    assert "cannot replay" in res.output and type(error).__name__ in res.output


def test_a_replay_never_writes_into_a_stitch_run_s_folder(tmp_path, small_bundle):
    out = tmp_path / "run"
    out.mkdir()
    record = out / "stitch_record.json"  # a stitch run's results, not an earlier replay's
    record.write_text("{}")
    with pytest.raises(ValueError, match="OUTPUT holds a stitch run's results: choose an empty"):
        replay(small_bundle, out, log=_quiet)
    assert sorted(p.name for p in out.iterdir()) == ["stitch_record.json"]
    assert record.read_text() == "{}"
    res = CliRunner().invoke(cli.main, ["replay", str(small_bundle), str(out)], env=WIDE)
    assert res.exit_code == 1 and "cannot replay" in res.output, res.output
    assert "choose an empty folder" in res.output

    # an earlier replay's folder (it has its check) is replayed into again
    (out / "replay_check.txt").write_text("an earlier replay's check")
    result = replay(small_bundle, out, log=_quiet)
    assert result["comparison"].same, result["comparison"].lines
    assert record.read_text() != "{}"


@pytest.mark.parametrize(
    "name",
    [
        "inputs/../evil.txt",
        "inputs/../../evil.txt",
        "inputs/sub/../../../evil.txt",
        "inputs/..\\..\\evil.txt",
        "inputs//evil.txt",
        "inputs/..",
        "inputs/sec04.mrc",  # a plain name, but no section's file
    ],
)
def test_a_bundle_entry_with_a_crafted_path_is_never_written_outside(tmp_path, small_bundle, name):
    crafted = _rewrite(small_bundle, tmp_path / "bundles" / "crafted.zip", add={name: b"evil"})
    out = tmp_path / "a" / "b" / "out"
    with pytest.raises(ValueError, match=re.escape(name)):
        replay(crafted, out, log=_quiet)
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.suffix != ".zip":
            assert path.read_bytes() != b"evil", path


@pytest.mark.parametrize("with_entry", [False, True])
def test_a_section_naming_a_volume_with_a_path_is_refused(tmp_path, small_bundle, with_entry):
    def outside(m):
        m["sections"][0]["volume"] = "../sec01.mrc"

    # with the entry too, the section names it: only the file-name check stops it
    add = {"inputs/../sec01.mrc": b"evil"} if with_entry else None
    crafted = _rewrite(small_bundle, tmp_path / "c" / "crafted.zip", manifest=outside, add=add)
    with pytest.raises(ValueError, match=re.escape("../sec01.mrc")):
        replay(crafted, tmp_path / "a" / "out", log=_quiet)
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.suffix != ".zip":
            assert path.read_bytes() != b"evil", path


@pytest.mark.parametrize(
    "name, plain",
    [
        ("sec01.mrc", True),
        ("sec 01_spatialGraph.am", True),
        ("", False),
        (".", False),
        ("..", False),
        ("a/b.mrc", False),
        ("/b.mrc", False),
        ("..\\b.mrc", False),
        ("b\0.mrc", False),
    ],
)
def test_only_a_plain_file_name_is_written_from_inputs(name, plain):
    assert _plain_name(name) is plain
