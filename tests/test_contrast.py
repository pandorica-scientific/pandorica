"""A section stored with the other contrast is found and read flipped
(pandorica.stitch.contrast; 1.17.0)."""

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from pandorica.stitch import dataset as io
from pandorica.stitch import image_pose as ip
from pandorica.stitch.contrast import (
    InvertedVolume,
    check_contrast,
    face_asymmetry,
    flip_values,
    mirror_constant,
)
from tests.mrc_helpers import make_mrc


def _face(size=256, seed=0):
    """A bright face with dark dense specks, as a tomogram with dense matter dark: a long
    dark tail in its histogram."""
    rng = np.random.default_rng(seed)
    face = 170.0 + 25.0 * gaussian_filter(rng.normal(0, 1, (size, size)), 2.0)
    specks = gaussian_filter((rng.random((size, size)) < 0.01).astype(float), 1.5)
    face -= 110.0 * specks / specks.max()
    return np.clip(face, 1, 255).astype(np.float32)


def _shifted(face, t, seed):
    h, w = face.shape
    m = np.float64([[1, 0, t[0]], [0, 1, t[1]]])
    out = cv2.warpAffine(face, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed)
    return np.clip(out + rng.normal(0, 2.0, out.shape), 1, 255).astype(np.float32)


def _section(name, i, face):
    s = io.Section(name=name, index=i, image_path="mem", coord_path=None, coords=np.empty((0, 4)))
    s._volume = np.repeat(face[None], 3, axis=0)
    return s


def _faces():
    faces = [_face(seed=3)]
    for k in (1, 2):
        faces.append(_shifted(faces[-1], (4.0 * k, -3.0), seed=k))
    return faces


def _stack(inverted=(), faces=None, invert=lambda f: 255.0 - f):
    faces = [invert(f) if k in inverted else f for k, f in enumerate(faces or _faces())]
    return io.Dataset(folder="mem", sections=[_section(f"s{k}", k, f) for k, f in enumerate(faces)])


def _check(ds, **kw):
    return check_contrast(ds, load_downscale=1, n_slices=3, match_search=40, **kw)


# Stand-ins for the image step's rotation sweep (``image_pose._agree_rotation``), which costs
# seconds a cut on these faces. The sweep itself decides in
# test_an_inverted_section_is_found_confirmed_and_read_flipped (8-bit values) and in
# test_twelve_bit_data_inverted_in_sixteen_bits_comes_back_at_its_own_level (values to 4,095),
# which keep it real.
def _support_by_correlation(fixed, moving, center, *, mk):
    """Support that still tells flipped from stored: the best correlation of the two faces'
    grey values over all shifts (0.93 to 0.95 here at the true shift), which a face of the
    other contrast reaches at none (0.05 to 0.09)."""
    a = (fixed - fixed.mean()) / fixed.std()
    b = (moving - moving.mean()) / moving.std()
    corr = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape) / a.size
    return {"support": 100.0 * max(float(corr.max()), 0.0)}, None


def _same_support(*args, **kwargs):
    """Support that does not depend on the faces: flipped or not, the same."""
    return {"support": 10.0}, None


# --------------------------------------------------------------------------- #
# the evidence
# --------------------------------------------------------------------------- #
def test_dense_dark_has_a_dark_tail_and_the_flip_a_bright_one():
    face = _face()
    assert face_asymmetry(face) < -0.1
    assert face_asymmetry(255.0 - face) > 0.1


def test_no_data_is_left_out_of_the_asymmetry():
    face = _face()
    padded = np.zeros((300, 300), np.float32)
    padded[:256, :256] = face
    padded[280, 280] = np.nan
    assert face_asymmetry(padded) == pytest.approx(face_asymmetry(face))
    assert face_asymmetry(np.zeros((50, 50))) is None


def test_the_flip_mirrors_every_value_about_its_pivot_in_its_own_type():
    a = np.array([0, 1, 100, 254, 255], np.uint8)
    out = flip_values(a, 255)
    assert out.tolist() == [255, 254, 155, 1, 0] and out.dtype == np.uint8
    assert np.array_equal(flip_values(255 - a, 255), a)  # a file inverted as 255 - v comes back
    assert flip_values(a, 200.4).tolist() == [200, 199, 100, 0, 0]  # rounded, kept in range
    assert flip_values(np.array([-5, 0, 7], np.int16), -1).tolist() == [4, -1, -8]
    f = np.array([0.0, 2.5, -3.0], np.float32)
    flipped = flip_values(f, 1.0)
    assert flipped.tolist() == [1.0, -1.5, 4.0] and flipped.dtype == np.float32


@pytest.mark.parametrize(
    "dtype, largest, level, want",
    [
        (np.uint8, 250, 294.5, 255),  # the only exact mirror of 8 bits, whatever the level
        (np.uint16, 4079, 4100, 4095),  # 12-bit data inverted as 4095 - v
        (np.uint16, 64000, 65500, 65535),  # the type's own range
        (np.float32, 2.5, 0.3, 0),  # a negation
        (np.float32, 250.0, 260.0, 255),  # 8-bit values stored as decimals
        (np.int16, 3000, -0.6, -1),  # the type's own min + max
        (np.int16, 3000, 0.2, 0),
        (np.float16, 900.0, 4000.0, 1023),  # half precision holds no larger mirror exactly
        (np.float16, 30000.0, 65000.0, 0),
    ],
)
def test_the_mirror_is_an_exact_one_nearest_the_stack_s_level(dtype, largest, level, want):
    assert mirror_constant(dtype, largest, level) == want


def test_a_half_precision_flip_stays_finite():
    f = np.array([-65504.0, 0.0, 1000.0], np.float16)
    flipped = flip_values(f, 1023.0)
    assert flipped.dtype == np.float16
    assert flipped.tolist() == [65504.0, 1023.0, 23.0]  # kept in the type's range


def test_padding_from_before_the_inversion_reads_as_no_data_again(monkeypatch):
    # a section inverted as 255 - v after zero padding was added (padding stored as 255),
    # beside brighter sections: the level alone would put c at 294 and the padding at 40
    monkeypatch.setattr(ip, "_agree_rotation", _support_by_correlation)
    faces = _faces()
    padded = []
    for k, f in enumerate(faces):
        f = f.copy() if k != 1 else np.clip(f - 45.0, 1, 255)  # the middle section darker
        f[:20] = 0.0
        padded.append(f)
    ds = _stack(inverted=(1,), faces=padded)
    for s in ds.sections:
        s._volume = s._volume.astype(np.uint8)
    stored = ds.sections[1]._volume.copy()
    report = _check(ds)
    assert report.flipped == [1] and ds.sections[1].contrast_pivot == 255.0
    flipped = ds.sections[1]._volume
    assert (flipped[:, :20] == 0).all()  # no data again
    assert np.array_equal(flipped.astype(int), 255 - stored.astype(int))  # nothing clipped


def test_a_volume_flips_slice_by_slice_as_a_whole_would():
    a = np.arange(60, dtype=np.uint16).reshape(3, 4, 5) * 1000
    assert np.array_equal(flip_values(a, 70000.0), [flip_values(p, 70000.0) for p in a])


def test_inverted_volume_reads_flipped_by_slice_and_by_box():
    class Reader:
        shape, dtype = (1, 2, 2), np.dtype(np.float32)
        a = np.array([[[0, 10], [20, 30]]], np.float32)

        def __getitem__(self, key):
            return self.a[key]

        def crop(self, lo, hi):
            return self.a[:, lo[1] : hi[1], lo[2] : hi[2]], np.asarray(lo)

    vol = InvertedVolume(Reader(), 30.0)
    assert vol[0].tolist() == [[30, 20], [10, 0]] and vol.shape == (1, 2, 2)
    block, lo = vol.crop((0, 1, 0), (1, 2, 2))  # never the reader's own, unflipped
    assert block.tolist() == [[[10, 0]]] and lo.tolist() == [0, 1, 0]

    class NoBoxes:  # as a TIFF reader: slices only
        shape, dtype = (1, 2, 2), np.dtype(np.float32)

        def __getitem__(self, key):
            return Reader.a[key]

    assert not hasattr(InvertedVolume(NoBoxes(), 30.0), "crop")


# --------------------------------------------------------------------------- #
# the stack
# --------------------------------------------------------------------------- #
def test_a_stack_of_one_contrast_is_read_as_stored():
    ds = _stack()
    report = _check(ds)
    assert report.reference == -1 and not report.suspects and not report.flipped
    assert report.lines(ds.names) == ["contrast: dense parts dark in all 3 sections"]
    assert all(s.contrast_pivot is None for s in ds.sections)


def test_an_inverted_section_is_found_confirmed_and_read_flipped():
    ds = _stack(inverted=(1,))
    in_memory = ds.sections[1]._volume
    stored = in_memory.copy()
    report = _check(ds)
    assert report.suspects == [1] and report.flipped == [1]
    support_stored, support_flipped = report.support[(1, 1)]
    assert support_flipped > support_stored
    s = ds.sections[1]
    assert s.contrast_pivot == report.pivots[1]
    assert np.array_equal(s._volume, flip_values(stored, s.contrast_pivot))
    assert np.shares_memory(s._volume, in_memory)  # flipped in place: no second copy
    line = report.lines(ds.names)[0]
    assert "s1 has dense parts bright (most sections dark)" in line
    assert "read flipped, v -> 255 - v" in line
    # the flipped section sits at the other sections' grey level
    assert np.median(s._volume) == pytest.approx(np.median(ds.sections[0]._volume), abs=2.0)


def test_twelve_bit_data_inverted_in_sixteen_bits_comes_back_at_its_own_level():
    # 12-bit values in a uint16 file, inverted as 4095 - v: mirroring about the type's range
    # (65535 - v) put it near white. The real sweep confirms it on values of this range.
    faces = [np.rint(f * 16).astype(np.float32) for f in _faces()]  # 16 .. 4080
    ds = _stack(inverted=(1,), faces=faces, invert=lambda f: 4095.0 - f)
    for s in ds.sections:
        s._volume = s._volume.astype(np.uint16)
    report = _check(ds)
    assert report.flipped == [1]
    support_stored, support_flipped = report.support[(1, 1)]
    assert support_flipped > support_stored
    flipped = ds.sections[1]._volume
    assert flipped.dtype == np.uint16
    assert np.median(flipped) == pytest.approx(np.median(faces[1]), rel=0.01)


def test_a_suspect_the_images_do_not_confirm_is_read_as_stored(monkeypatch):
    ds = _stack(inverted=(1,))
    monkeypatch.setattr(ip, "_agree_rotation", _same_support)
    report = _check(ds)
    assert report.suspects == [1] and report.flipped == []
    assert ds.sections[1].contrast_pivot is None
    line = report.lines(ds.names)[0]
    assert "agree no better flipped" in line and "read as stored" in line


@pytest.mark.parametrize("inverted", [0, 1])
def test_a_tie_takes_dense_dark_as_the_rule(inverted, monkeypatch):
    # the rule decides the suspect before the images are asked
    monkeypatch.setattr(ip, "_agree_rotation", _same_support)
    ds = _stack(inverted=(inverted,))
    ds.sections = ds.sections[:2]
    report = _check(ds)
    assert report.reference == -1 and report.suspects == [inverted] and report.tie
    assert "(as many sections the other way; the rule: dark)" in report.lines(ds.names)[0]


def test_a_section_file_is_read_flipped(tmp_path):
    data = np.full((4, 20, 30), 100, np.uint8)
    data[:, 5, 5] = 0
    make_mrc(tmp_path / "sec00.mrc", data)
    ds = io.load_dataset(str(tmp_path))
    s = ds.sections[0]
    s.contrast_pivot = 255.0
    vol = s.open_volume()
    assert vol[0][0, 0] == 155 and vol[0][5, 5] == 255
