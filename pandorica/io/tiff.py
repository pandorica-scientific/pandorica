# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Multi-page TIFF stacks (``.tif``, ``.tiff``) as volumes, read page range by page range.

One file is one section; each page is one Z slice. Pages are read with OpenCV (already a
dependency) with ``IMREAD_UNCHANGED``, always passed by keyword: as a fourth positional
argument OpenCV 5.1 takes it for ``mats``, and without it the page-range call converts
16-bit pages to 8-bit.

**Rows are reversed on reading.** TIFF stores the top line of a page first; IMOD
(``tif2mrc``, ``newstack``, 3dmod) puts that line at ``y = ny - 1``. Reversing the rows
gives a TIFF the same index frame as its ``tif2mrc`` conversion, so an IMOD model drawn on
the TIFF in 3dmod lines up with it, and the stitched MRC shows the same way up.

A TIFF carries no reliable pixel size: ``pixel_size`` is ``None`` and the stitcher asks for
``--pixel-size``.
"""

from __future__ import annotations

import re
import struct
from os import path as _osp
from typing import Optional

import cv2
import numpy as np

from pandorica.io._raw import ZIndexedVolume, _check_downscale

_TYPES = {np.dtype(t) for t in ("u1", "i1", "u2", "i2", "f4")}


class TiffFormatError(ValueError):
    """A TIFF file that cannot be read correctly as one volume."""


def _imagej_images(path: str) -> Optional[int]:
    """The ``images=N`` count of an ImageJ description in the first directory, if any.

    ImageJ writes stacks over 4 GB with one directory entry and the page count in the
    description, so OpenCV would see one page. Only classic TIFF (magic 42) is checked.
    """
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:2] == b"II":
            bo = "<"
        elif head[:2] == b"MM":
            bo = ">"
        else:
            return None
        if len(head) < 8 or struct.unpack(bo + "H", head[2:4])[0] != 42:
            return None
        f.seek(struct.unpack(bo + "I", head[4:8])[0])
        raw_n = f.read(2)
        if len(raw_n) < 2:
            return None
        entries = f.read(12 * struct.unpack(bo + "H", raw_n)[0])
        for i in range(0, len(entries) - 11, 12):
            tag, typ, count = struct.unpack(bo + "HHI", entries[i : i + 8])
            if tag != 270 or typ != 2:
                continue
            if count <= 4:
                text = entries[i + 8 : i + 8 + count]
            else:
                f.seek(struct.unpack(bo + "I", entries[i + 8 : i + 12])[0])
                text = f.read(count)
            m = re.search(r"^images=(\d+)", text.decode("latin-1"), re.MULTILINE)
            return int(m.group(1)) if m else None
    return None


class LazyTiffVolume(ZIndexedVolume):
    """
    A read-only ``[Z, Y, X]`` view of a multi-page TIFF that reads only the pages asked for.

    Same interface as :class:`pandorica.io.amira.LazyAmiraVolume`. Pages keep their type
    (unsigned 8-bit, signed and unsigned 16-bit, 32-bit float); signed 8-bit pages come out
    as ``uint8`` shifted by 128. Attributes for checking IMOD models: ``dims`` (full
    resolution), ``spacing`` (1.0 Å, as 3dmod reads a TIFF without calibration),
    ``imod_origin`` and ``tilt_angles`` (zeros).

    :param path: the ``.tif`` / ``.tiff`` file.
    :param downscale: integer decimation step for all three axes (``>= 1``).
    :raises TiffFormatError: on opening, for a file with one page, an ImageJ page count that
        differs from the directory count, or pages that are not one-channel images of a
        supported type; on reading, for a page whose size or type differs from the first.
    """

    format = "tiff"

    def __init__(self, path: str, downscale: int = 1):
        name = _osp.basename(path)
        self.path = path
        self.downscale = _check_downscale(downscale)
        n = int(cv2.imcount(path, flags=cv2.IMREAD_UNCHANGED))
        if n == 0:
            raise TiffFormatError(f"{name}: not a TIFF file OpenCV can read")
        if n == 1:
            raise TiffFormatError(
                f"{name}: one page only; a section must be a multi-page TIFF stack "
                "(one page per Z slice)"
            )
        images = _imagej_images(path)
        if images is not None and images != n:
            raise TiffFormatError(
                f"{name}: the ImageJ description says images={images} but the file has {n} "
                "pages (ImageJ stacks over 4 GB are stored this way); save it as a standard "
                "multi-page TIFF or as MRC"
            )
        first = self._page(0)
        if first.ndim != 2:
            raise TiffFormatError(
                f"{name}: pages have {first.shape[2]} channels; one channel (grey) is required"
            )
        if first.dtype not in _TYPES:
            raise TiffFormatError(
                f"{name}: pages of type {first.dtype} are not supported "
                "(uint8, int8, uint16, int16 or float32 are)"
            )
        self._page_shape = first.shape
        self._page_dtype = first.dtype
        self._shift = first.dtype == np.int8
        self.dims = (n, int(first.shape[0]), int(first.shape[1]))
        d = self.downscale
        self.shape = tuple(-(-k // d) for k in self.dims)
        self.dtype = np.dtype(np.uint8) if self._shift else first.dtype
        self.pixel_size: Optional[float] = None
        self.spacing = (1.0, 1.0, 1.0)
        self.origin = np.zeros(3)
        self.imod_origin = (0.0, 0.0, 0.0)
        self.tilt_angles = (0.0, 0.0, 0.0)

    def _pages(self, start: int, count: int):
        ok, pages = cv2.imreadmulti(
            self.path, start=int(start), count=int(count), flags=cv2.IMREAD_UNCHANGED
        )
        if not ok or len(pages) != count:
            raise TiffFormatError(
                f"{_osp.basename(self.path)}: pages {start}..{start + count - 1} could not be read"
            )
        return pages

    def _page(self, k: int) -> np.ndarray:
        return self._pages(k, 1)[0]

    def _prepare(self, page: np.ndarray, k: int) -> np.ndarray:
        if page.shape != self._page_shape or page.dtype != self._page_dtype:
            raise TiffFormatError(
                f"{_osp.basename(self.path)}: page {k} is {page.shape} {page.dtype}, page 0 is "
                f"{self._page_shape} {self._page_dtype}; all pages must match"
            )
        d = self.downscale
        return page[::-1, :][::d, ::d]

    def _read(self, ks: range) -> np.ndarray:
        d = self.downscale
        out = np.empty((len(ks), self.shape[1], self.shape[2]), self._page_dtype)
        if d == 1 and ks.step == 1 and len(ks) > 0:
            for i, page in enumerate(self._pages(ks.start, len(ks))):
                out[i] = self._prepare(page, ks.start + i)
        else:
            for i, k in enumerate(ks):
                out[i] = self._prepare(self._page(k * d), k * d)
        if self._shift:
            u = out.view(np.uint8)
            np.add(u, 128, out=u, casting="unsafe")
            return u
        return out
