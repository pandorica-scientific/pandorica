# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
napari plugin for *visually validating* the serial-section stitching pipeline on
real ``.am`` datasets, and for recording coarse-alignment **ground truth** by hand.

Four dock widgets and a reader are contributed (see ``napari.yaml``):

* **Serial Section Stitcher** (:class:`._widget.StitchValidatorWidget`) — load a
  folder of section ``.am`` image + ``*_spatialGraph.am`` files, run the stitch,
  overlay the raw vs. aligned microtubules (and optionally the volumes), inspect
  the per-interface QC, and export the stitched volume + merged microtubules.
* **Coarse GT Recorder** (:class:`._widget.CoarseGTWidget`) — step through each
  interface n→n+1, manually rotate/translate the moving bottom-face over the fixed
  top-face until the microtubules line up, and save the per-interface coarse
  ``{angle, tx, ty, sx, sy}`` and its rotation centre ``(cx, cy)`` as ground truth
  (``coarse_gt.json``).
* **Spatial Graph Inspector** (:class:`._widget.SpatialGraphInspectorWidget`) — colour
  and filter one stitched graph by its per-filament diagnostics.
* **Warp / Match Inspector** (:class:`._widget.WarpMatchInspectorWidget`) — overlay the
  matches and warp field from a ``stitch_inspect.npz`` (``pandorica stitch --save-inspect``).

Run it (the conda env ships both napari and pandorica)::

    conda run -n xyz napari            # then Plugins → PANDORICA Serial Section Stitcher ...
    # or headless launch with a folder pre-loaded:
    conda run -n xyz python -m pandorica.napari <dataset_dir>
"""
