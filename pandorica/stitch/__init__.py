# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Serial-section tomogram stitcher (MT-based, with image-only fallback).

This is the self-contained stitching core. The headless entry point is
``run_stitch``.

Layout:
    cli           headless ``run_stitch`` orchestration + reporting
    dataset       serial-section data model (``Dataset``, ``Section``,
                  ``load_dataset``); format-level Amira I/O lives in
                  ``pandorica.io.amira``.
    cuts          each cut placed and joined, and the sections' poses (``stitch_sections``)
    chain         the pieces of a microtubule as one filament; joint angles
    possible      the possible joins in the exported files
    stitch        stitched-output export (``export_stitched``)
    image_pose    image-only poses (no-MT fallback)
    image_warp    image-fill residual warps for MT-free regions
    parallel      the worker processes that take the cuts side by side
    geometry      pose <-> pixel math
    match         image block-matching metrics
    accel         GPU/CPU device selection
    matching/     microtubule ends at a face (mt_endpoints), where a section lies on the one
                  below (placement), which microtubules continue (joins)
    transform/    poses, guarded TPS warp of the image fill, slice applier, diagnostics
    refine/       the track clean-up
    report/       the log, the report page, the resources
"""
