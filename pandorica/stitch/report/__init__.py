# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
The run report: what a stitch run writes about itself.

``stitch_log.txt`` (:mod:`.journal`) is written line by line as the run goes; ``stitch_report.html``
(:mod:`.render`, from :mod:`.view`) is rebuilt after each step. The page's seam pictures come from
:mod:`.seams`, its resource chart from :mod:`.resources`.
"""
