# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Render the run report page from its view (:func:`.view.build_view`) with Jinja2.

Every value is escaped for HTML; the data the page's scripts read is written with ``tojson``,
which escapes ``<``, ``>`` and ``&``, so a section name cannot close its script tag. The page is
written to a temporary file in the same folder and renamed, so a browser never sees half a page.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from functools import cache
from importlib import resources

import jinja2


@cache
def _template() -> jinja2.Template:
    env = jinja2.Environment(
        autoescape=True,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    text = resources.files("pandorica.stitch.report").joinpath("template.html").read_text("utf-8")
    return env.from_string(text)


def render_page(view: dict) -> str:
    """The page's HTML."""
    return _template().render(**view)


def write_page(path: str, view: dict) -> None:
    """Write the page to ``path`` whole: through a temporary file in the same folder."""
    html = render_page(view)
    folder = os.path.dirname(os.path.abspath(path))
    # Opened with "x" (not mkstemp, which makes it readable by its owner only), so the page
    # gets the permissions of any new file, as the log and the volume do.
    tmp = os.path.join(folder, f".stitch_report.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(html)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
