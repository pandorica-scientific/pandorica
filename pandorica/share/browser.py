# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Opening the upload form in the user's browser, only where a desktop is there to show it."""

from __future__ import annotations

import os
import platform
import threading
import webbrowser

# Text browsers would take over the terminal the run is printed in.
_TEXT_BROWSERS = ("lynx", "links", "elinks", "w3m", "www-browser")
_SSH = ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")
_WAIT_SECONDS = 5.0


def has_desktop(env=None, system: str | None = None) -> bool:
    """Whether a browser window can be shown: a desktop session that is not over SSH."""
    env = os.environ if env is None else env
    system = platform.system() if system is None else system
    if any(env.get(name) for name in _SSH):
        return False
    if system in ("Darwin", "Windows"):
        return True
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def open_form(url: str, opener=None) -> bool:
    """Open ``url`` in a graphical browser; ``False`` when none is there or it would be a text one.

    Waits at most 5 s: some controllers wait for the browser to exit. ``opener`` is the
    ``webbrowser`` module by default; tests pass their own.
    """
    opener = webbrowser if opener is None else opener
    try:
        controller = opener.get()
    except Exception:  # webbrowser.Error: no browser found
        return False
    name = os.path.basename(str(getattr(controller, "name", "") or "")).lower()
    if any(name == text or name.startswith(text) for text in _TEXT_BROWSERS):
        return False
    result: list[bool] = []

    def _open() -> None:
        try:
            result.append(bool(controller.open(url, new=2)))
        except Exception:
            result.append(False)

    thread = threading.Thread(target=_open, daemon=True)
    thread.start()
    thread.join(_WAIT_SECONDS)
    return result[0] if result else True  # still running: the browser is up
