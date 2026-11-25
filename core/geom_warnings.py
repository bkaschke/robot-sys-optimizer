"""Collision geometry that could not be read (v14 #8).

Where a collision mesh is missing or broken, the code falls back (the part's simplified visual
mesh, a carrier body's visual mesh, a tool's visual geometry). That fallback changes what the
checks test, so it must not be silent: each fallback calls ``warn``; a planner job ``drain``s the
messages, shows them in the log and writes them into the plan's provenance. Messages are kept
until drained (once per message), so every job that hit a fallback reports it.
"""

from __future__ import annotations

import logging
import threading

_LOCK = threading.Lock()
_PENDING: dict[str, None] = {}  # insertion-ordered set
_log = logging.getLogger("rso.geometry")


def warn(msg: str) -> None:
    with _LOCK:
        new = msg not in _PENDING
        _PENDING[msg] = None
    if new:
        _log.warning(msg)


def drain() -> list[str]:
    """The messages since the last drain (each once), oldest first."""
    with _LOCK:
        out = list(_PENDING)
        _PENDING.clear()
    return out
