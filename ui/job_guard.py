"""v14 #1-2: one guard for the GUI's background jobs.

Every panel that runs a job in a thread has ``_thread`` (``threading.Thread | None``) and
``_cancel`` (``threading.Event``). This module

- lets one ``start()`` at a time through (``exclusive``): the busy check and the claim are one
  step under a lock, so a double click or two pool threads cannot start two jobs;
- stops every registered job of a session before the session is replaced by another project
  (``stop_all``), so a late result never lands in the newly opened project;
- numbers the session's contents (``Session.generation``): a job remembers the generation it
  started on and drops its messages when the session moved on (``current``), the safety net
  for a job that did not stop in time.

Never call ``stop_all`` while holding ``ui.session_lock.LOCK``: the jobs take that lock to
deliver their results, so joining them under it would deadlock.
"""

from __future__ import annotations

import functools
import threading
import time

_CLAIM = threading.Lock()


def register(session, *panels) -> None:
    """Panels whose jobs belong to ``session`` (stopped by ``stop_all``)."""
    for p in panels:
        if p is not None and p not in session.job_panels:
            session.job_panels.append(p)


def running(session) -> list:
    return [p for p in session.job_panels if _alive(p)]


def _alive(panel) -> bool:
    t = getattr(panel, "_thread", None)
    return bool(getattr(panel, "_starting", False)) or (t is not None and t.is_alive())


def claim(panel) -> bool:
    """True when ``panel`` may start a job (and from now on counts as busy)."""
    with _CLAIM:
        if _alive(panel):
            return False
        panel._starting = True
        return True


def release(panel) -> None:
    panel._starting = False


def exclusive(fn):
    """Decorator for a panel's ``start(self, event=None, ...)``: refuses while a job of the
    panel runs or is being started; the claim ends when ``start`` returns (by then the job's
    thread is in ``_thread``, which keeps the panel busy)."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if not claim(self):
            from ui.widgets import notify

            event = args[0] if args else kwargs.get("event")
            return notify(event, "Busy", "This run is already going: wait or press Cancel")
        try:
            return fn(self, *args, **kwargs)
        finally:
            release(self)

    return wrapper


def stop_all(session, timeout: float = 20.0) -> list[str]:
    """Cancel the session's running jobs and wait for them (``timeout`` seconds in all).
    Returns the names of the panels that were stopped; a job still running afterwards is
    dropped by the generation check."""
    busy = running(session)
    for p in busy:
        cancel = getattr(p, "_cancel", None)
        if cancel is not None:
            cancel.set()
    end = time.monotonic() + timeout
    for p in busy:
        t = getattr(p, "_thread", None)
        if t is not None and t is not threading.current_thread():
            t.join(max(0.0, end - time.monotonic()))
    return [type(p).__name__ for p in busy]


def current(session, generation: int) -> bool:
    """False when ``session`` has been replaced (new project) since ``generation``."""
    return session.generation == generation
