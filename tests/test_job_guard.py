"""v14 #1-2: background jobs and project swaps (ui.job_guard).

Done when opening another project during a station plan or a tool optimization leaves none of
the old run's results in the new project, two concurrent starts start one job, and a failed save
before *New cell* stops it with a message instead of discarding the work.
"""

import threading
import time

import pytest
import viser

from tests.helpers import confirm_all, free_port
from ui import job_guard
from ui.session import Session


class _Panel:
    """A panel with the job attributes job_guard relies on; its job writes into the session."""

    def __init__(self, s: Session, seconds: float = 0.3):
        self.s, self.seconds, self.starts = s, seconds, 0
        self._thread, self._cancel = None, threading.Event()

    @job_guard.exclusive
    def start(self, event=None) -> None:
        self.starts += 1
        time.sleep(0.05)  # widen the window between the busy check and the thread
        gen = self.s.generation

        def work():
            t_end = time.monotonic() + self.seconds
            while time.monotonic() < t_end and not self._cancel.is_set():
                time.sleep(0.01)
            if job_guard.current(self.s, gen):
                self.s.results = ["late result"]

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()


def test_two_concurrent_starts_start_one_job():
    p = _Panel(Session())
    ts = [threading.Thread(target=p.start) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert p.starts == 1
    p._thread.join()
    p.start()  # finished: may start again
    assert p.starts == 2


def test_stop_all_cancels_and_the_generation_drops_late_results():
    s = Session()
    p = _Panel(s, seconds=30)
    job_guard.register(s, p)
    p.start()
    t0 = time.monotonic()
    assert job_guard.stop_all(s) == ["_Panel"]
    assert time.monotonic() - t0 < 2 and not p._thread.is_alive()
    # a job that ignores Cancel: its result is dropped once the session moved on
    s2 = Session()
    slow = _Panel(s2, seconds=0.5)
    slow._cancel = threading.Event()  # never set below
    job_guard.register(s2, slow)
    slow.start()
    from ui.session import swap

    swap(s2, Session())
    slow._thread.join()
    assert s2.results == [] and s2.generation == 1 and s2.job_panels == [slow]


@pytest.fixture(scope="module")
def app():
    from app import build_app

    server = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    st = build_app(server)
    yield st
    server.stop()


def _run_then_open(app, panel, text, stage: str) -> None:
    project = app["project"]
    assert project.load_example("mobile_amr")
    confirm_all(panel)
    panel.start()
    t_end = time.monotonic() + 120
    while stage not in text().lower() and panel._thread.is_alive() and time.monotonic() < t_end:
        time.sleep(0.05)
    assert panel._thread.is_alive(), f"finished before the load (last status: {text()})"
    gen = app["session"].generation
    assert project.load_example("rail_long_part")  # stops the run, then swaps
    assert not panel._thread.is_alive()
    s = app["session"]
    assert s.generation > gen
    loaded = [r.key for r in s.results]  # the opened project's own plans (if it saved any)
    points = set(s.result_points)
    time.sleep(1.0)  # a late message of the old run would land now
    assert [r.key for r in s.results] == loaded and set(s.result_points) == points


def test_open_project_during_station_plan(app):
    panel = app["stations"]
    _run_then_open(app, panel, lambda: panel.status.content, "quick plan")


def test_open_project_during_tool_optimization(app):
    panel = app["tool_opt"]
    _run_then_open(app, panel, lambda: panel.info.content, "l scan")


def test_new_cell_refuses_when_the_save_fails(app, monkeypatch):
    project = app["project"]
    assert project.load_example("rail_long_part")
    n = len(app["session"].targets.points)

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(project, "save_now", broken)
    assert project.new_cell() is None
    assert len(app["session"].targets.points) == n  # the work is still there
