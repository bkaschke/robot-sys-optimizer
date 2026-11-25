"""Background work of the Qt prototype (v14 Phase G): the app's station planner on a QThread.

The point being shown: in Qt one thread (the GUI's) owns the session. The planner runs in a
worker thread and only *sends* messages (Qt signals, queued to the GUI thread); the GUI thread
applies them. Nothing else writes the session, so there is no lock and no race between a late
result and a project that was opened meanwhile (the worker is stopped first, see app.py).
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QThread, Signal


class PlanWorker(QObject):
    progress = Signal(str, float)
    solution = Signal(object, object)  # (Solution, {point id: PointResult})
    finished = Signal(str)

    def __init__(self, session, max_stations: int):
        super().__init__()
        self.s, self.max_stations = session, max_stations
        self.cancel = threading.Event()

    def run(self) -> None:
        from core.schema import Weights
        from opt.placement import PlannerSettings
        from ui.plan_job import payload_for, station_job

        s = self.s
        opt = s.extra.get("optimizer")
        weights = getattr(opt, "weights", None) or Weights()
        static = s.sites() is None
        spec = {
            "settings": PlannerSettings(
                max_stations=1 if static else self.max_stations, refine=False, zoning=False
            ),
            "weights": weights,
            "rules": None,
            "workers": 1,
        }

        def emit(kind, data):
            if kind == "progress":
                self.progress.emit(*data)
            elif kind == "solution":
                self.solution.emit(*data)

        try:
            # a snapshot (live=False): the worker never touches the GUI thread's session
            out = station_job(payload_for(s, spec, live=False), emit, self.cancel.is_set)
            best = out.get("best")
            self.finished.emit(f"best: {best.label}, cost {best.cost:.2f}" if best else "no plan found")
        except Exception as err:  # noqa: BLE001 - shown in the GUI
            self.finished.emit(f"planning failed: {err}")


def start_plan(parent, session, max_stations: int, on_progress, on_solution, on_done):
    """Start a PlanWorker on its own QThread; returns (thread, worker)."""
    thread = QThread(parent)
    worker = PlanWorker(session, max_stations)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.progress.connect(on_progress)  # queued: the slots run on the GUI thread
    worker.solution.connect(on_solution)
    worker.finished.connect(on_done)
    worker.finished.connect(thread.quit)
    thread.start()
    return thread, worker
