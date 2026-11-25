"""Plan playback in the Qt prototype (v14 Phase G): the selected plan's stops in order, at each
stop its points with their saved joint solutions (the app's Results -> Inspect, as an
animation; the app's built paths are not saved in the project, so they are not replayed)."""

from __future__ import annotations

import numpy as np


class Playback:
    def __init__(self, scene, session):
        self.scene, self.s = scene, session
        self.frames: list[tuple[np.ndarray, dict | None, np.ndarray]] = []  # (T_world_base, carrier, q)
        self.frame_times: list[float] = []

    def load(self, sol) -> int:
        """Frames of plan ``sol`` (0 when it has no joint solutions)."""
        from core.export import station_pose
        from ui.plan_ids import key

        self.frames = []
        if sol is None:
            return 0
        res = self.s.result_points.get(key(sol), {})
        for k, st in enumerate(sol.stations):
            T = station_pose(self.s.base, st, self.s.T_world_base)
            pids = sorted(pid for pid, sk in sol.assignment.items() if sk == k)
            for pid in pids:
                r = res.get(pid)
                if r is not None and r.q is not None:
                    self.frames.append((T, dict(st.carrier) or None, np.asarray(r.q, float)))
        return len(self.frames)

    def show(self, i: int) -> None:
        if not 0 <= i < len(self.frames):
            return
        import time

        t0 = time.perf_counter()
        T, carrier, q = self.frames[i]
        prev = self.frames[i - 1] if i > 0 else None
        moved = prev is None or not np.array_equal(prev[0], T)
        self.scene.q = q
        self.scene.set_base(T, carrier if moved else None)  # carrier bodies redrawn per stop only
        self.scene.p.render()
        self.frame_times.append(time.perf_counter() - t0)
