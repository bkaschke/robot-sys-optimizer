"""v14 #10: the reach-map cache key names the IK solver and the code that builds the map, and
two processes building the same map write separate temporary files."""

import copy
import threading

import numpy as np

from core.robot import Robot
from opt import reachability
from opt.reachability import DEFAULT_SETTINGS, ReachMap, code_version


def test_key_depends_on_solver_and_code():
    r = Robot.from_registry("ur20")
    other = copy.copy(r)
    other.spec = r.spec.model_copy(update={"ik": "numeric"})
    T = np.eye(4)
    assert ReachMap.cache_key(r, T, DEFAULT_SETTINGS) == ReachMap.cache_key(r, T, DEFAULT_SETTINGS)
    assert ReachMap.cache_key(r, T, DEFAULT_SETTINGS) != ReachMap.cache_key(other, T, DEFAULT_SETTINGS)
    assert code_version("ur_analytic") != code_version("opw") != code_version("offset_wrist")


def test_concurrent_writers_use_their_own_temp_file(tmp_path, monkeypatch):
    names = []
    real = np.savez_compressed

    def spy(path, **kw):
        names.append(str(path))
        real(path, **kw)

    small = ReachMap(0.0, 0.0, 0.5, np.eye(3), np.zeros((2, 2, 3), bool), np.zeros((2, 2, 3)), 0.0)
    monkeypatch.setattr(reachability.np, "savez_compressed", spy)
    monkeypatch.setattr(ReachMap, "build", classmethod(lambda cls, *a, **k: small))
    r = Robot.from_registry("ur20")
    ts = [
        threading.Thread(target=ReachMap.load_or_build, args=(r, np.eye(4)), kwargs={"cache_dir": tmp_path})
        for _ in range(3)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    maps = list(tmp_path.glob("*.npz"))
    assert len(maps) == 1 and ".tmp" not in maps[0].name  # one map, no leftovers
    assert len(set(names)) == len(names)  # each writer had its own temporary name
