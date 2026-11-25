"""v14 #12: the check pool's setups: the key is computed once per setup (and changes with any
field), and switching to another setup keeps the previous setup's spec file, so a job still
running on it does not lose it."""

import os

import numpy as np
import trimesh

from core.feasibility import CheckSettings
from core.robot import Robot
from opt import parallel
from opt.parallel import CheckerSpec


def _spec(z: float = 0.0) -> CheckerSpec:
    r = Robot.from_registry("ur20")
    part = trimesh.creation.box((0.4, 0.4, 0.1))
    T = np.eye(4)
    T[:3, 3] = (0.8, 0.0, z)
    return CheckerSpec(r.spec, None, part, np.eye(4), T)  # only hashed and stored, never built here


def test_key_is_cached_and_follows_fields(monkeypatch):
    spec = _spec()
    calls = []
    real = parallel.pickle.dumps
    monkeypatch.setattr(parallel.pickle, "dumps", lambda *a, **k: calls.append(1) or real(*a, **k))
    k1 = spec.key()
    assert spec.key() == k1 and len(calls) == 1  # hashed once
    spec.check = CheckSettings(clearance=0.02)
    assert spec.key() != k1  # a changed field: a new setup
    clone = parallel.pickle.loads(real(spec))
    assert clone.__dict__.get("_key") is None  # the cached key does not travel with the pickle


def test_switching_setups_keeps_the_previous_spec_file(monkeypatch):
    monkeypatch.setattr(parallel, "warm", lambda workers: None)  # no processes in this test
    parallel.shutdown_all()
    a = parallel.pool_for(_spec(0.0), 2)
    b = parallel.pool_for(_spec(0.1), 2)
    assert a is not b and os.path.exists(a.path) and os.path.exists(b.path)
    for i in range(parallel.KEEP_SPECS + 1):
        parallel.pool_for(_spec(0.2 + 0.1 * i), 2)
    assert not os.path.exists(a.path)  # the oldest beyond KEEP_SPECS goes
    parallel.shutdown_all()
    assert not parallel.SPEC_DIR.exists()
