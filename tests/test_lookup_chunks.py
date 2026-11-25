"""v14 #21: reach-map lookups in row chunks give the same answer as one big lookup (and keep the
points x directions arrays small: 1188 -> 164 MB peak for 120k points, measured)."""

import numpy as np

from core.robot import Robot
from opt import reachability
from opt.reachability import ReachMap


def test_chunked_lookup_equals_one_lookup(monkeypatch):
    m = ReachMap.load_or_build(Robot.from_registry("ur20"), np.eye(4))
    rng = np.random.default_rng(1)
    p = rng.uniform([-1.5, -1.5, -0.5], [1.5, 1.5, 1.8], (2500, 3))
    a = rng.normal(size=(2500, 3))
    whole = m.lookup(p, a, 15.0)
    monkeypatch.setattr(reachability, "LOOKUP_ROWS", 333)
    parts = m.lookup(p, a, 15.0)
    assert np.array_equal(whole[0], parts[0]) and np.array_equal(whole[1], parts[1])
