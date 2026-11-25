"""v14 #13: CMA-ES behind the same ask / tell interface as TPE and GP (opt.refine_bayes), with the
exact proposals of the hand-built CMA-ES it replaced, and one driver (``minimize``)."""

import cma
import numpy as np

from opt.refine_bayes import make_search, minimize


def _f(u):
    return float(np.sum((np.asarray(u) - 0.3) ** 2))


def _raw(u0, sigma, opts, f=_f):
    es = cma.CMAEvolutionStrategy(u0, sigma, {"verbose": -9, "popsize": 6, **opts})
    seen = []
    while not es.stop():
        us = es.ask()
        seen += [np.asarray(u, float) for u in us]
        es.tell(us, [f(u) for u in us])
    return seen


def test_cmaes_matches_the_hand_built_one():
    # 2-D bounded (tool shape), seed 2
    raw = _raw(np.array([0.5, 0.5]), 0.25, {"bounds": [0, 1], "maxfevals": 18, "seed": 2})
    s = make_search("cmaes", [0.5, 0.5], [0, 0], [1, 1], 18, 2)
    seen = []
    while not s.stop():
        xs = s.ask()
        seen += xs
        s.tell(xs, [_f(x) for x in xs])
    assert len(seen) == len(raw) and all(np.array_equal(a, b) for a, b in zip(seen, raw, strict=True))
    # 1-D: padded with 0.5 inside, the dummy coordinate left out of the proposals
    # the callers' values() ignore the dummy coordinate: the cost depends on the first only
    raw1 = _raw(
        np.array([0.2, 0.5]), 0.25, {"bounds": [0, 1], "maxfevals": 12, "seed": 3}, lambda u: _f(u[:1])
    )
    s1 = make_search("cmaes", [0.2], [0], [1], 12, 3, pad=0.5)
    seen1 = []
    while not s1.stop():
        xs = s1.ask()
        assert all(x.shape == (1,) for x in xs)
        seen1 += xs
        s1.tell(xs, [_f(x) for x in xs])
    assert all(np.array_equal(a, b[:1]) for a, b in zip(seen1, raw1, strict=True))


def test_minimize_drives_every_method():
    for method in ("cmaes", "tpe", "gp"):
        s = make_search(method, [0.9, 0.9], [0, 0], [1, 1], 18, 1, bounded=True)
        x, fx = minimize(s, _f, [0.9, 0.9])
        assert fx <= _f([0.9, 0.9]) and fx == _f(x)
