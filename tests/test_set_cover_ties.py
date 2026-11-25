"""v14 #9: among equally good covers the set cover always returns the same one (the lowest
candidate indices); it used to depend on which CP-SAT worker finished first."""

import numpy as np

from opt.set_cover import set_cover


def test_equal_covers_give_the_lowest_indices_every_time():
    # 6 candidates, 4 targets; candidates (0, 1), (2, 3), (4, 5) are identical pairs
    cov = np.zeros((6, 4), bool)
    cov[[0, 1], 0:2] = True
    cov[[2, 3], 2:4] = True
    cov[[4, 5], 1:3] = True
    mu = np.full((6, 4), 0.5)
    runs = {tuple(set_cover(cov, mu, 2)) for _ in range(5)}
    assert runs == {(0, 2)}
