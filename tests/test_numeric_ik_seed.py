"""v14 #3: numeric IK gives the same solutions for the same pose (plans of URDF robots used to
differ run to run), and its single-pass descent still converges onto the pose."""

import numpy as np

from core.ik.numeric import NumericIK, pose_seed
from core.robot import Robot


def test_same_pose_same_solutions_and_converged():
    r = Robot.from_registry("ur20")
    rng = np.random.default_rng(3)
    poses = [r.fk(r.random_q(rng)) for _ in range(4)]
    a = [NumericIK(r).solve(T) for T in poses]
    b = [NumericIK(r).solve(T) for T in poses]  # a new solver: nothing cached between them
    for T, x, y in zip(poses, a, b, strict=True):
        assert len(x) > 0 and np.array_equal(x, y)
        for q in x:
            assert np.allclose(r.fk(q), T, atol=1e-8)
    q, valid = NumericIK(r).solve_batch(np.array(poses[:2]))
    assert valid.any(axis=1).all()


def test_pose_seed_depends_on_pose_and_plan_seed():
    T = np.eye(4)
    assert pose_seed(T) == pose_seed(T.copy())
    U = T.copy()
    U[0, 3] = 1e-3
    assert pose_seed(U) != pose_seed(T)
    assert pose_seed(T, 1) != pose_seed(T, 0)
    neg = T.copy()
    neg[0, 1] = -0.0
    assert pose_seed(neg) == pose_seed(T)
