"""v14 #4: robot self pairs are disabled only when their meshes overlap by construction, not
because they touch at the neutral pose (a robot whose zero pose is folded kept no check for
that pair anywhere)."""

import numpy as np
import pinocchio as pin

from core.collision import CollisionScene
from core.robot import Robot


def _self_hit(sc, r, rng):
    """A pose where some robot self pair collides, and that pair."""
    for _ in range(3000):
        q = r.random_q(rng)
        pin.computeCollisions(r.model, r.data, sc.gm, sc.gd, q, False)
        for k in sc.pairs.robot_self:
            if sc.gd.collisionResults[k].isCollision():
                return q, k
    raise AssertionError("no self-colliding pose found")


def test_folded_neutral_pose_keeps_the_pair(monkeypatch):
    r = Robot.from_registry("ur20")
    sc = CollisionScene(r, None, None, np.eye(4), np.eye(4))
    assert len(sc.pairs.robot_self) == 15  # library robot: nothing disabled (as before)
    q_hit, k = _self_hit(sc, r, np.random.default_rng(0))
    monkeypatch.setattr(pin, "neutral", lambda model: q_hit.copy())  # "zero pose" is folded
    folded = CollisionScene(r, None, None, np.eye(4), np.eye(4))
    assert k in folded.pairs.robot_self  # still checked
    pin.computeCollisions(r.model, r.data, folded.gm, folded.gd, q_hit, False)
    assert folded.gd.collisionResults[k].isCollision()
