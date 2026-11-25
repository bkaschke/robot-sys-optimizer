"""Multi-start damped-least-squares IK on Pinocchio. Works for any URDF chain.

Slower and less complete than analytic IK; use it as a fallback (e.g. rail/gantry +
arm as one chain) or to cross-check analytic solvers.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pinocchio as pin

from core.ik import angle_diff
from core.robot import Robot


def pose_seed(T: np.ndarray, seed: int = 0) -> int:
    """A 64-bit seed from a pose rounded to 1e-9 (m, rotation entries) and a plan seed."""
    data = np.round(np.asarray(T, float)[:3, :4], 9) + 0.0  # + 0.0: -0.0 and 0.0 hash alike
    h = hashlib.blake2b(data.tobytes(), digest_size=8, key=int(seed).to_bytes(8, "little", signed=True))
    return int.from_bytes(h.digest(), "little")


class NumericIK:
    n_branches = 4  # labels E±W± only
    batch = False  # one pose at a time: no reachability maps / station planner

    def __init__(
        self,
        robot: Robot,
        n_starts: int = 16,
        max_iter: int = 200,
        tol: float = 1e-10,
        damping: float = 1e-6,
    ):
        self.robot = robot
        self.n_starts = n_starts
        self.max_iter = max_iter
        self.tol = tol
        self.damping = damping
        self.seed = 0  # v14 #3 / #9: the plan's seed, mixed into every pose's starts
        pin.forwardKinematics(robot.model, robot.data, pin.neutral(robot.model))
        self.base_height = float(robot.data.oMi[min(2, robot.nq)].translation[2])  # joint 2 height
        pin.updateFramePlacements(robot.model, robot.data)
        self._oMb = robot.data.oMf[robot.base_frame_id].copy()  # base_link in the model root (fixed)

    def solve_batch(self, T_base_flange: np.ndarray, return_singular: bool = False):
        """Pose by pose (slow): up to 8 solutions each."""
        T = np.asarray(T_base_flange, float)
        q = np.zeros((len(T), 8, self.robot.nq))
        valid = np.zeros((len(T), 8), bool)
        for i, t in enumerate(T):
            s = self.solve(t)[:8]  # seeded from the pose (v14 #3)
            q[i, : len(s)], valid[i, : len(s)] = s, True
        return (q, valid, np.zeros(len(T), bool)) if return_singular else (q, valid)

    def manipulability(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        flat = q.reshape(-1, q.shape[-1])
        return np.array([self.robot.manipulability(x) for x in flat]).reshape(q.shape[:-1])

    def config_label(self, q) -> str:
        """``E±W±``: signs of sin q3 and sin q5 (no geometric model of the arm)."""
        q = np.asarray(q, float)
        return f"E{'+' if np.sin(q[2]) >= 0 else '-'}W{'+' if np.sin(q[4]) >= 0 else '-'}"

    def _descend(self, target: pin.SE3, q: np.ndarray) -> np.ndarray | None:
        r = self.robot
        lo, hi = r.lower, r.upper
        oMb, fid, local = self._oMb, r.flange_frame_id, pin.ReferenceFrame.LOCAL
        for _ in range(self.max_iter):
            # v14 #3: one kinematics pass per iteration (joint FK + joint Jacobians, then only the
            # flange frame is placed) instead of a full frames FK plus a second pass for the Jacobian
            pin.computeJointJacobians(r.model, r.data, q)
            cur = oMb.actInv(pin.updateFramePlacement(r.model, r.data, fid))
            J = pin.getFrameJacobian(r.model, r.data, fid, local)
            fMd = cur.actInv(target)  # desired pose seen from the current flange
            err = pin.log6(fMd).vector
            if err @ err < self.tol**2:
                return q
            J = pin.Jlog6(fMd.inverse()) @ J
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping * np.eye(6), err)
            step = np.linalg.norm(dq)
            if step > 0.5:  # trust region keeps big early steps from jumping branches
                dq *= 0.5 / step
            q = np.clip(q + dq, lo, hi)
        return None

    def solve(
        self, T_base_flange: np.ndarray, seed=None, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Unique converged solutions within joint limits, nearest to ``seed`` first. Without
        ``rng`` the random starts are drawn from the pose itself (and ``self.seed``), so the same
        pose always gives the same solutions (v14 #3: plans used to differ run to run)."""
        T = np.asarray(T_base_flange, float)
        rng = rng or np.random.default_rng(pose_seed(T, self.seed))
        target = pin.SE3(T[:3, :3], T[:3, 3])
        starts = [self.robot.random_q(rng) for _ in range(self.n_starts)]
        if seed is not None:
            starts.insert(0, np.clip(np.asarray(seed, float), self.robot.lower, self.robot.upper))
        found: list[np.ndarray] = []
        for q0 in starts:
            q = self._descend(target, q0)
            if q is None:
                continue
            if not any(np.max(np.abs(angle_diff(q, f))) < 1e-6 for f in found):
                found.append(q)
        if not found:
            return np.zeros((0, self.robot.nq))
        sols = np.array(found)
        if seed is not None:
            sols = sols[np.argsort(np.abs(angle_diff(sols, seed)).sum(axis=1))]
        return sols
