"""
Standalone 7-DoF Franka Emika Panda Kinematics & Damped Least Squares (DLS) IK.

Used by the `mock` and `real` robot adapters to:
  1. Compute exact Modified-DH forward kinematics T_BE(q) and 6x7 geometric Jacobian J(q)
  2. Maintain downward-facing parallel-jaw gripper orientation aligned to target cube yaw
  3. Solve Damped Least Squares (DLS) differential inverse kinematics
  4. Enforce 7-DoF joint position and joint velocity limits (DLS mitigates singularities
     but does NOT enforce joint limits on its own; see pbvs.md Sec. 4.5).

Note on Attribution (pbvs.md Sec. 2 #6):
  In the `isaaclab` backend, DLS IK is delegated to NVIDIA Isaac Lab's official
  `DifferentialIKController` (`ik_method="dls"`). This standalone solver follows standard
  Modified Denavit-Hartenberg parameters from Franka Emika's official documentation and
  standard Damped Least Squares differential kinematics.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

import config


def wrap_to_pi(angle: float) -> float:
    """Wrap angle (rad) into [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def wrap_to_90deg(yaw: float) -> float:
    """Wrap cube/gripper yaw (rad) to 90-degree symmetry interval [-pi/4, pi/4)."""
    half_pi = 0.5 * np.pi
    quarter_pi = 0.25 * np.pi
    return float((yaw + quarter_pi) % half_pi - quarter_pi)


def desired_downward_rotation(yaw_rad: float) -> np.ndarray:
    """
    Construct 3x3 rotation matrix R_BE for a downward-pointing Panda TCP
    with horizontal x-axis rotated by `yaw_rad` in Base XY:
        x_EE = [cos(yaw),  sin(yaw),  0]^T
        y_EE = [sin(yaw), -cos(yaw),  0]^T
        z_EE = [0,         0,        -1]^T  (pointing vertically downward)
    """
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    return np.array(
        [
            [c, s, 0.0],
            [s, -c, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


def extract_downward_yaw(R_be: np.ndarray) -> float:
    """Extract horizontal yaw angle (rad) of TCP x-axis in Base frame."""
    return float(np.arctan2(R_be[1, 0], R_be[0, 0]))


def orientation_error_world(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """
    Compute 3D orientation error vector e_R in Base frame from R_err = R_des @ R_cur^T
    via exact axis-angle log map on SO(3).
    """
    R_err = R_des @ R_cur.T
    cos_theta = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    skew = np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )
    if theta < 1e-6:
        return 0.5 * skew
    sin_theta = float(np.sin(theta))
    if abs(sin_theta) < 1e-8:
        return 0.5 * skew
    return (0.5 * theta / sin_theta) * skew


class FrankaPandaKinematics:
    """7-DoF Franka Emika Panda Modified-DH kinematics and DLS IK solver."""

    # Official Franka Emika Panda Modified Craig DH parameters: (a_{i-1}, d_i, alpha_{i-1})
    _MDH_JOINTS = (
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -0.5 * np.pi),
        (0.0, 0.316, 0.5 * np.pi),
        (0.0825, 0.0, 0.5 * np.pi),
        (-0.0825, 0.384, -0.5 * np.pi),
        (0.0, 0.0, 0.5 * np.pi),
        (0.088, 0.0, 0.5 * np.pi),
    )
    _FLANGE_D = 0.107
    _TCP_D = 0.1034
    _TCP_YAW_OFFSET = -0.25 * np.pi

    def __init__(
        self,
        dls_lambda: float = 0.04,
        q_lower: Optional[np.ndarray] = None,
        q_upper: Optional[np.ndarray] = None,
        dq_max: Optional[np.ndarray] = None,
        q_nominal: Optional[np.ndarray] = None,
        joint_margin_rad: float = 0.035,
    ) -> None:
        self.dls_lambda = float(dls_lambda)
        self.q_lower = (
            np.asarray(q_lower, dtype=np.float64).copy()
            if q_lower is not None
            else config.JOINT_LIMITS_LOWER.copy()
        )
        self.q_upper = (
            np.asarray(q_upper, dtype=np.float64).copy()
            if q_upper is not None
            else config.JOINT_LIMITS_UPPER.copy()
        )
        self.dq_max = (
            np.asarray(dq_max, dtype=np.float64).copy()
            if dq_max is not None
            else config.JOINT_VEL_LIMITS.copy()
        )
        self.q_nominal = (
            np.asarray(q_nominal, dtype=np.float64).copy()
            if q_nominal is not None
            else config.HOME_JOINTS.copy()
        )
        self.joint_margin_rad = float(joint_margin_rad)

    @staticmethod
    def _mdh_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
        ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        return np.array(
            [
                [ct, -st, 0.0, a],
                [st * ca, ct * ca, -sa, -sa * d],
                [st * sa, ct * sa, ca, ca * d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Return 4x4 homogeneous TCP pose T_BE in Robot Base frame."""
        T, _ = self.fk_and_jacobian(q)
        return T

    def fk_and_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (T_BE, J) where T_BE is 4x4 TCP pose and J is 6x7 geometric Jacobian."""
        q_arr = np.asarray(q, dtype=np.float64).reshape(7)
        T = np.eye(4, dtype=np.float64)
        z_axes = np.empty((7, 3), dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)

        for i, (a, d, alpha) in enumerate(self._MDH_JOINTS):
            T_pre = T @ self._mdh_transform(a, 0.0, alpha, 0.0)
            z_axes[i] = T_pre[:3, 2]
            origins[i] = T_pre[:3, 3]
            T = T @ self._mdh_transform(a, d, alpha, float(q_arr[i]))

        T = T @ self._mdh_transform(0.0, self._FLANGE_D, 0.0, 0.0)
        T = T @ self._mdh_transform(0.0, self._TCP_D, 0.0, self._TCP_YAW_OFFSET)

        p_ee = T[:3, 3]
        J = np.empty((6, 7), dtype=np.float64)
        for i in range(7):
            J[:3, i] = np.cross(z_axes[i], p_ee - origins[i])
            J[3:, i] = z_axes[i]
        return T, J

    def check_joint_limits(
        self, q: np.ndarray, margin: Optional[float] = None
    ) -> Tuple[bool, np.ndarray]:
        """
        Check whether 7-DoF joint vector lies within [q_lower + m, q_upper - m].
        Returns (is_valid, clamped_q).
        """
        m = self.joint_margin_rad if margin is None else float(margin)
        q_arr = np.asarray(q, dtype=np.float64).reshape(7)
        low = self.q_lower + m
        high = self.q_upper - m
        clamped = np.clip(q_arr, low, high)
        is_valid = bool(np.all((q_arr >= low - 1e-9) & (q_arr <= high + 1e-9)))
        return is_valid, clamped

    def solve_dls_velocity(
        self,
        q: np.ndarray,
        v_linear: np.ndarray,
        yaw_rate: float = 0.0,
        target_yaw: Optional[float] = None,
        dt: float = config.DT,
        kp_ori: float = 8.0,
        k_null: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Compute joint velocity dq_dt and next joint state q_next via DLS IK,
        keeping gripper pointing vertically downward while tracking linear velocity
        and desired yaw / yaw_rate.

        Returns:
            (q_next, dq_cmd, hit_joint_limit)
        """
        q_cur = np.asarray(q, dtype=np.float64).reshape(7)
        T_cur, J = self.fk_and_jacobian(q_cur)
        R_cur = T_cur[:3, :3]
        cur_yaw = extract_downward_yaw(R_cur)

        if target_yaw is not None:
            R_des = desired_downward_rotation(target_yaw)
            e_rot = orientation_error_world(R_des, R_cur)
            omega_cmd = kp_ori * e_rot + np.array([0.0, 0.0, float(yaw_rate)], dtype=np.float64)
        else:
            R_down = desired_downward_rotation(cur_yaw)
            e_tilt = orientation_error_world(R_down, R_cur)
            omega_cmd = kp_ori * e_tilt + np.array([0.0, 0.0, float(yaw_rate)], dtype=np.float64)

        twist = np.concatenate([np.asarray(v_linear, dtype=np.float64).reshape(3), omega_cmd])

        lam2 = self.dls_lambda * self.dls_lambda
        JJt_damped = J @ J.T + lam2 * np.eye(6, dtype=np.float64)
        J_dls = J.T @ np.linalg.solve(JJt_damped, np.eye(6, dtype=np.float64))

        # Nullspace posture term projected strictly into J's nullspace
        J_pinv = np.linalg.pinv(J, rcond=1e-4)
        null_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq_cmd = J_dls @ twist + null_proj @ (k_null * (self.q_nominal - q_cur))

        # Joint velocity limit scaling (preserves task-space twist direction)
        ratios = np.abs(dq_cmd) / np.maximum(self.dq_max, 1e-6)
        max_ratio = float(np.max(ratios))
        if max_ratio > 1.0:
            dq_cmd = dq_cmd / max_ratio

        q_candidate = q_cur + dq_cmd * float(dt)
        in_limits, q_clamped = self.check_joint_limits(q_candidate)
        if not in_limits:
            dq_cmd = (q_clamped - q_cur) / max(float(dt), 1e-6)
        return q_clamped, dq_cmd, (not in_limits)

    def solve_ik_pose(
        self,
        target_pos: np.ndarray,
        target_yaw: float = 0.0,
        q_init: Optional[np.ndarray] = None,
        max_iters: int = 200,
        tol_pos: float = 1e-5,
        tol_ori: float = 1e-4,
    ) -> np.ndarray:
        """Solve 7-DoF joint configuration for a downward-gripper 3D pose + yaw."""
        q = (
            np.asarray(q_init, dtype=np.float64).copy()
            if q_init is not None
            else self.q_nominal.copy()
        )
        p_des = np.asarray(target_pos, dtype=np.float64).reshape(3)
        R_des = desired_downward_rotation(target_yaw)

        for _ in range(max_iters):
            T, J = self.fk_and_jacobian(q)
            e_p = p_des - T[:3, 3]
            e_r = orientation_error_world(R_des, T[:3, :3])
            if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_ori:
                break

            xi = np.concatenate([e_p, e_r])
            lam2 = 0.02 * 0.02
            J_dls = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), np.eye(6))
            J_pinv = np.linalg.pinv(J, rcond=1e-4)
            dq = 0.65 * (J_dls @ xi) + (np.eye(7) - J_pinv @ J) @ (0.08 * (self.q_nominal - q))
            dq = np.clip(dq, -0.25, 0.25)
            _, q = self.check_joint_limits(q + dq)

        return q
