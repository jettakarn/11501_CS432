"""
First-Order Position-Based Visual Servoing (PBVS) Velocity Controller (v2).

Implements pbvs.md Sec. 4.4 (Custom project control law; NOT Ribeiro et al.'s
second-order acceleration controller — see docs/paper_mapping.md Sec. 2.2 & Sec. 3):

  Let e_p = p_target - p_EE in Robot Base Frame (B):
    - `linear` (baseline):
        v = sat(Kp * e_p, v_max)
    - `nonlinear` (proposed):
        v = sat(Kp * e_p + K_nl * e_p / (||e_p|| + delta), v_max)

Important Dynamic Properties (pbvs.md Sec. 4.4):
  1. The nonlinear law does NOT guarantee finite-time convergence. When ||e_p|| << delta,
     it behaves linearly with effective proportional gain K_eff ~= Kp + K_nl / delta.
  2. Excessive K_eff combined with end-to-end perception/actuation latency causes
     overshoot or oscillation; gains must be tuned starting low relative to system delay.
  3. Both `linear` and `nonlinear` enforce identical `v_max`, identical linear
     acceleration limit `a_max`, and identical convergence threshold `tolerance`.
  4. Optional velocity feedforward `v_hat` is disabled by default and only enabled
     for moving-object extension experiments.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

import config
from kinematics import wrap_to_90deg


class PBVSController:
    """First-order linear / nonlinear PBVS Cartesian velocity + yaw alignment controller."""

    def __init__(
        self,
        mode: Optional[str] = None,
        kp: Optional[float] = None,
        k_nl: Optional[float] = None,
        delta: Optional[float] = None,
        kp_yaw: Optional[float] = None,
        v_max: Optional[float] = None,
        a_max: Optional[float] = None,
        yaw_rate_max: Optional[float] = None,
        tolerance: Optional[float] = None,
        yaw_tolerance: Optional[float] = None,
        enable_velocity_feedforward: Optional[bool] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        c = cfg if cfg is not None else config.CFG
        ccfg = c["controller"]

        self.mode: str = str(mode if mode is not None else ccfg["mode"]).lower()
        if self.mode not in ("linear", "nonlinear"):
            raise ValueError(f"Controller mode must be 'linear' or 'nonlinear', got '{self.mode}'.")

        self.kp: float = float(ccfg["kp"] if kp is None else kp)
        self.k_nl: float = float(ccfg["k_nl"] if k_nl is None else k_nl)
        self.delta: float = float(ccfg["delta"] if delta is None else delta)
        self.kp_yaw: float = float(ccfg["kp_yaw"] if kp_yaw is None else kp_yaw)
        self.v_max: float = float(ccfg["v_max_m_s"] if v_max is None else v_max)
        self.a_max: float = float(ccfg["a_max_m_s2"] if a_max is None else a_max)
        self.yaw_rate_max: float = float(
            ccfg["yaw_rate_max_rad_s"] if yaw_rate_max is None else yaw_rate_max
        )
        self.tolerance: float = float(
            ccfg["pos_tolerance_m"] if tolerance is None else tolerance
        )
        self.yaw_tolerance: float = float(
            ccfg["yaw_tolerance_rad"] if yaw_tolerance is None else yaw_tolerance
        )
        self.enable_velocity_feedforward: bool = bool(
            ccfg.get("enable_velocity_feedforward", False)
            if enable_velocity_feedforward is None
            else enable_velocity_feedforward
        )

        if self.kp <= 0.0:
            raise ValueError(f"Proportional gain kp must be positive, got {self.kp}.")
        if self.k_nl < 0.0:
            raise ValueError(f"Nonlinear gain k_nl must be non-negative, got {self.k_nl}.")
        if self.delta <= 0.0:
            raise ValueError(f"Smoothing parameter delta must be positive, got {self.delta}.")
        if self.v_max <= 0.0:
            raise ValueError(f"Maximum velocity v_max must be positive, got {self.v_max}.")
        if self.a_max <= 0.0:
            raise ValueError(f"Maximum acceleration a_max must be positive, got {self.a_max}.")
        if self.tolerance <= 0.0:
            raise ValueError(f"Convergence tolerance must be positive, got {self.tolerance}.")

        self._prev_v_cmd: np.ndarray = np.zeros(3, dtype=np.float64)

    @property
    def effective_small_error_gain(self) -> float:
        """Small-error linearized gain near ||e_p|| << delta (1/s)."""
        if self.mode == "nonlinear":
            return self.kp + (self.k_nl / self.delta)
        return self.kp

    def reset(self) -> None:
        """Reset internal acceleration rate-limiter state."""
        self._prev_v_cmd = np.zeros(3, dtype=np.float64)

    @staticmethod
    def compute_error(p_target: np.ndarray, p_ee: np.ndarray) -> np.ndarray:
        """Compute 3D position error e_p = p_target - p_EE in Base frame."""
        return np.asarray(p_target, dtype=np.float64) - np.asarray(p_ee, dtype=np.float64)

    @staticmethod
    def compute_yaw_error(target_yaw: float, ee_yaw: float) -> float:
        """Compute 90-degree periodic yaw error in [-pi/4, pi/4) (rad)."""
        return wrap_to_90deg(float(target_yaw) - float(ee_yaw))

    def saturate_velocity(self, v_raw: np.ndarray) -> np.ndarray:
        """Limit linear velocity magnitude ||v||_2 <= v_max while preserving direction."""
        v = np.asarray(v_raw, dtype=np.float64)
        speed = float(np.linalg.norm(v))
        if speed > self.v_max and speed > 1e-12:
            return v * (self.v_max / speed)
        return v.copy()

    def limit_acceleration(self, v_des: np.ndarray, dt: Optional[float]) -> np.ndarray:
        """Enforce shared acceleration bound ||v - v_prev||_2 <= a_max * dt."""
        if dt is None or dt <= 0.0:
            self._prev_v_cmd = v_des.copy()
            return v_des
        dv = v_des - self._prev_v_cmd
        max_dv = self.a_max * float(dt)
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm > max_dv and dv_norm > 1e-12:
            v_limited = self._prev_v_cmd + dv * (max_dv / dv_norm)
        else:
            v_limited = v_des.copy()
        self._prev_v_cmd = v_limited.copy()
        return v_limited

    def compute_velocity(
        self,
        p_target: np.ndarray,
        p_ee: np.ndarray,
        v_hat: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute velocity command under `linear` or `nonlinear` PBVS law with
        shared velocity saturation (and acceleration rate limit if `dt` is given).
        """
        e_p = self.compute_error(p_target, p_ee)
        err_norm = float(np.linalg.norm(e_p))

        if self.mode == "nonlinear":
            v_raw = self.kp * e_p + self.k_nl * (e_p / (err_norm + self.delta))
        else:
            v_raw = self.kp * e_p

        if self.enable_velocity_feedforward and v_hat is not None:
            v_raw = v_raw + np.asarray(v_hat, dtype=np.float64)

        v_sat = self.saturate_velocity(v_raw)
        return self.limit_acceleration(v_sat, dt)

    def compute_yaw_rate(self, target_yaw: float, ee_yaw: float) -> float:
        """Compute saturated angular velocity around Base Z_B to align gripper with cube yaw."""
        e_yaw = self.compute_yaw_error(target_yaw, ee_yaw)
        w = self.kp_yaw * e_yaw
        return float(np.clip(w, -self.yaw_rate_max, self.yaw_rate_max))

    def is_converged(
        self,
        p_target: np.ndarray,
        p_ee: np.ndarray,
        tolerance: Optional[float] = None,
    ) -> bool:
        """Check whether ||p_target - p_EE||_2 < tolerance."""
        tol = self.tolerance if tolerance is None else float(tolerance)
        e_p = self.compute_error(p_target, p_ee)
        return bool(np.linalg.norm(e_p) < tol)

    def step(
        self,
        p_target: np.ndarray,
        p_ee: np.ndarray,
        target_yaw: Optional[float] = None,
        ee_yaw: float = 0.0,
        v_hat: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute position/yaw error, velocity command, and convergence flags in one step."""
        e_p = self.compute_error(p_target, p_ee)
        err_norm = float(np.linalg.norm(e_p))
        pos_converged = err_norm < self.tolerance

        if pos_converged:
            v_cmd = np.zeros(3, dtype=np.float64)
            self._prev_v_cmd = np.zeros(3, dtype=np.float64)
        else:
            v_cmd = self.compute_velocity(p_target, p_ee, v_hat=v_hat, dt=dt)

        if target_yaw is not None:
            e_yaw = self.compute_yaw_error(target_yaw, ee_yaw)
            yaw_converged = abs(e_yaw) < self.yaw_tolerance
            yaw_rate = 0.0 if yaw_converged else self.compute_yaw_rate(target_yaw, ee_yaw)
        else:
            e_yaw = 0.0
            yaw_converged = True
            yaw_rate = 0.0

        return {
            "e_p": e_p,
            "error_norm": err_norm,
            "v_cmd": v_cmd,
            "e_yaw": e_yaw,
            "yaw_rate": yaw_rate,
            "converged": bool(pos_converged and yaw_converged),
            "pos_converged": bool(pos_converged),
            "yaw_converged": bool(yaw_converged),
        }
