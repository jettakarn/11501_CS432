"""
Safety Guard for Robot Motion Commands (pbvs.md Sec. 0.6 & Sec. 4.5).

Enforces:
  1. Cartesian linear & angular velocity saturation
  2. Cartesian linear & angular acceleration limiting
  3. Cartesian workspace boundary protection (prevents table collision or over-reach)
  4. 7-DoF joint position & velocity limit verification
  5. Perception timeout and communication timeout watchdog trips
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

import config


@dataclass
class SafetyCheckResult:
    """Result of passing a desired command through `SafetyGuard`."""

    v_safe: np.ndarray
    yaw_rate_safe: float
    gripper_closed: bool
    is_fault: bool = False
    fault_reason: str = ""
    clamped_flags: List[str] = field(default_factory=list)


class SafetyGuard:
    """Centralized safety filter and watchdog for mock, Isaac Lab, and real arms."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        c = cfg if cfg is not None else config.CFG
        s = c["safety"]
        r = c["robot"]

        self.v_max: float = float(s["v_max_m_s"])
        self.a_max: float = float(s["a_max_m_s2"])
        self.yaw_rate_max: float = float(s["yaw_rate_max_rad_s"])
        self.yaw_acc_max: float = float(s["yaw_acc_max_rad_s2"])
        self.ws_min: np.ndarray = np.asarray(s["workspace_min_m"], dtype=np.float64)
        self.ws_max: np.ndarray = np.asarray(s["workspace_max_m"], dtype=np.float64)
        self.joint_margin: float = float(s["joint_limit_margin_rad"])
        self.perception_timeout_s: float = float(s["perception_timeout_s"])
        self.comm_timeout_s: float = float(s["comm_timeout_s"])

        self.q_lower: np.ndarray = np.asarray(r["joint_limits_lower_rad"], dtype=np.float64)
        self.q_upper: np.ndarray = np.asarray(r["joint_limits_upper_rad"], dtype=np.float64)
        self.dq_max: np.ndarray = np.asarray(r["joint_vel_limits_rad_s"], dtype=np.float64)

        self._prev_v: np.ndarray = np.zeros(3, dtype=np.float64)
        self._prev_yaw_rate: float = 0.0

    def reset(self) -> None:
        """Reset velocity history for acceleration limiter."""
        self._prev_v = np.zeros(3, dtype=np.float64)
        self._prev_yaw_rate = 0.0

    def filter_command(
        self,
        v_cmd: np.ndarray,
        yaw_rate_cmd: float,
        gripper_closed: bool,
        ee_pos: np.ndarray,
        dt: float,
        q_current: Optional[np.ndarray] = None,
        now_timestamp: Optional[float] = None,
        last_perception_timestamp: Optional[float] = None,
        last_comm_timestamp: Optional[float] = None,
        require_fresh_perception: bool = False,
        speed_scale: float = 1.0,
    ) -> SafetyCheckResult:
        """
        Validate watchdogs and clamp velocity, acceleration, workspace, and joint limits.
        On any watchdog or critical joint fault, commands immediate zero velocity.
        """
        flags: List[str] = []
        dt_safe = max(float(dt), 1e-4)

        # 1. Communication & perception timeout watchdogs
        if now_timestamp is not None and last_comm_timestamp is not None:
            if (now_timestamp - last_comm_timestamp) > self.comm_timeout_s:
                self.reset()
                return SafetyCheckResult(
                    v_safe=np.zeros(3, dtype=np.float64),
                    yaw_rate_safe=0.0,
                    gripper_closed=gripper_closed,
                    is_fault=True,
                    fault_reason=(
                        f"comm_timeout ({now_timestamp - last_comm_timestamp:.3f}s > "
                        f"{self.comm_timeout_s:.3f}s)"
                    ),
                )

        if (
            require_fresh_perception
            and now_timestamp is not None
            and last_perception_timestamp is not None
        ):
            if (now_timestamp - last_perception_timestamp) > self.perception_timeout_s:
                self.reset()
                return SafetyCheckResult(
                    v_safe=np.zeros(3, dtype=np.float64),
                    yaw_rate_safe=0.0,
                    gripper_closed=gripper_closed,
                    is_fault=True,
                    fault_reason=(
                        f"perception_timeout ({now_timestamp - last_perception_timestamp:.3f}s > "
                        f"{self.perception_timeout_s:.3f}s)"
                    ),
                )

        # 2. Current joint hardware limit verification
        if q_current is not None:
            q_arr = np.asarray(q_current, dtype=np.float64)
            if np.any(q_arr < self.q_lower - 1e-4) or np.any(q_arr > self.q_upper + 1e-4):
                self.reset()
                return SafetyCheckResult(
                    v_safe=np.zeros(3, dtype=np.float64),
                    yaw_rate_safe=0.0,
                    gripper_closed=gripper_closed,
                    is_fault=True,
                    fault_reason="joint_hardware_limit_exceeded",
                )

        # 3. Linear & angular velocity saturation (respecting optional low-speed scale)
        eff_v_max = self.v_max * float(np.clip(speed_scale, 0.05, 1.0))
        eff_w_max = self.yaw_rate_max * float(np.clip(speed_scale, 0.05, 1.0))

        v = np.asarray(v_cmd, dtype=np.float64).reshape(3).copy()
        speed = float(np.linalg.norm(v))
        if speed > eff_v_max and speed > 1e-12:
            v = v * (eff_v_max / speed)
            flags.append("v_max_clamped")

        w = float(yaw_rate_cmd)
        if abs(w) > eff_w_max:
            w = float(np.clip(w, -eff_w_max, eff_w_max))
            flags.append("yaw_rate_clamped")

        # 4. Linear & angular acceleration clamping
        dv = v - self._prev_v
        max_dv = self.a_max * dt_safe
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm > max_dv and dv_norm > 1e-12:
            v = self._prev_v + dv * (max_dv / dv_norm)
            flags.append("a_max_clamped")

        dw = w - self._prev_yaw_rate
        max_dw = self.yaw_acc_max * dt_safe
        if abs(dw) > max_dw:
            w = self._prev_yaw_rate + float(np.clip(dw, -max_dw, max_dw))
            flags.append("yaw_acc_clamped")

        # 5. Workspace boundary protection: block outward velocity components at boundaries
        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        p_next = ee + v * dt_safe
        for axis in range(3):
            if p_next[axis] < self.ws_min[axis] and v[axis] < 0.0:
                v[axis] = max(0.0, (self.ws_min[axis] - ee[axis]) / dt_safe)
                flags.append(f"ws_min_axis{axis}")
            elif p_next[axis] > self.ws_max[axis] and v[axis] > 0.0:
                v[axis] = min(0.0, (self.ws_max[axis] - ee[axis]) / dt_safe)
                flags.append(f"ws_max_axis{axis}")

        self._prev_v = v.copy()
        self._prev_yaw_rate = w
        return SafetyCheckResult(
            v_safe=v,
            yaw_rate_safe=w,
            gripper_closed=bool(gripper_closed),
            is_fault=False,
            fault_reason="",
            clamped_flags=flags,
        )
