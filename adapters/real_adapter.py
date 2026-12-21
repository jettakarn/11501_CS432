"""
Real Robot & Real Camera Adapters with Mandatory Physical Safety Interlocks.

Strictly enforces pbvs.md Sec. 0.6 & Sec. 4.6:
  1. Never sends ANY motion command to a physical robot without explicit human
     confirmation (`human_confirmed=True` and `confirmation_token="CONFIRM_REAL_ARM_MOTION"`).
  2. Refuses grasping motion if independent hand-eye calibration validation file is missing
     or has error exceeding `calib_tolerance_mm` (Sec. 4.6).
  3. Passes every command through `SafetyGuard` (velocity, acceleration, workspace,
     joint limits, perception timeout, communication timeout) and standalone DLS IK.
  4. Enforces low-speed scaling (`real_first_test_speed_scale`) during initial hardware tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional
import numpy as np

from adapters.base import CameraAdapter, CameraFrame, RobotAdapter, RobotState
import config
from kinematics import FrankaPandaKinematics, extract_downward_yaw
from safety_guard import SafetyCheckResult, SafetyGuard


REQUIRED_CONFIRMATION_TOKEN = "CONFIRM_REAL_ARM_MOTION"


class RealCameraAdapter(CameraAdapter):
    """Adapter interface for a physical RGB-D sensor (e.g., RealSense / ZED callback)."""

    def __init__(
        self,
        capture_fn: Optional[Callable[[], CameraFrame]] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        self._capture_fn = capture_fn
        self._mount_mode = str(self.cfg["camera"].get("mount_mode", "eye_to_hand"))
        self._T_BC_fixed = config.build_extrinsics_T_BC(self.cfg)
        self._T_EC = np.asarray(self.cfg["camera"]["T_EC"], dtype=np.float64)

    @property
    def mount_mode(self) -> str:
        return self._mount_mode

    def get_frame(self) -> CameraFrame:
        if self._capture_fn is None:
            raise RuntimeError(
                "No physical RGB-D camera driver connected (`capture_fn` is None)."
            )
        return self._capture_fn()

    def get_extrinsics_T_BC(self, T_BE_aligned: Optional[np.ndarray] = None) -> np.ndarray:
        if self._mount_mode == "eye_in_hand":
            if T_BE_aligned is None:
                raise ValueError(
                    "eye_in_hand mode requires timestamp-aligned T_BE(t) to compute T_BC."
                )
            return np.asarray(T_BE_aligned, dtype=np.float64) @ self._T_EC
        return self._T_BC_fixed.copy()


class RealRobotAdapter(RobotAdapter):
    """
    Physical Franka Emika Panda adapter with hard human-confirmation & calibration gates.
    """

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        safety_guard: Optional[SafetyGuard] = None,
        human_confirmed: bool = False,
        confirmation_token: str = "",
        first_test_low_speed: bool = True,
        driver_read_q_fn: Optional[Callable[[], np.ndarray]] = None,
        driver_send_dq_fn: Optional[Callable[[np.ndarray, bool], None]] = None,
        driver_stop_fn: Optional[Callable[[], None]] = None,
        require_valid_calibration: bool = True,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        self.safety = safety_guard if safety_guard is not None else SafetyGuard(self.cfg)
        self.kinematics = FrankaPandaKinematics(
            dls_lambda=float(self.cfg["robot"]["dls_lambda"]),
            q_lower=np.asarray(self.cfg["robot"]["joint_limits_lower_rad"], dtype=np.float64),
            q_upper=np.asarray(self.cfg["robot"]["joint_limits_upper_rad"], dtype=np.float64),
            dq_max=np.asarray(self.cfg["robot"]["joint_vel_limits_rad_s"], dtype=np.float64),
            q_nominal=np.asarray(self.cfg["robot"]["home_joints_rad"], dtype=np.float64),
            joint_margin_rad=float(self.cfg["safety"]["joint_limit_margin_rad"]),
        )

        self._human_confirmed = bool(
            human_confirmed and confirmation_token == REQUIRED_CONFIRMATION_TOKEN
        )
        self._first_test_low_speed = bool(first_test_low_speed)
        self._low_speed_scale = float(self.cfg["safety"]["real_first_test_speed_scale"])
        self._require_valid_calibration = bool(require_valid_calibration)

        self._driver_read_q_fn = driver_read_q_fn
        self._driver_send_dq_fn = driver_send_dq_fn
        self._driver_stop_fn = driver_stop_fn

        self._gripper_closed = False
        self._is_fault = False
        self._fault_reason = ""
        self._last_comm_ts = time.monotonic()

    def _verify_human_and_calibration_gates(self) -> None:
        if bool(self.cfg["safety"].get("require_human_confirmation_for_real", True)):
            if not self._human_confirmed:
                raise PermissionError(
                    "SAFETY INTERLOCK: Physical robot motion blocked! Explicit human "
                    "confirmation (`human_confirmed=True` and token "
                    f"'{REQUIRED_CONFIRMATION_TOKEN}') is required before sending any command."
                )

        if self._require_valid_calibration:
            calib_rel = str(self.cfg["safety"]["calibration_file"])
            calib_path = Path(calib_rel)
            if not calib_path.is_absolute():
                calib_path = config.PROJECT_ROOT / calib_path
            if not calib_path.exists():
                raise PermissionError(
                    f"CALIBRATION INTERLOCK: Calibration validation file '{calib_path}' "
                    "not found. Hand-eye calibration verification is required before real runs."
                )
            with calib_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            tol_mm = float(self.cfg["safety"]["calib_tolerance_mm"])
            max_err = float(data.get("independent_max_error_mm", float("inf")))
            if not data.get("passed", False) or max_err > tol_mm:
                raise PermissionError(
                    f"CALIBRATION INTERLOCK: Independent validation error {max_err:.3f} mm "
                    f"exceeds calib_tolerance {tol_mm:.3f} mm. Grasping experiment blocked."
                )

    def get_state(self) -> RobotState:
        if self._driver_read_q_fn is None:
            raise RuntimeError("No physical Franka driver connected (`driver_read_q_fn` is None).")
        q = np.asarray(self._driver_read_q_fn(), dtype=np.float64).reshape(7)
        now = time.monotonic()
        self._last_comm_ts = now
        T_BE = self.kinematics.forward_kinematics(q)
        return RobotState(
            ee_pos=T_BE[:3, 3].copy(),
            ee_yaw=extract_downward_yaw(T_BE[:3, :3]),
            T_BE=T_BE,
            q=q,
            gripper_closed=self._gripper_closed,
            timestamp=now,
            is_fault=self._is_fault,
            fault_reason=self._fault_reason,
        )

    def send_velocity_command(
        self,
        v_cmd: np.ndarray,
        yaw_rate_cmd: float,
        gripper_closed: bool,
        dt: float,
        target_yaw: Optional[float] = None,
        last_perception_timestamp: Optional[float] = None,
        require_fresh_perception: bool = False,
    ) -> SafetyCheckResult:
        self._verify_human_and_calibration_gates()
        if self._driver_send_dq_fn is None:
            raise RuntimeError("No physical Franka driver connected (`driver_send_dq_fn` is None).")

        now = time.monotonic()
        state = self.get_state()
        speed_scale = self._low_speed_scale if self._first_test_low_speed else 1.0

        check = self.safety.filter_command(
            v_cmd=v_cmd,
            yaw_rate_cmd=yaw_rate_cmd,
            gripper_closed=gripper_closed,
            ee_pos=state.ee_pos,
            dt=dt,
            q_current=state.q,
            now_timestamp=now,
            last_perception_timestamp=last_perception_timestamp,
            last_comm_timestamp=self._last_comm_ts,
            require_fresh_perception=require_fresh_perception,
            speed_scale=speed_scale,
        )
        if check.is_fault:
            self._is_fault = True
            self._fault_reason = check.fault_reason
            self.stop()
            return check

        _, dq_cmd, hit_lim = self.kinematics.solve_dls_velocity(
            q=state.q,
            v_linear=check.v_safe,
            yaw_rate=check.yaw_rate_safe,
            target_yaw=target_yaw,
            dt=dt,
        )
        if hit_lim:
            check.clamped_flags.append("dls_joint_limit_clamped")

        self._driver_send_dq_fn(dq_cmd, check.gripper_closed)
        self._gripper_closed = check.gripper_closed
        return check

    def stop(self) -> None:
        self.safety.reset()
        if self._driver_stop_fn is not None:
            self._driver_stop_fn()
        elif self._driver_send_dq_fn is not None:
            self._driver_send_dq_fn(np.zeros(7, dtype=np.float64), self._gripper_closed)

    def reset(self) -> RobotState:
        self._verify_human_and_calibration_gates()
        self._is_fault = False
        self._fault_reason = ""
        self.safety.reset()
        return self.get_state()
