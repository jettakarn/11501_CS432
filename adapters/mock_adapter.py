"""
Mock Camera & Robot Adapters wrapping `MockIsaacEnv` + `SafetyGuard`.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional
import numpy as np

from adapters.base import CameraAdapter, CameraFrame, RobotAdapter, RobotState
import config
from mock_isaac_env import MockIsaacEnv
from safety_guard import SafetyCheckResult, SafetyGuard


class MockCameraAdapter(CameraAdapter):
    """RGB-D camera adapter backed by `MockIsaacEnv`."""

    def __init__(
        self,
        env: MockIsaacEnv,
        cfg: Optional[Dict[str, Any]] = None,
        add_noise: bool = False,
        lighting_mode: str = "normal",
        simulated_capture_delay_s: float = 0.0,
    ) -> None:
        self.env = env
        self.cfg = cfg if cfg is not None else env.cfg
        self.add_noise = bool(add_noise)
        self.lighting_mode = str(lighting_mode)
        self.simulated_capture_delay_s = float(simulated_capture_delay_s)
        self._mount_mode = str(self.cfg["camera"].get("mount_mode", "eye_to_hand"))
        self._T_BC_fixed = config.build_extrinsics_T_BC(self.cfg)
        self._T_EC = np.asarray(self.cfg["camera"]["T_EC"], dtype=np.float64)
        self._K = config.build_intrinsics_matrix(self.cfg)

    @property
    def mount_mode(self) -> str:
        return self._mount_mode

    def get_frame(self) -> CameraFrame:
        ts = time.monotonic()
        rgb, depth = self.env.render_rgbd(
            add_noise=self.add_noise,
            lighting_mode=self.lighting_mode,
        )
        if self.simulated_capture_delay_s > 0.0:
            time.sleep(self.simulated_capture_delay_s)
        return CameraFrame(rgb=rgb, depth=depth, K=self._K.copy(), timestamp=ts)

    def get_extrinsics_T_BC(self, T_BE_aligned: Optional[np.ndarray] = None) -> np.ndarray:
        if self._mount_mode == "eye_in_hand":
            if T_BE_aligned is None:
                return self.env.get_current_T_BC()
            return np.asarray(T_BE_aligned, dtype=np.float64) @ self._T_EC
        return self._T_BC_fixed.copy()


class MockRobotAdapter(RobotAdapter):
    """7-DoF Franka Panda adapter backed by `MockIsaacEnv` (DLS IK) and `SafetyGuard`."""

    def __init__(
        self,
        env: MockIsaacEnv,
        cfg: Optional[Dict[str, Any]] = None,
        safety_guard: Optional[SafetyGuard] = None,
    ) -> None:
        self.env = env
        self.cfg = cfg if cfg is not None else env.cfg
        self.safety = safety_guard if safety_guard is not None else SafetyGuard(self.cfg)
        self._is_fault = False
        self._fault_reason = ""
        self._last_comm_ts = time.monotonic()

    def get_state(self) -> RobotState:
        now = time.monotonic()
        self._last_comm_ts = now
        with self.env._lock:
            return RobotState(
                ee_pos=self.env.ee_pos.copy(),
                ee_yaw=float(self.env.ee_yaw),
                T_BE=self.env.T_BE.copy(),
                q=self.env.q.copy(),
                gripper_closed=bool(self.env.gripper_closed),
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
        now = time.monotonic()
        state = self.get_state()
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
        )
        self._last_comm_ts = now

        if check.is_fault:
            self._is_fault = True
            self._fault_reason = check.fault_reason
            self.env.step_ee(np.zeros(3, dtype=np.float64), dt=dt, yaw_rate=0.0)
            return check

        self.env.set_gripper(check.gripper_closed)
        self.env.step_ee(
            velocity=check.v_safe,
            dt=dt,
            yaw_rate=check.yaw_rate_safe,
            target_yaw=target_yaw,
        )
        if self.env.hit_joint_limit:
            check.clamped_flags.append("dls_joint_limit_clamped")
        return check

    def stop(self) -> None:
        self.safety.reset()
        self.env.step_ee(np.zeros(3, dtype=np.float64), dt=1e-3, yaw_rate=0.0)

    def reset(self) -> RobotState:
        self._is_fault = False
        self._fault_reason = ""
        self.safety.reset()
        self.env.reset()
        self._last_comm_ts = time.monotonic()
        return self.get_state()
