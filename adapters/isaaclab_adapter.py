"""
NVIDIA Isaac Lab Camera & Franka Panda DLS Differential IK Adapters.

Designed for deployment on the RTX 3070 workstation running NVIDIA Isaac Lab
(supports Isaac Lab 3.1/4.0+ Newton/MJWarp + Warp Renderer as well as PhysX/OVRTX).
Uses lazy imports so the upper-layer system runs without `isaaclab` or `torch`
installed on offline machines.

Attribution Note (pbvs.md Sec. 2 #6):
  Damped Least Squares (DLS) IK integration follows NVIDIA Isaac Lab's official
  `DifferentialIKController` & `DifferentialIKControllerCfg` API documentation.
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Dict, Optional, Sequence
import numpy as np

from adapters.base import CameraAdapter, CameraFrame, RobotAdapter, RobotState
import config
from kinematics import desired_downward_rotation, extract_downward_yaw, orientation_error_world
from safety_guard import SafetyCheckResult, SafetyGuard


def _unwrap_torch(tensor_or_view: Any) -> Any:
    """Unwrap Isaac Lab 4.0 Warp/TensorView `.torch` attribute if present."""
    return tensor_or_view.torch if hasattr(tensor_or_view, "torch") else tensor_or_view


class IsaacLabCameraAdapter(CameraAdapter):
    """
    Wraps an `isaaclab.sensors.Camera` sensor providing aligned `rgb` and
    `distance_to_image_plane` tensors, with optional thread synchronization for
    asynchronous dual-loop perception/control execution.
    """

    def __init__(
        self,
        isaac_camera: Any,
        cfg: Optional[Dict[str, Any]] = None,
        env_index: int = 0,
        sim_lock: Optional[threading.RLock] = None,
    ) -> None:
        self.camera = isaac_camera
        self.cfg = cfg if cfg is not None else config.CFG
        self.env_index = int(env_index)
        self._sim_lock = sim_lock
        self._mount_mode = str(self.cfg["camera"].get("mount_mode", "eye_to_hand"))
        self._T_BC_fixed = config.build_extrinsics_T_BC(self.cfg)
        self._T_EC = np.asarray(self.cfg["camera"]["T_EC"], dtype=np.float64)
        self._K_default = config.build_intrinsics_matrix(self.cfg)

    @property
    def mount_mode(self) -> str:
        return self._mount_mode

    def get_frame(self) -> CameraFrame:
        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            ts = time.monotonic()
            out = self.camera.data.output
            rgb_tensor = _unwrap_torch(out["rgb"])[self.env_index]
            depth_tensor = _unwrap_torch(out["distance_to_image_plane"])[self.env_index]

            rgb = rgb_tensor.detach().cpu().numpy()
            depth = depth_tensor.detach().cpu().numpy().squeeze().astype(np.float32)

            if hasattr(self.camera.data, "intrinsic_matrices"):
                K = (
                    _unwrap_torch(self.camera.data.intrinsic_matrices)[self.env_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            else:
                K = self._K_default.copy()

        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            rgb = rgb.copy()

        return CameraFrame(rgb=rgb, depth=depth, K=K, timestamp=ts)

    def get_extrinsics_T_BC(self, T_BE_aligned: Optional[np.ndarray] = None) -> np.ndarray:
        if self._mount_mode == "eye_in_hand":
            if T_BE_aligned is None:
                raise ValueError(
                    "eye_in_hand mode requires timestamp-aligned T_BE(t) to compute T_BC."
                )
            return np.asarray(T_BE_aligned, dtype=np.float64) @ self._T_EC
        return self._T_BC_fixed.copy()


class IsaacLabRobotAdapter(RobotAdapter):
    """
    Wraps a Franka Emika Panda `Articulation` and Isaac Lab's `DifferentialIKController`
    (`ik_method='dls'`) with fingertip TCP offset `[0, 0, 0.1034]`, mandatory `SafetyGuard`,
    and explicit joint-limit verification.
    """

    def __init__(
        self,
        sim_env: Any,
        robot_articulation: Any,
        ee_frame_idx: int,
        arm_joint_ids: Sequence[int],
        gripper_joint_ids: Sequence[int],
        cfg: Optional[Dict[str, Any]] = None,
        safety_guard: Optional[SafetyGuard] = None,
        env_index: int = 0,
        tcp_offset_pos: Sequence[float] = (0.0, 0.0, 0.1034),
        max_joint_lead_rad: float = 0.15,
        sim_lock: Optional[threading.RLock] = None,
    ) -> None:
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        import isaaclab.utils.math as math_utils

        self._torch = torch
        self._math_utils = math_utils
        self.sim_env = sim_env
        self.robot = robot_articulation
        self.ee_frame_idx = int(ee_frame_idx)
        self.arm_joint_ids = [int(j) for j in arm_joint_ids]
        self.gripper_joint_ids = [int(j) for j in gripper_joint_ids]
        self.cfg = cfg if cfg is not None else config.CFG
        self.safety = safety_guard if safety_guard is not None else SafetyGuard(self.cfg)
        self.env_index = int(env_index)
        self.device = self.robot.device
        self._sim_lock = sim_lock
        self._max_joint_lead_rad = float(max_joint_lead_rad)

        self._jacobi_body_idx = (
            self.ee_frame_idx - 1 if getattr(self.robot, "is_fixed_base", True) else self.ee_frame_idx
        )
        base_dofs = int(getattr(self.robot, "num_base_dofs", 0))
        self._jacobi_joint_ids = [j + base_dofs for j in self.arm_joint_ids]

        self._tcp_offset_t = torch.tensor(
            [list(float(v) for v in tcp_offset_pos)],
            dtype=torch.float32,
            device=self.device,
        ).repeat(self.robot.num_instances, 1)

        dls_lambda = float(self.cfg["robot"]["dls_lambda"])
        ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": dls_lambda},
        )
        self.diff_ik = DifferentialIKController(
            ik_cfg, num_envs=self.robot.num_instances, device=self.device
        )

        self._q_lower = np.asarray(self.cfg["robot"]["joint_limits_lower_rad"], dtype=np.float64)
        self._q_upper = np.asarray(self.cfg["robot"]["joint_limits_upper_rad"], dtype=np.float64)
        self._q_margin = float(self.cfg["safety"]["joint_limit_margin_rad"])
        self._q_low_t = torch.tensor(
            self._q_lower + self._q_margin, dtype=torch.float32, device=self.device
        )
        self._q_high_t = torch.tensor(
            self._q_upper - self._q_margin, dtype=torch.float32, device=self.device
        )

        self._q_cmd = _unwrap_torch(self.robot.data.joint_pos)[:, self.arm_joint_ids].clone()
        self._gripper_closed = False
        self._is_fault = False
        self._fault_reason = ""
        self._last_comm_ts = time.monotonic()

    def _compute_tcp_pose_and_offset_b(self):
        """Compute fingertip TCP position & quaternion (x,y,z,w) in Robot Base frame."""
        mu = self._math_utils
        hand_pos_w = _unwrap_torch(self.robot.data.body_pos_w)[:, self.ee_frame_idx]
        hand_quat_w = _unwrap_torch(self.robot.data.body_quat_w)[:, self.ee_frame_idx]
        root_pos_w = _unwrap_torch(self.robot.data.root_pos_w)
        root_quat_w = _unwrap_torch(self.robot.data.root_quat_w)

        hand_pos_b, hand_quat_b = mu.subtract_frame_transforms(
            root_pos_w, root_quat_w, hand_pos_w, hand_quat_w
        )
        offset_b = mu.quat_apply(hand_quat_b, self._tcp_offset_t)
        tcp_pos_b = hand_pos_b + offset_b
        return tcp_pos_b, hand_quat_b, offset_b

    def _compute_tcp_jacobian_b(self, offset_b):
        """Compute 6x7 geometric Jacobian of fingertip TCP in Robot Base frame."""
        torch = self._torch
        mu = self._math_utils
        if hasattr(self.robot.data, "body_link_jacobian_w"):
            J_w = _unwrap_torch(self.robot.data.body_link_jacobian_w)[
                :, self._jacobi_body_idx, :, self._jacobi_joint_ids
            ].clone()
        else:
            J_w = self.robot.root_physx_view.get_jacobians()[
                :, self._jacobi_body_idx, :, self._jacobi_joint_ids
            ].clone()

        root_quat_w = _unwrap_torch(self.robot.data.root_quat_w)
        R_inv = mu.matrix_from_quat(mu.quat_inv(root_quat_w))
        J_b = J_w.clone()
        J_b[:, :3, :] = torch.bmm(R_inv, J_w[:, :3, :])
        J_b[:, 3:, :] = torch.bmm(R_inv, J_w[:, 3:, :])
        J_b[:, :3, :] += torch.linalg.cross(J_b[:, 3:, :], offset_b[:, :, None], dim=1)
        return J_b

    def _set_joint_targets(self, q_target, joint_ids) -> None:
        if hasattr(self.robot, "actuators") and hasattr(self.robot.actuators, "target_command"):
            self.robot.actuators.target_command.set_position_index(
                value=q_target, joint_ids=joint_ids
            )
        else:
            self.robot.set_joint_position_target(q_target, joint_ids=joint_ids)

    def get_state(self) -> RobotState:
        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            now = time.monotonic()
            self._last_comm_ts = now
            idx = self.env_index

            tcp_pos_b, tcp_quat_b, _ = self._compute_tcp_pose_and_offset_b()
            p_ee_b = tcp_pos_b[idx].detach().cpu().numpy().astype(np.float64)
            R_ee_b = (
                self._math_utils.matrix_from_quat(tcp_quat_b[idx])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            q = (
                _unwrap_torch(self.robot.data.joint_pos)[idx, self.arm_joint_ids]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        T_BE = np.eye(4, dtype=np.float64)
        T_BE[:3, :3] = R_ee_b
        T_BE[:3, 3] = p_ee_b
        ee_yaw = extract_downward_yaw(R_ee_b)

        return RobotState(
            ee_pos=p_ee_b,
            ee_yaw=ee_yaw,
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
        torch = self._torch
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
            self.stop()
            return check

        # Match actual elapsed control dt via physics substepping so sync (20 Hz) and async (80 Hz) run 1:1 with real time
        if hasattr(self.sim_env, "compute_effective_dt"):
            sim_dt = float(self.sim_env.compute_effective_dt(dt))
        elif hasattr(self.sim_env, "control_dt"):
            sim_dt = float(self.sim_env.control_dt)
        else:
            sim_dt = float(dt)
        dp = check.v_safe * sim_dt
        des_yaw = (
            float(target_yaw)
            if target_yaw is not None
            else (state.ee_yaw + check.yaw_rate_safe * sim_dt)
        )
        R_des = desired_downward_rotation(des_yaw)
        e_rot = orientation_error_world(R_des, state.T_BE[:3, :3])
        drot = np.clip(6.0 * e_rot * sim_dt, -0.20, 0.20)
        delta_pose = torch.tensor(
            np.concatenate([dp, drot])[None, :], dtype=torch.float32, device=self.device
        )

        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            idx = self.env_index
            tcp_pos_b, tcp_quat_b, offset_b = self._compute_tcp_pose_and_offset_b()
            jacobian = self._compute_tcp_jacobian_b(offset_b)
            q_meas = _unwrap_torch(self.robot.data.joint_pos)[:, self.arm_joint_ids]

            self.diff_ik.set_command(delta_pose, ee_pos=tcp_pos_b, ee_quat=tcp_quat_b)
            q_des = self.diff_ik.compute(tcp_pos_b, tcp_quat_b, jacobian, self._q_cmd)

            # Explicit joint-limit clamping required alongside DLS (pbvs.md Sec. 4.5)
            q_des_clamped = torch.clamp(q_des, min=self._q_low_t, max=self._q_high_t)
            if not torch.allclose(q_des[idx], q_des_clamped[idx]):
                check.clamped_flags.append("dls_joint_limit_clamped")

            # Bound tracking lead relative to measured joint angles to prevent windup on contact
            self._q_cmd = torch.clamp(
                q_des_clamped,
                min=q_meas - self._max_joint_lead_rad,
                max=q_meas + self._max_joint_lead_rad,
            )

            self._set_joint_targets(self._q_cmd, self.arm_joint_ids)
            grip_target = 0.0 if check.gripper_closed else 0.04
            grip_tensor = torch.full(
                (self.robot.num_instances, len(self.gripper_joint_ids)),
                grip_target,
                dtype=self._q_cmd.dtype,
                device=self.device,
            )
            self._set_joint_targets(grip_tensor, self.gripper_joint_ids)
            self._gripper_closed = check.gripper_closed

            if hasattr(self.sim_env, "step_sim"):
                try:
                    self.sim_env.step_sim(dt)
                except TypeError:
                    self.sim_env.step_sim()

        return check

    def stop(self) -> None:
        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            self.safety.reset()
            q_meas = _unwrap_torch(self.robot.data.joint_pos)[:, self.arm_joint_ids].clone()
            self._q_cmd = q_meas
            self._set_joint_targets(q_meas, self.arm_joint_ids)

    def sync_commanded_joints(self) -> None:
        """Synchronize internal commanded joint buffer with current simulation joint state."""
        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            self._q_cmd = _unwrap_torch(self.robot.data.joint_pos)[:, self.arm_joint_ids].clone()

    def reset(self) -> RobotState:
        guard = self._sim_lock if self._sim_lock is not None else contextlib.nullcontext()
        with guard:
            self._is_fault = False
            self._fault_reason = ""
            self._gripper_closed = False
            self.safety.reset()
            self.diff_ik.reset()
            if hasattr(self.sim_env, "reset"):
                self.sim_env.reset()
            self._q_cmd = _unwrap_torch(self.robot.data.joint_pos)[:, self.arm_joint_ids].clone()
            self._last_comm_ts = time.monotonic()
        return self.get_state()
