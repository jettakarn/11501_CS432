"""
Finite State Machine (FSM) for Multi-Color Cube Grasping and Sorting (v2).

Implements pbvs.md Sec. 4.5:
  - State cycle:
      SCAN -> APPROACH -> DESCEND -> GRASP -> LIFT ->
      MOVE_TO_ZONE -> RELEASE -> VERIFY -> (next cube SCAN or DONE)
  - Fault recovery & safety:
      * Explicit `FAULT` terminal safety state and `max_retries` limit
      * Integrates `TargetEstimator` (freezes pose under DESCEND occlusion; stops
        and returns to `SCAN` on occlusion timeout or unstable pre-occlusion estimate)
      * Keeps parallel gripper pointing downward and aligns `yaw` to cube (90-deg period)
      * Handles `list[Detection]`, supporting multiple cubes of the same color.
"""

from __future__ import annotations

from enum import Enum
import time
from typing import Any, Dict, List, Optional, Sequence, Set
import numpy as np

import config
from pbvs_controller import PBVSController
from target_estimator import TargetEstimate, TargetEstimator
from vision_pipeline import Detection, VisionPipeline


class TaskState(str, Enum):
    """States of the PBVS pick-and-place sorting FSM (pbvs.md Sec. 4.5)."""

    SCAN = "SCAN"
    APPROACH = "APPROACH"
    APPROACH_PRE_GRASP = "APPROACH"  # Backward-compatible alias
    DESCEND = "DESCEND"
    GRASP = "GRASP"
    LIFT = "LIFT"
    MOVE_TO_ZONE = "MOVE_TO_ZONE"
    RELEASE = "RELEASE"
    VERIFY = "VERIFY"
    DONE = "DONE"
    FAULT = "FAULT"


# Arm poses (Base frame, m) visited by SCAN to uncover cubes hidden beneath the arm
SCAN_VIEWPOINTS_B = ((0.32, 0.00, 0.26), (0.40, 0.32, 0.30), (0.40, -0.32, 0.30))
SCAN_VIEW_TIMEOUT_S = 4.0
SCAN_MIN_VISIBLE_RATIO = 0.75  # Mask area vs. ideal top-face projection to lock a target
SCAN_VIEW_SETTLE_S = 0.05  # > one 30 FPS camera period, so the frame postdates arrival


class PickPlaceFSM:
    """Closed-loop PBVS task state machine decoupled from hardware/simulator backends."""

    def __init__(
        self,
        controller: Optional[PBVSController] = None,
        estimator: Optional[TargetEstimator] = None,
        vision: Optional[VisionPipeline] = None,
        color_order: Optional[Sequence[str]] = None,
        target_zones: Optional[Dict[str, np.ndarray]] = None,
        max_retries: Optional[int] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        fcfg = self.cfg["fsm"]
        scfg = self.cfg["scene"]

        self.controller = controller if controller is not None else PBVSController(cfg=self.cfg)
        self.estimator = estimator if estimator is not None else TargetEstimator(cfg=self.cfg)
        self.vision = vision  # Lazy-created only if legacy `update(rgb, depth, ...)` is called

        self.color_order: List[str] = (
            list(color_order) if color_order is not None else list(scfg["color_order"])
        )
        self.target_zones: Dict[str, np.ndarray] = (
            {k: np.asarray(v, dtype=np.float64).copy() for k, v in target_zones.items()}
            if target_zones is not None
            else {
                k: np.asarray(v, dtype=np.float64).copy()
                for k, v in scfg["target_zones"].items()
            }
        )

        self._cube_size: float = float(scfg["cube_size_m"])
        self._cube_center_z: float = float(scfg["table_z_m"]) + 0.5 * self._cube_size
        self._fx: float = float(self.cfg["camera"]["intrinsics"]["fx"])
        self._fy: float = float(self.cfg["camera"]["intrinsics"]["fy"])

        self.pre_grasp_offset_z: float = float(fcfg["pre_grasp_offset_z_m"])
        self.lift_height_z: float = float(fcfg["lift_height_z_m"])
        self.zone_xy_align_threshold: float = float(fcfg["zone_xy_align_threshold_m"])
        self.zone_verify_tolerance: float = float(fcfg["zone_verify_tolerance_m"])
        self.grasp_dwell_s: float = float(fcfg.get("grasp_dwell_s", 0.0))
        self.release_dwell_s: float = float(fcfg.get("release_dwell_s", 0.0))
        self.state_timeout_s: float = float(fcfg.get("state_timeout_s", 12.0))
        self.max_retries: int = int(
            fcfg["max_retries"] if max_retries is None else max_retries
        )

        self.state: TaskState = TaskState.SCAN
        self.active_color: Optional[str] = None
        self.target_cube_pos: Optional[np.ndarray] = None
        self.target_cube_yaw: float = 0.0
        self.lift_target_pos: Optional[np.ndarray] = None
        self.gripper_closed: bool = False
        self.completed_colors: Set[str] = set()
        self.sorted_count: int = 0
        self.retry_count: int = 0
        self.total_retries: int = 0
        self.fault_reason: str = ""
        self.state_history: List[TaskState] = [TaskState.SCAN]

        self._sim_clock: float = 0.0
        self._state_enter_ts: float = 0.0
        self._dwell_elapsed_s: float = 0.0
        self._verify_clear_ts: Optional[float] = None
        self._verify_retracted: bool = False
        self._reset_scan_views()

    def _reset_scan_views(self) -> None:
        self._scan_view_idx: int = 0
        self._scan_view_start_ts: Optional[float] = None
        self._scan_view_arrive_ts: Optional[float] = None

    def reset(self) -> None:
        """Reset FSM, controller, and target estimator to initial `SCAN` state."""
        self.controller.reset()
        self.estimator.reset()
        self.state = TaskState.SCAN
        self.active_color = None
        self.target_cube_pos = None
        self.target_cube_yaw = 0.0
        self.lift_target_pos = None
        self.gripper_closed = False
        self.completed_colors.clear()
        self.sorted_count = 0
        self.retry_count = 0
        self.total_retries = 0
        self.fault_reason = ""
        self.state_history = [TaskState.SCAN]
        self._sim_clock = 0.0
        self._state_enter_ts = 0.0
        self._dwell_elapsed_s = 0.0
        self._verify_clear_ts = None
        self._verify_retracted = False
        self._reset_scan_views()

    def _transition_to(self, next_state: TaskState, now_ts: float) -> None:
        if next_state != self.state:
            self.state = next_state
            self.state_history.append(next_state)
            self._state_enter_ts = float(now_ts)
            self._dwell_elapsed_s = 0.0
            self._verify_clear_ts = None
            self._verify_retracted = False
            self._reset_scan_views()
            self.controller.reset()

    def _enter_fault(self, reason: str, now_ts: float) -> None:
        self.fault_reason = str(reason)
        self._transition_to(TaskState.FAULT, now_ts)

    def _handle_recoverable_abort(self, reason: str, now_ts: float) -> None:
        """Increment retry counter; return to `SCAN` or latch `FAULT` if max_retries exceeded."""
        self.retry_count += 1
        self.total_retries += 1
        self.estimator.reset()
        self.active_color = None
        self.target_cube_pos = None
        self.gripper_closed = False
        if self.retry_count > self.max_retries:
            self._enter_fault(
                f"max_retries_exceeded ({self.retry_count - 1}/{self.max_retries}): {reason}",
                now_ts,
            )
        else:
            self._transition_to(TaskState.SCAN, now_ts)

    def _is_in_target_zone(self, color: str, pos_b: np.ndarray) -> bool:
        if color not in self.target_zones:
            return False
        zone_pos = self.target_zones[color]
        return bool(np.linalg.norm(pos_b[:2] - zone_pos[:2]) < self.zone_verify_tolerance)

    def _is_on_table(self, det: Detection) -> bool:
        """Reject 'cubes' whose depth was taken from the arm above the table."""
        return abs(float(det.p_B[2]) - self._cube_center_z) <= 0.5 * self._cube_size

    def _is_fully_visible(self, det: Detection) -> bool:
        """Compare the mask area with the pinhole projection of an unoccluded top face."""
        if det.area <= 0.0 or det.depth_median <= 0.0:
            return True  # Area/depth not reported: nothing to check against
        expected_px = self._fx * self._fy * (self._cube_size / det.depth_median) ** 2
        return det.area >= SCAN_MIN_VISIBLE_RATIO * expected_px

    def _select_next_target(
        self, detections: Sequence[Detection], allow_partial: bool = False
    ) -> Optional[Detection]:
        """Select highest-priority unsorted cube; partially hidden ones only if `allow_partial`."""
        unsorted_by_color: Dict[str, List[Detection]] = {c: [] for c in self.color_order}
        in_zone_colors: Set[str] = set()

        for det in detections:
            if det.color not in unsorted_by_color or not self._is_on_table(det):
                continue
            if self._is_in_target_zone(det.color, det.p_B):
                in_zone_colors.add(det.color)
            else:
                unsorted_by_color[det.color].append(det)

        for c in self.color_order:
            if c in in_zone_colors and len(unsorted_by_color[c]) == 0:
                self.completed_colors.add(c)

        for color in self.color_order:
            candidates = unsorted_by_color[color]
            if candidates:
                self.completed_colors.discard(color)
                if not allow_partial:
                    candidates = [d for d in candidates if self._is_fully_visible(d)]
            if candidates:
                candidates.sort(key=lambda d: -d.confidence)
                return candidates[0]
        return None

    def step_with_detections(
        self,
        detections: Sequence[Detection],
        frame_timestamp: float,
        ee_pos: np.ndarray,
        ee_yaw: float = 0.0,
        now_timestamp: Optional[float] = None,
        dt: float = config.DT,
        has_perception_packet: bool = True,
        robot_fault: bool = False,
        robot_fault_reason: str = "",
        enforce_yaw_convergence: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute one control-loop FSM step using the latest `list[Detection]` packet.
        """
        self._sim_clock += float(dt)
        now_ts = float(self._sim_clock if now_timestamp is None else now_timestamp)
        if len(self.state_history) == 1 and self._state_enter_ts == 0.0:
            self._state_enter_ts = now_ts

        ee = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        v_cmd = np.zeros(3, dtype=np.float64)
        yaw_rate = 0.0
        p_target = ee.copy()
        target_yaw: Optional[float] = None
        estimate: Optional[TargetEstimate] = None

        if robot_fault and self.state != TaskState.FAULT:
            self._enter_fault(f"robot_safety_fault: {robot_fault_reason}", now_ts)

        # State duration watchdog for active motion states
        if self.state not in (TaskState.SCAN, TaskState.DONE, TaskState.FAULT):
            if (now_ts - self._state_enter_ts) > self.state_timeout_s:
                self._handle_recoverable_abort(
                    f"state_timeout_in_{self.state.value}", now_ts
                )

        if self.state == TaskState.FAULT:
            v_cmd = np.zeros(3, dtype=np.float64)
            yaw_rate = 0.0

        elif self.state == TaskState.DONE:
            self.gripper_closed = False
            v_cmd = np.zeros(3, dtype=np.float64)
            yaw_rate = 0.0

        elif self.state == TaskState.SCAN:
            self.gripper_closed = False
            if has_perception_packet:
                # Partially hidden cubes are a last resort once every viewpoint has been tried
                chosen = self._select_next_target(
                    detections, allow_partial=self._scan_view_idx >= len(SCAN_VIEWPOINTS_B)
                )
                if chosen is not None:
                    self.active_color = chosen.color
                    estimate = self.estimator.lock_target(chosen)
                    self.target_cube_pos = estimate.p_B.copy()
                    self.target_cube_yaw = estimate.yaw
                    self._transition_to(TaskState.APPROACH, now_ts)
                elif (
                    not set(self.color_order) <= self.completed_colors
                    and self._scan_view_idx < len(SCAN_VIEWPOINTS_B)
                ):
                    # A color is unaccounted for and may be hidden beneath the arm: look from
                    # each viewpoint (with a frame captured after arriving) before declaring DONE
                    p_target = np.array(SCAN_VIEWPOINTS_B[self._scan_view_idx], dtype=np.float64)
                    if self._scan_view_start_ts is None:
                        self._scan_view_start_ts = now_ts
                    if self._scan_view_arrive_ts is None:
                        arrived = float(np.linalg.norm(p_target - ee)) < 0.02
                        timed_out = (now_ts - self._scan_view_start_ts) > SCAN_VIEW_TIMEOUT_S
                        if arrived or timed_out:
                            self._scan_view_arrive_ts = now_ts
                        else:
                            v_cmd = self.controller.compute_velocity(p_target, ee, dt=dt)
                    elif frame_timestamp >= self._scan_view_arrive_ts + SCAN_VIEW_SETTLE_S:
                        self._scan_view_idx += 1
                        self._scan_view_start_ts = None
                        self._scan_view_arrive_ts = None
                else:
                    self._transition_to(TaskState.DONE, now_ts)

        elif self.state == TaskState.APPROACH:
            assert self.active_color is not None
            estimate = self.estimator.update(
                detections, frame_timestamp=frame_timestamp, now_timestamp=now_ts
            )
            if estimate.lost_target:
                self._handle_recoverable_abort(estimate.lost_reason, now_ts)
            else:
                self.target_cube_pos = estimate.p_B.copy()
                self.target_cube_yaw = estimate.yaw
                p_target = self.target_cube_pos + np.array(
                    [0.0, 0.0, self.pre_grasp_offset_z], dtype=np.float64
                )
                target_yaw = self.target_cube_yaw if enforce_yaw_convergence else None
                ctrl = self.controller.step(
                    p_target=p_target,
                    p_ee=ee,
                    target_yaw=target_yaw,
                    ee_yaw=ee_yaw,
                    v_hat=estimate.v_hat,
                    dt=dt,
                )
                v_cmd = ctrl["v_cmd"]
                yaw_rate = ctrl["yaw_rate"]
                if ctrl["converged"] and estimate.is_stable:
                    self._transition_to(TaskState.DESCEND, now_ts)

        elif self.state == TaskState.DESCEND:
            assert self.active_color is not None
            estimate = self.estimator.update(
                detections, frame_timestamp=frame_timestamp, now_timestamp=now_ts
            )
            if estimate.lost_target:
                self._handle_recoverable_abort(estimate.lost_reason, now_ts)
            else:
                # Note: when occluded during DESCEND, `estimate.p_B` is frozen (v_hat = 0)
                self.target_cube_pos = estimate.p_B.copy()
                self.target_cube_yaw = estimate.yaw
                p_target = self.target_cube_pos.copy()
                target_yaw = self.target_cube_yaw
                ctrl = self.controller.step(
                    p_target=p_target,
                    p_ee=ee,
                    target_yaw=target_yaw,
                    ee_yaw=ee_yaw,
                    v_hat=estimate.v_hat,
                    dt=dt,
                )
                v_cmd = ctrl["v_cmd"]
                yaw_rate = ctrl["yaw_rate"]
                if ctrl["pos_converged"]:
                    self._transition_to(TaskState.GRASP, now_ts)

        elif self.state == TaskState.GRASP:
            self.gripper_closed = True
            v_cmd = np.zeros(3, dtype=np.float64)
            target_yaw = self.target_cube_yaw
            self._dwell_elapsed_s += float(dt)
            if self._dwell_elapsed_s >= self.grasp_dwell_s:
                self.lift_target_pos = np.array(
                    [ee[0], ee[1], self.lift_height_z], dtype=np.float64
                )
                self._transition_to(TaskState.LIFT, now_ts)

        elif self.state == TaskState.LIFT:
            assert self.lift_target_pos is not None
            self.gripper_closed = True
            p_target = self.lift_target_pos.copy()
            target_yaw = self.target_cube_yaw
            ctrl = self.controller.step(
                p_target=p_target,
                p_ee=ee,
                target_yaw=target_yaw,
                ee_yaw=ee_yaw,
                dt=dt,
            )
            v_cmd = ctrl["v_cmd"]
            yaw_rate = ctrl["yaw_rate"]
            if ctrl["pos_converged"]:
                self._transition_to(TaskState.MOVE_TO_ZONE, now_ts)

        elif self.state == TaskState.MOVE_TO_ZONE:
            assert self.active_color is not None
            self.gripper_closed = True
            zone_pos = self.target_zones[self.active_color]
            target_yaw = 0.0  # Align cube neatly with Base axes at drop zone

            xy_dist = float(np.linalg.norm(ee[:2] - zone_pos[:2]))
            if xy_dist > self.zone_xy_align_threshold:
                p_target = np.array(
                    [zone_pos[0], zone_pos[1], self.lift_height_z], dtype=np.float64
                )
                v_cmd = self.controller.compute_velocity(p_target, ee, dt=dt)
                yaw_rate = self.controller.compute_yaw_rate(target_yaw, ee_yaw)
            else:
                p_target = zone_pos.copy()
                ctrl = self.controller.step(
                    p_target=p_target,
                    p_ee=ee,
                    target_yaw=target_yaw if enforce_yaw_convergence else None,
                    ee_yaw=ee_yaw,
                    dt=dt,
                )
                v_cmd = ctrl["v_cmd"]
                yaw_rate = ctrl["yaw_rate"]
                if ctrl["converged"]:
                    self._transition_to(TaskState.RELEASE, now_ts)

        elif self.state == TaskState.RELEASE:
            self.gripper_closed = False
            v_cmd = np.zeros(3, dtype=np.float64)
            target_yaw = 0.0
            self._dwell_elapsed_s += float(dt)
            if self._dwell_elapsed_s >= self.release_dwell_s:
                self._transition_to(TaskState.VERIFY, now_ts)

        elif self.state == TaskState.VERIFY:
            assert self.active_color is not None
            self.gripper_closed = False
            # Lift clear of placed cube (>= 0.125 m) and wait for a frame captured AFTER clearing.
            # If a 3D overhead arm still occludes the drop zone at x~0.60, retract clear of the ray first.
            clear_z = max(self.pre_grasp_offset_z + 0.025, self.lift_height_z * 0.85)
            if ee[2] < clear_z - 0.005 and not self._verify_retracted:
                p_target = np.array([ee[0], ee[1], max(ee[2], clear_z)], dtype=np.float64)
                v_cmd = self.controller.compute_velocity(p_target, ee, dt=dt)
            else:
                if self._verify_clear_ts is None:
                    self._verify_clear_ts = now_ts
                is_fresh_frame = (frame_timestamp >= self._verify_clear_ts - 1e-6)
                if has_perception_packet and is_fresh_frame:
                    placed_ok = any(
                        d.color == self.active_color and self._is_in_target_zone(d.color, d.p_B)
                        for d in detections
                    )
                    if placed_ok:
                        self.sorted_count += 1
                        self.completed_colors.add(self.active_color)
                        self.retry_count = 0
                        self.estimator.reset()
                        self.active_color = None
                        self.target_cube_pos = None
                        self._transition_to(TaskState.SCAN, now_ts)
                    elif not self._verify_retracted and ee[0] > 0.34:
                        retract_target = np.array([0.32, 0.00, max(clear_z, 0.25)], dtype=np.float64)
                        p_target = retract_target
                        v_cmd = self.controller.compute_velocity(p_target, ee, dt=dt)
                        if ee[0] <= 0.345 and ee[2] >= 0.23:
                            self._verify_retracted = True
                            self._verify_clear_ts = now_ts
                    else:
                        self._handle_recoverable_abort(
                            f"verify_failed_for_{self.active_color}", now_ts
                        )

        e_p = self.controller.compute_error(p_target, ee)
        return {
            "state": self.state,
            "active_color": self.active_color,
            "p_target": p_target,
            "target_yaw": target_yaw,
            "v_cmd": v_cmd,
            "yaw_rate": yaw_rate,
            "e_p": e_p,
            "gripper_closed": self.gripper_closed,
            "detections": list(detections),
            "estimate": estimate,
            "retry_count": self.retry_count,
            "total_retries": self.total_retries,
            "fault": self.state == TaskState.FAULT,
            "fault_reason": self.fault_reason,
            "done": self.state == TaskState.DONE,
        }

    def update(
        self,
        rgb_img: np.ndarray,
        depth_img: np.ndarray,
        ee_pos: np.ndarray,
        ee_yaw: Optional[float] = None,
        K: Optional[np.ndarray] = None,
        T_BC: Optional[np.ndarray] = None,
        timestamp: Optional[float] = None,
        dt: float = config.DT,
    ) -> Dict[str, Any]:
        """
        Synchronous convenience method running `VisionPipeline` + `step_with_detections`.
        """
        if self.vision is None:
            # Default to HSV for standalone image-in/command-out offline unit calls
            self.vision = VisionPipeline(mode="hsv", cfg=self.cfg)

        ts = (self._sim_clock + float(dt)) if timestamp is None else float(timestamp)
        K_mat = config.CAMERA_INTRINSICS if K is None else K
        T_bc_mat = config.T_BC_MATRIX if T_BC is None else T_BC
        dets = self.vision.detect(rgb_img, depth_img, K_mat, T_bc_mat, ts)

        out = self.step_with_detections(
            detections=dets,
            frame_timestamp=ts,
            ee_pos=ee_pos,
            ee_yaw=0.0 if ee_yaw is None else float(ee_yaw),
            now_timestamp=ts,
            dt=dt,
            has_perception_packet=True,
            enforce_yaw_convergence=(ee_yaw is not None),
        )
        # Provide dict-keyed detections view under `detections_by_color` and keep `detections`
        out["detections_list"] = dets
        out["detections"] = {
            d.color: {
                "uv": d.uv,
                "bbox": d.bbox,
                "p_B": d.p_B.copy(),
                "yaw": d.yaw,
                "confidence": d.confidence,
                "timestamp": d.timestamp,
            }
            for d in reversed(dets)  # First (highest-priority) overwrites lower-priority
        }
        return out
