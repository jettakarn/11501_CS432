"""
Synchronous and Asynchronous Dual-Loop PBVS Execution Engine (pbvs.md Sec. 3).

Supports running the exact same upper-layer stack (`VisionPipeline`,
`TargetEstimator`, `PickPlaceFSM`, `PBVSController`, `CameraAdapter`, `RobotAdapter`)
in two scheduling architectures:
  - `sync`:  Single sequential thread (Camera -> Vision -> FSM -> PBVS -> IK -> Arm)
  - `async`: Asynchronous dual-loop exchanging timestamped packets via
             `ThreadSafeStateBuffer`:
               * Perception thread @ target 15-30 Hz
               * Control thread    @ target 50-100 Hz
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, List, Optional
import numpy as np

from adapters.base import CameraAdapter, RobotAdapter
import config
from pbvs_controller import PBVSController
from state_buffer import PerceptionPacket, ThreadSafeStateBuffer
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM, TaskState
from vision_pipeline import VisionPipeline


@dataclass
class LoopTelemetry:
    """Detailed timing and trajectory telemetry collected during a system run."""

    loop_mode: str
    control_timestamps: List[float] = field(default_factory=list)
    control_dt_s: List[float] = field(default_factory=list)
    e2e_latency_ms: List[float] = field(default_factory=list)
    perception_inference_ms: List[float] = field(default_factory=list)
    perception_intervals_s: List[float] = field(default_factory=list)
    states: List[str] = field(default_factory=list)
    ee_positions: List[List[float]] = field(default_factory=list)
    v_cmds: List[List[float]] = field(default_factory=list)
    final_state: str = "SCAN"
    fault_reason: str = ""
    total_time_s: float = 0.0
    total_retries: int = 0


class PBVSSystemRunner:
    """Executes the PBVS pick-and-place system in either `sync` or `async` mode."""

    def __init__(
        self,
        camera: CameraAdapter,
        robot: RobotAdapter,
        vision: VisionPipeline,
        fsm: PickPlaceFSM,
        cfg: Optional[Dict[str, Any]] = None,
        simulated_extra_vision_delay_s: float = 0.0,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        self.camera = camera
        self.robot = robot
        self.vision = vision
        self.fsm = fsm
        self.buffer = ThreadSafeStateBuffer()
        self.perception_hz: float = float(self.cfg["system"]["perception_hz"])
        self.control_hz: float = float(self.cfg["system"]["control_hz"])
        self.simulated_extra_vision_delay_s: float = float(simulated_extra_vision_delay_s)

    def _run_one_perception_cycle(self) -> PerceptionPacket:
        frame = self.camera.get_frame()
        t0 = time.monotonic()

        T_BE_aligned = None
        if self.camera.mount_mode == "eye_in_hand":
            T_BE_aligned = self.buffer.lookup_T_BE_at(frame.timestamp)
            if T_BE_aligned is None:
                T_BE_aligned = self.robot.get_state().T_BE

        T_BC = self.camera.get_extrinsics_T_BC(T_BE_aligned=T_BE_aligned)
        dets = self.vision.detect(
            rgb=frame.rgb,
            depth=frame.depth,
            K=frame.K,
            T_BC=T_BC,
            timestamp=frame.timestamp,
        )
        if self.simulated_extra_vision_delay_s > 0.0:
            time.sleep(self.simulated_extra_vision_delay_s)
        t1 = time.monotonic()
        infer_ms = (t1 - t0) * 1000.0
        return self.buffer.publish_perception(
            detections=dets,
            frame_timestamp=frame.timestamp,
            ready_timestamp=t1,
            inference_latency_ms=infer_ms,
        )

    def run(
        self,
        loop_mode: Optional[str] = None,
        max_duration_s: float = 25.0,
    ) -> LoopTelemetry:
        mode = str(loop_mode if loop_mode is not None else self.cfg["system"]["loop_mode"]).lower()
        if mode == "sync":
            return self._run_sync(max_duration_s=max_duration_s)
        if mode == "async":
            return self._run_async(max_duration_s=max_duration_s)
        raise ValueError(f"Unsupported loop_mode '{mode}'.")

    def _run_sync(self, max_duration_s: float) -> LoopTelemetry:
        self.buffer.clear()
        self.fsm.reset()
        telemetry = LoopTelemetry(loop_mode="sync")

        target_dt = 1.0 / self.control_hz
        t_start = time.monotonic()
        t_prev = t_start
        last_perc_ts: Optional[float] = None

        while (time.monotonic() - t_start) < max_duration_s:
            t_loop_begin = time.monotonic()
            r_state = self.robot.get_state()
            self.buffer.record_robot_pose(
                r_state.timestamp,
                r_state.ee_pos,
                r_state.ee_yaw,
                r_state.T_BE,
                r_state.q,
                r_state.gripper_closed,
            )

            pkt = self._run_one_perception_cycle()
            telemetry.perception_inference_ms.append(pkt.inference_latency_ms)
            if last_perc_ts is not None:
                telemetry.perception_intervals_s.append(pkt.ready_timestamp - last_perc_ts)
            last_perc_ts = pkt.ready_timestamp

            now = time.monotonic()
            actual_dt = max(1e-4, now - t_prev)
            t_prev = now

            out = self.fsm.step_with_detections(
                detections=pkt.detections,
                frame_timestamp=pkt.frame_timestamp,
                ee_pos=r_state.ee_pos,
                ee_yaw=r_state.ee_yaw,
                now_timestamp=now,
                dt=actual_dt,
                has_perception_packet=True,
                robot_fault=r_state.is_fault,
                robot_fault_reason=r_state.fault_reason,
            )

            need_fresh = out["state"] == TaskState.APPROACH
            safety_res = self.robot.send_velocity_command(
                v_cmd=out["v_cmd"],
                yaw_rate_cmd=out["yaw_rate"],
                gripper_closed=out["gripper_closed"],
                dt=actual_dt,
                target_yaw=out["target_yaw"],
                last_perception_timestamp=pkt.frame_timestamp,
                require_fresh_perception=need_fresh,
            )
            t_actuated = time.monotonic()

            telemetry.control_timestamps.append(t_actuated - t_start)
            if len(telemetry.control_timestamps) > 1:
                telemetry.control_dt_s.append(actual_dt)
            telemetry.e2e_latency_ms.append((t_actuated - pkt.frame_timestamp) * 1000.0)
            telemetry.states.append(out["state"].value)
            telemetry.ee_positions.append(r_state.ee_pos.tolist())
            telemetry.v_cmds.append(safety_res.v_safe.tolist())

            if safety_res.is_fault:
                self.fsm._enter_fault(safety_res.fault_reason, t_actuated)
                break
            if out["done"] or out["fault"]:
                break

            elapsed = time.monotonic() - t_loop_begin
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

        self.robot.stop()
        telemetry.final_state = self.fsm.state.value
        telemetry.fault_reason = self.fsm.fault_reason
        telemetry.total_time_s = time.monotonic() - t_start
        telemetry.total_retries = self.fsm.total_retries
        return telemetry

    def _run_async(self, max_duration_s: float) -> LoopTelemetry:
        self.buffer.clear()
        self.fsm.reset()
        telemetry = LoopTelemetry(loop_mode="async")
        perc_lock = threading.Lock()
        perc_infer_ms: List[float] = []
        perc_intervals_s: List[float] = []
        perc_error: List[BaseException] = []

        # Seed initial robot pose before starting perception thread
        init_state = self.robot.get_state()
        self.buffer.record_robot_pose(
            init_state.timestamp,
            init_state.ee_pos,
            init_state.ee_yaw,
            init_state.T_BE,
            init_state.q,
            init_state.gripper_closed,
        )

        def _perception_worker() -> None:
            perc_period = 1.0 / self.perception_hz
            last_ready: Optional[float] = None
            while not self.buffer.should_stop():
                t0 = time.monotonic()
                try:
                    pkt = self._run_one_perception_cycle()
                    with perc_lock:
                        perc_infer_ms.append(pkt.inference_latency_ms)
                        if last_ready is not None:
                            perc_intervals_s.append(pkt.ready_timestamp - last_ready)
                        last_ready = pkt.ready_timestamp
                except BaseException as exc:  # pragma: no cover - defensive thread guard
                    perc_error.append(exc)
                    self.buffer.request_stop(f"perception_exception: {exc}")
                    return

                elapsed = time.monotonic() - t0
                if elapsed < perc_period:
                    time.sleep(perc_period - elapsed)

        perc_thread = threading.Thread(target=_perception_worker, name="pbvs_perception", daemon=True)
        perc_thread.start()

        target_dt = 1.0 / self.control_hz
        t_start = time.monotonic()
        t_prev = t_start

        try:
            while (time.monotonic() - t_start) < max_duration_s and not self.buffer.should_stop():
                t_loop_begin = time.monotonic()
                r_state = self.robot.get_state()
                self.buffer.record_robot_pose(
                    r_state.timestamp,
                    r_state.ee_pos,
                    r_state.ee_yaw,
                    r_state.T_BE,
                    r_state.q,
                    r_state.gripper_closed,
                )

                pkt = self.buffer.read_latest_perception()
                now = time.monotonic()
                actual_dt = max(1e-4, now - t_prev)
                t_prev = now

                if pkt is None:
                    # Wait briefly until first perception packet arrives
                    time.sleep(min(target_dt, 0.005))
                    continue

                out = self.fsm.step_with_detections(
                    detections=pkt.detections,
                    frame_timestamp=pkt.frame_timestamp,
                    ee_pos=r_state.ee_pos,
                    ee_yaw=r_state.ee_yaw,
                    now_timestamp=now,
                    dt=actual_dt,
                    has_perception_packet=True,
                    robot_fault=r_state.is_fault,
                    robot_fault_reason=r_state.fault_reason,
                )

                need_fresh = out["state"] == TaskState.APPROACH
                safety_res = self.robot.send_velocity_command(
                    v_cmd=out["v_cmd"],
                    yaw_rate_cmd=out["yaw_rate"],
                    gripper_closed=out["gripper_closed"],
                    dt=actual_dt,
                    target_yaw=out["target_yaw"],
                    last_perception_timestamp=pkt.frame_timestamp,
                    require_fresh_perception=need_fresh,
                )
                t_actuated = time.monotonic()

                telemetry.control_timestamps.append(t_actuated - t_start)
                if len(telemetry.control_timestamps) > 1:
                    telemetry.control_dt_s.append(actual_dt)
                telemetry.e2e_latency_ms.append((t_actuated - pkt.frame_timestamp) * 1000.0)
                telemetry.states.append(out["state"].value)
                telemetry.ee_positions.append(r_state.ee_pos.tolist())
                telemetry.v_cmds.append(safety_res.v_safe.tolist())

                if safety_res.is_fault:
                    self.fsm._enter_fault(safety_res.fault_reason, t_actuated)
                    break
                if out["done"] or out["fault"]:
                    break

                elapsed = time.monotonic() - t_loop_begin
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
        finally:
            self.buffer.request_stop()
            perc_thread.join(timeout=2.0)
            self.robot.stop()

        if perc_error:
            raise perc_error[0]

        with perc_lock:
            telemetry.perception_inference_ms = list(perc_infer_ms)
            telemetry.perception_intervals_s = list(perc_intervals_s)

        if self.buffer.fault_reason and self.fsm.state != TaskState.FAULT:
            self.fsm._enter_fault(self.buffer.fault_reason, time.monotonic())

        telemetry.final_state = self.fsm.state.value
        telemetry.fault_reason = self.fsm.fault_reason
        telemetry.total_time_s = time.monotonic() - t_start
        telemetry.total_retries = self.fsm.total_retries
        return telemetry
