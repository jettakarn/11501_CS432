"""
Thread-Safe Timestamped State Buffer for Asynchronous Dual-Loop Architecture.

Exchanges data between:
  - Perception Loop (15-30 Hz): RGB-D -> Detections -> Base frame -> Buffer
  - Control Loop (50-100 Hz):   Buffer -> TargetEstimator -> FSM -> PBVS -> IK -> Safety -> Arm

Also maintains a ring buffer of timestamped end-effector poses T_BE(t) so that
eye-in-hand camera extrinsics T_BC(t) = T_BE(t) @ T_EC can be aligned to the
exact image capture timestamp `t` (pbvs.md Sec. 3 & Sec. 4.1).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
from typing import Any, Deque, List, Optional
import numpy as np


@dataclass(frozen=True)
class PerceptionPacket:
    """Immutable timestamped perception output stored in the shared buffer."""

    detections: List[Any]
    frame_timestamp: float
    ready_timestamp: float
    inference_latency_ms: float
    seq_id: int


@dataclass(frozen=True)
class RobotPoseRecord:
    """Timestamped robot state snapshot for eye-in-hand T_BE(t) alignment."""

    timestamp: float
    ee_pos: np.ndarray
    ee_yaw: float
    T_BE: np.ndarray
    q: np.ndarray
    gripper_closed: bool


class ThreadSafeStateBuffer:
    """Thread-safe shared state buffer between asynchronous perception and control loops."""

    def __init__(self, pose_history_len: int = 256) -> None:
        self._lock = threading.Lock()
        self._latest_perception: Optional[PerceptionPacket] = None
        self._seq_counter: int = 0
        self._pose_history: Deque[RobotPoseRecord] = deque(maxlen=pose_history_len)
        self._stop_event = threading.Event()
        self._fault_reason: Optional[str] = None

    def publish_perception(
        self,
        detections: List[Any],
        frame_timestamp: float,
        ready_timestamp: float,
        inference_latency_ms: float,
    ) -> PerceptionPacket:
        """Publish a new list of `Detection` results from the perception loop."""
        with self._lock:
            self._seq_counter += 1
            pkt = PerceptionPacket(
                detections=list(detections),
                frame_timestamp=float(frame_timestamp),
                ready_timestamp=float(ready_timestamp),
                inference_latency_ms=float(inference_latency_ms),
                seq_id=self._seq_counter,
            )
            self._latest_perception = pkt
            return pkt

    def read_latest_perception(self) -> Optional[PerceptionPacket]:
        """Non-blocking read of the most recent perception packet."""
        with self._lock:
            return self._latest_perception

    def record_robot_pose(
        self,
        timestamp: float,
        ee_pos: np.ndarray,
        ee_yaw: float,
        T_BE: np.ndarray,
        q: np.ndarray,
        gripper_closed: bool,
    ) -> None:
        """Push a timestamped robot state into the history ring buffer."""
        rec = RobotPoseRecord(
            timestamp=float(timestamp),
            ee_pos=np.asarray(ee_pos, dtype=np.float64).copy(),
            ee_yaw=float(ee_yaw),
            T_BE=np.asarray(T_BE, dtype=np.float64).copy(),
            q=np.asarray(q, dtype=np.float64).copy(),
            gripper_closed=bool(gripper_closed),
        )
        with self._lock:
            self._pose_history.append(rec)

    def lookup_T_BE_at(self, query_timestamp: float) -> Optional[np.ndarray]:
        """
        Retrieve T_BE(t) aligned to `query_timestamp` (for eye-in-hand T_BC = T_BE(t) @ T_EC).
        Performs linear translation interpolation and nearest/orthonormalized rotation
        between bracketing samples when available.
        """
        with self._lock:
            if not self._pose_history:
                return None
            records = list(self._pose_history)

        ts = float(query_timestamp)
        if ts <= records[0].timestamp or len(records) == 1:
            return records[0].T_BE.copy()
        if ts >= records[-1].timestamp:
            return records[-1].T_BE.copy()

        # Binary/linear scan from recent end (buffer is small and sorted by timestamp)
        for idx in range(len(records) - 1, 0, -1):
            r0 = records[idx - 1]
            r1 = records[idx]
            if r0.timestamp <= ts <= r1.timestamp:
                span = r1.timestamp - r0.timestamp
                if span <= 1e-9:
                    return r1.T_BE.copy()
                alpha = (ts - r0.timestamp) / span
                T_interp = np.eye(4, dtype=np.float64)
                T_interp[:3, 3] = (1.0 - alpha) * r0.T_BE[:3, 3] + alpha * r1.T_BE[:3, 3]
                # Orthonormalize blended rotation via SVD projection onto SO(3)
                R_blend = (1.0 - alpha) * r0.T_BE[:3, :3] + alpha * r1.T_BE[:3, :3]
                u, _, vt = np.linalg.svd(R_blend)
                R_orth = u @ vt
                if np.linalg.det(R_orth) < 0.0:
                    u[:, -1] *= -1.0
                    R_orth = u @ vt
                T_interp[:3, :3] = R_orth
                return T_interp

        return records[-1].T_BE.copy()

    def request_stop(self, fault_reason: Optional[str] = None) -> None:
        """Signal both loops to stop (optionally recording a fault reason)."""
        with self._lock:
            if fault_reason is not None and self._fault_reason is None:
                self._fault_reason = fault_reason
        self._stop_event.set()

    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    @property
    def fault_reason(self) -> Optional[str]:
        with self._lock:
            return self._fault_reason

    def clear(self) -> None:
        with self._lock:
            self._latest_perception = None
            self._seq_counter = 0
            self._pose_history.clear()
            self._fault_reason = None
        self._stop_event.clear()
