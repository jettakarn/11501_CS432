"""
Hardware and Simulator Adapter Abstractions (`mock`, `isaaclab`, `real`).

Ensures all three backends share the exact same upper-layer perception,
estimation, FSM, and PBVS control code (pbvs.md Sec. 3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np

from safety_guard import SafetyCheckResult


@dataclass(frozen=True)
class CameraFrame:
    """Timestamped aligned RGB-D observation from any camera backend."""

    rgb: np.ndarray        # (H, W, 3) uint8 RGB
    depth: np.ndarray      # (H, W) float32 axial depth in meters
    K: np.ndarray          # (3, 3) float64 camera intrinsic matrix
    timestamp: float       # Monotonic capture timestamp (seconds)


@dataclass(frozen=True)
class RobotState:
    """Timestamped 7-DoF manipulator state in Robot Base frame (B)."""

    ee_pos: np.ndarray     # (3,) TCP position [x, y, z] in Base frame (m)
    ee_yaw: float          # TCP horizontal yaw angle in Base frame (rad)
    T_BE: np.ndarray       # (4, 4) homogeneous pose of TCP in Base frame
    q: np.ndarray          # (7,) joint positions (rad)
    gripper_closed: bool   # Parallel-jaw gripper state
    timestamp: float       # Monotonic state timestamp (seconds)
    is_fault: bool = False
    fault_reason: str = ""


class CameraAdapter(ABC):
    """Abstract interface for RGB-D camera sensors."""

    @property
    @abstractmethod
    def mount_mode(self) -> str:
        """Return 'eye_to_hand' or 'eye_in_hand'."""

    @abstractmethod
    def get_frame(self) -> CameraFrame:
        """Capture and return the latest aligned RGB-D frame with timestamp."""

    @abstractmethod
    def get_extrinsics_T_BC(self, T_BE_aligned: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return 4x4 camera-to-base extrinsic matrix T_BC.
        When `mount_mode == 'eye_in_hand'`, computes T_BC = T_BE(t) @ T_EC using
        the image-timestamp-aligned T_BE(t) (pbvs.md Sec. 4.1).
        """

    def close(self) -> None:
        """Release camera resources."""


class RobotAdapter(ABC):
    """Abstract interface for 7-DoF Franka Emika Panda arm + parallel gripper."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Read current end-effector and joint state with monotonic timestamp."""

    @abstractmethod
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
        """
        Validate command through `SafetyGuard` + IK joint-limit check and send
        to the underlying arm controller.
        """

    @abstractmethod
    def stop(self) -> None:
        """Immediately command zero velocity to halt arm motion."""

    @abstractmethod
    def reset(self) -> RobotState:
        """Reset arm to home pose (when supported by backend)."""

    def close(self) -> None:
        """Stop motion and release robot resources."""
