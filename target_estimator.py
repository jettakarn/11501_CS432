"""
Target State Estimator for Static Multi-Color Cubes (and Optional CV-KF Extension).

Implements pbvs.md Sec. 4.3 (Custom project design; see docs/paper_mapping.md Sec. 3):
  - Static targets (`mode="static_filter"`, default):
      * Outlier rejection + multi-frame median / low-pass filtering on `p_B`
        and 4-fold circular filtering on 90-degree periodic `yaw`
      * During occlusion (e.g., gripper descending over cube in DESCEND), FREEZES
        the last valid estimate without any velocity extrapolation (`v_hat = 0`)
      * Declares target lost (`lost_target=True`) if occlusion duration exceeds
        `max_occlusion_time_s` OR if the estimate prior to occlusion was unstable,
        allowing the FSM to stop immediately and return to `SCAN`
  - Optional constant-velocity Kalman filter (`mode="cv_kf"`, default disabled):
      * Strictly reserved for moving-object extension experiments.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence
import numpy as np

import config
from kinematics import wrap_to_90deg
from vision_pipeline import Detection


@dataclass
class TargetEstimate:
    """Filtered target state returned to `PickPlaceFSM` and `PBVSController`."""

    color: str
    p_B: np.ndarray            # (3,) filtered 3D cube center in Base frame (m)
    yaw: float                 # Filtered yaw in [-pi/4, pi/4) (rad)
    v_hat: np.ndarray          # (3,) estimated velocity (always 0 in static_filter mode)
    is_stable: bool            # True once enough consistent inlier frames are observed
    is_occluded: bool          # True when target was absent in latest frame (frozen)
    occlusion_time_s: float    # Elapsed time since last valid visual match (s)
    lost_target: bool          # True when occlusion exceeds limit or pre-occlusion unstable
    lost_reason: str           # Diagnostic reason when `lost_target` is True
    num_observations: int      # Total accepted inlier frames for current locked target
    last_seen_timestamp: float


# Minimum visible fraction of the unoccluded mask for a position update. Hiding a fraction f of a
# 50 mm cube face shifts its centroid by up to f * 25 mm, so 0.85 bounds the bias to ~4 mm.
MIN_VISIBLE_AREA_RATIO = 0.85


class TargetEstimator:
    """Multi-frame target estimator with outlier rejection and occlusion freeze."""

    def __init__(
        self,
        mode: Optional[str] = None,
        filter_type: Optional[str] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        ecfg = self.cfg["estimator"]

        self.mode: str = str(mode if mode is not None else ecfg["mode"]).lower()
        if self.mode not in ("static_filter", "cv_kf"):
            raise ValueError(f"Unsupported estimator mode '{self.mode}'.")

        self.filter_type: str = str(
            filter_type if filter_type is not None else ecfg["filter_type"]
        ).lower()
        if self.filter_type not in ("median", "lowpass", "median_lowpass"):
            raise ValueError(f"Unsupported filter_type '{self.filter_type}'.")

        self.window_size: int = max(1, int(ecfg["window_size"]))
        self.lowpass_alpha: float = float(ecfg["lowpass_alpha"])
        self.outlier_gate_m: float = float(ecfg["outlier_gate_m"])
        self.stability_std_max_m: float = float(ecfg["stability_std_max_m"])
        self.min_observations: int = max(1, int(ecfg["min_observations"]))
        self.max_occlusion_time_s: float = float(ecfg["max_occlusion_time_s"])
        self.association_radius_m: float = float(ecfg["association_radius_m"])

        self._active_color: Optional[str] = None
        self._pos_window: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self._yaw_window: Deque[float] = deque(maxlen=self.window_size)
        self._area_window: Deque[float] = deque(maxlen=self.window_size)
        self._p_est: Optional[np.ndarray] = None
        self._yaw_est: float = 0.0
        self._v_est: np.ndarray = np.zeros(3, dtype=np.float64)
        self._num_obs: int = 0
        self._consecutive_outliers: int = 0
        self._last_seen_ts: Optional[float] = None
        self._last_processed_frame_ts: Optional[float] = None
        self._was_stable_before_occlusion: bool = False
        self._is_occluded: bool = False

        # Optional 6-state CV Kalman Filter state [x, y, z, vx, vy, vz]
        self._kf_x: Optional[np.ndarray] = None
        self._kf_P: Optional[np.ndarray] = None
        self._kf_last_ts: Optional[float] = None

    def reset(self) -> None:
        """Clear locked target and all filter buffers."""
        self._active_color = None
        self._pos_window.clear()
        self._yaw_window.clear()
        self._area_window.clear()
        self._peak_area = 0.0
        self._p_est = None
        self._yaw_est = 0.0
        self._v_est = np.zeros(3, dtype=np.float64)
        self._num_obs = 0
        self._consecutive_outliers = 0
        self._last_seen_ts = None
        self._last_processed_frame_ts = None
        self._was_stable_before_occlusion = False
        self._is_occluded = False
        self._kf_x = None
        self._kf_P = None
        self._kf_last_ts = None

    def lock_target(self, detection: Detection) -> TargetEstimate:
        """Initialize tracking on a specific detected cube instance."""
        self.reset()
        self._active_color = detection.color
        p0 = np.asarray(detection.p_B, dtype=np.float64).copy()
        yaw0 = wrap_to_90deg(detection.yaw)
        ts = float(detection.timestamp)

        self._pos_window.append(p0)
        self._yaw_window.append(yaw0)
        if detection.area > 0.0:
            self._area_window.append(float(detection.area))
            self._peak_area = float(detection.area)
        self._p_est = p0.copy()
        self._yaw_est = yaw0
        self._num_obs = 1
        self._last_seen_ts = ts
        self._last_processed_frame_ts = ts
        self._was_stable_before_occlusion = self.min_observations <= 1

        if self.mode == "cv_kf":
            self._kf_x = np.concatenate([p0, np.zeros(3, dtype=np.float64)])
            self._kf_P = np.diag([1e-4, 1e-4, 1e-4, 1e-2, 1e-2, 1e-2])
            self._kf_last_ts = ts

        return self._build_estimate(now_timestamp=ts, lost_target=False, lost_reason="")

    @staticmethod
    def _circular_mean_90deg(yaws: Sequence[float]) -> float:
        if not yaws:
            return 0.0
        angles4 = 4.0 * np.asarray(yaws, dtype=np.float64)
        c_mean = float(np.mean(np.cos(angles4)))
        s_mean = float(np.mean(np.sin(angles4)))
        if abs(c_mean) < 1e-9 and abs(s_mean) < 1e-9:
            return wrap_to_90deg(float(yaws[-1]))
        return wrap_to_90deg(0.25 * float(np.arctan2(s_mean, c_mean)))

    def _compute_stability(self) -> bool:
        if self._num_obs < self.min_observations or len(self._pos_window) == 0:
            return False
        if len(self._pos_window) == 1:
            return self.min_observations <= 1
        arr = np.stack(list(self._pos_window), axis=0)
        mean_pos = np.mean(arr, axis=0)
        radial_std = float(np.sqrt(np.mean(np.sum((arr - mean_pos[None, :]) ** 2, axis=1))))
        return radial_std <= self.stability_std_max_m

    def _associate_detection(self, detections: Sequence[Detection]) -> Optional[Detection]:
        """Match locked target among potentially multiple same-color detections."""
        if self._active_color is None or self._p_est is None:
            return None
        same_color = [d for d in detections if d.color == self._active_color]
        if not same_color:
            return None

        best_det: Optional[Detection] = None
        best_dist = float("inf")
        for d in same_color:
            dist = float(np.linalg.norm(np.asarray(d.p_B, dtype=np.float64) - self._p_est))
            if dist < best_dist:
                best_dist = dist
                best_det = d

        if best_det is not None and best_dist <= self.association_radius_m:
            return best_det
        return None

    def _step_cv_kf_predict(self, now_ts: float) -> None:
        if self._kf_x is None or self._kf_P is None or self._kf_last_ts is None:
            return
        dt = max(0.0, float(now_ts) - self._kf_last_ts)
        if dt <= 1e-6:
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        q_pos = 1e-5 * dt
        q_vel = 5e-3 * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel])
        self._kf_x = F @ self._kf_x
        self._kf_P = F @ self._kf_P @ F.T + Q
        self._kf_last_ts = float(now_ts)
        self._p_est = self._kf_x[:3].copy()
        self._v_est = self._kf_x[3:].copy()

    def _step_cv_kf_update(self, z_pos: np.ndarray, obs_ts: float) -> None:
        self._step_cv_kf_predict(obs_ts)
        assert self._kf_x is not None and self._kf_P is not None
        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.eye(3, dtype=np.float64) * (0.003 ** 2)
        y = z_pos - H @ self._kf_x
        S = H @ self._kf_P @ H.T + R
        K = self._kf_P @ H.T @ np.linalg.inv(S)
        self._kf_x = self._kf_x + K @ y
        self._kf_P = (np.eye(6, dtype=np.float64) - K @ H) @ self._kf_P
        self._p_est = self._kf_x[:3].copy()
        self._v_est = self._kf_x[3:].copy()

    def update(
        self,
        detections: Sequence[Detection],
        frame_timestamp: float,
        now_timestamp: Optional[float] = None,
    ) -> TargetEstimate:
        """
        Update locked target estimate given latest perception packet and control timestamp.
        """
        if self._active_color is None or self._p_est is None:
            raise RuntimeError("TargetEstimator.update() called without an active locked target.")

        now_ts = float(frame_timestamp if now_timestamp is None else now_timestamp)
        frame_ts = float(frame_timestamp)
        is_new_frame = (
            self._last_processed_frame_ts is None
            or frame_ts > self._last_processed_frame_ts + 1e-9
        )

        matched = self._associate_detection(detections)

        if matched is not None:
            p_obs = np.asarray(matched.p_B, dtype=np.float64).copy()
            yaw_obs = wrap_to_90deg(matched.yaw)

            # Detect partial visual occlusion against the largest mask seen since lock. A sliding
            # median would follow a gradual cover-up and let the centroid drift off the cube.
            partial_occlusion = False
            if matched.area > 0.0 and len(self._area_window) >= 2:
                if self._peak_area > 1.0 and matched.area < MIN_VISIBLE_AREA_RATIO * self._peak_area:
                    partial_occlusion = True

            if partial_occlusion:
                matched = None
            elif is_new_frame:
                self._last_processed_frame_ts = frame_ts
                # Outlier rejection against current window median
                window_med = (
                    np.median(np.stack(list(self._pos_window), axis=0), axis=0)
                    if len(self._pos_window) > 0
                    else self._p_est
                )
                deviation = float(np.linalg.norm(p_obs - window_med))
                is_outlier = (
                    len(self._pos_window) >= 2
                    and deviation > self.outlier_gate_m
                    and self._consecutive_outliers < 3
                )

                if is_outlier:
                    self._consecutive_outliers += 1
                else:
                    self._consecutive_outliers = 0
                    self._pos_window.append(p_obs)
                    self._yaw_window.append(yaw_obs)
                    if matched.area > 0.0:
                        self._area_window.append(float(matched.area))
                        self._peak_area = max(self._peak_area, float(matched.area))
                    self._num_obs += 1
                    self._last_seen_ts = frame_ts
                    self._is_occluded = False

                    if self.mode == "cv_kf":
                        self._step_cv_kf_update(p_obs, frame_ts)
                    else:
                        med_pos = np.median(
                            np.stack(list(self._pos_window), axis=0), axis=0
                        )
                        if self.filter_type == "median":
                            self._p_est = med_pos
                        elif self.filter_type == "lowpass":
                            a = self.lowpass_alpha
                            self._p_est = a * p_obs + (1.0 - a) * self._p_est
                        else:  # "median_lowpass"
                            a = self.lowpass_alpha
                            self._p_est = a * med_pos + (1.0 - a) * self._p_est
                        self._v_est = np.zeros(3, dtype=np.float64)

                    yaw_med = self._circular_mean_90deg(list(self._yaw_window))
                    yaw_diff = wrap_to_90deg(yaw_med - self._yaw_est)
                    self._yaw_est = wrap_to_90deg(self._yaw_est + self.lowpass_alpha * yaw_diff)
                    self._was_stable_before_occlusion = self._compute_stability()
            else:
                # Same perception packet sampled at higher control frequency
                if not self._is_occluded and self.mode == "cv_kf":
                    self._step_cv_kf_predict(now_ts)

            if not self._is_occluded:
                return self._build_estimate(now_timestamp=now_ts, lost_target=False, lost_reason="")

        # Target NOT visible in latest perception frame -> Occlusion handling!
        self._last_processed_frame_ts = frame_ts
        if not self._is_occluded:
            self._was_stable_before_occlusion = self._compute_stability()
            self._is_occluded = True

        if self.mode == "cv_kf":
            self._step_cv_kf_predict(now_ts)
        else:
            # Static cube specification (pbvs.md Sec. 4.3):
            # Freeze the last valid estimate, strictly NO velocity extrapolation!
            self._v_est = np.zeros(3, dtype=np.float64)

        occ_time = (
            max(0.0, now_ts - self._last_seen_ts) if self._last_seen_ts is not None else 0.0
        )
        if not self._was_stable_before_occlusion:
            return self._build_estimate(
                now_timestamp=now_ts,
                lost_target=True,
                lost_reason="unstable_estimate_before_occlusion",
            )
        if occ_time > self.max_occlusion_time_s:
            return self._build_estimate(
                now_timestamp=now_ts,
                lost_target=True,
                lost_reason=(
                    f"max_occlusion_time_exceeded ({occ_time:.3f}s > "
                    f"{self.max_occlusion_time_s:.3f}s)"
                ),
            )

        return self._build_estimate(now_timestamp=now_ts, lost_target=False, lost_reason="")

    def _build_estimate(
        self, now_timestamp: float, lost_target: bool, lost_reason: str
    ) -> TargetEstimate:
        assert self._active_color is not None and self._p_est is not None
        last_ts = self._last_seen_ts if self._last_seen_ts is not None else now_timestamp
        occ_time = max(0.0, float(now_timestamp) - last_ts) if self._is_occluded else 0.0
        stable = (
            self._was_stable_before_occlusion
            if self._is_occluded
            else self._compute_stability()
        )
        return TargetEstimate(
            color=self._active_color,
            p_B=self._p_est.copy(),
            yaw=float(self._yaw_est),
            v_hat=self._v_est.copy(),
            is_stable=bool(stable),
            is_occluded=bool(self._is_occluded),
            occlusion_time_s=float(occ_time),
            lost_target=bool(lost_target),
            lost_reason=str(lost_reason),
            num_observations=int(self._num_obs),
            last_seen_timestamp=float(last_ts),
        )
