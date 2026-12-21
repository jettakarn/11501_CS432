"""
RGB-D Vision Pipeline for Multi-Cube 3D Localization & Yaw Estimation (v2).

Implements pbvs.md Sec. 4.1:
  - Input:  (rgb, depth, K, T_BC, timestamp)
  - Output: list[Detection] with fields (color, p_B, yaw, confidence, timestamp)
  - Supports eye-to-hand fixed T_BC and eye-in-hand T_BC(t) = T_BE(t) @ T_EC
  - Modes:
      * "hsv" (baseline): dual-range red + green/blue HSV thresholding & 5x5 open/close
      * "yolo" (proposed default): YOLO11n-seg / YOLOv8n-seg instance segmentation
      * "foundationpose" (optional): 6D pose wrapper with cube rotational symmetry handling
        (NOTE: per pbvs.md Sec. 2 #1, never claim FoundationPose is adopted unless enabled)
  - 3D Localization:
      1. Isolate top-surface mask & compute pixel centroid (u, v)
      2. Sample neighborhood valid depth median
      3. Back-project and transform to Base frame -> top-surface point p_{B,top}
      4. Subtract L/2 along Base Z_B axis -> center point p_B
         (avoids camera-optical-axis depth offset error under tilted cameras)
  - Yaw:
      Minimum area bounding rectangle of top-surface mask transformed to Base frame,
      wrapped with 90-degree (pi/2) periodicity into [-pi/4, pi/4).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

import config
from kinematics import wrap_to_90deg


YOLO_CLASS_TO_COLOR: Dict[str, str] = {
    "red_cube": "red",
    "green_cube": "green",
    "blue_cube": "blue",
    "red": "red",
    "green": "green",
    "blue": "blue",
}


@dataclass
class Detection:
    """Single detected cube instance in Robot Base frame (pbvs.md Sec. 4.1)."""

    color: str
    p_B: np.ndarray        # (3,) estimated cube center [x, y, z] in Base frame (m)
    yaw: float             # Cube orientation in Base XY wrapped to [-pi/4, pi/4) (rad)
    confidence: float      # Detection score in [0, 1]
    timestamp: float       # Frame capture timestamp (s)
    uv: Tuple[float, float] = (0.0, 0.0)
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    p_B_top: Optional[np.ndarray] = None
    depth_median: float = 0.0
    area: float = 0.0


def compute_eye_in_hand_extrinsics(T_BE_aligned: np.ndarray, T_EC: np.ndarray) -> np.ndarray:
    """
    Compute camera-to-base transform T_BC(t) = T_BE(t) @ T_EC for eye-in-hand setups,
    where T_BE(t) is aligned to the image timestamp `t` (pbvs.md Sec. 4.1).
    """
    return np.asarray(T_BE_aligned, dtype=np.float64) @ np.asarray(T_EC, dtype=np.float64)


def canonicalize_cube_pose_symmetry(
    T_BO: np.ndarray,
    cube_half_size: float = config.CUBE_HALF_SIZE,
) -> Tuple[np.ndarray, float]:
    """
    Resolve 24-fold discrete rotational symmetry (S_4) of a uniform-color cube for
    6D pose estimators such as FoundationPose (pbvs.md Sec. 4.1).

    Selects the cube principal axis most aligned with Base +Z_B as the top normal,
    projects one of the orthogonal horizontal face axes onto Base XY, and wraps yaw
    modulo 90 degrees into [-pi/4, pi/4).
    """
    T = np.asarray(T_BO, dtype=np.float64)
    p_center = T[:3, 3].copy()
    R = T[:3, :3]

    # Signed principal axes of the cube in Base frame
    best_z_dot = -1.0
    horiz_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for col in range(3):
        axis = R[:, col]
        for sign in (1.0, -1.0):
            signed_axis = sign * axis
            z_dot = float(signed_axis[2])
            if z_dot > best_z_dot:
                best_z_dot = z_dot
                other_col = (col + 1) % 3
                horiz_axis = R[:, other_col].copy()

    raw_yaw = float(np.arctan2(horiz_axis[1], horiz_axis[0]))
    canonical_yaw = wrap_to_90deg(raw_yaw)
    _ = cube_half_size  # Center of symmetric cube is invariant under S_4 rotations
    return p_center, canonical_yaw


def compute_hsv_masks(
    rgb_img: np.ndarray,
    hsv_ranges: Optional[Dict[str, Any]] = None,
    morph_kernel_size: int = config.MORPH_KERNEL_SIZE,
) -> Dict[str, np.ndarray]:
    """
    Convert an RGB image (H, W, 3) into cleaned binary HSV masks for each cube color
    using dual-interval red Hue wrapping and 5x5 elliptical open/close filtering.
    """
    if rgb_img.ndim != 3 or rgb_img.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {rgb_img.shape}.")

    ranges = hsv_ranges if hsv_ranges is not None else config.HSV_RANGES
    hsv_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    ksize = int(morph_kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    masks: Dict[str, np.ndarray] = {}
    for color, pairs in ranges.items():
        combined_mask = np.zeros(rgb_img.shape[:2], dtype=np.uint8)
        for lower, upper in pairs:
            lower_arr = np.asarray(lower, dtype=np.uint8)
            upper_arr = np.asarray(upper, dtype=np.uint8)
            combined_mask = cv2.bitwise_or(
                combined_mask, cv2.inRange(hsv_img, lower_arr, upper_arr)
            )
        cleaned = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        masks[color] = cleaned

    return masks


def backproject_pixel_to_camera(u: float, v: float, depth_z: float, K: np.ndarray) -> np.ndarray:
    """Back-project pixel (u, v) with axial depth Z to Camera Optical Frame."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_c = (float(u) - cx) * float(depth_z) / fx
    y_c = (float(v) - cy) * float(depth_z) / fy
    return np.array([x_c, y_c, float(depth_z)], dtype=np.float64)


def transform_camera_to_base(p_cam: np.ndarray, T_BC: np.ndarray) -> np.ndarray:
    """Transform 3D point from Camera Optical Frame (C) to Robot Base Frame (B)."""
    return T_BC[:3, :3] @ np.asarray(p_cam, dtype=np.float64) + T_BC[:3, 3]


def _extract_top_surface_mask(
    instance_mask: np.ndarray,
    depth_img: np.ndarray,
    K: np.ndarray,
    T_BC: np.ndarray,
    z_band_m: float = config.TOP_SURFACE_Z_BAND,
) -> np.ndarray:
    """
    Isolate the cube's top horizontal surface from visible side faces using Base-frame Z_B.

    Under tilted or off-axis cameras, a 2D color/instance mask covers both the top face
    (z_B ~ z_top) and side faces (z_B in [z_top - L, z_top]). Filtering pixels near the
    upper Z_B plateau extracts the true top surface so centroid (u, v) and minAreaRect yaw
    are unbiased by side faces.
    """
    ys, xs = np.nonzero(instance_mask > 0)
    if ys.size < 20:
        return instance_mask

    depths = depth_img[ys, xs].astype(np.float64)
    valid = np.isfinite(depths) & (depths > 0.05)
    if np.count_nonzero(valid) < 20:
        return instance_mask

    ys_v = ys[valid]
    xs_v = xs[valid]
    z_v = depths[valid]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_c = (xs_v.astype(np.float64) - cx) * z_v / fx
    y_c = (ys_v.astype(np.float64) - cy) * z_v / fy

    r20, r21, r22 = float(T_BC[2, 0]), float(T_BC[2, 1]), float(T_BC[2, 2])
    t2 = float(T_BC[2, 3])
    z_b = r20 * x_c + r21 * y_c + r22 * z_v + t2

    # 88th percentile robustly estimates top horizontal face height while ignoring depth spikes
    z_top_est = float(np.percentile(z_b, 88.0))
    on_top = (z_b >= z_top_est - float(z_band_m)) & (z_b <= z_top_est + float(z_band_m))
    if np.count_nonzero(on_top) < 16:
        return instance_mask

    top_mask = np.zeros_like(instance_mask, dtype=np.uint8)
    top_mask[ys_v[on_top], xs_v[on_top]] = 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(top_mask, cv2.MORPH_CLOSE, k3)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k3)
    if np.count_nonzero(cleaned) >= 12:
        return cleaned
    return top_mask


def _estimate_yaw_from_top_mask(
    top_mask: np.ndarray,
    z_top_base: float,
    K: np.ndarray,
    T_BC: np.ndarray,
) -> float:
    """
    Estimate 90-degree periodic cube yaw in Base frame from the top-surface mask's
    minimum area bounding rectangle (pbvs.md Sec. 4.1).

    Intersects top-surface contour pixel rays with the horizontal plane z_B = z_top_base
    so perspective foreshortening under tilted cameras is removed prior to minAreaRect.
    """
    contours, _ = cv2.findContours(top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0

    cnt = max(contours, key=cv2.contourArea)
    if cnt.shape[0] < 4:
        return 0.0

    pts_uv = cnt.reshape(-1, 2).astype(np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    # Ray in Camera frame: d_C = [(u - cx)/fx, (v - cy)/fy, 1]^T
    dirs_c = np.column_stack(
        [(pts_uv[:, 0] - cx) / fx, (pts_uv[:, 1] - cy) / fy, np.ones(len(pts_uv))]
    )
    # Ray in Base frame: p_B(s) = t_BC + s * (R_BC @ d_C); intersect with z_B = z_top_base
    dirs_b = (T_BC[:3, :3] @ dirs_c.T).T
    t_bc = T_BC[:3, 3]
    denom = dirs_b[:, 2]
    valid = np.abs(denom) > 1e-6
    if np.count_nonzero(valid) < 4:
        return 0.0

    s = (float(z_top_base) - float(t_bc[2])) / denom[valid]
    pts_xy_base = (t_bc[:2][None, :] + s[:, None] * dirs_b[valid, :2]).astype(np.float32)

    rect = cv2.minAreaRect(pts_xy_base)
    box_pts = cv2.boxPoints(rect)
    edge = box_pts[1] - box_pts[0]
    if float(np.linalg.norm(edge)) < 1e-7:
        return 0.0
    yaw_raw = float(np.arctan2(float(edge[1]), float(edge[0])))
    return wrap_to_90deg(yaw_raw)


def _localize_from_instance_mask(
    color: str,
    inst_mask: np.ndarray,
    confidence: float,
    depth_img: np.ndarray,
    K: np.ndarray,
    T_BC: np.ndarray,
    timestamp: float,
    cube_size_m: float = config.CUBE_SIZE,
    patch_radius: int = config.DEPTH_PATCH_RADIUS,
    top_z_band_m: float = config.TOP_SURFACE_Z_BAND,
) -> Optional[Detection]:
    """
    Convert a single cube binary mask + depth map into a 3D Base-frame `Detection`
    strictly following the 4-step geometric procedure in pbvs.md Sec. 4.1.
    """
    h_img, w_img = depth_img.shape[:2]
    top_mask = _extract_top_surface_mask(inst_mask, depth_img, K, T_BC, z_band_m=top_z_band_m)

    # 1. Top-surface mask centroid (u, v)
    moments = cv2.moments(top_mask, binaryImage=True)
    if moments["m00"] <= 1e-6:
        return None
    u = float(moments["m10"] / moments["m00"])
    v = float(moments["m01"] / moments["m00"])

    # 2. Neighborhood valid depth median around (u, v)
    u_idx = int(np.clip(round(u), 0, w_img - 1))
    v_idx = int(np.clip(round(v), 0, h_img - 1))
    r = max(1, int(patch_radius))
    u0, u1 = max(0, u_idx - r), min(w_img, u_idx + r + 1)
    v0, v1 = max(0, v_idx - r), min(h_img, v_idx + r + 1)

    depth_patch = depth_img[v0:v1, u0:u1]
    mask_patch = top_mask[v0:v1, u0:u1] > 0
    valid_in_mask = depth_patch[mask_patch & np.isfinite(depth_patch) & (depth_patch > 0.02)]
    if valid_in_mask.size > 0:
        z_med = float(np.median(valid_in_mask))
    else:
        valid_any = depth_patch[np.isfinite(depth_patch) & (depth_patch > 0.02)]
        if valid_any.size == 0:
            return None
        z_med = float(np.median(valid_any))

    # 3. Back-project and transform to Base coordinates -> top-surface point
    p_cam_top = backproject_pixel_to_camera(u, v, z_med, K)
    p_base_top = transform_camera_to_base(p_cam_top, T_BC)

    # 4. Subtract L/2 along Base Z_B axis -> 3D cube center
    half_L = 0.5 * float(cube_size_m)
    p_base_center = p_base_top.copy()
    p_base_center[2] -= half_L

    # Yaw from top-surface mask minAreaRect in Base frame (90-degree periodic)
    yaw_base = _estimate_yaw_from_top_mask(top_mask, float(p_base_top[2]), K, T_BC)

    ys, xs = np.nonzero(inst_mask > 0)
    if ys.size > 0:
        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)
    else:
        bx, by, bw, bh = u_idx, v_idx, 1, 1

    return Detection(
        color=color,
        p_B=p_base_center,
        yaw=yaw_base,
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        timestamp=float(timestamp),
        uv=(u, v),
        bbox=(bx, by, bw, bh),
        p_B_top=p_base_top,
        depth_median=z_med,
        area=float(np.count_nonzero(inst_mask)),
    )


class VisionPipeline:
    """
    Configurable RGB-D perception module supporting `hsv`, `yolo`, and optional `foundationpose`.
    """

    def __init__(
        self,
        mode: Optional[str] = None,
        cfg: Optional[Dict[str, Any]] = None,
        yolo_model: Optional[Any] = None,
        foundationpose_estimator: Optional[Any] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        vcfg = self.cfg["vision"]
        scfg = self.cfg["scene"]

        self.mode: str = str(mode if mode is not None else vcfg["mode"]).lower()
        if self.mode not in ("hsv", "yolo", "foundationpose"):
            raise ValueError(f"Unsupported vision mode '{self.mode}'.")

        self.cube_size_m: float = float(scfg["cube_size_m"])
        self.color_order: Tuple[str, ...] = tuple(scfg["color_order"])
        self.morph_kernel_size: int = int(vcfg["morph_kernel_size"])
        self.min_contour_area: float = float(vcfg["min_contour_area"])
        self.depth_patch_radius: int = int(vcfg["depth_patch_radius"])
        self.top_surface_z_band_m: float = float(vcfg["top_surface_z_band_m"])
        self.hsv_ranges = {
            color: [
                (tuple(int(x) for x in pair[0]), tuple(int(x) for x in pair[1]))
                for pair in pairs
            ]
            for color, pairs in vcfg["hsv_ranges"].items()
        }

        self.yolo_weights_path: str = str(vcfg.get("yolo_weights_path", "models/yolo_cube_seg.pt"))
        self.yolo_conf_threshold: float = float(vcfg.get("yolo_conf_threshold", 0.50))
        self.yolo_imgsz: int = int(vcfg.get("yolo_imgsz", 640))
        self._yolo_model: Optional[Any] = yolo_model
        self._fp_estimator: Optional[Any] = foundationpose_estimator

    def _ensure_yolo_loaded(self) -> Any:
        if self._yolo_model is not None:
            return self._yolo_model

        weights = Path(self.yolo_weights_path)
        if not weights.is_absolute():
            weights = config.PROJECT_ROOT / weights
        if not weights.exists():
            raise FileNotFoundError(
                f"YOLO segmentation weights not found at '{weights}'. "
                "Train YOLO11n-seg / YOLOv8n-seg on the RTX 3070 workstation via "
                "`scripts/train_yolo.py` or set `vision.mode: hsv` for baseline runs."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "`ultralytics` is not installed on this machine. Install `ultralytics` "
                "on the RTX 3070 workstation to run `vision.mode='yolo'`."
            ) from exc

        self._yolo_model = YOLO(str(weights))
        return self._yolo_model

    def detect(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_BC: np.ndarray,
        timestamp: float,
    ) -> List[Detection]:
        """
        Run cube detection and 3D Base-frame localization on an aligned RGB-D frame.

        Args:
            rgb: (H, W, 3) uint8 RGB image.
            depth: (H, W) float32/float64 depth image in meters.
            K: (3, 3) camera intrinsic matrix.
            T_BC: (4, 4) camera-to-base extrinsic matrix (aligned to `timestamp` for eye-in-hand).
            timestamp: monotonic frame capture timestamp (seconds).

        Returns:
            list[Detection] sorted by color priority and confidence/area.
        """
        if depth.shape[:2] != rgb.shape[:2]:
            raise ValueError(
                f"RGB shape {rgb.shape[:2]} and depth shape {depth.shape[:2]} mismatch."
            )
        K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
        T_bc_arr = np.asarray(T_BC, dtype=np.float64).reshape(4, 4)

        if self.mode == "hsv":
            return self._detect_hsv(rgb, depth, K_arr, T_bc_arr, float(timestamp))
        if self.mode == "yolo":
            return self._detect_yolo(rgb, depth, K_arr, T_bc_arr, float(timestamp))
        if self.mode == "foundationpose":
            return self._detect_foundationpose(rgb, depth, K_arr, T_bc_arr, float(timestamp))
        raise ValueError(f"Unknown vision mode: {self.mode}")

    def _detect_hsv(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_BC: np.ndarray,
        timestamp: float,
    ) -> List[Detection]:
        masks = compute_hsv_masks(
            rgb, hsv_ranges=self.hsv_ranges, morph_kernel_size=self.morph_kernel_size
        )
        results: List[Detection] = []

        for color in self.color_order:
            mask = masks.get(color)
            if mask is None:
                continue
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue

            # Support multiple cubes of the same color (sorted largest-first)
            valid_contours = [
                cnt for cnt in contours if cv2.contourArea(cnt) >= self.min_contour_area
            ]
            valid_contours.sort(key=cv2.contourArea, reverse=True)

            for cnt in valid_contours:
                area = float(cv2.contourArea(cnt))
                inst_mask = np.zeros_like(mask, dtype=np.uint8)
                cv2.drawContours(inst_mask, [cnt], -1, 255, thickness=cv2.FILLED)
                # Heuristic confidence from contour solidity & area
                hull = cv2.convexHull(cnt)
                hull_area = max(float(cv2.contourArea(hull)), 1.0)
                solidity = float(np.clip(area / hull_area, 0.0, 1.0))
                det = _localize_from_instance_mask(
                    color=color,
                    inst_mask=inst_mask,
                    confidence=solidity,
                    depth_img=depth,
                    K=K,
                    T_BC=T_BC,
                    timestamp=timestamp,
                    cube_size_m=self.cube_size_m,
                    patch_radius=self.depth_patch_radius,
                    top_z_band_m=self.top_surface_z_band_m,
                )
                if det is not None:
                    results.append(det)

        return results

    def _detect_yolo(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_BC: np.ndarray,
        timestamp: float,
    ) -> List[Detection]:
        model = self._ensure_yolo_loaded()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        preds = model.predict(
            source=bgr,
            conf=self.yolo_conf_threshold,
            imgsz=self.yolo_imgsz,
            verbose=False,
        )
        if not preds:
            return []

        pred = preds[0]
        if pred.masks is None or pred.boxes is None:
            return []

        h_img, w_img = rgb.shape[:2]
        names: Dict[int, str] = pred.names
        masks_np = pred.masks.data.detach().cpu().numpy()
        cls_np = pred.boxes.cls.detach().cpu().numpy().astype(int)
        conf_np = pred.boxes.conf.detach().cpu().numpy().astype(float)

        results: List[Detection] = []
        for idx in range(len(cls_np)):
            raw_name = str(names.get(int(cls_np[idx]), "")).lower()
            color = YOLO_CLASS_TO_COLOR.get(raw_name)
            if color is None:
                continue

            raw_mask = masks_np[idx]
            if raw_mask.shape[:2] != (h_img, w_img):
                raw_mask = cv2.resize(
                    raw_mask.astype(np.float32),
                    (w_img, h_img),
                    interpolation=cv2.INTER_LINEAR,
                )
            inst_mask = (raw_mask > 0.5).astype(np.uint8) * 255
            if float(np.count_nonzero(inst_mask)) < self.min_contour_area:
                continue

            det = _localize_from_instance_mask(
                color=color,
                inst_mask=inst_mask,
                confidence=float(conf_np[idx]),
                depth_img=depth,
                K=K,
                T_BC=T_BC,
                timestamp=timestamp,
                cube_size_m=self.cube_size_m,
                patch_radius=self.depth_patch_radius,
                top_z_band_m=self.top_surface_z_band_m,
            )
            if det is not None:
                results.append(det)

        color_rank = {c: i for i, c in enumerate(self.color_order)}
        results.sort(key=lambda d: (color_rank.get(d.color, 99), -d.confidence))
        return results

    def _detect_foundationpose(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        K: np.ndarray,
        T_BC: np.ndarray,
        timestamp: float,
    ) -> List[Detection]:
        """
        Optional FoundationPose 6D pose wrapper (pbvs.md Sec. 2 #1 & Sec. 4.1).
        Requires external FoundationPose estimator instance + 2D detection mask init,
        and applies `canonicalize_cube_pose_symmetry` to handle uniform-color cube symmetry.
        """
        if self._fp_estimator is None:
            raise RuntimeError(
                "Optional `foundationpose` mode is not initialized (requires CAD mesh or "
                "reference images + FoundationPose weights). Do not claim FoundationPose "
                "is adopted unless an estimator instance is provided."
            )

        # Initialize 2D masks via HSV (or YOLO) and query the external 6D estimator
        masks = compute_hsv_masks(
            rgb, hsv_ranges=self.hsv_ranges, morph_kernel_size=self.morph_kernel_size
        )
        results: List[Detection] = []
        for color in self.color_order:
            mask = masks.get(color)
            if mask is None or np.count_nonzero(mask) < self.min_contour_area:
                continue
            T_CO, score = self._fp_estimator.estimate(rgb=rgb, depth=depth, K=K, init_mask=mask, color=color)
            T_BO = T_BC @ np.asarray(T_CO, dtype=np.float64)
            p_center, yaw_sym = canonicalize_cube_pose_symmetry(
                T_BO, cube_half_size=0.5 * self.cube_size_m
            )
            results.append(
                Detection(
                    color=color,
                    p_B=p_center,
                    yaw=yaw_sym,
                    confidence=float(score),
                    timestamp=timestamp,
                )
            )
        return results


# =============================================================================
# Backward-Compatible Convenience Functions & Visual Debug Utilities
# =============================================================================
def detect_cubes_list(
    rgb_img: np.ndarray,
    depth_img: np.ndarray,
    K: Optional[np.ndarray] = None,
    T_BC: Optional[np.ndarray] = None,
    timestamp: Optional[float] = None,
    mode: str = "hsv",
    cfg: Optional[Dict[str, Any]] = None,
) -> List[Detection]:
    """Functional wrapper returning `list[Detection]` (pbvs.md Sec. 4.1)."""
    K_mat = config.CAMERA_INTRINSICS if K is None else K
    T_bc_mat = config.T_BC_MATRIX if T_BC is None else T_BC
    ts = time.monotonic() if timestamp is None else float(timestamp)
    pipeline = VisionPipeline(mode=mode, cfg=cfg)
    return pipeline.detect(rgb_img, depth_img, K_mat, T_bc_mat, ts)


def detect_cubes(
    rgb_img: np.ndarray,
    depth_img: np.ndarray,
    K: Optional[np.ndarray] = None,
    T_BC: Optional[np.ndarray] = None,
    timestamp: Optional[float] = None,
) -> Dict[str, Dict[str, Any]]:
    """Legacy dictionary wrapper around `VisionPipeline(mode='hsv')`."""
    dets = detect_cubes_list(
        rgb_img, depth_img, K=K, T_BC=T_BC, timestamp=timestamp, mode="hsv"
    )
    out: Dict[str, Dict[str, Any]] = {}
    T_cb = config.invert_transform(config.T_BC_MATRIX if T_BC is None else T_BC)
    for d in dets:
        if d.color in out:
            continue
        p_c = T_cb[:3, :3] @ d.p_B + T_cb[:3, 3]
        out[d.color] = {
            "uv": d.uv,
            "bbox": d.bbox,
            "area": d.area,
            "depth_raw": d.depth_median,
            "p_C": p_c,
            "p_B": d.p_B.copy(),
            "yaw": d.yaw,
            "confidence": d.confidence,
            "timestamp": d.timestamp,
        }
    return out


def draw_vision_debug(
    rgb_img: np.ndarray,
    detections: Optional[Sequence[Detection] | Dict[str, Dict[str, Any]]] = None,
    depth_img: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Annotate RGB image with bounding boxes, centroids, 3D Base poses, and yaw."""
    if detections is None:
        if depth_img is None:
            raise ValueError("Either detections or depth_img must be provided.")
        det_list: List[Detection] = detect_cubes_list(rgb_img, depth_img, mode="hsv")
    elif isinstance(detections, dict):
        det_list = [
            Detection(
                color=color,
                p_B=np.asarray(info["p_B"], dtype=np.float64),
                yaw=float(info.get("yaw", 0.0)),
                confidence=float(info.get("confidence", 1.0)),
                timestamp=float(info.get("timestamp", 0.0)),
                uv=tuple(info["uv"]),
                bbox=tuple(info["bbox"]),
            )
            for color, info in detections.items()
        ]
    else:
        det_list = list(detections)

    bgr_vis = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    h_img, w_img = rgb_img.shape[:2]

    for color, zone_pos in config.TARGET_ZONES.items():
        p_cam = config.R_CB @ zone_pos + config.T_CB
        if p_cam[2] > 0.05:
            zu = int(round(config.FX * (p_cam[0] / p_cam[2]) + config.CX))
            zv = int(round(config.FY * (p_cam[1] / p_cam[2]) + config.CY))
            cv2.putText(
                bgr_vis,
                f"{color.upper()} ZONE",
                (zu - 34, zv - 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (80, 80, 80),
                1,
                cv2.LINE_AA,
            )

    box_colors_bgr = {
        "red": (20, 20, 240),
        "green": (20, 180, 20),
        "blue": (240, 50, 20),
    }

    for det in det_list:
        x, y, w, h = det.bbox
        u, v = det.uv
        p_b = det.p_B
        draw_bgr = box_colors_bgr.get(det.color, (0, 255, 255))

        cv2.rectangle(bgr_vis, (x, y), (x + w, y + h), draw_bgr, 2)
        ui, vi = int(round(u)), int(round(v))
        cv2.circle(bgr_vis, (ui, vi), 4, (255, 255, 255), -1)
        cv2.circle(bgr_vis, (ui, vi), 2, (0, 0, 0), -1)

        yaw_deg = float(np.degrees(det.yaw))
        label_top = f"{det.color.upper()} yaw={yaw_deg:+.0f}d ({det.confidence:.2f})"
        label_bot = f"pB=[{p_b[0]:.3f}, {p_b[1]:.3f}, {p_b[2]:.3f}]m"
        text_x = int(np.clip(x - 18, 6, w_img - 205))
        if y < h_img // 2:
            top_y = max(14, y - 21)
            bot_y = max(28, y - 6)
        else:
            top_y = min(h_img - 22, y + h + 15)
            bot_y = min(h_img - 6, y + h + 30)

        cv2.putText(
            bgr_vis, label_top, (text_x, top_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, draw_bgr, 1, cv2.LINE_AA,
        )
        cv2.putText(
            bgr_vis, label_bot, (text_x, bot_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.37, (30, 30, 30), 1, cv2.LINE_AA,
        )

    return cv2.cvtColor(bgr_vis, cv2.COLOR_BGR2RGB)


def save_vision_debug(
    rgb_img: np.ndarray,
    detections: Sequence[Detection] | Dict[str, Dict[str, Any]],
    save_path: str,
) -> str:
    """Draw detections onto `rgb_img` and save visual debug image to disk."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    annotated_rgb = draw_vision_debug(rgb_img, detections=detections)
    cv2.imwrite(save_path, cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))
    return save_path
