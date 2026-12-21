"""
Pure-Python Offline Simulator (Mock Isaac Lab Environment, v2).

Features:
  - 640x480 RGB-D pinhole + Z-buffer rendering for arbitrary camera extrinsics T_BC
    (overhead eye-to-hand, tilted eye-to-hand, or moving eye-in-hand T_BC = T_BE @ T_EC)
  - Multi-cube support (including multiple cubes of the same color) with 3D position
    and yaw rotation around Base Z_B
  - 7-DoF Franka Emika Panda kinematics with Damped Least Squares (DLS) IK and
    parallel-jaw gripper open/close grasping
  - Optional end-effector visual occlusion rendering during DESCEND
  - Optional illumination/clutter conditions ("normal", "bright", "shadow", "clutter")
  - Lock-minimal state snapshotting so asynchronous perception & control threads run
    concurrently without artificial lock contention.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

import config
from kinematics import FrankaPandaKinematics, extract_downward_yaw, wrap_to_90deg, wrap_to_pi


@dataclass
class CubeState:
    """Ground-truth state of a single 50 mm colored cube in Base frame."""

    uid: str
    color: str
    pos: np.ndarray       # (3,) center [x, y, z] in Base frame (m)
    yaw: float = 0.0      # Rotation around Base +Z axis (rad)


class MockIsaacEnv:
    """Offline 7-DoF Panda kinematic and RGB-D camera simulator decoupled from Isaac Sim."""

    _UNIT_VERTS = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    # (vertex_indices_ccw, local_outward_normal, shading_factor, is_top_face)
    _CUBE_FACES = [
        ((4, 5, 6, 7), np.array([0.0, 0.0, 1.0]), 1.00, True),    # Top (+Z)
        ((0, 3, 2, 1), np.array([0.0, 0.0, -1.0]), 0.70, False),  # Bottom (-Z)
        ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0]), 0.88, False),   # Front (+X)
        ((0, 4, 7, 3), np.array([-1.0, 0.0, 0.0]), 0.84, False),  # Back (-X)
        ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0]), 0.80, False),   # Left (+Y)
        ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0]), 0.80, False),  # Right (-Y)
    ]

    def __init__(
        self,
        cube_positions: Optional[Dict[str, np.ndarray]] = None,
        cubes: Optional[Sequence[Dict[str, Any]]] = None,
        ee_init_pos: Optional[np.ndarray] = None,
        ee_init_yaw: float = config.HOME_EE_YAW,
        rng_seed: int = 42,
        cfg: Optional[Dict[str, Any]] = None,
        use_dls_ik: bool = True,
        render_ee_occlusion: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else config.CFG
        self.rng = np.random.default_rng(rng_seed)
        self._lock = threading.RLock()
        self.use_dls_ik = bool(use_dls_ik)

        self.width = int(self.cfg["camera"]["width"])
        self.height = int(self.cfg["camera"]["height"])
        self.K = config.build_intrinsics_matrix(self.cfg)
        self.fx = float(self.K[0, 0])
        self.fy = float(self.K[1, 1])
        self.cx = float(self.K[0, 2])
        self.cy = float(self.K[1, 2])

        self.mount_mode = str(self.cfg["camera"].get("mount_mode", "eye_to_hand"))
        self.T_BC_fixed = config.build_extrinsics_T_BC(self.cfg)
        self.T_EC = np.asarray(self.cfg["camera"]["T_EC"], dtype=np.float64)

        self.table_z = float(self.cfg["scene"]["table_z_m"])
        self.cube_size = float(self.cfg["scene"]["cube_size_m"])
        self.cube_half_size = 0.5 * self.cube_size
        self.target_zones: Dict[str, np.ndarray] = {
            c: np.asarray(p, dtype=np.float64).copy()
            for c, p in self.cfg["scene"]["target_zones"].items()
        }
        self.render_ee_occlusion = (
            bool(render_ee_occlusion)
            if render_ee_occlusion is not None
            else bool(self.cfg["scene"].get("render_ee_occlusion", False))
        )

        self.kinematics = FrankaPandaKinematics(
            dls_lambda=float(self.cfg["robot"]["dls_lambda"]),
            q_lower=np.asarray(self.cfg["robot"]["joint_limits_lower_rad"], dtype=np.float64),
            q_upper=np.asarray(self.cfg["robot"]["joint_limits_upper_rad"], dtype=np.float64),
            dq_max=np.asarray(self.cfg["robot"]["joint_vel_limits_rad_s"], dtype=np.float64),
            q_nominal=np.asarray(self.cfg["robot"]["home_joints_rad"], dtype=np.float64),
            joint_margin_rad=float(self.cfg["safety"]["joint_limit_margin_rad"]),
        )

        self._init_cubes_spec = self._normalize_cubes_spec(cube_positions, cubes)
        self._init_ee = (
            np.asarray(ee_init_pos, dtype=np.float64).copy()
            if ee_init_pos is not None
            else np.asarray(self.cfg["robot"]["home_ee_pos"], dtype=np.float64).copy()
        )
        self._init_ee_yaw = float(ee_init_yaw)

        u_coords = np.arange(self.width, dtype=np.float64)
        v_coords = np.arange(self.height, dtype=np.float64)
        uu, vv = np.meshgrid(u_coords, v_coords)
        self._ray_x = (uu - self.cx) / self.fx
        self._ray_y = (vv - self.cy) / self.fy
        self._uu = uu
        self._vv = vv
        self._bg_cache_T_bc: Optional[np.ndarray] = None
        self._bg_cache_rgb: Optional[np.ndarray] = None
        self._bg_cache_depth: Optional[np.ndarray] = None
        # Deterministic pre-sampled zero-mean unit Gaussian bank seeded by `self.rng`
        self._unit_noise_rgb = self.rng.standard_normal(
            size=(self.height + 96, self.width + 96, 3), dtype=np.float32
        )
        self._unit_noise_depth = self.rng.standard_normal(
            size=(self.height + 96, self.width + 96), dtype=np.float32
        )

        self.cubes: List[CubeState] = []
        self.q: np.ndarray = np.asarray(self.cfg["robot"]["home_joints_rad"], dtype=np.float64).copy()
        self.T_BE: np.ndarray = np.eye(4, dtype=np.float64)
        self.ee_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.ee_yaw: float = 0.0
        self.hit_joint_limit: bool = False
        self.gripper_closed: bool = False
        self.grasped_uid: Optional[str] = None
        self._grasp_offset: np.ndarray = np.zeros(3, dtype=np.float64)
        self._grasp_yaw_offset: float = 0.0
        self.step_count: int = 0
        self.sim_time: float = 0.0

        self.reset()

    def _normalize_cubes_spec(
        self,
        cube_positions: Optional[Dict[str, np.ndarray]],
        cubes: Optional[Sequence[Dict[str, Any]]],
    ) -> List[CubeState]:
        if cubes is not None:
            out: List[CubeState] = []
            counts: Dict[str, int] = {}
            for item in cubes:
                color = str(item["color"])
                idx = counts.get(color, 0)
                counts[color] = idx + 1
                uid = str(item.get("uid", f"{color}_{idx}"))
                out.append(
                    CubeState(
                        uid=uid,
                        color=color,
                        pos=np.asarray(item["pos"], dtype=np.float64).copy(),
                        yaw=float(item.get("yaw_rad", item.get("yaw", 0.0))),
                    )
                )
            return out

        if cube_positions is not None:
            return [
                CubeState(
                    uid=f"{color}_0",
                    color=color,
                    pos=np.asarray(pos, dtype=np.float64).copy(),
                    yaw=float(config.DEFAULT_CUBE_YAWS.get(color, 0.0)),
                )
                for color, pos in cube_positions.items()
            ]

        out = []
        counts = {}
        for item in self.cfg["scene"]["default_cubes"]:
            color = str(item["color"])
            idx = counts.get(color, 0)
            counts[color] = idx + 1
            out.append(
                CubeState(
                    uid=f"{color}_{idx}",
                    color=color,
                    pos=np.asarray(item["pos"], dtype=np.float64).copy(),
                    yaw=float(item.get("yaw_rad", 0.0)),
                )
            )
        return out

    @property
    def cube_positions(self) -> Dict[str, np.ndarray]:
        """Backward-compatible mapping of first cube per color -> 3D center."""
        with self._lock:
            mapping: Dict[str, np.ndarray] = {}
            for c in self.cubes:
                if c.color not in mapping:
                    mapping[c.color] = c.pos
            return mapping

    @property
    def grasped_color(self) -> Optional[str]:
        with self._lock:
            if self.grasped_uid is None:
                return None
            for c in self.cubes:
                if c.uid == self.grasped_uid:
                    return c.color
            return None

    def reset(
        self,
        cube_positions: Optional[Dict[str, np.ndarray]] = None,
        cubes: Optional[Sequence[Dict[str, Any]]] = None,
        ee_init_pos: Optional[np.ndarray] = None,
        ee_init_yaw: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Reset cubes, 7-DoF Panda configuration, and gripper state."""
        with self._lock:
            if cube_positions is not None or cubes is not None:
                spec = self._normalize_cubes_spec(cube_positions, cubes)
            else:
                spec = self._init_cubes_spec
            self.cubes = [
                CubeState(uid=c.uid, color=c.color, pos=c.pos.copy(), yaw=float(c.yaw))
                for c in spec
            ]

            init_pos = (
                np.asarray(ee_init_pos, dtype=np.float64).copy()
                if ee_init_pos is not None
                else self._init_ee.copy()
            )
            init_yaw = float(ee_init_yaw) if ee_init_yaw is not None else self._init_ee_yaw

            if self.use_dls_ik:
                self.q = self.kinematics.solve_ik_pose(init_pos, init_yaw)
                self.T_BE = self.kinematics.forward_kinematics(self.q)
                self.ee_pos = self.T_BE[:3, 3].copy()
                self.ee_yaw = extract_downward_yaw(self.T_BE[:3, :3])
            else:
                self.ee_pos = init_pos
                self.ee_yaw = init_yaw
                self.T_BE = np.eye(4, dtype=np.float64)
                self.T_BE[:3, 3] = self.ee_pos

            self.hit_joint_limit = False
            self.gripper_closed = False
            self.grasped_uid = None
            self._grasp_offset = np.zeros(3, dtype=np.float64)
            self._grasp_yaw_offset = 0.0
            self.step_count = 0
            self.sim_time = time.monotonic()

        return self.render_rgbd()

    def get_current_T_BC(self) -> np.ndarray:
        """Return active 4x4 camera extrinsic matrix T_BC (Camera C -> Base B)."""
        with self._lock:
            if self.mount_mode == "eye_in_hand":
                return self.T_BE @ self.T_EC
            return self.T_BC_fixed.copy()

    def get_ground_truth(self) -> Dict[str, np.ndarray]:
        """Return copy of first-per-color ground-truth 3D cube centers in Base frame."""
        with self._lock:
            out: Dict[str, np.ndarray] = {}
            for c in self.cubes:
                if c.color not in out:
                    out[c.color] = c.pos.copy()
            return out

    def get_ground_truth_cubes(self) -> List[CubeState]:
        """Return deep copy of all ground-truth `CubeState` objects (supports multi-cube)."""
        with self._lock:
            return [
                CubeState(uid=c.uid, color=c.color, pos=c.pos.copy(), yaw=float(c.yaw))
                for c in self.cubes
            ]

    def move_cube(self, color: str, new_pos: np.ndarray, yaw: Optional[float] = None) -> None:
        """Set a cube's ground-truth position (and optional yaw) directly."""
        with self._lock:
            for c in self.cubes:
                if c.color == color or c.uid == color:
                    c.pos = np.asarray(new_pos, dtype=np.float64).copy()
                    if yaw is not None:
                        c.yaw = float(yaw)
                    return
            raise KeyError(f"Unknown cube color or uid: {color}")

    def apply_disturbance(self, color: str, delta_pos: np.ndarray) -> np.ndarray:
        """Displace a cube by delta_pos in Base frame and return its new position."""
        with self._lock:
            for c in self.cubes:
                if c.color == color or c.uid == color:
                    c.pos = c.pos + np.asarray(delta_pos, dtype=np.float64)
                    return c.pos.copy()
            raise KeyError(f"Unknown cube color or uid: {color}")

    def set_gripper(self, closed: bool, grasp_radius: float = 0.035) -> Optional[str]:
        """Open or close the parallel-jaw gripper; attaches/releases nearest cube."""
        with self._lock:
            if closed and not self.gripper_closed:
                best_cube: Optional[CubeState] = None
                best_dist = float(grasp_radius)
                for c in self.cubes:
                    dist = float(np.linalg.norm(c.pos - self.ee_pos))
                    if dist <= best_dist:
                        best_dist = dist
                        best_cube = c
                if best_cube is not None:
                    self.grasped_uid = best_cube.uid
                    self._grasp_offset = best_cube.pos - self.ee_pos
                    self._grasp_yaw_offset = wrap_to_pi(best_cube.yaw - self.ee_yaw)
            elif not closed and self.gripper_closed:
                if self.grasped_uid is not None:
                    for c in self.cubes:
                        if c.uid == self.grasped_uid:
                            c.pos[2] = self.table_z + self.cube_half_size
                            break
                    self.grasped_uid = None
                    self._grasp_offset = np.zeros(3, dtype=np.float64)
                    self._grasp_yaw_offset = 0.0

            self.gripper_closed = bool(closed)
            return self.grasped_color

    def step_ee(
        self,
        velocity: np.ndarray,
        dt: float = config.DT,
        yaw_rate: float = 0.0,
        target_yaw: Optional[float] = None,
    ) -> np.ndarray:
        """
        Advance 7-DoF Panda via DLS differential IK (or direct kinematic integration)
        and update any grasped cube pose.
        """
        v = np.asarray(velocity, dtype=np.float64).reshape(3)
        with self._lock:
            if self.use_dls_ik:
                q_next, _, hit_lim = self.kinematics.solve_dls_velocity(
                    q=self.q,
                    v_linear=v,
                    yaw_rate=float(yaw_rate),
                    target_yaw=target_yaw,
                    dt=float(dt),
                )
                self.q = q_next
                self.hit_joint_limit = hit_lim
                self.T_BE = self.kinematics.forward_kinematics(self.q)
                self.ee_pos = self.T_BE[:3, 3].copy()
                self.ee_yaw = extract_downward_yaw(self.T_BE[:3, :3])
            else:
                self.ee_pos = self.ee_pos + v * float(dt)
                self.ee_yaw = wrap_to_pi(self.ee_yaw + float(yaw_rate) * float(dt))
                self.T_BE[:3, 3] = self.ee_pos

            if self.grasped_uid is not None:
                for c in self.cubes:
                    if c.uid == self.grasped_uid:
                        c.pos = self.ee_pos + self._grasp_offset
                        c.yaw = wrap_to_pi(self.ee_yaw + self._grasp_yaw_offset)
                        break

            self.step_count += 1
            self.sim_time += float(dt)
            return self.ee_pos.copy()

    def project_point_base_to_pixel(
        self, p_base: np.ndarray, T_BC: Optional[np.ndarray] = None
    ) -> Tuple[float, float, float]:
        """Project a 3D point in Base frame into pixel coordinates (u, v, Z_C)."""
        T_bc = self.get_current_T_BC() if T_BC is None else np.asarray(T_BC, dtype=np.float64)
        T_cb = config.invert_transform(T_bc)
        p_cam = T_cb[:3, :3] @ np.asarray(p_base, dtype=np.float64) + T_cb[:3, 3]
        z_c = float(p_cam[2])
        if z_c <= 1e-6:
            raise ValueError(f"Point {p_base} lies behind camera optical plane (Z_C={z_c}).")
        u = float(self.fx * (p_cam[0] / z_c) + self.cx)
        v = float(self.fy * (p_cam[1] / z_c) + self.cy)
        return u, v, z_c

    @staticmethod
    def _rot_z(yaw: float) -> np.ndarray:
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def render_rgbd(
        self,
        add_noise: bool = False,
        rgb_noise_std: float = 4.0,
        depth_noise_std: float = 0.0008,
        T_BC_override: Optional[np.ndarray] = None,
        lighting_mode: str = "normal",
        render_ee_occlusion: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Synthesize a 640x480 RGB image (uint8) and axial Depth map (float32, meters).
        Snapshots scene state under lock in microseconds, then rasterizes lock-free.
        """
        rgb_img, depth_img, _ = self.render_rgbd_with_annotations(
            add_noise=add_noise,
            rgb_noise_std=rgb_noise_std,
            depth_noise_std=depth_noise_std,
            T_BC_override=T_BC_override,
            lighting_mode=lighting_mode,
            render_ee_occlusion=render_ee_occlusion,
        )
        return rgb_img, depth_img

    def render_rgbd_with_annotations(
        self,
        add_noise: bool = False,
        rgb_noise_std: float = 4.0,
        depth_noise_std: float = 0.0008,
        T_BC_override: Optional[np.ndarray] = None,
        lighting_mode: str = "normal",
        render_ee_occlusion: Optional[bool] = None,
        clutter_seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Render RGB-D and also return ground-truth per-cube instance & top-surface masks
        for dataset generation and Exp 1 quantitative evaluation.
        """
        with self._lock:
            cubes_snap = [
                CubeState(uid=c.uid, color=c.color, pos=c.pos.copy(), yaw=float(c.yaw))
                for c in self.cubes
            ]
            ee_pos_snap = self.ee_pos.copy()
            ee_yaw_snap = float(self.ee_yaw)
            T_bc = (
                np.asarray(T_BC_override, dtype=np.float64).copy()
                if T_BC_override is not None
                else (self.T_BE @ self.T_EC if self.mount_mode == "eye_in_hand" else self.T_BC_fixed.copy())
            )
            do_ee_occ = (
                self.render_ee_occlusion
                if render_ee_occlusion is None
                else bool(render_ee_occlusion)
            )

        T_cb = config.invert_transform(T_bc)
        R_cb = T_cb[:3, :3]
        t_cb = T_cb[:3, 3]

        if (
            self._bg_cache_T_bc is not None
            and self._bg_cache_rgb is not None
            and self._bg_cache_depth is not None
            and np.allclose(T_bc, self._bg_cache_T_bc, atol=1e-12)
        ):
            rgb_img = self._bg_cache_rgb.copy()
            depth_img = self._bg_cache_depth.copy()
        else:
            rgb_bg = np.empty((self.height, self.width, 3), dtype=np.uint8)
            rgb_bg[:] = config.TABLE_RGB_COLOR

            n_table_cam = R_cb @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            p_table_cam = R_cb @ np.array([0.0, 0.0, self.table_z], dtype=np.float64) + t_cb
            d_table = float(np.dot(n_table_cam, p_table_cam))
            denom_table = (
                n_table_cam[0] * self._ray_x
                + n_table_cam[1] * self._ray_y
                + n_table_cam[2]
            )
            valid_plane = np.abs(denom_table) > 1e-6
            z_plane = np.where(valid_plane, d_table / np.where(valid_plane, denom_table, 1.0), 5.0)
            depth_bg = np.where(z_plane > 0.02, z_plane, 5.0).astype(np.float64)

            self._render_table_zone_outlines(rgb_bg, R_cb, t_cb)
            self._bg_cache_T_bc = T_bc.copy()
            self._bg_cache_rgb = rgb_bg
            self._bg_cache_depth = depth_bg
            rgb_img = rgb_bg.copy()
            depth_img = depth_bg.copy()

        # Optional clutter distractors (non-target colored/gray blocks & strips on table)
        if lighting_mode == "clutter":
            c_rng = np.random.default_rng(clutter_seed if clutter_seed is not None else 999)
            distractors = [
                (np.array([0.34, 0.24, self.table_z + 0.015]), np.array([0.04, 0.025, 0.015]), 0.4, (215, 130, 35)),
                (np.array([0.55, 0.23, self.table_z + 0.020]), np.array([0.02, 0.045, 0.020]), -0.5, (195, 45, 65)),
                (np.array([0.36, -0.23, self.table_z + 0.018]), np.array([0.035, 0.02, 0.018]), 0.2, (55, 165, 160)),
                (np.array([0.54, -0.25, self.table_z + 0.012]), np.array([0.03, 0.03, 0.012]), float(c_rng.uniform(-1, 1)), (90, 90, 95)),
            ]
            for d_pos, d_half, d_yaw, d_rgb in distractors:
                self._rasterize_oriented_box(
                    rgb_img, depth_img, d_pos, d_half, d_yaw, np.asarray(d_rgb, dtype=np.float64), R_cb, t_cb
                )

        annotations: List[Dict[str, Any]] = []
        cube_half = np.array([self.cube_half_size] * 3, dtype=np.float64)

        for cube in cubes_snap:
            base_rgb = np.asarray(config.CUBE_RGB_COLORS[cube.color], dtype=np.float64)
            full_mask, top_mask = self._rasterize_oriented_box(
                rgb_img, depth_img, cube.pos, cube_half, cube.yaw, base_rgb, R_cb, t_cb
            )
            annotations.append(
                {
                    "uid": cube.uid,
                    "color": cube.color,
                    "pos_B": cube.pos.copy(),
                    "yaw_B": wrap_to_90deg(cube.yaw),
                    "full_mask": full_mask,
                    "top_mask": top_mask,
                }
            )

        # Optional end-effector / parallel gripper occlusion during low-altitude DESCEND
        if do_ee_occ and ee_pos_snap[2] < (self.table_z + 0.115):
            gripper_center = ee_pos_snap + np.array([0.0, 0.0, 0.030], dtype=np.float64)
            gripper_half = np.array([0.032, 0.042, 0.030], dtype=np.float64)
            occ_mask, _ = self._rasterize_oriented_box(
                rgb_img,
                depth_img,
                gripper_center,
                gripper_half,
                ee_yaw_snap,
                np.array([75.0, 78.0, 82.0], dtype=np.float64),
                R_cb,
                t_cb,
            )
            if np.any(occ_mask):
                for ann in annotations:
                    ann["full_mask"] = ann["full_mask"] & (~occ_mask)
                    ann["top_mask"] = ann["top_mask"] & (~occ_mask)

        # Apply illumination conditions for realistic perception stress tests
        if lighting_mode == "bright":
            # Strong specular glare / overexposure washing out saturation & shifting V
            yy, xx = np.ogrid[: self.height, : self.width]
            glare = np.exp(-(((xx - 290.0) ** 2) / (2.0 * 170.0 ** 2) + ((yy - 220.0) ** 2) / (2.0 * 145.0 ** 2)))
            rgb_f = rgb_img.astype(np.float64) * 1.35 + glare[:, :, None] * 105.0
            rgb_img = np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)
        elif lighting_mode == "shadow":
            # Sharp diagonal cast shadow dimming V below standard HSV thresholds
            shadow_band = (0.65 * self._uu + 0.35 * self._vv) > 265.0
            factor = np.where(shadow_band, 0.27, 0.88)[:, :, None]
            rgb_img = np.clip(np.round(rgb_img.astype(np.float64) * factor), 0, 255).astype(np.uint8)

        if add_noise:
            with self._lock:
                oy = int(self.rng.integers(0, 96))
                ox = int(self.rng.integers(0, 96))
                dy = int(self.rng.integers(0, 96))
                dx = int(self.rng.integers(0, 96))
                sgn = np.float32(1.0 if int(self.rng.integers(0, 2)) == 0 else -1.0)
            rgb_n = self._unit_noise_rgb[oy : oy + self.height, ox : ox + self.width]
            dep_n = self._unit_noise_depth[dy : dy + self.height, dx : dx + self.width]
            noisy_rgb = rgb_img.astype(np.float32) + (sgn * np.float32(rgb_noise_std)) * rgb_n
            rgb_img = np.clip(np.rint(noisy_rgb), 0, 255).astype(np.uint8)
            depth_f32 = depth_img.astype(np.float32) + (sgn * np.float32(depth_noise_std)) * dep_n
            return rgb_img, depth_f32, annotations

        return rgb_img, depth_img.astype(np.float32), annotations

    def _rasterize_oriented_box(
        self,
        rgb_img: np.ndarray,
        depth_img: np.ndarray,
        center_b: np.ndarray,
        half_extents: np.ndarray,
        yaw: float,
        base_rgb: np.ndarray,
        R_cb: np.ndarray,
        t_cb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rasterize a yaw-oriented 3D box into `rgb_img` and `depth_img` with Z-buffer."""
        full_mask = np.zeros((self.height, self.width), dtype=bool)
        top_mask = np.zeros((self.height, self.width), dtype=bool)

        Rz = self._rot_z(yaw)
        local_verts = self._UNIT_VERTS * half_extents[None, :]
        verts_b = center_b[None, :] + (local_verts @ Rz.T)
        verts_c = (R_cb @ verts_b.T).T + t_cb[None, :]

        if np.any(verts_c[:, 2] <= 0.02):
            return full_mask, top_mask

        proj_u = self.fx * (verts_c[:, 0] / verts_c[:, 2]) + self.cx
        proj_v = self.fy * (verts_c[:, 1] / verts_c[:, 2]) + self.cy

        for vert_idx, normal_local, shade, is_top in self._CUBE_FACES:
            normal_b = Rz @ normal_local
            normal_c = R_cb @ normal_b
            face_verts_c = verts_c[list(vert_idx)]
            face_center_c = face_verts_c.mean(axis=0)

            d_face = float(np.dot(normal_c, face_center_c))
            if d_face >= -1e-9:
                continue

            quad_u = proj_u[list(vert_idx)]
            quad_v = proj_v[list(vert_idx)]
            u_min = max(0, int(np.floor(quad_u.min())))
            u_max = min(self.width - 1, int(np.ceil(quad_u.max())))
            v_min = max(0, int(np.floor(quad_v.min())))
            v_max = min(self.height - 1, int(np.ceil(quad_v.max())))
            if u_min > u_max or v_min > v_max:
                continue

            uu_crop = self._uu[v_min : v_max + 1, u_min : u_max + 1]
            vv_crop = self._vv[v_min : v_max + 1, u_min : u_max + 1]

            pos_edges = np.ones_like(uu_crop, dtype=bool)
            neg_edges = np.ones_like(uu_crop, dtype=bool)
            for k in range(4):
                kn = (k + 1) % 4
                edge_val = (quad_u[kn] - quad_u[k]) * (vv_crop - quad_v[k]) - (
                    quad_v[kn] - quad_v[k]
                ) * (uu_crop - quad_u[k])
                pos_edges &= edge_val >= -1e-7
                neg_edges &= edge_val <= 1e-7
            inside = pos_edges | neg_edges
            if not np.any(inside):
                continue

            rx_crop = self._ray_x[v_min : v_max + 1, u_min : u_max + 1]
            ry_crop = self._ray_y[v_min : v_max + 1, u_min : u_max + 1]
            denom_face = normal_c[0] * rx_crop + normal_c[1] * ry_crop + normal_c[2]
            z_face = np.divide(
                d_face,
                denom_face,
                out=np.full_like(denom_face, 1e6),
                where=np.abs(denom_face) > 1e-9,
            )

            depth_crop = depth_img[v_min : v_max + 1, u_min : u_max + 1]
            visible = inside & (z_face < depth_crop) & (z_face > 0.0)
            if not np.any(visible):
                continue

            depth_crop[visible] = z_face[visible]
            shaded_rgb = np.clip(np.round(base_rgb * shade), 0, 255).astype(np.uint8)
            rgb_crop = rgb_img[v_min : v_max + 1, u_min : u_max + 1]
            rgb_crop[visible] = shaded_rgb

            full_crop = full_mask[v_min : v_max + 1, u_min : u_max + 1]
            full_crop[visible] = True
            if is_top:
                top_crop = top_mask[v_min : v_max + 1, u_min : u_max + 1]
                top_crop[visible] = True

        return full_mask, top_mask

    def _render_table_zone_outlines(
        self, rgb_img: np.ndarray, R_cb: np.ndarray, t_cb: np.ndarray
    ) -> None:
        """Render neutral gray outlines (S=0 in HSV) for target placement zones."""
        outline_rgb = np.array([150, 150, 150], dtype=np.uint8)
        half_zone = self.cube_half_size * 1.45
        corners_local = np.array(
            [
                [-half_zone, -half_zone, 0.0],
                [half_zone, -half_zone, 0.0],
                [half_zone, half_zone, 0.0],
                [-half_zone, half_zone, 0.0],
            ],
            dtype=np.float64,
        )
        for zone_center in self.target_zones.values():
            base_pt = np.array([zone_center[0], zone_center[1], self.table_z])
            pts_b = base_pt[None, :] + corners_local
            pts_c = (R_cb @ pts_b.T).T + t_cb[None, :]
            if np.any(pts_c[:, 2] <= 0.05):
                continue
            u = np.round(self.fx * (pts_c[:, 0] / pts_c[:, 2]) + self.cx).astype(int)
            v = np.round(self.fy * (pts_c[:, 1] / pts_c[:, 2]) + self.cy).astype(int)
            for k in range(4):
                kn = (k + 1) % 4
                self._draw_gray_line(rgb_img, u[k], v[k], u[kn], v[kn], outline_rgb)

    def _draw_gray_line(
        self,
        rgb_img: np.ndarray,
        u0: int,
        v0: int,
        u1: int,
        v1: int,
        color: np.ndarray,
    ) -> None:
        num_pts = max(abs(u1 - u0), abs(v1 - v0), 1) + 1
        us = np.round(np.linspace(u0, u1, num_pts)).astype(int)
        vs = np.round(np.linspace(v0, v1, num_pts)).astype(int)
        valid = (us >= 0) & (us < self.width) & (vs >= 0) & (vs < self.height)
        rgb_img[vs[valid], us[valid]] = color
