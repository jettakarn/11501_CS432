"""
PBVS Multi-Color Cube Grasping System Configuration Loader.

Loads unified configuration from `config.yaml` and provides helper functions
for configuration overrides, deep copies for benchmark provenance logging,
and typed geometric arrays in the Franka Emika Panda base frame.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import yaml


PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `overrides` into a deep copy of `base`."""
    merged = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_config(
    config_path: Optional[Path | str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load `config.yaml` and apply optional nested dictionary overrides."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def build_intrinsics_matrix(cfg: Dict[str, Any]) -> np.ndarray:
    """Build 3x3 pinhole camera intrinsic matrix K from config dictionary."""
    intr = cfg["camera"]["intrinsics"]
    return np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_extrinsics_T_BC(cfg: Dict[str, Any]) -> np.ndarray:
    """Build 4x4 homogeneous transform T_BC (Camera Optical C -> Robot Base B)."""
    r_bc = np.asarray(cfg["camera"]["R_BC"], dtype=np.float64)
    t_bc = np.asarray(cfg["camera"]["t_BC"], dtype=np.float64).reshape(3)
    T_bc = np.eye(4, dtype=np.float64)
    T_bc[:3, :3] = r_bc
    T_bc[:3, 3] = t_bc
    return T_bc


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 SE(3) transformation matrix."""
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


# =============================================================================
# Default Loaded Configuration & Module-Level Constants
# =============================================================================
CFG: Dict[str, Any] = load_config()

IMG_WIDTH: int = int(CFG["camera"]["width"])
IMG_HEIGHT: int = int(CFG["camera"]["height"])
FX: float = float(CFG["camera"]["intrinsics"]["fx"])
FY: float = float(CFG["camera"]["intrinsics"]["fy"])
CX: float = float(CFG["camera"]["intrinsics"]["cx"])
CY: float = float(CFG["camera"]["intrinsics"]["cy"])
CAMERA_INTRINSICS: np.ndarray = build_intrinsics_matrix(CFG)

T_BC_MATRIX: np.ndarray = build_extrinsics_T_BC(CFG)
R_BC: np.ndarray = T_BC_MATRIX[:3, :3].copy()
T_BC: np.ndarray = T_BC_MATRIX[:3, 3].copy()

T_CB_MATRIX: np.ndarray = invert_transform(T_BC_MATRIX)
R_CB: np.ndarray = T_CB_MATRIX[:3, :3].copy()
T_CB: np.ndarray = T_CB_MATRIX[:3, 3].copy()

T_EC_MATRIX: np.ndarray = np.asarray(CFG["camera"]["T_EC"], dtype=np.float64)

TABLE_Z: float = float(CFG["scene"]["table_z_m"])
CUBE_SIZE: float = float(CFG["scene"]["cube_size_m"])
CUBE_HALF_SIZE: float = CUBE_SIZE / 2.0
COLOR_ORDER: Tuple[str, ...] = tuple(CFG["scene"]["color_order"])

CUBE_RGB_COLORS: Dict[str, Tuple[int, int, int]] = {
    "red": (220, 35, 35),
    "green": (40, 200, 45),
    "blue": (35, 65, 225),
}
CUBE_BGR_COLORS: Dict[str, Tuple[int, int, int]] = {
    c: (rgb[2], rgb[1], rgb[0]) for c, rgb in CUBE_RGB_COLORS.items()
}
TABLE_RGB_COLOR: Tuple[int, int, int] = (195, 195, 195)
TABLE_BGR_COLOR: Tuple[int, int, int] = (195, 195, 195)

HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    color: [
        (tuple(int(x) for x in pair[0]), tuple(int(x) for x in pair[1]))
        for pair in pairs
    ]
    for color, pairs in CFG["vision"]["hsv_ranges"].items()
}
MORPH_KERNEL_SIZE: int = int(CFG["vision"]["morph_kernel_size"])
MIN_CONTOUR_AREA: float = float(CFG["vision"]["min_contour_area"])
DEPTH_PATCH_RADIUS: int = int(CFG["vision"]["depth_patch_radius"])
TOP_SURFACE_Z_BAND: float = float(CFG["vision"]["top_surface_z_band_m"])

DEFAULT_CUBES_SPEC: List[Dict[str, Any]] = copy.deepcopy(CFG["scene"]["default_cubes"])
DEFAULT_CUBE_POSITIONS: Dict[str, np.ndarray] = {
    item["color"]: np.asarray(item["pos"], dtype=np.float64)
    for item in DEFAULT_CUBES_SPEC
}
DEFAULT_CUBE_YAWS: Dict[str, float] = {
    item["color"]: float(item.get("yaw_rad", 0.0))
    for item in DEFAULT_CUBES_SPEC
}

TARGET_ZONES: Dict[str, np.ndarray] = {
    color: np.asarray(pos, dtype=np.float64)
    for color, pos in CFG["scene"]["target_zones"].items()
}

CONTROL_HZ: float = float(CFG["system"]["control_hz"])
PERCEPTION_HZ: float = float(CFG["system"]["perception_hz"])
DT: float = 1.0 / CONTROL_HZ

KP: float = float(CFG["controller"]["kp"])
K_NL: float = float(CFG["controller"]["k_nl"])
DELTA_NL: float = float(CFG["controller"]["delta"])
KP_YAW: float = float(CFG["controller"]["kp_yaw"])
V_MAX: float = float(CFG["controller"]["v_max_m_s"])
A_MAX: float = float(CFG["controller"]["a_max_m_s2"])
YAW_RATE_MAX: float = float(CFG["controller"]["yaw_rate_max_rad_s"])
POS_TOLERANCE: float = float(CFG["controller"]["pos_tolerance_m"])
YAW_TOLERANCE: float = float(CFG["controller"]["yaw_tolerance_rad"])

PRE_GRASP_OFFSET_Z: float = float(CFG["fsm"]["pre_grasp_offset_z_m"])
LIFT_HEIGHT_Z: float = float(CFG["fsm"]["lift_height_z_m"])
ZONE_XY_ALIGN_THRESHOLD: float = float(CFG["fsm"]["zone_xy_align_threshold_m"])
ZONE_VERIFY_TOLERANCE: float = float(CFG["fsm"]["zone_verify_tolerance_m"])
MAX_RETRIES: int = int(CFG["fsm"]["max_retries"])

HOME_EE_POS: np.ndarray = np.asarray(CFG["robot"]["home_ee_pos"], dtype=np.float64)
HOME_EE_YAW: float = float(CFG["robot"]["home_ee_yaw_rad"])
HOME_JOINTS: np.ndarray = np.asarray(CFG["robot"]["home_joints_rad"], dtype=np.float64)
JOINT_LIMITS_LOWER: np.ndarray = np.asarray(
    CFG["robot"]["joint_limits_lower_rad"], dtype=np.float64
)
JOINT_LIMITS_UPPER: np.ndarray = np.asarray(
    CFG["robot"]["joint_limits_upper_rad"], dtype=np.float64
)
JOINT_VEL_LIMITS: np.ndarray = np.asarray(
    CFG["robot"]["joint_vel_limits_rad_s"], dtype=np.float64
)
