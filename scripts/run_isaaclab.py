r"""
NVIDIA Isaac Lab Workstation Entry Point & Reusable Scene Context (pbvs.md Sec. 3, Sec. 4.5 & Sec. 6 Step 5).

Runs the exact same upper-layer PBVS stack (`VisionPipeline`, `TargetEstimator`,
`PBVSController`, `PickPlaceFSM`, `PBVSSystemRunner`) on an NVIDIA RTX 3070 workstation
with Isaac Lab's 7-DoF Franka Emika Panda + fixed RGB-D camera + DLS `DifferentialIKController`.

Supports Isaac Lab 3.1/4.0+ standalone execution via `launch_simulation` (Newton/MJWarp
physics + NewtonWarpRenderer GPU ray-tracing).

Usage on RTX 3070 Workstation (inside Isaac Lab Python environment):
    D:\Projects\IsaacLab\.venv\Scripts\python.exe scripts/run_isaaclab.py --vision hsv --control nonlinear --loop async --headless
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure short Windows temp path so localized USD caches never exceed Windows MAX_PATH (260 chars)
_SHORT_TMP = PROJECT_ROOT / ".tmp"
_SHORT_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(_SHORT_TMP))
os.environ.setdefault("TEMP", str(_SHORT_TMP))

import config
from pbvs_controller import PBVSController
from system_runner import PBVSSystemRunner
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM
from vision_pipeline import VisionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PBVS Cube Sorting in NVIDIA Isaac Lab.")
    parser.add_argument("--config", type=Path, default=config.DEFAULT_CONFIG_PATH)
    parser.add_argument("--vision", choices=["hsv", "yolo", "foundationpose"], default="yolo")
    parser.add_argument("--control", choices=["linear", "nonlinear"], default="nonlinear")
    parser.add_argument("--loop", choices=["sync", "async"], default="async")
    parser.add_argument("--max-duration", type=float, default=35.0)
    parser.add_argument("--headless", action="store_true", help="Run without GUI visualizer window.")
    return parser.parse_args()


def yaw_to_quat_xyzw(yaw_rad: float, math_utils_mod: Any) -> Tuple[float, float, float, float]:
    """Convert Base Z-axis yaw angle (rad) into Isaac Lab (x, y, z, w) quaternion."""
    import torch

    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    R = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    return tuple(float(v) for v in math_utils_mod.quat_from_matrix(R).tolist())


class IsaacLabSimBridge:
    """
    Manages physics substepping, robot/cube resets, ground-truth queries, and thread-safe
    camera/physics synchronization for an active Isaac Lab `InteractiveScene`.
    """

    def __init__(
        self,
        sim: Any,
        scene: Any,
        cfg: Dict[str, Any],
        control_dt: float,
        physics_substeps: int = 3,
        clutter_count: int = 0,
    ) -> None:
        import torch
        import isaaclab.utils.math as math_utils

        self._torch = torch
        self._math_utils = math_utils
        self.sim = sim
        self.scene = scene
        self.cfg = cfg
        self.control_dt = float(control_dt)
        self.physics_substeps = max(1, int(physics_substeps))
        self.physics_dt = self.control_dt / self.physics_substeps
        self.clutter_count = int(clutter_count)
        self.lock = threading.RLock()
        # Simulated seconds advanced by `step_sim` (differs from wall time when dt is capped)
        self.sim_time_s = 0.0

        self.robot = scene["robot"]
        self.camera = scene["camera"]
        self.arm_joint_ids, _ = self.robot.find_joints(["panda_joint.*"])
        self.active_gripper_ids, _ = self.robot.find_joints(["panda_finger_joint1"])
        self.all_finger_ids, _ = self.robot.find_joints(["panda_finger_joint.*"])
        self.ee_frame_idx = self.robot.find_bodies(["panda_hand"])[0][0]

    def _substeps_for_dt(self, dt: Optional[float]) -> int:
        if dt is None or dt <= 0.0:
            return self.physics_substeps
        # Cap at 0.08s (e.g. 12.5 Hz) so startup JIT pauses never cause giant jumps
        clamped_dt = min(float(dt), 0.08)
        return max(1, int(round(clamped_dt / self.physics_dt)))

    def compute_effective_dt(self, dt: Optional[float]) -> float:
        return self._substeps_for_dt(dt) * self.physics_dt

    def step_sim(self, dt: Optional[float] = None) -> None:
        n_steps = self._substeps_for_dt(dt)
        with self.lock:
            for _ in range(n_steps):
                self.scene.write_data_to_sim()
                self.sim.step()
                self.scene.update(self.physics_dt)
            self.sim_time_s += n_steps * self.physics_dt

    def reset_robot_joints(self, q_arm: Optional[Sequence[float]] = None) -> None:
        torch = self._torch
        with self.lock:
            q_init = (
                np.asarray(q_arm, dtype=np.float64)
                if q_arm is not None
                else np.asarray(self.cfg["robot"]["home_joints_rad"], dtype=np.float64)
            )
            full_q = self.robot.data.default_joint_pos.torch.clone()
            full_q[:, self.arm_joint_ids] = torch.tensor(
                q_init[None, :], dtype=torch.float32, device=self.sim.device
            )
            full_q[:, self.all_finger_ids] = torch.tensor(
                [[0.04, 0.04]], dtype=torch.float32, device=self.sim.device
            )
            self.robot.write_joint_position_to_sim_index(position=full_q)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(full_q))
            self.robot.actuators.target_command.set_position_index(value=full_q)

    def set_cube_poses(self, cubes: Sequence[Dict[str, Any]]) -> None:
        torch = self._torch
        with self.lock:
            placed_colors = set()
            for c_spec in cubes:
                col = str(c_spec["color"])
                entity_name = f"cube_{col}"
                if entity_name not in self.scene.keys():
                    continue
                placed_colors.add(col)
                obj = self.scene[entity_name]
                pos = [float(v) for v in c_spec["pos"]]
                yaw = float(c_spec.get("yaw_rad", 0.0))
                quat = yaw_to_quat_xyzw(yaw, self._math_utils)
                pose = torch.tensor(
                    [[pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]]],
                    dtype=torch.float32,
                    device=self.sim.device,
                )
                pose[:, :3] += self.scene.env_origins
                obj.write_root_pose_to_sim_index(root_pose=pose)
                obj.write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=self.sim.device)
                )

            # Move any unused color cubes safely out of camera view
            for idx, col in enumerate(("red", "green", "blue")):
                if col not in placed_colors and f"cube_{col}" in self.scene.keys():
                    obj = self.scene[f"cube_{col}"]
                    park_pose = torch.tensor(
                        [[-0.60, -0.50 + 0.15 * idx, 0.025, 0.0, 0.0, 0.0, 1.0]],
                        dtype=torch.float32,
                        device=self.sim.device,
                    )
                    park_pose[:, :3] += self.scene.env_origins
                    obj.write_root_pose_to_sim_index(root_pose=park_pose)
                    obj.write_root_velocity_to_sim_index(
                        root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=self.sim.device)
                    )

    def reset_scene(
        self,
        cubes: Optional[Sequence[Dict[str, Any]]] = None,
        q_arm: Optional[Sequence[float]] = None,
        settle_steps: int = 15,
    ) -> None:
        with self.lock:
            self.reset_robot_joints(q_arm=q_arm)
            self.set_cube_poses(cubes if cubes is not None else self.cfg["scene"]["default_cubes"])
            for _ in range(max(1, int(settle_steps))):
                self.scene.write_data_to_sim()
                self.sim.step()
                self.scene.update(self.physics_dt)
            self.camera.update(self.physics_dt, force_recompute=True)

    def reset(self) -> None:
        self.reset_scene()

    def get_ground_truth(self) -> Dict[str, np.ndarray]:
        with self.lock:
            gt: Dict[str, np.ndarray] = {}
            origin = self.scene.env_origins[0].detach().cpu().numpy()
            for col in ("red", "green", "blue"):
                name = f"cube_{col}"
                if name in self.scene.keys():
                    pos_w = self.scene[name].data.root_pos_w.torch[0].detach().cpu().numpy()
                    gt[col] = (pos_w - origin).astype(np.float64)
            return gt


@contextmanager
def launch_isaaclab_pbvs_context(
    cfg: Dict[str, Any],
    headless: bool = True,
    camera_data_types: Optional[List[str]] = None,
    physics_substeps: int = 3,
    clutter_count: int = 0,
    dome_intensity: float = 0.22,
    sun_intensity: float = 0.35,
    sun_rot_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> Iterator[Tuple[IsaacLabSimBridge, Any, Any]]:
    """
    Context manager launching Isaac Lab standalone (`NewtonCfg` + `MJWarpSolverCfg` +
    `NewtonWarpRendererCfg`), instantiating the tabletop Panda + RGB cubes + RGB-D camera
    scene, and yielding `(sim_bridge, cam_adapter, arm_adapter)`.
    """
    try:
        from isaaclab.app import add_launcher_args, launch_simulation
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
        from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg
    except ImportError as exc:
        raise RuntimeError(
            "NVIDIA Isaac Lab (`isaaclab` / `isaaclab_newton`) is not installed in this Python "
            "environment. Run with `D:\\Projects\\IsaacLab\\.venv\\Scripts\\python.exe`."
        ) from exc

    launcher_parser = argparse.ArgumentParser(add_help=False)
    add_launcher_args(launcher_parser)
    cli_list = [] if headless else ["--viz", "newton"]
    launcher_args = launcher_parser.parse_args(cli_list)

    import torch
    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg, ExposureCfg
    from isaaclab.utils import configclass, instantiate, replace
    from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

    from adapters.isaaclab_adapter import IsaacLabCameraAdapter, IsaacLabRobotAdapter

    cube_size = float(cfg["scene"]["cube_size_m"])
    rgb_map = {
        "red": (0.86, 0.14, 0.14),
        "green": (0.16, 0.78, 0.18),
        "blue": (0.14, 0.25, 0.88),
    }
    cam_w = int(cfg["camera"]["width"])
    cam_h = int(cfg["camera"]["height"])
    fx = float(cfg["camera"]["intrinsics"]["fx"])
    fy = float(cfg["camera"]["intrinsics"]["fy"])
    T_BC = config.build_extrinsics_T_BC(cfg)
    quat_bc_xyzw = tuple(
        float(v)
        for v in math_utils.quat_from_matrix(
            torch.tensor(T_BC[:3, :3], dtype=torch.float32)
        ).tolist()
    )
    pos_bc = tuple(float(v) for v in T_BC[:3, 3])
    dtypes = camera_data_types if camera_data_types is not None else ["rgb", "distance_to_image_plane"]
    high_friction_mat = sim_utils.RigidBodyMaterialCfg(
        static_friction=1.5, dynamic_friction=1.2, restitution=0.0
    )

    default_by_col = {str(c["color"]): c for c in cfg["scene"]["default_cubes"]}

    def _make_cube_cfg(col: str) -> RigidObjectCfg:
        spec = default_by_col[col]
        return RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Cube_{col}",
            spawn=sim_utils.CuboidCfg(
                size=(cube_size, cube_size, cube_size),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.06),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                physics_material=high_friction_mat,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb_map[col]),
                semantic_tags=[("class", f"{col}_cube")],
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(float(v) for v in spec["pos"]),
                rot=yaw_to_quat_xyzw(float(spec.get("yaw_rad", 0.0)), math_utils),
            ),
        )

    @configclass
    class PBVSTableTopSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.CuboidCfg(
                size=(2.4, 2.4, 0.10),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                physics_material=high_friction_mat,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.36, 0.38)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.50, 0.0, -0.05)),
        )
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=float(dome_intensity), exposure=0.0, color=(0.98, 0.98, 0.98)
            ),
        )
        sun_light = AssetBaseCfg(
            prim_path="/World/SunLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=float(sun_intensity), exposure=0.0, color=(1.0, 1.0, 1.0)
            ),
            init_state=AssetBaseCfg.InitialStateCfg(rot=sun_rot_xyzw),
        )
        robot: ArticulationCfg = replace(FRANKA_PANDA_HIGH_PD_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        cube_red: RigidObjectCfg = _make_cube_cfg("red")
        cube_green: RigidObjectCfg = _make_cube_cfg("green")
        cube_blue: RigidObjectCfg = _make_cube_cfg("blue")
        camera: CameraCfg = CameraCfg(
            renderer_cfg=NewtonWarpRendererCfg(colorize_instance_segmentation=False),
            exposure=ExposureCfg(mode="neutral"),
            prim_path="{ENV_REGEX_NS}/Camera",
            update_period=1.0 / float(cfg["camera"]["fps"]),
            height=cam_h,
            width=cam_w,
            data_types=dtypes,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                horizontal_aperture=24.0 * cam_w / fx,
                vertical_aperture=24.0 * cam_h / fy,
                clipping_range=(0.1, 5.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=pos_bc, rot=quat_bc_xyzw, convention="ros"),
        )

        def __post_init__(self):
            super().__post_init__()
            self.robot.spawn.variants["Physics"] = "mujoco"
            self.robot.spawn.rigid_props = [
                PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                MujocoRigidBodyCfg(gravcomp=1.0),
            ]
            # Balance shoulder/elbow (87 Nm) and wrist (12 Nm) PD damping so wrist joints track downward pose
            self.robot.actuators["panda_arm"].stiffness = {
                "panda_joint[1-4]": 600.0,
                "panda_joint[5-7]": 250.0,
            }
            self.robot.actuators["panda_arm"].damping = {
                "panda_joint[1-4]": 45.0,
                "panda_joint[5-7]": 6.0,
            }

    scene_cfg = PBVSTableTopSceneCfg(num_envs=1, env_spacing=2.5)

    # Optional non-target clutter objects for perception dataset / clutter testing
    clutter_palette = [
        (0.88, 0.35, 0.12),  # warm orange-red distractor (challenges HSV red!)
        (0.75, 0.72, 0.18),  # yellow-olive distractor
        (0.22, 0.62, 0.68),  # cyan-teal distractor (challenges HSV blue/green!)
        (0.65, 0.22, 0.58),  # magenta-purple distractor
    ]
    for c_i in range(int(clutter_count)):
        col_rgb = clutter_palette[c_i % len(clutter_palette)]
        if c_i % 2 == 0:
            sp_cfg = sim_utils.CylinderCfg(
                radius=0.022,
                height=0.036,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.05),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col_rgb),
            )
        else:
            sp_cfg = sim_utils.CuboidCfg(
                size=(0.085, 0.024, 0.026),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.05),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col_rgb),
            )
        setattr(
            scene_cfg,
            f"clutter_{c_i}",
            RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Clutter_{c_i}",
                spawn=sp_cfg,
                init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.6, 0.4 + 0.1 * c_i, 0.02)),
            ),
        )

    control_dt = 1.0 / float(cfg["system"]["control_hz"])
    substeps = max(1, int(physics_substeps))
    sim_cfg = sim_utils.SimulationCfg(
        dt=control_dt / substeps,
        device="cuda:0",
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=256, nconmax=128)),
    )

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), launcher_args):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg, sim)
        sim.reset()

        bridge = IsaacLabSimBridge(
            sim=sim,
            scene=scene,
            cfg=cfg,
            control_dt=control_dt,
            physics_substeps=substeps,
            clutter_count=clutter_count,
        )
        bridge.reset_scene()

        cam_adapter = IsaacLabCameraAdapter(
            isaac_camera=bridge.camera, cfg=cfg, sim_lock=bridge.lock
        )
        arm_adapter = IsaacLabRobotAdapter(
            sim_env=bridge,
            robot_articulation=bridge.robot,
            ee_frame_idx=bridge.ee_frame_idx,
            arm_joint_ids=bridge.arm_joint_ids,
            gripper_joint_ids=bridge.active_gripper_ids,
            cfg=cfg,
            sim_lock=bridge.lock,
        )
        yield bridge, cam_adapter, arm_adapter


def main() -> None:
    args = parse_args()
    cfg = config.load_config(
        config_path=args.config,
        overrides={
            "system": {"backend": "isaaclab", "loop_mode": args.loop},
            "vision": {"mode": args.vision},
            "controller": {"mode": args.control},
            "estimator": {"max_occlusion_time_s": 2.50},
            "fsm": {"grasp_dwell_s": 0.25, "release_dwell_s": 0.20},
        },
    )
    with launch_isaaclab_pbvs_context(cfg, headless=args.headless) as (
        bridge,
        cam_adapter,
        arm_adapter,
    ):
        vision = VisionPipeline(mode=args.vision, cfg=cfg)
        ctrl = PBVSController(mode=args.control, cfg=cfg)
        est = TargetEstimator(cfg=cfg)
        fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=cfg)
        runner = PBVSSystemRunner(
            camera=cam_adapter, robot=arm_adapter, vision=vision, fsm=fsm, cfg=cfg
        )
        telemetry = runner.run(loop_mode=args.loop, max_duration_s=args.max_duration)
        gt_final = bridge.get_ground_truth()
        zones = {k: np.asarray(v, dtype=np.float64) for k, v in cfg["scene"]["target_zones"].items()}
        errs_mm = {
            c: round(float(np.linalg.norm(gt_final[c][:2] - zones[c][:2])) * 1000.0, 2)
            for c in ("red", "green", "blue")
        }
        print(
            f"[IsaacLab] Finished in state={telemetry.final_state}, "
            f"time={telemetry.total_time_s:.2f}s, retries={telemetry.total_retries}, "
            f"fault='{telemetry.fault_reason}', xy_errors_mm={errs_mm}"
        )


if __name__ == "__main__":
    main()
