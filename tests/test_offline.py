"""
Offline Unit & Integration Tests for PBVS Object Grasping System.

Verifies:
  1. Camera extrinsic matrix SO(3) validity
  2. 3D visual localization accuracy (< 5 mm) on clean and noisy RGB-D frames
  3. PBVS proportional controller velocity saturation and convergence
  4. Closed-loop PBVS dynamic target tracking under sudden cube displacement
  5. Complete multi-cube sorting Task FSM execution and final zone verification
"""

from pathlib import Path
import sys
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from mock_isaac_env import MockIsaacEnv
from pbvs_controller import PBVSController
from task_fsm import PickPlaceFSM, TaskState
from vision_pipeline import detect_cubes, save_vision_debug


def test_camera_extrinsics_so3() -> None:
    """Verify R_BC is a valid proper rotation matrix in SO(3)."""
    identity = config.R_BC.T @ config.R_BC
    assert np.allclose(identity, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(config.R_BC), 1.0, atol=1e-9)


def test_3d_localization_accuracy_clean() -> None:
    """Verify 3D localization error ||p_B - p_GT|| < 5 mm for all three cubes."""
    env = MockIsaacEnv()
    rgb_img, depth_img = env.render_rgbd(add_noise=False)
    assert rgb_img.shape == (480, 640, 3)
    assert depth_img.shape == (480, 640)

    detections = detect_cubes(rgb_img, depth_img)
    gt = env.get_ground_truth()

    for color in config.COLOR_ORDER:
        assert color in detections, f"Failed to detect {color} cube."
        err_m = float(np.linalg.norm(detections[color]["p_B"] - gt[color]))
        assert err_m < 0.005, (
            f"{color} localization error {err_m * 1000:.3f} mm exceeds 5 mm limit."
        )


def test_3d_localization_accuracy_noisy() -> None:
    """Verify morphological denoising and depth patch median handle RGB-D noise (< 5 mm)."""
    env = MockIsaacEnv(rng_seed=123)
    rgb_img, depth_img = env.render_rgbd(
        add_noise=True, rgb_noise_std=6.0, depth_noise_std=0.001
    )
    detections = detect_cubes(rgb_img, depth_img)
    gt = env.get_ground_truth()

    for color in config.COLOR_ORDER:
        assert color in detections
        err_m = float(np.linalg.norm(detections[color]["p_B"] - gt[color]))
        assert err_m < 0.005, (
            f"Noisy {color} localization error {err_m * 1000:.3f} mm exceeds 5 mm limit."
        )


def test_save_vision_debug(tmp_path: Path) -> None:
    """Verify vision debug rendering saves a non-empty image file."""
    env = MockIsaacEnv()
    rgb_img, depth_img = env.render_rgbd()
    detections = detect_cubes(rgb_img, depth_img)
    out_file = tmp_path / "debug_out.png"
    save_vision_debug(rgb_img, detections, str(out_file))
    assert out_file.exists() and out_file.stat().st_size > 0


@pytest.mark.parametrize("kp", [1.5, 2.5, 4.0])
def test_pbvs_controller_saturation_and_convergence(kp: float) -> None:
    """Verify velocity saturation ||v|| <= v_max and monotonic convergence below tolerance."""
    ctrl = PBVSController(kp=kp, v_max=config.V_MAX, tolerance=config.POS_TOLERANCE)
    p_target = np.array([0.42, 0.14, 0.025], dtype=np.float64)
    ee_pos = config.HOME_EE_POS.copy()

    prev_err = float(np.linalg.norm(p_target - ee_pos))
    converged = False
    max_steps = int(round(7.5 / config.DT))
    for _ in range(max_steps):
        v_cmd = ctrl.compute_velocity(p_target, ee_pos)
        speed = float(np.linalg.norm(v_cmd))
        assert speed <= config.V_MAX + 1e-9

        ee_pos = ee_pos + v_cmd * config.DT
        curr_err = float(np.linalg.norm(p_target - ee_pos))
        assert curr_err <= prev_err + 1e-12
        prev_err = curr_err

        if ctrl.is_converged(p_target, ee_pos):
            converged = True
            break

    assert converged, f"PBVS failed to converge for Kp={kp}"


def test_pbvs_dynamic_disturbance_recovery() -> None:
    """Verify closed-loop PBVS tracks and re-converges when target cube moves mid-flight."""
    env = MockIsaacEnv()
    ctrl = PBVSController()

    total_steps = int(round(7.0 / config.DT))
    disturb_step = int(round(1.75 / config.DT))
    for step in range(total_steps):
        if step == disturb_step:
            env.apply_disturbance("green", np.array([0.08, 0.12, 0.0]))

        rgb_img, depth_img = env.render_rgbd()
        detections = detect_cubes(rgb_img, depth_img)
        p_target = detections["green"]["p_B"]
        res = ctrl.step(p_target, env.ee_pos)
        env.step_ee(res["v_cmd"])

    gt_green = env.get_ground_truth()["green"]
    final_tracking_err = float(np.linalg.norm(env.ee_pos - gt_green))
    assert final_tracking_err < 0.005, (
        f"Failed to re-converge to displaced green cube: err={final_tracking_err * 1000:.3f} mm"
    )


def test_full_fsm_pick_and_place_sorting() -> None:
    """Verify full FSM sorts Red, Green, and Blue cubes into their target zones."""
    env = MockIsaacEnv()
    fsm = PickPlaceFSM()

    step_dt = 0.05
    for _ in range(800):
        rgb_img, depth_img = env.render_rgbd()
        out = fsm.update(rgb_img, depth_img, env.ee_pos, ee_yaw=env.ee_yaw, dt=step_dt)
        env.set_gripper(out["gripper_closed"])
        env.step_ee(out["v_cmd"], dt=step_dt, yaw_rate=out["yaw_rate"], target_yaw=out["target_yaw"])
        if out["done"]:
            break

    assert fsm.state == TaskState.DONE

    required_states = {
        TaskState.SCAN,
        TaskState.APPROACH_PRE_GRASP,
        TaskState.DESCEND,
        TaskState.GRASP,
        TaskState.LIFT,
        TaskState.MOVE_TO_ZONE,
        TaskState.RELEASE,
        TaskState.VERIFY,
        TaskState.DONE,
    }
    assert required_states.issubset(set(fsm.state_history))

    final_gt = env.get_ground_truth()
    for color in config.COLOR_ORDER:
        zone_err = float(np.linalg.norm(final_gt[color] - config.TARGET_ZONES[color]))
        assert zone_err < 0.005, (
            f"{color} cube placement error {zone_err * 1000:.3f} mm exceeds 5 mm."
        )
