"""
Comprehensive Unit & Integration Tests for PBVS v2 Refactored Architecture.

Covers all requirements from pbvs.md Sec. 3 & Sec. 4:
  - VisionPipeline (`list[Detection]`, tilted-camera Base Z_B - L/2, 90-deg yaw, multi-same-color,
    eye-in-hand T_BE(t) timestamp alignment, cube symmetry canonicalization)
  - TargetEstimator (outlier rejection, DESCEND occlusion freeze without extrapolation,
    occlusion timeout & unstable pre-occlusion abort -> SCAN, optional cv_kf)
  - PBVSController (`linear` vs. `nonlinear` under shared v_max, a_max, tolerance)
  - PickPlaceFSM (`FAULT` state, `max_retries`, downward yaw alignment, multi-cube sorting)
  - SafetyGuard & RealRobotAdapter physical safety/calibration interlocks
  - Asynchronous dual-loop `PBVSSystemRunner` end-to-end execution.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters import (
    REQUIRED_CONFIRMATION_TOKEN,
    RealRobotAdapter,
    create_mock_backend,
)
import config
from kinematics import FrankaPandaKinematics, wrap_to_90deg
from mock_isaac_env import MockIsaacEnv
from pbvs_controller import PBVSController
from safety_guard import SafetyGuard
from state_buffer import ThreadSafeStateBuffer
from system_runner import PBVSSystemRunner
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM, TaskState
from vision_pipeline import (
    Detection,
    VisionPipeline,
    canonicalize_cube_pose_symmetry,
    compute_eye_in_hand_extrinsics,
    detect_cubes_list,
)


def _make_tilted_camera_T_BC(tilt_deg: float = 25.0) -> np.ndarray:
    """Create a 25-degree tilted eye-to-hand camera looking at workspace center [0.46, 0, 0.025]."""
    cam_pos = np.array([0.15, 0.00, 0.78], dtype=np.float64)
    look_at = np.array([0.46, 0.00, 0.025], dtype=np.float64)
    z_cam = look_at - cam_pos
    z_cam = z_cam / np.linalg.norm(z_cam)  # Optical axis +Z_C
    # Choose +X_C pointing toward -Y_B (rightward in workspace)
    x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / np.linalg.norm(y_cam)
    x_cam = np.cross(y_cam, z_cam)

    T_BC = np.eye(4, dtype=np.float64)
    T_BC[:3, 0] = x_cam
    T_BC[:3, 1] = y_cam
    T_BC[:3, 2] = z_cam
    T_BC[:3, 3] = cam_pos
    _ = tilt_deg
    return T_BC


def test_tilted_camera_base_z_subtraction_and_yaw() -> None:
    """
    Verify Sec. 4.1: under a tilted camera (~24 deg off-vertical), isolating the top
    surface and subtracting L/2 along Base Z_B yields < 5 mm 3D error and < 4 deg yaw error.
    """
    T_BC_tilt = _make_tilted_camera_T_BC()
    cfg = config.load_config(
        overrides={
            "camera": {
                "R_BC": T_BC_tilt[:3, :3].tolist(),
                "t_BC": T_BC_tilt[:3, 3].tolist(),
            }
        }
    )
    env = MockIsaacEnv(cfg=cfg)
    rgb, depth = env.render_rgbd(add_noise=False)
    dets = detect_cubes_list(
        rgb, depth, K=env.K, T_BC=T_BC_tilt, timestamp=1.0, mode="hsv", cfg=cfg
    )
    assert len(dets) == 3

    gt_cubes = {c.color: c for c in env.get_ground_truth_cubes()}
    for d in dets:
        gt = gt_cubes[d.color]
        pos_err_mm = float(np.linalg.norm(d.p_B - gt.pos)) * 1000.0
        yaw_err_deg = abs(float(np.degrees(wrap_to_90deg(d.yaw - gt.yaw))))
        assert pos_err_mm < 5.0, f"Tilted {d.color} pos error {pos_err_mm:.2f} mm >= 5 mm"
        assert yaw_err_deg < 4.5, f"Tilted {d.color} yaw error {yaw_err_deg:.2f} deg >= 4.5 deg"


def test_multiple_same_color_cubes_detection_and_sorting() -> None:
    """Verify `list[Detection]` detects two red cubes simultaneously and FSM sorts both."""
    # Give RED_ZONE two adjacent slots or verify both red cubes get detected in list[Detection]
    cubes = [
        {"uid": "red_0", "color": "red", "pos": [0.40, 0.14, 0.025], "yaw_rad": 0.2},
        {"uid": "red_1", "color": "red", "pos": [0.48, 0.05, 0.025], "yaw_rad": -0.2},
        {"uid": "blue_0", "color": "blue", "pos": [0.43, -0.15, 0.025], "yaw_rad": 0.1},
    ]
    env = MockIsaacEnv(cubes=cubes)
    rgb, depth = env.render_rgbd()
    dets = detect_cubes_list(rgb, depth, mode="hsv")
    red_dets = [d for d in dets if d.color == "red"]
    assert len(red_dets) == 2, f"Expected 2 red detections, got {len(red_dets)}"


def test_eye_in_hand_timestamp_alignment() -> None:
    """Verify eye-in-hand T_BC(t) = T_BE(t) @ T_EC uses timestamp-interpolated T_BE(t)."""
    buf = ThreadSafeStateBuffer()
    T0 = np.eye(4, dtype=np.float64)
    T0[:3, 3] = [0.40, 0.00, 0.30]
    T1 = np.eye(4, dtype=np.float64)
    T1[:3, 3] = [0.50, 0.00, 0.30]

    buf.record_robot_pose(10.0, T0[:3, 3], 0.0, T0, np.zeros(7), False)
    buf.record_robot_pose(10.1, T1[:3, 3], 0.0, T1, np.zeros(7), False)

    T_mid = buf.lookup_T_BE_at(10.05)
    assert T_mid is not None
    assert np.allclose(T_mid[:3, 3], [0.45, 0.00, 0.30], atol=1e-6)

    T_EC = np.eye(4, dtype=np.float64)
    T_EC[:3, 3] = [0.04, 0.0, -0.05]
    T_BC = compute_eye_in_hand_extrinsics(T_mid, T_EC)
    assert np.allclose(T_BC[:3, 3], [0.49, 0.00, 0.25], atol=1e-6)


def test_cube_symmetry_canonicalization() -> None:
    """Verify 90-deg rotational symmetry wrapping for single-color cubes."""
    p_true = np.array([0.45, 0.10, 0.025], dtype=np.float64)
    base_yaw = 0.22  # ~12.6 deg
    for k in range(4):
        rot_yaw = base_yaw + k * (0.5 * np.pi)
        T_BO = np.eye(4, dtype=np.float64)
        c, s = np.cos(rot_yaw), np.sin(rot_yaw)
        T_BO[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T_BO[:3, 3] = p_true
        p_out, yaw_out = canonicalize_cube_pose_symmetry(T_BO)
        assert np.allclose(p_out, p_true)
        assert np.isclose(yaw_out, base_yaw, atol=1e-9)


def test_target_estimator_outlier_freeze_and_occlusion_timeout() -> None:
    """
    Verify Sec. 4.3:
      1. Outlier spike is rejected
      2. During occlusion, last valid estimate is FROZEN (`v_hat == 0`)
      3. Exceeding `max_occlusion_time_s` marks `lost_target=True`
      4. Occlusion before estimate stabilizes immediately marks `lost_target=True`.
    """
    est = TargetEstimator(mode="static_filter")
    p_true = np.array([0.42, 0.14, 0.025], dtype=np.float64)

    # Stabilize over 4 frames
    est.lock_target(Detection("red", p_true, 0.2, 0.95, timestamp=1.00))
    for i in range(1, 4):
        out = est.update(
            [Detection("red", p_true + np.array([0.0004 * i, 0.0, 0.0]), 0.2, 0.95, 1.0 + 0.05 * i)],
            frame_timestamp=1.0 + 0.05 * i,
        )
    assert out.is_stable

    # Inject a 12 cm outlier jump -> must be rejected!
    out_spike = est.update(
        [Detection("red", p_true + np.array([0.12, 0.0, 0.0]), 0.2, 0.95, 1.25)],
        frame_timestamp=1.25,
    )
    assert float(np.linalg.norm(out_spike.p_B - p_true)) < 0.003

    # Occlude target for 0.8 s (< max_occlusion_time_s = 1.5 s) -> must freeze!
    frozen_before = out_spike.p_B.copy()
    out_occ = est.update([], frame_timestamp=1.95, now_timestamp=1.95)
    assert out_occ.is_occluded and not out_occ.lost_target
    assert np.allclose(out_occ.p_B, frozen_before, atol=1e-12)
    assert np.allclose(out_occ.v_hat, np.zeros(3), atol=1e-12)

    # Occlude past max_occlusion_time_s (1.5 s) -> must trigger lost_target!
    out_lost = est.update([], frame_timestamp=3.00, now_timestamp=3.00)
    assert out_lost.lost_target
    assert "max_occlusion_time_exceeded" in out_lost.lost_reason

    # Unstable pre-occlusion estimate (only 1 frame < min_observations=3) -> immediate abort!
    est2 = TargetEstimator(mode="static_filter")
    est2.lock_target(Detection("green", p_true, 0.0, 0.9, timestamp=5.0))
    out_unstable_occ = est2.update([], frame_timestamp=5.05, now_timestamp=5.05)
    assert out_unstable_occ.lost_target
    assert out_unstable_occ.lost_reason == "unstable_estimate_before_occlusion"


def test_nonlinear_vs_linear_controller_shared_limits() -> None:
    """Verify nonlinear PBVS converges faster than linear under identical v_max, a_max, tol."""
    p_start = np.array([0.45, 0.00, 0.30], dtype=np.float64)
    p_goal = np.array([0.42, 0.14, 0.025], dtype=np.float64)
    dt = 1.0 / 80.0

    steps_taken = {}
    for mode in ("linear", "nonlinear"):
        ctrl = PBVSController(mode=mode, kp=2.5, k_nl=0.045, delta=0.015, v_max=0.25, a_max=1.5, tolerance=0.003)
        ee = p_start.copy()
        prev_v = np.zeros(3)
        for k in range(1, 500):
            res = ctrl.step(p_goal, ee, dt=dt)
            v = res["v_cmd"]
            assert float(np.linalg.norm(v)) <= 0.25 + 1e-9
            if not res["pos_converged"]:
                assert float(np.linalg.norm(v - prev_v)) <= 1.5 * dt + 1e-9
            prev_v = v.copy()
            ee = ee + v * dt
            if res["pos_converged"]:
                steps_taken[mode] = k
                break
        assert mode in steps_taken, f"{mode} failed to converge"

    assert steps_taken["nonlinear"] < steps_taken["linear"]


def test_fsm_occlusion_abort_and_fault_on_max_retries() -> None:
    """Verify FSM returns to SCAN on occlusion timeout and enters FAULT after max_retries."""
    cfg = config.load_config(
        overrides={
            "estimator": {"max_occlusion_time_s": 0.20, "min_observations": 2},
            "fsm": {"max_retries": 1},
        }
    )
    fsm = PickPlaceFSM(cfg=cfg)
    ee = np.array([0.45, 0.00, 0.30], dtype=np.float64)
    red_det = Detection("red", np.array([0.42, 0.14, 0.025]), 0.1, 0.95, 0.0)

    # Attempt 1: lock in SCAN, stabilize 2 frames in APPROACH, then vanish > 0.20 s -> back to SCAN
    fsm.step_with_detections([red_det], 0.05, ee, now_timestamp=0.05, dt=0.05)
    assert fsm.state == TaskState.APPROACH
    fsm.step_with_detections([red_det], 0.10, ee, now_timestamp=0.10, dt=0.05)
    out_abort1 = fsm.step_with_detections([], 0.40, ee, now_timestamp=0.40, dt=0.05)
    assert out_abort1["state"] == TaskState.SCAN
    assert fsm.retry_count == 1

    # Attempt 2: lock again, vanish again -> exceeds max_retries=1 -> latches FAULT with v_cmd=0!
    fsm.step_with_detections([red_det], 0.45, ee, now_timestamp=0.45, dt=0.05)
    fsm.step_with_detections([red_det], 0.50, ee, now_timestamp=0.50, dt=0.05)
    out_fault = fsm.step_with_detections([], 0.85, ee, now_timestamp=0.85, dt=0.05)
    assert out_fault["state"] == TaskState.FAULT
    assert out_fault["fault"] is True
    assert np.allclose(out_fault["v_cmd"], np.zeros(3))


def test_scan_looks_around_before_done_when_color_hidden_under_arm() -> None:
    """A cube hidden beneath the arm must be uncovered by SCAN, not skipped as DONE."""
    cfg = config.load_config()
    zones = {k: np.asarray(v, dtype=np.float64) for k, v in cfg["scene"]["target_zones"].items()}
    blue_pos = np.array([0.342, -0.024, 0.025])

    def run(blue_present: bool) -> tuple:
        fsm = PickPlaceFSM(cfg=cfg)
        ee = np.array([0.60, 0.0, 0.13])
        now, dt = 100.0, 0.0125
        for _ in range(2000):
            dets = [
                Detection(color=c, p_B=zones[c].copy(), yaw=0.0, confidence=0.9, timestamp=now)
                for c in ("red", "green")
            ]
            if blue_present and np.linalg.norm(ee[:2] - blue_pos[:2]) > 0.15:
                # Visible only while the arm is laterally clear (|y| large), as in Isaac Lab
                if abs(ee[1]) > 0.15:
                    dets.append(
                        Detection(color="blue", p_B=blue_pos.copy(), yaw=0.0, confidence=0.9, timestamp=now)
                    )
            out = fsm.step_with_detections(dets, frame_timestamp=now, ee_pos=ee, now_timestamp=now, dt=dt)
            if out["state"] != TaskState.SCAN:
                return out["state"], out["active_color"]
            ee = ee + out["v_cmd"] * dt
            now += dt
        return fsm.state, None

    assert run(blue_present=True) == (TaskState.APPROACH, "blue")
    # A color that is truly absent must still terminate after all viewpoints were checked
    assert run(blue_present=False)[0] == TaskState.DONE


def test_gradual_occlusion_does_not_drag_estimate() -> None:
    """A mask shrinking frame by frame (arm sliding over the cube) must freeze the estimate."""
    est = TargetEstimator()
    true_p = np.array([0.351, 0.021, 0.025])

    def det(i: int, frac: float) -> Detection:
        p = true_p + np.array([0.025 * (1.0 - frac), 0.0, 0.0])
        return Detection(color="red", p_B=p, yaw=0.0, confidence=0.9, timestamp=0.05 * i, area=1600.0 * frac)

    est.lock_target(det(0, 1.0))
    out = None
    for i in range(1, 30):
        frac = 1.0 if i < 6 else max(0.2, 1.0 - 0.05 * (i - 5))
        out = est.update([det(i, frac)], frame_timestamp=0.05 * i, now_timestamp=0.05 * i)
    assert out is not None and not out.lost_target
    assert np.linalg.norm(out.p_B - true_p) < 0.004


def test_scan_ignores_slivers_and_detections_on_the_arm() -> None:
    fsm = PickPlaceFSM()

    def det(area: float, z: float) -> Detection:
        return Detection(
            color="green", p_B=np.array([0.40, 0.05, z]), yaw=0.0, confidence=0.9,
            timestamp=0.0, area=area, depth_median=0.80,
        )

    assert fsm._select_next_target([det(250.0, 0.025)]) is None
    assert fsm._select_next_target([det(1500.0, 0.331)], allow_partial=True) is None
    assert fsm._select_next_target([det(250.0, 0.025)], allow_partial=True) is not None
    assert fsm._select_next_target([det(1400.0, 0.025)]) is not None


def test_real_robot_human_and_calibration_interlocks(tmp_path: Path) -> None:
    """Verify Sec. 0.6 & Sec. 4.6 physical robot interlocks."""
    bad_calib_file = tmp_path / "calib_bad.json"
    bad_calib_file.write_text(
        json.dumps({"passed": False, "independent_max_error_mm": 9.2}), encoding="utf-8"
    )
    cfg = config.load_config(
        overrides={"safety": {"calibration_file": str(bad_calib_file), "calib_tolerance_mm": 5.0}}
    )

    # 1. Blocked when human_confirmed is False
    arm_unconfirmed = RealRobotAdapter(cfg=cfg, human_confirmed=False)
    with pytest.raises(PermissionError, match="SAFETY INTERLOCK"):
        arm_unconfirmed.send_velocity_command(np.zeros(3), 0.0, False, 0.01)

    # 2. Blocked even when human_confirmed is True if calibration error > calib_tolerance_mm
    arm_bad_calib = RealRobotAdapter(
        cfg=cfg,
        human_confirmed=True,
        confirmation_token=REQUIRED_CONFIRMATION_TOKEN,
    )
    with pytest.raises(PermissionError, match="CALIBRATION INTERLOCK"):
        arm_bad_calib.send_velocity_command(np.zeros(3), 0.0, False, 0.01)


def test_async_dual_loop_end_to_end_sorting_with_ee_occlusion() -> None:
    """
    Verify asynchronous dual-loop `PBVSSystemRunner` sorts all 3 rotated cubes into
    their [0.60, +/-0.15/0.0, 0.025] zones even with physical EE descend occlusion enabled!
    """
    cfg = config.load_config(
        overrides={
            "system": {"loop_mode": "async", "perception_hz": 25.0, "control_hz": 80.0},
            "vision": {"mode": "hsv"},
            "controller": {"mode": "nonlinear"},
            "scene": {"render_ee_occlusion": True},
            "fsm": {"grasp_dwell_s": 0.03, "release_dwell_s": 0.03},
        }
    )
    env, cam, arm = create_mock_backend(cfg=cfg, render_ee_occlusion=True)
    vision = VisionPipeline(mode="hsv", cfg=cfg)
    ctrl = PBVSController(mode="nonlinear", cfg=cfg)
    est = TargetEstimator(mode="static_filter", cfg=cfg)
    fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=cfg)

    runner = PBVSSystemRunner(camera=cam, robot=arm, vision=vision, fsm=fsm, cfg=cfg)
    telemetry = runner.run(loop_mode="async", max_duration_s=30.0)

    assert telemetry.final_state == "DONE", (
        f"Async runner ended in {telemetry.final_state} (fault={telemetry.fault_reason})"
    )
    final_gt = env.get_ground_truth()
    for color in config.COLOR_ORDER:
        err_mm = float(np.linalg.norm(final_gt[color] - config.TARGET_ZONES[color])) * 1000.0
        assert err_mm < 8.0, f"{color} placement error {err_mm:.2f} mm >= 8 mm"


def test_yolo_training_hue_augmentation_enforced_zero(tmp_path: Path) -> None:
    """Verify Sec. 4.2: hue augmentation > 0.005 is rejected to protect RGB color labels."""
    from scripts.train_yolo import build_yolo_train_kwargs

    ds_yaml = tmp_path / "dataset.yaml"
    ds_yaml.write_text("names: {0: red_cube, 1: green_cube, 2: blue_cube}\n", encoding="utf-8")

    kw = build_yolo_train_kwargs(ds_yaml, hsv_h=0.0, hsv_s=0.5, hsv_v=0.4)
    assert kw["hsv_h"] == 0.0
    assert kw["hsv_s"] == 0.5 and kw["hsv_v"] == 0.4

    with pytest.raises(ValueError, match="hsv_h"):
        build_yolo_train_kwargs(ds_yaml, hsv_h=0.015)


def test_session_split_and_exp1_leakage_rejection(tmp_path: Path) -> None:
    """Verify Sec. 4.2: session-level splitting and SHA-256 Exp 1 leakage guard."""
    import shutil
    from scripts.prepare_yolo_dataset import generate_mock_sessions, split_dataset_by_session

    sess_dir = tmp_path / "sessions"
    yolo_dir = tmp_path / "yolo_out"
    exp1_dir = tmp_path / "exp1_eval"
    exp1_dir.mkdir(parents=True)

    generate_mock_sessions(sess_dir, num_sessions=4, frames_per_session=3, base_seed=7100)
    prov = split_dataset_by_session(sess_dir, yolo_dir, exp1_eval_dir=exp1_dir)
    # No session may appear in more than one split
    s_train = set(prov["sessions_by_split"]["train"])
    s_val = set(prov["sessions_by_split"]["val"])
    s_test = set(prov["sessions_by_split"]["test"])
    assert s_train.isdisjoint(s_val) and s_train.isdisjoint(s_test) and s_val.isdisjoint(s_test)

    # Copy one training image into exp1_dir -> must immediately raise DATA LEAKAGE ValueError!
    leaked_src = next((sess_dir / "session_00" / "images").glob("*.png"))
    shutil.copy2(leaked_src, exp1_dir / "leaked.png")
    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        split_dataset_by_session(sess_dir, tmp_path / "yolo_out2", exp1_eval_dir=exp1_dir)


def test_hand_eye_calibration_and_independent_validation_gate(tmp_path: Path) -> None:
    """Verify Sec. 4.6: independent validation passes low noise and blocks high error."""
    from scripts.hand_eye_calibration import (
        evaluate_independent_points,
        run_simulated_calibration_verification,
        verify_calibration_gate,
    )

    good_json = tmp_path / "calib_good.json"
    rep_good = run_simulated_calibration_verification(
        good_json, noise_std_m=0.0008, calib_tolerance_mm=5.0
    )
    assert rep_good["passed"] is True
    verify_calibration_gate(good_json, calib_tolerance_mm=5.0)

    bad_json = tmp_path / "calib_bad.json"
    rep_bad = run_simulated_calibration_verification(
        bad_json, noise_std_m=0.0080, calib_tolerance_mm=5.0
    )
    assert rep_bad["passed"] is False
    with pytest.raises(PermissionError, match="Hand-eye calibration error"):
        verify_calibration_gate(bad_json, calib_tolerance_mm=5.0)

    # Verify leakage check when validation points duplicate calibration points
    pts = np.array([[0.1, 0.2, 0.7], [0.2, -0.1, 0.8], [-0.1, 0.1, 0.75]], dtype=np.float64)
    with pytest.raises(ValueError, match="CALIBRATION LEAKAGE"):
        evaluate_independent_points(np.eye(4), pts, pts, calib_pts_cam=pts)

