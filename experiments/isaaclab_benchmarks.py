"""
NVIDIA Isaac Lab Physics Benchmark Suite (Exp 1, Exp 2, Exp 3, Exp 4).

Executes the PBVS benchmark suite inside NVIDIA Isaac Lab with 7-DoF Franka Emika Panda
articulated PD dynamics, rigid-body contact & parallel-jaw friction physics, DLS
`DifferentialIKController`, and `NewtonWarpRenderer` GPU ray-traced RGB-D sensors:
  - Exp 1 (Isaac Lab GPU Captures): `HSV` vs. `YOLO` across `normal`, `bright`, `shadow`, `clutter`
  - Exp 2 (Isaac Lab PD Dynamics): `linear` vs. `nonlinear` PBVS (30 paired trials, measuring
           actual second-order PD overshoot, convergence time, and steady-state error)
  - Exp 3 (Isaac Lab Dual-Loop): `sync` vs. `async` scheduling timing, jitter, and latency
  - Exp 4 (Isaac Lab Contact E2E): `Baseline (hsv+sync+linear)` vs. `Proposed (yolo+async+nonlinear)`
           across paired 3-cube layouts with true grasp/contact failure modes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from experiments.exp1_perception import _is_yolo_available, run_exp1_perception
from experiments.exp4_e2e import generate_paired_layouts
from kinematics import FrankaPandaKinematics
from pbvs_controller import PBVSController
from plotting_utils import save_grouped_bar_chart, save_line_chart
from scripts.run_isaaclab import IsaacLabSimBridge, launch_isaaclab_pbvs_context
from system_runner import PBVSSystemRunner
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM
from vision_pipeline import VisionPipeline


def _warmup_vision_if_needed(vision: VisionPipeline) -> None:
    """Warm up neural weights once prior to timed trials so disk load is not billed to trial 0."""
    if vision.mode == "yolo":
        dummy_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_depth = np.full((480, 640), 0.85, dtype=np.float32)
        vision.detect(
            rgb=dummy_rgb,
            depth=dummy_depth,
            K=config.CAMERA_INTRINSICS,
            T_BC=config.T_BC_MATRIX,
            timestamp=0.0,
        )


def run_isaaclab_exp2_control(
    bridge: IsaacLabSimBridge,
    arm_adapter: Any,
    output_dir: Path | str,
    num_trials: int = 30,
    base_seed: int = 2000,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute 30 paired trials of `linear` vs. `nonlinear` PBVS control in Isaac Lab
    with full 7-DoF Panda PD actuator dynamics and DLS `DifferentialIKController`.
    """
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else json.loads(json.dumps(cfg))
    dt = 1.0 / float(base_cfg["system"]["control_hz"])
    tol_m = float(base_cfg["controller"]["pos_tolerance_m"])

    p_start_nominal = np.asarray(base_cfg["robot"]["home_ee_pos"], dtype=np.float64).copy()
    kin = FrankaPandaKinematics()
    q_start = kin.solve_ik_pose(p_start_nominal, 0.0)
    # Use a hover target 2.5 cm above table without colliding cube rigid body so pure PD control overshoot is unobstructed
    p_goal_true = np.array([0.42, 0.14, 0.045], dtype=np.float64)

    bridge.reset_scene(cubes=[], q_arm=q_start, settle_steps=25)
    arm_adapter.sync_commanded_joints()
    p_start_actual = arm_adapter.get_state().ee_pos.copy()
    approach_vec = p_goal_true - p_start_actual
    approach_unit = approach_vec / float(np.linalg.norm(approach_vec))

    exp_meta = {
        "experiment": "Exp2_Control_Linear_vs_Nonlinear_IsaacLab",
        "backend": "isaaclab_newton_mjwarp",
        "num_trials_per_mode": int(num_trials),
        "base_seed": int(base_seed),
        "p_start_m": [round(float(x), 5) for x in p_start_actual],
        "p_goal_m": p_goal_true.tolist(),
        "dt_s": dt,
        "pos_tolerance_m": tol_m,
        "shared_v_max_m_s": float(base_cfg["controller"]["v_max_m_s"]),
        "shared_a_max_m_s2": float(base_cfg["controller"]["a_max_m_s2"]),
        "kp": float(base_cfg["controller"]["kp"]),
        "k_nl": float(base_cfg["controller"]["k_nl"]),
        "delta": float(base_cfg["controller"]["delta"]),
        "config_snapshot": base_cfg,
    }
    with (out_dir / "exp2_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(exp_meta, f, sort_keys=False, allow_unicode=True)

    trial_rows: List[Dict[str, Any]] = []
    rep_curves: Dict[str, Dict[str, List[float]]] = {}

    max_sim_time_s = 6.0
    post_conv_hold_s = 0.50
    max_steps = int(round(max_sim_time_s / dt))
    perc_stride = max(
        1,
        int(round(float(base_cfg["system"]["control_hz"]) / float(base_cfg["system"]["perception_hz"]))),
    )

    for mode in ("linear", "nonlinear"):
        mode_cfg = config.load_config(overrides={"controller": {"mode": mode}})
        raw_log_path = raw_dir / f"exp2_{mode}_trajectories.jsonl"

        with raw_log_path.open("w", encoding="utf-8") as log_f:
            for trial_idx in range(int(num_trials)):
                seed = int(base_seed + trial_idx)
                rng = np.random.default_rng(seed)

                bridge.reset_scene(cubes=[], q_arm=q_start, settle_steps=20)
                arm_adapter.safety.reset()
                arm_adapter.diff_ik.reset()
                arm_adapter.sync_commanded_joints()

                ctrl = PBVSController(mode=mode, cfg=mode_cfg)
                p_meas = p_goal_true + rng.normal(0.0, 0.0006, size=3)
                delayed_p_meas = p_meas.copy()

                first_conv_time_s: float | None = None
                max_overshoot_m = 0.0
                times_s: List[float] = []
                err_mm_trace: List[float] = []
                speed_trace: List[float] = []

                for step in range(max_steps):
                    t_s = step * dt
                    r_state = arm_adapter.get_state()
                    ee_cur = r_state.ee_pos.copy()
                    true_err_m = float(np.linalg.norm(p_goal_true - ee_cur))
                    axial_past_m = float(np.dot(ee_cur - p_goal_true, approach_unit))
                    if axial_past_m > max_overshoot_m:
                        max_overshoot_m = axial_past_m

                    times_s.append(round(t_s, 5))
                    err_mm_trace.append(round(true_err_m * 1000.0, 4))

                    if true_err_m < tol_m and first_conv_time_s is None:
                        first_conv_time_s = t_s

                    if first_conv_time_s is not None and (t_s - first_conv_time_s) >= post_conv_hold_s:
                        speed_trace.append(0.0)
                        break

                    if step % perc_stride == 0 and step > 0:
                        delayed_p_meas = p_meas.copy()
                        new_obs = p_goal_true + rng.normal(0.0, 0.0006, size=3)
                        p_meas = 0.45 * new_obs + 0.55 * p_meas

                    res = ctrl.step(
                        delayed_p_meas, ee_cur, target_yaw=0.25, ee_yaw=r_state.ee_yaw, dt=dt
                    )
                    safe = arm_adapter.send_velocity_command(
                        v_cmd=res["v_cmd"],
                        yaw_rate_cmd=res["yaw_rate"],
                        gripper_closed=False,
                        dt=dt,
                        target_yaw=0.25,
                    )
                    speed_trace.append(round(float(np.linalg.norm(safe.v_safe)), 5))

                final_ee = arm_adapter.get_state().ee_pos
                final_err_mm = float(np.linalg.norm(p_goal_true - final_ee)) * 1000.0
                overshoot_mm = max(0.0, max_overshoot_m * 1000.0)
                conv_s = float(first_conv_time_s) if first_conv_time_s is not None else max_sim_time_s
                converged = first_conv_time_s is not None

                row = {
                    "mode": mode,
                    "trial_id": trial_idx,
                    "seed": seed,
                    "converged": converged,
                    "convergence_time_s": round(conv_s, 4),
                    "overshoot_mm": round(overshoot_mm, 4),
                    "final_error_mm": round(final_err_mm, 4),
                }
                trial_rows.append(row)
                log_f.write(
                    json.dumps(
                        {
                            **row,
                            "times_s": times_s,
                            "error_norm_mm": err_mm_trace,
                            "speed_m_s": speed_trace,
                        }
                    )
                    + "\n"
                )
                if trial_idx == 0:
                    rep_curves[mode] = {"t": times_s, "err_mm": err_mm_trace}

    trials_csv = out_dir / "exp2_trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    summary: Dict[str, Dict[str, float]] = {}
    summary_rows: List[Dict[str, Any]] = []
    for mode in ("linear", "nonlinear"):
        m_rows = [r for r in trial_rows if r["mode"] == mode]
        conv_times = np.array([r["convergence_time_s"] for r in m_rows], dtype=np.float64)
        overshoots = np.array([r["overshoot_mm"] for r in m_rows], dtype=np.float64)
        final_errs = np.array([r["final_error_mm"] for r in m_rows], dtype=np.float64)
        conv_rate = float(np.mean([1.0 if r["converged"] else 0.0 for r in m_rows])) * 100.0

        stats = {
            "num_trials": len(m_rows),
            "convergence_rate_pct": round(conv_rate, 2),
            "conv_time_mean_s": round(float(np.mean(conv_times)), 4),
            "conv_time_std_s": round(float(np.std(conv_times)), 4),
            "overshoot_mean_mm": round(float(np.mean(overshoots)), 4),
            "overshoot_std_mm": round(float(np.std(overshoots)), 4),
            "overshoot_max_mm": round(float(np.max(overshoots)), 4),
            "final_error_mean_mm": round(float(np.mean(final_errs)), 4),
            "final_error_std_mm": round(float(np.std(final_errs)), 4),
        }
        summary[mode] = stats
        summary_rows.append({"mode": mode, **stats})

    summary_csv = out_dir / "exp2_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    conv_fig = save_line_chart(
        save_path=out_dir / "exp2_convergence_curve.png",
        series=[
            {
                "label": f"Linear (Kp={base_cfg['controller']['kp']})",
                "x": rep_curves["linear"]["t"],
                "y": rep_curves["linear"]["err_mm"],
                "color": (31, 119, 180),
            },
            {
                "label": (
                    f"Nonlinear (Kp={base_cfg['controller']['kp']}, "
                    f"Knl={base_cfg['controller']['k_nl']}, d={base_cfg['controller']['delta']})"
                ),
                "x": rep_curves["nonlinear"]["t"],
                "y": rep_curves["nonlinear"]["err_mm"],
                "color": (214, 39, 40),
            },
        ],
        title="Exp 2 (Isaac Lab): PBVS Position Error Convergence (7-DoF Panda PD + DLS IK)",
        xlabel="Time (s)",
        ylabel="Euclidean Error ||e_p|| (mm)",
        hline=(tol_m * 1000.0, f"Convergence Threshold ({tol_m * 1000.0:.1f} mm)"),
    )

    bar_fig = save_grouped_bar_chart(
        save_path=out_dir / "exp2_metrics_comparison.png",
        categories=["Conv. Time (s)", "Overshoot (mm)", "Final Error (mm)"],
        groups=[
            {
                "label": "Linear (Baseline)",
                "means": [
                    summary["linear"]["conv_time_mean_s"],
                    summary["linear"]["overshoot_mean_mm"],
                    summary["linear"]["final_error_mean_mm"],
                ],
                "stds": [
                    summary["linear"]["conv_time_std_s"],
                    summary["linear"]["overshoot_std_mm"],
                    summary["linear"]["final_error_std_mm"],
                ],
                "color": (31, 119, 180),
            },
            {
                "label": "Nonlinear (Proposed)",
                "means": [
                    summary["nonlinear"]["conv_time_mean_s"],
                    summary["nonlinear"]["overshoot_mean_mm"],
                    summary["nonlinear"]["final_error_mean_mm"],
                ],
                "stds": [
                    summary["nonlinear"]["conv_time_std_s"],
                    summary["nonlinear"]["overshoot_std_mm"],
                    summary["nonlinear"]["final_error_std_mm"],
                ],
                "color": (214, 39, 40),
            },
        ],
        title=f"Exp 2 (Isaac Lab): Linear vs. Nonlinear ({num_trials} Paired Trials, PD Dynamics)",
        ylabel="Metric Value",
    )

    return {
        "summary": summary,
        "trials_csv": str(trials_csv),
        "summary_csv": str(summary_csv),
        "convergence_plot": str(conv_fig),
        "comparison_plot": str(bar_fig),
    }


def run_isaaclab_exp3_system(
    bridge: IsaacLabSimBridge,
    cam_adapter: Any,
    arm_adapter: Any,
    output_dir: Path | str,
    num_trials: int = 5,
    trial_duration_s: float = 6.0,
    vision_mode: str = "yolo",
    control_mode: str = "nonlinear",
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare `sync` vs. `async` dual-loop timing in Isaac Lab with GPU vision inference."""
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else json.loads(json.dumps(cfg))
    yolo_ok, _ = _is_yolo_available(base_cfg)
    eff_vision_mode = vision_mode if (vision_mode != "yolo" or yolo_ok) else "hsv"

    with (out_dir / "exp3_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "experiment": "Exp3_System_Sync_vs_Async_IsaacLab",
                "backend": "isaaclab_newton_mjwarp",
                "num_trials_per_mode": int(num_trials),
                "trial_duration_s": float(trial_duration_s),
                "vision_mode": eff_vision_mode,
                "control_mode": control_mode,
                "config_snapshot": base_cfg,
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    vision = VisionPipeline(mode=eff_vision_mode, cfg=base_cfg)
    _warmup_vision_if_needed(vision)

    trial_rows: List[Dict[str, Any]] = []
    rep_dt_traces: Dict[str, Dict[str, List[float]]] = {}

    for loop_mode in ("sync", "async"):
        run_cfg = config.load_config(
            overrides={
                "system": {"backend": "isaaclab", "loop_mode": loop_mode},
                "vision": {"mode": eff_vision_mode},
                "controller": {"mode": control_mode},
                "estimator": {"max_occlusion_time_s": 3.20},
                "fsm": {"grasp_dwell_s": 0.25, "release_dwell_s": 0.20},
            }
        )
        raw_path = raw_dir / f"exp3_{loop_mode}_telemetry.jsonl"
        with raw_path.open("w", encoding="utf-8") as log_f:
            for t_idx in range(int(num_trials)):
                arm_adapter.reset()
                ctrl = PBVSController(mode=control_mode, cfg=run_cfg)
                est = TargetEstimator(cfg=run_cfg)
                fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=run_cfg)
                runner = PBVSSystemRunner(
                    camera=cam_adapter, robot=arm_adapter, vision=vision, fsm=fsm, cfg=run_cfg
                )
                telem = runner.run(loop_mode=loop_mode, max_duration_s=float(trial_duration_s))

                dt_ms = np.asarray(telem.control_dt_s, dtype=np.float64) * 1000.0
                lat_ms = np.asarray(telem.e2e_latency_ms, dtype=np.float64)
                infer_ms = np.asarray(telem.perception_inference_ms, dtype=np.float64)

                mean_dt_ms = float(np.mean(dt_ms)) if dt_ms.size > 0 else 0.0
                eff_hz = (1000.0 / mean_dt_ms) if mean_dt_ms > 1e-6 else 0.0
                jitter_std_ms = float(np.std(dt_ms)) if dt_ms.size > 0 else 0.0
                dt_p95_ms = float(np.percentile(dt_ms, 95.0)) if dt_ms.size > 0 else 0.0
                e2e_mean_ms = float(np.mean(lat_ms)) if lat_ms.size > 0 else 0.0
                e2e_std_ms = float(np.std(lat_ms)) if lat_ms.size > 0 else 0.0
                infer_mean_ms = float(np.mean(infer_ms)) if infer_ms.size > 0 else 0.0

                row = {
                    "loop_mode": loop_mode,
                    "trial_id": t_idx,
                    "vision_mode": eff_vision_mode,
                    "num_control_steps": int(len(telem.control_timestamps)),
                    "num_perception_frames": int(len(telem.perception_inference_ms)),
                    "control_freq_hz": round(eff_hz, 2),
                    "control_dt_mean_ms": round(mean_dt_ms, 3),
                    "control_jitter_std_ms": round(jitter_std_ms, 3),
                    "control_dt_p95_ms": round(dt_p95_ms, 3),
                    "obs_to_act_latency_mean_ms": round(e2e_mean_ms, 3),
                    "obs_to_act_latency_std_ms": round(e2e_std_ms, 3),
                    "vision_infer_mean_ms": round(infer_mean_ms, 3),
                }
                trial_rows.append(row)
                log_f.write(json.dumps(row) + "\n")

                if t_idx == 0 and dt_ms.size > 0:
                    rep_dt_traces[loop_mode] = {
                        "t": [round(float(x), 4) for x in telem.control_timestamps[1 : len(dt_ms) + 1]],
                        "dt_ms": [round(float(x), 3) for x in dt_ms],
                    }

    trials_csv = out_dir / "exp3_trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    summary: Dict[str, Dict[str, float]] = {}
    summary_rows: List[Dict[str, Any]] = []
    for loop_mode in ("sync", "async"):
        m_rows = [r for r in trial_rows if r["loop_mode"] == loop_mode]
        hz_arr = np.array([r["control_freq_hz"] for r in m_rows], dtype=np.float64)
        jit_arr = np.array([r["control_jitter_std_ms"] for r in m_rows], dtype=np.float64)
        dt_arr = np.array([r["control_dt_mean_ms"] for r in m_rows], dtype=np.float64)
        lat_arr = np.array([r["obs_to_act_latency_mean_ms"] for r in m_rows], dtype=np.float64)
        inf_arr = np.array([r["vision_infer_mean_ms"] for r in m_rows], dtype=np.float64)

        stats = {
            "num_trials": len(m_rows),
            "control_freq_mean_hz": round(float(np.mean(hz_arr)), 2),
            "control_freq_std_hz": round(float(np.std(hz_arr)), 2),
            "control_dt_mean_ms": round(float(np.mean(dt_arr)), 3),
            "control_jitter_mean_ms": round(float(np.mean(jit_arr)), 3),
            "obs_to_act_latency_mean_ms": round(float(np.mean(lat_arr)), 3),
            "obs_to_act_latency_std_ms": round(float(np.std(lat_arr)), 3),
            "vision_infer_mean_ms": round(float(np.mean(inf_arr)), 3),
        }
        summary[loop_mode] = stats
        summary_rows.append({"loop_mode": loop_mode, **stats})

    summary_csv = out_dir / "exp3_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    target_dt_ms = 1000.0 / float(base_cfg["system"]["control_hz"])
    dt_fig = save_line_chart(
        save_path=out_dir / "exp3_control_period_trace.png",
        series=[
            {
                "label": f"Sync ({summary['sync']['control_freq_mean_hz']:.1f} Hz)",
                "x": rep_dt_traces["sync"]["t"],
                "y": rep_dt_traces["sync"]["dt_ms"],
                "color": (31, 119, 180),
            },
            {
                "label": f"Async ({summary['async']['control_freq_mean_hz']:.1f} Hz)",
                "x": rep_dt_traces["async"]["t"],
                "y": rep_dt_traces["async"]["dt_ms"],
                "color": (214, 39, 40),
            },
        ],
        title=f"Exp 3 (Isaac Lab, {eff_vision_mode.upper()}): Control Step Period & Jitter",
        xlabel="Elapsed Wall Time (s)",
        ylabel="Control Step Period dt (ms)",
        hline=(target_dt_ms, f"Target Period ({target_dt_ms:.1f} ms)"),
    )

    bar_fig = save_grouped_bar_chart(
        save_path=out_dir / "exp3_system_metrics.png",
        categories=["Control Freq (Hz)", "Step Period (ms)", "Jitter Std (ms)", "Obs-to-Act Age (ms)"],
        groups=[
            {
                "label": "Sync Loop",
                "means": [
                    summary["sync"]["control_freq_mean_hz"],
                    summary["sync"]["control_dt_mean_ms"],
                    summary["sync"]["control_jitter_mean_ms"],
                    summary["sync"]["obs_to_act_latency_mean_ms"],
                ],
                "color": (31, 119, 180),
            },
            {
                "label": "Async Dual-Loop",
                "means": [
                    summary["async"]["control_freq_mean_hz"],
                    summary["async"]["control_dt_mean_ms"],
                    summary["async"]["control_jitter_mean_ms"],
                    summary["async"]["obs_to_act_latency_mean_ms"],
                ],
                "color": (214, 39, 40),
            },
        ],
        title=f"Exp 3 (Isaac Lab, {eff_vision_mode.upper()}): Sync vs. Async Timing Metrics",
        ylabel="Value (Hz or ms)",
    )

    return {
        "summary": summary,
        "trials_csv": str(trials_csv),
        "summary_csv": str(summary_csv),
        "period_plot": str(dt_fig),
        "metrics_plot": str(bar_fig),
    }


def run_isaaclab_exp4_e2e(
    bridge: IsaacLabSimBridge,
    cam_adapter: Any,
    arm_adapter: Any,
    output_dir: Path | str,
    num_trials: int = 30,
    base_seed: int = 4000,
    max_duration_s: float = 55.0,
    resume: bool = True,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute Exp 4 paired end-to-end 3-cube sorting in Isaac Lab rigid-body contact physics
    (`Baseline: hsv+sync+linear` vs. `Proposed: yolo+async+nonlinear`).
    """
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else json.loads(json.dumps(cfg))
    layouts = generate_paired_layouts(num_layouts=num_trials, base_seed=base_seed, cfg=base_cfg)
    (out_dir / "exp4_paired_layouts.json").write_text(
        json.dumps(layouts, indent=2), encoding="utf-8"
    )

    yolo_ready, yolo_status = _is_yolo_available(base_cfg)
    with (out_dir / "exp4_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "experiment": "Exp4_EndToEnd_Paired_Benchmark_IsaacLab",
                "backend": "isaaclab_newton_mjwarp",
                "num_paired_trials": int(num_trials),
                "base_seed": int(base_seed),
                "max_duration_s": float(max_duration_s),
                "baseline_definition": "hsv + sync + linear",
                "proposed_definition": "yolo + async + nonlinear",
                "yolo_available": yolo_ready,
                "yolo_status": yolo_status,
                "config_snapshot": base_cfg,
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    specs: List[Tuple[str, str, str, str]] = [
        ("Baseline", "hsv", "sync", "linear"),
        ("Proposed", "yolo", "async", "nonlinear"),
    ]

    zones = {k: np.asarray(v, dtype=np.float64) for k, v in base_cfg["scene"]["target_zones"].items()}
    verify_tol = float(base_cfg["fsm"]["zone_verify_tolerance_m"])

    all_trial_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for group_name, v_mode, l_mode, c_mode in specs:
        if v_mode == "yolo" and not yolo_ready:
            for lay in layouts:
                all_trial_rows.append(
                    {
                        "group": group_name,
                        "stack": f"{v_mode}+{l_mode}+{c_mode}",
                        "layout_id": int(lay["layout_id"]),
                        "seed": int(lay["seed"]),
                        "status": f"UNEXECUTED ({yolo_status})",
                        "success": "",
                        "cycle_time_s": "",
                        "placement_error_mean_mm": "",
                        "red_error_mm": "",
                        "green_error_mm": "",
                        "blue_error_mm": "",
                        "retries": "",
                        "failure_reason": "",
                    }
                )
            summary_rows.append(
                {
                    "group": group_name,
                    "stack": f"{v_mode}+{l_mode}+{c_mode}",
                    "status": f"UNEXECUTED ({yolo_status})",
                    "success_count": "",
                    "total_trials": int(num_trials),
                    "success_rate_pct": "",
                    "cycle_time_mean_s": "",
                    "cycle_time_std_s": "",
                    "placement_error_mean_mm": "",
                    "placement_error_std_mm": "",
                    "failure_breakdown": "",
                }
            )
            continue

        run_cfg = config.load_config(
            overrides={
                "system": {"backend": "isaaclab", "loop_mode": l_mode},
                "vision": {"mode": v_mode},
                "controller": {"mode": c_mode},
                "estimator": {"max_occlusion_time_s": 3.20},
                "fsm": {"grasp_dwell_s": 0.25, "release_dwell_s": 0.20},
            }
        )
        vision = VisionPipeline(mode=v_mode, cfg=run_cfg)
        _warmup_vision_if_needed(vision)

        raw_log_path = raw_dir / f"exp4_{group_name.lower()}.jsonl"
        existing_by_id: Dict[int, Dict[str, Any]] = {}
        if resume and raw_log_path.exists():
            for line in raw_log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    existing_by_id[int(entry["layout_id"])] = entry
                except (ValueError, KeyError):
                    continue

        row_keys = (
            "group",
            "stack",
            "layout_id",
            "seed",
            "status",
            "success",
            "cycle_time_s",
            "placement_error_mean_mm",
            "red_error_mm",
            "green_error_mm",
            "blue_error_mm",
            "retries",
            "failure_reason",
        )
        grp_rows: List[Dict[str, Any]] = []
        rewritten_entries: List[Dict[str, Any]] = []

        for lay in layouts:
            lid = int(lay["layout_id"])
            if lid in existing_by_id:
                raw_entry = existing_by_id[lid]
                row = {k: raw_entry[k] for k in row_keys}
            else:
                bridge.reset_scene(cubes=lay["cubes"], settle_steps=20)
                arm_adapter._is_fault = False
                arm_adapter._fault_reason = ""
                arm_adapter._gripper_closed = False
                arm_adapter.safety.reset()
                arm_adapter.diff_ik.reset()
                arm_adapter.sync_commanded_joints()

                ctrl = PBVSController(mode=c_mode, cfg=run_cfg)
                est = TargetEstimator(cfg=run_cfg)
                fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=run_cfg)
                runner = PBVSSystemRunner(
                    camera=cam_adapter, robot=arm_adapter, vision=vision, fsm=fsm, cfg=run_cfg
                )
                sim_t0 = bridge.sim_time_s
                telem = runner.run(loop_mode=l_mode, max_duration_s=float(max_duration_s))
                sim_elapsed_s = bridge.sim_time_s - sim_t0

                gt_final = bridge.get_ground_truth()
                per_color_err_mm: Dict[str, float] = {}
                all_in_zone = True
                for color in ("red", "green", "blue"):
                    err_xy_m = float(np.linalg.norm(gt_final[color][:2] - zones[color][:2]))
                    err_3d_mm = float(np.linalg.norm(gt_final[color] - zones[color])) * 1000.0
                    per_color_err_mm[color] = round(err_3d_mm, 3)
                    if err_xy_m >= verify_tol:
                        all_in_zone = False

                success = bool(telem.final_state == "DONE" and all_in_zone)
                mean_place_err_mm = float(np.mean(list(per_color_err_mm.values())))

                if success:
                    fail_reason = ""
                elif telem.fault_reason:
                    fail_reason = telem.fault_reason
                elif telem.final_state != "DONE":
                    fail_reason = f"timeout_in_{telem.final_state}"
                else:
                    fail_reason = "placement_outside_zone_tolerance"

                row = {
                    "group": group_name,
                    "stack": f"{v_mode}+{l_mode}+{c_mode}",
                    "layout_id": lid,
                    "seed": int(lay["seed"]),
                    "status": "EXECUTED",
                    "success": success,
                    "cycle_time_s": round(float(telem.total_time_s), 3),
                    "placement_error_mean_mm": round(mean_place_err_mm, 3),
                    "red_error_mm": per_color_err_mm["red"],
                    "green_error_mm": per_color_err_mm["green"],
                    "blue_error_mm": per_color_err_mm["blue"],
                    "retries": int(telem.total_retries),
                    "failure_reason": fail_reason,
                }
                raw_entry = {
                    **row,
                    "initial_cubes": lay["cubes"],
                    "final_gt": {k: v.tolist() for k, v in gt_final.items()},
                    "state_sequence": [s.value for s in fsm.state_history],
                    "num_control_steps": len(telem.control_timestamps),
                    "sim_time_s": round(sim_elapsed_s, 3),
                    "control_dt_mean_ms": round(float(np.mean(telem.control_dt_s)) * 1000.0, 3)
                    if telem.control_dt_s
                    else None,
                }
                with raw_log_path.open("a", encoding="utf-8") as log_f:
                    log_f.write(json.dumps(raw_entry) + "\n")
                print(
                    f"  [IsaacLab Exp4] {group_name} layout={lid:02d}/{num_trials:02d}: "
                    f"success={success}, time={row['cycle_time_s']:.2f}s, "
                    f"err={row['placement_error_mean_mm']:.2f}mm, retries={row['retries']}"
                    + (f" ({fail_reason})" if fail_reason else ""),
                    flush=True,
                )

            grp_rows.append(row)
            all_trial_rows.append(row)
            rewritten_entries.append(raw_entry)

        with raw_log_path.open("w", encoding="utf-8") as log_f:
            for entry in rewritten_entries:
                log_f.write(json.dumps(entry) + "\n")

        succ_rows = [r for r in grp_rows if r["success"] is True]
        n_succ = len(succ_rows)
        cyc_arr = np.array(
            [r["cycle_time_s"] for r in (succ_rows if succ_rows else grp_rows)], dtype=np.float64
        )
        err_arr = np.array(
            [r["placement_error_mean_mm"] for r in (succ_rows if succ_rows else grp_rows)],
            dtype=np.float64,
        )
        fail_counts: Dict[str, int] = {}
        for r in grp_rows:
            if not r["success"]:
                reason = str(r["failure_reason"] or "unknown")
                fail_counts[reason] = fail_counts.get(reason, 0) + 1

        summary_rows.append(
            {
                "group": group_name,
                "stack": f"{v_mode}+{l_mode}+{c_mode}",
                "status": "EXECUTED",
                "success_count": n_succ,
                "total_trials": len(grp_rows),
                "success_rate_pct": round((n_succ / max(1, len(grp_rows))) * 100.0, 2),
                "cycle_time_mean_s": round(float(np.mean(cyc_arr)), 3),
                "cycle_time_std_s": round(float(np.std(cyc_arr)), 3),
                "placement_error_mean_mm": round(float(np.mean(err_arr)), 3),
                "placement_error_std_mm": round(float(np.std(err_arr)), 3),
                "failure_breakdown": json.dumps(fail_counts) if fail_counts else "none",
            }
        )

    trials_csv = out_dir / "exp4_trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trial_rows)

    summary_csv = out_dir / "exp4_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    executed_summaries = [r for r in summary_rows if r["status"] == "EXECUTED"]
    chart_groups = [
        {
            "label": f"{r['group']} ({r['stack']}, {r['success_rate_pct']:.0f}% succ)",
            "means": [
                float(r["cycle_time_mean_s"]),
                float(r["placement_error_mean_mm"]),
            ],
            "stds": [
                float(r["cycle_time_std_s"]),
                float(r["placement_error_std_mm"]),
            ],
        }
        for r in executed_summaries
    ]
    fig_path = save_grouped_bar_chart(
        save_path=out_dir / "exp4_e2e_comparison.png",
        categories=["Cycle Time (s)", "Placement Error (mm)"],
        groups=chart_groups,
        title=f"Exp 4 (Isaac Lab Physics): Paired End-to-End Sorting ({num_trials} Layouts)",
        ylabel="Value",
    )

    return {
        "yolo_available": yolo_ready,
        "yolo_status": yolo_status,
        "summary_rows": summary_rows,
        "trials_csv": str(trials_csv),
        "summary_csv": str(summary_csv),
        "plot": str(fig_path),
    }


def run_all_isaaclab_benchmarks(
    output_root: Path | str,
    selected_exps: set[str],
    exp1_frames: int = 30,
    exp2_trials: int = 30,
    exp3_trials: int = 5,
    exp3_duration: float = 6.0,
    exp4_trials: int = 30,
    exp4_base_seed: int = 4000,
    exp4_max_duration: float = 55.0,
    resume: bool = True,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run selected Isaac Lab benchmarks within a single persistent simulation session."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    base_cfg = config.load_config() if cfg is None else cfg
    run_all = "all" in selected_exps
    results: Dict[str, Any] = {}

    if run_all or "exp1" in selected_exps:
        print("=== [IsaacLab] Running Exp 1: Perception on Isaac Lab GPU Captures ===")
        results["exp1"] = run_exp1_perception(
            output_dir=out_root / "exp1_perception",
            eval_dataset_dir=PROJECT_ROOT / "data" / "exp1_isaaclab_eval",
            frames_per_condition=exp1_frames,
            cfg=base_cfg,
        )

    need_sim = run_all or bool(selected_exps & {"exp2", "exp3", "exp4"})
    if need_sim:
        with launch_isaaclab_pbvs_context(cfg=base_cfg, headless=True) as (
            bridge,
            cam_adapter,
            arm_adapter,
        ):
            if run_all or "exp2" in selected_exps:
                print("=== [IsaacLab] Running Exp 2: Control with 7-DoF Panda PD Dynamics ===")
                results["exp2"] = run_isaaclab_exp2_control(
                    bridge=bridge,
                    arm_adapter=arm_adapter,
                    output_dir=out_root / "exp2_control",
                    num_trials=exp2_trials,
                    cfg=base_cfg,
                )

            if run_all or "exp3" in selected_exps:
                print("=== [IsaacLab] Running Exp 3: Sync vs. Async Dual-Loop Timing ===")
                results["exp3"] = run_isaaclab_exp3_system(
                    bridge=bridge,
                    cam_adapter=cam_adapter,
                    arm_adapter=arm_adapter,
                    output_dir=out_root / "exp3_system",
                    num_trials=exp3_trials,
                    trial_duration_s=exp3_duration,
                    cfg=base_cfg,
                )

            if run_all or "exp4" in selected_exps:
                print("=== [IsaacLab] Running Exp 4: Paired End-to-End Contact Sorting ===")
                results["exp4"] = run_isaaclab_exp4_e2e(
                    bridge=bridge,
                    cam_adapter=cam_adapter,
                    arm_adapter=arm_adapter,
                    output_dir=out_root / "exp4_e2e",
                    num_trials=exp4_trials,
                    base_seed=exp4_base_seed,
                    max_duration_s=exp4_max_duration,
                    resume=resume,
                    cfg=base_cfg,
                )

    manifest_out = out_root / "benchmark_summary.json"
    # Merge so that running a subset of experiments keeps the other experiments' entries
    if manifest_out.exists():
        results = {**json.loads(manifest_out.read_text(encoding="utf-8")), **results}
    manifest_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[IsaacLab] Benchmark execution complete. Summary saved to: {manifest_out}")
    return results
