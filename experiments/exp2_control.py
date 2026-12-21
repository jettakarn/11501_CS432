"""
Experiment 2: Control Law Comparison (`linear` vs. `nonlinear` PBVS).

Implements pbvs.md Sec. 5 Exp 2:
  - Setup: Identical start pose (`p_start`) and fixed target pose (`p_goal`),
    30 paired trials each (`seed_0` .. `seed_29`) with 7-DoF Franka Panda DLS IK,
    shared `v_max`, shared `a_max`, shared convergence threshold (`3.0 mm`),
    1-step sensing/actuation delay, and realistic RGB-D measurement noise.
  - Metrics:
      * Convergence / settling time (s)
      * Overshoot along approach direction (mm)
      * Final steady-state 3D error (mm)
  - Provenance: Saves exact config snapshot, per-trial CSV, raw trajectory JSONL logs,
    and comparative convergence & summary charts.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from mock_isaac_env import MockIsaacEnv
from pbvs_controller import PBVSController
from plotting_utils import save_grouped_bar_chart, save_line_chart
from safety_guard import SafetyGuard


def run_exp2_control(
    output_dir: Path | str,
    num_trials: int = 30,
    base_seed: int = 2000,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Execute 30 paired trials of `linear` vs. `nonlinear` PBVS control in Mock."""
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else copy_cfg(cfg)
    dt = 1.0 / float(base_cfg["system"]["control_hz"])
    tol_m = float(base_cfg["controller"]["pos_tolerance_m"])

    p_start = np.asarray(base_cfg["robot"]["home_ee_pos"], dtype=np.float64).copy()
    # Fixed target cube center in Base frame
    p_goal_true = np.array([0.42, 0.14, 0.025], dtype=np.float64)
    approach_vec = p_goal_true - p_start
    approach_unit = approach_vec / float(np.linalg.norm(approach_vec))

    # Save exact experiment configuration snapshot
    exp_meta = {
        "experiment": "Exp2_Control_Linear_vs_Nonlinear",
        "backend": "mock",
        "num_trials_per_mode": int(num_trials),
        "base_seed": int(base_seed),
        "p_start_m": p_start.tolist(),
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
    perc_stride = max(1, int(round(float(base_cfg["system"]["control_hz"]) / float(base_cfg["system"]["perception_hz"]))))

    for mode in ("linear", "nonlinear"):
        mode_cfg = config.load_config(overrides={"controller": {"mode": mode}})
        raw_log_path = raw_dir / f"exp2_{mode}_trajectories.jsonl"

        with raw_log_path.open("w", encoding="utf-8") as log_f:
            for trial_idx in range(int(num_trials)):
                seed = int(base_seed + trial_idx)
                rng = np.random.default_rng(seed)

                env = MockIsaacEnv(
                    cube_positions={"red": p_goal_true.copy()},
                    ee_init_pos=p_start.copy(),
                    rng_seed=seed,
                    cfg=mode_cfg,
                    use_dls_ik=True,
                )
                ctrl = PBVSController(mode=mode, cfg=mode_cfg)
                safety = SafetyGuard(mode_cfg)

                # Simulate realistic 20 Hz filtered 3D visual measurement noise (~0.6 mm std)
                # and 1-step sensing-to-actuation latency
                p_meas = p_goal_true + rng.normal(0.0, 0.0006, size=3)
                delayed_p_meas = p_meas.copy()

                first_conv_time_s: float | None = None
                max_overshoot_m = 0.0
                times_s: List[float] = []
                err_mm_trace: List[float] = []
                speed_trace: List[float] = []

                for step in range(max_steps):
                    t_s = step * dt
                    ee_cur = env.ee_pos.copy()
                    true_err_m = float(np.linalg.norm(p_goal_true - ee_cur))
                    axial_past_m = float(np.dot(ee_cur - p_goal_true, approach_unit))
                    if axial_past_m > max_overshoot_m:
                        max_overshoot_m = axial_past_m

                    times_s.append(round(t_s, 5))
                    err_mm_trace.append(round(true_err_m * 1000.0, 4))

                    if true_err_m < tol_m and first_conv_time_s is None:
                        first_conv_time_s = t_s

                    # Stop simulation after holding post_conv_hold_s past convergence
                    if first_conv_time_s is not None and (t_s - first_conv_time_s) >= post_conv_hold_s:
                        speed_trace.append(0.0)
                        break

                    if step % perc_stride == 0 and step > 0:
                        delayed_p_meas = p_meas.copy()
                        new_obs = p_goal_true + rng.normal(0.0, 0.0006, size=3)
                        # Low-pass filtered static estimate
                        p_meas = 0.45 * new_obs + 0.55 * p_meas

                    res = ctrl.step(delayed_p_meas, ee_cur, target_yaw=0.25, ee_yaw=env.ee_yaw, dt=dt)
                    safe = safety.filter_command(
                        v_cmd=res["v_cmd"],
                        yaw_rate_cmd=res["yaw_rate"],
                        gripper_closed=False,
                        ee_pos=ee_cur,
                        dt=dt,
                        q_current=env.q,
                    )
                    speed_trace.append(round(float(np.linalg.norm(safe.v_safe)), 5))
                    env.step_ee(safe.v_safe, dt=dt, yaw_rate=safe.yaw_rate_safe, target_yaw=0.25)

                final_err_mm = float(np.linalg.norm(p_goal_true - env.ee_pos)) * 1000.0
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

    # Export per-trial CSV
    trials_csv = out_dir / "exp2_trials.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)

    # Aggregate summary statistics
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

    # Plot 1: Representative error convergence trajectory (Trial 0, Seed 2000)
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
        title="Exp 2: PBVS Position Error Convergence (Mock 7-DoF Panda DLS IK)",
        xlabel="Time (s)",
        ylabel="Euclidean Error ||e_p|| (mm)",
        hline=(tol_m * 1000.0, f"Convergence Threshold ({tol_m * 1000.0:.1f} mm)"),
    )

    # Plot 2: Metric summary bar chart (Convergence time, Overshoot, Final error)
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
        title=f"Exp 2: Linear vs. Nonlinear Control ({num_trials} Paired Trials, Mean +/- Std)",
        ylabel="Metric Value",
    )

    return {
        "summary": summary,
        "trials_csv": str(trials_csv),
        "summary_csv": str(summary_csv),
        "convergence_plot": str(conv_fig),
        "comparison_plot": str(bar_fig),
    }


def copy_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(cfg))


if __name__ == "__main__":
    res = run_exp2_control(config.PROJECT_ROOT / "outputs" / "benchmarks" / "exp2_control")
    print(json.dumps(res["summary"], indent=2))
