"""
Experiment 4: End-to-End Paired Multi-Cube Sorting (`Baseline` vs. `Proposed`).

Implements pbvs.md Sec. 5 Exp 4:
  - Paired placements (`layout_00` .. `layout_29`), 30 trials per method:
      * `Baseline` = `hsv + sync + linear`
      * `Proposed` = `yolo + async + nonlinear`
  - Optional Mock Ablation (`hsv + async + nonlinear`) when `--include-mock-ablation`
    is requested on machines where YOLO weights are not yet trained, kept strictly
    distinct from `Proposed`.
  - Strict Data Integrity (pbvs.md Sec. 0.5):
      If YOLO weights (`models/yolo_cube_seg.pt`) or `ultralytics` are absent,
      `Proposed (yolo + async + nonlinear)` rows are recorded with blank metrics (`""`)
      and `status="UNEXECUTED"`, NEVER fabricated or replaced by HSV.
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

from adapters import create_mock_backend
import config
from experiments.exp1_perception import _is_yolo_available
from mock_isaac_env import MockIsaacEnv
from pbvs_controller import PBVSController
from plotting_utils import save_grouped_bar_chart
from system_runner import PBVSSystemRunner
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM
from vision_pipeline import VisionPipeline


def generate_paired_layouts(
    num_layouts: int = 30,
    base_seed: int = 4000,
    cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate `num_layouts` deterministic 3-cube workspace placements outside drop zones
    so Baseline and Proposed are evaluated on identical paired initial conditions.
    """
    c = config.CFG if cfg is None else cfg
    table_z = float(c["scene"]["table_z_m"])
    half_s = 0.5 * float(c["scene"]["cube_size_m"])
    zones = {k: np.asarray(v, dtype=np.float64) for k, v in c["scene"]["target_zones"].items()}

    layouts: List[Dict[str, Any]] = []
    for idx in range(int(num_layouts)):
        seed = int(base_seed + idx)
        rng = np.random.default_rng(seed)
        cubes = []
        placed_xy: List[np.ndarray] = []

        for color in ("red", "green", "blue"):
            xy = np.array([0.42, 0.0])
            for _ in range(100):
                cand = np.array([rng.uniform(0.34, 0.51), rng.uniform(-0.18, 0.18)])
                far_from_cubes = all(np.linalg.norm(cand - p) >= 0.085 for p in placed_xy)
                far_from_zones = all(np.linalg.norm(cand - z[:2]) >= 0.085 for z in zones.values())
                if far_from_cubes and far_from_zones:
                    xy = cand
                    break
            placed_xy.append(xy)
            cubes.append(
                {
                    "uid": f"{color}_0",
                    "color": color,
                    "pos": [round(float(xy[0]), 5), round(float(xy[1]), 5), round(table_z + half_s, 5)],
                    "yaw_rad": round(float(rng.uniform(-np.pi / 4.0, np.pi / 4.0)), 5),
                }
            )

        layouts.append({"layout_id": idx, "seed": seed, "cubes": cubes})
    return layouts


def _evaluate_single_layout(
    group_name: str,
    vision_mode: str,
    loop_mode: str,
    control_mode: str,
    layout: Dict[str, Any],
    base_cfg: Dict[str, Any],
    max_duration_s: float = 35.0,
    shared_yolo_model: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    run_cfg = config.load_config(
        overrides={
            "system": {"loop_mode": loop_mode},
            "vision": {"mode": vision_mode},
            "controller": {"mode": control_mode},
            "fsm": {"grasp_dwell_s": 0.02, "release_dwell_s": 0.02},
        }
    )
    seed = int(layout["seed"])
    env = MockIsaacEnv(
        cubes=layout["cubes"],
        rng_seed=seed,
        cfg=run_cfg,
        use_dls_ik=True,
        render_ee_occlusion=True,
    )
    from adapters.mock_adapter import MockCameraAdapter, MockRobotAdapter

    cam = MockCameraAdapter(env=env, cfg=run_cfg, add_noise=True)
    arm = MockRobotAdapter(env=env, cfg=run_cfg)
    vision = VisionPipeline(mode=vision_mode, cfg=run_cfg, yolo_model=shared_yolo_model)
    ctrl = PBVSController(mode=control_mode, cfg=run_cfg)
    est = TargetEstimator(cfg=run_cfg)
    fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=run_cfg)

    runner = PBVSSystemRunner(camera=cam, robot=arm, vision=vision, fsm=fsm, cfg=run_cfg)
    telem = runner.run(loop_mode=loop_mode, max_duration_s=max_duration_s)

    gt_final = env.get_ground_truth()
    zones = {k: np.asarray(v, dtype=np.float64) for k, v in run_cfg["scene"]["target_zones"].items()}
    verify_tol = float(run_cfg["fsm"]["zone_verify_tolerance_m"])

    per_color_err_mm: Dict[str, float] = {}
    all_in_zone = True
    for color in ("red", "green", "blue"):
        err_m = float(np.linalg.norm(gt_final[color][:2] - zones[color][:2]))
        err_3d_mm = float(np.linalg.norm(gt_final[color] - zones[color])) * 1000.0
        per_color_err_mm[color] = round(err_3d_mm, 3)
        if err_m >= verify_tol:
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
        "stack": f"{vision_mode}+{loop_mode}+{control_mode}",
        "layout_id": int(layout["layout_id"]),
        "seed": seed,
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
        "initial_cubes": layout["cubes"],
        "final_gt": {k: v.tolist() for k, v in gt_final.items()},
        "state_sequence": [s.value for s in fsm.state_history],
        "num_control_steps": len(telem.control_timestamps),
    }
    _ = base_cfg
    return row, raw_entry


def run_exp4_e2e(
    output_dir: Path | str,
    num_trials: int = 30,
    base_seed: int = 4000,
    max_duration_s: float = 45.0,
    include_mock_ablation: bool = True,
    resume: bool = False,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute Exp 4 paired end-to-end pick-and-place benchmark."""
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
                "experiment": "Exp4_EndToEnd_Paired_Benchmark",
                "backend": "mock",
                "num_paired_trials": int(num_trials),
                "base_seed": int(base_seed),
                "baseline_definition": "hsv + sync + linear",
                "proposed_definition": "yolo + async + nonlinear",
                "yolo_available": yolo_ready,
                "yolo_status": yolo_status,
                "include_mock_ablation_hsv_async_nonlinear": bool(include_mock_ablation),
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
    if include_mock_ablation:
        specs.append(("Ablation_AsyncNonlinear_HSV", "hsv", "async", "nonlinear"))

    all_trial_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    shared_yolo = None
    if yolo_ready:
        warm_vp = VisionPipeline(mode="yolo", cfg=base_cfg)
        shared_yolo = warm_vp._ensure_yolo_loaded()
        warm_vp.detect(
            np.zeros((480, 640, 3), dtype=np.uint8),
            np.full((480, 640), 0.85, dtype=np.float32),
            config.CAMERA_INTRINSICS,
            config.T_BC_MATRIX,
            0.0,
        )

    for group_name, v_mode, l_mode, c_mode in specs:
        if v_mode == "yolo" and not yolo_ready:
            # Rule 0.5: Leave unexecuted Proposed (yolo+async+nonlinear) strictly blank!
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
                row, raw_entry = _evaluate_single_layout(
                    group_name=group_name,
                    vision_mode=v_mode,
                    loop_mode=l_mode,
                    control_mode=c_mode,
                    layout=lay,
                    base_cfg=base_cfg,
                    max_duration_s=max_duration_s,
                    shared_yolo_model=shared_yolo if v_mode == "yolo" else None,
                )
                with raw_log_path.open("a", encoding="utf-8") as log_f:
                    log_f.write(json.dumps(raw_entry) + "\n")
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
            "label": f"{r['group']} ({r['stack']})",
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
        title=f"Exp 4: Paired End-to-End Pick-and-Place ({num_trials} Layouts, Executed Groups)",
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


if __name__ == "__main__":
    res = run_exp4_e2e(PROJECT_ROOT / "outputs" / "benchmarks" / "exp4_e2e", num_trials=5)
    print(json.dumps(res["summary_rows"], indent=2))
