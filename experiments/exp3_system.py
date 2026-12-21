"""
Experiment 3: System Architecture Comparison (`sync` vs. `async` Dual-Loop).

Implements pbvs.md Sec. 5 Exp 3:
  - Identical perception and control settings across both `sync` and `async`
  - Measures:
      * Effective Control Frequency (Hz)
      * Control Loop Period Mean & Jitter Std / P95 (ms)
      * Control Step Compute Latency (ms) & Observation-to-Actuation Age (ms)
  - Truthfully logs any trade-offs (e.g., `async` achieves target 80 Hz high-rate control
    with low jitter, while zero-order-hold observation age between 20 Hz frames increases
    by ~0.5 * T_perception compared to frame-locked `sync`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters import create_mock_backend
import config
from pbvs_controller import PBVSController
from plotting_utils import save_grouped_bar_chart, save_line_chart
from system_runner import PBVSSystemRunner
from target_estimator import TargetEstimator
from task_fsm import PickPlaceFSM
from vision_pipeline import VisionPipeline


def run_exp3_system(
    output_dir: Path | str,
    num_trials: int = 5,
    trial_duration_s: float = 6.0,
    vision_mode: str = "hsv",
    control_mode: str = "nonlinear",
    simulated_extra_vision_delay_ms: float = 15.0,
    base_seed: int = 3000,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compare `sync` vs. `async` scheduling under identical perception & control settings.

    Note: `simulated_extra_vision_delay_ms` models realistic RGB-D neural/vision inference
    load (e.g., ~15 ms in addition to frame rendering) identically for both `sync` and `async`.
    """
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else json.loads(json.dumps(cfg))

    with (out_dir / "exp3_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "experiment": "Exp3_System_Sync_vs_Async",
                "num_trials_per_mode": int(num_trials),
                "trial_duration_s": float(trial_duration_s),
                "vision_mode": vision_mode,
                "control_mode": control_mode,
                "simulated_extra_vision_delay_ms": float(simulated_extra_vision_delay_ms),
                "target_control_hz": float(base_cfg["system"]["control_hz"]),
                "target_perception_hz": float(base_cfg["system"]["perception_hz"]),
                "config_snapshot": base_cfg,
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    trial_rows: List[Dict[str, Any]] = []
    rep_dt_traces: Dict[str, Dict[str, List[float]]] = {}

    for loop_mode in ("sync", "async"):
        run_cfg = config.load_config(
            overrides={
                "system": {"loop_mode": loop_mode},
                "vision": {"mode": vision_mode},
                "controller": {"mode": control_mode},
            }
        )
        raw_path = raw_dir / f"exp3_{loop_mode}_telemetry.jsonl"

        with raw_path.open("w", encoding="utf-8") as log_f:
            for t_idx in range(int(num_trials)):
                seed = int(base_seed + t_idx)
                _, cam, arm = create_mock_backend(
                    cfg=run_cfg, rng_seed=seed, add_noise=True, render_ee_occlusion=True
                )
                vision = VisionPipeline(mode=vision_mode, cfg=run_cfg)
                ctrl = PBVSController(mode=control_mode, cfg=run_cfg)
                est = TargetEstimator(cfg=run_cfg)
                fsm = PickPlaceFSM(controller=ctrl, estimator=est, cfg=run_cfg)

                runner = PBVSSystemRunner(
                    camera=cam,
                    robot=arm,
                    vision=vision,
                    fsm=fsm,
                    cfg=run_cfg,
                    simulated_extra_vision_delay_s=float(simulated_extra_vision_delay_ms) / 1000.0,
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
                e2e_p95_ms = float(np.percentile(lat_ms, 95.0)) if lat_ms.size > 0 else 0.0
                infer_mean_ms = float(np.mean(infer_ms)) if infer_ms.size > 0 else 0.0

                row = {
                    "loop_mode": loop_mode,
                    "trial_id": t_idx,
                    "seed": seed,
                    "num_control_steps": int(len(telem.control_timestamps)),
                    "num_perception_frames": int(len(telem.perception_inference_ms)),
                    "control_freq_hz": round(eff_hz, 2),
                    "control_dt_mean_ms": round(mean_dt_ms, 3),
                    "control_jitter_std_ms": round(jitter_std_ms, 3),
                    "control_dt_p95_ms": round(dt_p95_ms, 3),
                    "obs_to_act_latency_mean_ms": round(e2e_mean_ms, 3),
                    "obs_to_act_latency_std_ms": round(e2e_std_ms, 3),
                    "obs_to_act_latency_p95_ms": round(e2e_p95_ms, 3),
                    "vision_infer_mean_ms": round(infer_mean_ms, 3),
                }
                trial_rows.append(row)

                log_f.write(
                    json.dumps(
                        {
                            **row,
                            "control_dt_ms_series": [round(float(x), 3) for x in dt_ms[:300]],
                            "e2e_latency_ms_series": [round(float(x), 3) for x in lat_ms[:300]],
                        }
                    )
                    + "\n"
                )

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

        stats = {
            "num_trials": len(m_rows),
            "control_freq_mean_hz": round(float(np.mean(hz_arr)), 2),
            "control_freq_std_hz": round(float(np.std(hz_arr)), 2),
            "control_dt_mean_ms": round(float(np.mean(dt_arr)), 3),
            "control_jitter_mean_ms": round(float(np.mean(jit_arr)), 3),
            "obs_to_act_latency_mean_ms": round(float(np.mean(lat_arr)), 3),
            "obs_to_act_latency_std_ms": round(float(np.std(lat_arr)), 3),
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
                "label": f"Sync (Mean {summary['sync']['control_freq_mean_hz']:.1f} Hz)",
                "x": rep_dt_traces["sync"]["t"],
                "y": rep_dt_traces["sync"]["dt_ms"],
                "color": (31, 119, 180),
            },
            {
                "label": f"Async (Mean {summary['async']['control_freq_mean_hz']:.1f} Hz)",
                "x": rep_dt_traces["async"]["t"],
                "y": rep_dt_traces["async"]["dt_ms"],
                "color": (214, 39, 40),
            },
        ],
        title="Exp 3: Control Loop Step Period & Jitter (Sync vs. Async)",
        xlabel="Elapsed Wall Time (s)",
        ylabel="Control Step Period dt (ms)",
        hline=(target_dt_ms, f"Target Period ({target_dt_ms:.1f} ms @ {base_cfg['system']['control_hz']:.0f} Hz)"),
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
        title="Exp 3: Synchronous vs. Asynchronous Dual-Loop Timing Metrics",
        ylabel="Value (Hz or ms)",
    )

    return {
        "summary": summary,
        "trials_csv": str(trials_csv),
        "summary_csv": str(summary_csv),
        "period_plot": str(dt_fig),
        "metrics_plot": str(bar_fig),
    }


if __name__ == "__main__":
    res = run_exp3_system(PROJECT_ROOT / "outputs" / "benchmarks" / "exp3_system")
    print(json.dumps(res["summary"], indent=2))
