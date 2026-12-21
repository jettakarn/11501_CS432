"""
Experiment 1: Offline Perception Evaluation (`HSV` vs. `YOLO`, pbvs.md Sec. 5 Exp 1).

Evaluates on the exact same offline RGB-D image set across 4 required conditions:
  - `normal`  (>= 30 frames)
  - `bright`  (>= 30 frames)
  - `shadow`  (>= 30 frames)
  - `clutter` (>= 30 frames)

Metrics per condition and overall:
  - Detection Rate / Recall (%)
  - False Positive Rate (%)
  - Color Classification Accuracy (%)
  - 3D Localization Error (mm, mean & std)
  - Inference Latency (ms, mean & std)

Strict Data Integrity (pbvs.md Sec. 0.5):
  When `ultralytics` or trained YOLO weights (`models/yolo_cube_seg.pt`) are absent
  (e.g., on the offline Mock machine prior to RTX 3070 training), YOLO metrics are
  left strictly blank (`""` in CSV, `None` in JSON) — NEVER fabricated or substituted.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from plotting_utils import save_grouped_bar_chart
from scripts.prepare_yolo_dataset import generate_exp1_eval_dataset
from vision_pipeline import Detection, VisionPipeline


CONDITIONS: Tuple[str, ...] = ("normal", "bright", "shadow", "clutter")


def _match_detections_to_gt(
    preds: List[Detection],
    gts: List[Dict[str, Any]],
    match_radius_m: float = 0.050,
) -> Tuple[int, int, List[float]]:
    """
    Greedy 3D spatial bipartite matching within `match_radius_m` (50 mm = 1 cube width).

    Returns:
        (spatial_matches, color_correct_matches, matched_3d_errors_mm)
    """
    if not preds or not gts:
        return 0, 0, []

    pairs: List[Tuple[float, int, int]] = []
    for p_idx, det in enumerate(preds):
        for g_idx, gt in enumerate(gts):
            gt_pos = np.asarray(gt["p_B"], dtype=np.float64)
            dist = float(np.linalg.norm(det.p_B - gt_pos))
            if dist <= match_radius_m:
                pairs.append((dist, p_idx, g_idx))

    pairs.sort(key=lambda x: x[0])
    used_p = set()
    used_g = set()
    spatial_matches = 0
    color_correct = 0
    errors_mm: List[float] = []

    for dist, p_idx, g_idx in pairs:
        if p_idx in used_p or g_idx in used_g:
            continue
        used_p.add(p_idx)
        used_g.add(g_idx)
        spatial_matches += 1
        if preds[p_idx].color == gts[g_idx]["color"]:
            color_correct += 1
            errors_mm.append(dist * 1000.0)

    return spatial_matches, color_correct, errors_mm


def _is_yolo_available(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    weights = Path(str(cfg["vision"]["yolo_weights_path"]))
    if not weights.is_absolute():
        weights = config.PROJECT_ROOT / weights
    if not weights.exists():
        return False, f"missing_weights ({weights})"
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False, "ultralytics_not_installed"
    return True, "ready"


def run_exp1_perception(
    output_dir: Path | str,
    eval_dataset_dir: Path | str | None = None,
    frames_per_condition: int = 30,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute Exp 1 offline perception comparison (`hsv` vs. `yolo`)."""
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw_logs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = config.load_config() if cfg is None else cfg
    ds_dir = (
        Path(eval_dataset_dir)
        if eval_dataset_dir is not None
        else (config.PROJECT_ROOT / "data" / "exp1_eval")
    )
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.exists():
        generate_exp1_eval_dataset(ds_dir, frames_per_condition=max(30, frames_per_condition))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    K = np.asarray(manifest["K"], dtype=np.float64)
    T_BC = np.asarray(manifest["T_BC"], dtype=np.float64)
    dataset_domain = str(manifest.get("domain", "unknown"))

    for cond in CONDITIONS:
        n_frames = len(manifest["conditions"].get(cond, []))
        if n_frames < 30:
            raise ValueError(
                f"pbvs.md Sec. 5 Exp 1 requires >= 30 frames for condition '{cond}', got {n_frames}."
            )

    yolo_ready, yolo_status = _is_yolo_available(base_cfg)

    with (out_dir / "exp1_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "experiment": "Exp1_Perception_HSV_vs_YOLO",
                "dataset_dir": str(ds_dir),
                "dataset_domain": dataset_domain,
                "yolo_available": yolo_ready,
                "yolo_status": yolo_status,
                "config_snapshot": base_cfg,
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    summary_rows: List[Dict[str, Any]] = []
    modes_to_check = ("hsv", "yolo")

    for mode in modes_to_check:
        if mode == "yolo" and not yolo_ready:
            # Rule 0.5: Never fabricate unexecuted results — leave metrics strictly blank!
            for cond in (*CONDITIONS, "overall"):
                summary_rows.append(
                    {
                        "mode": "yolo",
                        "condition": cond,
                        "dataset_domain": dataset_domain,
                        "status": f"UNEXECUTED ({yolo_status})",
                        "num_frames": len(manifest["conditions"][cond]) if cond in CONDITIONS else sum(len(manifest["conditions"][c]) for c in CONDITIONS),
                        "detection_rate_pct": "",
                        "false_positive_rate_pct": "",
                        "color_accuracy_pct": "",
                        "error_3d_mean_mm": "",
                        "error_3d_std_mm": "",
                        "latency_mean_ms": "",
                        "latency_std_ms": "",
                    }
                )
            continue

        pipeline = VisionPipeline(mode=mode, cfg=base_cfg)
        # Warm up on the first real frame (untimed) so one-off weight loading / CUDA & OpenCV
        # initialization is not billed to the latency statistics. Applied to both modes.
        warm_rec = manifest["conditions"][CONDITIONS[0]][0]
        warm_rgb = cv2.cvtColor(
            cv2.imread(str(ds_dir / warm_rec["rgb_path"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )
        warm_depth = np.load(ds_dir / warm_rec["depth_path"]).astype(np.float32)
        for _ in range(5):
            pipeline.detect(rgb=warm_rgb, depth=warm_depth, K=K, T_BC=T_BC, timestamp=0.0)

        raw_log_path = raw_dir / f"exp1_{mode}_frames.jsonl"

        all_gt = 0
        all_pred = 0
        all_spatial = 0
        all_tp = 0
        all_errs: List[float] = []
        all_lats: List[float] = []

        with raw_log_path.open("w", encoding="utf-8") as log_f:
            for cond in CONDITIONS:
                records = manifest["conditions"][cond]
                c_gt = 0
                c_pred = 0
                c_spatial = 0
                c_tp = 0
                c_errs: List[float] = []
                c_lats: List[float] = []

                for rec in records:
                    bgr = cv2.imread(str(ds_dir / rec["rgb_path"]), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise FileNotFoundError(f"Missing image {ds_dir / rec['rgb_path']}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    depth = np.load(ds_dir / rec["depth_path"]).astype(np.float32)

                    t0 = time.perf_counter()
                    dets = pipeline.detect(rgb=rgb, depth=depth, K=K, T_BC=T_BC, timestamp=0.0)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    gts = rec["ground_truth"]
                    sp_m, col_tp, errs = _match_detections_to_gt(dets, gts)

                    c_gt += len(gts)
                    c_pred += len(dets)
                    c_spatial += sp_m
                    c_tp += col_tp
                    c_errs.extend(errs)
                    c_lats.append(lat_ms)

                    log_f.write(
                        json.dumps(
                            {
                                "mode": mode,
                                "condition": cond,
                                "frame_id": rec["frame_id"],
                                "seed": rec["seed"],
                                "num_gt": len(gts),
                                "num_pred": len(dets),
                                "color_tp": col_tp,
                                "errors_mm": [round(e, 4) for e in errs],
                                "latency_ms": round(lat_ms, 4),
                            }
                        )
                        + "\n"
                    )

                det_rate = (c_tp / max(1, c_gt)) * 100.0
                fp_rate = ((c_pred - c_tp) / max(1, c_pred)) * 100.0 if c_pred > 0 else 0.0
                col_acc = (c_tp / max(1, c_spatial)) * 100.0 if c_spatial > 0 else 0.0

                summary_rows.append(
                    {
                        "mode": mode,
                        "condition": cond,
                        "dataset_domain": dataset_domain,
                        "status": "EXECUTED",
                        "num_frames": len(records),
                        "detection_rate_pct": round(det_rate, 2),
                        "false_positive_rate_pct": round(fp_rate, 2),
                        "color_accuracy_pct": round(col_acc, 2),
                        "error_3d_mean_mm": round(float(np.mean(c_errs)), 3) if c_errs else "",
                        "error_3d_std_mm": round(float(np.std(c_errs)), 3) if c_errs else "",
                        "latency_mean_ms": round(float(np.mean(c_lats)), 3),
                        "latency_std_ms": round(float(np.std(c_lats)), 3),
                    }
                )

                all_gt += c_gt
                all_pred += c_pred
                all_spatial += c_spatial
                all_tp += c_tp
                all_errs.extend(c_errs)
                all_lats.extend(c_lats)

        summary_rows.append(
            {
                "mode": mode,
                "condition": "overall",
                "dataset_domain": dataset_domain,
                "status": "EXECUTED",
                "num_frames": sum(len(manifest["conditions"][c]) for c in CONDITIONS),
                "detection_rate_pct": round((all_tp / max(1, all_gt)) * 100.0, 2),
                "false_positive_rate_pct": round(((all_pred - all_tp) / max(1, all_pred)) * 100.0, 2) if all_pred > 0 else 0.0,
                "color_accuracy_pct": round((all_tp / max(1, all_spatial)) * 100.0, 2) if all_spatial > 0 else 0.0,
                "error_3d_mean_mm": round(float(np.mean(all_errs)), 3) if all_errs else "",
                "error_3d_std_mm": round(float(np.std(all_errs)), 3) if all_errs else "",
                "latency_mean_ms": round(float(np.mean(all_lats)), 3),
                "latency_std_ms": round(float(np.std(all_lats)), 3),
            }
        )

    summary_csv = out_dir / "exp1_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot executed conditions (HSV alone if YOLO not yet executed, or HSV vs YOLO if both executed)
    hsv_cond = {
        r["condition"]: r
        for r in summary_rows
        if r["mode"] == "hsv" and r["condition"] in CONDITIONS
    }
    chart_groups: List[Dict[str, object]] = [
        {
            "label": "HSV (Baseline, Executed)",
            "means": [float(hsv_cond[c]["detection_rate_pct"]) for c in CONDITIONS],
            "color": (31, 119, 180),
        },
        {
            "label": "HSV False Positive %",
            "means": [float(hsv_cond[c]["false_positive_rate_pct"]) for c in CONDITIONS],
            "color": (255, 127, 14),
        },
    ]
    if yolo_ready:
        yolo_cond = {
            r["condition"]: r
            for r in summary_rows
            if r["mode"] == "yolo" and r["condition"] in CONDITIONS
        }
        chart_groups = [
            {
                "label": "HSV Detection Rate %",
                "means": [float(hsv_cond[c]["detection_rate_pct"]) for c in CONDITIONS],
                "color": (31, 119, 180),
            },
            {
                "label": "YOLO Detection Rate %",
                "means": [float(yolo_cond[c]["detection_rate_pct"]) for c in CONDITIONS],
                "color": (214, 39, 40),
            },
        ]

    fig_path = save_grouped_bar_chart(
        save_path=out_dir / "exp1_perception_conditions.png",
        categories=[c.capitalize() for c in CONDITIONS],
        groups=chart_groups,
        title=f"Exp 1: Perception Performance by Lighting/Clutter ({dataset_domain})",
        ylabel="Rate (%)",
    )

    return {
        "yolo_available": yolo_ready,
        "yolo_status": yolo_status,
        "dataset_domain": dataset_domain,
        "summary_rows": summary_rows,
        "summary_csv": str(summary_csv),
        "plot": str(fig_path),
    }


if __name__ == "__main__":
    res = run_exp1_perception(config.PROJECT_ROOT / "outputs" / "benchmarks" / "exp1_perception")
    print(json.dumps({"yolo_status": res["yolo_status"], "rows": res["summary_rows"]}, indent=2))
