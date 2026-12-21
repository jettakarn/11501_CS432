"""
Unified Benchmark Runner for PBVS Multi-Color Cube Sorting System (pbvs.md Sec. 5 & Sec. 6 Step 7).

Executes decoupled & end-to-end experiments with full config provenance, random seeds,
raw per-frame/per-step JSONL logs, summary CSVs, and PNG charts:
  - Exp 1: Perception (`HSV` vs. `YOLO`, 4 lighting/clutter conditions, >= 30 frames each)
  - Exp 2: Control (`linear` vs. `nonlinear` PBVS, 30 paired trials)
  - Exp 3: System (`sync` vs. `async` dual-loop frequency, jitter, latency)
  - Exp 4: End-to-End (`Baseline: hsv+sync+linear` vs. `Proposed: yolo+async+nonlinear`,
           30 paired layouts; plus optional Mock control/async ablation)

Usage:
    python3 run_benchmark.py --exp all
    python3 run_benchmark.py --exp exp2 exp3 exp4 --exp4-trials 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from experiments.exp1_perception import run_exp1_perception
from experiments.exp2_control import run_exp2_control
from experiments.exp3_system import run_exp3_system
from experiments.exp4_e2e import run_exp4_e2e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PBVS v2 Benchmark Suite (Exp 1 - Exp 4).")
    parser.add_argument(
        "--backend",
        choices=["mock", "isaaclab"],
        default="mock",
        help="Execution backend: 'mock' (offline kinematics) or 'isaaclab' (NVIDIA Isaac Lab physics).",
    )
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["all"],
        choices=["all", "exp1", "exp2", "exp3", "exp4"],
        help="Which experiments to execute.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
    )
    parser.add_argument("--exp1-frames", type=int, default=30)
    parser.add_argument("--exp2-trials", type=int, default=30)
    parser.add_argument("--exp3-trials", type=int, default=5)
    parser.add_argument("--exp3-duration", type=float, default=6.0)
    parser.add_argument("--exp4-trials", type=int, default=30)
    parser.add_argument(
        "--exp4-base-seed", type=int, default=4000, help="First layout seed (e.g. 5000: held-out set)."
    )
    parser.add_argument("--exp4-max-duration", type=float, default=45.0)
    parser.add_argument(
        "--no-mock-ablation",
        action="store_true",
        help="Skip optional `hsv+async+nonlinear` Mock ablation in Exp 4.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Exp 4 from already-completed JSONL trial records.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = set(args.exp)
    run_all = "all" in selected
    cfg = config.load_config()
    if args.output_root is None:
        out_root = (
            PROJECT_ROOT / "outputs" / "benchmarks_isaaclab"
            if args.backend == "isaaclab"
            else PROJECT_ROOT / "outputs" / "benchmarks"
        )
    else:
        out_root = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    if args.backend == "isaaclab":
        from experiments.isaaclab_benchmarks import run_all_isaaclab_benchmarks

        run_all_isaaclab_benchmarks(
            output_root=out_root,
            selected_exps=selected,
            exp1_frames=args.exp1_frames,
            exp2_trials=args.exp2_trials,
            exp3_trials=args.exp3_trials,
            exp3_duration=args.exp3_duration,
            exp4_trials=args.exp4_trials,
            exp4_base_seed=args.exp4_base_seed,
            exp4_max_duration=max(args.exp4_max_duration, 55.0),
            resume=args.resume,
            cfg=cfg,
        )
        return

    args.output_root = out_root
    results: Dict[str, Any] = {}

    if run_all or "exp1" in selected:
        print("=== Running Exp 1: Perception (HSV vs. YOLO) ===")
        results["exp1"] = run_exp1_perception(
            output_dir=args.output_root / "exp1_perception",
            frames_per_condition=args.exp1_frames,
            cfg=cfg,
        )

    if run_all or "exp2" in selected:
        print("=== Running Exp 2: Control (Linear vs. Nonlinear, 30 Paired Trials) ===")
        results["exp2"] = run_exp2_control(
            output_dir=args.output_root / "exp2_control",
            num_trials=args.exp2_trials,
            cfg=cfg,
        )

    if run_all or "exp3" in selected:
        print("=== Running Exp 3: System Architecture (Sync vs. Async Dual-Loop) ===")
        results["exp3"] = run_exp3_system(
            output_dir=args.output_root / "exp3_system",
            num_trials=args.exp3_trials,
            trial_duration_s=args.exp3_duration,
            cfg=cfg,
        )

    if run_all or "exp4" in selected:
        print("=== Running Exp 4: End-to-End Paired Sorting Benchmark ===")
        results["exp4"] = run_exp4_e2e(
            output_dir=args.output_root / "exp4_e2e",
            num_trials=args.exp4_trials,
            base_seed=args.exp4_base_seed,
            max_duration_s=args.exp4_max_duration,
            include_mock_ablation=(not args.no_mock_ablation),
            resume=args.resume,
            cfg=cfg,
        )

    manifest_out = args.output_root / "benchmark_summary.json"
    # Merge so that running a subset of experiments keeps the other experiments' entries
    if manifest_out.exists():
        results = {**json.loads(manifest_out.read_text(encoding="utf-8")), **results}
    manifest_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBenchmark execution complete. Summary saved to: {manifest_out}")


if __name__ == "__main__":
    main()
