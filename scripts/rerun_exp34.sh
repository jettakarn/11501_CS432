#!/usr/bin/env bash
# Sequential on purpose: Exp 3/4 measure wall-clock timing, so the runs must not share the GPU/CPU.
cd "$(dirname "$0")/.." || exit 1
PY=/d/Projects/IsaacLab/.venv/Scripts/python.exe
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
$PY run_benchmark.py --backend isaaclab --exp exp3 exp4 --resume > outputs/isaaclab_exp34.log 2>&1; echo "isaaclab exit $?"
$PY run_benchmark.py --backend isaaclab --exp exp4 --exp4-trials 15 --exp4-base-seed 5000 --resume \
    --output-root outputs/benchmarks_isaaclab_heldout > outputs/isaaclab_heldout.log 2>&1; echo "heldout exit $?"
$PY run_benchmark.py --backend mock --exp exp3 exp4 --resume > outputs/mock_exp34.log 2>&1; echo "mock exit $?"
