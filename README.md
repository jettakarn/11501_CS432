# PBVS Cube Sorting

[Introduction](#introduction) • [Features](#features) • [Install](#install) • [Usage](#usage) • [Experiments](#experiments) • [Project structure](#project-structure) • [License](#license)

![Python 3](https://img.shields.io/badge/Python-3-blue.svg?style=flat-square&logo=python&logoColor=white)
![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.1-76b900.svg?style=flat-square&logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)

A simulated Franka Panda arm that finds red, green and blue cubes with a camera and sorts them into matching zones, using position-based visual servoing (PBVS).

---

### Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Install](#install)
- [Usage](#usage)
- [Experiments](#experiments)
- [Project structure](#project-structure)
- [Notes](#notes)
- [License](#license)

# Introduction

A robot that replays fixed coordinates fails as soon as a cube moves. This project closes the loop with a camera: it estimates where each cube is in 3D, compares that with where the gripper is, and moves to shrink the gap.

The pipeline is RGB-D camera, colour detection, 3D localization, PBVS controller, differential IK, then the arm. A state machine runs the task: scan, approach, descend, grasp, lift, move, release, verify.

We started from a simple baseline (HSV colour thresholds with a linear controller and a synchronous loop) and upgraded three parts: YOLO11n-seg perception, a nonlinear control law, and an asynchronous vision/control loop. Four experiments compare the old and new versions.

# Features

- **Two perception modes.** HSV thresholding, or a YOLO11n-seg model trained on simulated images.
- **Two control laws.** A linear law and a nonlinear law, both with speed saturation.
- **Sync or async loop.** In async mode, slow vision never blocks the fast control loop.
- **Occlusion handling.** When the arm hides a cube, the last valid estimate is held, and the scan revisits extra viewpoints before finishing.
- **Retries and safety.** Failed placements are retried, then stop in a FAULT state. Speed, joint and workspace limits are enforced.
- **Swappable backends.** `mock` (pure Python, no GPU) and `isaaclab` (physics simulation). A `real` adapter exists but is locked and untested.

# Prerequisites

- Python 3 with the packages in `requirements.txt`
- For Isaac Lab runs: [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) 3.1 and an NVIDIA GPU (developed on an RTX 3070)
- For YOLO training and inference: `ultralytics` and `torch`

The `mock` backend needs only the basic requirements.

# Install

```sh
git clone https://github.com/jettakarn/11501_CS432.git
cd 11501_CS432
pip install -r requirements.txt
```

For YOLO training or Isaac Lab runs, also install `ultralytics` and use the Python from your Isaac Lab environment.

# Usage

### Run the tests

```sh
python tests/run_all_tests.py
```

### Run the experiments in the mock simulator

```sh
python run_benchmark.py --backend mock --exp all
```

### Run in Isaac Lab

```sh
# Experiments 1 to 4
python run_benchmark.py --backend isaaclab --exp all

# One closed-loop sorting run
python scripts/run_isaaclab.py --vision yolo --control nonlinear --loop async --headless
```

### Train the YOLO model

```sh
python scripts/prepare_yolo_dataset.py --generate-mock        # or --generate-isaaclab
python scripts/train_yolo.py --data data/yolo_cubes/dataset.yaml --arch yolo11n-seg.pt \
    --epochs 80 --batch 16 --hsv-h 0.0 --allow-sim-only
```

The trained weights used by the experiments are in `models/yolo_cube_seg.pt`.

| Option | Effect |
|--------|--------|
| `--backend mock` or `isaaclab` | Choose the simulator |
| `--exp exp1` to `exp4`, or `all` | Choose which experiments to run (several can be listed) |
| `--resume` | Continue an interrupted Experiment 4 (off by default) |
| `--exp4-base-seed N` | Use a different set of cube layouts. Pair it with a new `--output-root` |

Experiments 1, 3 and 4 measure real time, so run them one at a time and keep the machine otherwise idle.

# Experiments

| Experiment | Question | Compares |
|------------|----------|----------|
| Exp 1 | Which perception copes with lighting changes? | HSV vs YOLO under normal, bright, shadow and clutter images |
| Exp 2 | Which control law converges faster? | Linear vs nonlinear, 30 trials |
| Exp 3 | What does an async loop change? | Control rate, jitter and delay, sync vs async |
| Exp 4 | Does the full upgrade help end to end? | Baseline (HSV + sync + linear) vs Proposed (YOLO + async + nonlinear), same layouts |

Headline results in Isaac Lab:

| Group | Success | Cycle time | Placement error |
|-------|---------|-----------:|----------------:|
| Baseline | 30/30 | 30.5 s | 1.13 mm |
| Proposed | 30/30 | 23.4 s | 1.29 mm |

The proposed system is about 23% faster. In the mock simulator, the speed-up comes from the async loop and nonlinear control rather than from YOLO. YOLO's benefit is robust detection when lighting changes (100% detection vs 74% for HSV in Exp 1). Placement accuracy did not improve.

Results are written to `outputs/` as configuration snapshots, raw logs, CSV summaries and plots.

# Project structure

```text
.
├── config.yaml              # System parameters, camera, target zones, control gains
├── vision_pipeline.py       # HSV / YOLO perception and 3D localization
├── target_estimator.py      # Target filtering and occlusion handling
├── pbvs_controller.py       # Linear and nonlinear PBVS control laws
├── task_fsm.py              # Sorting state machine
├── system_runner.py         # Sync and async loop engine
├── kinematics.py            # Panda kinematics and DLS inverse kinematics
├── safety_guard.py          # Speed, joint and workspace limits
├── mock_isaac_env.py        # Offline simulator
├── adapters/                # mock, isaaclab and real backends
├── experiments/             # Experiments 1 to 4
├── scripts/                 # YOLO dataset and training, Isaac Lab entry point
├── models/                  # Trained YOLO weights
├── tests/                   # Unit and integration tests
└── run_benchmark.py         # Runs the experiments
```

# Notes

- Everything was validated in simulation only. YOLO was trained on simulated images, and lighting changes in Isaac Lab are image effects applied after rendering.
- The `real` robot adapter is locked by default and has never been run on hardware.
- The nonlinear control law is this project's own design. Ribeiro et al. (second-order PBVS) is related work only, and FoundationPose is not used.
- Differential IK follows the NVIDIA Isaac Lab documentation.

# License

Released under the [MIT License](LICENSE).
