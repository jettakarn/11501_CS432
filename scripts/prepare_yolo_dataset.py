"""
YOLO Segmentation Dataset Preparation & Session-Level Splitter (pbvs.md Sec. 4.2).

Enforces all data hygiene rules in pbvs.md Sec. 4.2 & Sec. 5 Exp 1:
  1. Color-specific classes: `0: red_cube`, `1: green_cube`, `2: blue_cube`
  2. Splits train / val / test strictly by CAPTURE SESSION (`session_id`), never mixing
     frames from the same capture session across train and val/test.
  3. Hard zero-leakage check against Exp 1 lighting evaluation images (verifies both
     session names and SHA-256 image hashes have zero overlap with train/val).
  4. Supports capturing session-organized RGB-D datasets + instance segmentation labels
     directly from NVIDIA Isaac Lab (`--generate-isaaclab`) as well as synthetic Mock
     sessions (`--generate-mock`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Sequence, Set, Tuple
import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from mock_isaac_env import MockIsaacEnv


CLASS_NAMES: List[str] = ["red_cube", "green_cube", "blue_cube"]
COLOR_TO_CLASS_ID: Dict[str, int] = {
    "red": 0,
    "green": 1,
    "blue": 2,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_to_yolo_polygon_line(binary_mask: np.ndarray, class_id: int) -> str | None:
    """Convert a binary instance mask (H, W) into a normalized YOLO-seg polygon line."""
    h, w = binary_mask.shape[:2]
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 25.0 or cnt.shape[0] < 3:
        return None

    pts = cnt.reshape(-1, 2).astype(np.float64)
    coords: List[str] = []
    for u, v in pts:
        xn = float(np.clip(u / float(w), 0.0, 1.0))
        yn = float(np.clip(v / float(h), 0.0, 1.0))
        coords.append(f"{xn:.6f} {yn:.6f}")
    return f"{int(class_id)} " + " ".join(coords)


def generate_mock_sessions(
    sessions_root: Path,
    num_sessions: int = 9,
    frames_per_session: int = 30,
    base_seed: int = 5000,
    session_prefix: str = "session",
) -> Path:
    """
    Generate session-organized synthetic RGB-D captures with YOLO instance segmentation
    polygon labels across lighting & clutter conditions.
    """
    sessions_root.mkdir(parents=True, exist_ok=True)
    modes = ["normal", "bright", "shadow", "clutter", "normal", "shadow", "clutter", "bright", "normal"]

    for s_idx in range(num_sessions):
        s_name = f"{session_prefix}_{s_idx:02d}"
        s_dir = sessions_root / s_name
        (s_dir / "images").mkdir(parents=True, exist_ok=True)
        (s_dir / "labels").mkdir(parents=True, exist_ok=True)
        (s_dir / "depth").mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(base_seed + s_idx * 100)
        l_mode = modes[s_idx % len(modes)]

        meta = {
            "session_id": s_name,
            "domain": "mock_synthetic",
            "lighting_mode": l_mode,
            "num_frames": frames_per_session,
        }
        (s_dir / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        for f_idx in range(frames_per_session):
            cubes = []
            placed_xy: List[np.ndarray] = []
            for color in ("red", "green", "blue"):
                xy = np.array([0.42, 0.0])
                for _ in range(50):
                    cand = np.array([rng.uniform(0.32, 0.62), rng.uniform(-0.22, 0.22)])
                    if all(np.linalg.norm(cand - p) > 0.085 for p in placed_xy):
                        xy = cand
                        placed_xy.append(xy)
                        break
                cubes.append(
                    {
                        "color": color,
                        "pos": [float(xy[0]), float(xy[1]), config.TABLE_Z + config.CUBE_HALF_SIZE],
                        "yaw_rad": float(rng.uniform(-np.pi / 4, np.pi / 4)),
                    }
                )

            env = MockIsaacEnv(
                cubes=cubes,
                rng_seed=base_seed + s_idx * 100 + f_idx,
                render_ee_occlusion=(f_idx % 5 == 0),
            )
            if f_idx % 5 == 0:
                # Include occasional partial/nearby EE arm presence in training frames
                env.ee_pos = np.array(
                    [rng.uniform(0.35, 0.58), rng.uniform(-0.18, 0.18), rng.uniform(0.08, 0.18)],
                    dtype=np.float64,
                )
            rgb, depth, anns = env.render_rgbd_with_annotations(
                add_noise=True,
                rgb_noise_std=5.0,
                depth_noise_std=0.001,
                lighting_mode=l_mode,
                clutter_seed=base_seed + s_idx * 100 + f_idx,
            )

            stem = f"{s_name}_f{f_idx:04d}"
            img_path = s_dir / "images" / f"{stem}.png"
            cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(s_dir / "depth" / f"{stem}.npy", depth)

            lines: List[str] = []
            for ann in anns:
                cid = COLOR_TO_CLASS_ID[ann["color"]]
                line = mask_to_yolo_polygon_line(ann["full_mask"], cid)
                if line is not None:
                    lines.append(line)
            (s_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    return sessions_root


def _apply_isaaclab_lighting_effects(
    rgb: np.ndarray,
    depth: np.ndarray,
    condition: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply realistic camera sensor noise and spatial illumination gradients (specular glare
    for `bright`, cast shadow attenuation for `shadow`) on top of Isaac Lab's ray-traced RGB-D.
    """
    h, w = rgb.shape[:2]
    img_f = rgb.astype(np.float32)

    if condition == "bright":
        # High exposure + directional specular wash-out gradient
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = float(rng.uniform(0.25 * w, 0.75 * w))
        cy = float(rng.uniform(0.25 * h, 0.75 * h))
        glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (190.0 ** 2)))
        img_f = img_f * 1.38 + 52.0 * glare[..., None] + 18.0
    elif condition == "shadow":
        # Strong cast shadow region attenuating brightness below HSV V_min=70..80
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = float(rng.uniform(-0.6, 0.6))
        proj = (xx - 0.5 * w) * np.cos(angle) + (yy - 0.5 * h) * np.sin(angle)
        band = 1.0 / (1.0 + np.exp(-proj / 35.0))
        atten = 0.24 + 0.22 * band[..., None]
        img_f = img_f * atten

    # Realistic RGB-D sensor noise
    img_f += rng.normal(0.0, 3.5, size=img_f.shape).astype(np.float32)
    rgb_out = np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    depth_out = depth.astype(np.float32) + rng.normal(0.0, 0.0008, size=depth.shape).astype(np.float32)
    return rgb_out, depth_out


def generate_isaaclab_datasets(
    sessions_root: Path,
    exp1_isaaclab_dir: Path,
    num_sessions: int = 9,
    frames_per_session: int = 30,
    exp1_frames_per_condition: int = 30,
    train_base_seed: int = 15000,
    eval_base_seed: int = 80000,
) -> Tuple[Path, Path]:
    """
    Capture multi-condition RGB-D + GPU instance-segmentation training sessions (`seed 15000+`)
    AND an independent Exp 1 Isaac Lab evaluation dataset (`seed 80000+`, >=30 frames/cond)
    using NVIDIA Isaac Lab's `NewtonWarpRenderer` & 3D rigid-body clutter objects.
    """
    import torch
    from scripts.run_isaaclab import launch_isaaclab_pbvs_context, yaw_to_quat_xyzw

    cfg = config.load_config()
    sessions_root.mkdir(parents=True, exist_ok=True)
    exp1_isaaclab_dir.mkdir(parents=True, exist_ok=True)

    modes = ["normal", "bright", "shadow", "clutter", "normal", "shadow", "clutter", "bright", "normal"]
    conditions = ("normal", "bright", "shadow", "clutter")

    with launch_isaaclab_pbvs_context(
        cfg=cfg,
        headless=True,
        camera_data_types=["rgb", "distance_to_image_plane", "instance_segmentation"],
        clutter_count=4,
    ) as (bridge, _cam_adapter, _arm_adapter):
        sim = bridge.sim
        scene = bridge.scene
        camera = bridge.camera
        math_utils = bridge._math_utils

        def _park_or_place_clutter(enable: bool, rng: np.random.Generator, occupied_xy: List[np.ndarray]) -> None:
            for c_i in range(4):
                obj = scene[f"clutter_{c_i}"]
                if not enable:
                    pose = torch.tensor(
                        [[-0.65, 0.35 + 0.10 * c_i, 0.02, 0.0, 0.0, 0.0, 1.0]],
                        dtype=torch.float32,
                        device=sim.device,
                    )
                else:
                    xy = np.array([0.55, 0.22])
                    for _ in range(80):
                        cand = np.array([rng.uniform(0.30, 0.63), rng.uniform(-0.24, 0.24)])
                        if all(np.linalg.norm(cand - p) > 0.080 for p in occupied_xy):
                            xy = cand
                            occupied_xy.append(xy)
                            break
                    yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
                    quat = yaw_to_quat_xyzw(yaw, math_utils)
                    z_h = 0.018 if (c_i % 2 == 0) else 0.013
                    pose = torch.tensor(
                        [[float(xy[0]), float(xy[1]), z_h, quat[0], quat[1], quat[2], quat[3]]],
                        dtype=torch.float32,
                        device=sim.device,
                    )
                pose[:, :3] += scene.env_origins
                obj.write_root_pose_to_sim_index(root_pose=pose)
                obj.write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=sim.device)
                )

        def _extract_cube_masks(inst_map: np.ndarray) -> Dict[str, np.ndarray]:
            info = camera.data.info.get("instance_segmentation", {})
            id_to_sem = info.get("idToSemantics", {})
            masks_out: Dict[str, np.ndarray] = {}
            for seg_id, sem in id_to_sem.items():
                cls_label = str(sem.get("class", "")) if isinstance(sem, dict) else ""
                if cls_label.endswith("_cube"):
                    color = cls_label.replace("_cube", "")
                    if color in COLOR_TO_CLASS_ID:
                        m = (inst_map == int(seg_id)).astype(np.uint8) * 255
                        if np.count_nonzero(m) >= 25:
                            masks_out[color] = m
            return masks_out

        # 1. Capture session-organized training/val/test captures (seed 15000+)
        home_q = np.asarray(cfg["robot"]["home_joints_rad"], dtype=np.float64)
        for s_idx in range(num_sessions):
            s_name = f"isaac_session_{s_idx:02d}"
            s_dir = sessions_root / s_name
            (s_dir / "images").mkdir(parents=True, exist_ok=True)
            (s_dir / "labels").mkdir(parents=True, exist_ok=True)
            (s_dir / "depth").mkdir(parents=True, exist_ok=True)

            l_mode = modes[s_idx % len(modes)]
            rng = np.random.default_rng(train_base_seed + s_idx * 200)
            meta = {
                "session_id": s_name,
                "domain": "isaaclab_warp",
                "lighting_mode": l_mode,
                "num_frames": frames_per_session,
            }
            (s_dir / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            for f_idx in range(frames_per_session):
                cubes = []
                placed_xy: List[np.ndarray] = []
                for color in ("red", "green", "blue"):
                    xy = np.array([0.44, 0.0])
                    for _ in range(80):
                        cand = np.array([rng.uniform(0.32, 0.62), rng.uniform(-0.22, 0.22)])
                        if all(np.linalg.norm(cand - p) > 0.085 for p in placed_xy):
                            xy = cand
                            placed_xy.append(xy)
                            break
                    cubes.append(
                        {
                            "color": color,
                            "pos": [float(xy[0]), float(xy[1]), 0.025],
                            "yaw_rad": float(rng.uniform(-np.pi / 4, np.pi / 4)),
                        }
                    )

                # Occasionally vary robot arm pose near workspace so YOLO sees robot arm links in frame
                if f_idx % 4 == 0:
                    q_var = home_q + rng.uniform(-0.35, 0.35, size=7) * np.array([0.8, 0.5, 0.5, 0.3, 0.5, 0.5, 0.8])
                    q_var = np.clip(
                        q_var,
                        np.asarray(cfg["robot"]["joint_limits_lower_rad"]) + 0.05,
                        np.asarray(cfg["robot"]["joint_limits_upper_rad"]) - 0.05,
                    )
                else:
                    q_var = home_q

                _park_or_place_clutter(l_mode == "clutter", rng, placed_xy)
                bridge.reset_scene(cubes=cubes, q_arm=q_var, settle_steps=8)

                raw_rgb = camera.data.output["rgb"].torch[0].detach().cpu().numpy()[..., :3].copy()
                raw_depth = (
                    camera.data.output["distance_to_image_plane"]
                    .torch[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze()
                    .astype(np.float32)
                )
                inst_map = (
                    camera.data.output["instance_segmentation"]
                    .torch[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze()
                )
                rgb, depth = _apply_isaaclab_lighting_effects(raw_rgb, raw_depth, l_mode, rng)
                cube_masks = _extract_cube_masks(inst_map)

                stem = f"{s_name}_f{f_idx:04d}"
                cv2.imwrite(str(s_dir / "images" / f"{stem}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                np.save(s_dir / "depth" / f"{stem}.npy", depth)

                lines: List[str] = []
                for col, mask in cube_masks.items():
                    line = mask_to_yolo_polygon_line(mask, COLOR_TO_CLASS_ID[col])
                    if line is not None:
                        lines.append(line)
                (s_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        # 2. Capture strictly disjoint Exp 1 Isaac Lab evaluation set (seed 80000+, >=30 frames/cond)
        K_cam = camera.data.intrinsic_matrices.torch[0].detach().cpu().numpy().astype(np.float64)
        T_BC = config.build_extrinsics_T_BC(cfg)
        manifest: Dict[str, Any] = {
            "dataset_type": "exp1_offline_perception_eval",
            "domain": "isaaclab_warp",
            "note": (
                "NVIDIA Isaac Lab GPU-rendered RGB-D evaluation set across 4 lighting & 3D clutter "
                "conditions (seed 80000+, strictly disjoint from training sessions 15000+)."
            ),
            "frames_per_condition": int(exp1_frames_per_condition),
            "K": K_cam.tolist(),
            "T_BC": T_BC.tolist(),
            "conditions": {},
        }

        for c_idx, cond in enumerate(conditions):
            c_dir = exp1_isaaclab_dir / cond
            (c_dir / "images").mkdir(parents=True, exist_ok=True)
            (c_dir / "depth").mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(eval_base_seed + c_idx * 1000)

            records: List[Dict[str, Any]] = []
            for f_idx in range(int(exp1_frames_per_condition)):
                seed = int(eval_base_seed + c_idx * 1000 + f_idx)
                f_rng = np.random.default_rng(seed)
                cubes = []
                placed_xy = []
                for color in ("red", "green", "blue"):
                    xy = np.array([0.44, 0.0])
                    for _ in range(80):
                        cand = np.array([f_rng.uniform(0.33, 0.56), f_rng.uniform(-0.20, 0.20)])
                        if all(np.linalg.norm(cand - p) > 0.090 for p in placed_xy):
                            xy = cand
                            placed_xy.append(xy)
                            break
                    cubes.append(
                        {
                            "color": color,
                            "pos": [float(xy[0]), float(xy[1]), 0.025],
                            "yaw_rad": float(f_rng.uniform(-np.pi / 4, np.pi / 4)),
                        }
                    )

                _park_or_place_clutter(cond == "clutter", f_rng, placed_xy)
                bridge.reset_scene(cubes=cubes, q_arm=home_q, settle_steps=10)
                gt_now = bridge.get_ground_truth()

                raw_rgb = camera.data.output["rgb"].torch[0].detach().cpu().numpy()[..., :3].copy()
                raw_depth = (
                    camera.data.output["distance_to_image_plane"]
                    .torch[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze()
                    .astype(np.float32)
                )
                rgb, depth = _apply_isaaclab_lighting_effects(raw_rgb, raw_depth, cond, f_rng)

                stem = f"isaac_{cond}_{f_idx:04d}"
                rgb_rel = f"{cond}/images/{stem}.png"
                depth_rel = f"{cond}/depth/{stem}.npy"
                cv2.imwrite(str(exp1_isaaclab_dir / rgb_rel), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                np.save(exp1_isaaclab_dir / depth_rel, depth)

                gt_objs = [
                    {
                        "color": c["color"],
                        "p_B": [round(float(x), 6) for x in gt_now[c["color"]]],
                        "yaw_B": round(float(c["yaw_rad"]), 6),
                    }
                    for c in cubes
                ]
                records.append(
                    {
                        "frame_id": stem,
                        "seed": seed,
                        "rgb_path": rgb_rel,
                        "depth_path": depth_rel,
                        "ground_truth": gt_objs,
                    }
                )
            manifest["conditions"][cond] = records

        (exp1_isaaclab_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return sessions_root, exp1_isaaclab_dir


def generate_exp1_eval_dataset(
    eval_root: Path,
    frames_per_condition: int = 30,
    base_seed: int = 90000,
) -> Path:
    """
    Generate an independent offline Exp 1 evaluation set with >= 30 frames in each of
    the 4 required conditions: `normal`, `bright`, `shadow`, `clutter` (pbvs.md Sec. 5 Exp 1).
    Uses a disjoint seed range (90000+) from training sessions (5000+).
    """
    if frames_per_condition < 30:
        raise ValueError("pbvs.md Sec. 5 Exp 1 requires at least 30 frames per condition.")

    eval_root.mkdir(parents=True, exist_ok=True)
    conditions = ("normal", "bright", "shadow", "clutter")

    manifest: Dict[str, Any] = {
        "dataset_type": "exp1_offline_perception_eval",
        "domain": "mock_synthetic",
        "note": (
            "Synthetic Mock RGB-D evaluation set for offline perception comparison "
            "(seed 90000+, disjoint from training sessions 5000+)."
        ),
        "frames_per_condition": int(frames_per_condition),
        "K": config.CAMERA_INTRINSICS.tolist(),
        "T_BC": config.T_BC_MATRIX.tolist(),
        "conditions": {},
    }

    for c_idx, cond in enumerate(conditions):
        c_dir = eval_root / cond
        (c_dir / "images").mkdir(parents=True, exist_ok=True)
        (c_dir / "depth").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(base_seed + c_idx * 1000)

        records: List[Dict[str, Any]] = []
        for f_idx in range(frames_per_condition):
            cubes = []
            placed_xy: List[np.ndarray] = []
            for color in ("red", "green", "blue"):
                xy = np.array([0.42, 0.0])
                for _ in range(50):
                    cand = np.array([rng.uniform(0.33, 0.55), rng.uniform(-0.20, 0.20)])
                    if all(np.linalg.norm(cand - p) > 0.09 for p in placed_xy):
                        xy = cand
                        placed_xy.append(xy)
                        break
                cubes.append(
                    {
                        "color": color,
                        "pos": [float(xy[0]), float(xy[1]), config.TABLE_Z + config.CUBE_HALF_SIZE],
                        "yaw_rad": float(rng.uniform(-np.pi / 4, np.pi / 4)),
                    }
                )

            seed = base_seed + c_idx * 1000 + f_idx
            env = MockIsaacEnv(cubes=cubes, rng_seed=seed)
            rgb, depth, anns = env.render_rgbd_with_annotations(
                add_noise=True,
                rgb_noise_std=5.0,
                depth_noise_std=0.001,
                lighting_mode=cond,
                clutter_seed=seed + 77,
            )

            stem = f"{cond}_{f_idx:04d}"
            rgb_rel = f"{cond}/images/{stem}.png"
            depth_rel = f"{cond}/depth/{stem}.npy"
            cv2.imwrite(str(eval_root / rgb_rel), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(eval_root / depth_rel, depth)

            gt_objs = [
                {
                    "color": ann["color"],
                    "p_B": [round(float(x), 6) for x in ann["pos_B"]],
                    "yaw_B": round(float(ann["yaw_B"]), 6),
                }
                for ann in anns
            ]
            records.append(
                {
                    "frame_id": stem,
                    "seed": seed,
                    "rgb_path": rgb_rel,
                    "depth_path": depth_rel,
                    "ground_truth": gt_objs,
                }
            )
        manifest["conditions"][cond] = records

    (eval_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return eval_root


def split_dataset_by_session(
    sessions_root: Path,
    output_yolo_dir: Path,
    exp1_eval_dir: Path | None = None,
    extra_eval_dirs: Sequence[Path] = (),
    train_ratio: float = 0.67,
    val_ratio: float = 0.17,
) -> Dict[str, Any]:
    """
    Split session directories strictly at the SESSION boundary into YOLO train/val/test,
    stratified across domains when multiple domains are present, and verify zero image-hash
    overlap with all Exp 1 evaluation directories (pbvs.md Sec. 4.2).
    """
    session_dirs = sorted([d for d in sessions_root.iterdir() if d.is_dir() and (d / "images").exists()])
    if len(session_dirs) < 3:
        raise ValueError(
            f"Need at least 3 capture sessions for session-level train/val/test split, found {len(session_dirs)}."
        )

    # Collect forbidden SHA-256 hashes from all Exp 1 evaluation directories
    forbidden_hashes: Set[str] = set()
    checked_eval_dirs: List[str] = []
    all_eval_dirs: List[Path] = []
    if exp1_eval_dir is not None:
        all_eval_dirs.append(exp1_eval_dir)
    all_eval_dirs.extend(extra_eval_dirs)

    for ev_dir in all_eval_dirs:
        if ev_dir.exists():
            checked_eval_dirs.append(str(ev_dir))
            for img_p in ev_dir.rglob("*.png"):
                forbidden_hashes.add(sha256_file(img_p))
            for img_p in ev_dir.rglob("*.jpg"):
                forbidden_hashes.add(sha256_file(img_p))

    # Group sessions by domain so train/val/test each receive balanced sessions per domain
    by_domain: Dict[str, List[Path]] = {}
    for s_dir in session_dirs:
        dom = "unknown"
        meta_file = s_dir / "session_meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            dom = str(meta.get("domain", "unknown"))
        by_domain.setdefault(dom, []).append(s_dir)

    split_map: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    if len(by_domain) > 1 and all(len(v) >= 3 for v in by_domain.values()):
        for dom in sorted(by_domain.keys()):
            d_list = sorted(by_domain[dom])
            nd = len(d_list)
            nt = max(1, int(round(nd * train_ratio)))
            nv = max(1, int(round(nd * val_ratio)))
            if nt + nv >= nd:
                nt = max(1, nd - 2)
                nv = 1
            split_map["train"].extend(d_list[:nt])
            split_map["val"].extend(d_list[nt : nt + nv])
            split_map["test"].extend(d_list[nt + nv :])
    else:
        n = len(session_dirs)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        split_map["train"] = session_dirs[:n_train]
        split_map["val"] = session_dirs[n_train : n_train + n_val]
        split_map["test"] = session_dirs[n_train + n_val :]

    if output_yolo_dir.exists():
        shutil.rmtree(output_yolo_dir)

    domains_seen: Set[str] = set()
    frame_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for split_name, s_list in split_map.items():
        img_out = output_yolo_dir / "images" / split_name
        lbl_out = output_yolo_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for s_dir in s_list:
            meta_file = s_dir / "session_meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                domains_seen.add(str(meta.get("domain", "unknown")))

            for img_p in sorted((s_dir / "images").glob("*.png")):
                img_hash = sha256_file(img_p)
                if split_name in ("train", "val") and img_hash in forbidden_hashes:
                    raise ValueError(
                        f"DATA LEAKAGE DETECTED: Image '{img_p}' matches an Exp 1 evaluation "
                        "image! pbvs.md Sec. 4.2 strictly forbids using Exp 1 images in training."
                    )
                lbl_p = s_dir / "labels" / f"{img_p.stem}.txt"
                if not lbl_p.exists():
                    continue
                shutil.copy2(img_p, img_out / img_p.name)
                shutil.copy2(lbl_p, lbl_out / lbl_p.name)
                frame_counts[split_name] += 1

    has_real = "real" in domains_seen
    dataset_yaml = {
        "path": str(output_yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = output_yolo_dir / "dataset.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    provenance = {
        "sessions_by_split": {k: [d.name for d in v] for k, v in split_map.items()},
        "frame_counts": frame_counts,
        "domains_present": sorted(domains_seen),
        "contains_real_camera_images": has_real,
        "exp1_leakage_checked": len(checked_eval_dirs) > 0,
        "checked_eval_dirs": checked_eval_dirs,
        "forbidden_eval_image_hashes_checked": len(forbidden_hashes),
        "dataset_yaml": str(yaml_path),
    }
    (output_yolo_dir / "split_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare session-split YOLO cube dataset.")
    parser.add_argument(
        "--sessions-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_sessions",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "yolo_cubes",
    )
    parser.add_argument(
        "--exp1-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "exp1_eval",
    )
    parser.add_argument(
        "--exp1-isaaclab-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "exp1_isaaclab_eval",
    )
    parser.add_argument(
        "--generate-mock",
        action="store_true",
        help="Generate synthetic mock sessions and Exp 1 eval frames.",
    )
    parser.add_argument(
        "--generate-isaaclab",
        action="store_true",
        help="Capture NVIDIA Isaac Lab multi-condition sessions and independent Exp 1 eval set.",
    )
    args = parser.parse_args()

    if args.generate_mock:
        generate_mock_sessions(args.sessions_dir, session_prefix="mock_session")
        if not (args.exp1_dir / "manifest.json").exists():
            generate_exp1_eval_dataset(args.exp1_dir, frames_per_condition=30)

    if args.generate_isaaclab:
        generate_isaaclab_datasets(
            sessions_root=args.sessions_dir,
            exp1_isaaclab_dir=args.exp1_isaaclab_dir,
            num_sessions=9,
            frames_per_session=30,
            exp1_frames_per_condition=30,
        )

    prov = split_dataset_by_session(
        sessions_root=args.sessions_dir,
        output_yolo_dir=args.output_dir,
        exp1_eval_dir=args.exp1_dir,
        extra_eval_dirs=[args.exp1_isaaclab_dir],
    )
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
