#!/usr/bin/env python3
"""Parallel Project Aria Digital Twin (ADT) -> Atlas standardized dataset preprocessor.

Converts raw ADT sequences (video.vrs, depth_images.vrs, aria_trajectory.csv, metadata.json, instances.json)
into upright 512x512 rectified RGB + aligned uint16 millimeter depth + verified SE(3) cam_to_world poses
+ symmetric covisibility matrices + object-grounded scene captions + train/val manifest.json.

Must be run with a Python environment that has `projectaria_tools`, `numpy`, `Pillow` installed
(e.g., `/home/tiger/projectaria_tools_python_env/bin/python`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    tr = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(math.degrees(math.acos(tr)))


def _build_caption(seq_dir: Path) -> str:
    scene_name = "indoor room"
    is_multi = False
    meta_path = seq_dir / "metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            scene_name = str(meta.get("scene", scene_name))
            is_multi = bool(meta.get("is_multi_person", False))
        except Exception:
            pass

    top_objects: List[str] = []
    inst_path = seq_dir / "instances.json"
    if inst_path.is_file():
        try:
            inst = json.loads(inst_path.read_text(encoding="utf-8"))
            cats = Counter()
            for item in inst.values():
                cat = str(item.get("category", "")).strip().lower()
                if cat and cat not in ("unknown", "other", "wall", "floor", "ceiling"):
                    cats[cat] += 1
            top_objects = [k for k, _ in cats.most_common(8)]
        except Exception:
            pass

    activity = "multi-person activity" if is_multi else "first-person walkthrough"
    if top_objects:
        obj_str = ", ".join(top_objects)
        return (
            f"Egocentric {activity} inside a {scene_name} environment featuring "
            f"{obj_str}. Natural indoor lighting, realistic textures and 3D geometry."
        )
    return f"Egocentric {activity} inside a {scene_name} indoor environment with natural lighting."


def _compute_covisibility_matrix(
    poses: np.ndarray,
    depths_sample: List[Optional[np.ndarray]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_size: int,
) -> np.ndarray:
    """Compute symmetric [N, N] covisibility matrix via 3D depth reprojection (with frustum fallback)."""
    n = poses.shape[0]
    cov = np.eye(n, dtype=np.float32)

    # Precompute subsampled 3D world points per frame when depth exists
    world_pts: List[Optional[np.ndarray]] = []
    for i in range(n):
        d = depths_sample[i]
        if d is None:
            world_pts.append(None)
            continue
        ys, xs = np.where((d > 200) & (d < 8000))
        if len(ys) < 32:
            world_pts.append(None)
            continue
        stride = max(1, len(ys) // 256)
        ys, xs = ys[::stride], xs[::stride]
        z = d[ys, xs].astype(np.float32) / 1000.0
        pts_c = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z, np.ones_like(z)], axis=-1)
        pts_w = (poses[i] @ pts_c.T).T[:, :3]
        world_pts.append(pts_w)

    w2cs = np.linalg.inv(poses)
    for i in range(n):
        pts_i = world_pts[i]
        for j in range(i + 1, n):
            if pts_i is not None:
                p_j = (w2cs[j, :3, :3] @ pts_i.T).T + w2cs[j, :3, 3]
                z_j = p_j[:, 2]
                u_j = p_j[:, 0] / np.maximum(z_j, 1e-4) * fx + cx
                v_j = p_j[:, 1] / np.maximum(z_j, 1e-4) * fy + cy
                vis = (z_j > 0.15) & (u_j >= 0) & (u_j < img_size) & (v_j >= 0) & (v_j < img_size)
                score_ij = float(vis.mean())
            else:
                # Geometric frustum fallback when depth unavailable
                fwd_cos = float(np.clip(np.dot(poses[i, :3, 2], poses[j, :3, 2]), 0.0, 1.0))
                dist = float(np.linalg.norm(poses[i, :3, 3] - poses[j, :3, 3]))
                score_ij = fwd_cos * math.exp(-0.35 * dist)
            cov[i, j] = cov[j, i] = max(cov[i, j], score_ij)
    return cov


def process_one_sequence(
    seq_dir_str: str,
    out_root_str: str,
    image_size: int = 512,
    target_fps: float = 2.0,
    max_frames_per_seq: int = 160,
    min_trans_m: float = 0.04,
    min_rot_deg: float = 2.5,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Worker function converting a single ADT sequence directory into Atlas format."""
    from projectaria_tools.core import calibration
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects import adt

    seq_dir = Path(seq_dir_str)
    seq_name = seq_dir.name
    out_seq_dir = Path(out_root_str) / "sequences" / seq_name
    done_marker = out_seq_dir / ".done"

    if done_marker.is_file() and (not overwrite):
        meta = json.loads((out_seq_dir / "meta.json").read_text(encoding="utf-8"))
        return {
            "name": seq_name,
            "status": "skipped_existing",
            "num_frames": meta["num_frames"],
            "has_depth": meta["has_depth"],
        }

    if not (seq_dir / "video.vrs").is_file() or not (seq_dir / "aria_trajectory.csv").is_file():
        return {"name": seq_name, "status": "skipped_incomplete", "num_frames": 0, "has_depth": False}

    t_start = time.time()
    try:
        paths = adt.AriaDigitalTwinDataPathsProvider(str(seq_dir)).get_datapaths()
        dp = adt.AriaDigitalTwinDataProvider(paths)
        sid = StreamId("214-1")
        ts_ns = dp.get_aria_device_capture_timestamps_ns(sid)
        if not ts_ns or len(ts_ns) < 16:
            return {"name": seq_name, "status": "skipped_short", "num_frames": 0, "has_depth": False}

        src_calib = dp.get_aria_camera_calibration(sid)
        focal = float(image_size) * 0.5  # 90-deg horizontal & vertical FOV pinhole
        pinhole_raw = calibration.get_linear_camera_calibration(
            image_size,
            image_size,
            focal,
            "camera-rgb",
            src_calib.get_transform_device_camera(),
        )
        pinhole_upright = calibration.rotate_camera_calib_cw90deg(pinhole_raw)
        T_dev_cam_up = pinhole_upright.get_transform_device_camera().to_matrix().astype(np.float64)
        fx, fy, cx, cy = [float(v) for v in pinhole_upright.get_projection_params()[:4]]

        has_depth_vrs = (seq_dir / "depth_images.vrs").is_file() and (
            (seq_dir / "depth_images.vrs").stat().st_size > 1024 * 1024
        )

        # Subsample candidate timestamps near target_fps, then filter stationary frames by motion threshold
        min_dt_ns = int(1e9 / max(target_fps, 0.25))
        selected_indices: List[int] = []
        selected_poses: List[np.ndarray] = []
        selected_ts_sec: List[float] = []
        last_t = -10**18
        last_pose: Optional[np.ndarray] = None
        t0_ns = int(ts_ns[0])

        for idx, t_ns in enumerate(ts_ns):
            if int(t_ns) - last_t < min_dt_ns:
                continue
            pose_data = dp.get_aria_3d_pose_by_timestamp_ns(t_ns)
            if not pose_data.is_valid():
                continue
            c2w = (pose_data.data().transform_scene_device.to_matrix() @ T_dev_cam_up).astype(np.float32)
            if not np.isfinite(c2w).all():
                continue
            if last_pose is not None:
                trans = float(np.linalg.norm(c2w[:3, 3] - last_pose[:3, 3]))
                rot = _rotation_angle_deg(last_pose[:3, :3], c2w[:3, :3])
                if trans < min_trans_m and rot < min_rot_deg:
                    continue
            selected_indices.append(idx)
            selected_poses.append(c2w)
            selected_ts_sec.append(float((int(t_ns) - t0_ns) / 1e9))
            last_t = int(t_ns)
            last_pose = c2w
            if len(selected_indices) >= max_frames_per_seq:
                break

        if len(selected_indices) < 8:
            return {"name": seq_name, "status": "skipped_few_valid_frames", "num_frames": 0, "has_depth": False}

        rgb_dir = out_seq_dir / "rgb"
        dep_dir = out_seq_dir / "depth"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        dep_dir.mkdir(parents=True, exist_ok=True)

        valid_poses: List[np.ndarray] = []
        valid_ts: List[float] = []
        depths_for_cov: List[Optional[np.ndarray]] = []
        depth_valid_count = 0

        for out_i, (src_idx, c2w, t_sec) in enumerate(zip(selected_indices, selected_poses, selected_ts_sec)):
            t_ns = ts_ns[src_idx]
            img_data = dp.get_aria_image_by_timestamp_ns(t_ns, sid)
            if not img_data.is_valid():
                continue
            raw_rgb = img_data.data().to_numpy_array()
            rect_rgb = calibration.distort_by_calibration(raw_rgb, pinhole_raw, src_calib)
            up_rgb = np.rot90(rect_rgb, k=-1).copy()

            frame_id = len(valid_poses)
            Image.fromarray(up_rgb).save(rgb_dir / f"{frame_id:06d}.jpg", quality=95)

            dep_arr: Optional[np.ndarray] = None
            if has_depth_vrs:
                dep_data = dp.get_depth_image_by_timestamp_ns(t_ns, sid)
                if dep_data.is_valid():
                    raw_dep = dep_data.data().to_numpy_array()
                    rect_dep = calibration.distort_depth_by_calibration(raw_dep, pinhole_raw, src_calib)
                    up_dep = np.rot90(rect_dep, k=-1).copy()
                    Image.fromarray(up_dep.astype(np.uint16)).save(dep_dir / f"{frame_id:06d}.png")
                    dep_arr = up_dep
                    depth_valid_count += 1

            valid_poses.append(c2w)
            valid_ts.append(t_sec)
            depths_for_cov.append(dep_arr)

        n_saved = len(valid_poses)
        if n_saved < 8:
            return {"name": seq_name, "status": "skipped_save_few", "num_frames": n_saved, "has_depth": False}

        poses_np = np.stack(valid_poses, axis=0).astype(np.float32)
        ts_np = np.asarray(valid_ts, dtype=np.float32)
        cov_np = _compute_covisibility_matrix(poses_np, depths_for_cov, fx, fy, cx, cy, image_size)

        np.save(out_seq_dir / "poses.npy", poses_np)
        np.save(out_seq_dir / "timestamps.npy", ts_np)
        np.save(out_seq_dir / "covisibility.npy", cov_np)

        has_depth_final = depth_valid_count == n_saved
        meta = {
            "name": seq_name,
            "source": "project_aria_adt",
            "num_frames": n_saved,
            "image_height": image_size,
            "image_width": image_size,
            "camera_model": "pinhole_rectified_upright",
            "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "has_depth": has_depth_final,
            "depth_unit": "millimeters_uint16",
            "caption": _build_caption(seq_dir),
            "duration_sec": float(ts_np[-1] - ts_np[0]),
        }
        (out_seq_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        done_marker.write_text("ok\n", encoding="utf-8")

        return {
            "name": seq_name,
            "status": "ok",
            "num_frames": n_saved,
            "has_depth": has_depth_final,
            "elapsed_s": round(time.time() - t_start, 2),
        }
    except Exception as exc:
        return {"name": seq_name, "status": f"error: {exc}", "num_frames": 0, "has_depth": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Project Aria ADT into Atlas standardized format")
    parser.add_argument("--input-root", type=str, default="/mnt/bn/adt/projectaria_tools_adt_data")
    parser.add_argument("--output-root", type=str, default="/mnt/bn/adt/atlas_training/datasets/aria_adt_atlas")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--target-fps", type=float, default=2.0)
    parser.add_argument("--max-frames-per-seq", type=int, default=160)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-seqs", type=int, default=0, help="0 = process all sequences")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    in_root = Path(args.input_root)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    seq_dirs = sorted([p for p in in_root.iterdir() if p.is_dir() and (p / "video.vrs").is_file()])
    if args.max_seqs > 0:
        seq_dirs = seq_dirs[: args.max_seqs]

    print(f"[Aria ADT Preprocess] Found {len(seq_dirs)} sequences | workers={args.workers} | size={args.image_size}")
    t0 = time.time()
    results: List[Dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                process_one_sequence,
                str(p),
                str(out_root),
                args.image_size,
                args.target_fps,
                args.max_frames_per_seq,
                0.04,
                2.5,
                args.overwrite,
            )
            for p in seq_dirs
        ]
        for done_i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if done_i % 10 == 0 or done_i == len(seq_dirs) or res["status"].startswith("error"):
                print(
                    f"  [{done_i:03d}/{len(seq_dirs):03d}] {res['name']}: "
                    f"{res['status']} (frames={res['num_frames']}, depth={res['has_depth']})",
                    flush=True,
                )

    valid_seqs = sorted(
        [r for r in results if r["status"] in ("ok", "skipped_existing") and r["num_frames"] >= 8],
        key=lambda x: x["name"],
    )
    # Deterministic 90/10 train/val split by sequence index (stride every 10th seq -> val)
    val_step = max(2, int(round(1.0 / max(args.val_ratio, 0.01))))
    train_list: List[Dict[str, Any]] = []
    val_list: List[Dict[str, Any]] = []
    for idx, entry in enumerate(valid_seqs):
        rec = {
            "name": entry["name"],
            "num_frames": entry["num_frames"],
            "has_depth": entry["has_depth"],
        }
        if idx % val_step == 0 and len(valid_seqs) >= 4:
            val_list.append(rec)
        else:
            train_list.append(rec)

    manifest = {
        "schema_version": "1.0.0",
        "dataset": "project_aria_adt_atlas",
        "image_size": args.image_size,
        "total_sequences": len(valid_seqs),
        "total_frames": sum(r["num_frames"] for r in valid_seqs),
        "sequences_with_depth": sum(1 for r in valid_seqs if r["has_depth"]),
        "elapsed_sec": round(time.time() - t0, 2),
        "splits": {"train": train_list, "val": val_list},
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[Done in {manifest['elapsed_sec']}s] Valid seqs={manifest['total_sequences']} "
        f"(depth={manifest['sequences_with_depth']}), Total frames={manifest['total_frames']}, "
        f"train={len(train_list)}, val={len(val_list)}"
    )


if __name__ == "__main__":
    main()
