#!/usr/bin/env python3
"""Export multi-view novel-view rollout video (MP4/GIF) and 3D Gaussian Splatting (.ply) from trained Atlas & Atlas-3D."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas import (
    Atlas3DConfig,
    Atlas3DModel,
    AtlasConfig,
    AtlasModel,
    AtlasRolloutEngine,
    PosedViewSample,
    TargetViewQuery,
    normalize_and_augment_scene_scale,
)
from atlas.dataset import AtlasMultiViewDataset, make_pinhole_from_tensor
from atlas.device import resolve_device_type, set_current_device
from atlas.vae_adapter import build_latent_codec

SH_C0 = 0.28209479177387814


def _tensor_to_pil(rgb: torch.Tensor) -> Image.Image:
    arr = ((rgb.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).numpy()
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def _depth_to_pil(depth: torch.Tensor) -> Image.Image:
    d = depth.detach().cpu().float()
    lo = float(torch.quantile(d.reshape(-1), 0.02).item())
    hi = float(torch.quantile(d.reshape(-1), 0.98).item())
    norm = ((d - lo) / max(hi - lo, 1e-5)).clamp(0.0, 1.0).numpy()
    rgb = np.stack(
        [(1.0 - norm) * 240.0, (1.0 - np.abs(2.0 * norm - 1.0)) * 160.0, norm * 240.0],
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(rgb)


def _write_3dgs_ply(
    path: Path,
    positions: np.ndarray,
    scales: np.ndarray,
    quaternions: np.ndarray,
    opacities: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Write standard binary-little-endian 3D Gaussian Splatting .ply (SuperSplat / SIBR compatible)."""
    n = int(positions.shape[0])
    f_dc = (colors.astype(np.float32) - 0.5) / SH_C0
    opa_clamped = np.clip(opacities.astype(np.float32), 1e-4, 1.0 - 1e-4)
    opa_logit = np.log(opa_clamped / (1.0 - opa_clamped))
    log_scales = np.log(np.clip(scales.astype(np.float32), 1e-6, 10.0))
    quats = quaternions.astype(np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-6, None)

    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property float f_dc_0",
            "property float f_dc_1",
            "property float f_dc_2",
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header\n",
        ]
    ).encode("ascii")

    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ]
    )
    buf = np.zeros(n, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    buf["f_dc_0"], buf["f_dc_1"], buf["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    buf["opacity"] = opa_logit
    buf["scale_0"], buf["scale_1"], buf["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    buf["rot_0"], buf["rot_1"], buf["rot_2"], buf["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    with path.open("wb") as f:
        f.write(header)
        buf.tofile(f)


def _write_rgb_pointcloud_ply(path: Path, positions: np.ndarray, colors: np.ndarray) -> None:
    """Write standard RGB point cloud .ply for MeshLab / CloudCompare / Open3D."""
    n = int(positions.shape[0])
    rgb_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header\n",
        ]
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    buf = np.zeros(n, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    buf["r"], buf["g"], buf["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    with path.open("wb") as f:
        f.write(header)
        buf.tofile(f)


def _save_video_and_gif(frames: List[Image.Image], out_dir: Path, stem: str, fps: int = 3) -> List[str]:
    saved: List[str] = []
    gif_path = out_dir / f"{stem}.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(fps, 1)),
        loop=0,
    )
    saved.append(str(gif_path))

    mp4_path = out_dir / f"{stem}.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_dir = out_dir / f"_tmp_{stem}_frames"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames):
            fr.save(tmp_dir / f"frame_{i:04d}.png")
        cmd = [
            ffmpeg_bin, "-y", "-framerate", str(fps),
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if res.returncode == 0 and mp4_path.is_file():
            saved.append(str(mp4_path))
    else:
        try:
            import imageio.v2 as imageio

            imageio.mimsave(str(mp4_path), [np.asarray(f) for f in frames], fps=fps)
            if mp4_path.is_file():
                saved.append(str(mp4_path))
        except Exception:
            pass
    return saved


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Atlas rollout video + Atlas-3D 3DGS PLY")
    parser.add_argument("--nvs-ckpt", type=str, required=True)
    parser.add_argument("--atlas3d-ckpt", type=str, default="")
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--vae-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device-type", type=str, default="auto", choices=["auto", "npu", "cuda", "cpu"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-views", type=int, default=12)
    parser.add_argument("--num-cond", type=int, default=2)
    parser.add_argument("--val-idx", type=int, default=0)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--stride-3dgs", type=int, default=2, help="Spatial subsample stride for compact PLY")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = set_current_device(resolve_device_type(args.device_type), 0)
    print(f"[Export] device={device} | nvs_ckpt={args.nvs_ckpt}", flush=True)

    codec = build_latent_codec(args.vae_path, fallback_latent_channels=16, device=device, dtype=torch.float32)

    ckpt = torch.load(args.nvs_ckpt, map_location=device)
    cfg = AtlasConfig(**ckpt["config"])
    model = AtlasModel(cfg, recompute_swiglu=False, checkpoint_local_layers=False).to(device).eval()
    state = ckpt.get("ema", ckpt["model"])
    model.load_state_dict(state)

    val_ds = AtlasMultiViewDataset(
        dataset_root=args.dataset_root,
        split="val",
        num_views=args.num_views,
        image_size=args.image_size,
        require_depth=False,
        samples_per_epoch=32,
        seed=42 + 999,
    )
    item = val_ds[args.val_idx]
    rgb = item["rgb_images"].to(device)
    dep = item["depth_maps"].to(device)
    c2w = item["cam_to_worlds"].to(device)
    ts = item["timestamps"]
    cam = make_pinhole_from_tensor(item["intrinsics"])
    c2w_s, _, _ = normalize_and_augment_scene_scale(c2w, dep, augment=False)
    lats = codec.encode(rgb)
    txt_hid = model.text_projector.encode_prompt_fallback(item["caption"], max_tokens=32, device=device)

    all_views = [
        PosedViewSample(lats[i], float(ts[i].item()), cam, c2w_s[i])
        for i in range(lats.shape[0])
    ]
    cond_in = all_views[: args.num_cond]
    tgt_gt = all_views[args.num_cond :]
    queries = [
        TargetViewQuery((v.latent.shape[0], v.latent.shape[1]), v.timestamp, v.camera, v.cam_to_world)
        for v in tgt_gt
    ]

    engine = AtlasRolloutEngine(model, num_steps=args.eval_steps, camera_cfg_scale=args.cfg_scale)
    gen_seq = engine.rollout_sequential(cond_in, queries, txt_hid)
    gen_bit = engine.rollout_bit_reversal(cond_in, queries, txt_hid)

    seq_stack = torch.stack(gen_seq, dim=0)
    bit_stack = torch.stack(gen_bit, dim=0)
    gt_stack = torch.stack([v.latent for v in tgt_gt], dim=0)
    seq_mse = float((seq_stack - gt_stack).pow(2).mean().item())
    bit_mse = float((bit_stack - gt_stack).pow(2).mean().item())

    seq_rgb = codec.decode(seq_stack)
    bit_rgb = codec.decode(bit_stack)
    gt_rgb = rgb[args.num_cond :]

    # Build labeled side-by-side frames: [GT | Sequential | Bit-Reversal]
    video_frames: List[Image.Image] = []
    for i in range(len(tgt_gt)):
        p_gt = _tensor_to_pil(gt_rgb[i])
        p_sq = _tensor_to_pil(seq_rgb[i])
        p_br = _tensor_to_pil(bit_rgb[i])
        w, h = p_gt.size
        canvas = Image.new("RGB", (w * 3 + 8, h + 24), (20, 20, 20))
        canvas.paste(p_gt, (0, 24))
        canvas.paste(p_sq, (w + 4, 24))
        canvas.paste(p_br, (2 * w + 8, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), f"GT (view {i + args.num_cond})", fill=(235, 235, 235))
        draw.text((w + 12, 4), f"Atlas Sequential (mse={seq_mse:.3f})", fill=(140, 235, 160))
        draw.text((2 * w + 16, 4), f"Atlas Bit-Reversal (mse={bit_mse:.3f})", fill=(140, 200, 255))
        video_frames.append(canvas)

    media_files = _save_video_and_gif(video_frames, out_dir, "atlas_rollout_comparison", fps=3)
    print(f"[Export] Saved rollout media: {media_files}", flush=True)

    summary = {
        "nvs_ckpt": args.nvs_ckpt,
        "atlas3d_ckpt": args.atlas3d_ckpt,
        "val_idx": args.val_idx,
        "seq_latent_mse": seq_mse,
        "bitrev_latent_mse": bit_mse,
        "media_files": media_files,
    }

    # Optional Atlas-3D depth & 3DGS PLY export
    if args.atlas3d_ckpt and Path(args.atlas3d_ckpt).is_file():
        ckpt3d = torch.load(args.atlas3d_ckpt, map_location=device)
        atlas3d = Atlas3DModel(model, Atlas3DConfig()).to(device).eval()
        atlas3d.load_state_dict(ckpt3d["atlas3d"])

        # Combine conditioning views + generated sequential views for full 12-view 3D reconstruction
        recon_views = cond_in + [
            PosedViewSample(gen_seq[i], queries[i].timestamp, queries[i].camera, queries[i].cam_to_world)
            for i in range(len(gen_seq))
        ]
        recon_rgbs = torch.cat([rgb[: args.num_cond], seq_rgb], dim=0)
        pred_depths, pred_confs = atlas3d.infer_depths_autoregressive(
            recon_views, image_hw=(args.image_size, args.image_size)
        )

        # Save per-view normalized depth strip
        d_pils = [_depth_to_pil(d) for d in pred_depths]
        d_strip = Image.fromarray(np.concatenate([np.asarray(p) for p in d_pils], axis=1))
        d_strip_path = out_dir / "atlas3d_depths_per_view.png"
        d_strip.save(d_strip_path)

        # Unproject all views into unified world-space 3D Gaussian cloud
        all_pos, all_scl, all_q, all_opa, all_col = [], [], [], [], []
        s = max(1, args.stride_3dgs)
        H, W = args.image_size, args.image_size
        focal = float(item["intrinsics"][0].item())
        ys, xs = torch.meshgrid(
            torch.arange(0, H, s, device=device, dtype=torch.float32) + 0.5,
            torch.arange(0, W, s, device=device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        uv = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
        rays_cam = cam.pixel_to_camera_ray(uv)
        cos_theta = rays_cam[:, 2].clamp_min(0.1)

        for v_idx, vw in enumerate(recon_views):
            d_sub = pred_depths[v_idx][::s, ::s].reshape(-1).clamp(0.1, 25.0)
            c_sub = pred_confs[v_idx][::s, ::s].reshape(-1)
            rgb_sub = ((recon_rgbs[v_idx][:, ::s, ::s] + 1.0) * 0.5).clamp(0.0, 1.0).permute(1, 2, 0).reshape(-1, 3)

            c2w_v = vw.cam_to_world.to(device=device, dtype=torch.float32)
            rays_w = F.normalize(torch.matmul(rays_cam, c2w_v[:3, :3].T), dim=-1)
            pos = c2w_v[:3, 3].unsqueeze(0) + (d_sub / cos_theta).unsqueeze(-1) * rays_w
            footprint = (d_sub * float(s) / max(focal, 1.0)).unsqueeze(-1).expand(-1, 3)
            quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).expand(pos.shape[0], 4)
            opas = torch.sigmoid(torch.log(c_sub.clamp_min(1.0) - 1.0 + 1e-3)).clamp(0.2, 0.95)

            all_pos.append(pos.cpu().numpy())
            all_scl.append(footprint.cpu().numpy())
            all_q.append(quats.cpu().numpy())
            all_opa.append(opas.cpu().numpy())
            all_col.append(rgb_sub.cpu().numpy())

        pos_np = np.concatenate(all_pos, axis=0)
        scl_np = np.concatenate(all_scl, axis=0)
        q_np = np.concatenate(all_q, axis=0)
        opa_np = np.concatenate(all_opa, axis=0)
        col_np = np.concatenate(all_col, axis=0)

        gs_ply = out_dir / "atlas3d_scene_3dgs.ply"
        pc_ply = out_dir / "atlas3d_pointcloud_rgb.ply"
        _write_3dgs_ply(gs_ply, pos_np, scl_np, q_np, opa_np, col_np)
        _write_rgb_pointcloud_ply(pc_ply, pos_np, col_np)
        summary["atlas3d_depths_png"] = str(d_strip_path)
        summary["atlas3d_3dgs_ply"] = str(gs_ply)
        summary["atlas3d_pointcloud_ply"] = str(pc_ply)
        summary["num_gaussians"] = int(pos_np.shape[0])
        summary["depth_median_m"] = float(torch.stack(pred_depths).median().item())
        print(f"[Export] Saved 3DGS PLY ({pos_np.shape[0]:,} Gaussians): {gs_ply}", flush=True)

    (out_dir / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
