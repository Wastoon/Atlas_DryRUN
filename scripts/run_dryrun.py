#!/usr/bin/env python3
"""End-to-end Dry-Run training, multi-order rollout & Atlas-3D verification with W&B logging."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas import (
    Atlas3DConfig,
    Atlas3DModel,
    AtlasConfig,
    AtlasModel,
    AtlasRolloutEngine,
    PatchLatentCodec,
    TargetViewQuery,
    compute_packed_teacher_forcing_loss,
    generate_procedural_4d_world,
    scene_to_training_sample,
)


def _tensor_views_to_grid_pil(rgb_views: torch.Tensor) -> Image.Image:
    """ Stack [V, 3, H, W] in [-1, 1] horizontally into a single PIL image."""
    arr = ((rgb_views.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).numpy()
    strips = [np.transpose(arr[i], (1, 2, 0)) for i in range(arr.shape[0])]
    grid = np.concatenate(strips, axis=1)
    return Image.fromarray(grid)


def _depth_views_to_grid_pil(depths: List[torch.Tensor]) -> Image.Image:
    """Colorize [H, W] depth maps (near=red, far=blue) horizontally into a single PIL image."""
    d_stack = torch.stack([d.detach().cpu() for d in depths], dim=0)
    d_min = float(d_stack.min().item())
    d_max = float(d_stack.max().item())
    norm = ((d_stack - d_min) / max(d_max - d_min, 1e-5)).clamp(0.0, 1.0).numpy()
    strips = []
    for i in range(norm.shape[0]):
        n = norm[i]
        rgb = np.stack([(1.0 - n) * 240.0, (1.0 - np.abs(2.0 * n - 1.0)) * 140.0, n * 240.0], axis=-1)
        strips.append(rgb.astype(np.uint8))
    return Image.fromarray(np.concatenate(strips, axis=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Atlas & Atlas-3D End-to-End Dry-Run")
    parser.add_argument("--steps", type=int, default=40, help="Atlas view-synthesis training steps")
    parser.add_argument("--steps-3d", type=int, default=20, help="Atlas-3D depth/3DGS post-training steps")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak learning rate")
    parser.add_argument("--image-size", type=int, default=64, help="Image resolution (multiple of 16)")
    parser.add_argument("--num-views", type=int, default=6, help="Views per 4D sequence")
    parser.add_argument("--wandb-mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb-project", type=str, default="Atlas_DryRUN")
    parser.add_argument("--output-dir", type=str, default="outputs/dryrun")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Keep float32 CPU by default for bit-exact SE(3) & QR/pinv stability across platforms
    device = torch.device("cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=32)
    model = AtlasModel(cfg).to(device)
    codec = PatchLatentCodec(in_channels=3, latent_channels=cfg.latent_channels, patch_stride=16).to(device)
    param_info = model.count_parameters()

    wb_run = None
    if args.wandb_mode != "disabled":
        try:
            import wandb

            os.environ["WANDB_MODE"] = args.wandb_mode
            os.environ["WANDB_DIR"] = str(out_dir)
            wb_run = wandb.init(
                project=args.wandb_project,
                name=f"atlas-dryrun-{int(time.time())}",
                mode=args.wandb_mode,
                dir=str(out_dir),
                config={
                    "model_config": cfg.__dict__,
                    "params": param_info,
                    "steps": args.steps,
                    "steps_3d": args.steps_3d,
                    "image_size": args.image_size,
                    "num_views": args.num_views,
                },
            )
        except Exception as exc:
            print(f"[warn] W&B init fallback ({exc}); continuing with JSON metrics log.")

    # Build procedural 4D multi-view training worlds across the 5 lane view orders
    lane_orders = [
        "sequential",
        "reverse",
        "random_interpolation",
        "keyframes_fill_greedy",
        "keyframes_fill_time_sorted",
    ]
    scenes = [
        generate_procedural_4d_world(
            num_views=args.num_views,
            height=args.image_size,
            width=args.image_size,
            dynamic=(i % 2 == 0),
            seed=args.seed + i,
            device=device,
        )
        for i in range(2)
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    history: List[Dict[str, float]] = []

    print(f"[Atlas DryRun] Model={cfg.name} | Params={param_info['total']:,} | Device={device}")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        lane = lane_orders[(step - 1) % len(lane_orders)]
        packed_samples = []
        for s in scenes:
            txt_hid = model.text_projector.encode_prompt_fallback(s.caption, max_tokens=16, device=device)
            packed_samples.append(
                scene_to_training_sample(s, codec, txt_hid, lane_order=lane, augment_scale=True)
            )

        loss, metrics = compute_packed_teacher_forcing_loss(
            model=model,
            samples=packed_samples,
            config=cfg,
            apply_dropout=True,
        )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        row = {
            "phase": 1.0,
            "step": float(step),
            "train/velocity_mse_loss": metrics["loss_velocity_mse"],
            "train/x_pred_mse": metrics["x_pred_mse"],
            "train/grad_norm": grad_norm,
            "train/packed_tokens": metrics["packed_tokens"],
        }
        history.append(row)
        if wb_run is not None:
            wb_run.log(row, step=step)
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                f"  [Phase 1 NVS | Step {step:03d}/{args.steps:03d}] "
                f"vel_mse={metrics['loss_velocity_mse']:.4f} | x_mse={metrics['x_pred_mse']:.4f} | lane={lane}"
            )

    # Evaluate Sequential vs Bit-Reversal vs Hierarchical rollouts with Camera CFG
    model.eval()
    eval_scene = scenes[0]
    eval_txt = model.text_projector.encode_prompt_fallback(eval_scene.caption, max_tokens=16, device=device)
    eval_sample = scene_to_training_sample(
        eval_scene, codec, eval_txt, lane_order="sequential", augment_scale=False
    )
    cond_inputs = eval_sample.views[:2]
    target_gt = eval_sample.views[2:]
    queries = [
        TargetViewQuery(
            latent_grid_hw=(v.latent.shape[0], v.latent.shape[1]),
            timestamp=v.timestamp,
            camera=v.camera,
            cam_to_world=v.cam_to_world,
        )
        for v in target_gt
    ]

    engine = AtlasRolloutEngine(model, num_steps=12, camera_cfg_scale=1.5)
    rollout_results: Dict[str, float] = {}
    media_payload = {}

    gt_rgb_grid = _tensor_views_to_grid_pil(eval_scene.rgb_images[2:])
    gt_rgb_grid.save(out_dir / "gt_target_views.png")

    for mode_name, fn in [
        ("sequential", lambda: engine.rollout_sequential(cond_inputs, queries, text_hidden=eval_txt)),
        ("bit_reversal", lambda: engine.rollout_bit_reversal(cond_inputs, queries, text_hidden=eval_txt)),
        (
            "hierarchical",
            lambda: engine.rollout_hierarchical(
                cond_inputs, queries, keyframe_stride=2, text_hidden=eval_txt
            ),
        ),
    ]:
        gen_lats = fn()
        gen_stack = torch.stack(gen_lats, dim=0)
        gt_stack = torch.stack([v.latent for v in target_gt], dim=0)
        lat_mse = float((gen_stack - gt_stack).pow(2).mean().item())
        rollout_results[f"eval/{mode_name}_latent_mse"] = lat_mse

        gen_rgb = codec.decode(gen_stack)
        pil_img = _tensor_views_to_grid_pil(gen_rgb)
        img_path = out_dir / f"rollout_{mode_name}.png"
        pil_img.save(img_path)
        if wb_run is not None:
            import wandb

            media_payload[f"media/rollout_{mode_name}"] = wandb.Image(pil_img, caption=f"{mode_name} rollout")

    print(f"  [Rollout Eval] {rollout_results}")

    # Phase 2: Post-train Atlas-3D (1-step pixel-space depth + Two-Pass Scheduled Sampling + 3DGS)
    atlas3d = Atlas3DModel(model, Atlas3DConfig()).to(device)
    atlas3d.train()
    opt3d = torch.optim.AdamW(atlas3d.parameters(), lr=args.lr * 0.5, betas=(0.9, 0.95), weight_decay=0.01)

    eval_lats = codec.encode(eval_scene.rgb_images)
    posed_views_3d = [
        eval_sample.views[i].__class__(
            latent=eval_lats[i],
            timestamp=eval_scene.timestamps[i],
            camera=eval_scene.cameras[i],
            cam_to_world=eval_scene.cam_to_worlds[i],
        )
        for i in range(args.num_views)
    ]
    gt_depths = [eval_scene.depth_maps[i] for i in range(args.num_views)]
    gt_valids = [eval_scene.valid_masks[i] for i in range(args.num_views)]

    last_3d_metrics: Dict[str, float] = {}
    for step3d in range(1, args.steps_3d + 1):
        opt3d.zero_grad()
        loss_d, m_d = atlas3d.two_pass_scheduled_sampling_loss(posed_views_3d, gt_depths, gt_valids)

        # Also exercise feedforward 3DGS branch + voxel merging + capped regularization on view 0
        pred_log_d, pred_conf_s, h_slices = atlas3d.predict_depth_teacher_forcing(
            posed_views_3d[:2],
            [torch.log(d.clamp_min(1e-3)) for d in gt_depths[:2]],
            gt_valids[:2],
        )
        cloud = atlas3d.reconstruct_gaussians_from_view(
            eval_scene.rgb_images[0],
            h_slices[0],
            pred_log_d[0],
            pred_conf_s[0],
            eval_scene.cameras[0],
            eval_scene.cam_to_worlds[0],
            merge_voxels=True,
        )
        loss_gs_reg = atlas3d.gaussian_regularization_loss(cloud)
        total_3d_loss = loss_d + loss_gs_reg
        total_3d_loss.backward()
        torch.nn.utils.clip_grad_norm_(atlas3d.parameters(), 1.0)
        opt3d.step()

        last_3d_metrics = {
            "atlas3d/depth_loss": m_d["loss_depth"],
            "atlas3d/abs_rel": m_d["abs_rel"],
            "atlas3d/gs_reg_loss": float(loss_gs_reg.detach().item()),
            "atlas3d/merged_gaussians": float(cloud.positions.shape[0]),
        }
        if wb_run is not None:
            wb_run.log(last_3d_metrics, step=args.steps + step3d)
        if step3d == 1 or step3d % 10 == 0 or step3d == args.steps_3d:
            print(
                f"  [Phase 2 Atlas-3D | Step {step3d:03d}/{args.steps_3d:03d}] "
                f"depth_loss={m_d['loss_depth']:.4f} | abs_rel={m_d['abs_rel']:.4f} | "
                f"gaussians={cloud.positions.shape[0]}"
            )

    atlas3d.eval()
    infer_depths, _ = atlas3d.infer_depths_autoregressive(
        posed_views_3d, image_hw=(args.image_size, args.image_size)
    )
    depth_pil = _depth_views_to_grid_pil(infer_depths)
    depth_pil.save(out_dir / "atlas3d_predicted_depths.png")
    if wb_run is not None:
        import wandb

        media_payload["media/gt_target_views"] = wandb.Image(gt_rgb_grid, caption="Ground-truth target views")
        media_payload["media/atlas3d_depths"] = wandb.Image(depth_pil, caption="Atlas-3D 1-step depths")
        wb_run.log({**rollout_results, **media_payload}, step=args.steps + args.steps_3d + 1)
        wb_run.finish()

    elapsed = time.time() - t0
    summary = {
        "model": cfg.name,
        "parameters": param_info,
        "elapsed_sec": round(elapsed, 2),
        "initial_velocity_mse": history[0]["train/velocity_mse_loss"],
        "final_velocity_mse": history[-1]["train/velocity_mse_loss"],
        "rollout_eval": rollout_results,
        "atlas3d_final": last_3d_metrics,
    }
    summary_path = out_dir / "dryrun_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Atlas DryRun Complete in {elapsed:.1f}s] Summary written to {summary_path}")


if __name__ == "__main__":
    main()
