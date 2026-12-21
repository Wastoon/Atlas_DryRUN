#!/usr/bin/env python3
"""Production H20 96GB (and multi-GPU DDP / V100 / CPU preflight) trainer for Atlas & Atlas-3D.

Features:
  - Single-GPU or multi-GPU `torchrun` DDP (NCCL on CUDA, CPU fallback for pre-flight checks)
  - Native Hopper BF16 autocast on H20/H100/A100, auto FP16+GradScaler on V100, FP32 on CPU
  - Frozen local SDXL/FLUX VAE via FrozenDiffusersVAEAdapter (zero internet required on H20)
  - Double-sequence teacher forcing with 5 view orders, FPS scale anchors & scale augmentation
  - Exponential Moving Average (EMA) weights, cosine+warmup LR schedule, resume-safe checkpoints
  - Periodic validation rollout (Sequential vs Bit-Reversal vs Hierarchical) + Atlas-3D Phase 2
  - Native Weights & Biases (`wandb`) logging of curves, throughput, and rendered RGB/Depth grids
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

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
    TrainingSequenceSample,
    compute_packed_teacher_forcing_loss,
    normalize_and_augment_scene_scale,
    sample_scale_anchors_fps,
)
from atlas.dataset import AtlasMultiViewDataset, make_pinhole_from_tensor
from atlas.device import (
    autocast_context,
    configure_hardware_flags,
    init_distributed_device,
    make_grad_scaler,
    max_memory_allocated_gb,
    select_amp_dtype,
)
from atlas.vae_adapter import build_latent_codec


def _views_to_grid_pil(rgb_views: torch.Tensor) -> Image.Image:
    arr = ((rgb_views.detach().cpu().float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).numpy()
    strips = [np.transpose(arr[i], (1, 2, 0)) for i in range(arr.shape[0])]
    return Image.fromarray(np.concatenate(strips, axis=1))


def _depths_to_grid_pil(depths: List[torch.Tensor]) -> Image.Image:
    d_stack = torch.stack([d.detach().cpu().float() for d in depths], dim=0)
    d_min, d_max = float(d_stack.min().item()), float(d_stack.max().item())
    norm = ((d_stack - d_min) / max(d_max - d_min, 1e-5)).clamp(0.0, 1.0).numpy()
    strips = [
        np.stack([(1.0 - n) * 240.0, (1.0 - np.abs(2.0 * n - 1.0)) * 140.0, n * 240.0], axis=-1).astype(np.uint8)
        for n in norm
    ]
    return Image.fromarray(np.concatenate(strips, axis=1))


def _pil_to_chw_uint8(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1))


def _stack_comparison_pil(gt_img: Image.Image, seq_img: Image.Image, bit_img: Image.Image) -> Image.Image:
    imgs = [np.asarray(im.convert("RGB"), dtype=np.uint8) for im in (gt_img, seq_img, bit_img)]
    w = min(im.shape[1] for im in imgs)
    cropped = [im[:, :w, :] for im in imgs]
    sep = np.full((4, w, 3), 32, dtype=np.uint8)
    return Image.fromarray(np.concatenate([cropped[0], sep, cropped[1], sep, cropped[2]], axis=0))


def _collate_identity(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return batch


def _ema_decay_at_step(step: int, max_decay: float) -> float:
    """Standard diffusion EMA warmup so muP zero-init weights are not frozen at early steps."""
    return min(float(max_decay), float(1 + step) / float(10 + step))


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def _lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _raw_item_to_training_sample(
    item: Dict[str, Any],
    model_raw: AtlasModel,
    codec: torch.nn.Module,
    device: torch.device,
    augment_scale: bool = True,
    max_text_tokens: int = 32,
) -> TrainingSequenceSample:
    rgb = item["rgb_images"].to(device, non_blocking=True)  # [V, 3, H, W]
    dep = item["depth_maps"].to(device, non_blocking=True)  # [V, H, W]
    val = item["valid_masks"].to(device, non_blocking=True)  # [V, H, W]
    c2w = item["cam_to_worlds"].to(device, non_blocking=True)  # [V, 4, 4]
    ts = item["timestamps"]
    cam = make_pinhole_from_tensor(item["intrinsics"])

    c2w_s, dep_s, _ = normalize_and_augment_scene_scale(c2w, dep, augment=augment_scale)
    with torch.no_grad():
        latents = codec.encode(rgb)  # [V, gh, gw, d_z]

    txt_hid = model_raw.text_projector.encode_prompt_fallback(
        item["caption"], max_tokens=max_text_tokens, device=device
    )

    anc_uv, anc_z = None, None
    if bool(item["has_depth"]) and bool(val[0].any()):
        anc_uv, anc_z = sample_scale_anchors_fps(dep_s[0], valid_mask=val[0], max_anchors=16, random_prefix=True)

    views = [
        PosedViewSample(
            latent=latents[i],
            timestamp=float(ts[i].item()),
            camera=cam,
            cam_to_world=c2w_s[i],
        )
        for i in range(latents.shape[0])
    ]
    _, _, H, W = rgb.shape
    return TrainingSequenceSample(
        views=views,
        text_hidden=txt_hid,
        anchor_uv=anc_uv,
        anchor_depth=anc_z,
        anchor_image_hw=(H, W),
        anchor_camera=cam,
        anchor_cam_to_world=c2w_s[0],
        anchor_timestamp=float(ts[0].item()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Atlas & Atlas-3D Production Trainer for H20 96GB / DDP")
    parser.add_argument("--dataset-root", type=str, default="/mnt/bn/adt/atlas_training/datasets/aria_adt_atlas")
    parser.add_argument("--vae-path", type=str, default="/mnt/bn/adt/atlas_training/pretrained/sdxl-vae-fp16-fix")
    parser.add_argument("--output-dir", type=str, default="/mnt/bn/adt/atlas_training/runs/h20_run")
    parser.add_argument(
        "--preset",
        type=str,
        default="atlas-h20-medium",
        choices=[
            "atlas-dryrun-tiny",
            "atlas-dryrun-small",
            "atlas-v100-120m",
            "atlas-910c-medium",
            "atlas-910c-base",
            "atlas-h20-medium",
            "atlas-h20-base",
            "atlas-5b",
        ],
    )
    parser.add_argument("--device-type", type=str, default="auto", choices=["auto", "npu", "cuda", "cpu"])
    parser.add_argument("--phase", type=str, default="nvs", choices=["nvs", "atlas3d", "both"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-views", type=int, default=8)
    parser.add_argument("--pack-size", type=int, default=1, help="Sequences packed per micro-step")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--steps-3d", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--checkpoint-local", action="store_true", default=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument(
        "--init-from",
        type=str,
        default="",
        help="Warm-start model & EMA weights from a prior stage checkpoint (e.g. 256p -> 512p) with fresh step=0 & LR schedule.",
    )
    parser.add_argument(
        "--reset-ema-on-resume",
        action="store_true",
        default=False,
        help="Re-initialize EMA weights from live model weights when resuming (useful after fixing EMA warmup).",
    )
    parser.add_argument("--tb-dir", type=str, default="", help="TensorBoard log dir (defaults to <output-dir>/tb_logs)")
    parser.add_argument("--no-tensorboard", action="store_true", default=False)
    parser.add_argument("--wandb-mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    parser.add_argument("--wandb-project", type=str, default="Atlas_H20_ADT")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, local_rank, world_size, device = init_distributed_device(args.device_type)
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    configure_hardware_flags(device)

    amp_dtype, use_scaler = select_amp_dtype(device, args.precision)
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (out_dir / "media").mkdir(parents=True, exist_ok=True)

    # 1. Load frozen pretrained VAE (local_files_only=True, zero internet required!)
    vae_dtype = amp_dtype if device.type in ("cuda", "npu") else torch.float32
    codec = build_latent_codec(args.vae_path, fallback_latent_channels=16, device=device, dtype=vae_dtype)
    latent_channels = int(codec.latent_channels)

    # 2. Build Atlas model & EMA copy
    cfg = AtlasConfig.from_preset(args.preset, latent_channels=latent_channels)
    model_raw = AtlasModel(cfg, recompute_swiglu=True, checkpoint_local_layers=args.checkpoint_local).to(device)
    ema_model = copy.deepcopy(model_raw).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_info = model_raw.count_parameters()
    if is_main:
        print(
            f"[Atlas Trainer] preset={cfg.name} | params={param_info['total']:,} | "
            f"latent_ch={latent_channels} | device={device} | world_size={world_size} | "
            f"amp={amp_dtype} | vae={args.vae_path}",
            flush=True,
        )

    model: torch.nn.Module = (
        DDP(
            model_raw,
            device_ids=[local_rank] if device.type in ("cuda", "npu") else None,
            find_unused_parameters=True,  # Safe under stochastic caption/anchor dropout
        )
        if world_size > 1
        else model_raw
    )

    # 3. Datasets & DataLoaders
    train_ds = AtlasMultiViewDataset(
        dataset_root=args.dataset_root,
        split="train",
        num_views=args.num_views,
        image_size=args.image_size,
        require_depth=(args.phase == "atlas3d"),
        samples_per_epoch=max(args.steps * args.pack_size * args.grad_accum, 256),
        seed=args.seed,
    )
    val_ds = AtlasMultiViewDataset(
        dataset_root=args.dataset_root,
        split="val",
        num_views=args.num_views,
        image_size=args.image_size,
        require_depth=(args.phase == "atlas3d"),
        samples_per_epoch=max(16, len(train_ds.sequences) // 10),
        seed=args.seed + 999,
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.pack_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=_collate_identity,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # AdamW with exact paper hyperparameters: betas=(0.9, 0.95), no WD on 1D/bias/norm (§F.3)
    decay_params, no_decay_params = [], []
    for name, p in model_raw.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    scaler = make_grad_scaler(device, enabled=use_scaler)

    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device)
        model_raw.load_state_dict(ckpt["model"])
        if args.reset_ema_on_resume or "ema" not in ckpt:
            ema_model.load_state_dict(model_raw.state_dict())
        else:
            ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        if is_main:
            ema_note = " (EMA reset from live model)" if args.reset_ema_on_resume else ""
            print(f"[Resume] Loaded checkpoint {args.resume} at step {start_step}{ema_note}", flush=True)
    elif args.init_from and Path(args.init_from).is_file():
        ckpt = torch.load(args.init_from, map_location=device)
        init_state = ckpt.get("ema", ckpt["model"])
        model_raw.load_state_dict(init_state)
        ema_model.load_state_dict(init_state)
        if is_main:
            src_step = int(ckpt.get("step", 0))
            print(
                f"[InitFrom] Warm-started model & EMA from {args.init_from} (src_step={src_step}) "
                f"for new stage (step=0, lr={args.lr:.2e})",
                flush=True,
            )

    # 4. Initialize W&B and native TensorBoard SummaryWriter on rank 0
    tb_writer = None
    if is_main and not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = Path(args.tb_dir) if args.tb_dir else (out_dir / "tb_logs")
            tb_dir.mkdir(parents=True, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=str(tb_dir))
            print(f"[TensorBoard] Writing native events to {tb_dir}", flush=True)
        except Exception as exc:
            print(f"[warn] TensorBoard init failed ({exc}); continuing without TB.", flush=True)

    wb_run = None
    if is_main and args.wandb_mode != "disabled":
        try:
            import wandb

            os.environ["WANDB_MODE"] = args.wandb_mode
            wb_run = wandb.init(
                project=args.wandb_project,
                name=f"{cfg.name}-{args.image_size}p-{int(time.time())}",
                mode=args.wandb_mode,
                dir=str(out_dir),
                config={**vars(args), "model_cfg": cfg.__dict__, "params": param_info},
            )
        except Exception as exc:
            print(f"[warn] W&B init failed ({exc}); continuing with JSONL log.", flush=True)

    metrics_log_path = out_dir / "metrics.jsonl"

    # 5. Phase 1: Autoregressive View Synthesis (Double-Sequence Teacher Forcing)
    if args.phase in ("nvs", "both"):
        data_iter = iter(train_loader)
        t_start = time.time()
        for step in range(start_step + 1, args.steps + 1):
            lr_mult = _lr_multiplier(step - 1, args.warmup_steps, args.steps)
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * lr_mult

            optimizer.zero_grad(set_to_none=True)
            accum_vel_loss = 0.0
            accum_x_mse = 0.0
            accum_tokens = 0.0

            for _ in range(args.grad_accum):
                try:
                    raw_batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    raw_batch = next(data_iter)

                samples = [
                    _raw_item_to_training_sample(item, model_raw, codec, device, augment_scale=True)
                    for item in raw_batch
                ]
                with autocast_context(device, amp_dtype):
                    loss, m = compute_packed_teacher_forcing_loss(
                        model=model,  # type: ignore[arg-type]
                        samples=samples,
                        config=cfg,
                        apply_dropout=True,
                    )
                    scaled_loss = loss / float(args.grad_accum)

                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_vel_loss += m["loss_velocity_mse"] / float(args.grad_accum)
                accum_x_mse += m["x_pred_mse"] / float(args.grad_accum)
                accum_tokens += m["packed_tokens"]

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0).item())
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            ema_decay_cur = _ema_decay_at_step(step, args.ema_decay)
            _update_ema(ema_model, model_raw, ema_decay_cur)

            if is_main and (step == 1 or step % args.log_every == 0 or step == args.steps):
                elapsed = max(time.time() - t_start, 1e-4)
                peak_gb = max_memory_allocated_gb(device)
                row = {
                    "step": step,
                    "train/velocity_mse": accum_vel_loss,
                    "train/x_pred_mse": accum_x_mse,
                    "train/grad_norm": grad_norm,
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/ema_decay": ema_decay_cur,
                    "train/tokens_per_step": accum_tokens * world_size,
                    "sys/peak_vram_gb": peak_gb,
                    "sys/steps_per_sec": (step - start_step) / elapsed,
                }
                print(
                    f"[NVS {step:05d}/{args.steps:05d}] vel_mse={accum_vel_loss:.4f} | "
                    f"x_mse={accum_x_mse:.4f} | gnorm={grad_norm:.2f} | "
                    f"lr={row['train/lr']:.2e} | ema={ema_decay_cur:.4f} | vram={peak_gb:.2f}GB",
                    flush=True,
                )
                with metrics_log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                if tb_writer is not None:
                    for k, v in row.items():
                        if k != "step":
                            tb_writer.add_scalar(k, float(v), global_step=step)
                    tb_writer.flush()
                if wb_run is not None:
                    wb_run.log(row, step=step)

            # Periodic Validation Rollout & Media Logging
            if is_main and (step % args.eval_every == 0 or step == args.steps):
                ema_model.eval()
                val_item = val_ds[0]
                val_sample = _raw_item_to_training_sample(
                    val_item, ema_model, codec, device, augment_scale=False
                )
                cond_in = val_sample.views[:2]
                tgt_gt = val_sample.views[2:]
                queries = [
                    TargetViewQuery(
                        latent_grid_hw=(v.latent.shape[0], v.latent.shape[1]),
                        timestamp=v.timestamp,
                        camera=v.camera,
                        cam_to_world=v.cam_to_world,
                    )
                    for v in tgt_gt
                ]
                engine = AtlasRolloutEngine(ema_model, num_steps=args.eval_steps, camera_cfg_scale=2.0)
                eval_metrics: Dict[str, Any] = {}
                eval_pils: Dict[str, Image.Image] = {}
                gt_grid = _views_to_grid_pil(val_item["rgb_images"][2:])
                gt_grid.save(out_dir / "media" / f"step_{step:06d}_gt.png")
                eval_pils["gt"] = gt_grid

                for mode_name, gen_fn in [
                    ("sequential", lambda: engine.rollout_sequential(cond_in, queries, val_sample.text_hidden)),
                    ("bit_reversal", lambda: engine.rollout_bit_reversal(cond_in, queries, val_sample.text_hidden)),
                ]:
                    gen_lats = gen_fn()
                    gen_stack = torch.stack(gen_lats, dim=0)
                    gt_stack = torch.stack([v.latent for v in tgt_gt], dim=0)
                    mse_val = float((gen_stack - gt_stack).pow(2).mean().item())
                    eval_metrics[f"val/{mode_name}_latent_mse"] = mse_val
                    gen_rgb = codec.decode(gen_stack)
                    pil = _views_to_grid_pil(gen_rgb)
                    pil.save(out_dir / "media" / f"step_{step:06d}_{mode_name}.png")
                    eval_pils[mode_name] = pil
                    if tb_writer is not None:
                        tb_writer.add_scalar(f"val/{mode_name}_latent_mse", mse_val, global_step=step)
                        tb_writer.add_image(f"media/val_{mode_name}", _pil_to_chw_uint8(pil), global_step=step, dataformats="CHW")
                    if wb_run is not None:
                        import wandb

                        eval_metrics[f"media/val_{mode_name}"] = wandb.Image(pil, caption=f"step {step} {mode_name}")

                if tb_writer is not None:
                    tb_writer.add_image("media/val_gt", _pil_to_chw_uint8(gt_grid), global_step=step, dataformats="CHW")
                    comp_pil = _stack_comparison_pil(eval_pils["gt"], eval_pils["sequential"], eval_pils["bit_reversal"])
                    tb_writer.add_image(
                        "media/val_comparison_gt_seq_bitrev",
                        _pil_to_chw_uint8(comp_pil),
                        global_step=step,
                        dataformats="CHW",
                    )
                    tb_writer.flush()
                if wb_run is not None:
                    import wandb

                    eval_metrics["media/val_gt"] = wandb.Image(gt_grid, caption=f"step {step} gt")
                    wb_run.log(eval_metrics, step=step)
                print(
                    f"  [Val Rollout @ {step}] seq_mse={eval_metrics['val/sequential_latent_mse']:.4f} | "
                    f"bitrev_mse={eval_metrics['val/bit_reversal_latent_mse']:.4f}",
                    flush=True,
                )

            if is_main and (step % args.save_every == 0 or step == args.steps):
                ckpt_path = out_dir / "checkpoints" / f"atlas_step_{step:06d}.pt"
                torch.save(
                    {
                        "step": step,
                        "config": cfg.__dict__,
                        "model": model_raw.state_dict(),
                        "ema": ema_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    ckpt_path,
                )
                print(f"  [Checkpoint] Saved {ckpt_path}", flush=True)

    # 6. Phase 2: Atlas-3D Post-Training (1-step depth + two-pass scheduled sampling + 3DGS)
    if args.phase in ("atlas3d", "both") and args.steps_3d > 0:
        if dist.is_initialized():
            dist.barrier()
        depth_ds = AtlasMultiViewDataset(
            dataset_root=args.dataset_root,
            split="train",
            num_views=min(args.num_views, 8),
            image_size=args.image_size,
            require_depth=True,
            samples_per_epoch=max(args.steps_3d * 2, 64),
            seed=args.seed + 77 + rank,
        )
        atlas3d = Atlas3DModel(model_raw, Atlas3DConfig()).to(device)
        atlas3d.train()
        opt3d = torch.optim.AdamW(atlas3d.parameters(), lr=min(args.lr, 1.4e-5) * 2.0, betas=(0.9, 0.95), weight_decay=0.01)

        for step3d in range(1, args.steps_3d + 1):
            item = depth_ds[(step3d - 1 + rank) % len(depth_ds)]
            rgb = item["rgb_images"].to(device)
            dep = item["depth_maps"].to(device)
            val = item["valid_masks"].to(device)
            c2w = item["cam_to_worlds"].to(device)
            cam = make_pinhole_from_tensor(item["intrinsics"])
            c2w_s, dep_s, _ = normalize_and_augment_scene_scale(c2w, dep, augment=True)
            with torch.no_grad():
                lats = codec.encode(rgb)
            p_views = [
                PosedViewSample(lats[i], float(item["timestamps"][i].item()), cam, c2w_s[i])
                for i in range(lats.shape[0])
            ]
            opt3d.zero_grad(set_to_none=True)
            with autocast_context(device, amp_dtype, cache_enabled=False):
                loss_d, m_d = atlas3d.two_pass_scheduled_sampling_loss(
                    p_views,
                    [dep_s[i] for i in range(lats.shape[0])],
                    [val[i] for i in range(lats.shape[0])],
                )
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(atlas3d.parameters(), 1.0)
            opt3d.step()

            if is_main and (step3d == 1 or step3d % args.log_every == 0 or step3d == args.steps_3d):
                print(
                    f"[Atlas-3D {step3d:04d}/{args.steps_3d:04d}] "
                    f"depth_loss={m_d['loss_depth']:.4f} | abs_rel={m_d['abs_rel']:.4f}",
                    flush=True,
                )
                if tb_writer is not None:
                    tb_writer.add_scalar("atlas3d/depth_loss", float(m_d["loss_depth"]), global_step=args.steps + step3d)
                    tb_writer.add_scalar("atlas3d/abs_rel", float(m_d["abs_rel"]), global_step=args.steps + step3d)
                    tb_writer.flush()
                if wb_run is not None:
                    wb_run.log(
                        {"atlas3d/depth_loss": m_d["loss_depth"], "atlas3d/abs_rel": m_d["abs_rel"]},
                        step=args.steps + step3d,
                    )

        if is_main:
            atlas3d.eval()
            val_item = val_ds[0]
            with torch.no_grad():
                vlats = codec.encode(val_item["rgb_images"].to(device))
            vcam = make_pinhole_from_tensor(val_item["intrinsics"])
            vviews = [
                PosedViewSample(vlats[i], float(val_item["timestamps"][i].item()), vcam, val_item["cam_to_worlds"][i].to(device))
                for i in range(vlats.shape[0])
            ]
            pred_d, _ = atlas3d.infer_depths_autoregressive(vviews, image_hw=(args.image_size, args.image_size))
            dpil = _depths_to_grid_pil(pred_d)
            dpil.save(out_dir / "media" / "atlas3d_val_depths.png")
            if tb_writer is not None:
                tb_writer.add_image(
                    "media/atlas3d_val_depths",
                    _pil_to_chw_uint8(dpil),
                    global_step=args.steps + args.steps_3d + 1,
                    dataformats="CHW",
                )
                tb_writer.flush()
            if wb_run is not None:
                import wandb

                wb_run.log({"media/atlas3d_val_depths": wandb.Image(dpil)}, step=args.steps + args.steps_3d + 1)
            torch.save({"atlas3d": atlas3d.state_dict(), "config": cfg.__dict__}, out_dir / "checkpoints" / "atlas3d_final.pt")

    if is_main and tb_writer is not None:
        tb_writer.flush()
        tb_writer.close()
    if is_main and wb_run is not None:
        wb_run.finish()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
