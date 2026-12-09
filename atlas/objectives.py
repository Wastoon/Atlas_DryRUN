"""Rectified flow timestep sampling, double-sequence teacher forcing, and velocity MSE loss (§F.1)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from atlas.cameras import CentralCamera
from atlas.config import AtlasConfig
from atlas.flags import PackedSequence, SequenceLayout, pack_layouts
from atlas.modalities import TokenBatch
from atlas.model import AtlasModel


@dataclass
class PosedViewSample:
    """One view in a training or evaluation sequence."""

    latent: torch.Tensor  # [gh, gw, d_z] clean latent x_i
    timestamp: float = 0.0
    camera: Optional[CentralCamera] = None
    cam_to_world: Optional[torch.Tensor] = None  # [4, 4]


@dataclass
class TrainingSequenceSample:
    """Complete multi-view scene sample ready for double-sequence teacher forcing."""

    views: List[PosedViewSample]
    text_hidden: Optional[torch.Tensor] = None  # [N_txt, text_dim]
    anchor_uv: Optional[torch.Tensor] = None  # [N_anc, 2]
    anchor_depth: Optional[torch.Tensor] = None  # [N_anc]
    anchor_image_hw: Optional[Tuple[int, int]] = None
    anchor_camera: Optional[CentralCamera] = None
    anchor_cam_to_world: Optional[torch.Tensor] = None
    anchor_timestamp: float = 0.0


def resolution_shift_mu(num_tokens: int) -> float:
    """Resolution-dependent logit-normal shift mu(n) = 1.1 + 0.5 * ln(n / 256) (Equation F3)."""
    return 1.1 + 0.5 * math.log(max(1, num_tokens) / 256.0)


def sample_rectified_flow_timesteps(
    view_token_counts: Sequence[int],
    pure_noise_prob: float = 0.10,
    device: torch.device | None = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample independent noise levels t_i in (0, 1] per view with P(t_i = 1) = 0.10 (§F.1)."""
    V = len(view_token_counts)
    s = torch.randn(V, device=device, generator=generator)
    mus = torch.tensor([resolution_shift_mu(n) for n in view_token_counts], device=device, dtype=torch.float32)
    t = torch.sigmoid(mus + s)
    if pure_noise_prob > 0.0:
        u = torch.rand(V, device=device, generator=generator)
        t = torch.where(u < pure_noise_prob, torch.ones_like(t), t)
    return t


def build_teacher_forcing_tokens_and_targets(
    model: AtlasModel,
    sample: TrainingSequenceSample,
    config: AtlasConfig,
    apply_dropout: bool = True,
    fixed_timesteps: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[TokenBatch, SequenceLayout, List[Tuple[int, int, torch.Tensor, torch.Tensor]]]:
    """Build double-sequence teacher forcing tokens [text, anchors, clean_{1:V-1}, noisy_{1:V}] (§F.1).

    Returns:
      - token_batch: flat TokenBatch
      - layout: SequenceLayout encoding the exact teacher-forcing attention pattern
      - supervision_slices: list of (start_tok, end_tok, clean_target_flat, t_i) for each noisy view
    """
    dev = sample.views[0].latent.device
    dtype = sample.views[0].latent.dtype
    raw_model = model.module if hasattr(model, "module") else model

    drop_caption = False
    drop_cameras = False
    drop_anchors = False
    if apply_dropout:
        r = torch.rand(3, generator=generator).tolist()
        drop_caption = r[0] < config.caption_dropout_prob
        drop_cameras = r[1] < config.camera_dropout_prob
        drop_anchors = r[2] < config.anchor_dropout_prob

    token_blocks: List[TokenBatch] = []

    # 1. Text block
    num_txt = 0
    if sample.text_hidden is not None and (not drop_caption) and sample.text_hidden.shape[0] > 0:
        txt_batch = raw_model.text_projector(sample.text_hidden.to(device=dev, dtype=dtype))
        token_blocks.append(txt_batch)
        num_txt = txt_batch.num_tokens

    # 2. Scale anchor block (omitted when cameras or anchors are dropped)
    num_anc = 0
    if (
        sample.anchor_uv is not None
        and sample.anchor_depth is not None
        and sample.anchor_camera is not None
        and sample.anchor_cam_to_world is not None
        and sample.anchor_image_hw is not None
        and (not drop_anchors)
        and (not drop_cameras)
        and sample.anchor_uv.shape[0] > 0
    ):
        anc_batch = raw_model.anchor_embedder(
            uv_px=sample.anchor_uv.to(dev),
            depths_z=sample.anchor_depth.to(dev),
            image_hw=sample.anchor_image_hw,
            camera=sample.anchor_camera,
            cam_to_world=sample.anchor_cam_to_world.to(dev),
            timestamp=sample.anchor_timestamp,
            patch_stride=config.patch_stride,
        )
        token_blocks.append(anc_batch)
        num_anc = anc_batch.num_tokens

    V = len(sample.views)
    view_grids = [(v.latent.shape[0], v.latent.shape[1]) for v in sample.views]
    view_counts = [gh * gw for gh, gw in view_grids]

    if fixed_timesteps is not None:
        timesteps = fixed_timesteps.to(device=dev, dtype=torch.float32)
    else:
        timesteps = sample_rectified_flow_timesteps(
            view_counts,
            pure_noise_prob=config.pure_noise_prob,
            device=dev,
            generator=generator,
        )

    # 3. Clean view copies b_1 .. b_{V-1} (t = 0)
    for idx in range(V - 1):
        vw = sample.views[idx]
        cam = None if drop_cameras else vw.camera
        c2w = None if drop_cameras else vw.cam_to_world
        clean_blk = raw_model.view_embedder(
            latent_grid=vw.latent,
            noise_level=0.0,
            timestamp=vw.timestamp,
            camera=cam,
            cam_to_world=c2w,
        )
        token_blocks.append(clean_blk)

    # Track cursor before noisy copies
    cursor = sum(b.num_tokens for b in token_blocks)
    supervision_slices: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []

    # 4. Noisy view copies ~b_1 .. ~b_V along straight path z_i = (1 - t_i) * x_i + t_i * eps_i
    for idx in range(V):
        vw = sample.views[idx]
        t_i = timesteps[idx]
        eps = torch.randn(vw.latent.shape, device=dev, dtype=dtype, generator=generator)
        z_i = (1.0 - t_i.to(dtype)) * vw.latent + t_i.to(dtype) * eps

        cam = None if drop_cameras else vw.camera
        c2w = None if drop_cameras else vw.cam_to_world
        noisy_blk = raw_model.view_embedder(
            latent_grid=z_i,
            noise_level=t_i,
            timestamp=vw.timestamp,
            camera=cam,
            cam_to_world=c2w,
        )
        token_blocks.append(noisy_blk)
        n_tok = noisy_blk.num_tokens
        clean_flat = vw.latent.reshape(n_tok, -1)
        supervision_slices.append((cursor, cursor + n_tok, clean_flat, t_i))
        cursor += n_tok

    layout = SequenceLayout.teacher_forcing(num_txt, num_anc, view_grids)
    full_batch = TokenBatch.concat(token_blocks)
    return full_batch, layout, supervision_slices


def compute_packed_teacher_forcing_loss(
    model: AtlasModel,
    samples: Sequence[TrainingSequenceSample],
    config: AtlasConfig,
    pad_to: Optional[int] = None,
    apply_dropout: bool = True,
    fixed_timesteps_list: Optional[Sequence[torch.Tensor]] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Pack multiple heterogeneous multi-view sequences into one batchless pack and compute Equation F2:
      L = (1 / |F|) * sum_{i in F} ||x_i - x_hat_i||_F^2 / (n_i * d_z * max(t_i, t_min)^2)
    """
    batches: List[TokenBatch] = []
    layouts: List[SequenceLayout] = []
    all_sup: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []

    base_offset = 0
    for idx, sample in enumerate(samples):
        fixed_t = fixed_timesteps_list[idx] if fixed_timesteps_list is not None else None
        tb, lay, sup = build_teacher_forcing_tokens_and_targets(
            model=model,
            sample=sample,
            config=config,
            apply_dropout=apply_dropout,
            fixed_timesteps=fixed_t,
            generator=generator,
        )
        batches.append(tb)
        layouts.append(lay)
        for s0, s1, target, t_i in sup:
            all_sup.append((s0 + base_offset, s1 + base_offset, target, t_i))
        base_offset += tb.num_tokens

    packed: PackedSequence = pack_layouts(layouts, pad_to=pad_to)
    packed_batch = TokenBatch.concat(batches, pad_to=packed.padded_length)
    x_hat_all = model(packed_batch, packed)

    per_view_losses: List[torch.Tensor] = []
    per_view_x_mse: List[torch.Tensor] = []
    for s0, s1, target, t_i in all_sup:
        pred = x_hat_all[s0:s1]
        x_mse = (pred.to(torch.float32) - target.to(torch.float32)).pow(2).mean()
        denom = torch.clamp(t_i.to(torch.float32), min=config.t_min).pow(2)
        per_view_losses.append(x_mse / denom)
        per_view_x_mse.append(x_mse.detach())

    loss = torch.stack(per_view_losses).mean()
    mean_x_mse = float(torch.stack(per_view_x_mse).mean().item())
    metrics = {
        "loss_velocity_mse": float(loss.detach().item()),
        "x_pred_mse": mean_x_mse,
        "num_packed_views": float(len(all_sup)),
        "packed_tokens": float(packed.padded_length),
    }
    return loss, metrics
