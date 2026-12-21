"""Atlas-3D: 1-step pixel-space depth estimation, two-pass scheduled sampling, and 3DGS branch (§3.3, §D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.cameras import CentralCamera, build_ray_frames, patch_grid_coordinates
from atlas.config import Atlas3DConfig
from atlas.flags import BlockRole, BlockSpec, SequenceLayout, TokenFlags
from atlas.layers import GlobalKVCache
from atlas.modalities import TokenBatch
from atlas.model import AtlasModel
from atlas.objectives import PosedViewSample


def stop_gradient_cap(term: torch.Tensor, cap: float) -> torch.Tensor:
    """Direction-preserving loss cap (§D.1.2):
    'a term T above its cap tau is multiplied by tau/T under a stop-gradient,
     so it contributes tau and keeps its gradient direction.'
    """
    val = term.detach()
    if float(val.item()) <= cap:
        return term
    scale = (cap / val.clamp_min(1e-8)).detach()
    return term * scale


def scale_gradient(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale backward gradient by `scale` while leaving forward value unchanged (§D.1.2: 0.1x to backbone)."""
    return tensor * scale + tensor.detach() * (1.0 - scale)


def confidence_weighted_depth_loss(
    pred_log_depth: torch.Tensor,
    pred_conf_logit: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
    cfg: Atlas3DConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """VGGT-style confidence-weighted L1 + gradient-matching log-depth loss (Equation D1):
      c_i = 1 + exp(s_i)
      r_i = log(z_hat_i) - log(z_i)
      L_conf = (1/|V|) * sum_{i in V} (c_i * |r_i| - alpha * log(c_i))
      L_grad = (1/|P|) * sum_{(i,j) in P} ((c_i + c_j)/2) * |r_i - r_j|
      L_depth = lambda * (L_conf + beta * L_grad)
    """
    pred_ld = pred_log_depth.to(torch.float32)
    pred_cl = pred_conf_logit.to(torch.float32)
    gt_d = gt_depth.to(torch.float32)

    conf = 1.0 + torch.exp(pred_cl.clamp(-10.0, 10.0))
    gt_log_depth = torch.log(gt_d.clamp_min(1e-4))
    r = pred_ld - gt_log_depth

    valid = valid_mask & (gt_d > 1e-4)
    valid_f = valid.to(torch.float32)
    num_valid = valid_f.sum()
    if float(num_valid.item()) == 0.0:
        zero = pred_ld.sum() * 0.0
        return zero, {"loss_depth": 0.0, "loss_conf": 0.0, "loss_grad": 0.0, "abs_rel": 0.0}

    # Static-shape masked reduction in FP32 (avoids dynamic MaskedSelect on Ascend NPU / XLA)
    l_conf = ((conf * r.abs() - cfg.depth_loss_alpha * torch.log(conf)) * valid_f).sum() / num_valid

    # Horizontal & vertical valid adjacent pixel pairs P
    pair_h = (valid[..., :, :-1] & valid[..., :, 1:]).to(torch.float32)
    pair_v = (valid[..., :-1, :] & valid[..., 1:, :]).to(torch.float32)
    num_pairs = pair_h.sum() + pair_v.sum()

    if float(num_pairs.item()) > 0.0:
        c_h = 0.5 * (conf[..., :, :-1] + conf[..., :, 1:])
        dr_h = (r[..., :, :-1] - r[..., :, 1:]).abs()
        c_v = 0.5 * (conf[..., :-1, :] + conf[..., 1:, :])
        dr_v = (r[..., :-1, :] - r[..., 1:, :]).abs()
        l_grad = ((c_h * dr_h * pair_h).sum() + (c_v * dr_v * pair_v).sum()) / num_pairs
    else:
        l_grad = pred_ld.sum() * 0.0

    l_depth = cfg.depth_loss_lambda * (l_conf + cfg.depth_loss_beta * l_grad)
    with torch.no_grad():
        pred_z = torch.exp(pred_ld.clamp(-10.0, 10.0))
        abs_rel = (((pred_z - gt_d).abs() / gt_d.clamp_min(1e-4)) * valid_f).sum().item() / float(num_valid.item())

    return l_depth, {
        "loss_depth": float(l_depth.detach().item()),
        "loss_conf": float(l_conf.detach().item()),
        "loss_grad": float(l_grad.detach().item()),
        "abs_rel": float(abs_rel),
    }


def filter_depth_context(
    pred_log_depth: torch.Tensor,
    pred_conf_logit: torch.Tensor,
    sky_mask: Optional[torch.Tensor] = None,
    confidence_threshold: float = 5.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inference context filtering (§D.1.4 'Context filtering'):
    Replace pixels with confidence c_i < 5 or sky pixels with Gaussian noise before KV-caching.
    """
    conf = 1.0 + torch.exp(pred_conf_logit.clamp(-10.0, 10.0))
    keep = conf >= confidence_threshold
    if sky_mask is not None:
        keep = keep & (~sky_mask)
    noise = torch.randn(
        pred_log_depth.shape,
        device=pred_log_depth.device,
        dtype=pred_log_depth.dtype,
        generator=generator,
    )
    filtered = torch.where(keep, pred_log_depth, noise)
    return filtered, keep


@dataclass
class GaussianCloud:
    """3D Gaussian primitives in world coordinates."""

    positions: torch.Tensor  # [N, 3]
    scales: torch.Tensor  # [N, 3] positive spatial scales
    log_scale_ratios: torch.Tensor  # [N, 3] r values relative to pixel footprint
    quaternions: torch.Tensor  # [N, 4] unit quaternions (w, x, y, z)
    opacities: torch.Tensor  # [N] in (0, 1)
    colors: torch.Tensor  # [N, 3] RGB in [0, 1]


def merge_gaussians_in_voxels(
    cloud: GaussianCloud,
    voxel_size: float = 0.002,
) -> GaussianCloud:
    """Voxel merging (§D.1.2):
    In a frame normalized to unit scene size, merge Gaussians in each voxel of side 0.002
    unless their centers spread by > 0.5 * voxel_size:
      - position, color, rotation: opacity-weighted means
      - scale: matches second moment
      - opacity: 1 - prod_k (1 - alpha_k)
    """
    pts = cloud.positions
    if pts.shape[0] <= 1:
        return cloud

    # Normalize coordinates to unit scene bounding box to define voxel grid
    bmin = pts.min(dim=0).values
    span = (pts.max(dim=0).values - bmin).max().clamp_min(1e-6)
    norm_pts = (pts - bmin) / span
    eff_side = voxel_size * float(span.item())
    half_side = 0.5 * eff_side

    vox_coords = torch.floor(norm_pts / voxel_size).to(torch.int64)
    _, inv_idx, counts = torch.unique(vox_coords, dim=0, return_inverse=True, return_counts=True)

    # Fast path when no voxel contains >1 Gaussian
    if int(counts.max().item()) <= 1:
        return cloud

    pos_list: List[torch.Tensor] = []
    scale_list: List[torch.Tensor] = []
    ratio_list: List[torch.Tensor] = []
    quat_list: List[torch.Tensor] = []
    opa_list: List[torch.Tensor] = []
    col_list: List[torch.Tensor] = []

    num_unique = int(counts.shape[0])
    for v_id in range(num_unique):
        mask = inv_idx == v_id
        if int(mask.sum().item()) == 1:
            pos_list.append(cloud.positions[mask])
            scale_list.append(cloud.scales[mask])
            ratio_list.append(cloud.log_scale_ratios[mask])
            quat_list.append(cloud.quaternions[mask])
            opa_list.append(cloud.opacities[mask])
            col_list.append(cloud.colors[mask])
            continue

        p_sub = cloud.positions[mask]
        a_sub = cloud.opacities[mask].clamp(1e-5, 1.0 - 1e-5)
        w = a_sub / a_sub.sum()
        mean_pos = (w.unsqueeze(-1) * p_sub).sum(dim=0)

        # Spread check: "Voxels whose Gaussian centers spread by more than half the side stay unmerged."
        max_spread = torch.linalg.norm(p_sub - mean_pos.unsqueeze(0), dim=-1).max()
        if float(max_spread.item()) > half_side:
            pos_list.append(p_sub)
            scale_list.append(cloud.scales[mask])
            ratio_list.append(cloud.log_scale_ratios[mask])
            quat_list.append(cloud.quaternions[mask])
            opa_list.append(cloud.opacities[mask])
            col_list.append(cloud.colors[mask])
            continue

        s_sub = cloud.scales[mask]
        r_sub = cloud.log_scale_ratios[mask]
        q_sub = cloud.quaternions[mask]
        c_sub = cloud.colors[mask]

        # Align quaternion signs to dominant primitive before weighted averaging
        ref_q = q_sub[torch.argmax(w)]
        signs = torch.where((q_sub * ref_q.unsqueeze(0)).sum(dim=-1, keepdim=True) < 0, -1.0, 1.0)
        mean_q = F.normalize((w.unsqueeze(-1) * (q_sub * signs)).sum(dim=0), dim=-1)
        mean_col = (w.unsqueeze(-1) * c_sub).sum(dim=0)
        mean_ratio = (w.unsqueeze(-1) * r_sub).sum(dim=0)

        # Second-moment matching for merged 3D scale
        diff2 = (p_sub - mean_pos.unsqueeze(0)).pow(2)
        var = (w.unsqueeze(-1) * (s_sub.pow(2) + diff2)).sum(dim=0)
        merged_scale = torch.sqrt(var.clamp_min(1e-10))
        merged_opa = 1.0 - torch.prod(1.0 - a_sub)

        pos_list.append(mean_pos.unsqueeze(0))
        scale_list.append(merged_scale.unsqueeze(0))
        ratio_list.append(mean_ratio.unsqueeze(0))
        quat_list.append(mean_q.unsqueeze(0))
        opa_list.append(merged_opa.unsqueeze(0))
        col_list.append(mean_col.unsqueeze(0))

    return GaussianCloud(
        positions=torch.cat(pos_list, dim=0),
        scales=torch.cat(scale_list, dim=0),
        log_scale_ratios=torch.cat(ratio_list, dim=0),
        quaternions=torch.cat(quat_list, dim=0),
        opacities=torch.cat(opa_list, dim=0),
        colors=torch.cat(col_list, dim=0),
    )


class GaussianRefinementConvNet(nn.Module):
    """5-layer 3x3 full-resolution convolutional refinement branch (~84k parameters, §D.1.2):
    Inputs: RGB image (3), initial Gaussian params (11: scale 3, quat 4, opacity 1, color 3),
            log-depth (1), spatial depth gradients dx, dy (2), confidence (1) = 18 channels.
    Outputs: residual on log-scale (3), quaternion (4), opacity logit (1), RGB color (3) = 11 channels.
    Parameter count with hidden=44..64: 18*48*9 + 3*(48*48*9) + 48*11*9 ~= 75K - 86K params!
    """

    def __init__(self, in_channels: int = 18, out_channels: int = 11, hidden: int = 50) -> None:
        super().__init__()
        # 5 layers of 3x3 conv: 18->50 (8150) + 3 * 50->50 (3*22550=67650) + 50->11 (4961) = 80,761 params (~84k)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Atlas3DModel(nn.Module):
    """Post-trained Atlas-3D model adding pixel-space 16x16 depth blocks and feedforward 3DGS (§3.3, §D)."""

    def __init__(self, backbone: AtlasModel, cfg3d: Optional[Atlas3DConfig] = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg3d = cfg3d or Atlas3DConfig()
        p = self.cfg3d.patch_size
        d = backbone.config.width

        # Pixel-space 16x16 log-depth patch input & output heads (no VAE, §D.1.1)
        self.depth_in_proj = nn.Linear(p * p, d)
        # Predicts per-pixel log_depth (p*p) and confidence logit s_i (p*p) in 1 step from t=1
        self.depth_out_head = nn.Linear(d, 2 * p * p)
        nn.init.zeros_(self.depth_out_head.weight)
        nn.init.zeros_(self.depth_out_head.bias)

        # Token-level initial per-pixel Gaussian predictor:
        # 12 params per pixel = ray_offset(1) + log_scale_ratio(3) + quat(4) + opa_logit(1) + rgb_res(3)
        self.gs_token_head = nn.Linear(d, 12 * p * p)
        nn.init.zeros_(self.gs_token_head.weight)
        nn.init.zeros_(self.gs_token_head.bias)

        self.gs_refine_conv = GaussianRefinementConvNet()

    def embed_depth_block(
        self,
        log_depth: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        noise_level: float,
        timestamp: float,
        camera: CentralCamera,
        cam_to_world: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> TokenBatch:
        """Tokenize [H, W] pixel-space log-depth into 16x16 patch tokens; invalid pixels -> noise (§D.1.1)."""
        H, W = log_depth.shape
        p = self.cfg3d.patch_size
        gh, gw = H // p, W // p
        dev = log_depth.device
        dt = next(self.depth_in_proj.parameters()).dtype

        if noise_level >= 1.0 - 1e-6:
            inp = torch.randn((H, W), device=dev, dtype=dt, generator=generator)
        else:
            inp = log_depth.to(dt)
            if valid_mask is not None:
                noise = torch.randn((H, W), device=dev, dtype=dt, generator=generator)
                inp = torch.where(valid_mask, inp, noise)

        patches = inp.reshape(gh, p, gw, p).permute(0, 2, 1, 3).reshape(gh * gw, p * p)
        emb = self.depth_in_proj(patches)
        uv_px, rope_rc = patch_grid_coordinates(H, W, stride=p, centered_rope=True, device=dev)
        ray_frames = build_ray_frames(camera, cam_to_world.to(dev), uv_px)

        return TokenBatch(
            embeddings=emb,
            noise_levels=torch.full((gh * gw,), float(noise_level), device=dev, dtype=dt),
            timestamps=torch.full((gh * gw,), float(timestamp), device=dev, dtype=torch.float32),
            row_col=rope_rc,
            ray_frames=ray_frames,
            flags=torch.full((gh * gw,), int(TokenFlags.posed_view()), device=dev, dtype=torch.int64),
        )

    def _unpatchify_map(self, tokens_flat: torch.Tensor, gh: int, gw: int, channels: int) -> torch.Tensor:
        p = self.cfg3d.patch_size
        return (
            tokens_flat.reshape(gh, gw, channels, p, p)
            .permute(2, 0, 3, 1, 4)
            .reshape(channels, gh * p, gw * p)
        )

    def predict_depth_teacher_forcing(
        self,
        posed_views: Sequence[PosedViewSample],
        context_log_depths: Sequence[torch.Tensor],
        context_valid_masks: Sequence[torch.Tensor],
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Predict all depth maps in one teacher-forcing pass (§D.1.1 & §D.1.4):
        Sequence layout: [clean_img_1..V, clean_depth_1..{V-1}, noisy_depth_1..V (t=1)].
        """
        V = len(posed_views)
        dev = posed_views[0].latent.device
        dt = posed_views[0].latent.dtype
        p = self.cfg3d.patch_size

        blocks: List[TokenBatch] = []
        specs: List[BlockSpec] = []

        # 1. All posed RGB views as clean inputs (order_index = 0)
        for vw in posed_views:
            v_blk = self.backbone.view_embedder(
                latent_grid=vw.latent.to(device=dev, dtype=dt),
                noise_level=0.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
            )
            blocks.append(v_blk)
            specs.append(BlockSpec("view", BlockRole.INPUT, v_blk.num_tokens, order_index=0))

        # 2. Clean depth context blocks 1 .. V-1
        for idx in range(V - 1):
            vw = posed_views[idx]
            assert vw.camera is not None and vw.cam_to_world is not None
            d_blk = self.embed_depth_block(
                log_depth=context_log_depths[idx],
                valid_mask=context_valid_masks[idx],
                noise_level=0.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
                generator=generator,
            )
            blocks.append(d_blk)
            specs.append(BlockSpec("depth", BlockRole.CLEAN_OUTPUT, d_blk.num_tokens, order_index=idx + 1))

        # 3. Pure-noise target depth blocks 1 .. V (t = 1)
        noisy_slices: List[Tuple[int, int, int, int]] = []
        cursor = sum(b.num_tokens for b in blocks)
        for idx in range(V):
            vw = posed_views[idx]
            assert vw.camera is not None and vw.cam_to_world is not None
            H, W = context_log_depths[idx].shape
            gh, gw = H // p, W // p
            n_blk = self.embed_depth_block(
                log_depth=context_log_depths[idx],
                valid_mask=None,
                noise_level=1.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
                generator=generator,
            )
            blocks.append(n_blk)
            specs.append(BlockSpec("depth", BlockRole.NOISY_OUTPUT, n_blk.num_tokens, order_index=idx + 1))
            noisy_slices.append((cursor, cursor + n_blk.num_tokens, gh, gw))
            cursor += n_blk.num_tokens

        layout = SequenceLayout(specs)
        batch = TokenBatch.concat(blocks)
        h_all, _ = self.backbone.forward_backbone(
            batch,
            global_mask=layout.build_mask(is_global=True, device=dev),
            local_mask=layout.build_mask(is_global=False, device=dev),
        )

        pred_log_depths: List[torch.Tensor] = []
        pred_conf_logits: List[torch.Tensor] = []
        hidden_slices: List[torch.Tensor] = []
        for s0, s1, gh, gw in noisy_slices:
            h_sub = h_all[s0:s1]
            hidden_slices.append(h_sub)
            out = self.depth_out_head(h_sub)
            maps = self._unpatchify_map(out, gh, gw, channels=2)
            pred_log_depths.append(maps[0])
            pred_conf_logits.append(maps[1])
        return pred_log_depths, pred_conf_logits, hidden_slices

    def two_pass_scheduled_sampling_loss(
        self,
        posed_views: Sequence[PosedViewSample],
        gt_depths: Sequence[torch.Tensor],
        valid_masks: Sequence[torch.Tensor],
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Two-pass scheduled sampling (§D.1.4):
        Pass 1 (no grad): predict all depth maps under GT teacher forcing.
        Pass 2 (with grad): replace each context depth block with its Pass-1 prediction with prob 0.5.
        """
        gt_log_depths = [torch.log(d.clamp_min(1e-4)) for d in gt_depths]
        with torch.no_grad():
            pass1_log_d, _, _ = self.predict_depth_teacher_forcing(
                posed_views, gt_log_depths, valid_masks, generator=generator
            )
        # Flush AMP autocast weight cache so Pass 2 never reuses no_grad-cast weights
        torch.clear_autocast_cache()

        mixed_ctx_log_d: List[torch.Tensor] = []
        mixed_ctx_valid: List[torch.Tensor] = []
        for idx in range(len(posed_views)):
            coin = float(torch.rand(1, generator=generator).item())
            if coin < self.cfg3d.scheduled_sampling_prob:
                mixed_ctx_log_d.append(pass1_log_d[idx].detach())
                mixed_ctx_valid.append(torch.ones_like(valid_masks[idx], dtype=torch.bool))
            else:
                mixed_ctx_log_d.append(gt_log_depths[idx])
                mixed_ctx_valid.append(valid_masks[idx])

        pred_log_d, pred_conf_s, _ = self.predict_depth_teacher_forcing(
            posed_views, mixed_ctx_log_d, mixed_ctx_valid, generator=generator
        )

        losses: List[torch.Tensor] = []
        agg_abs_rel = 0.0
        for idx in range(len(posed_views)):
            l_i, m_i = confidence_weighted_depth_loss(
                pred_log_d[idx], pred_conf_s[idx], gt_depths[idx], valid_masks[idx], self.cfg3d
            )
            losses.append(l_i)
            agg_abs_rel += m_i["abs_rel"]

        total_loss = torch.stack(losses).mean()
        return total_loss, {
            "loss_depth": float(total_loss.detach().item()),
            "abs_rel": agg_abs_rel / max(1, len(posed_views)),
        }

    @torch.no_grad()
    def infer_depths_autoregressive(
        self,
        posed_views: Sequence[PosedViewSample],
        image_hw: Tuple[int, int],
        sky_masks: Optional[Sequence[torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Sequential 1-step depth rollout with confidence context filtering at c_i >= 5 (§D.1.1 & §D.1.4)."""
        cache = GlobalKVCache()
        dev = posed_views[0].latent.device
        dt = posed_views[0].latent.dtype
        H, W = image_hw
        p = self.cfg3d.patch_size
        gh, gw = H // p, W // p

        for vw in posed_views:
            v_blk = self.backbone.view_embedder(
                latent_grid=vw.latent.to(device=dev, dtype=dt),
                noise_level=0.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
            )
            self.backbone.commit_clean_block_to_cache(v_blk, cache)

        dummy_map = torch.zeros((H, W), device=dev, dtype=dt)
        pred_depths: List[torch.Tensor] = []
        pred_confs: List[torch.Tensor] = []

        for idx, vw in enumerate(posed_views):
            assert vw.camera is not None and vw.cam_to_world is not None
            q_blk = self.embed_depth_block(
                log_depth=dummy_map,
                valid_mask=None,
                noise_level=1.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
                generator=generator,
            )
            h_blk, _ = self.backbone.forward_backbone(q_blk, kv_cache=cache, write_to_cache=False)
            maps = self._unpatchify_map(self.depth_out_head(h_blk), gh, gw, channels=2)
            log_d, conf_s = maps[0], maps[1]
            pred_depths.append(torch.exp(log_d.clamp(-10.0, 10.0)))
            pred_confs.append(1.0 + torch.exp(conf_s.clamp(-10.0, 10.0)))

            # Context filtering before caching for downstream views
            sky = sky_masks[idx] if sky_masks is not None else None
            filtered_log_d, keep_mask = filter_depth_context(
                log_d,
                conf_s,
                sky_mask=sky,
                confidence_threshold=self.cfg3d.context_confidence_threshold,
                generator=generator,
            )
            clean_d_blk = self.embed_depth_block(
                log_depth=filtered_log_d,
                valid_mask=keep_mask,
                noise_level=0.0,
                timestamp=vw.timestamp,
                camera=vw.camera,
                cam_to_world=vw.cam_to_world,
                generator=generator,
            )
            self.backbone.commit_clean_block_to_cache(clean_d_blk, cache)

        return pred_depths, pred_confs

    def reconstruct_gaussians_from_view(
        self,
        rgb_image: torch.Tensor,
        depth_tokens_hidden: torch.Tensor,
        pred_log_depth: torch.Tensor,
        pred_conf_logit: torch.Tensor,
        camera: CentralCamera,
        cam_to_world: torch.Tensor,
        focal_px: float = 256.0,
        merge_voxels: bool = True,
    ) -> GaussianCloud:
        """Predict and refine full-resolution 3D Gaussians from unprojected depth (§D.1.2)."""
        # Scale gradient reaching backbone by 0.1 (§D.1.2)
        h_scaled = scale_gradient(depth_tokens_hidden, self.cfg3d.backbone_gs_grad_scale)
        _, H, W = rgb_image.shape
        p = self.cfg3d.patch_size
        gh, gw = H // p, W // p

        raw_gs = self._unpatchify_map(self.gs_token_head(h_scaled), gh, gw, channels=12)
        ray_offset = self.cfg3d.max_ray_offset * torch.tanh(raw_gs[0:1])
        init_log_r = raw_gs[1:4]
        init_quat = F.normalize(raw_gs[4:8] + torch.tensor([1.0, 0.0, 0.0, 0.0], device=raw_gs.device).view(4, 1, 1), dim=0)
        init_opa_logit = raw_gs[8:9]
        rgb_01 = ((rgb_image + 1.0) * 0.5).clamp(0.0, 1.0)
        init_color = (rgb_01 + 0.25 * torch.tanh(raw_gs[9:12])).clamp(0.0, 1.0)

        # Spatial depth gradients & confidence for the 5-layer 3x3 conv refinement branch
        dx = F.pad(pred_log_depth[:, 1:] - pred_log_depth[:, :-1], (0, 1, 0, 0)).unsqueeze(0)
        dy = F.pad(pred_log_depth[1:, :] - pred_log_depth[:-1, :], (0, 0, 0, 1)).unsqueeze(0)
        conf_norm = torch.tanh(0.1 * (1.0 + torch.exp(pred_conf_logit.clamp(-10.0, 10.0)))).unsqueeze(0)

        conv_in = torch.cat(
            [
                rgb_01,
                init_log_r,
                init_quat,
                torch.sigmoid(init_opa_logit),
                init_color,
                pred_log_depth.unsqueeze(0),
                dx,
                dy,
                conf_norm,
            ],
            dim=0,
        ).unsqueeze(0)  # [1, 18, H, W]

        res = self.gs_refine_conv(conv_in).squeeze(0)  # [11, H, W]
        log_r = init_log_r + res[0:3]
        quat = F.normalize(init_quat + res[3:7], dim=0)
        opa = torch.sigmoid(init_opa_logit + res[7:8]).squeeze(0)
        color = (init_color + 0.25 * torch.tanh(res[8:11])).clamp(0.0, 1.0)

        # Unproject every pixel along its viewing ray
        ys, xs = torch.meshgrid(
            torch.arange(H, device=rgb_image.device, dtype=torch.float32) + 0.5,
            torch.arange(W, device=rgb_image.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        uv = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
        rays_cam = camera.pixel_to_camera_ray(uv)  # [H*W, 3]
        c2w = cam_to_world.to(device=rgb_image.device, dtype=torch.float32)
        rays_world = F.normalize(torch.matmul(rays_cam, c2w[:3, :3].T), dim=-1)
        cam_center = c2w[:3, 3].unsqueeze(0)

        z_depth = torch.exp(pred_log_depth.clamp(-8.0, 8.0)).reshape(-1)
        # Convert z-depth to ray distance & add bounded ray displacement
        cos_theta = rays_cam[:, 2].clamp_min(0.1)
        ray_dist = z_depth / cos_theta + ray_offset.reshape(-1)
        positions = cam_center + ray_dist.unsqueeze(-1) * rays_world

        # Scale relative to pixel footprint (z / focal_px)
        footprint = (z_depth / max(focal_px, 1.0)).unsqueeze(-1)
        log_r_flat = log_r.permute(1, 2, 0).reshape(-1, 3)
        scales = footprint * torch.exp(log_r_flat.clamp(-6.0, 4.0))

        cloud = GaussianCloud(
            positions=positions,
            scales=scales,
            log_scale_ratios=log_r_flat,
            quaternions=quat.permute(1, 2, 0).reshape(-1, 4),
            opacities=opa.reshape(-1),
            colors=color.permute(1, 2, 0).reshape(-1, 3),
        )
        if merge_voxels:
            cloud = merge_gaussians_in_voxels(cloud, voxel_size=self.cfg3d.voxel_size)
        return cloud

    def gaussian_regularization_loss(self, cloud: GaussianCloud, scene_span: float = 1.0) -> torch.Tensor:
        """Capped scale-range & volume regularizers (§D.1.2, Equation D3):
        - L_scale penalizes distance of log_scale_ratio r from [-4.0, 2.5] (cap = 5.0).
        - L_vol is mean product of 3 scales normalized to unit scene size (cap = 0.01).
        """
        r = cloud.log_scale_ratios
        under = F.relu(self.cfg3d.scale_log_min - r)
        over = F.relu(r - self.cfg3d.scale_log_max)
        l_scale = (under + over).mean()
        l_scale_capped = stop_gradient_cap(l_scale, cap=5.0)

        norm_scales = cloud.scales / max(scene_span, 1e-4)
        l_vol = (norm_scales[:, 0] * norm_scales[:, 1] * norm_scales[:, 2]).mean()
        l_vol_capped = stop_gradient_cap(l_vol, cap=0.01)

        return self.cfg3d.gs_loss_mu * (
            self.cfg3d.gs_loss_beta_scale * l_scale_capped
            + self.cfg3d.gs_loss_beta_vol * l_vol_capped
        )
