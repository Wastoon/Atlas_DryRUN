"""Multimodal tokenizers, scale-free RMSNorm, scale anchors, and scene scale grounding (§E.2, §E.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from atlas.cameras import CentralCamera, build_ray_frames, patch_grid_coordinates
from atlas.flags import TokenFlags


class ScaleFreeRMSNorm(nn.Module):
    """RMSNorm without learnable scale or bias (§E.3: 'RMSNorm has no learned scale')."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype)


def sinusoidal_embedding(values: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Standard sinusoidal scalar embedding [N] -> [N, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=values.device) / max(half, 1)
    )
    args = values.to(torch.float32).unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


@dataclass
class TokenBatch:
    """Flat batchless token stream entering the single-stream Atlas backbone."""

    embeddings: torch.Tensor  # [S, d]
    noise_levels: torch.Tensor  # [S] in [0, 1]
    timestamps: torch.Tensor  # [S] in seconds
    row_col: torch.Tensor  # [S, 2] centered patch coordinates
    ray_frames: torch.Tensor  # [S, 4, 4] homogeneous SE(3) ray frames
    flags: torch.Tensor  # [S] int64 TokenFlags bitmask

    @property
    def num_tokens(self) -> int:
        return int(self.embeddings.shape[0])

    @staticmethod
    def concat(batches: Sequence["TokenBatch"], pad_to: Optional[int] = None) -> "TokenBatch":
        emb = torch.cat([b.embeddings for b in batches], dim=0)
        noise = torch.cat([b.noise_levels for b in batches], dim=0)
        ts = torch.cat([b.timestamps for b in batches], dim=0)
        rc = torch.cat([b.row_col for b in batches], dim=0)
        rf = torch.cat([b.ray_frames for b in batches], dim=0)
        fl = torch.cat([b.flags for b in batches], dim=0)

        if pad_to is not None and pad_to > emb.shape[0]:
            pad = pad_to - emb.shape[0]
            dev, dt = emb.device, emb.dtype
            emb = torch.cat([emb, torch.zeros((pad, emb.shape[1]), device=dev, dtype=dt)], dim=0)
            noise = torch.cat([noise, torch.zeros(pad, device=dev, dtype=noise.dtype)], dim=0)
            ts = torch.cat([ts, torch.zeros(pad, device=dev, dtype=ts.dtype)], dim=0)
            rc = torch.cat([rc, torch.zeros((pad, 2), device=dev, dtype=rc.dtype)], dim=0)
            eye = torch.eye(4, device=dev, dtype=rf.dtype).unsqueeze(0).expand(pad, -1, -1)
            rf = torch.cat([rf, eye], dim=0)
            fl = torch.cat([fl, torch.zeros(pad, device=dev, dtype=fl.dtype)], dim=0)
        return TokenBatch(emb, noise, ts, rc, rf, fl)


class TextProjector(nn.Module):
    """Maps Qwen3-4B layer-35 hidden states [N_txt, 2560] -> width d (§E.2:
    'add a learned bias, apply RMSNorm, and then apply a two-layer MLP').
    """

    def __init__(self, text_dim: int = 2560, width: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.pre_bias = nn.Parameter(torch.zeros(text_dim))
        self.norm = ScaleFreeRMSNorm(eps=eps)
        self.mlp = nn.Sequential(
            nn.Linear(text_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def encode_prompt_fallback(self, prompt: str, max_tokens: int = 32, device: torch.device | None = None) -> torch.Tensor:
        """Deterministic lightweight UTF-8 sinusoidal prompt encoder producing [L, text_dim]
        when running offline without external 8GB Qwen3-4B weights.
        """
        raw_bytes = list(prompt.encode("utf-8"))[:max_tokens]
        if not raw_bytes:
            raw_bytes = [0]
        idx = torch.arange(len(raw_bytes), device=device, dtype=torch.float32)
        vals = torch.tensor(raw_bytes, device=device, dtype=torch.float32) / 255.0
        emb_val = sinusoidal_embedding(vals * 100.0, self.text_dim // 2)
        emb_pos = sinusoidal_embedding(idx, self.text_dim - self.text_dim // 2)
        return torch.cat([emb_val, emb_pos], dim=-1)

    def forward(self, text_hidden: torch.Tensor) -> TokenBatch:
        x = self.norm(text_hidden + self.pre_bias)
        emb = self.mlp(x)
        n = emb.shape[0]
        dev, dt = emb.device, emb.dtype
        eye = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1)
        return TokenBatch(
            embeddings=emb,
            noise_levels=torch.zeros(n, device=dev, dtype=dt),
            timestamps=torch.zeros(n, device=dev, dtype=torch.float32),
            row_col=torch.zeros((n, 2), device=dev, dtype=torch.float32),
            ray_frames=eye,
            flags=torch.full((n,), int(TokenFlags.text()), device=dev, dtype=torch.int64),
        )


class ScaleAnchorEmbedder(nn.Module):
    """Scale anchor tokenizer (§E.2 & §E.5):
    log(z) -> 64 sinusoidal features -> 2-layer MLP -> width d, carrying pixel (r, c), t, and ray frame.
    """

    def __init__(self, sinusoidal_dim: int = 64, width: int = 256) -> None:
        super().__init__()
        self.sinusoidal_dim = sinusoidal_dim
        self.mlp = nn.Sequential(
            nn.Linear(sinusoidal_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(
        self,
        uv_px: torch.Tensor,
        depths_z: torch.Tensor,
        image_hw: Tuple[int, int],
        camera: CentralCamera,
        cam_to_world: torch.Tensor,
        timestamp: float = 0.0,
        patch_stride: int = 16,
    ) -> TokenBatch:
        log_z = torch.log(depths_z.clamp_min(1e-4))
        feat = sinusoidal_embedding(log_z, self.sinusoidal_dim)
        emb = self.mlp(feat.to(next(self.mlp.parameters()).dtype))

        n = emb.shape[0]
        dev = emb.device
        H, W = image_hw
        gh, gw = H / float(patch_stride), W / float(patch_stride)
        # Centered latent-grid coordinates for arbitrary sub-patch pixel (u, v)
        col_lat = uv_px[:, 0] / float(patch_stride) - 0.5 - 0.5 * (gw - 1.0)
        row_lat = uv_px[:, 1] / float(patch_stride) - 0.5 - 0.5 * (gh - 1.0)
        row_col = torch.stack([row_lat, col_lat], dim=-1).to(torch.float32)

        ray_frames = build_ray_frames(camera, cam_to_world, uv_px)
        return TokenBatch(
            embeddings=emb,
            noise_levels=torch.zeros(n, device=dev, dtype=emb.dtype),
            timestamps=torch.full((n,), float(timestamp), device=dev, dtype=torch.float32),
            row_col=row_col,
            ray_frames=ray_frames,
            flags=torch.full((n,), int(TokenFlags.scale_anchor()), device=dev, dtype=torch.int64),
        )


def sample_scale_anchors_fps(
    depth_map: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    max_anchors: int = 16,
    random_prefix: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Farthest-point sampling of 1..16 valid depth pixels in image space (§E.5)."""
    H, W = depth_map.shape
    mask = (depth_map > 1e-3) & (depth_map < 1e3)
    if valid_mask is not None:
        mask = mask & valid_mask
    ys, xs = torch.where(mask)
    if ys.numel() == 0:
        return (
            torch.zeros((0, 2), device=depth_map.device, dtype=torch.float32),
            torch.zeros((0,), device=depth_map.device, dtype=torch.float32),
        )

    # Cap candidate pool to 2048 pixels (§E.5)
    if ys.numel() > 2048:
        perm = torch.randperm(ys.numel(), generator=generator, device=depth_map.device)[:2048]
        ys, xs = ys[perm], xs[perm]

    coords = torch.stack([xs.to(torch.float32) + 0.5, ys.to(torch.float32) + 0.5], dim=-1)
    depths = depth_map[ys, xs].to(torch.float32)

    k = min(max_anchors, coords.shape[0])
    chosen = []
    first = int(torch.randint(0, coords.shape[0], (1,), generator=generator, device=depth_map.device).item())
    chosen.append(first)
    min_dist2 = torch.full((coords.shape[0],), float("inf"), device=depth_map.device)

    for _ in range(1, k):
        last_pt = coords[chosen[-1]].unsqueeze(0)
        dist2 = ((coords - last_pt) ** 2).sum(dim=-1)
        min_dist2 = torch.minimum(min_dist2, dist2)
        nxt = int(torch.argmax(min_dist2).item())
        chosen.append(nxt)

    if random_prefix and k > 1:
        keep = int(torch.randint(1, k + 1, (1,), generator=generator, device=depth_map.device).item())
        chosen = chosen[:keep]

    idx_tensor = torch.tensor(chosen, device=depth_map.device, dtype=torch.long)
    return coords[idx_tensor], depths[idx_tensor]


def normalize_and_augment_scene_scale(
    cam_to_worlds: torch.Tensor,
    depths: torch.Tensor,
    augment: bool = True,
    log2_range: Tuple[float, float] = (-3.0, 3.0),
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Recenter cameras, normalize 90th-percentile disparity to 1, and apply log2_lambda ~ U(-3, 3) (§E.5 Eq. E5)."""
    c2w = cam_to_worlds.clone().to(torch.float32)
    d = depths.clone().to(torch.float32)

    # Recenter camera positions around scene centroid
    centroid = c2w[..., :3, 3].mean(dim=0, keepdim=True)
    c2w[..., :3, 3] = c2w[..., :3, 3] - centroid

    valid_d = d[d > 1e-3]
    if valid_d.numel() > 0:
        disp = 1.0 / valid_d
        # Compute quantile on CPU when running on Ascend NPU to avoid AICPU quantile fallback issues
        disp_q = disp.detach().cpu() if disp.device.type == "npu" else disp
        p90_disp = float(torch.quantile(disp_q, 0.90).clamp_min(1e-6).item())
    else:
        p90_disp = 1.0

    # Scaling positions and depths by p90_disp makes new 90th-percentile disparity equal 1.0
    scale = p90_disp
    if augment:
        lo, hi = log2_range
        u = float(torch.empty(1).uniform_(lo, hi, generator=generator).item())
        scale *= 2.0**u

    c2w[..., :3, 3] = c2w[..., :3, 3] * scale
    d = torch.where(d > 0, d * scale, d)
    return c2w, d, scale


class PatchLatentCodec(nn.Module):
    """Reversible 16x16 spatial-to-latent codec matching FLUX.2 VAE grid geometry (H/16 x W/16 x C_z).
    Allows drop-in replacement with a frozen FLUX.2 VAE while supporting exact self-contained dry-runs.
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 128, patch_stride: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.patch_stride = patch_stride
        raw_dim = in_channels * patch_stride * patch_stride
        # Orthogonal fixed projection so encode/decode works out-of-the-box without pretraining
        proj = torch.empty(raw_dim, latent_channels)
        nn.init.orthogonal_(proj)
        self.register_buffer("enc_proj", proj)
        self.register_buffer("dec_proj", torch.linalg.pinv(proj))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode RGB images [B, 3, H, W] in [-1, 1] -> latent grid [B, H/16, W/16, C_z]."""
        B, C, H, W = images.shape
        p = self.patch_stride
        gh, gw = H // p, W // p
        patches = images.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh, gw, C * p * p)
        return torch.matmul(patches, self.enc_proj.to(images.dtype))

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latent grid [B, gh, gw, C_z] -> RGB images [B, 3, gh*16, gw*16]."""
        B, gh, gw, _ = latents.shape
        p = self.patch_stride
        patches = torch.matmul(latents, self.dec_proj.to(latents.dtype))
        return (
            patches.reshape(B, gh, gw, self.in_channels, p, p)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(B, self.in_channels, gh * p, gw * p)
        )


class ViewLatentEmbedder(nn.Module):
    """Embeds clean or noisy view latents [gh, gw, d_z] into TokenBatch with RICE ray frames (§E.2)."""

    def __init__(self, latent_channels: int = 128, width: int = 256, patch_stride: int = 16) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.patch_stride = patch_stride
        self.proj = nn.Linear(latent_channels, width)

    def forward(
        self,
        latent_grid: torch.Tensor,
        noise_level: float | torch.Tensor,
        timestamp: float = 0.0,
        camera: Optional[CentralCamera] = None,
        cam_to_world: Optional[torch.Tensor] = None,
        centered_rope: bool = True,
    ) -> TokenBatch:
        gh, gw, dz = latent_grid.shape
        flat = latent_grid.reshape(gh * gw, dz)
        emb = self.proj(flat)
        n = emb.shape[0]
        dev, dt = emb.device, emb.dtype

        H, W = gh * self.patch_stride, gw * self.patch_stride
        uv_px, rope_rc = patch_grid_coordinates(
            H, W, stride=self.patch_stride, centered_rope=centered_rope, device=dev
        )

        if camera is not None and cam_to_world is not None:
            ray_frames = build_ray_frames(camera, cam_to_world.to(dev), uv_px)
            flag_val = int(TokenFlags.posed_view())
        else:
            ray_frames = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0).expand(n, -1, -1)
            flag_val = int(TokenFlags.unposed_view())

        if isinstance(noise_level, torch.Tensor):
            t_vec = noise_level.to(device=dev, dtype=dt).expand(n)
        else:
            t_vec = torch.full((n,), float(noise_level), device=dev, dtype=dt)

        return TokenBatch(
            embeddings=emb,
            noise_levels=t_vec,
            timestamps=torch.full((n,), float(timestamp), device=dev, dtype=torch.float32),
            row_col=rope_rc,
            ray_frames=ray_frames,
            flags=torch.full((n,), flag_val, device=dev, dtype=torch.int64),
        )
