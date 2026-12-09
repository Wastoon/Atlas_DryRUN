"""Frozen pretrained Diffusers AutoencoderKL adapter producing exact H/16 x W/16 latent grids."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class FrozenDiffusersVAEAdapter(nn.Module):
    """Wraps a frozen Diffusers AutoencoderKL (e.g., madebyollin/sdxl-vae-fp16-fix or FLUX VAE).

    Standard SDXL/FLUX VAEs downsample spatially by 8x -> [B, C_vae, H/8, W/8].
    Applying 2x2 spatial patchification yields [B, H/16, W/16, 4 * C_vae],
    matching Atlas's exact 16x16 patch token grid (256 tokens at 256p, 1024 at 512p).
    """

    def __init__(
        self,
        pretrained_path: str | Path,
        local_files_only: bool = True,
        dtype: torch.dtype = torch.float32,
        spatial_pack: int = 2,
    ) -> None:
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(
            str(pretrained_path),
            local_files_only=local_files_only,
            torch_dtype=dtype,
        )
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad_(False)

        self.spatial_pack = spatial_pack
        self.scaling_factor = float(getattr(self.vae.config, "scaling_factor", 0.13025))
        self.shift_factor = float(getattr(self.vae.config, "shift_factor", 0.0) or 0.0)
        self.base_channels = int(self.vae.config.latent_channels)
        self.latent_channels = self.base_channels * (spatial_pack**2)
        self.patch_stride = 8 * spatial_pack

    @torch.no_grad()
    def encode(self, images: torch.Tensor, chunk_size: int = 8) -> torch.Tensor:
        """Encode RGB images [B, 3, H, W] in [-1, 1] -> [B, H/16, W/16, latent_channels]."""
        vae_dev = next(self.vae.parameters()).device
        vae_dt = next(self.vae.parameters()).dtype
        outs = []
        for i in range(0, images.shape[0], chunk_size):
            x = images[i : i + chunk_size].to(device=vae_dev, dtype=vae_dt)
            dist = self.vae.encode(x).latent_dist
            z = (dist.mode() - self.shift_factor) * self.scaling_factor  # [b, C, H/8, W/8]
            b, c, h8, w8 = z.shape
            s = self.spatial_pack
            if s > 1:
                z = (
                    z.reshape(b, c, h8 // s, s, w8 // s, s)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(b, h8 // s, w8 // s, c * s * s)
                )
            else:
                z = z.permute(0, 2, 3, 1)
            outs.append(z.to(device=images.device, dtype=images.dtype))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, chunk_size: int = 8) -> torch.Tensor:
        """Decode [B, gh, gw, latent_channels] -> RGB images [B, 3, gh*16, gw*16] in [-1, 1]."""
        vae_dev = next(self.vae.parameters()).device
        vae_dt = next(self.vae.parameters()).dtype
        s = self.spatial_pack
        c = self.base_channels
        outs = []
        for i in range(0, latents.shape[0], chunk_size):
            z = latents[i : i + chunk_size].to(device=vae_dev, dtype=vae_dt)
            b, gh, gw, _ = z.shape
            if s > 1:
                z = (
                    z.reshape(b, gh, gw, c, s, s)
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(b, c, gh * s, gw * s)
                )
            else:
                z = z.permute(0, 3, 1, 2)
            z = z / self.scaling_factor + self.shift_factor
            img = self.vae.decode(z).sample.clamp(-1.0, 1.0)
            outs.append(img.to(device=latents.device, dtype=latents.dtype))
        return torch.cat(outs, dim=0)


def build_latent_codec(
    vae_path: Optional[str | Path],
    fallback_latent_channels: int = 16,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Load frozen Diffusers VAE if available on disk, otherwise fall back to PatchLatentCodec."""
    from atlas.modalities import PatchLatentCodec

    if vae_path is not None and Path(vae_path).is_dir():
        codec = FrozenDiffusersVAEAdapter(vae_path, local_files_only=True, dtype=dtype)
        return codec.to(device) if device is not None else codec
    codec = PatchLatentCodec(in_channels=3, latent_channels=fallback_latent_channels, patch_stride=16)
    return codec.to(device) if device is not None else codec
