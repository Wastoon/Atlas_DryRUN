"""Autoregressive rollout strategies: Sequential, Bit-Reversal, Sliding Window, and Hierarchical (§E.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from atlas.cameras import CentralCamera
from atlas.layers import GlobalKVCache
from atlas.modalities import TokenBatch
from atlas.model import AtlasModel
from atlas.objectives import PosedViewSample


@dataclass
class TargetViewQuery:
    """Requested target camera, pose, timestamp, and latent grid resolution."""

    latent_grid_hw: Tuple[int, int]  # (gh, gw) = (H // 16, W // 16)
    timestamp: float = 0.0
    camera: Optional[CentralCamera] = None
    cam_to_world: Optional[torch.Tensor] = None


def bit_reversal_permutation(n: int) -> List[int]:
    """Coarse-to-fine bit-reversal index order (§E.4: for n=8 returns [0, 4, 2, 6, 1, 5, 3, 7])."""
    if n <= 0:
        return []
    if n == 1:
        return [0]
    bits = (n - 1).bit_length()
    m = 1 << bits
    order: List[int] = []
    for i in range(m):
        rev = int(f"{i:0{bits}b}"[::-1], 2)
        if rev < n:
            order.append(rev)
    return order


class AtlasRolloutEngine:
    """Autoregressive view synthesis sampler with Global-layer KV caching and Camera CFG."""

    def __init__(
        self,
        model: AtlasModel,
        num_steps: int = 16,
        camera_cfg_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.num_steps = num_steps
        self.camera_cfg_scale = camera_cfg_scale

    @torch.no_grad()
    def build_prefix_cache(
        self,
        input_views: Sequence[PosedViewSample],
        text_hidden: Optional[torch.Tensor] = None,
        anchor_batch: Optional[TokenBatch] = None,
        drop_cameras: bool = False,
    ) -> GlobalKVCache:
        """Encode input prefix (text, scale anchors, clean conditioning views) into GlobalKVCache."""
        cache = GlobalKVCache()
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype

        if text_hidden is not None and text_hidden.shape[0] > 0:
            txt_blk = self.model.text_projector(text_hidden.to(device=dev, dtype=dt))
            self.model.commit_clean_block_to_cache(txt_blk, cache)

        if anchor_batch is not None and (not drop_cameras) and anchor_batch.num_tokens > 0:
            self.model.commit_clean_block_to_cache(anchor_batch, cache)

        for vw in input_views:
            cam = None if drop_cameras else vw.camera
            c2w = None if drop_cameras else vw.cam_to_world
            v_blk = self.model.view_embedder(
                latent_grid=vw.latent.to(device=dev, dtype=dt),
                noise_level=0.0,
                timestamp=vw.timestamp,
                camera=cam,
                cam_to_world=c2w,
            )
            self.model.commit_clean_block_to_cache(v_blk, cache)
        return cache

    @torch.no_grad()
    def denoise_single_view(
        self,
        query: TargetViewQuery,
        cond_cache: GlobalKVCache,
        uncond_cache: Optional[GlobalKVCache] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Integrate rectified flow velocity v_hat = (z_t - x_hat) / t from t=1 to t=0 via Euler steps."""
        dev = next(self.model.parameters()).device
        dt = next(self.model.parameters()).dtype
        gh, gw = query.latent_grid_hw
        dz = self.model.config.latent_channels

        z = torch.randn((gh, gw, dz), device=dev, dtype=dt, generator=generator)
        schedule = torch.linspace(1.0, 0.0, self.num_steps + 1, device=dev, dtype=torch.float32)

        use_cfg = self.camera_cfg_scale != 1.0 and uncond_cache is not None and query.camera is not None

        for step_idx in range(self.num_steps):
            t_cur = float(schedule[step_idx].item())
            t_next = float(schedule[step_idx + 1].item())
            dt_step = t_cur - t_next

            cond_blk = self.model.view_embedder(
                latent_grid=z,
                noise_level=t_cur,
                timestamp=query.timestamp,
                camera=query.camera,
                cam_to_world=query.cam_to_world,
            )
            x_cond = self.model.predict_block_with_cache(cond_blk, cond_cache).reshape(gh, gw, dz)

            if use_cfg and uncond_cache is not None:
                # Unconditional camera branch uses reflection S via TokenFlags.unposed_view() (§E.1.4)
                uncond_blk = self.model.view_embedder(
                    latent_grid=z,
                    noise_level=t_cur,
                    timestamp=query.timestamp,
                    camera=None,
                    cam_to_world=None,
                )
                x_uncond = self.model.predict_block_with_cache(uncond_blk, uncond_cache).reshape(gh, gw, dz)
                x_hat = x_uncond + self.camera_cfg_scale * (x_cond - x_uncond)
            else:
                x_hat = x_cond

            if t_next <= 1e-6:
                z = x_hat
            else:
                v_hat = (z - x_hat) / max(t_cur, 1e-5)
                z = z - dt_step * v_hat
        return z

    def _commit_generated_view(
        self,
        latent: torch.Tensor,
        query: TargetViewQuery,
        cond_cache: GlobalKVCache,
        uncond_cache: Optional[GlobalKVCache],
    ) -> None:
        clean_cond = self.model.view_embedder(
            latent_grid=latent,
            noise_level=0.0,
            timestamp=query.timestamp,
            camera=query.camera,
            cam_to_world=query.cam_to_world,
        )
        self.model.commit_clean_block_to_cache(clean_cond, cond_cache)
        if uncond_cache is not None:
            clean_uncond = self.model.view_embedder(
                latent_grid=latent,
                noise_level=0.0,
                timestamp=query.timestamp,
                camera=None,
                cam_to_world=None,
            )
            self.model.commit_clean_block_to_cache(clean_uncond, uncond_cache)

    @torch.no_grad()
    def rollout_sequential(
        self,
        input_views: Sequence[PosedViewSample],
        target_queries: Sequence[TargetViewQuery],
        text_hidden: Optional[torch.Tensor] = None,
        anchor_batch: Optional[TokenBatch] = None,
        sliding_window: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> List[torch.Tensor]:
        """Sequential temporal-order rollout with either Full Context or Sliding Window (§E.4)."""
        use_cfg = self.camera_cfg_scale != 1.0
        outputs: List[torch.Tensor] = []

        if sliding_window is None:
            cond_cache = self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=False)
            uncond_cache = (
                self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=True)
                if use_cfg
                else None
            )
            for q in target_queries:
                lat = self.denoise_single_view(q, cond_cache, uncond_cache, generator=generator)
                outputs.append(lat)
                self._commit_generated_view(lat, q, cond_cache, uncond_cache)
            return outputs

        # Sliding window: evicting old views invalidates downstream K/V, requiring prefix rebuild (§E.4)
        generated_samples: List[PosedViewSample] = []
        for q in target_queries:
            window_views = list(input_views) + generated_samples[-max(0, sliding_window) :]
            cond_cache = self.build_prefix_cache(window_views, text_hidden, anchor_batch, drop_cameras=False)
            uncond_cache = (
                self.build_prefix_cache(window_views, text_hidden, anchor_batch, drop_cameras=True)
                if use_cfg
                else None
            )
            lat = self.denoise_single_view(q, cond_cache, uncond_cache, generator=generator)
            outputs.append(lat)
            generated_samples.append(
                PosedViewSample(
                    latent=lat,
                    timestamp=q.timestamp,
                    camera=q.camera,
                    cam_to_world=q.cam_to_world,
                )
            )
        return outputs

    @torch.no_grad()
    def rollout_bit_reversal(
        self,
        input_views: Sequence[PosedViewSample],
        target_queries: Sequence[TargetViewQuery],
        text_hidden: Optional[torch.Tensor] = None,
        anchor_batch: Optional[TokenBatch] = None,
        generator: Optional[torch.Generator] = None,
    ) -> List[torch.Tensor]:
        """Coarse-to-fine bit-reversal rollout returning generated latents in natural target index order (§E.4)."""
        n = len(target_queries)
        order = bit_reversal_permutation(n)
        use_cfg = self.camera_cfg_scale != 1.0
        cond_cache = self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=False)
        uncond_cache = (
            self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=True)
            if use_cfg
            else None
        )

        results: List[Optional[torch.Tensor]] = [None] * n
        for idx in order:
            q = target_queries[idx]
            lat = self.denoise_single_view(q, cond_cache, uncond_cache, generator=generator)
            results[idx] = lat
            self._commit_generated_view(lat, q, cond_cache, uncond_cache)
        return [r for r in results if r is not None]

    @torch.no_grad()
    def rollout_hierarchical(
        self,
        input_views: Sequence[PosedViewSample],
        target_queries: Sequence[TargetViewQuery],
        keyframe_stride: int = 4,
        use_bit_reversal: bool = True,
        text_hidden: Optional[torch.Tensor] = None,
        anchor_batch: Optional[TokenBatch] = None,
        generator: Optional[torch.Generator] = None,
    ) -> List[torch.Tensor]:
        """Hierarchical rollout (§3.1 & §E.4):
        1. Generate evenly spaced keyframes first and freeze them in an immutable prefix KV cache.
        2. Fork the prefix cache independently for each segment between consecutive keyframes,
           so each view attends ONLY to inputs + all keyframes + prior views of its own segment.
        """
        n = len(target_queries)
        if n == 0:
            return []
        stride = max(2, keyframe_stride)
        kf_indices = sorted(set(list(range(0, n, stride)) + [n - 1]))
        kf_set = set(kf_indices)

        use_cfg = self.camera_cfg_scale != 1.0
        cond_cache = self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=False)
        uncond_cache = (
            self.build_prefix_cache(input_views, text_hidden, anchor_batch, drop_cameras=True)
            if use_cfg
            else None
        )

        results: List[Optional[torch.Tensor]] = [None] * n

        # Stage 1: Generate and cache all keyframes
        kf_order = bit_reversal_permutation(len(kf_indices)) if use_bit_reversal else list(range(len(kf_indices)))
        for pos in kf_order:
            global_idx = kf_indices[pos]
            q = target_queries[global_idx]
            lat = self.denoise_single_view(q, cond_cache, uncond_cache, generator=generator)
            results[global_idx] = lat
            self._commit_generated_view(lat, q, cond_cache, uncond_cache)

        # Stage 2: Generate each segment independently from cloned keyframe prefix cache
        for seg_idx in range(len(kf_indices) - 1):
            left_kf = kf_indices[seg_idx]
            right_kf = kf_indices[seg_idx + 1]
            seg_indices = [i for i in range(left_kf + 1, right_kf) if i not in kf_set]
            if not seg_indices:
                continue

            seg_cond_cache = cond_cache.clone()
            seg_uncond_cache = uncond_cache.clone() if uncond_cache is not None else None
            sub_order = (
                bit_reversal_permutation(len(seg_indices))
                if use_bit_reversal
                else list(range(len(seg_indices)))
            )
            for pos in sub_order:
                global_idx = seg_indices[pos]
                q = target_queries[global_idx]
                lat = self.denoise_single_view(q, seg_cond_cache, seg_uncond_cache, generator=generator)
                results[global_idx] = lat
                self._commit_generated_view(lat, q, seg_cond_cache, seg_uncond_cache)

        return [r for r in results if r is not None]
