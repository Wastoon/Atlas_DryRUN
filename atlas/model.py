"""Single-stream alternating Global/Local Atlas backbone (§3, §E.3, §C.2 FLOPs accounting)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from atlas.config import AtlasConfig
from atlas.flags import PackedSequence, SequenceLayout
from atlas.layers import AtlasParallelBlock, GlobalKVCache, SharedAdaLNSingle
from atlas.modalities import ScaleAnchorEmbedder, TextProjector, TokenBatch, ViewLatentEmbedder
from atlas.rice import RICEAndRoPEConditioner


class AtlasModel(nn.Module):
    """World Labs Atlas framewise autoregressive diffusion transformer."""

    def __init__(
        self,
        config: AtlasConfig,
        recompute_swiglu: bool = True,
        checkpoint_local_layers: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.checkpoint_local_layers = checkpoint_local_layers

        # Modality tokenizers
        self.text_projector = TextProjector(
            text_dim=config.text_dim,
            width=config.width,
            eps=config.rms_norm_eps,
        )
        self.anchor_embedder = ScaleAnchorEmbedder(
            sinusoidal_dim=config.anchor_sinusoidal_dim,
            width=config.width,
        )
        self.view_embedder = ViewLatentEmbedder(
            latent_channels=config.latent_channels,
            width=config.width,
            patch_stride=config.patch_stride,
        )

        # Shared modulation & RoPE+RICE conditioner
        self.modulation = SharedAdaLNSingle(
            sinusoidal_dim=config.timestep_sinusoidal_dim,
            width=config.width,
        )
        self.conditioner = RICEAndRoPEConditioner(
            time_channels=config.rope_time_channels,
            row_channels=config.rope_row_channels,
            col_channels=config.rope_col_channels,
            rice_channels=config.rice_channels,
            rope_theta=config.rope_theta,
        )

        # Alternating Global (even) and Local (odd) parallel DiT blocks
        self.layers = nn.ModuleList(
            [
                AtlasParallelBlock(
                    config=config,
                    layer_idx=idx,
                    conditioner=self.conditioner,
                    recompute_swiglu=recompute_swiglu,
                )
                for idx in range(config.num_layers)
            ]
        )

        # Clean latent x-prediction output head (§E.3 'Output' & Zero-initialization rule #3):
        # "a final linear layer maps each noisy token to x_hat, with no bias or preceding norm or modulation"
        self.x_pred_head = nn.Linear(config.width, config.latent_channels, bias=False)
        nn.init.zeros_(self.x_pred_head.weight)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        backbone = sum(p.numel() for p in self.layers.parameters())
        return {
            "total": total,
            "backbone_layers": backbone,
            "per_layer": backbone // max(1, len(self.layers)),
        }

    def estimate_forward_flops(self, layout: SequenceLayout | PackedSequence) -> Dict[str, int]:
        """Exact matmul FLOPs accounting from Section C.2.1 (Equations C1-C4)."""
        S = layout.padded_length if isinstance(layout, PackedSequence) else layout.total_tokens
        d = self.config.width
        g = self.config.gqa_group_size
        dff = self.config.ffn_width

        global_mask = layout.build_mask(is_global=True)
        local_mask = layout.build_mask(is_global=False)
        A_global = int(global_mask.sum().item())
        A_local = int(local_mask.sum().item())

        c_proj = int(round(4.0 * (1.0 + 1.0 / g) * (d**2) * S))
        c_ffn = 6 * d * dff * S

        n_global = (self.config.num_layers + 1) // 2
        n_local = self.config.num_layers // 2

        global_layer_flops = c_proj + c_ffn + 4 * d * A_global
        local_layer_flops = c_proj + c_ffn + 4 * d * A_local
        total_fwd = n_global * global_layer_flops + n_local * local_layer_flops
        return {
            "global_flops": n_global * global_layer_flops,
            "local_flops": n_local * local_layer_flops,
            "total_forward_flops": total_fwd,
            "approx_train_flops": 3 * total_fwd,
        }

    def forward_backbone(
        self,
        batch: TokenBatch,
        global_mask: Optional[torch.Tensor] = None,
        local_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[GlobalKVCache] = None,
        write_to_cache: bool = False,
        return_intermediate_layers: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Run all L layers and optionally collect intermediate hidden states (for SGF Critic §F.4)."""
        gamma, beta, alpha = self.modulation(batch.noise_levels, batch.flags)
        h = batch.embeddings
        intermediates: Dict[int, torch.Tensor] = {}

        for idx, layer in enumerate(self.layers):
            mask = global_mask if layer.is_global else local_mask
            if (not layer.is_global) and self.checkpoint_local_layers and self.training:
                h = checkpoint(
                    layer,
                    h,
                    gamma,
                    beta,
                    alpha,
                    batch.timestamps,
                    batch.row_col,
                    batch.ray_frames,
                    batch.flags,
                    mask,
                    None,
                    False,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h=h,
                    gamma=gamma,
                    beta=beta,
                    alpha=alpha,
                    timestamps=batch.timestamps,
                    row_col=batch.row_col,
                    ray_frames=batch.ray_frames,
                    flags=batch.flags,
                    attn_mask=mask,
                    kv_cache=kv_cache if layer.is_global else None,
                    write_to_cache=write_to_cache if layer.is_global else False,
                )
            if return_intermediate_layers and (idx + 1) in return_intermediate_layers:
                intermediates[idx + 1] = h
        return h, intermediates

    def forward(
        self,
        batch: TokenBatch,
        layout: SequenceLayout | PackedSequence,
    ) -> torch.Tensor:
        """Full sequence forward returning x_hat predictions [S, d_z] for every token."""
        dev = batch.embeddings.device
        global_mask = layout.build_mask(is_global=True, device=dev)
        local_mask = layout.build_mask(is_global=False, device=dev)
        h, _ = self.forward_backbone(batch, global_mask=global_mask, local_mask=local_mask)
        return self.x_pred_head(h)

    @torch.no_grad()
    def commit_clean_block_to_cache(
        self,
        clean_block: TokenBatch,
        kv_cache: GlobalKVCache,
    ) -> None:
        """Run a finished clean block (t=0) once and append its Global K/V to kv_cache (§E.3)."""
        # All tokens in clean_block attend to previously cached blocks + all tokens in clean_block
        _, _ = self.forward_backbone(
            clean_block,
            global_mask=None,  # Full attention to cached prefix + current clean block
            local_mask=None,   # Single block -> full intra-block attention
            kv_cache=kv_cache,
            write_to_cache=True,
        )

    def predict_block_with_cache(
        self,
        noisy_block: TokenBatch,
        kv_cache: GlobalKVCache,
    ) -> torch.Tensor:
        """Predict clean latent x_hat [N_blk, d_z] for one active noisy block conditioned on kv_cache."""
        h, _ = self.forward_backbone(
            noisy_block,
            global_mask=None,  # Attends to all cached clean blocks + current noisy block
            local_mask=None,   # Single block -> full intra-block attention
            kv_cache=kv_cache,
            write_to_cache=False,
        )
        return self.x_pred_head(h)
