"""Shared adaLN-Single modulation, KV cache, and PaLM-style parallel DiT layers (§E.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.config import AtlasConfig
from atlas.device import safe_sdpa
from atlas.flags import TokenFlags
from atlas.modalities import ScaleFreeRMSNorm, sinusoidal_embedding
from atlas.rice import RICEAndRoPEConditioner


class SharedAdaLNSingle(nn.Module):
    """Network-wide shared noise-level modulation (§E.3 'Modulation'):
    - Encode 1000 * t with 256 sinusoidal features -> 2-layer SiLU MLP -> zero-initialized Linear(d, 3*d).
    - gamma = 1 + tanh(u_0), beta = u_1, alpha = tanh(u_2).
    - Branchless neutral values (gamma=1, beta=0, alpha=1) when TokenFlags.MODULATION is unset.
    """

    def __init__(self, sinusoidal_dim: int, width: int) -> None:
        super().__init__()
        self.sinusoidal_dim = sinusoidal_dim
        self.width = width
        self.mlp = nn.Sequential(
            nn.Linear(sinusoidal_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(width, 3 * width)
        # Zero-initialization rule #2 (§E.3 'Initialization and muP')
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        noise_levels: torch.Tensor,
        flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sin_feat = sinusoidal_embedding(1000.0 * noise_levels, self.sinusoidal_dim)
        weight_dtype = next(self.mlp.parameters()).dtype
        raw = self.out_proj(self.mlp(sin_feat.to(weight_dtype)))
        u_gamma, u_beta, u_alpha = raw.chunk(3, dim=-1)

        gamma_mod = 1.0 + torch.tanh(u_gamma)
        beta_mod = u_beta
        alpha_mod = torch.tanh(u_alpha)

        has_mod = ((flags & int(TokenFlags.MODULATION)) > 0).unsqueeze(-1)
        ones = torch.ones_like(gamma_mod)
        zeros = torch.zeros_like(beta_mod)

        gamma = torch.where(has_mod, gamma_mod, ones)
        beta = torch.where(has_mod, beta_mod, zeros)
        alpha = torch.where(has_mod, alpha_mod, ones)
        return gamma, beta, alpha


@dataclass
class GlobalKVCache:
    """Stores transformed (post-QK-norm, post-RoPE, post-RICE) K and V for Global layers only (§E.3).
    Local layers do not attend across blocks and therefore never touch the cache.
    """

    keys: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer_idx -> [S_ctx, H_kv, d_h]
    values: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer_idx -> [S_ctx, H_kv, d_h]

    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if layer_idx in self.keys:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=0)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=0)
        else:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v

    def get(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if layer_idx not in self.keys:
            return None
        return self.keys[layer_idx], self.values[layer_idx]

    def clone(self) -> "GlobalKVCache":
        """Fork an immutable prefix cache (e.g. keyframes in Hierarchical Rollout §E.4)."""
        return GlobalKVCache(
            keys={idx: t.clone() for idx, t in self.keys.items()},
            values={idx: t.clone() for idx, t in self.values.items()},
        )

    @property
    def cached_tokens(self) -> int:
        if not self.keys:
            return 0
        first_key = next(iter(self.keys.values()))
        return int(first_key.shape[0])


class _RecomputedSwiGLUFn(torch.autograd.Function):
    """Memory-saving SwiGLU activation recomputing f1 * silu(f2) during backward (§G.2)."""

    @staticmethod
    def forward(ctx, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(f1, f2)
        return f1 * F.silu(f2)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        f1, f2 = ctx.saved_tensors
        sig = torch.sigmoid(f2)
        silu_f2 = f2 * sig
        dsilu = sig * (1.0 + f2 * (1.0 - sig))
        grad_f1 = grad_out * silu_f2
        grad_f2 = grad_out * f1 * dsilu
        return grad_f1, grad_f2


class AtlasParallelBlock(nn.Module):
    """Single-stream parallel attention + SwiGLU block (Equation E3 of arXiv:2612.12474):
      h_bar = RMSNorm(h) * gamma + beta
      [q, k, u, f1, f2] = h_bar @ W_in
      o = Attn(q, k, u) @ W_out^attn + (f1 * SiLU(f2)) @ W_out^ff
      h' = sqrt(1 - 2/L) * h + sqrt(2/L) * alpha * RMSNorm(o)
    """

    def __init__(
        self,
        config: AtlasConfig,
        layer_idx: int,
        conditioner: RICEAndRoPEConditioner,
        recompute_swiglu: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_global = (layer_idx % 2) == 0  # First layer (l=0) is global (§E.3)
        self.conditioner = conditioner
        self.recompute_swiglu = recompute_swiglu

        d = config.width
        dh = config.head_dim
        hq = config.num_query_heads
        hkv = config.num_kv_heads
        dff = config.ffn_width

        self.q_dim = hq * dh
        self.kv_dim = hkv * dh
        self.ff_dim = dff

        self.pre_norm = ScaleFreeRMSNorm(eps=config.rms_norm_eps)
        self.post_norm = ScaleFreeRMSNorm(eps=config.rms_norm_eps)
        self.q_norm = ScaleFreeRMSNorm(eps=config.rms_norm_eps)
        self.k_norm = ScaleFreeRMSNorm(eps=config.rms_norm_eps)

        # Merged joint input projection W_in = [W_Q, W_K, W_V, W_f1, W_f2], no biases (§E.3)
        total_in_out = self.q_dim + 2 * self.kv_dim + 2 * self.ff_dim
        self.w_in = nn.Linear(d, total_in_out, bias=False)
        self.w_attn_out = nn.Linear(self.q_dim, d, bias=False)
        self.w_ff_out = nn.Linear(self.ff_dim, d, bias=False)

        # Zero-initialization rule #1 (§E.3): zero query slice of W_in so initial attention is uniform
        with torch.no_grad():
            self.w_in.weight[: self.q_dim].zero_()

        self.res_keep = math.sqrt(max(0.0, 1.0 - 2.0 / float(config.num_layers)))
        self.res_update = math.sqrt(2.0 / float(config.num_layers))
        self.attn_scale = config.logit_scale / float(dh)

    def forward(
        self,
        h: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        alpha: torch.Tensor,
        timestamps: torch.Tensor,
        row_col: torch.Tensor,
        ray_frames: torch.Tensor,
        flags: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[GlobalKVCache] = None,
        write_to_cache: bool = False,
    ) -> torch.Tensor:
        S_tok = h.shape[0]
        hq = self.config.num_query_heads
        hkv = self.config.num_kv_heads
        dh = self.config.head_dim
        group = self.config.gqa_group_size

        h_bar = self.pre_norm(h) * gamma + beta
        proj = self.w_in(h_bar)

        q_end = self.q_dim
        k_end = q_end + self.kv_dim
        v_end = k_end + self.kv_dim
        f1_end = v_end + self.ff_dim

        q = proj[:, :q_end].reshape(S_tok, hq, dh)
        k = proj[:, q_end:k_end].reshape(S_tok, hkv, dh)
        v = proj[:, k_end:v_end].reshape(S_tok, hkv, dh)
        f1 = proj[:, v_end:f1_end]
        f2 = proj[:, f1_end:]

        # QK-norm per head -> Centered 3D RoPE (108 ch) + RICE (20 ch)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.conditioner.transform_qk(q, k, timestamps, row_col, ray_frames, flags)
        if self.config.use_rice_value_transport:
            v = self.conditioner.transport_values(v, ray_frames, flags)

        # Global KV-cache read/write (§E.3: cache only global layers, post QK-norm/RoPE/RICE)
        k_full, v_full = k, v
        if self.is_global and kv_cache is not None:
            cached = kv_cache.get(self.layer_idx)
            if cached is not None:
                k_prev, v_prev = cached
                k_full = torch.cat([k_prev, k], dim=0)
                v_full = torch.cat([v_prev, v], dim=0)
            if write_to_cache:
                kv_cache.append(self.layer_idx, k.detach(), v.detach())

        # Expand KV heads for GQA -> [1, H_q, S_kv, d_h]
        if group > 1:
            k_exp = k_full.repeat_interleave(group, dim=1)
            v_exp = v_full.repeat_interleave(group, dim=1)
        else:
            k_exp = k_full
            v_exp = v_full

        q_b = q.permute(1, 0, 2).unsqueeze(0)  # [1, Hq, S_q, dh]
        k_b = k_exp.permute(1, 0, 2).unsqueeze(0)  # [1, Hq, S_kv, dh]
        v_b = v_exp.permute(1, 0, 2).unsqueeze(0)  # [1, Hq, S_kv, dh]

        sdpa_mask = None
        if attn_mask is not None:
            sdpa_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, S_q, S_kv]

        attn_raw = safe_sdpa(
            q_b,
            k_b,
            v_b,
            attn_mask=sdpa_mask,
            scale=self.attn_scale,
        )  # [1, Hq, S_q, dh]
        attn_heads = attn_raw.squeeze(0).permute(1, 0, 2)  # [S_q, Hq, dh]

        if self.config.use_rice_value_transport:
            attn_heads = self.conditioner.inverse_transport_output(attn_heads, ray_frames, flags)

        attn_out = self.w_attn_out(attn_heads.reshape(S_tok, self.q_dim))

        # Parallel SwiGLU branch
        if self.recompute_swiglu and self.training:
            ff_act = _RecomputedSwiGLUFn.apply(f1, f2)
        else:
            ff_act = f1 * F.silu(f2)
        ff_out = self.w_ff_out(ff_act)

        combined = attn_out + ff_out
        return self.res_keep * h + self.res_update * (alpha * self.post_norm(combined))
