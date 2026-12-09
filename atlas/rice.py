"""RICE (Rigid Invariant Camera Encoding) & Centered 3-Axis RoPE (§3.2, §E.1, §G.1)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from atlas.cameras import invert_se3
from atlas.flags import TokenFlags


def count_active_rope_bands(num_bands: int, extent: float, theta: float = 10000.0) -> int:
    """Active RoPE band count where half wavelength fits in extent P (Equation E2)."""
    if extent <= 0:
        return 0
    val = math.floor(num_bands * math.log(extent / math.pi) / math.log(theta)) + 1
    return min(num_bands, max(0, val))


def _axis_rope_angles(positions: torch.Tensor, channels: int, theta: float = 10000.0) -> torch.Tensor:
    """Compute rotary angles [S, B] for one coordinate axis occupying 2*B channels."""
    num_bands = channels // 2
    k = torch.arange(num_bands, device=positions.device, dtype=torch.float32)
    inv_freq = theta ** (-k / float(num_bands))
    return positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)


def apply_rotary_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved channel pairs of x [S, H, 2*B] with cos/sin [S, 1, B]."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32).reshape(x.shape[0], x.shape[1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack([out0, out1], dim=-1).flatten(-2).to(orig_dtype)


class RICEAndRoPEConditioner(nn.Module):
    """Applies 108-ch Centered 3D RoPE (time, row, col) and 20-ch RICE branchlessly per head.

    Per-head channel split (d_h = 128):
      - [0 : 28]    -> Timestamp RoPE (seconds from earliest view)
      - [28 : 68]   -> Centered Row RoPE
      - [68 : 108]  -> Centered Col RoPE
      - [108 : 128] -> RICE (m = 5 groups of 4 homogeneous channels)

    Missing camera / CFG null operator (§E.1.4, Equation E1):
      - S = diag(1, 1, 1, -1) with det(S) = -1, ||M - S||_F >= 2 per group.
      - Asymmetric placement: Q unchanged (I_4), K (and optionally V) multiplied by S.
    """

    def __init__(
        self,
        time_channels: int = 28,
        row_channels: int = 40,
        col_channels: int = 40,
        rice_channels: int = 20,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.time_channels = time_channels
        self.row_channels = row_channels
        self.col_channels = col_channels
        self.rope_channels = time_channels + row_channels + col_channels
        self.rice_channels = rice_channels
        self.rice_groups = rice_channels // 4
        self.rope_theta = rope_theta

        refl = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float32))
        eye4 = torch.eye(4, dtype=torch.float32)
        self.register_buffer("null_reflection", refl, persistent=False)
        self.register_buffer("eye4", eye4, persistent=False)

    def _build_rope_cos_sin(
        self,
        timestamps: torch.Tensor,
        row_col: torch.Tensor,
        flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ang_t = _axis_rope_angles(timestamps, self.time_channels, self.rope_theta)
        ang_r = _axis_rope_angles(row_col[:, 0], self.row_channels, self.rope_theta)
        ang_c = _axis_rope_angles(row_col[:, 1], self.col_channels, self.rope_theta)
        angles = torch.cat([ang_t, ang_r, ang_c], dim=-1)  # [S, 54]

        # Branchless flag selection (Figure G1b): neutral angle -> cos=1, sin=0
        has_rope = ((flags & int(TokenFlags.ROPE)) > 0).unsqueeze(-1)
        cos = torch.where(has_rope, torch.cos(angles), torch.ones_like(angles))
        sin = torch.where(has_rope, torch.sin(angles), torch.zeros_like(angles))
        return cos.unsqueeze(1), sin.unsqueeze(1)  # [S, 1, 54]

    def _build_rice_operators(
        self,
        ray_frames: torch.Tensor,
        flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return per-token 4x4 operators (Op_Q, Op_K, Op_O) acting via right-multiplication.
        For posed token i:
          q_tilde = q @ T_i^{-1}
          k_tilde = k @ T_i^T
          o_tilde = o @ T_i^{-T} (when optional GTA value transport is active)
        For null-camera token:
          q_tilde = q @ I_4
          k_tilde = k @ S
          o_tilde = o @ I_4
        For non-camera token (e.g. text):
          all operators are I_4.
        """
        T = ray_frames.to(torch.float32)  # [S, 4, 4]
        T_inv = invert_se3(T)
        T_t = T.transpose(-1, -2)
        T_inv_t = T_inv.transpose(-1, -2)

        S_tok = T.shape[0]
        eye = self.eye4.unsqueeze(0).expand(S_tok, -1, -1)
        refl = self.null_reflection.unsqueeze(0).expand(S_tok, -1, -1)

        has_cam = ((flags & int(TokenFlags.CAMERA)) > 0).view(S_tok, 1, 1)
        has_null = ((flags & int(TokenFlags.NULL_CAMERA)) > 0).view(S_tok, 1, 1)

        # Query operator: T_i^{-1} if posed camera, else I_4 (both null camera and text use I_4)
        op_q = torch.where(has_cam & (~has_null), T_inv, eye)
        # Key/Value operator: T_j^T if posed camera, S if null camera, else I_4
        op_k = torch.where(has_null, refl, torch.where(has_cam, T_t, eye))
        # Output inverse-transport operator: T_i^{-T} if posed camera, else I_4
        op_o = torch.where(has_cam & (~has_null), T_inv_t, eye)
        return op_q, op_k, op_o

    @staticmethod
    def _apply_block_4x4(slice_tensor: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        """Right-multiply each group of 4 channels in [S, H, 4*m] by op [S, 4, 4]."""
        orig_dtype = slice_tensor.dtype
        S_tok, H, C = slice_tensor.shape
        grouped = slice_tensor.to(torch.float32).reshape(S_tok, H, C // 4, 4)
        out = torch.einsum("shgc,scd->shgd", grouped, op)
        return out.reshape(S_tok, H, C).to(orig_dtype)

    def transform_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        timestamps: torch.Tensor,
        row_col: torch.Tensor,
        ray_frames: torch.Tensor,
        flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to first 108 channels and RICE to last 20 channels of Q [S, Hq, 128] & K [S, Hkv, 128]."""
        cos, sin = self._build_rope_cos_sin(timestamps, row_col, flags)
        op_q, op_k, _ = self._build_rice_operators(ray_frames, flags)

        q_rope = apply_rotary_1d(q[..., : self.rope_channels], cos, sin)
        k_rope = apply_rotary_1d(k[..., : self.rope_channels], cos, sin)

        q_rice = self._apply_block_4x4(q[..., self.rope_channels :], op_q)
        k_rice = self._apply_block_4x4(k[..., self.rope_channels :], op_k)

        return torch.cat([q_rope, q_rice], dim=-1), torch.cat([k_rope, k_rice], dim=-1)

    def transport_values(
        self,
        v: torch.Tensor,
        ray_frames: torch.Tensor,
        flags: torch.Tensor,
    ) -> torch.Tensor:
        """Optional GTA-style value transport u_tilde = u @ (I_m otimes T_j^T) on RICE channels."""
        _, op_k, _ = self._build_rice_operators(ray_frames, flags)
        v_head = v[..., : self.rope_channels]
        v_rice = self._apply_block_4x4(v[..., self.rope_channels :], op_k)
        return torch.cat([v_head, v_rice], dim=-1)

    def inverse_transport_output(
        self,
        attn_out: torch.Tensor,
        ray_frames: torch.Tensor,
        flags: torch.Tensor,
    ) -> torch.Tensor:
        """Optional GTA-style output transport o_tilde = o @ (I_m otimes T_i^{-T}) on RICE channels."""
        _, _, op_o = self._build_rice_operators(ray_frames, flags)
        o_head = attn_out[..., : self.rope_channels]
        o_rice = self._apply_block_4x4(attn_out[..., self.rope_channels :], op_o)
        return torch.cat([o_head, o_rice], dim=-1)
