"""Unified hardware abstraction for NVIDIA CUDA (H20/A100/V100), Huawei Ascend NPU (910B/910C), and CPU."""

from __future__ import annotations

from contextlib import nullcontext
import os
from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

_TORCH_NPU_IMPORTED = False


def try_import_torch_npu() -> bool:
    """Import torch_npu if installed on an Ascend host; safe no-op otherwise."""
    global _TORCH_NPU_IMPORTED
    if _TORCH_NPU_IMPORTED:
        return True
    try:
        import torch_npu  # noqa: F401

        _TORCH_NPU_IMPORTED = True
        return True
    except Exception:
        return False


def is_npu_available() -> bool:
    try_import_torch_npu()
    return hasattr(torch, "npu") and bool(torch.npu.is_available())


def resolve_device_type(requested: str = "auto") -> str:
    req = requested.lower().strip()
    if req == "npu":
        if not is_npu_available():
            raise RuntimeError("Requested --device-type npu, but torch_npu / Ascend NPU is not available.")
        return "npu"
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device-type cuda, but CUDA GPU is not available.")
        return "cuda"
    if req == "cpu":
        return "cpu"
    if req == "auto":
        if is_npu_available():
            return "npu"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    raise ValueError(f"Unsupported device_type: {requested}")


def set_current_device(device_type: str, local_rank: int) -> torch.device:
    if device_type == "npu":
        try_import_torch_npu()
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")
    if device_type == "cuda":
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def init_distributed_device(requested_device: str = "auto") -> Tuple[int, int, int, torch.device]:
    """Initialize DDP process group with HCCL (Ascend 910C), NCCL (NVIDIA), or Gloo (CPU)."""
    dev_type = resolve_device_type(requested_device)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = set_current_device(dev_type, local_rank)
        backend = "hccl" if dev_type == "npu" else ("nccl" if dev_type == "cuda" else "gloo")
        dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    device = set_current_device(dev_type, 0)
    return 0, 0, 1, device


def configure_hardware_flags(device: torch.device) -> None:
    """Apply architecture-specific matmul and memory format optimizations."""
    if device.type == "npu":
        try_import_torch_npu()
        # Disable proprietary NZ internal format to avoid dynamic-shape stride issues in packed sequences
        if hasattr(torch.npu, "config") and hasattr(torch.npu.config, "allow_internal_format"):
            torch.npu.config.allow_internal_format = False
        if hasattr(torch.npu, "matmul") and hasattr(torch.npu.matmul, "allow_hf32"):
            torch.npu.matmul.allow_hf32 = True
        if hasattr(torch.npu, "conv") and hasattr(torch.npu.conv, "allow_hf32"):
            torch.npu.conv.allow_hf32 = True
    elif device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def select_amp_dtype(device: torch.device, precision: str = "auto") -> Tuple[torch.dtype, bool]:
    """Select AMP compute dtype and whether GradScaler is required."""
    if device.type == "cpu" or precision == "fp32":
        return torch.float32, False
    if device.type == "npu":
        # Ascend 910B/910C natively accelerates BF16 Cube cores without loss scaling
        if precision in ("auto", "bf16"):
            return torch.bfloat16, False
        return torch.float16, True
    if device.type == "cuda":
        if precision == "bf16" or (precision == "auto" and torch.cuda.is_bf16_supported()):
            return torch.bfloat16, False
        return torch.float16, True
    return torch.float32, False


def autocast_context(device: torch.device, amp_dtype: torch.dtype, cache_enabled: bool = True) -> Any:
    if device.type in ("cuda", "npu") and amp_dtype != torch.float32:
        return torch.amp.autocast(device_type=device.type, dtype=amp_dtype, cache_enabled=cache_enabled)
    return nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool) -> Any:
    if not enabled:
        return torch.amp.GradScaler("cpu", enabled=False)
    if device.type == "npu":
        try_import_torch_npu()
        if hasattr(torch.npu, "amp") and hasattr(torch.npu.amp, "GradScaler"):
            return torch.npu.amp.GradScaler(enabled=True)
        return torch.amp.GradScaler("npu", enabled=True)
    return torch.amp.GradScaler("cuda", enabled=True)


def max_memory_allocated_gb(device: torch.device) -> float:
    if device.type == "npu":
        try_import_torch_npu()
        return float(torch.npu.max_memory_allocated(device)) / (1024**3)
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    return 0.0


def safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    scale: float,
    force_additive_mask: bool = False,
) -> torch.Tensor:
    """Backend-safe scaled dot-product attention.

    On Ascend NPU (`torch_npu`), converting boolean masks (`True` = attend, `False` = mask out)
    into additive float bias avoids CANN version differences in boolean mask polarity and
    non-square KV-cache mask support while preserving exact numerical equivalence.
    """
    sdpa_mask = attn_mask
    if sdpa_mask is not None and sdpa_mask.dtype == torch.bool and (
        q.device.type == "npu" or force_additive_mask
    ):
        neg_val = -1e4 if q.dtype == torch.float16 else -1e9
        sdpa_mask = torch.where(
            sdpa_mask,
            torch.zeros((), device=q.device, dtype=q.dtype),
            torch.full((), neg_val, device=q.device, dtype=q.dtype),
        )
    return F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, scale=scale)
