"""Atlas & Atlas-3D configuration presets (Table E2 & Table F1 of arXiv:2612.12474)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AtlasConfig:
    """Architecture and training hyperparameters for Atlas."""

    name: str = "atlas-dryrun-tiny"
    num_layers: int = 6
    width: int = 256
    num_query_heads: int = 2
    num_kv_heads: int = 1
    head_dim: int = 128
    ffn_multiplier: int = 3

    # Attention head channel allocation (108 RoPE + 20 RICE = 128)
    rope_time_channels: int = 28
    rope_row_channels: int = 40
    rope_col_channels: int = 40
    rice_channels: int = 20
    rope_theta: float = 10000.0
    logit_scale: float = 16.0
    use_rice_value_transport: bool = False

    # Modality dimensions
    latent_channels: int = 128
    patch_stride: int = 16
    text_dim: int = 2560
    max_text_tokens: int = 1024
    timestep_sinusoidal_dim: int = 256
    anchor_sinusoidal_dim: int = 64

    # Training objective & conditioning dropout (Table F1)
    t_min: float = 0.05
    pure_noise_prob: float = 0.10
    caption_dropout_prob: float = 0.10
    camera_dropout_prob: float = 0.10
    anchor_dropout_prob: float = 0.30
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.width != self.num_query_heads * self.head_dim:
            raise ValueError(
                f"width ({self.width}) must equal num_query_heads * head_dim "
                f"({self.num_query_heads} * {self.head_dim})"
            )
        if self.num_query_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_query_heads ({self.num_query_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        total_head = (
            self.rope_time_channels
            + self.rope_row_channels
            + self.rope_col_channels
            + self.rice_channels
        )
        if total_head != self.head_dim:
            raise ValueError(
                f"RoPE + RICE channels ({total_head}) must sum to head_dim ({self.head_dim})"
            )
        if self.rice_channels % 4 != 0:
            raise ValueError(f"rice_channels ({self.rice_channels}) must be divisible by 4")

    @property
    def ffn_width(self) -> int:
        return self.ffn_multiplier * self.width

    @property
    def gqa_group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def rice_groups(self) -> int:
        return self.rice_channels // 4

    @classmethod
    def atlas_14b(cls) -> "AtlasConfig":
        """Official flagship 14B configuration (Table E2: 13.7B transformer params)."""
        return cls(
            name="atlas-14b",
            num_layers=32,
            width=6144,
            num_query_heads=48,
            num_kv_heads=8,
            head_dim=128,
        )

    @classmethod
    def atlas_5b(cls) -> "AtlasConfig":
        """Official ablation 5B configuration (Table E2: 5.40B transformer params)."""
        return cls(
            name="atlas-5b",
            num_layers=28,
            width=4096,
            num_query_heads=32,
            num_kv_heads=8,
            head_dim=128,
        )

    @classmethod
    def atlas_910c_base(cls, latent_channels: int = 16) -> "AtlasConfig":
        """~630M-param preset tailored for Huawei Ascend 910C 64GB BF16 / 8x HCCL DDP."""
        return cls(
            name="atlas-910c-base",
            num_layers=20,
            width=1536,
            num_query_heads=12,
            num_kv_heads=4,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_910c_medium(cls, latent_channels: int = 16) -> "AtlasConfig":
        """~230M-param preset tailored for single-card Huawei Ascend 910C 64GB BF16."""
        return cls(
            name="atlas-910c-medium",
            num_layers=16,
            width=1024,
            num_query_heads=8,
            num_kv_heads=2,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_h20_base(cls, latent_channels: int = 16) -> "AtlasConfig":
        """~630M-param preset tailored for 1x-8x H20 96GB BF16 training (exact 128d head split)."""
        return cls(
            name="atlas-h20-base",
            num_layers=20,
            width=1536,
            num_query_heads=12,
            num_kv_heads=4,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_h20_medium(cls, latent_channels: int = 16) -> "AtlasConfig":
        """~230M-param preset tailored for fast single-GPU H20 96GB BF16 convergence."""
        return cls(
            name="atlas-h20-medium",
            num_layers=16,
            width=1024,
            num_query_heads=8,
            num_kv_heads=2,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_v100_120m(cls, latent_channels: int = 16) -> "AtlasConfig":
        """~120M-param preset tailored for 32GB V100 FP16 training."""
        return cls(
            name="atlas-v100-120m",
            num_layers=12,
            width=768,
            num_query_heads=6,
            num_kv_heads=2,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_dryrun_small(cls, latent_channels: int = 128) -> "AtlasConfig":
        """muP-compatible small configuration preserving exact 128-dim RoPE+RICE head split."""
        return cls(
            name="atlas-dryrun-small",
            num_layers=8,
            width=512,
            num_query_heads=4,
            num_kv_heads=2,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def atlas_dryrun_tiny(cls, latent_channels: int = 32) -> "AtlasConfig":
        """Fast local CPU/MPS verification configuration preserving exact 128-dim head split."""
        return cls(
            name="atlas-dryrun-tiny",
            num_layers=6,
            width=256,
            num_query_heads=2,
            num_kv_heads=1,
            head_dim=128,
            latent_channels=latent_channels,
        )

    @classmethod
    def from_preset(cls, name: str, latent_channels: int = 16) -> "AtlasConfig":
        key = name.lower().strip()
        if key == "atlas-14b":
            return cls.atlas_14b()
        if key == "atlas-5b":
            return cls.atlas_5b()
        if key == "atlas-910c-base":
            return cls.atlas_910c_base(latent_channels=latent_channels)
        if key == "atlas-910c-medium":
            return cls.atlas_910c_medium(latent_channels=latent_channels)
        if key == "atlas-h20-base":
            return cls.atlas_h20_base(latent_channels=latent_channels)
        if key == "atlas-h20-medium":
            return cls.atlas_h20_medium(latent_channels=latent_channels)
        if key == "atlas-v100-120m":
            return cls.atlas_v100_120m(latent_channels=latent_channels)
        if key == "atlas-dryrun-small":
            return cls.atlas_dryrun_small(latent_channels=latent_channels)
        if key == "atlas-dryrun-tiny":
            return cls.atlas_dryrun_tiny(latent_channels=latent_channels)
        raise ValueError(f"Unknown AtlasConfig preset: {name}")


@dataclass
class Atlas3DConfig:
    """Hyperparameters for Atlas-3D depth and Gaussian splatting heads (Section D.1)."""

    patch_size: int = 16
    depth_loss_alpha: float = 0.2
    depth_loss_beta: float = 1.0
    depth_loss_lambda: float = 0.15
    scheduled_sampling_prob: float = 0.5
    context_confidence_threshold: float = 5.0

    # Gaussian splatting branch & losses
    conv_hidden_channels: int = 64
    max_ray_offset: float = 0.25
    scale_log_min: float = -4.0
    scale_log_max: float = 2.5
    voxel_size: float = 0.002
    gs_loss_mu: float = 0.1
    gs_loss_gamma_ssim: float = 0.2
    gs_loss_beta_scale: float = 0.1
    gs_loss_beta_vol: float = 1e4
    backbone_gs_grad_scale: float = 0.1
