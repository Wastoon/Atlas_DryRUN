"""World Labs Atlas & Atlas-3D open-source PyTorch reproduction (arXiv:2612.12474)."""

from atlas.atlas3d import (
    Atlas3DModel,
    GaussianCloud,
    confidence_weighted_depth_loss,
    filter_depth_context,
    merge_gaussians_in_voxels,
    stop_gradient_cap,
)
from atlas.cameras import (
    BrownConradyCamera,
    CentralCamera,
    EquidistantFisheyeCamera,
    KannalaBrandtCamera,
    PinholeCamera,
    build_ray_frames,
    invert_se3,
    patch_grid_coordinates,
)
from atlas.config import Atlas3DConfig, AtlasConfig
from atlas.data import (
    ProceduralSceneData,
    arrange_views_in_lane_order,
    farthest_point_keyframes_by_covisibility,
    generate_procedural_4d_world,
    sample_covisibility_dfs_path,
    scene_to_training_sample,
)
from atlas.dataset import AtlasMultiViewDataset, make_pinhole_from_tensor
from atlas.device import (
    autocast_context,
    configure_hardware_flags,
    init_distributed_device,
    is_npu_available,
    make_grad_scaler,
    max_memory_allocated_gb,
    resolve_device_type,
    safe_sdpa,
    select_amp_dtype,
)
from atlas.vae_adapter import FrozenDiffusersVAEAdapter, build_latent_codec
from atlas.distillation import CriticAdversarialHead, SelfGradientForcingDistiller
from atlas.flags import BlockRole, BlockSpec, PackedSequence, SequenceLayout, TokenFlags, pack_layouts
from atlas.layers import AtlasParallelBlock, GlobalKVCache, SharedAdaLNSingle
from atlas.modalities import (
    PatchLatentCodec,
    ScaleAnchorEmbedder,
    ScaleFreeRMSNorm,
    TextProjector,
    TokenBatch,
    ViewLatentEmbedder,
    normalize_and_augment_scene_scale,
    sample_scale_anchors_fps,
)
from atlas.model import AtlasModel
from atlas.objectives import (
    PosedViewSample,
    TrainingSequenceSample,
    build_teacher_forcing_tokens_and_targets,
    compute_packed_teacher_forcing_loss,
    resolution_shift_mu,
    sample_rectified_flow_timesteps,
)
from atlas.rice import RICEAndRoPEConditioner, count_active_rope_bands
from atlas.rollout import AtlasRolloutEngine, TargetViewQuery, bit_reversal_permutation

__all__ = [
    "AtlasConfig",
    "Atlas3DConfig",
    "AtlasModel",
    "Atlas3DModel",
    "AtlasParallelBlock",
    "GlobalKVCache",
    "SharedAdaLNSingle",
    "TokenFlags",
    "BlockRole",
    "BlockSpec",
    "SequenceLayout",
    "PackedSequence",
    "pack_layouts",
    "CentralCamera",
    "PinholeCamera",
    "BrownConradyCamera",
    "EquidistantFisheyeCamera",
    "KannalaBrandtCamera",
    "build_ray_frames",
    "invert_se3",
    "patch_grid_coordinates",
    "RICEAndRoPEConditioner",
    "count_active_rope_bands",
    "ScaleFreeRMSNorm",
    "TextProjector",
    "ScaleAnchorEmbedder",
    "ViewLatentEmbedder",
    "PatchLatentCodec",
    "TokenBatch",
    "sample_scale_anchors_fps",
    "normalize_and_augment_scene_scale",
    "PosedViewSample",
    "TrainingSequenceSample",
    "resolution_shift_mu",
    "sample_rectified_flow_timesteps",
    "build_teacher_forcing_tokens_and_targets",
    "compute_packed_teacher_forcing_loss",
    "AtlasRolloutEngine",
    "TargetViewQuery",
    "bit_reversal_permutation",
    "GaussianCloud",
    "confidence_weighted_depth_loss",
    "filter_depth_context",
    "merge_gaussians_in_voxels",
    "stop_gradient_cap",
    "CriticAdversarialHead",
    "SelfGradientForcingDistiller",
    "ProceduralSceneData",
    "generate_procedural_4d_world",
    "scene_to_training_sample",
    "sample_covisibility_dfs_path",
    "farthest_point_keyframes_by_covisibility",
    "arrange_views_in_lane_order",
]
