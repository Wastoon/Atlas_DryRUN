# World Labs Atlas & Atlas-3D Technical Architecture Breakdown

> Reference reproduction specification derived from **World Labs — *Atlas: Autoregressive View Synthesis from Reconstruction to Generation*** ([Blog](https://worldlabs.ai/blog/atlas-paper) | [arXiv:2612.12474](https://arxiv.org/abs/2612.12474)).

---

## 1. Core Paradigm: Views Are All You Need

Atlas treats **text**, **scale anchors**, **posed/unposed RGB views**, and **pixel-space log-depth maps** (Atlas-3D) as blocks $\mathbf{b}_1, \dots, \mathbf{b}_{N+M}$ in a single flat token sequence:

$$p(\mathbf{b}_{N+1:N+M} \mid \mathbf{b}_{1:N}) = \prod_{i=N+1}^{N+M} p(\mathbf{b}_i \mid \mathbf{b}_{1:i-1})$$

Task selection is purely determined by prefix composition and sequence ordering:
- **Text-to-Image (T2I)**: `[text] -> [view_1]`
- **Text / Single-Image to 3D World**: `[text, (scale_anchors), view_1] -> [view_2, ..., view_M]`
- **Sparse-View Reconstruction & View Densification**: `[text, view_1..N] -> [view_{N+1}..{N+M}]`
- **4D Space-Time Control**: independent per-view camera ray frames $T_i \in \mathrm{SE}(3)$ + wall-clock timestamp RoPE ($t_{\text{sec}}=0$ for static worlds, varying $t_{\text{sec}}$ for dynamic scenes)
- **Single-Step Depth & 3DGS Reconstruction (Atlas-3D)**: `[view_1..V] -> [depth_1..V] -> unprojected 3D Gaussians`
- **Depth-to-Views Generation (Atlas-3D)**: `[text, depth_1..V] -> [view_1..V]`

---

## 2. Paper-to-Code Equation & Module Mapping

| Paper Section & Mechanism | Mathematical Specification | `Atlas_DryRUN` Implementation |
|---|---|---|
| **§3.1 / §F.1 Rectified Flow & Velocity MSE** | $\mathbf{z}_i = (1-t_i)\mathbf{x}_i + t_i\bm{\epsilon}_i$, network predicts clean $\hat{\mathbf{x}}_i$, velocity $\hat{\mathbf{v}}_i = (\mathbf{z}_i - \hat{\mathbf{x}}_i)/t_i$, loss $\frac{1}{\|\mathcal{F}\|}\sum_{i\in\mathcal{F}} \frac{\|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_F^2}{n_i d_z \max(t_i, 0.05)^2}$ | `atlas/objectives.py`: `compute_packed_teacher_forcing_loss` |
| **§F.1 Resolution-Shifted Timestep Prior** | $t_i = \sigma(\mu(n_i) + s_i), \; \mu(n) = 1.1 + \frac{1}{2}\ln(n/256)$, plus $P(t_i = 1) = 0.1$ pure-noise endpoint supervision | `atlas/objectives.py`: `resolution_shift_mu`, `sample_rectified_flow_timesteps` |
| **§3.1 / §F.1 Double-Sequence Teacher Forcing** | Layout `[inputs, clean_1..{V-1}, noisy_1..V]` ($2V-1$ view copies); `noisy_i` attends to `[inputs, clean_{1:i-1}, noisy_i]` | `atlas/flags.py`: `SequenceLayout.teacher_forcing` |
| **§3.2 / §E.1 RICE Camera Conditioning** | Right-handed patch ray frame $T_i = \begin{bmatrix} R_i & \mathbf{c}_i \\ \mathbf{0}^\top & 1 \end{bmatrix} \in \mathrm{SE}(3)$ with $\mathbf{e}_z = \mathbf{d}_i, \mathbf{e}_x \propto \mathbf{y}\times\mathbf{d}_i$; $\tilde{\mathbf{q}}_i = \mathbf{q}_i (I_5 \otimes T_i^{-1}), \tilde{\mathbf{k}}_j = \mathbf{k}_j (I_5 \otimes T_j^\top)$ | `atlas/cameras.py`: `build_ray_frames`, `PinholeCamera`, `BrownConradyCamera`, `EquidistantFisheyeCamera`, `KannalaBrandtCamera`; `atlas/rice.py`: `RICEAndRoPEConditioner` |
| **§E.1.4 Missing Camera Reflection $S$** | Asymmetric orthogonal reflection $S = \operatorname{diag}(1,1,1,-1)$ ($\det S = -1$, $\|M_{ij}-S\|_F \ge 2$): $\tilde{\mathbf{q}}=\mathbf{q}, \tilde{\mathbf{k}}=\mathbf{k}(I_5\otimes S)$ | `atlas/rice.py`: `RICEAndRoPEConditioner._build_rice_operators` |
| **§E.1.5 Head Channel Split (128d)** | `28` time RoPE + `40` centered-row RoPE + `40` centered-col RoPE + `20` RICE = `128` channels/head | `atlas/config.py`, `atlas/rice.py` |
| **§E.2 / §E.5 Scale Anchors & Scale Aug** | 90th-percentile disparity $= 1$, $\log_2 \lambda \sim \mathcal{U}(-3, 3)$, image-space FPS `1..16` anchors, $\log z \to 64$d sinusoidal + MLP | `atlas/modalities.py`: `ScaleAnchorEmbedder`, `sample_scale_anchors_fps`, `normalize_and_augment_scene_scale` |
| **§E.3 Single-Stream Parallel DiT & adaLN-Single** | Alternating Global (even, $l=0$ first) & Local (odd) layers; merged bias-free $W_{\text{in}}$; GQA + scale-free RMSNorm + QK-Norm + SwiGLU; $\mathbf{h}' = \sqrt{1-2/L}\mathbf{h} + \sqrt{2/L}\bm{\alpha}\odot\operatorname{RMSNorm}(\mathbf{o})$ | `atlas/layers.py`: `AtlasParallelBlock`, `SharedAdaLNSingle`, `GlobalKVCache`; `atlas/model.py`: `AtlasModel` |
| **§E.3 muP Zero-Initialization** | Zero-init query slice of $W_{\text{in}}$, modulation linear output, and final $\hat{\mathbf{x}}$ linear head | `atlas/layers.py`, `atlas/model.py` |
| **§G.1 Branchless Flags & Packing** | 4-bit `TokenFlags` (`MODULATION`, `ROPE`, `CAMERA`, `NULL_CAMERA`) with `torch.where` neutral parameters; merged range-pair masks $R \le 3V$; batchless packing | `atlas/flags.py`: `TokenFlags`, `pack_layouts` |
| **§E.4 Rollout Orders & Contexts** | Sequential, Bit-Reversal (`0,4,2,6,1,5,3,7`), Sliding Window, and Hierarchical (cached keyframe prefix + independent segments) | `atlas/rollout.py`: `AtlasRolloutEngine`, `bit_reversal_permutation` |
| **§F.4 Few-Step SGF Distillation** | 8-step consistency sampler with shared random exit step $k \in \{1..8\}$ + parallel replay DMD (`CFG=2.5`) + Critic multi-layer (`12,16,20`) adversarial head | `atlas/distillation.py`: `SelfGradientForcingDistiller`, `CriticAdversarialHead` |
| **§D.1 Atlas-3D Depth & 3DGS** | Pixel-space $16\times 16$ log-depth ($t=1$ one-step regression), VGGT confidence L1 + gradient loss, Two-Pass Scheduled Sampling ($p=0.5$), context filtering ($c_i < 5$), ~84K-param 5-layer $3\times 3$ Conv 3DGS refiner, `0.002` voxel merge, stop-gradient loss caps, `0.1x` backbone grad scale | `atlas/atlas3d.py`: `Atlas3DModel`, `GaussianRefinementConvNet`, `merge_gaussians_in_voxels`, `stop_gradient_cap` |

---

## 3. Scale Presets

| Preset | Layers $L$ | Width $d$ | Query / KV Heads | Head Dim $d_h$ | FFN Width $3d$ | Layer Params |
|---|---|---|---|---|---|---|
| `AtlasConfig.atlas_14b()` | 32 | 6,144 | 48 / 8 (GQA 6:1) | 128 | 18,432 | 13.7B (428M/layer) |
| `AtlasConfig.atlas_5b()` | 28 | 4,096 | 32 / 8 (GQA 4:1) | 128 | 12,288 | 5.40B (193M/layer) |
| `AtlasConfig.atlas_dryrun_small()` | 8 | 512 | 4 / 2 (GQA 2:1) | 128 | 1,536 | ~31.5M |
| `AtlasConfig.atlas_dryrun_tiny()` | 6 | 256 | 2 / 1 (GQA 2:1) | 128 | 768 | ~5.9M |

All presets preserve the **exact 128-channel head geometry** (`28` time RoPE + `40` row RoPE + `40` col RoPE + `20` RICE = `128`), guaranteeing zero structural drift between dry-run verification and full 14B multi-node training.
