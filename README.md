# Atlas_DryRUN — Open-Source PyTorch Reproduction of World Labs Atlas & Atlas-3D

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2612.12474-b31b1b.svg)](https://arxiv.org/abs/2612.12474)
[![Blog](https://img.shields.io/badge/World_Labs-Technical_Blog-black.svg)](https://worldlabs.ai/blog/atlas-paper)

Clean, modular, mathematically faithful PyTorch reproduction of **World Labs' Atlas** and **Atlas-3D** (*Atlas: Autoregressive View Synthesis from Reconstruction to Generation*, [World Labs Technical Report](https://worldlabs.ai/blog/atlas-paper) / [arXiv:2612.12474](https://arxiv.org/abs/2612.12474)).

---

## Highlights & Reproduced Mechanisms

1. **RICE (Rigid Invariant Camera Encoding) & Non-Pinhole Ray Frames (`atlas/cameras.py`, `atlas/rice.py`)**
   - Per-patch local right-handed $\mathrm{SE}(3)$ ray frames supporting **Pinhole**, **Brown–Conrady** (radial/tangential distortion), **Equidistant Fisheye**, and **Kannala–Brandt Fisheye** lenses.
   - Per-token query/key factorization $\tilde{\mathbf{q}}_i = \mathbf{q}_i(I_5 \otimes T_i^{-1})$ and $\tilde{\mathbf{k}}_j = \mathbf{k}_j(I_5 \otimes T_j^\top)$ providing exact global $\mathrm{SE}(3)$ invariance while keeping transformed keys KV-cacheable.
   - **Asymmetric Null Reflection Operator** $S = \operatorname{diag}(1, 1, 1, -1)$ ($\det S = -1$, Frobenius distance $\ge 2$ per group from all valid $\mathrm{SE}(3)$ pairs) for unposed views and Camera Classifier-Free Guidance.
   - Exact **128-channel head split**: `28` timestamp RoPE + `40` centered-row RoPE + `40` centered-col RoPE + `20` RICE channels.

2. **Single-Stream Alternating Global/Local Parallel DiT (`atlas/layers.py`, `atlas/model.py`)**
   - PaLM/GPT-J parallel attention + SwiGLU blocks with merged bias-free joint projection $W_{\text{in}}$, Grouped-Query Attention (GQA), scale-free RMSNorm + QK-Norm, SwiGLU activation recomputation, and variance-preserving residual stream $\mathbf{h}' = \sqrt{1 - 2/L}\mathbf{h} + \sqrt{2/L}\bm{\alpha}\odot\operatorname{RMSNorm}(\mathbf{o})$.
   - Shared `adaLN-Single` noise modulation ($\bm{\gamma} = 1 + \tanh(u_1), \bm{\beta} = u_2, \bm{\alpha} = \tanh(u_3)$) and muP three-point zero-initialization.
   - Alternating **Global** (even layers, starting at $l=0$, cached in `GlobalKVCache`) and **Local** (odd layers, intra-block only, skipped by KV cache) attention.

3. **Branchless `TokenFlags`, Sequence Packing & Double-Sequence Teacher Forcing (`atlas/flags.py`, `atlas/objectives.py`)**
   - Branchless `torch.where` evaluation over 4-bit `TokenFlags` (`MODULATION`, `ROPE`, `CAMERA`, `NULL_CAMERA`) + merged query-key range masks ($R \le 3V$) + batchless sequence packing.
   - Double-sequence Teacher Forcing (`2V - 1` view copies), resolution-shifted Logit-Normal timestep prior $\mu(n) = 1.1 + \frac{1}{2}\ln(n/256)$ with `10%` $t=1$ endpoint supervision, and clipped velocity MSE loss ($t_{\min}=0.05$).
   - **Scale Anchors**: 90th-percentile disparity normalization, $\log_2\lambda \sim \mathcal{U}(-3, 3)$ scale augmentation, and image-space Farthest-Point Sampling (`1..16` anchors).

4. **Multi-Order KV-Cached Rollouts & SGF Few-Step Distillation (`atlas/rollout.py`, `atlas/distillation.py`)**
   - **Sequential**, **Sliding Window**, **Bit-Reversal** (`0, 4, 2, 6, 1, 5, 3, 7`), and **Hierarchical** (cached keyframe prefix + independent/parallel segment rollouts beyond training context length) samplers with Camera CFG.
   - **Self-Gradient Forcing (SGF)** distillation: 8-step consistency rollout with shared random exit jump + parallel replay DMD & multi-layer Critic adversarial discriminator.

5. **Atlas-3D Unified Depth & Feedforward 3D Gaussian Splatting (`atlas/atlas3d.py`)**
   - Pixel-space $16\times 16$ patch log-depth heads (no VAE; invalid pixels replaced by noise), 1-step depth & confidence regression, VGGT confidence-weighted L1 + gradient-matching loss, **Two-Pass Scheduled Sampling** ($p=0.5$), and inference confidence context filtering ($c_i < 5$).
   - Unprojected 3D Gaussian Splatting branch with ~84K-parameter 5-layer $3\times 3$ Conv refinement network, `0.002`-voxel opacity-weighted second-moment merging, stop-gradient loss capping, and `0.1x` backbone gradient scaling.

---

## Architecture Diagram

```mermaid
flowchart LR
    T["Text Tokens\n(Qwen3-4B 2560d -> Bias+RMSNorm+MLP)"] --> S["Packed Flat Token Stream\n+ 4-bit Branchless TokenFlags"]
    A["Scale Anchors (u,v,z)\n(log z -> 64d Sin+MLP + Ray Frame)"] --> S
    V["Views (Clean t=0 / Noisy t_i)\n(16x16 Latent Grid + Ray Frame)"] --> S
    D["Pixel Log-Depth (Atlas-3D)\n(16x16 Patchify, No VAE)"] --> S

    S --> B["L Alternating Parallel DiT Layers\nEven: Global Block-Causal + KV Cache\nOdd: Local Intra-Block\nRoPE (28t, 40r, 40c) + RICE (20)"]
    B --> X["x-Prediction Head -> x̂\nVelocity v̂ = (z_t - x̂) / t"]
    B --> H3D["Atlas-3D Heads\n1-Step Log-Depth & Confidence\n+ 3DGS Conv Refiner & Voxel Merge"]
```

For full mathematical equations and paper-to-code mapping, see [`docs/ARCHITECTURE_BREAKDOWN.md`](docs/ARCHITECTURE_BREAKDOWN.md).

---

## Repository Structure

```text
Atlas_DryRUN/
├── atlas/
│   ├── config.py          # Atlas-14B, Atlas-5B, and muP DryRun presets
│   ├── flags.py           # Branchless TokenFlags, SequenceLayout, range masks & packing
│   ├── cameras.py         # Pinhole, Brown-Conrady, Equidistant & Kannala-Brandt ray frames
│   ├── rice.py            # RICE SE(3)-invariant camera encoding, null operator S & 3D RoPE
│   ├── modalities.py      # Text, View, Scale Anchor tokenizers & scene scale augmentation
│   ├── layers.py          # SharedAdaLNSingle, GlobalKVCache & AtlasParallelBlock
│   ├── model.py           # Single-stream AtlasModel & exact matmul FLOPs estimator
│   ├── objectives.py      # Double-sequence teacher forcing & clipped velocity MSE
│   ├── rollout.py         # Sequential, Bit-Reversal, Sliding Window & Hierarchical rollouts
│   ├── atlas3d.py         # 1-step depth, Two-Pass Scheduled Sampling, 3DGS & voxel merge
│   ├── distillation.py    # Few-step Self-Gradient Forcing (SGF) + DMD + Critic GAN head
│   └── data.py            # Covisibility DFS, 5 lane orders & analytic 4D world renderer
├── docs/
│   └── ARCHITECTURE_BREAKDOWN.md
├── scripts/
│   └── run_dryrun.py      # End-to-end training, rollout & Atlas-3D dry-run (native W&B support)
├── tests/
│   └── test_atlas_suite.py # 13 comprehensive theorem & architectural verification unit tests
└── pyproject.toml
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -e ".[dev]"
```

### 2. Run Mathematical & Architectural Unit Tests

Verifies Table E2 5B/14B parameter counts, Theorem E.1 global $\mathrm{SE}(3)$ invariance of RICE, Theorem E.3 reflection operator $S$ margin & norm preservation, non-pinhole $\mathrm{SO}(3)$ ray frames, active RoPE band equations, double-sequence teacher forcing masks, batchless sequence packing equivalence, muP zero-initialization, Global KV-cache equivalence, rollout strategies, Atlas-3D depth/3DGS heads, and SGF distillation:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Run End-to-End Dry-Run (View Synthesis + Multi-Order Rollout + Atlas-3D + W&B)

Self-contained procedural 4D ray-traced sphere scenes — requires **zero external dataset or weight downloads**:

```bash
# Offline W&B mode (default, logs metrics & rendered rollout/depth grids locally; sync anytime via `wandb sync`)
python scripts/run_dryrun.py --steps 40 --steps-3d 20 --wandb-mode offline --output-dir outputs/dryrun

# Online W&B mode
python scripts/run_dryrun.py --steps 100 --steps-3d 40 --wandb-mode online --wandb-project Atlas_DryRUN
```

### 4. Project Aria ADT Preprocessing & H20 96GB Production Training

Convert raw Project Aria Digital Twin (ADT) `.vrs` sequences (RGB + metric depth + 6DoF poses + Fisheye624 calibration) into upright `512×512` Atlas multi-view sequences:

```bash
python scripts/preprocess_aria_adt.py \
  --input-root /mnt/bn/adt/projectaria_tools_adt_data \
  --output-root /mnt/bn/adt/atlas_training/datasets/aria_adt_atlas \
  --image-size 512 --target-fps 2.0 --max-frames-per-seq 120 --workers 24
```

Launch H20 96GB BF16 / Multi-GPU DDP training (auto-detects 1–8 GPUs, uses local frozen SDXL/FLUX VAE + W&B):

```bash
bash scripts/launch_h20.sh
# Or customize preset / resolution / views:
PRESET=atlas-h20-base IMAGE_SIZE=512 NUM_VIEWS=16 PHASE=both bash scripts/launch_h20.sh
```

### 5. Huawei Ascend 910C (64GB NPU / CANN / HCCL) Training

Unified hardware abstraction (`atlas/device.py`) provides native `torch_npu` + `hccl` DDP + BF16 + NPU-safe additive-bias SDPA (`safe_sdpa`) + CPU-safe quantile scale grounding:

```bash
bash scripts/launch_910c.sh
# Or customize for 8x Ascend 910C HCCL DDP:
PRESET=atlas-910c-base IMAGE_SIZE=256 NUM_VIEWS=12 PACK_SIZE=1 GRAD_ACCUM=4 bash scripts/launch_910c.sh
```

---

## Citation

```bibtex
@article{worldlabs2026atlas,
  title   = {Atlas: Autoregressive View Synthesis from Reconstruction to Generation},
  author  = {Atlas Team, World Labs},
  journal = {arXiv preprint arXiv:2612.12474},
  year    = {2026}
}
```
