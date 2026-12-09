#!/usr/bin/env bash
# One-command H20 96GB launcher for Atlas & Atlas-3D on preprocessed Project Aria ADT data.
# Auto-detects 1..8 GPUs, ensures dependencies exist in fresh containers, and launches BF16 DDP + W&B.
set -euo pipefail

ATLAS_ROOT="${ATLAS_ROOT:-/mnt/bn/adt/atlas_training}"
REPO_DIR="${ATLAS_ROOT}/Atlas_DryRUN"
DATA_DIR="${DATA_DIR:-${ATLAS_ROOT}/datasets/aria_adt_atlas}"
VAE_DIR="${VAE_DIR:-${ATLAS_ROOT}/pretrained/sdxl-vae-fp16-fix}"
RUN_NAME="${RUN_NAME:-h20_atlas_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${ATLAS_ROOT}/runs/${RUN_NAME}}"

PRESET="${PRESET:-atlas-h20-medium}"     # atlas-h20-medium (~230M) or atlas-h20-base (~630M)
PHASE="${PHASE:-both}"                   # nvs | atlas3d | both
IMAGE_SIZE="${IMAGE_SIZE:-256}"          # 256 (fast Phase 1) or 512 (high-res Phase 2)
NUM_VIEWS="${NUM_VIEWS:-12}"             # 8..16 views per double-sequence pack
PACK_SIZE="${PACK_SIZE:-2}"              # Sequences packed per micro-step on 96GB H20
GRAD_ACCUM="${GRAD_ACCUM:-4}"
STEPS="${STEPS:-20000}"
STEPS_3D="${STEPS_3D:-4000}"
LR="${LR:-3e-4}"
WANDB_MODE="${WANDB_MODE:-offline}"      # offline (safe in restricted clusters) or online

echo "============================================================"
echo " Atlas H20 96GB Launcher"
echo "   REPO_DIR  : ${REPO_DIR}"
echo "   DATA_DIR  : ${DATA_DIR}"
echo "   VAE_DIR   : ${VAE_DIR}"
echo "   OUT_DIR   : ${OUT_DIR}"
echo "   PRESET    : ${PRESET} | PHASE=${PHASE} | ${IMAGE_SIZE}p x ${NUM_VIEWS} views"
echo "============================================================"

# Verify dataset and pretrained VAE exist
if [ ! -f "${DATA_DIR}/manifest.json" ]; then
  echo "[ERROR] Missing ${DATA_DIR}/manifest.json! Run preprocess_aria_adt.py first."
  exit 1
fi
if [ ! -d "${VAE_DIR}" ]; then
  echo "[ERROR] Missing frozen VAE directory ${VAE_DIR}!"
  exit 1
fi

# Auto-install lightweight Python deps if running inside a brand-new H20 container
python3 -c "from diffusers import AutoencoderKL; import wandb, PIL, safetensors" 2>/dev/null || \
  pip install --user --quiet "huggingface-hub>=1.5.0,<2.0" diffusers wandb accelerate safetensors Pillow

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo 0)
echo "[GPU Check] Detected ${NUM_GPUS} NVIDIA GPU(s)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || true

cd "${REPO_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

COMMON_ARGS=(
  --dataset-root "${DATA_DIR}"
  --vae-path "${VAE_DIR}"
  --output-dir "${OUT_DIR}"
  --preset "${PRESET}"
  --phase "${PHASE}"
  --image-size "${IMAGE_SIZE}"
  --num-views "${NUM_VIEWS}"
  --pack-size "${PACK_SIZE}"
  --grad-accum "${GRAD_ACCUM}"
  --steps "${STEPS}"
  --steps-3d "${STEPS_3D}"
  --lr "${LR}"
  --precision bf16
  --wandb-mode "${WANDB_MODE}"
)

if [ "${NUM_GPUS}" -gt 1 ]; then
  echo "[Launch] Multi-GPU DDP via torchrun (${NUM_GPUS} GPUs)"
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
else
  echo "[Launch] Single-device execution"
  python3 scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
fi
