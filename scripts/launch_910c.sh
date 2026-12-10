#!/usr/bin/env bash
# One-command Huawei Ascend 910C (64GB NPU) launcher for Atlas & Atlas-3D on Project Aria ADT.
# Auto-sources CANN set_env.sh, configures HCCL + NPU memory tuning, detects 1..8 NPUs, and runs BF16 DDP + W&B.
set -euo pipefail

# 1. Source Ascend CANN environment if available
for env_script in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/nnae/set_env.sh \
  /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [ -f "${env_script}" ]; then
    # shellcheck disable=SC1090
    source "${env_script}" || true
  fi
done

ATLAS_ROOT="${ATLAS_ROOT:-/mnt/bn/adt/atlas_training}"
REPO_DIR="${ATLAS_ROOT}/Atlas_DryRUN"
DATA_DIR="${DATA_DIR:-${ATLAS_ROOT}/datasets/aria_adt_atlas}"
VAE_DIR="${VAE_DIR:-${ATLAS_ROOT}/pretrained/sdxl-vae-fp16-fix}"
RUN_NAME="${RUN_NAME:-ascend910c_atlas_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${ATLAS_ROOT}/runs/${RUN_NAME}}"

# 64GB Ascend 910C defaults: ~230M model at 256p x 12 views (or atlas-910c-base ~630M with PACK_SIZE=1)
PRESET="${PRESET:-atlas-910c-medium}"
PHASE="${PHASE:-both}"                   # nvs | atlas3d | both
IMAGE_SIZE="${IMAGE_SIZE:-256}"          # 256 (Phase 1) or 512 (Phase 2)
NUM_VIEWS="${NUM_VIEWS:-12}"
PACK_SIZE="${PACK_SIZE:-1}"              # Safe default for 64GB HBM; set 2 on 256p if headroom allows
GRAD_ACCUM="${GRAD_ACCUM:-8}"
STEPS="${STEPS:-20000}"
STEPS_3D="${STEPS_3D:-4000}"
LR="${LR:-3e-4}"
WANDB_MODE="${WANDB_MODE:-offline}"

echo "============================================================"
echo " Atlas Huawei Ascend 910C (64GB NPU) Launcher"
echo "   REPO_DIR  : ${REPO_DIR}"
echo "   DATA_DIR  : ${DATA_DIR}"
echo "   VAE_DIR   : ${VAE_DIR}"
echo "   OUT_DIR   : ${OUT_DIR}"
echo "   PRESET    : ${PRESET} | PHASE=${PHASE} | ${IMAGE_SIZE}p x ${NUM_VIEWS} views"
echo "============================================================"

if [ ! -f "${DATA_DIR}/manifest.json" ]; then
  echo "[ERROR] Missing ${DATA_DIR}/manifest.json! Run preprocess_aria_adt.py first."
  exit 1
fi
if [ ! -d "${VAE_DIR}" ]; then
  echo "[ERROR] Missing frozen VAE directory ${VAE_DIR}!"
  exit 1
fi

# Verify torch_npu exists on the Ascend container
python3 -c "import torch, torch_npu; assert torch.npu.is_available(), 'NPU not available'; print('[NPU OK]', torch.__version__, 'npu_count=', torch.npu.device_count())"

# Auto-install lightweight Python deps if running inside a fresh Ascend container
python3 -c "from diffusers import AutoencoderKL; import wandb, PIL, safetensors" 2>/dev/null || \
  pip install --user --quiet "huggingface-hub>=1.5.0,<2.0" diffusers wandb accelerate safetensors Pillow

NUM_NPUS=$(python3 -c "import torch, torch_npu; print(torch.npu.device_count())")
echo "[NPU Check] Detected ${NUM_NPUS} Ascend NPU(s)"
npu-smi info 2>/dev/null | head -n 25 || true

cd "${REPO_DIR}"

# Ascend 910C production performance & stability environment flags
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-100000}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_WHITELIST_DISABLE=1

COMMON_ARGS=(
  --device-type npu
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

if [ "${NUM_NPUS}" -gt 1 ]; then
  echo "[Launch] Multi-NPU HCCL DDP via torchrun (${NUM_NPUS} NPUs)"
  torchrun --standalone --nproc_per_node="${NUM_NPUS}" scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
else
  echo "[Launch] Single-NPU Ascend 910C execution"
  python3 scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
fi
