#!/usr/bin/env bash
# One-command Huawei Ascend 910B / 910C (64GB NPU) launcher for Atlas & Atlas-3D on Project Aria ADT.
# Auto-sources CANN set_env.sh, configures driver libs + HCCL + NPU memory tuning, detects 1..8 NPUs, and runs BF16 DDP + W&B.
set -eo pipefail

export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"

# 1. Source Ascend CANN environment safely (set +u avoids unbound variable errors inside CANN set_env.sh)
set +u
for env_script in \
  /home/tiger/Ascend/cann-9.0.1/set_env.sh \
  /home/tiger/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/nnae/set_env.sh \
  /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [ -f "${env_script}" ]; then
    # shellcheck disable=SC1090
    source "${env_script}" || true
    break
  fi
done
set -u

# Auto-detect shared training root (/mnt/bn/kmno4 on Ascend workers or /mnt/bn/adt on login/GPU nodes)
if [ -z "${ATLAS_ROOT:-}" ]; then
  if [ -d "/mnt/bn/kmno4/atlas_training" ]; then
    ATLAS_ROOT="/mnt/bn/kmno4/atlas_training"
  else
    ATLAS_ROOT="/mnt/bn/adt/atlas_training"
  fi
fi

# Auto-detect torch_npu Python & torchrun
if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/mnt/bn/kmno4/envs/poi-npu/bin/python" ]; then
    PYTHON_BIN="/mnt/bn/kmno4/envs/poi-npu/bin/python"
    TORCHRUN_BIN="/mnt/bn/kmno4/envs/poi-npu/bin/torchrun"
  else
    PYTHON_BIN="python3"
    TORCHRUN_BIN="torchrun"
  fi
else
  TORCHRUN_BIN="${TORCHRUN_BIN:-$(dirname "${PYTHON_BIN}")/torchrun}"
fi

REPO_DIR="${ATLAS_ROOT}/Atlas_DryRUN"
# Prefer local NVMe SSD dataset (avoids ByteNAS inode limits and accelerates DataLoader I/O)
if [ -z "${DATA_DIR:-}" ]; then
  if [ -f "/tmp/atlas_training/datasets/aria_adt_atlas/manifest.json" ]; then
    DATA_DIR="/tmp/atlas_training/datasets/aria_adt_atlas"
  elif [ -f "${ATLAS_ROOT}/datasets/aria_adt_atlas.tar" ]; then
    echo "[Data] Unpacking ${ATLAS_ROOT}/datasets/aria_adt_atlas.tar to local NVMe /tmp/atlas_training/datasets/ ..."
    mkdir -p /tmp/atlas_training/datasets
    tar -xf "${ATLAS_ROOT}/datasets/aria_adt_atlas.tar" -C /tmp/atlas_training/datasets
    DATA_DIR="/tmp/atlas_training/datasets/aria_adt_atlas"
  else
    DATA_DIR="${ATLAS_ROOT}/datasets/aria_adt_atlas"
  fi
fi
VAE_DIR="${VAE_DIR:-${ATLAS_ROOT}/pretrained/sdxl-vae-fp16-fix}"
RUN_NAME="${RUN_NAME:-ascend_atlas_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-${ATLAS_ROOT}/runs/${RUN_NAME}}"

# 64GB Ascend 910B/910C defaults: ~202M model at 256p x 12 views (~19.5GB HBM/NPU)
PRESET="${PRESET:-atlas-910c-medium}"
PHASE="${PHASE:-both}"                   # nvs | atlas3d | both
IMAGE_SIZE="${IMAGE_SIZE:-256}"          # 256 (Phase 1) or 512 (Phase 2)
NUM_VIEWS="${NUM_VIEWS:-12}"
PACK_SIZE="${PACK_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
STEPS="${STEPS:-20000}"
STEPS_3D="${STEPS_3D:-4000}"
LR="${LR:-3e-4}"
WANDB_MODE="${WANDB_MODE:-offline}"

echo "============================================================"
echo " Atlas Huawei Ascend 910B/910C (64GB NPU) Launcher"
echo "   PYTHON_BIN: ${PYTHON_BIN}"
echo "   REPO_DIR  : ${REPO_DIR}"
echo "   DATA_DIR  : ${DATA_DIR}"
echo "   VAE_DIR   : ${VAE_DIR}"
echo "   OUT_DIR   : ${OUT_DIR}"
echo "   PRESET    : ${PRESET} | PHASE=${PHASE} | ${IMAGE_SIZE}p x ${NUM_VIEWS} views"
echo "============================================================"

if [ ! -f "${DATA_DIR}/manifest.json" ]; then
  echo "[ERROR] Missing ${DATA_DIR}/manifest.json!"
  exit 1
fi
if [ ! -d "${VAE_DIR}" ]; then
  echo "[ERROR] Missing frozen VAE directory ${VAE_DIR}!"
  exit 1
fi

"${PYTHON_BIN}" -c "import torch, torch_npu; assert torch.npu.is_available(), 'NPU not available'; print('[NPU OK]', torch.__version__, torch_npu.__version__, 'npu_count=', torch.npu.device_count())"

"${PYTHON_BIN}" -c "from diffusers import AutoencoderKL; import wandb, PIL, safetensors" 2>/dev/null || \
  "${PYTHON_BIN}" -m pip install --no-deps --quiet diffusers

NUM_NPUS=$("${PYTHON_BIN}" -c "import torch, torch_npu; print(torch.npu.device_count())")
echo "[NPU Check] Detected ${NUM_NPUS} Ascend NPU(s)"
npu-smi info 2>/dev/null | head -n 25 || true

cd "${REPO_DIR}"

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
  "${TORCHRUN_BIN}" --standalone --nproc_per_node="${NUM_NPUS}" scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
else
  echo "[Launch] Single-NPU Ascend execution"
  "${PYTHON_BIN}" scripts/train_h20.py "${COMMON_ARGS[@]}" "$@"
fi
