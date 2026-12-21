#!/usr/bin/env bash
# One-command 512p high-resolution fine-tuning launcher for 4x/8x Huawei Ascend 910B/910C (64GB HBM).
# Automatically unpacks the single-inode Aria ADT archive onto local NVMe if not already present,
# warm-starts from the 256p step-20000 EMA checkpoint via --init-from, and logs natively to TensorBoard.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/mnt/bn/kmno4/atlas_training/Atlas_DryRUN}"
TAR_SRC="${TAR_SRC:-/mnt/bn/kmno4/atlas_training/datasets/aria_adt_atlas.tar}"
DATA_DIR="${DATA_DIR:-/tmp/atlas_training/datasets/aria_adt_atlas}"
INIT_CKPT="${INIT_CKPT:-/mnt/bn/kmno4/atlas_training/runs/prod_4x910b_202m_256p/checkpoints/atlas_step_020000.pt}"

if [ ! -f "$DATA_DIR/manifest.json" ]; then
  echo "[512p Launcher] Unpacking $TAR_SRC -> /tmp/atlas_training/datasets/ ..."
  mkdir -p /tmp/atlas_training/datasets
  tar -xf "$TAR_SRC" -C /tmp/atlas_training/datasets
fi

if [ ! -f "$INIT_CKPT" ]; then
  echo "[ERROR] 256p checkpoint not found: $INIT_CKPT" >&2
  exit 1
fi

export RUN_NAME="${RUN_NAME:-prod_4x910b_202m_512p}"
export PRESET="${PRESET:-atlas-910c-medium}"
export PHASE="${PHASE:-both}"
export IMAGE_SIZE="${IMAGE_SIZE:-512}"
export NUM_VIEWS="${NUM_VIEWS:-8}"
export PACK_SIZE="${PACK_SIZE:-1}"
export GRAD_ACCUM="${GRAD_ACCUM:-8}"
export STEPS="${STEPS:-10000}"
export STEPS_3D="${STEPS_3D:-2000}"
export LR="${LR:-1e-4}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export DATA_DIR

exec bash "$REPO_DIR/scripts/launch_910c.sh" \
  --init-from "$INIT_CKPT" \
  --warmup-steps 200 \
  --log-every 10 \
  --eval-every 250 \
  --save-every 500 \
  --eval-steps 16 \
  "$@"
