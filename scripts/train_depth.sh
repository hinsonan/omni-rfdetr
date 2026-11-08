#!/usr/bin/env bash
# Train the depth head on the full depth dataset. Runs a dry run first, then trains.
# Requires scripts/download_depth_full.sh to have published the dataset.
# Override with env: DATASET, VARIANT, EPOCHS, BATCH_SIZE, ACCUMULATION, DEVICE, OUTPUT.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATASET="${DATASET:-coco-depth-full}"
VARIANT="${VARIANT:-seg-nano}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ACCUMULATION="${ACCUMULATION:-4}"
DEVICE="${DEVICE:-cuda}"
OUTPUT="${OUTPUT:-$OMNI_DATA_HOME/runs/depth/$DATASET}"

TRAIN_ARGS=(
    --root "$OMNI_DATA_HOME" --dataset "$DATASET" --output "$OUTPUT"
    --variant "$VARIANT" --device "$DEVICE" --precision auto
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --accumulation "$ACCUMULATION" --seed 42
)

omni train depth "${TRAIN_ARGS[@]}" --dry-run
omni_run train depth "${TRAIN_ARGS[@]}"

echo "Checkpoint: $OUTPUT/depth_head.pt"
