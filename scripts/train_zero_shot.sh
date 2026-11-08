#!/usr/bin/env bash
# Train the zero-shot adapter on the full zero-shot dataset. Runs a dry run first, then trains.
# Requires scripts/download_zero_shot_full.sh to have published the dataset.
# Override with env: DATASET, VARIANT, EPOCHS, BATCH_SIZE, OUTPUT.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATASET="${DATASET:-zsd-coco-full}"
VARIANT="${VARIANT:-seg-nano}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-8}"
OUTPUT="${OUTPUT:-$OMNI_DATA_HOME/runs/detection/$DATASET}"

TRAIN_ARGS=(
    --root "$OMNI_DATA_HOME" --dataset "$DATASET" --output "$OUTPUT"
    --variant "$VARIANT" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --precision auto
)

omni train detect "${TRAIN_ARGS[@]}" --dry-run
omni_run train detect "${TRAIN_ARGS[@]}"

echo "Checkpoint: $OUTPUT/detection_head.pt"
