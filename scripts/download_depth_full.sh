#!/usr/bin/env bash
# Full depth dataset: held-out benchmarks, full COCO train, DA3 labels, published dataset.
# Long-running: tens of GB of downloads and labeling on ~118k COCO images with a GPU.
# Follows src/omni/depth/training/FULL_RUN.md. Set DRY_RUN=1 to rehearse offline.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

EXCLUDES=(
    --exclude-selection da2k/heldout-full
    --exclude-selection diode/heldout-full
    --exclude-selection nyuv2/heldout-full
    --exclude-selection kitti/heldout-full
)
BUDGET=(--max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB")
EVAL=(da2k/heldout-full diode/heldout-full nyuv2/heldout-full kitti/heldout-full)

# 1. Held-out evaluation sets first. They are never pseudo-labeled or trained on.
omni_run data fetch da2k --root "$OMNI_DATA_HOME" --split test --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch diode --root "$OMNI_DATA_HOME" --split val --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch nyuv2 --root "$OMNI_DATA_HOME" --split test --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch kitti --root "$OMNI_DATA_HOME" --split eigen_benchmark --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"

# 2. Full COCO train source, minus held-out image keys.
omni_run data fetch coco --root "$OMNI_DATA_HOME" --split train --role train --full \
    --name coco-train-full --seed 42 "${EXCLUDES[@]}" --accept-terms "${BUDGET[@]}"

# 3. Preflight, then label and publish. Labels are generated only for COCO train/valid.
DEPTH_ARGS=(
    --root "$OMNI_DATA_HOME" --name coco-depth-full
    --train-selection coco/coco-train-full --val-fraction 0.1 --seed 42
    --eval-selection "${EVAL[@]}"
    --auto-label --storage symlink --device cuda --precision auto
    --process-res 504 --label-size 312 --storage-dtype float32
    --batch-size 2 --workers 4 --max-storage-gb "$MAX_STORAGE_GB"
    --reserve-gb "$RESERVE_GB" --checkpoint-every 500
)
omni data prepare depth "${DEPTH_ARGS[@]}" --dry-run
omni_run data prepare depth "${DEPTH_ARGS[@]}"

echo "Done. Verify assets with: omni data verify --root \"$OMNI_DATA_HOME\" (slow)"
