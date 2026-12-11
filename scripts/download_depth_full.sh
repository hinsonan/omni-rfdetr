#!/usr/bin/env bash
# Download the depth sources: the four held-out benchmarks and the full COCO train set.
#
# This only fetches pixels. Labelling is now part of training: the DA3 teacher runs on
# the first epoch and writes its cache beside the images, so there is no separate
# label or publish step.
#
# Usage:
#   bash scripts/download_depth_full.sh
#   DRY_RUN=1 bash scripts/download_depth_full.sh     # offline estimate, no writes
#   MAX_TRANSFER_GB=200 bash scripts/download_depth_full.sh
#
# Environment:
#   OMNI_DATA_HOME    Data root (default: $REPO_ROOT/omni-depth-full)
#   MAX_TRANSFER_GB   Per-command download cap (default: 100)
#   MAX_STORAGE_GB    Total data-root cap (default: 250)
#   RESERVE_GB        Free space to leave (default: 10)
#   DRY_RUN=1         Append --dry-run to every omni call
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# Held-out benchmarks are excluded from the training corpus so a zero-shot number
# cannot be trained on. Same set the evaluation command reads.
EXCLUDES=(
    --exclude-selection da2k/heldout-full
    --exclude-selection diode/heldout-full
    --exclude-selection nyuv2/heldout-full
    --exclude-selection kitti/heldout-full
)
BUDGET=(--max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB")

# 1. Held-out evaluation sets. Never pseudo-labelled, never trained on.
omni_run data fetch da2k --root "$OMNI_DATA_HOME" --split test --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch diode --root "$OMNI_DATA_HOME" --split val --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch nyuv2 --root "$OMNI_DATA_HOME" --split test --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"
omni_run data fetch kitti --root "$OMNI_DATA_HOME" --split eigen_benchmark --role eval --full \
    --name heldout-full --accept-terms "${BUDGET[@]}"

# 2. Full COCO train source, minus the held-out image keys.
omni_run data fetch coco --root "$OMNI_DATA_HOME" --split train --role train --full \
    --name coco-train-full --seed 42 "${EXCLUDES[@]}" --accept-terms "${BUDGET[@]}"

if [[ "$DRY_RUN" == 1 ]]; then
    echo "Dry run complete. Nothing was downloaded."
    exit 0
fi

echo "Downloaded into $OMNI_DATA_HOME"
echo "Next: label and train in one pass, e.g."
echo "  omni train depth --images $OMNI_DATA_HOME/raw/coco/2017/train2017 \\"
echo "      --cache $OMNI_DATA_HOME/coco-train.cache --output runs/depth/coco"
