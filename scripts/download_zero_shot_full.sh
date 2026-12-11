#!/usr/bin/env bash
# Full zero-shot detection dataset: full COCO train as base classes and a bounded Open
# Images novel test set. No GPU or DA3 labels are needed.
#
# `prepare detection` already rejects duplicate image keys, duplicate image bytes and
# held-out hits across the source selections while it builds, so this script does not
# re-audit the published dataset. Run `omni data audit` yourself if you want that
# independent recheck; it decodes every image, so it is deliberately not part of the build.
#
# NOVEL_IMAGES caps the Open Images download; a full Open Images pull is far larger.
# HELD_OUT optionally points at a registry JSON that base and validation must not contain.
# Set DRY_RUN=1 to rehearse offline.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

NOVEL_IMAGES="${NOVEL_IMAGES:-5000}"
DATASET="${DATASET:-zsd-coco-full}"
BUDGET=(--max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB")
HELD=()
if [[ -n "${HELD_OUT:-}" ]]; then
    HELD=(--held-out "$HELD_OUT")
fi

# 1. Base classes: full COCO train, no depth-benchmark exclusions needed for detection.
omni_run data fetch coco --root "$OMNI_DATA_HOME" --split train --role train --full \
    --name zsd-base-full --seed 42 --accept-terms "${BUDGET[@]}"

# 2. Novel classes: a bounded Open Images train selection.
omni_run data fetch openimages --root "$OMNI_DATA_HOME" --split train --role train \
    --max-images "$NOVEL_IMAGES" --seed 42 --name "zsd-novel-$NOVEL_IMAGES" \
    --accept-terms "${BUDGET[@]}"

# 3. Build the zero-shot dataset: 10% of base train is validation, novel images are test only.
ZSD_ARGS=(
    --root "$OMNI_DATA_HOME" --protocol zsd --name "$DATASET"
    --base-selection coco/zsd-base-full
    --novel-selection "openimages/zsd-novel-$NOVEL_IMAGES"
    --val-fraction 0.1 --seed 42 --min-instances 20
    ${HELD[@]+"${HELD[@]}"}
)
omni data prepare detection "${ZSD_ARGS[@]}" --dry-run
omni_run data prepare detection "${ZSD_ARGS[@]}"

echo "Done: $OMNI_DATA_HOME/datasets/detection/$DATASET"
