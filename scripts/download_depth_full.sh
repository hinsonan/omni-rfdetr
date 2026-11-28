#!/usr/bin/env bash
# Full depth dataset: held-out benchmarks, full COCO train, DA3 inference, verify, optional HF upload.
# Long-running: tens of GB of downloads and labeling on ~118k COCO images with a GPU.
# Follows src/omni/depth/training/FULL_RUN.md. Set DRY_RUN=1 to rehearse offline.
# Set HF_REPO_ID=user/repo (and HF_TOKEN=hf_...) to upload after verification.
# Repositories are created public; set HF_PRIVATE=1 to create one private.
# STORAGE=symlink (default) or copy. copy publishes a self-contained dataset for upload;
# it roughly doubles label storage, so budget 300 GB+ for the full COCO run, or 400 GB+
# when the public shard pack is built too.
# DEDUPE_EXACT defaults to 1: official COCO repeats a few images byte-for-byte, so the
# preparation keeps the lowest image key of each identical pair and records the drop.
# UPLOAD_LAYOUT defaults to shards for copy and labels for symlink. shards publishes the
# copy dataset as verified tar shards (recommended for public repos); dataset uploads the
# raw copy-mode directory; labels uploads labels plus metadata.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATASET="${DATASET:-coco-depth-full}"
HF_REPO_ID="${HF_REPO_ID:-}"
HF_PRIVATE="${HF_PRIVATE:-0}"
STORAGE="${STORAGE:-symlink}"
PACK_DIR="${PACK_DIR:-$OMNI_DATA_HOME/exports/$DATASET}"
SHARD_GB="${SHARD_GB:-2}"
UPLOAD_LAYOUT="${UPLOAD_LAYOUT:-}"
if [[ -z "$UPLOAD_LAYOUT" ]]; then
    if [[ "$STORAGE" == "copy" ]]; then UPLOAD_LAYOUT="shards"; else UPLOAD_LAYOUT="labels"; fi
fi
if [[ "$STORAGE" != "symlink" && "$STORAGE" != "copy" ]]; then
    echo "STORAGE must be symlink or copy, not $STORAGE." >&2
    exit 1
fi
if [[ "$UPLOAD_LAYOUT" != "labels" && "$UPLOAD_LAYOUT" != "dataset" && "$UPLOAD_LAYOUT" != "shards" ]]; then
    echo "UPLOAD_LAYOUT must be labels, dataset or shards, not $UPLOAD_LAYOUT." >&2
    exit 1
fi
if [[ "$UPLOAD_LAYOUT" == "shards" && "$STORAGE" != "copy" ]]; then
    echo "UPLOAD_LAYOUT=shards needs STORAGE=copy; a symlink dataset cannot be packed." >&2
    exit 1
fi

if [[ -n "$HF_REPO_ID" && "$DRY_RUN" != 1 && -z "${HF_TOKEN:-}" ]]; then
    echo "Set HF_TOKEN to a write-scoped Hugging Face token before running with HF_REPO_ID=$HF_REPO_ID." >&2
    exit 1
fi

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

# 3. Preflight, then run DA3 inference (--auto-label) and publish the dataset.
# Official COCO repeats a few images byte-for-byte. DEDUPE_EXACT=1 (default) keeps
# the lowest image key of each identical pair and records it in report.json;
# DEDUPE_EXACT=0 stops at the first duplicate instead.
DEDUPE_EXACT="${DEDUPE_EXACT:-1}"
DEPTH_ARGS=(
    --root "$OMNI_DATA_HOME" --name "$DATASET"
    --train-selection coco/coco-train-full --val-fraction 0.1 --seed 42
    --eval-selection "${EVAL[@]}"
    --auto-label --storage "$STORAGE" --device cuda --precision auto
    --process-res 504 --label-size 312 --storage-dtype float32
    --batch-size 2 --workers 4 --max-storage-gb "$MAX_STORAGE_GB"
    --reserve-gb "$RESERVE_GB" --checkpoint-every 500
)
if [[ "$DEDUPE_EXACT" == 1 ]]; then
    DEPTH_ARGS+=(--dedupe-exact)
fi
if [[ "$DRY_RUN" == 1 && ! -f "$OMNI_DATA_HOME/selections/coco/coco-train-full/manifest.json" ]]; then
    echo "Dry run skipped prepare: fetch --dry-run does not write selection manifests."
else
    if [[ "$DRY_RUN" != 1 ]]; then
        omni data prepare depth "${DEPTH_ARGS[@]}" --dry-run
    fi
    omni_run data prepare depth "${DEPTH_ARGS[@]}"
fi

if [[ "$DRY_RUN" == 1 ]]; then
    echo "Dry run complete. No data fetched, labeled, verified, or uploaded."
    exit 0
fi

# 4. Verify all recorded artifacts and dataset receipts before upload.
echo "+ omni data verify --root $OMNI_DATA_HOME"
omni data verify --root "$OMNI_DATA_HOME"

# 5. Publish. Public copy datasets are packed as tar shards to stay inside the
# Hugging Face file limits; label-only and raw directory layouts remain available.
if [[ -n "$HF_REPO_ID" ]]; then
    UPLOAD_ARGS=(--root "$OMNI_DATA_HOME" --name "$DATASET" --repo-id "$HF_REPO_ID" --layout "$UPLOAD_LAYOUT")
    if [[ "$UPLOAD_LAYOUT" == "shards" ]]; then
        echo "+ python3 scripts/pack_depth_dataset.py --root $OMNI_DATA_HOME --name $DATASET --output $PACK_DIR --shard-gb $SHARD_GB"
        python3 "$REPO_ROOT/scripts/pack_depth_dataset.py" \
            --root "$OMNI_DATA_HOME" --name "$DATASET" --repo-id "$HF_REPO_ID" \
            --output "$PACK_DIR" --shard-gb "$SHARD_GB"
        UPLOAD_ARGS+=(--pack-dir "$PACK_DIR")
    elif [[ "$UPLOAD_LAYOUT" == "dataset" ]]; then
        echo "Warning: --layout dataset uploads roughly 236k files, above Hugging Face's" >&2
        echo "100k per repo recommendation. Use UPLOAD_LAYOUT=shards for a public repo." >&2
    fi
    if [[ "$HF_PRIVATE" == 1 ]]; then
        UPLOAD_ARGS+=(--private)
    fi
    echo "+ python3 scripts/upload_depth_labels.py ${UPLOAD_ARGS[*]}"
    python3 "$REPO_ROOT/scripts/upload_depth_labels.py" "${UPLOAD_ARGS[@]}"
else
    echo "Done. Set HF_REPO_ID=user/repo and HF_TOKEN=hf_... to upload to Hugging Face:"
    if [[ "$UPLOAD_LAYOUT" == "shards" ]]; then
        echo "  python3 scripts/pack_depth_dataset.py --root \"$OMNI_DATA_HOME\" --name \"$DATASET\" --repo-id <user/repo>"
    fi
    echo "  python3 scripts/upload_depth_labels.py --root \"$OMNI_DATA_HOME\" --name \"$DATASET\" --repo-id <user/repo> --layout $UPLOAD_LAYOUT"
fi
