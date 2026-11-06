#!/usr/bin/env bash
#
# COCO + Open Images V7 -> depth dataset + zero/few-shot detection datasets.
# Plain commands, run top to bottom. Raw bytes are downloaded once and reused.
#
set -euo pipefail

cd /home/hinson/projects/omni-rfdetr
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"


# --- 1. Selections: images only; boxes are extracted later ----------------
omni data fetch coco --root "$OMNI_DATA_HOME" --split train --role train \
  --max-images 3500 --seed 42 --name train-3500-seed42 \
  --accept-terms --download-workers 32

omni data fetch coco --root "$OMNI_DATA_HOME" --split train --role dev \
  --max-images 300 --seed 42 --name dev-300-seed42 \
  --exclude-selection coco/train-3500-seed42 \
  --accept-terms --download-workers 32

omni data fetch openimages --root "$OMNI_DATA_HOME" --split train \
  --max-images 5000 --seed 42 --role train --name train-5000-seed42 \
  --accept-terms --download-workers 32


# --- 2. Held-out depth benchmarks ----------------------------------------
omni data fetch da2k  --root "$OMNI_DATA_HOME" --full --role eval --name eval-full --accept-terms
omni data fetch diode --root "$OMNI_DATA_HOME" --split val --full --role eval --name eval-full --accept-terms
omni data fetch kitti --root "$OMNI_DATA_HOME" --split eigen_benchmark --full --role eval --name eval-full --accept-terms
omni data fetch nyuv2 --root "$OMNI_DATA_HOME" --split test --full --role eval --name eval-full --accept-terms


# --- 3. Depth dataset: auto-labels train+val+extra, then builds -----------
omni data prepare --root "$OMNI_DATA_HOME" --kind depth --name pilot-v3 --auto-label \
  --train-selection coco/train-3500-seed42 \
  --val-selection   coco/dev-300-seed42 \
  --extra-selection openimages/train-5000-seed42 \
  --eval-selection  da2k/eval-full diode/eval-full kitti/eval-full nyuv2/eval-full \
  --process-res 504 --label-size 312 --storage-dtype float32 \
  --precision auto --batch-size 8 --workers 4 \
  --max-storage-gb 60 --checkpoint-every 500


# --- 4. Zero-shot and few-shot detection datasets ------------------------
omni data prepare --root "$OMNI_DATA_HOME" --kind detection --protocol zsd --name oi-coco-zsd \
  --base-selection  coco/train-3500-seed42 \
  --novel-selection openimages/train-5000-seed42 \
  --min-instances 20

omni data prepare --root "$OMNI_DATA_HOME" --kind detection --protocol fsod --name oi-coco-5shot --shots 5 \
  --base-selection  coco/train-3500-seed42 \
  --novel-selection openimages/train-5000-seed42 \
  --min-instances 20


# --- 5. Check, then train ------------------------------------------------
omni data status --root "$OMNI_DATA_HOME"
omni data verify --root "$OMNI_DATA_HOME"

omni train depth --dry-run --root "$OMNI_DATA_HOME" --collection pilot-v3 --variant seg-nano

omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --output "$OMNI_DATA_HOME/runs/depth/pilot-v3" --variant seg-nano
