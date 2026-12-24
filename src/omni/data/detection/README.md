# `omni.data.detection`

Detection data preparation: supervised COCO-format datasets, few-shot detection
datasets, OV-LVIS v1 federated zero-shot datasets, leakage audits, and verified
dataset readers. For shared fetching, budgets, and CLI overview, see
[data/README.md](../README.md).

## Contents

- [Modules](#modules)
- [OV-LVIS v1 workflow (zero-shot)](#ov-lvis-v1-workflow-zero-shot)
- [Few-shot detection (FSOD)](#few-shot-detection-fsod)
- [Standard supervised COCO](#standard-supervised-coco)
- [Leakage checks](#leakage-checks)
- [Dependency rules](#dependency-rules)

## Modules

- `labels.py`: Normalized detection box extraction for COCO and Open Images.
- `standard.py`: Supervised COCO-format dataset builder (`omni data prepare standard`).
- `zeroshot.py`: Few-shot detection builder (`omni data prepare detection --protocol fsod`).
- `lvis.py`: OV-LVIS v1 federated zero-shot builder (`omni data prepare lvis`).
- `leakage.py`: Split-overlap, digest, and held-out leakage checks (`omni data audit`).
- `taxonomy.py`: Open Images / COCO synonym canonicalization and class-split helpers.
- `readers.py`: Torch-free verified readers for published detection JSONL
  partitions and `classes.json` (shared by `omni.zero_shot` and `omni.data.viewer`).

## OV-LVIS v1 workflow (zero-shot)

Fetch official LVIS v1 selections (check transfer/storage budgets with `--dry-run` first):

```bash
omni data fetch lvis --split train --role train --full --name v1-train-full \
  --max-transfer-gb 30 --max-storage-gb 40 --accept-terms
omni data fetch lvis --split val --role eval --full --name v1-val-full \
  --max-transfer-gb 30 --max-storage-gb 40 --accept-terms
```

Publish an OV-LVIS dataset (866 frequent+common base classes, 337 rare novel classes):

```bash
omni data prepare lvis --name lvis-v1-ovd \
  --train-selection lvis/v1-train-full \
  --val-fraction 0.02 --seed 42 \
  --eval-selection lvis/v1-val-full \
  --generalized --storage symlink
```

Key contract guarantees:
- Rare-category boxes are stripped from `train` and `valid`; base-positive images are kept.
- `train` and `valid` are split grouped by `image.sha256`, and any `train`/`valid` row whose JPEG SHA-256 duplicates a `test` image is dropped so `test` stays 100% identical to official LVIS v1 `val`.
- All LVIS `val` images are retained in `test`, including images with zero rare boxes (required as explicit negatives for official LVIS AP).
- Per-image `federated` metadata (`negative_category_ids`, `not_exhaustive_category_ids`) is preserved verbatim in JSONL rows, and filtered official annotation assets are written under `annotations/lvis_v1_valid.json` and `annotations/lvis_v1_test.json`.

## Few-shot detection (FSOD)

```bash
# Novel-class selection.
omni data fetch openimages --split train --role train --max-images 2000 --seed 42 \
  --name train-novel-2000-seed42 --require-classes novel-classes.txt --accept-terms

# Few-shot detection uses K support images per novel class.
omni data prepare detection --protocol fsod --name oi-coco-5shot --shots 5 --seed 42 \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 --min-instances 20
```

- Detection never loads the depth teacher.
- `--class-split` is off by default: the split is derived from the novel selection, `--min-instances` and the taxonomy. Pass a JSON file (`base`, `novel`, optional `synonyms`, `excluded`) to pin a split.
- Base data gives `train` and `valid`. Novel data is reserved for evaluation.
- Exactly `K` support images per novel class, with disjoint `support` and `query` partitions.
- Use the Omni evaluator for novel classes (see [zero_shot/README.md](../../zero_shot/README.md)). An ordinary RF-DETR COCO loader uses the training-class mapping and cannot evaluate an unseen class bank.

## Standard supervised COCO

```bash
omni data prepare standard --name coco-detection \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 --storage symlink
```

Publishes `<split>/_annotations.coco.json` and `<split>/` images for supervised RF-DETR training.

## Leakage checks

- `--held-out registry.json` refuses base or validation selections that contain a registry image.
- Registry format: `{"entries": [{"dataset": "coco", "image_id": "...", "sha256": "..."}]}`. `sha256` is optional and matches the file digest.
- Ids match per dataset, so a COCO id never matches an Open Images id.

```bash
omni data prepare detection --protocol fsod --name oi-coco-5shot --shots 5 \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --held-out registry/held-out.json

omni data audit --name oi-coco-5shot --held-out registry/held-out.json
```

`omni data audit` recomputes checks from the published `train`, `valid` and `test`
indexes and image files. It writes `reports/leakage/<name>.json` and exits non-zero on
violations:
- the same source image, or identical decoded pixels, in two splits;
- a held-out image in train or valid;
- a novel-class box in train or valid;
- a base-class box in a non-generalized test split.

It is a deliberate recheck, not part of the build: `prepare detection` and `prepare lvis`
already reject duplicate image keys, duplicate image bytes and held-out hits while assembling
sources, and drop novel boxes from the base rows. The audit re-derives those from the
published files and adds the checks the build does not make, at the cost of decoding
every image.

Near-duplicates (difference hash within 5 bits, across splits) are listed but never
fail the audit. Novel-class boxes dropped from base and validation are counted in
`dataset.json` (`known_novel_boxes_in_base`).

## Dependency rules

- May import shared root modules (`omni.data.subset`, `omni.data.layout`,
  `omni.data.datacard`, `omni.data.sources`) and `omni.core`.
- Must not import `omni.data.depth`.
