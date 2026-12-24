# `omni.data.detection`

Detection data preparation: supervised COCO-format datasets, zero-shot /
few-shot detection datasets, OV-LVIS v1 federated datasets, leakage audits, and
verified dataset readers.

## Contents

- [Modules](#modules)
- [OV-LVIS v1 workflow](#ov-lvis-v1-workflow)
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

## OV-LVIS v1 workflow

Fetch official LVIS v1 selections (check transfer/storage budgets with `--dry-run` first):

```bash
omni data fetch lvis --split train --role train --full --name v1-train-full --accept-terms
omni data fetch lvis --split val --role eval --full --name v1-val-full --accept-terms
```

Publish an OV-LVIS dataset (866 frequent+common base classes, 337 rare novel classes):

```bash
omni data prepare lvis --name lvis-v1-ovd \
  --train-selection lvis/v1-train-full \
  --val-fraction 0.1 --seed 42 \
  --eval-selection lvis/v1-val-full \
  --storage symlink
```

Key contract guarantees:
- Rare-category boxes are stripped from `train` and `valid`; base-positive images are kept.
- All LVIS `val` images are retained in `test`, including images with zero rare boxes
  (required as explicit negatives for official LVIS AP).
- Per-image `federated` metadata (`negative_category_ids`, `not_exhaustive_category_ids`)
  is preserved verbatim in JSONL rows, and filtered official annotation assets are written
  under `annotations/lvis_v1_valid.json` and `annotations/lvis_v1_test.json`.

## Dependency rules

- May import shared root modules (`omni.data.subset`, `omni.data.layout`,
  `omni.data.datacard`, `omni.data.sources`) and `omni.core`.
- Must not import `omni.data.depth`.
