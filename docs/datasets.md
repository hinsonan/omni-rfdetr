# Datasets guide

Everything you need to download the published datasets or prepare your own depth, zero-shot, and few-shot datasets.

For CLI internals and full flag lists, see [src/omni/data/README.md](../src/omni/data/README.md).

## Which path should I pick?

| Goal | Best path | Needs labels? |
|---|---|---|
| Train depth on your own photos | `omni train depth --images DIR` (+ optional `omni data cache fill`) | No (DA3 generates them) |
| Train depth on a reproducible, checksum-verified collection | `omni data prepare depth --auto-label` | No (DA3 generates them) |
| Train zero-shot detection on LVIS v1 | `omni data prepare lvis` | Uses official LVIS v1 |
| Train zero-shot detection on your own boxes | Build the `omni-detection-dataset` folder format below | Yes (native-pixel `xywh` boxes) |
| Evaluate few-shot detection on custom novel classes | `omni data prepare detection --protocol fsod` | Yes (COCO/Open Images selections) |

Set one data root for your workspace:

```bash
export OMNI_DATA_HOME="$PWD/omni-data"
```

Data moves through one layout under `$OMNI_DATA_HOME`:

```text
raw/ -> selections/ -> labels/ -> datasets/ -> runs/
```

---

## Use the published datasets on Hugging Face

### Depth: `hinsonan/omni-rfdetr-depth-images`

- **216,270** RGB images (**45.83 GiB** across 23 SHA-256 verified tar shards)
- Sources: COCO 2017, Open Images v7, Trans10K v2
- **Images only:** no labels or preset split shipped; DA3 generates relative inverse-depth labels on first use.

```bash
hf download hinsonan/omni-rfdetr-depth-images \
  --repo-type dataset --local-dir omni-rfdetr-depth-images

python omni-rfdetr-depth-images/extract_dataset.py --output /data/omni-depth
```

Plan for roughly **100+ GiB free disk** while downloading and extracting (tar shards + extracted images), plus extra room if you warm the DA3 teacher cache. You can delete the tar folder after extraction completes.

### Zero-shot detection: `hinsonan/omni-lvis-v1-ovd-benchmark`

- **97,353 train / 1,987 valid / 19,809 test** images (**21.60 GiB** across 6 verified tar shards)
- Vocabulary: **866 base / 337 novel** LVIS v1 classes
- Ready to pass directly to `omni train detect --dataset` and `omni eval detect --dataset`.

```bash
hf download hinsonan/omni-lvis-v1-ovd-benchmark \
  --repo-type dataset --local-dir omni-lvis-v1-ovd-benchmark

python omni-lvis-v1-ovd-benchmark/extract_dataset.py \
  --output /data/omni-lvis-v1-ovd-benchmark
```

Plan for roughly **50 GiB free disk** during download and extraction.

---

## Make your own depth dataset

Install the pseudo-label extra and the pinned DA3 teacher once:

```bash
python -m pip install -e '.[data,pseudo,train]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

### Option A: folder of images (fastest)

Put your RGB images in a folder (subfolders are fine). You do not need depth labels.

```text
/data/my-images/
├── scene_a/frame_0001.jpg
├── scene_a/frame_0002.jpg
└── scene_b/frame_0001.jpg
```

Warm the teacher cache once (recommended for more than a few thousand images), then dry-run training:

```bash
omni data cache fill --images /data/my-images --cache /data/my-images.cache \
  --batch-size 16 --device cuda

omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --output runs/depth/my-images --dry-run
```

- A deterministic validation holdout (default 5%) is written to `/data/my-images.cache/splits/{train.txt,val.txt,manifest.json}`.
- Use `--stratify-by-dir` to draw validation images evenly from each top-level folder.
- Use `--rescan` after adding new images to the folder.
- If you skip `cache fill`, the trainer fills the cache on the fly during epoch 0.

### Option B: immutable depth collection

Use this when you want checksum-verified snapshots, `sky_mask` supervision, or pinned held-out benchmarks (`nyuv2`, `kitti`, `da2k`, `diode`).

```bash
omni data fetch coco --split train --role train --max-images 5000 \
  --name my-depth-train --accept-terms
omni data fetch coco --split train --role dev --max-images 500 \
  --name my-depth-valid --exclude-selection coco/my-depth-train --accept-terms

omni data prepare depth --name my-depth --auto-label \
  --train-selection coco/my-depth-train \
  --val-selection coco/my-depth-valid --dry-run
```

Remove `--dry-run` to publish under `$OMNI_DATA_HOME/datasets/depth/my-depth/`.

### Depth format reference

Published collections contain:

```text
datasets/depth/<name>/
├── dataset.json                 # schema 1, kind "omni-depth-dataset"
├── _omni_assets.json            # asset receipts and SHA-256 hashes
├── taxonomy.json
├── report.json
├── train/
│   ├── depth.jsonl              # one JSON row per sample
│   ├── <sha256>.<ext>           # RGB image
│   └── depth/<sample>.npz       # inverse_depth, valid_mask, optional sky_mask
└── valid/
    └── ...
```

Each `.npz` label is uncompressed and stores relative inverse depth (**larger = nearer**, `0` where invalid, not meters):

```python
import numpy as np

with np.load("train/depth/221df...npz", allow_pickle=False) as label:
    inverse_depth = label["inverse_depth"]  # float32 or float16
    valid_mask = label["valid_mask"]        # bool
```

Each `train/depth.jsonl` row records image/label paths, SHA-256 digests, and grid sizes:

```json
{
  "sample_id": "coco2017:train2017/000000000001.jpg",
  "partition": "train",
  "image": {"path": "train/221df...jpg", "sha256": "...", "width": 640, "height": 480},
  "targets": {
    "depth": {
      "kind": "relative_inverse_depth",
      "supervision": "pseudo",
      "label_hw": [384, 384],
      "teacher_hw": [504, 504],
      "valid_fraction": 0.94,
      "asset": {"path": "train/depth/221df...npz", "sha256": "...", "role": "pseudo_inverse_depth"}
    }
  }
}
```

Use `omni data prepare depth` rather than writing hashes by hand. Full details: [src/omni/data/depth/README.md](../src/omni/data/depth/README.md).

---

## Make your own zero-shot or few-shot dataset

### Option A: OV-LVIS v1 (zero-shot)

Splits official LVIS v1 into **866 base** classes (used for training and validation) and **337 rare novel** classes (held out for `test`).

```bash
omni data fetch lvis --split train --role train --full \
  --name my-lvis-train --accept-terms
omni data fetch lvis --split val --role eval --full \
  --name my-lvis-val --accept-terms

omni data prepare lvis --name my-zsd \
  --train-selection lvis/my-lvis-train \
  --val-fraction 0.02 --seed 42 \
  --eval-selection lvis/my-lvis-val --generalized --dry-run
```

Remove `--dry-run` to publish under `$OMNI_DATA_HOME/datasets/detection/my-zsd/`.

### Option B: few-shot (FSOD) from COCO + Open Images

```bash
# 1. List your target novel class names (one per line).
cat <<'EOF' > novel-classes.txt
wheel
tire
helmet
EOF

# 2. Fetch base COCO and novel-class Open Images selections, then publish a nested 5-shot split.
omni data fetch coco --split train --role train --max-images 3500 --seed 42 --accept-terms
omni data fetch openimages --split train --role train --max-images 2000 --seed 42 \
  --name train-novel-2000-seed42 --require-classes novel-classes.txt --accept-terms

omni data prepare detection --protocol fsod --name my-fsod --shots 5 --seed 42 \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 --min-instances 20
```

To pin an explicit split instead of deriving it, pass `--class-split class_split.json`:

```json
{
  "base": ["person", "bicycle", "car"],
  "novel": ["wheel", "tire", "helmet"],
  "synonyms": {"hard hat": "helmet"},
  "excluded": []
}
```

### Option C: bring your own detection boxes

There is no automatic COCO/YOLO-to-ZSD converter command yet, so match this layout (use an extracted HF dataset as a template):

```text
datasets/detection/my-zsd/
├── dataset.json                 # required: schema 2 manifest + counts + file hashes
├── classes.json                 # required: base[], novel[], optional synonyms & ID maps
├── train.jsonl                  # required: base classes only
├── valid.jsonl                  # required: base classes only
├── test.jsonl                   # optional: novel / generalized test rows
├── support.jsonl / query.jsonl  # optional (fsod only): exact disjoint partition of test.jsonl
├── annotations/                 # optional (LVIS federated eval only)
└── train/ valid/ test/          # required: <sha256>.<ext> RGB images
```

#### What is required vs optional

| File / field | Required? | Notes |
|---|---|---|
| `dataset.json` `schema`, `kind` | Required | Must be `2` and `"omni-detection-dataset"`. |
| `dataset.json` `storage` | Required | `"copy"` (works anywhere) or `"symlink"` (must live under `<root>/datasets/detection/<name>/`). |
| `dataset.json` `counts` | Required | Exact line count for each published split (`train`, `valid`, and any optional `test`, `support`, `query`). |
| `dataset.json` `files` | Required | Receipt `{path, bytes, sha256}` for `classes.json` and every `*.jsonl` index. Verified on load. |
| `dataset.json` `class_split` | Optional | Defaults to `"classes.json"`; if set, must be `"classes.json"`. |
| `classes.json` `base`, `novel` | Required | Non-empty `base` list; `base` and `novel` must be unique and disjoint (case-insensitive). |
| `classes.json` `synonyms` | Optional | Flat map `{"alias": "canonical_name"}` (NOT a list). Used only with `--use-synonyms`. |
| `classes.json` `source_category_ids` | Optional | Maps class name to upstream integer ID; required if rows use `federated`. |
| `classes.json` `category_ids`, `frequency`, `definitions`, `excluded` | Optional | Metadata written by `prepare lvis` / `prepare detection`. |
| `train.jsonl`, `valid.jsonl` | Required | Must be non-empty, disjoint by `sample_id` and `image.sha256`, and contain **base classes only**. |
| `test.jsonl` | Optional | Holds novel (or generalized base + novel) evaluation rows. Disjoint from `train`/`valid`. |
| `support.jsonl`, `query.jsonl` | Optional | Needed for `--mode fsod`. When present, `support` + `query` must **exactly partition** `test.jsonl` (identical `sample_id`, `image`, `targets`). |
| Row `federated` | Optional | `{negative_category_ids: [...], not_exhaustive_category_ids: [...]}` using `source_category_ids`. **Use this if labels are partial.** Without it, every unboxed base class is trained as background. |
| `annotations/*.json` | Optional | Only used by the local LVIS federated AP evaluator when `annotation_coverage.scheme == "lvis-federated"`. |

#### Minimal `dataset.json`

```json
{
  "schema": 2,
  "kind": "omni-detection-dataset",
  "name": "my-zsd",
  "task": "detection",
  "protocol": "zsd",
  "storage": "copy",
  "class_split": "classes.json",
  "counts": {
    "train": 1000,
    "valid": 100,
    "test": 200
  },
  "files": {
    "classes.json": {"path": "classes.json", "bytes": 412, "sha256": "<sha256>"},
    "train.jsonl":  {"path": "train.jsonl",  "bytes": 182340, "sha256": "<sha256>"},
    "valid.jsonl":  {"path": "valid.jsonl",  "bytes": 18420,  "sha256": "<sha256>"},
    "test.jsonl":   {"path": "test.jsonl",   "bytes": 36910,  "sha256": "<sha256>"}
  }
}
```

#### Minimal `classes.json`

```json
{
  "base": ["person", "bicycle", "apple"],
  "novel": ["roller_skater", "waffle_iron"],
  "synonyms": {
    "waffle maker": "waffle_iron",
    "roller skater": "roller_skater"
  },
  "category_ids": {
    "person": 1,
    "bicycle": 2,
    "apple": 3,
    "roller_skater": 1000,
    "waffle_iron": 1001
  },
  "source_category_ids": {
    "person": 1,
    "bicycle": 2,
    "apple": 3,
    "roller_skater": 1000,
    "waffle_iron": 1001
  }
}
```

Note the `synonyms` direction: **`alias -> canonical`** (for example `"waffle maker": "waffle_iron"`). Multiple aliases can point to the same canonical class name. Pass `--use-synonyms` to `omni train detect` to render them as extra prompts (off by default).

#### Minimal row in `train.jsonl`

```json
{
  "sample_id": "my-source:000123",
  "partition": "train",
  "source": {"dataset": "my-source", "image_id": 123, "split": "train"},
  "federated": {
    "negative_category_ids": [2, 3],
    "not_exhaustive_category_ids": []
  },
  "image": {"path": "train/4a9b...jpg", "sha256": "<full-sha256>", "width": 1280, "height": 853},
  "targets": {
    "detection": {
      "boxes": [
        {"class": "person", "class_id": 0, "bbox": [120.5, 64.0, 210.0, 420.0], "iscrowd": false}
      ]
    }
  }
}
```

Key validation rules enforced at load time:
- `bbox` is **native-pixel `[x, y, width, height]`** inside the image bounds with positive size.
- `class_id` must match the exact 0-based index of `class` in `base + novel`.
- `image.path` must start with its split folder (`train/...`, `valid/...`, `test/...`), have no `..`, not be a symlink in `copy` mode, and match `image.sha256`.
- `train.jsonl` and `valid.jsonl` must contain **base classes only**; put novel boxes only in `test.jsonl` (and `support.jsonl` / `query.jsonl` for FSOD).
- If labels are partial (not every object is boxed), fill `federated.negative_category_ids` (verified absent base classes) and `federated.not_exhaustive_category_ids` (classes that may appear unboxed). Without `federated`, every unboxed base class is treated as a negative.

---

## Verify before training

Run this quick checklist on any new dataset before spending GPU time:

```bash
# 1. Check metadata, paths, and hashes without loading a model
omni train depth --images /data/my-images --cache /data/my-images.cache --dry-run
# or:
omni train detect --dataset /path/to/my-zsd --dry-run

# 2. Rehash published collections and check for train/val/test leakage
omni data verify
omni data audit --name my-zsd

# 3. Visually inspect images, boxes, or depth maps (requires `pip install -e '.[viewer]'`)
omni data view --name my-zsd
```

For cache inspection on `--images` runs: `omni data cache status --cache /data/my-images.cache`.
