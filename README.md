<p align="center">
  <img src="docs/assets/omni-rfdetr-banner.svg" alt="omni-rfdetr: a robot with a frozen RF-DETR detector head and an Omni adapter body and legs for depth, zero-shot, and few-shot" width="100%">
</p>

<h1 align="center">omni-rfdetr</h1>

<p align="center">
  <strong>One frozen RF-DETR base. Snap-on perception heads.</strong><br>
  Stable boxes and masks, plus adapter-based relative depth, zero-shot open-vocabulary detection, and few-shot prompting.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://onnxruntime.ai/"><img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images"><img alt="Depth dataset on Hugging Face" src="https://img.shields.io/badge/Depth%20Dataset-Hugging%20Face-1C3957?logo=huggingface&logoColor=FFD21E&labelColor=0B1220"></a>
  <a href="https://huggingface.co/datasets/hinsonan/omni-lvis-v1-ovd-benchmark"><img alt="Zero-shot dataset on Hugging Face" src="https://img.shields.io/badge/Zero--Shot%20Dataset-Hugging%20Face-1C3957?logo=huggingface&logoColor=FFD21E&labelColor=0B1220"></a>
  <a href="https://github.com/hinsonan/omni-rfdetr"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-omni--rfdetr-181717?logo=github&logoColor=white"></a>
</p>

<p align="center">
  Frozen base: <a href="https://github.com/roboflow/rf-detr"><strong>RF-DETR</strong></a> by <a href="https://roboflow.com/"><strong>Roboflow</strong></a>.
</p>

---

Omni-RF-DETR wraps a **frozen RF-DETR Seg checkpoint** and adds trainable sibling heads without changing the base. Run fixed-class detection and instance segmentation as usual, then attach depth, zero-shot, or few-shot adapters to the same frozen backbone.

One self-contained model folder can carry the base plus every adapter, a combined ONNX graph, runnable Python/ONNX examples, metrics, and provenance.

## Inference examples

Each image shows three inference examples using the `seg-large` bundle with its frozen RF-DETR base and attached adapters. The top row is the original input and the bottom row is the model output.

<p align="center">
  <img src="docs/images/detection-segmentation.jpg" alt="Three frozen RF-DETR detection and instance segmentation examples from LVIS test and COCO" width="65%">
</p>
<p align="center"><em>Frozen base: detection and instance segmentation with unchanged RF-DETR box and mask outputs.</em></p>

<p align="center">
  <img src="docs/images/relative-depth.jpg" alt="Three relative inverse depth map pairs" width="65%">
</p>
<p align="center"><em>Depth adapter: relative inverse depth at the original image size, brighter and warmer = nearer. Experimental and not metric depth.</em></p>

<p align="center">
  <img src="docs/images/zero-shot.jpg" alt="Three zero-shot detection and segmentation examples from LVIS test and COCO" width="65%">
</p>
<p align="center"><em>Zero-shot adapter: class names only, mixing LVIS test and COCO images. Shown classes are <code>dinghy</code>, <code>roller_skate</code>, and <code>bus</code>.</em></p>

<p align="center">
  <img src="docs/images/few-shot.jpg" alt="Three few-shot detection and segmentation examples from LVIS test and COCO" width="65%">
</p>
<p align="center"><em>Few-shot adapter: one boxed support example per class for <code>train</code>, <code>cat</code>, and <code>pizza</code>, evaluated on a mix of LVIS test and COCO query images.</em></p>

## Contents

- [Capabilities](#capabilities)
- [Inference examples](#inference-examples)
- [Quick start](#quick-start)
- [Inference](#inference)
  - [Detection and segmentation](#detection-and-segmentation)
  - [Depth](#depth)
  - [Zero-shot open-vocabulary](#zero-shot-open-vocabulary)
  - [Prompted / few-shot](#prompted--few-shot)
  - [Notebooks](#notebooks)
- [Packaged models and ONNX](#packaged-models-and-onnx)
- [Datasets](#datasets)
  - [Training datasets on Hugging Face](#training-datasets-on-hugging-face)
  - [Depth dataset format](#depth-dataset-format)
  - [Zero-shot detection dataset format](#zero-shot-detection-dataset-format)
  - [Make your own depth dataset](#make-your-own-depth-dataset)
  - [Make your own zero-shot dataset](#make-your-own-zero-shot-dataset)
- [Training and fine-tuning](#training-and-fine-tuning)
  - [Fine-tune the depth adapter](#fine-tune-the-depth-adapter)
  - [Fine-tune a zero-shot adapter](#fine-tune-a-zero-shot-adapter)
- [Merge separately trained adapters](#merge-separately-trained-adapters)
- [Metrics](#metrics)
- [Documentation map](#documentation-map)
- [Credits and license](#credits-and-license)

## Capabilities

| Capability | You provide | You get | Task / API | Status |
|---|---|---|---|---|
| Detection | Image | Boxes, scores, class IDs | `det` | Stable |
| Instance segmentation | Image | Boxes, scores, class IDs, boolean masks | `seg` | Stable |
| Relative depth | Image | Inverse-depth map at the original image size | `depth` | Experimental |
| Zero-shot open-vocabulary detection and segmentation | Class names only | Boxes and masks for arbitrary class text | Zero-shot text-bank path | Experimental |
| Prompted / few-shot detection and segmentation | Boxed support examples, optionally with text | Boxes and masks for the prompted classes | `prompt_det`, `prompt_seg` with support | Experimental |

Zero-shot and prompted/few-shot share the prompt-head runtime, but they are different workflows: **zero-shot uses class names only; few-shot uses example boxes.** In the implementation both run through the `prompt_det` / `prompt_seg` model tasks; zero-shot supplies a prepared class-name text bank and requires no support examples.

## Quick start

```bash
conda env create -f environment.yml       # CUDA; use environment-cpu.yml for CPU
conda activate omni-rfdetr
python -m pip install -e .
```

```python
from omni import OmniRFDETR

model = OmniRFDETR.from_pretrained("seg-nano")  # Auto device; downloads and caches weights.
prediction = model.predict("image.jpg", tasks={"det", "seg"}, threshold=0.4)

print(prediction["boxes"])    # Pixel xyxy, CPU tensor.
print(prediction["masks"])    # Optional bool masks, (N, H, W).
```

Released Omni variants: `seg-nano` and `seg-large`. Use `device="cpu" | "cuda"` and `weights=` for a local checkpoint.

For a walkthrough with visuals and outputs, open [notebooks/inference.ipynb](notebooks/inference.ipynb). For the exported ONNX graph, open [notebooks/inference-onnx.ipynb](notebooks/inference-onnx.ipynb).

## Inference

### Detection and segmentation

- Outputs are CPU tensors: `boxes` in pixel `xyxy`, `scores`, `labels` (checkpoint class IDs), and optional boolean `masks`.
- `tasks={"det"}` skips the mask head.
- The base stays frozen. Attach trained heads to one base with `omni.load_omni_model(...)`, or load a packaged bundle with `omni.load_model_bundle(...)`.

### Depth

```python
model = OmniRFDETR.from_pretrained("seg-nano", depth=True)

depth = model.predict("image.jpg", tasks={"depth"})
joint = model.predict("image.jpg", tasks={"det", "seg", "depth"})
```

Depth is **relative inverse depth** (larger = nearer), returned at the original image size without per-image normalization. It is not metric depth. Each Seg size needs its own depth adapter. See [notebooks/depth-inference.ipynb](notebooks/depth-inference.ipynb) and the [depth guide](src/omni/depth/README.md).

### Zero-shot open-vocabulary

Zero-shot detection/segmentation needs only a class list. A trained adapter scores detector queries against a text class bank; no support images or boxes are required. Use [notebooks/zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb) for the complete walkthrough of building the text bank, applying calibration, and decoding boxes and masks.

Zero-shot scores are not automatically calibrated probabilities. Use a trained checkpoint, its recorded templates and calibration, and the documented decoding settings. See the [zero-shot guide](src/omni/zero_shot/README.md) and the [ablation record](docs/zero-shot-ablation.md).

### Prompted / few-shot

```python
import torch

model = OmniRFDETR.from_pretrained("seg-nano", prompts=True)
support = model.encode_support(
    ["example.jpg"],
    [torch.tensor([[20, 30, 180, 220]])],  # Boxed support examples in pixel xyxy.
    [["widget"]],
)
prediction = model.predict(
    "query.jpg",
    tasks={"prompt_det", "prompt_seg"},
    support=support,
    prompt_threshold=0.5,
    prompt_top_k=20,
)
```

- Support uses boxed examples only; same-label examples average into one prototype. Support masks are not used.
- `space="raw"` is the training-free visual baseline. `space="siglip2"` uses a trainable text adapter that is randomly initialized until trained.
- Scores are cosine values, not probabilities, unless a trained checkpoint applies calibration. See [notebooks/few-shot-inference.ipynb](notebooks/few-shot-inference.ipynb) for the prompt-head path and calibration details.

### Notebooks

| Notebook | Walkthrough |
|---|---|
| [inference.ipynb](notebooks/inference.ipynb) | Unified PyTorch inference across detection, segmentation, depth, and prompts |
| [inference-onnx.ipynb](notebooks/inference-onnx.ipynb) | ONNX Runtime equivalent using a packaged `omni_rfdetr.onnx` bundle |
| [depth-inference.ipynb](notebooks/depth-inference.ipynb) | Depth-only inference and relative inverse-depth visualization |
| [joint-detection-depth.ipynb](notebooks/joint-detection-depth.ipynb) | Joint detection, segmentation, and adapted depth gallery |
| [zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb) | Zero-shot open-vocabulary detection and segmentation with a text bank |
| [zero-shot-comparison.ipynb](notebooks/zero-shot-comparison.ipynb) | Pretrained COCO head vs adapted zero-shot prompt head |
| [few-shot-inference.ipynb](notebooks/few-shot-inference.ipynb) | Prompted few-shot detection and segmentation from boxed support examples |
| [inference-benchmark.ipynb](notebooks/inference-benchmark.ipynb) | Export, latency, and throughput benchmarks across variants and runtimes |

## Packaged models and ONNX

`omni model merge` builds one portable folder:

```text
omni-seg-large-all/
├── README.md                       # model card, metrics, provenance, snippets
├── model.json                      # manifest with hashes and ONNX I/O
├── pytorch_models/
│   ├── omni_rfdetr.pt              # self-contained full model: base + all heads
│   ├── base.pt                     # optional explicit base
│   ├── depth_head.pt               # depth adapter
│   └── prompt_head.pt              # zero-shot / prompted head
├── onnx/omni_rfdetr.onnx           # combined fp32 ONNX graph
├── examples/                       # python_inference.py, onnx_inference.py
└── provenance/                     # recipes, datasets, evaluations
```

The combined `pytorch_models/omni_rfdetr.pt` loads without downloading or carrying a separate base file. `onnx/omni_rfdetr.onnx` is the primary combined graph; ONNX stays fp32, while PyTorch/TorchScript also support bf16.

```bash
omni model merge --out releases/omni-seg-large-all \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20/checkpoints/best_model/best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --prompt-eval runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20-zsd \
  --dataset-link depth=https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images

omni model upload releases/omni-seg-large-all --repo-id <owner>/<name> --dry-run
```

Use without `--dry-run` only when you are ready to upload. See the [model bundle guide](src/omni/models/README.md) and [ONNX inference notebook](notebooks/inference-onnx.ipynb) for inputs, outputs, and loading a bundle.

## Datasets

Omni reads immutable, checksum-verified datasets under a data root:

```text
$OMNI_DATA_HOME/
├── raw/            # verified upstream bytes
├── selections/     # deterministic image subsets
├── labels/         # teacher labels
├── datasets/       # published training and evaluation datasets
└── runs/           # training and evaluation outputs
```

```bash
export OMNI_DATA_HOME="$PWD/omni-data"
```

### Training datasets on Hugging Face

#### Depth: hinsonan/omni-rfdetr-depth-images

The retained depth adapters were trained from the **[hinsonan/omni-rfdetr-depth-images](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images)** image corpus.

| | |
|---|---|
| Images | **216,270** RGB files, **45.83 GiB** |
| Packaging | **23** tar shards with SHA-256 verification |
| Sources | COCO 2017, Open Images v7, Trans10K v2 |
| Labels | **None shipped**: images only; no teacher cache or preset split |
| Training run | **205,455 train / 10,815 validation** images; DA3 pseudo-labels generated during training |

```bash
hf download hinsonan/omni-rfdetr-depth-images \
  --repo-type dataset --local-dir omni-rfdetr-depth-images

python omni-rfdetr-depth-images/extract_dataset.py --output /data/omni-depth
```

The extractor verifies each shard before writing. Images land under `/data/omni-depth/images`; the first training pass creates the deterministic holdout and fills the DA3 teacher cache, and later epochs reuse that cache. See the [dataset card](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images) and [depth data guide](src/omni/data/depth/README.md) for provenance and source terms.

#### Zero-shot detection: hinsonan/omni-lvis-v1-ovd-benchmark

The retained zero-shot adapters were trained from the **[hinsonan/omni-lvis-v1-ovd-benchmark](https://huggingface.co/datasets/hinsonan/omni-lvis-v1-ovd-benchmark)** detection dataset.

| | |
|---|---|
| Task | `detection`, fed to the zero-shot adapter |
| Splits | **97,353 train / 1,987 valid / 19,809 test** |
| Vocabulary | **866 base / 337 novel** LVIS classes |
| Pack | 6 verified tar shards, 21.60 GiB, 119,161 files |
| Evaluation scheme | `lvis-federated`, box AP on LVIS v1 val |

```bash
hf download hinsonan/omni-lvis-v1-ovd-benchmark \
  --repo-type dataset --local-dir omni-lvis-v1-ovd-benchmark

python omni-lvis-v1-ovd-benchmark/extract_dataset.py \
  --output /data/omni-lvis-v1-ovd-benchmark
```

The extracted directory is the `--dataset` argument for training and evaluation. See the [dataset card](https://huggingface.co/datasets/hinsonan/omni-lvis-v1-ovd-benchmark) for provenance and the [detection data guide](src/omni/data/detection/README.md) for the LVIS construction rules.

### Depth dataset format

```text
datasets/depth/<name>/
├── dataset.json                 # schema 1, kind "omni-depth-dataset"
├── _omni_assets.json            # asset receipts and hashes
├── taxonomy.json                # source and class metadata
├── report.json                  # build report
├── train/
│   ├── depth.jsonl              # one row per sample
│   ├── <sha256>.<ext>           # RGB images
│   └── depth/<sample>.npz       # dense relative-depth targets
├── valid/
│   ├── depth.jsonl
│   ├── <sha256>.<ext>
│   └── depth/<sample>.npz
└── test/                        # optional, never used for selection
```

Each `depth.jsonl` row records `sample_id`, dataset-relative `image` and `depth` asset receipts (`path`, `sha256`), source dimensions, label and teacher grids, valid fraction, and source identity. Each uncompressed `.npz` label stores:

| Array | Type | Meaning |
|---|---|---|
| `inverse_depth` | `float32` / `float16` | Relative inverse depth; **larger = nearer**; `0` where invalid |
| `valid_mask` | `bool` | Valid label pixels |
| `sky_mask` | optional `bool` | Optional sky supervision mask |
| `original_wh`, `teacher_hw` | metadata | Original and teacher-grid sizes |

Labels are relative inverse depth on the square label grid, mapped from the whole image with no crop. They are not metric depth and are not per-image min/max normalized. Published collections are created by `omni data prepare depth`, which can generate labels with the pinned DA3 teacher (`--auto-label`) or reuse a matching label set (`--label-set NAME`). An image-directory run needs no dataset folder: `omni train depth --images DIR --cache CACHE` creates a deterministic holdout and fills the teacher cache on first use.

### Zero-shot detection dataset format

```text
datasets/detection/<name>/
├── dataset.json                 # schema 2, kind "omni-detection-dataset"
├── classes.json                 # base[], novel[], synonyms{}, category_ids{}
├── train.jsonl                  # base-class training rows only
├── valid.jsonl                  # base-class validation rows only
├── test.jsonl                   # optional novel / generalized test rows
├── support.jsonl                # optional few-shot support partition
├── query.jsonl                  # optional few-shot query partition
├── annotations/                 # optional LVIS evaluation annotation JSON
└── train/ valid/ test/          # <sha256>.<ext> images and COCO annotations
```

Each `*.jsonl` line contains `sample_id`, `partition`, `source`, `image` (`path`, `sha256`, `width`, `height`), and `targets.detection.boxes[]` with `class`, `class_id`, `bbox`, and `iscrowd`. Boxes are **native-pixel `[x, y, width, height]`** with positive size and coordinates inside the image.

- `train` and `valid` contain **base classes only**; novel-class boxes are stripped from those rows.
- `classes.json` defines the base/novel split, class-ID mapping, and optional `source_category_ids`.
- `test` holds novel or generalized evaluation rows depending on the prepared protocol.
- Published assets are relative symlinks by default; `--storage copy` makes a portable copy.

**Negatives are required supervision.** An image row can optionally carry `federated.negative_category_ids` (source IDs of base classes verified absent from that image) and `federated.not_exhaustive_category_ids` (classes that may be present but were not exhaustively labeled). With federated metadata, only verified negatives are trained as background and non-exhaustive classes are ignored. Without federated metadata, every base class not boxed in an image is treated as a negative, so that is safe only when annotations are exhaustive. LVIS federated evaluation also needs the negative metadata and images with zero novel-class boxes. OV-LVIS preparation from official LVIS preserves this metadata automatically.

Build an OV-LVIS dataset with `omni data prepare lvis ...`, or a few-shot dataset with `support.jsonl` / `query.jsonl` using `omni data prepare detection --protocol fsod ...`.

### Make your own depth dataset

**Option A: use your own images (fastest).** Put RGB images in a directory. No depth labels are required; the pinned DA3 teacher generates labels and writes a cache. A deterministic validation holdout is created beside the cache (default 5%, configurable with `--holdout-fraction` or `--holdout`).

```bash
python -m pip install -e '.[data,pseudo,train]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'

# Optional for large corpora: warm the teacher cache before training.
omni data cache fill --images /data/my-images --cache /data/my-images.cache \
  --batch-size 16 --device cuda

omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --output runs/depth/my-images --dry-run
```

Remove `--dry-run` to train. Use `--rescan` after adding images to an existing directory.

**Option B: build an immutable depth collection from supported sources.** Fetch or select COCO/Open Images images, then publish a checksum-verified collection with DA3 labels:

```bash
omni data fetch coco --split train --role train --max-images 5000 \
  --name my-depth-train --accept-terms
omni data fetch coco --split train --role dev --max-images 500 \
  --name my-depth-valid --exclude-selection coco/my-depth-train --accept-terms

omni data prepare depth --name my-depth --auto-label \
  --train-selection coco/my-depth-train --val-selection coco/my-depth-valid --dry-run
```

Remove `--dry-run` to publish under `$OMNI_DATA_HOME/datasets/depth/my-depth`. Train/valid images must be disjoint, and benchmark selections can never be used for training or checkpoint selection. See [src/omni/data/depth/README.md](src/omni/data/depth/README.md) for extra selections, held-out benchmark pinning, multi-GPU labeling, and publishing.

<details>
<summary><strong>Show sample depth files and collection layout</strong></summary>

An image-directory run starts with only RGB images:

```text
/data/my-images/
├── frame_0001.jpg
├── frame_0002.jpg
└── ...

/data/my-images.cache/       # created by the first run or `omni data cache fill`
├── splits/
│   ├── train.txt            # deterministic training list
│   ├── val.txt              # deterministic holdout list
│   └── manifest.json
└── ...                      # DA3 inverse-depth entries keyed by image
```

An immutable collection built with `omni data prepare depth` looks like this:

```text
$OMNI_DATA_HOME/datasets/depth/my-depth/
├── dataset.json
├── _omni_assets.json
├── taxonomy.json
├── report.json
├── DATACARD.md
├── train/
│   ├── depth.jsonl
│   ├── _annotations.coco.json
│   ├── 221df...png
│   └── depth/
│       └── 221df...npz
└── valid/
    ├── depth.jsonl
    ├── _annotations.coco.json
    ├── 3c01a...png
    └── depth/
        └── 3c01a...npz
```

An abridged `train/depth.jsonl` row (real rows carry full SHA-256 receipts):

```json
{
  "sample_id": "coco2017:train2017/000000000001.jpg",
  "partition": "train",
  "image": {
    "path": "train/221df...jpg",
    "sha256": "b5d4045c3f466fa91fe2cc6abe79232a1a57cdf104f7a26e716e0a1e2789df78",
    "width": 640,
    "height": 480,
    "bytes": 91234
  },
  "targets": {
    "depth": {
      "kind": "relative_inverse_depth",
      "supervision": "pseudo",
      "label_hw": [384, 384],
      "teacher_hw": [504, 504],
      "valid_fraction": 0.94,
      "asset": {
        "path": "train/depth/221df...npz",
        "sha256": "f4b7c8266e0f91e9e9f8a4b5c0c0d6e2a3b4c5d6e7f8091a2b3c4d5e6f708192",
        "role": "pseudo_inverse_depth"
      }
    }
  }
}
```

The matching label file is loaded with `allow_pickle=False`:

```python
import numpy as np

with np.load("train/depth/221df...npz", allow_pickle=False) as label:
    inverse_depth = label["inverse_depth"]  # float32/float16, larger = nearer, 0 invalid
    valid_mask = label["valid_mask"]        # bool
    print(label.files)                      # includes original_wh and teacher_hw
```

`depth.jsonl` is the index that training reads; the `.npz` files hold the actual targets. Use `omni data prepare depth` to create these files rather than writing hashes by hand.

</details>

### Make your own zero-shot dataset

**Option A: build from LVIS v1.** Fetch official LVIS selections and publish an OV-LVIS split. Rare classes (337 novel classes) are removed from `train` and `valid` boxes and kept for `test`; base classes (866) drive training and validation.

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

Remove `--dry-run` to publish, then pass `--dataset my-zsd` to `omni train detect`. The builder preserves LVIS `negative_category_ids` and `not_exhaustive_category_ids` on each row, keeps images with zero rare-class boxes as explicit negatives, and writes the filtered evaluation annotations.

**Option B: bring an existing detection corpus.** Publish it in the detection format shown above: `dataset.json` (`schema: 2`), `classes.json` with disjoint `base` and `novel` lists, base-only `train.jsonl` and `valid.jsonl`, and images under `train/` and `valid/`. Put novel-class evaluation annotations in `test.jsonl` and, for prompted/few-shot work, split novel examples into `support.jsonl` and `query.jsonl`. Include negative supervision: either add `federated.negative_category_ids` / `not_exhaustive_category_ids` for partially labeled sources, or ensure the base annotations are exhaustive so every unboxed base class is a true negative. Use an extracted dataset as a template, keep all `image.path` and `sha256` values consistent with the files on disk, and run:

```bash
omni train detect --dataset /path/to/my-detection-dataset --dry-run
```

For supported-source few-shot builds, `omni data prepare detection --protocol fsod --name my-fsod --shots 5 ...` publishes the support/query partitions automatically. See the [detection data guide](src/omni/data/detection/README.md) for leakage audits and FSOD details.

<details>
<summary><strong>Show sample zero-shot files and dataset layout</strong></summary>

A working zero-shot detection dataset looks like this:

```text
$OMNI_DATA_HOME/datasets/detection/my-zsd/
├── dataset.json
├── classes.json
├── train.jsonl
├── valid.jsonl
├── test.jsonl
├── train/
│   ├── _annotations.coco.json
│   ├── 4a9b...jpg
│   └── ...
├── valid/
│   ├── _annotations.coco.json
│   ├── 7c1d...jpg
│   └── ...
└── test/
    ├── _annotations.coco.json
    ├── b02e...jpg
    └── ...
```

`dataset.json` (abridged; the publisher also writes counts, sources, and file receipts):

```json
{
  "schema": 2,
  "kind": "omni-detection-dataset",
  "name": "my-zsd",
  "task": "detection",
  "protocol": "zsd",
  "class_split": "classes.json",
  "splits": {
    "train": {"index": "train.jsonl", "role": "base-train"},
    "valid": {"index": "valid.jsonl", "role": "base-valid"},
    "test": {"index": "test.jsonl", "role": "novel-test"}
  }
}
```

`classes.json` defines which classes train and which are held out as novel:

```json
{
  "base": ["person", "bicycle", "apple"],
  "novel": ["roller_skater", "waffle_iron"],
  "synonyms": {
    "roller_skater": ["roller skater"],
    "waffle_iron": ["waffle maker"]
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

An abridged row from `train.jsonl` (base classes only; hashes shortened for readability). This image has a `person` box, `bicycle` and `apple` are verified negatives, and no other class is marked non-exhaustive:

```json
{
  "sample_id": "my-source:000123",
  "partition": "train",
  "source": {"dataset": "my-source", "image_id": 123, "split": "train"},
  "federated": {
    "negative_category_ids": [2, 3],
    "not_exhaustive_category_ids": []
  },
  "image": {
    "path": "train/4a9b...jpg",
    "sha256": "b5d4045c3f466fa91fe2cc6abe79232a1a57cdf104f7a26e716e0a1e2789df78",
    "width": 1280,
    "height": 853
  },
  "targets": {
    "detection": {
      "boxes": [
        {
          "class": "person",
          "class_id": 0,
          "bbox": [120.5, 64.0, 210.0, 420.0],
          "iscrowd": false
        }
      ]
    }
  }
}
```

`bbox` is always native-pixel `[x, y, width, height]`. `class_id` is the zero-based index of the class in the combined `base` + `novel` vocabulary from `classes.json`; `source_category_ids` maps class names to source IDs, and `federated.negative_category_ids` / `not_exhaustive_category_ids` use those source IDs. Here source IDs 2 and 3 are verified absent (`bicycle`, `apple`). Put novel-class boxes only in `test.jsonl`, and use `support.jsonl` / `query.jsonl` for prompted/few-shot evaluation. Real image paths must exist under the dataset root and match their recorded SHA-256.

</details>

## Training and fine-tuning

The RF-DETR base and its fixed `det`/`seg` outputs stay frozen. Training updates only adapter heads and, where configured, depth-only encoder adapters. Checkpoints reject a base-fingerprint change, and checkpoint selection uses the training split's validation data only, never held-out benchmarks.

### Fine-tune the depth adapter

```bash
# From a published depth collection, or use --images /data/my-images --cache ...
omni train depth --root "$OMNI_DATA_HOME" --collection my-depth \
  --output "$OMNI_DATA_HOME/runs/depth/my-depth" \
  --variant seg-nano --epochs 20 --batch-size 4 --accumulation 4

omni eval depth --root "$OMNI_DATA_HOME" --collection my-depth \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/my-depth/checkpoints/best_model/best_model.pt" \
  --variant seg-nano --benchmarks nyuv2 --output "$OMNI_DATA_HOME/runs/eval/my-depth"
```

The depth adapter trains the transferred DPT decoder and its depth-only layers while the RF-DETR encoder stays frozen. Use `--dry-run` first. For the full 216k-image setup, warm the cache with `omni data cache fill` before training; see [src/omni/depth/training/README.md](src/omni/depth/training/README.md) and [FULL_RUN.md](src/omni/depth/training/FULL_RUN.md).

### Fine-tune a zero-shot adapter

```bash
# Using the format shown above, e.g. --dataset my-zsd or the extracted HF directory.
omni train detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --output "$OMNI_DATA_HOME/runs/detection/my-zsd" \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto

omni eval detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --mode zsd --output "$OMNI_DATA_HOME/runs/eval/my-zsd"
```

The trainer freezes the base and fine-tunes the zero-shot prompt head, including its text adapter, template weighting, and calibration. Run `omni train detect ... --dry-run` first. Scale epochs and batch size to your dataset; the retained 20-epoch `seg-large` 504px recipe is recorded in the [zero-shot guide](src/omni/zero_shot/README.md) and [ablation record](docs/zero-shot-ablation.md). Prompted/few-shot datasets use the same format with `support.jsonl` and `query.jsonl`.

## Merge separately trained adapters

Depth and zero-shot heads are independent sibling adapters on the same frozen RF-DETR base, so you can train them separately on different datasets, schedules and resolutions with the commands above. Neither run modifies the base or the other head, and each produces its own small checkpoint under `checkpoints/best_model/best_model.pt`. Merging requires only that both checkpoints belong to the same Seg variant and frozen base; `omni model merge` checks that compatibility and fails on a base mismatch.

Combine the two checkpoints (plus optional evaluation directories and dataset links) into one portable bundle:

```bash
omni model merge --out releases/omni-seg-large-all \
  --variant seg-large \
  --depth-checkpoint "$OMNI_DATA_HOME/runs/depth/my-depth/checkpoints/best_model/best_model.pt" \
  --prompt-checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --depth-eval "$OMNI_DATA_HOME/runs/eval/my-depth" \
  --prompt-eval "$OMNI_DATA_HOME/runs/eval/my-zsd" \
  --dataset-link depth=https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images
```

The merged folder contains the precombined PyTorch model (base + both heads), the individual adapter checkpoints, a combined fp32 ONNX graph, runnable Python/ONNX examples, hashes in `model.json`, and a model card with training and evaluation provenance:

```text
releases/omni-seg-large-all/
├── README.md                       # model card: capabilities, metrics, datasets, snippets
├── model.json                      # manifest: variant, links, checkpoints, ONNX I/O, file hashes
├── pytorch_models/
│   ├── omni_rfdetr.pt              # self-contained full model: base + depth head + prompt head
│   ├── depth_head.pt               # trained depth adapter checkpoint
│   ├── prompt_head.pt              # trained zero-shot / prompted head checkpoint
│   └── base.pt                     # explicit frozen base (only with --include-base)
├── onnx/
│   ├── omni_rfdetr.onnx            # combined fp32 dynamic-batch graph
│   └── export_manifest.json        # ONNX inputs, outputs, hashes and metadata
├── examples/
│   ├── python_inference.py
│   └── onnx_inference.py
└── provenance/                     # training recipes/runs, dataset snapshots, evaluation protocols
```

Loading the bundle verifies every file hash, then attaches both heads to the shared frozen base:

```python
from omni import load_model_bundle

loaded = load_model_bundle("releases/omni-seg-large-all", device="cuda")
model = loaded.model
prediction = model.predict("image.jpg", tasks={"det", "seg", "depth"})
```

The zero-shot prompt head is attached to the same model; call `prompt_det` / `prompt_seg` with a prepared text bank, as in [notebooks/zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb). `pytorch_models/omni_rfdetr.pt` can also be loaded alone with `load_omni_checkpoint(...)`. See [Packaged models and ONNX](#packaged-models-and-onnx) and the [model bundle guide](src/omni/models/README.md) for all flags, Python API and upload steps.

## Metrics

### LVIS zero-shot detection

Federated box AP on the held-out OV-LVIS v1 protocol. Training uses base classes only, and checkpoint selection uses training-split validation only, never held-out LVIS.

| Model | Input | Epochs | Gen AP | APr | Novel AP |
|---|---:|---:|---:|---:|---:|
| `seg-nano` (v17) | 576 | 20 | 19.20 | 13.98 | 16.77 |
| `seg-large` (v18) | 504 | 20 | 20.70 | 15.85 | 19.30 |

For context, reported external numbers (author-reported, not locally reproduced; Omni rows are single-seed runs):

| Method | Training data | Eval split | AP | APr |
|---|---|---|---:|---:|
| Omni `seg-large` (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 20.70 | 15.85 |
| YOLO-Worldv2 S / M / L | O365 + GoldG | LVIS v1 val | 17.3 / 23.5 / 26.0 | 11.3 / 17.1 / 18.6 |
| YOLOE-v8/11 S / M / L | O365 + GoldG + GQA/Flickr | LVIS minival | 27.5-35.9 | 21.4-33.2 |

What sets Omni apart is not raw open-vocabulary AP against larger standalone detectors. It keeps the RF-DETR Seg base frozen and adds zero-shot detection and segmentation through a 1.29M-parameter prompt head trained on LVIS base classes only, while preserving bit-identical fixed-class detection and segmentation. The same base and bundle also serve prompted/few-shot detection and segmentation and relative depth. See [docs/zero-shot-ablation.md](docs/zero-shot-ablation.md) for the full tables, protocol, resolution sweep, rejected ideas, and YOLO-World/YOLOE caveats.

### Depth

Held-out relative depth benchmarks. Values are AbsRel / δ1, with DA-2K pair accuracy. Depth is relative inverse depth, not metric depth, and checkpoint selection uses training-split validation only.

| Model | Input | NYUv2 | KITTI | DIODE | DA-2K Pair Acc |
|---|---:|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 0.0753 / 93.38% | 0.1019 / 87.73% | 0.2429 / 78.75% | 90.57% |
| `seg-large` + depth adapter | 504 | 0.0718 / 93.80% | 0.0966 / 88.73% | 0.2365 / 79.15% | 92.84% |
| `DA3MONO-LARGE` teacher | 504 | 0.0592 / 95.17% | 0.0877 / 89.99% | 0.2244 / 81.05% | 95.89% |

### Model size

Depth-path weights in FP32. Omni totals include the frozen RF-DETR base; the adapter column is the trained depth decoder plus encoder adapters. DA3 is a standalone depth model rather than an adapter on the RF-DETR base.

| Model | Input | Total params | Depth adapter params | Weights (FP32) |
|---|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 40.40M | 6.82M | 161.9 MB |
| `seg-large` + depth adapter | 504 | 43.03M | 6.82M | 172.5 MB |
| `DA3MONO-LARGE` teacher | 504 | 334.17M | standalone | 1,336.7 MB |

### Throughput and latency

Raw tensor-forward latency and throughput on an NVIDIA RTX 5090, PyTorch, batch sizes 1 and 16, dynamic batch, 3 warmup iterations and 15 timed iterations. Timings exclude image loading and output postprocessing. Measurements are single-run on a shared GPU and will vary with driver, batch shape and system load.

#### Prompt

Prepared-text-bank `prompt_det` path:

| Model | Input | Precision | Latency B=1 (ms) | Throughput B=1 (img/s) | Throughput B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| `seg-nano` | 576 | fp32 | 9.81 | 100.8 | 191.5 |
| `seg-nano` | 576 | bf16 | 6.38 | 155.5 | 486.6 |
| `seg-large` | 504 | fp32 | 6.26 | 157.7 | 363.2 |
| `seg-large` | 504 | bf16 | 6.92 | 144.1 | 636.8 |

#### Depth

| Model | Input | Precision | Latency B=1 (ms) | Throughput B=1 (img/s) | Throughput B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| `seg-nano` | 312 | fp32 | 3.65 | 271.1 | 539.0 |
| `seg-nano` | 312 | bf16 | 4.26 | 230.7 | 822.8 |
| `seg-large` | 504 | fp32 | 6.64 | 151.0 | 197.4 |
| `seg-large` | 504 | bf16 | 4.72 | 209.4 | 310.6 |
| `DA3MONO-LARGE` | 504 | fp32 | 28.99 | 34.5 | 38.8 |
| `DA3MONO-LARGE` | 504 | bf16 | 9.06 | 110.4 | 119.4 |

## Documentation map

| Topic | Guide |
|---|---|
| Data pipeline, formats, fetch, verify | [src/omni/data/README.md](src/omni/data/README.md) |
| Depth inference, collection layout, CLI | [src/omni/depth/README.md](src/omni/depth/README.md) |
| Depth training and evaluation | [src/omni/depth/training/README.md](src/omni/depth/training/README.md) |
| Full depth reproduction runbook | [src/omni/depth/training/FULL_RUN.md](src/omni/depth/training/FULL_RUN.md) |
| Zero-shot and few-shot detection | [src/omni/zero_shot/README.md](src/omni/zero_shot/README.md) |
| Detection data preparation and audits | [src/omni/data/detection/README.md](src/omni/data/detection/README.md) |
| Model bundles, packaging, upload | [src/omni/models/README.md](src/omni/models/README.md) |
| ONNX/TorchScript export and benchmarks | [src/omni/inference/README.md](src/omni/inference/README.md) |
| Scripts, shard packing, environment variables | [scripts/README.md](scripts/README.md) |
| Zero-shot ablation record | [docs/zero-shot-ablation.md](docs/zero-shot-ablation.md) |

## Credits and license

Omni-RF-DETR uses **[RF-DETR](https://github.com/roboflow/rf-detr)** by **[Roboflow](https://roboflow.com/)** as its frozen detection and instance-segmentation base. This repository adds adapter-based depth, open-vocabulary, and prompted heads around that frozen RF-DETR base. Omni-RF-DETR is not an official Roboflow product.

The depth teacher uses Depth Anything 3 (DA3), and prompt text encoding uses SigLIP 2. See the linked component repositories and dataset cards for their licenses and terms. This repository is licensed under the [Apache License 2.0](LICENSE).
