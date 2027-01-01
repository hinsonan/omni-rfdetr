<p align="center">
  <img src="docs/assets/omni-rfdetr-banner.svg" alt="Omni-RF-DETR: a pixel-art icy robot with twin crystal horns, a raised open hand on an icicle-covered arm, glowing depth, zero-shot and few-shot task plaques on its chest, and a heavy gauntlet" width="100%">
</p>

<h1 align="center">Omni-RF-DETR</h1>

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
<p align="center"><em>Depth adapter: per-image normalized relative inverse depth at the original image size, brighter and warmer = nearer. Experimental and not metric depth.</em></p>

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
  - [Detection and segmentation](#detection-and-segmentation)
  - [Depth](#depth)
  - [Zero-shot open-vocabulary](#zero-shot-open-vocabulary)
  - [Few-shot / prompted](#few-shot--prompted)
  - [All modes at once](#all-modes-at-once)
  - [ONNX quick start](#onnx-quick-start)
  - [Notebooks](#notebooks)
- [Packaged models and ONNX](#packaged-models-and-onnx)
- [Datasets](#datasets)
- [Training and fine-tuning](#training-and-fine-tuning)
- [Merge separately trained adapters](#merge-separately-trained-adapters)
- [Metrics](#metrics)
- [Reproduce the released models](#reproduce-the-released-models)
- [Documentation map](#documentation-map)
- [Credits and license](#credits-and-license)

## Capabilities

| Capability | You provide | You get | Task / API | Status |
|---|---|---|---|---|
| Detection | Image | Boxes, scores, class IDs | `det` | Stable |
| Instance segmentation | Image | Boxes, scores, class IDs, boolean masks | `seg` | Stable |
| Relative depth | Image | Per-image normalized inverse-depth map in `[0, 1]` at the original image size | `depth` | Experimental |
| Zero-shot open-vocabulary detection and segmentation | Class names only | Boxes and masks for arbitrary class text | Zero-shot text-bank path | Experimental |
| Prompted / few-shot detection and segmentation | Boxed support examples, optionally with text | Boxes and masks for the prompted classes | `prompt_det`, `prompt_seg` with support | Experimental |

Zero-shot and prompted/few-shot share the prompt-head runtime, but they are different workflows: **zero-shot uses class names only; few-shot uses example boxes.** In the implementation both run through the `prompt_det` / `prompt_seg` model tasks; zero-shot supplies a prepared class-name text bank and requires no support examples.

## Quick start

```bash
conda env create -f environment.yml       # CUDA; use environment-cpu.yml for CPU
conda activate omni-rfdetr
python -m pip install -e .
```

Load a packaged bundle once (released variants: `seg-nano` and `seg-large`):

```python
from omni import load_model_bundle

model = load_model_bundle("runs/model-bundles/omni-seg-nano-all").model
```

### Detection and segmentation

```python
out = model.predict("image.jpg", tasks={"det", "seg"}, threshold=0.4)
# Keys: boxes (pixel xyxy), scores, labels, masks (bool N,H,W)
```

Use `tasks={"det"}` to skip the mask head. Base weights stay frozen.

### Depth

```python
out = model.predict("image.jpg", tasks={"depth"})
# Keys: depth (H,W per-image relative inverse depth in [0, 1]; larger = nearer, not meters)
```

Depth is normalized per image to `[0, 1]`, preserving relative ordering. Apply your own
post-processing or display normalization (for example percentile clipping, quantile equalization,
or log scaling) when visualizing.

### Zero-shot open-vocabulary

```python
from omni.models.prompts import prepare_text_support
from omni.zero_shot.core.text import DEFAULT_TEMPLATES, build_text_bank

bank = build_text_bank(["dinghy", "roller skate", "bus"], templates=DEFAULT_TEMPLATES)
support = prepare_text_support(bank.support(model), model.prompt_head)

out = model.predict(
    "image.jpg",
    tasks={"prompt_det", "prompt_seg"},
    support=support,
    prompt_threshold=0.5,
)
# Keys: prompt_boxes, prompt_scores, prompt_labels, prompt_query_ids, prompt_masks
```

Zero-shot uses class names only; no support images or boxes required. Scores are calibrated probabilities when loaded from a trained bundle. See the [zero-shot guide](src/omni/zero_shot/README.md) and [ablation record](docs/zero-shot-ablation.md).

### Few-shot / prompted

```python
support = model.encode_support(
    ["example.jpg"],
    [[[20, 30, 180, 220]]],  # Boxed examples in pixel xyxy.
    [["widget"]],
)

out = model.predict(
    "query.jpg",
    tasks={"prompt_det", "prompt_seg"},
    support=support,
    prompt_threshold=0.2,
)
```

Same-label boxes average into one prototype. Default `space="raw"` (384-d) is the training-free visual baseline; its `prompt_scores` are cosine values and `prompt_threshold` must be in `[-1, 1]`. Pass `space="siglip2"` (768-d) to use the trained adapter and match the ONNX graph's prototype width; with a trained bundle's prompt calibration, `prompt_scores` are probabilities and `prompt_threshold` is in `[0, 1]`.

### All modes at once

```python
out = model.predict(
    "image.jpg",
    tasks={"det", "seg", "depth", "prompt_det", "prompt_seg"},
    support=support,  # Zero-shot text bank or few-shot visual support.
    threshold=0.4,
    prompt_threshold=0.5,  # [0, 1] probability for calibrated siglip2; [-1, 1] cosine for raw.
)
# Returns boxes, scores, labels, masks, depth (per-image normalized to [0, 1]), and prompt_* in one call.
# Apply your own post-processing or display normalization to depth when visualizing.
```

### ONNX quick start

Install the export extra (`python -m pip install -e '.[export]'`). `onnx/omni_rfdetr.onnx` is one dynamic-batch fp32 graph exposing all outputs (`boxes`, `logits`, `masks`, `depth`, `prompt_boxes`, `prompt_scores`, `prompt_masks`) from two inputs: `images [B, 3, R, R]` at the bundle's input resolution (`312` for nano, `504` for large) and `prototypes [C, 768]` (or `[C, 384]` raw visual prototypes). Closed-set detection, segmentation and depth run at `R`; prompt paths resize the image inside the graph to their prompt resolution (`576` for nano).

```python
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

bundle = "runs/model-bundles/omni-seg-nano-all"
meta = json.load(open(f"{bundle}/model.json"))["model"]
R = int(meta["resolution"])  # 312 for nano, 504 for large
sess = ort.InferenceSession(
    f"{bundle}/onnx/omni_rfdetr.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
names = [o.name for o in sess.get_outputs()]

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
img = Image.open("image.jpg").convert("RGB").resize((R, R), Image.BILINEAR)
x = ((np.asarray(img, dtype=np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
dummy = np.zeros((1, 768), dtype=np.float32)
```

Detection and segmentation (`boxes`, `logits`, `masks`):

```python
out = dict(zip(names, sess.run(None, {"images": x, "prototypes": dummy})))
boxes, logits, masks = out["boxes"], out["logits"], out["masks"]
# Shapes: (1, 100, 4), (1, 100, 91), (1, 100, 78, 78) for nano at 312
```

Depth (`depth`, relative inverse depth):

```python
out = dict(zip(names, sess.run(None, {"images": x, "prototypes": dummy})))
depth = out["depth"]  # (1, 312, 312) for nano; per-image normalized to [0, 1], larger = nearer
# Apply your own post-processing or display normalization (percentile, quantile, log, colormap) as needed.
```

Zero-shot open-vocabulary (class names only):

```python
from omni import load_model_bundle
from omni.models.prompts import prepare_text_support
from omni.zero_shot.core.text import DEFAULT_TEMPLATES, build_text_bank

model = load_model_bundle(bundle, device="cpu").model
bank = build_text_bank(["dinghy", "roller skate", "bus"], templates=DEFAULT_TEMPLATES)
zsd_proto = prepare_text_support(bank.support(model), model.prompt_head).embeddings.numpy().astype(np.float32)

out = dict(zip(names, sess.run(None, {"images": x, "prototypes": zsd_proto})))
prompt_boxes, prompt_scores = out["prompt_boxes"], out["prompt_scores"]
prompt_masks = out["prompt_masks"]  # prompt branch at 576: (1, 100, 144, 144) for nano
# Shapes: (1, 100, 4), (1, 100, 3), (1, 100, 144, 144)
```

Few-shot / prompted (boxed examples in `space="siglip2"` so width is `768`):

```python
fs_proto = model.encode_support(
    ["example.jpg"], [[[20, 30, 180, 220]]], [["widget"]], space="siglip2"
).embeddings.detach().cpu().numpy().astype(np.float32)

out = dict(zip(names, sess.run(None, {"images": x, "prototypes": fs_proto})))
prompt_boxes, prompt_scores = out["prompt_boxes"], out["prompt_scores"]
prompt_masks = out["prompt_masks"]
# Shapes: (1, 100, 4), (1, 100, 1), (1, 100, 144, 144)
```

All modes at once:

```python
out = dict(zip(names, sess.run(None, {"images": x, "prototypes": zsd_proto})))
# Keys: boxes, logits, masks, depth, prompt_boxes, prompt_scores, prompt_masks
```

`sess.run` executes the combined graph in one pass: closed-set masks are `masks`, prompt masks are `prompt_masks`, and prompt paths resize internally. Pass `zsd_proto` or `fs_proto` to score your chosen classes and read the outputs you need. Depth outputs in every backend are per-image relative inverse depth normalized to `[0, 1]`; apply your own post-processing or display normalization (percentile, quantile, log, colormap) when visualizing.

### Notebooks

| Notebook | Walkthrough |
|---|---|
| [inference.ipynb](notebooks/inference.ipynb) | Unified PyTorch inference across detection, segmentation, depth, and prompts |
| [inference-onnx.ipynb](notebooks/inference-onnx.ipynb) | ONNX Runtime equivalent using a packaged `omni_rfdetr.onnx` bundle |
| [depth-inference.ipynb](notebooks/depth-inference.ipynb) | Depth-only inference and relative inverse-depth visualization |
| [detection-segmentation-depth.ipynb](notebooks/detection-segmentation-depth.ipynb) | Joint detection, segmentation, and adapted depth gallery |
| [zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb) | Zero-shot open-vocabulary detection and segmentation with a text bank |
| [zero-shot-comparison.ipynb](notebooks/zero-shot-comparison.ipynb) | Pretrained COCO head vs adapted zero-shot prompt head |
| [few-shot-inference.ipynb](notebooks/few-shot-inference.ipynb) | Prompted few-shot detection and segmentation from boxed support examples |
| [inference-benchmark.ipynb](notebooks/inference-benchmark.ipynb) | Export, latency, and throughput benchmarks across variants and runtimes |

## Packaged models and ONNX

`omni model merge` builds one portable folder:

```text
omni-seg-nano-all/
├── README.md                       # model card, metrics, provenance, snippets
├── model.json                      # manifest with hashes and ONNX I/O
├── pytorch_models/
│   ├── omni_rfdetr.pt              # self-contained full model: base + all heads
│   ├── base.pt                     # optional explicit base
│   ├── depth_head.pt               # depth adapter
│   └── prompt_head.pt              # zero-shot / prompted head
├── onnx/omni_rfdetr.onnx           # combined fp32 ONNX graph
├── assets/                         # model-card banner SVG/PNG
├── examples/                       # python_inference.py, onnx_inference.py
└── provenance/                     # recipes, datasets, evaluations
```

The combined `pytorch_models/omni_rfdetr.pt` loads without downloading or carrying a separate base file. `onnx/omni_rfdetr.onnx` is the primary combined graph; ONNX stays fp32, while PyTorch/TorchScript also support bf16.

```bash
omni model merge --out releases/omni-seg-nano-all \
  --depth-checkpoint checkpoints/depth-nano/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-seg-nano-prompt-head-e20/checkpoints/best_model/best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-nano.pt --include-base \
  --prompt-eval runs/eval/lvis-v1-ovd-seg-nano-prompt-head-e20-zsd \
  --dataset-link depth=https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images

omni model upload releases/omni-seg-nano-all --repo-id <owner>/<name> --dry-run
```

Use without `--dry-run` only when you are ready to upload. See the [model bundle guide](src/omni/models/README.md) and [ONNX inference notebook](notebooks/inference-onnx.ipynb) for inputs, outputs, and loading a bundle.

## Datasets

Published training datasets on Hugging Face:

| Task | Dataset | Size | Labels |
|---|---|---|---|
| Depth | [hinsonan/omni-rfdetr-depth-images](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images) | 216,270 images (45.83 GiB, 23 shards) | Images only; DA3 pseudo-labels generated on first use |
| Zero-shot detection | [hinsonan/omni-lvis-v1-ovd-benchmark](https://huggingface.co/datasets/hinsonan/omni-lvis-v1-ovd-benchmark) | 97,353 train / 1,987 valid / 19,809 test (21.60 GiB, 6 shards) | OV-LVIS v1 (866 base / 337 rare novel) |

```bash
hf download hinsonan/omni-rfdetr-depth-images --repo-type dataset --local-dir omni-rfdetr-depth-images
python omni-rfdetr-depth-images/extract_dataset.py --output /data/omni-depth

hf download hinsonan/omni-lvis-v1-ovd-benchmark --repo-type dataset --local-dir omni-lvis-v1-ovd-benchmark
python omni-lvis-v1-ovd-benchmark/extract_dataset.py --output /data/omni-lvis-v1-ovd-benchmark
```

| To make your own | Use |
|---|---|
| Depth from a folder of photos | `omni train depth --images DIR` (+ optional `omni data cache fill`) |
| Reproducible depth collection | `omni data prepare depth --auto-label` |
| Zero-shot from LVIS v1 | `omni data prepare lvis` |
| Few-shot from COCO + Open Images | `omni data prepare detection --protocol fsod` |
| Custom zero-shot boxes | `omni-detection-dataset` folder format (`dataset.json`, `classes.json`, `*.jsonl`) |

Full schemas, sample JSON files, custom FSOD/ZSD instructions, disk estimates, and verification checklist: **[docs/datasets.md](docs/datasets.md)**.

## Training and fine-tuning

The RF-DETR base always stays frozen; training updates only adapter heads and selects checkpoints on the training data's validation split (never held-out benchmarks).

```bash
# Depth adapter from an image folder (DA3 generates labels into the cache)
omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --batch-size 4 --accumulation 4 \
  --output runs/depth/my-images

# Zero-shot / few-shot adapter from a detection dataset
omni train detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto \
  --output "$OMNI_DATA_HOME/runs/detection/my-zsd"
```

Add `--dry-run` first to validate inputs without training. Starting recipes, GPU/VRAM notes, evaluation commands, resume rules, and what to watch during training: **[docs/training.md](docs/training.md)**.

## Merge separately trained adapters

Combine depth and zero-shot heads trained on the same frozen RF-DETR Seg base (or merge just one adapter) into one portable bundle:

```bash
omni model merge --out releases/omni-seg-nano-all \
  --variant seg-nano \
  --depth-checkpoint "$OMNI_DATA_HOME/runs/depth/my-depth/checkpoints/best_model/best_model.pt" \
  --prompt-checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --base-weights ~/.roboflow/models/rf-detr-seg-nano.pt --include-base
```

`load_model_bundle("releases/omni-seg-nano-all")` verifies every SHA-256 hash and loads the precombined model (PyTorch + fp32 ONNX). See **[docs/training.md](docs/training.md#5-merge-adapters-into-a-portable-bundle)** and [src/omni/models/README.md](src/omni/models/README.md).

## Metrics

### LVIS zero-shot detection

Federated box AP on the held-out OV-LVIS v1 protocol. Training uses base classes only, and checkpoint selection uses training-split validation only, never held-out LVIS.

| Model | Input | Epochs | Gen AP | APr | Novel AP |
|---|---:|---:|---:|---:|---:|
| `seg-nano` | 576 | 20 | 19.20 | 13.98 | 16.77 |
| `seg-large` | 504 | 20 | 20.70 | 15.85 | 19.30 |

For context, locally reproduced on the same OV-LVIS test split (19,809 images, 1,203 classes) with the same LVIS federated box evaluator (`max_dets=300`) through `scripts/benchmark_yolo_lvis.py`:

| Method | Training data | Eval split | AP | APr |
|---|---|---|---:|---:|
| Omni `seg-nano` (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 19.20 | 13.98 |
| Omni `seg-large` (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 20.70 | 15.85 |
| YOLO-Worldv2 S / M / L | O365 + GoldG | LVIS v1 val | 17.38 / 23.44 / 26.00 | 11.31 / 17.08 / 18.59 |
| YOLOE-v8 S / M / L | O365 + GoldG + GQA/Flickr | LVIS v1 val | 20.39 / 24.09 / 27.29 | 16.88 / 18.92 / 24.64 |
| YOLOE-11 S / M / L | O365 + GoldG + GQA/Flickr | LVIS v1 val | 20.22 / 24.41 / 26.26 | 17.29 / 19.16 / 21.27 |

All YOLO rows are local Ultralytics 8.4.268 runs at native 640 px (weights, prompts, NMS settings and per-model artifacts are documented in `docs/zero-shot-ablation.md`).

On these local OV-LVIS numbers, `seg-nano` beats only **YOLO-Worldv2-S** (19.20 vs 17.38 AP) and trails YOLO-Worldv2-M/L and all YOLOE variants; `seg-large` beats **YOLO-Worldv2-S** and edges **YOLOE-v8-S** and **YOLOE-11-S** (20.70 vs 20.39 and 20.22 AP), while trailing YOLO-Worldv2-M/L (23.44/26.00) and YOLOE-v8/11-M/L (24.09–27.29). The comparison is not a like-for-like training budget: Omni trains only a **1.29M-parameter prompt head on LVIS base classes** with the RF-DETR backbone frozen, whereas YOLO-Worldv2 trains the full detector end-to-end on **Objects365 v1 + GoldG** and YOLOE trains end-to-end on **Objects365 v1 + GoldG + GQA/Flickr**.

What sets Omni apart is not raw open-vocabulary AP against larger standalone detectors:
- **Frozen shared backbone:** Keeps the RF-DETR Seg base frozen and preserves bit-identical fixed-class detection and segmentation.
- **Tiny adapter:** Adds zero-shot detection and segmentation through a 1.29M-parameter prompt head trained on LVIS base classes only.
- **One bundle, multiple modes:** The same base and bundle also serve prompted/few-shot detection and segmentation and relative depth.

See [docs/zero-shot-ablation.md](docs/zero-shot-ablation.md) for the full tables, protocol, resolution sweep, rejected ideas, and local YOLO-World/YOLOE benchmark details.

### Depth

Held-out relative depth benchmarks. Values are AbsRel / δ1, with DA-2K pair accuracy. Depth is relative inverse depth (returned per-image normalized to `[0, 1]` at inference), not metric depth, and checkpoint selection uses training-split validation only.

| Model | Input | NYUv2 | KITTI | DIODE | DA-2K Pair Acc |
|---|---:|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 0.0753 / 93.38% | 0.1019 / 87.73% | 0.2429 / 78.75% | 90.57% |
| `seg-large` + depth adapter | 504 | 0.0718 / 93.80% | 0.0966 / 88.73% | 0.2365 / 79.15% | 92.84% |
| `DA3MONO-LARGE` teacher | 504 | 0.0592 / 95.17% | 0.0877 / 89.99% | 0.2244 / 81.05% | 95.89% |

What sets Omni apart for depth is efficiency on a shared backbone:
- **No second large model:** Attaches a 6.82M-parameter depth adapter to the same frozen RF-DETR Seg base already serving detection, segmentation, and zero-shot/few-shot prompting, instead of running a separate 334.17M-parameter depth model alongside your detector.
- **Lower VRAM footprint:** Shrinks the depth-path weights to 161.9 MB (`seg-nano`) or 172.5 MB (`seg-large`) in FP32 compared to 1,336.7 MB for `DA3MONO-LARGE` (~7.7x to 8.3x smaller), with one shared backbone across all tasks.
- **Faster inference:** At the same 504px resolution on an RTX 5090, `seg-large` is ~1.9x faster at B=1 and ~2.6x higher throughput at B=16 in bf16 (~4.4x and ~5.1x in fp32).
- **Strong accuracy retention:** Stays within 1.3 to 1.9 δ1 points of the teacher on NYUv2, KITTI, and DIODE (93.80% / 88.73% / 79.15%) and reaches 92.84% pair accuracy on DA-2K.

### Model size

Depth-path weights in FP32. Omni totals include the frozen RF-DETR base; the adapter column is the trained depth decoder plus encoder adapters. DA3 is a standalone depth model rather than an adapter on the RF-DETR base.

| Model | Input | Total params | Depth adapter params | Weights (FP32) |
|---|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 40.40M | 6.82M | 161.9 MB |
| `seg-large` + depth adapter | 504 | 43.03M | 6.82M | 172.5 MB |
| `DA3MONO-LARGE` teacher | 504 | 334.17M | standalone | 1,336.7 MB |

### Throughput and latency

Raw tensor-forward latency and throughput, PyTorch, batch sizes 1 and 16, dynamic batch, 3 warmup iterations and 15 timed iterations. Timings exclude image loading and output postprocessing. Measurements are single-run on a shared GPU and will vary with driver, batch shape and system load.

- **Benchmark machine:** NVIDIA GeForce RTX 5090 (32 GB VRAM, driver `620.70.06`), Intel Core Ultra 9 285K (24 cores), 62 GiB RAM, CUDA `13.2`, PyTorch `2.14.1+cu132`.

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

## Reproduce the released models

The commands below match the exact training and evaluation flags recorded in the released `omni-seg-nano-all` and `omni-seg-large-all` bundles.

### Hardware recommendations

| Workload | Minimum GPU | Recommended GPU | System RAM | Free disk |
|---|---|---|---|---|
| Inference (PyTorch or ONNX) | CPU or 4 GB GPU | 8+ GB GPU | 8 GB | 2 GB |
| Depth training (`seg-nano`, 312px) | 16 GB VRAM (bf16) | 24+ GB VRAM | 32 GB | 150+ GB |
| Depth training (`seg-large`, 504px) | 24 GB VRAM (bf16 + checkpointing) | 32+ GB VRAM (e.g. RTX 5090) | 32 GB | 150+ GB |
| Zero-shot training (`batch-size 64`) | 24 GB VRAM (lower batch if smaller) | 32+ GB VRAM (e.g. RTX 5090) | 32 GB | 60+ GB |

Lower `--batch-size` and raise `--accumulation` proportionally if you hit VRAM limits (for example `--batch-size 4 --accumulation 4` for depth or `--batch-size 16 --accumulation 4` for zero-shot).

### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate omni-rfdetr
python -m pip install -e '.[data,pseudo,train,export]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

### 2. Download and prepare the data

```bash
# Depth corpus (216,270 images, 45.83 GiB, images only)
hf download hinsonan/omni-rfdetr-depth-images \
  --repo-type dataset --local-dir omni-rfdetr-depth-images
python omni-rfdetr-depth-images/extract_dataset.py --output /data/omni-depth

# Warm the DA3 teacher cache once (shared by nano and large depth runs)
omni data cache fill \
  --images /data/omni-depth/images \
  --cache /data/omni-depth/images.cache \
  --batch-size 16 --device cuda

# Zero-shot detection dataset (OV-LVIS v1, 21.60 GiB)
hf download hinsonan/omni-lvis-v1-ovd-benchmark \
  --repo-type dataset --local-dir omni-lvis-v1-ovd-benchmark
python omni-lvis-v1-ovd-benchmark/extract_dataset.py \
  --output data/datasets/detection/lvis-v1-ovd-benchmark
```

### 3. Train `seg-nano`

```bash
# Depth adapter (312px; released checkpoint selected epoch 27 of 30)
omni train depth \
  --images /data/omni-depth/images --cache /data/omni-depth/images.cache --split /data/omni-depth/images.cache/splits \
  --variant seg-nano --base-weights rf-detr-seg-nano.pt \
  --config src/omni/depth/training/configs/da-adapt-v3.yaml \
  --epochs 30 --device cuda:0 --precision bf16 --workers 2 \
  --selection-metric val_abs_rel_macro \
  --depth-adapters --depth-attention 1 --depth-rgb-refiner --depth-rgb-pyramid 4 \
  --depth-cross-stage --depth-film --depth-attention-rope \
  --depth-encoder-adapters --depth-encoder-lora-rank 16 --depth-encoder-adapter-rank 64 --depth-encoder-residual-adapters \
  --batch-size 8 --accumulation 2 --output runs/depth/nano-enc

# Zero-shot prompt head (576px; released checkpoint selected epoch 9, stopped at 14)
python -m omni train detect \
  --dataset data/datasets/detection/lvis-v1-ovd-benchmark \
  --output runs/detection/lvis-v1-ovd-seg-nano-res576-e20 \
  --variant seg-nano --resolution 576 --epochs 20 --batch-size 64 \
  --precision auto --patience 5 --use-synonyms \
  --federated-negatives 64 --max-logit-scale 3.55 --mixup-weight 0.5
```

### 4. Train `seg-large`

```bash
# Depth adapter (504px; released checkpoint selected epoch 23, stopped at 28)
omni train depth \
  --images /data/omni-depth/images --cache /data/omni-depth/images.cache --split /data/omni-depth/images.cache/splits \
  --variant seg-large --base-weights rf-detr-seg-large.pt \
  --config src/omni/depth/training/configs/da-adapt-v3.yaml \
  --epochs 30 --device cuda:0 --precision bf16 --workers 2 \
  --selection-metric val_abs_rel_macro \
  --depth-adapters --depth-attention 1 --depth-rgb-refiner --depth-rgb-pyramid 4 \
  --depth-cross-stage --depth-film --depth-attention-rope \
  --depth-encoder-adapters --depth-encoder-lora-rank 16 --depth-encoder-adapter-rank 64 --depth-encoder-residual-adapters \
  --depth-encoder-checkpointing \
  --batch-size 8 --accumulation 2 --output runs/depth/large-enc

# Zero-shot prompt head (504px; released checkpoint selected epoch 15, stopped at 19)
python -m omni train detect \
  --dataset data/datasets/detection/lvis-v1-ovd-benchmark \
  --output runs/detection/lvis-v1-ovd-seg-large-res504-e20 \
  --variant seg-large --resolution 504 --epochs 20 --batch-size 64 \
  --precision auto --patience 5 --use-synonyms \
  --federated-negatives 64 --max-logit-scale 3.55 --mixup-weight 0.5
```

### 5. Evaluate and merge into bundles

```bash
# seg-nano
omni eval depth --root omni-depth-pilot \
  --checkpoint runs/depth/nano-enc/checkpoints/best_model/best_model.pt \
  --variant seg-nano --output evals/nano-enc --min-coverage 0.98

python -m omni eval detect --dataset data/datasets/detection/lvis-v1-ovd-benchmark \
  --checkpoint runs/detection/lvis-v1-ovd-seg-nano-res576-e20/checkpoints/best_model/best_model.pt \
  --output runs/eval/nano-zsd --variant seg-nano --resolution 576 --mode zsd --generalized

omni model merge --out runs/model-bundles/omni-seg-nano-all \
  --depth-checkpoint runs/depth/nano-enc/checkpoints/best_model/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-seg-nano-res576-e20/checkpoints/best_model/best_model.pt \
  --base-weights rf-detr-seg-nano.pt --include-base \
  --depth-eval evals/nano-enc --prompt-eval runs/eval/nano-zsd

# seg-large
omni eval depth --root omni-depth-pilot \
  --checkpoint runs/depth/large-enc/checkpoints/best_model/best_model.pt \
  --variant seg-large --output evals/large-enc --min-coverage 0.98

python -m omni eval detect --dataset data/datasets/detection/lvis-v1-ovd-benchmark \
  --checkpoint runs/detection/lvis-v1-ovd-seg-large-res504-e20/checkpoints/best_model/best_model.pt \
  --output runs/eval/large-zsd --variant seg-large --resolution 504 --mode zsd --generalized

omni model merge --out runs/model-bundles/omni-seg-large-all \
  --depth-checkpoint runs/depth/large-enc/checkpoints/best_model/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-seg-large-res504-e20/checkpoints/best_model/best_model.pt \
  --base-weights rf-detr-seg-large.pt --include-base \
  --depth-eval evals/large-enc --prompt-eval runs/eval/large-zsd
```

## Documentation map

| Topic | Guide |
|---|---|
| Preparing & verifying datasets (depth, ZSD, FSOD) | [docs/datasets.md](docs/datasets.md) |
| Training, fine-tuning, evaluation & merging | [docs/training.md](docs/training.md) |
| Interactive model explorer & math guide (Depth + ZSD) | [docs/omni-rfdetr-model-explorer-and-guide.html](docs/omni-rfdetr-model-explorer-and-guide.html) |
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
