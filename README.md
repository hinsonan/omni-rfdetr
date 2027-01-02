<p align="center">
  <img src="docs/assets/omni-rfdetr-banner.svg" alt="Omni-RF-DETR: a pixel-art icy robot with twin crystal horns, a raised open hand on an icicle-covered arm, glowing depth, zero-shot and few-shot task plaques on its chest, and a heavy gauntlet" width="100%">
</p>

<h1 align="center">Omni-RF-DETR</h1>

<p align="center">
  <strong>One frozen RF-DETR base. Snap-on perception heads.</strong><br>
  Stable boxes and masks, plus adapter-based relative depth, zero-shot open-vocabulary detection, and few-shot prompting.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://onnxruntime.ai/"><img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white"></a>
  <a href="https://huggingface.co/hinsonan/omni-rf-detr-nano"><img alt="omni-rf-detr-nano on Hugging Face" src="https://img.shields.io/badge/Model-omni--rf--detr--nano-1C3957?logo=huggingface&logoColor=FFD21E&labelColor=0B1220"></a>
  <a href="https://huggingface.co/hinsonan/omni-rf-detr-large"><img alt="omni-rf-detr-large on Hugging Face" src="https://img.shields.io/badge/Model-omni--rf--detr--large-1C3957?logo=huggingface&logoColor=FFD21E&labelColor=0B1220"></a>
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

## Table of contents

- [Inference examples](#inference-examples)
- [Capabilities](#capabilities)
- [Install](#install)
  - [Which extras do I need?](#which-extras-do-i-need)
- [Download the released models](#download-the-released-models)
- [Quick start](#quick-start)
  - [Detection and segmentation](#detection-and-segmentation)
  - [Depth](#depth)
  - [Zero-shot open-vocabulary](#zero-shot-open-vocabulary)
  - [Few-shot / prompted](#few-shot--prompted)
  - [All modes at once](#all-modes-at-once)
  - [ONNX quick start](#onnx-quick-start)
    - [Output shapes and resolutions](#output-shapes-and-resolutions)
- [Notebooks](#notebooks)
- [How do I load and prompt?](#how-do-i-load-and-prompt)
  - [Glossary](#glossary)
- [Metrics](#metrics)
  - [LVIS zero-shot detection](#lvis-zero-shot-detection)
  - [Depth](#depth-1)
  - [Model size](#model-size)
  - [Throughput and latency](#throughput-and-latency)
- [Datasets](#datasets)
- [Training and merging](#training-and-merging)
- [Reproduce the released models](#reproduce-the-released-models)
  - [Hardware recommendations](#hardware-recommendations)
  - [0. Set one data root and resolve the base weights](#0-set-one-data-root-and-resolve-the-base-weights)
  - [1. Create the conda environment](#1-create-the-conda-environment)
  - [2. Download and prepare the data](#2-download-and-prepare-the-data)
  - [3. Train Omni-RF-DETR nano](#3-train-omni-rf-detr-nano)
  - [4. Train Omni-RF-DETR large](#4-train-omni-rf-detr-large)
  - [5. Evaluate and merge into bundles](#5-evaluate-and-merge-into-bundles)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)
- [Documentation map](#documentation-map)
- [Credits and license](#credits-and-license)

## Inference examples

Three examples per image with the Omni-RF-DETR large bundle; top row is input, bottom row is output.

<p align="center"><strong>Detection and instance segmentation</strong></p>
<p align="center"><img src="docs/images/detection-segmentation.jpg" alt="Three frozen RF-DETR detection and instance segmentation examples from LVIS test and COCO" width="65%"></p>

<p align="center"><strong>Relative inverse depth</strong></p>
<p align="center"><img src="docs/images/relative-depth.jpg" alt="Three relative inverse depth map pairs" width="65%"></p>

<p align="center"><strong>Zero-shot open-vocabulary detection and segmentation</strong></p>
<p align="center"><img src="docs/images/zero-shot.jpg" alt="Three zero-shot detection and segmentation examples from LVIS test and COCO" width="65%"></p>

<p align="center"><strong>Few-shot prompted detection and segmentation</strong></p>
<p align="center"><img src="docs/images/few-shot.jpg" alt="Three few-shot detection and segmentation examples from LVIS test and COCO" width="65%"></p>
<p align="center"><em>Frozen base det/seg unchanged · depth adapter per-image relative inverse depth in <code>[0, 1]</code> (brighter/warmer = nearer, not metric) · zero-shot class names (<code>dinghy</code>, <code>roller_skate</code>, <code>bus</code>) · few-shot one boxed example per class (<code>train</code>, <code>cat</code>, <code>pizza</code>).</em></p>

## Capabilities

| Capability | You provide | You get | Task / API |
|---|---|---|---|
| Detection | Image | Boxes, scores, class IDs | `det` |
| Instance segmentation | Image | Boxes, scores, class IDs, boolean masks | `seg` |
| Relative depth | Image | Per-image normalized inverse-depth map in `[0, 1]` at the original image size | `depth` |
| Zero-shot open-vocabulary detection and segmentation | Class names only | Boxes and masks for arbitrary class text | Zero-shot text-bank path |
| Prompted / few-shot detection and segmentation | Boxed support examples, optionally with text | Boxes and masks for the prompted classes | `prompt_det`, `prompt_seg` with support |

Zero-shot and prompted/few-shot share the prompt-head runtime, but they are different workflows: **zero-shot uses class names only; few-shot uses example boxes.** Both run through the `prompt_det` / `prompt_seg` model tasks; zero-shot supplies a prepared class-name text bank and requires no support examples.

## Install

Install from a source checkout (depth, zero-shot, and few-shot heads are experimental research code; PyPI packages are not published yet):

```bash
conda env create -f environment.yml       # GPU: CUDA 13.2 PyTorch wheels
conda activate omni-rfdetr
# CPU-only alternative: conda env create -f environment-cpu.yml && conda activate omni-rfdetr-cpu
```

`environment.yml` installs the core dependencies plus `[train,eval,depth,export,dev]` and already editable-installs the package (no extra `pip install -e .` needed); `environment-cpu.yml` installs `[eval,export,dev]` with CPU wheels.

To install every optional extra, including notebook support and the pinned DA3 teacher source:

```bash
python -m pip install -e '.[data,pseudo,train,eval,depth,export,openvino,viz,viewer,dev]' \
  jupyterlab ipykernel
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

**GPU/driver prerequisite:** `environment.yml` pins `torch==2.14.1+cu132` / `torchvision==0.29.1+cu132` and needs an NVIDIA GPU supported by CUDA 13.x (Turing `sm_75`, e.g. T4, through Blackwell) with an R580-or-newer driver (R595 for the full cu132 feature set). No system CUDA toolkit is needed; the wheels bundle their runtime. `environment-cpu.yml` needs no GPU or driver.

Package metadata supports Python `>=3.10`; the conda environments pin Python 3.11. Run `omni doctor` to check Python, imports, CUDA, disk, extras, and the resolved data root. The default data root is `~/.cache/omni-rfdetr/data` when `OMNI_DATA_HOME` is unset; export `OMNI_DATA_HOME="$PWD/data"` to keep datasets and runs in one workspace.

### Which extras do I need?

From a source checkout, install only the extras your workflow needs (`python -m pip install -e '.[extra]'`); the conda environments already include some of these.

| Extra | Install | What it provides / when you need it |
|---|---|---|
| `data` | `python -m pip install -e '.[data]'` | `h5py`, `scipy` for NYUv2 fetch/evaluation readers and shared loaders |
| `pseudo` | `python -m pip install -e '.[pseudo]'` | DA3 teacher preprocessing (`omegaconf`, `einops`, `addict`, `opencv-python-headless`); also install the pinned DA3 source below |
| DA3 teacher source | see code block below | Pinned Depth Anything 3 revision for `omni data label-depth`, `omni data prepare depth --auto-label`, `omni data cache fill`, and cold-cache `omni train depth --images` |
| `train` | `python -m pip install -e '.[train]'` | `pycocotools`, `scipy`, `tensorboard`, `torchmetrics` for training heads and evaluation |
| `eval` | `python -m pip install -e '.[eval]'` | Evaluation-only tooling (`pycocotools`, `scipy`, `pandas`, `torchmetrics`) |
| `depth` | `python -m pip install -e '.[depth]'` | `transformers` pin for the SigLIP 2 text encoder and Depth Anything V2 Small decoder skeleton |
| `export` | `python -m pip install -e '.[export]'` | ONNX export and ONNX Runtime (`rfdetr[onnx]`, `onnx`, `onnxconverter-common`) |
| `openvino` | `python -m pip install -e '.[openvino]'` | OpenVINO export (`rfdetr[openvino]`, `nncf`) |
| `viz` | `python -m pip install -e '.[viz]'` | `matplotlib`, `pandas` for diagnostics plots |
| `viewer` | `python -m pip install -e '.[viewer]'` | `gradio` for the read-only `omni data view` dataset browser |
| `dev` | `python -m pip install -e '.[dev]'` | `pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`, `build`, `twine` |

Install the pinned DA3 source with `--no-deps` so its application dependencies cannot replace torch or downgrade numpy:

```bash
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

## Download the released models

| Release | Hugging Face repo | RF-DETR base | Input / prompt resolution |
|---|---|---|---|
| `omni-rf-detr-nano` | [`hinsonan/omni-rf-detr-nano`](https://huggingface.co/hinsonan/omni-rf-detr-nano) | `seg-nano` | 312×312 input; prompt paths run at 576×576 in-graph |
| `omni-rf-detr-large` | [`hinsonan/omni-rf-detr-large`](https://huggingface.co/hinsonan/omni-rf-detr-large) | `seg-large` | 504×504 input and prompt resolution |

```bash
hf download hinsonan/omni-rf-detr-nano --local-dir omni-rf-detr-nano
hf download hinsonan/omni-rf-detr-large --local-dir omni-rf-detr-large
```

Python equivalent:

```python
from huggingface_hub import snapshot_download
nano_dir = snapshot_download("hinsonan/omni-rf-detr-nano")
large_dir = snapshot_download("hinsonan/omni-rf-detr-large")
```

Each folder has `model.json` (hashes, settings, ONNX I/O), `pytorch_models/omni_rfdetr.pt` (the self-contained model), `onnx/omni_rfdetr.onnx` (combined fp32 graph), runnable examples, provenance, and a model card. `load_model_bundle` verifies every SHA-256 hash in `model.json` before loading. To build your own, use `omni model merge --out runs/model-bundles/omni-rf-detr-nano ...`; `runs/model-bundles/...` is only that local-build alternative to the Hugging Face download.

Smoke test:

```python
from omni import load_model_bundle
model = load_model_bundle("omni-rf-detr-nano", device="cuda").model  # or "cpu"
out = model.predict("image.jpg", tasks={"det", "seg", "depth"}, threshold=0.4)
print(sorted(out))  # ['boxes', 'depth', 'labels', 'masks', 'scores']
print(out["boxes"].shape, out["depth"].shape)
```

## Quick start

The snippets load the downloaded `omni-rf-detr-nano`; swap in `omni-rf-detr-large` for the larger checkpoint. `image.jpg` is any local image.

### Detection and segmentation

```python
from omni import format_predictions, label_names, load_model_bundle

model = load_model_bundle("omni-rf-detr-nano", device="cuda").model
out = model.predict("image.jpg", tasks={"det", "seg"}, threshold=0.4)
# Keys: boxes (N,4 pixel xyxy), scores, labels (integer IDs), masks (bool N,H,W)

for name, score, box in zip(label_names(out["labels"], model.classes), out["scores"], out["boxes"]):
    print(name, round(float(score), 3), [round(float(v), 1) for v in box])

# Multiple images (same options applied per image, returned in input order):
results = model.predict_batch(["a.jpg", "b.jpg"], tasks={"det", "seg"}, threshold=0.4)
plain = format_predictions(out, model.classes)  # plain Python lists + label_names
```

`model.classes` maps the frozen base's integer IDs to class names; use `tasks={"det"}` to skip the mask head. For raw tensor batches, use `model.tensor_forward(images, paths, prototypes)` with normalized `[B, 3, R, R]` input, or the dynamic-batch ONNX graph below. Base weights stay frozen.

### Depth

```python
import numpy as np
from PIL import Image
from omni import load_model_bundle

model = load_model_bundle("omni-rf-detr-nano", device="cuda").model
out = model.predict("image.jpg", tasks={"depth"})
depth = out["depth"]  # float32 HxW, per-image relative inverse depth in [0, 1], larger = nearer, not meters.

# Optional display post-processing (percentile clip + normalize to uint8).
lo, hi = np.percentile(depth.numpy(), [2, 98])
display = np.clip((depth.numpy() - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
Image.fromarray((display * 255).astype(np.uint8)).save("depth_display.png")
```

Depth is normalized per image to `[0, 1]`, preserving ordering. Use fp32 weights, bf16 on Ampere+, or fp16 autocast; explicit `model.half()` / `model.to(torch.float16)` can overflow inside the depth head (the depth branch runs in fp32 under fp16 autocast). See [Troubleshooting and FAQ](#troubleshooting-and-faq).

### Zero-shot open-vocabulary

```python
from omni import DEFAULT_TEMPLATES, build_text_bank, load_model_bundle, prepare_text_support

loaded = load_model_bundle("omni-rf-detr-nano", device="cuda")
model = loaded.model

labels = ["dinghy", "roller skate", "bus"]
# Match the prompt templates recorded in the bundle when available; DEFAULT_TEMPLATES
# is the 9-template ensemble used by the released bundles.
recipe = (loaded.prompt or {}).get("metadata", {}).get("recipe", {})
templates = recipe.get("templates") or [recipe.get("template", "a photo of a {class}")]

bank = build_text_bank(labels, templates=templates)
# Required step: folds templates and applies the trained text adapter, producing [C, 768].
support = prepare_text_support(bank.support(model), model.prompt_head)

out = model.predict("image.jpg", tasks={"prompt_det", "prompt_seg"}, support=support, prompt_threshold=0.5)
# Keys: prompt_boxes (pixel xyxy), prompt_scores, prompt_labels (indices into support.labels),
#       prompt_query_ids, and prompt_masks (bool N,H,W) for prompt_seg.
for idx, score, box in zip(out["prompt_labels"], out["prompt_scores"], out["prompt_boxes"]):
    print(support.labels[int(idx)], round(float(score), 3), [round(float(v), 1) for v in box])
```

Zero-shot uses class names only; no support images or boxes required. The first `build_text_bank` downloads the frozen text-only tower `google/siglip2-base-patch16-224` from Hugging Face (no SigLIP 2 image tower runs); it needs network access or a pre-populated cache, and `transformers` (provided by `rfdetr` / the `depth` extra). Relocate the cache with `HF_HOME`; after the first download set `HF_HUB_OFFLINE=1`. Trained bundles carry prompt calibration: SigLIP2 text banks return calibrated probabilities in `[0, 1]` and `prompt_threshold` is in `[0, 1]` (uncalibrated banks use cosine scores in `[-1, 1]`). `predict` validates the range and also prepares an unprepared SigLIP2 bank when a prompt head is available (warning with raw cosine scores otherwise). See the [zero-shot guide](src/omni/zero_shot/README.md).

### Few-shot / prompted

```python
support = model.encode_support(
    ["example.jpg"],                  # one or more original images
    [[[20, 30, 180, 220]]],           # boxes per image in original pixel xyxy
    [["widget"]],                     # string label per box
    space="siglip2",                  # "raw" for training-free cosine baseline
    aggregate="per_box",              # or "per_image"
)

out = model.predict(
    "query.jpg", tasks={"prompt_det", "prompt_seg"}, support=support,
    prompt_threshold=0.2,  # [0, 1] calibrated siglip2; [-1, 1] raw cosine
)
# prompt_labels index support.labels, in first-appearance order.
for idx, score, box in zip(out["prompt_labels"], out["prompt_scores"], out["prompt_boxes"]):
    print(support.labels[int(idx)], round(float(score), 3), [round(float(v), 1) for v in box])
```

Same-label boxes average into one prototype. Default `space="raw"` (384-d) is the training-free visual baseline; its `prompt_scores` are cosine values and `prompt_threshold` must be in `[-1, 1]`. Pass `space="siglip2"` (768-d) to use the trained adapter and match the ONNX graph's prototype width; with a trained bundle's prompt calibration, `prompt_scores` are probabilities and `prompt_threshold` is in `[0, 1]`. `aggregate="per_image"` averages boxes per class within each support image first.

### All modes at once

```python
out = model.predict(
    "image.jpg", tasks={"det", "seg", "depth", "prompt_det", "prompt_seg"},
    support=support, threshold=0.4,
    prompt_threshold=0.5,  # [0, 1] probability for calibrated siglip2; [-1, 1] cosine for raw.
)
# Returns boxes, scores, labels, masks, depth (per-image normalized to [0, 1]), and prompt_* in one call.
```

### ONNX quick start

Install the export extra (`python -m pip install -e '.[export]'`) if needed. `onnx/omni_rfdetr.onnx` is one dynamic-batch fp32 graph exposing `boxes`, `logits`, `masks`, `depth`, `prompt_boxes`, `prompt_scores`, and `prompt_masks` from `images [B, 3, R, R]` (ImageNet-normalized RGB, square resize to `R`: 312 nano, 504 large) and `prototypes [C, 768]` (prepared text or `space="siglip2"` visual vectors) or `[C, 384]` (raw visual vectors). The SigLIP 2 text tower is not in the graph: **precompute text prototypes once per class list, save `.npy`, and reuse.**

```python
from pathlib import Path
import numpy as np
from omni import DEFAULT_TEMPLATES, build_text_bank, load_model_bundle, prepare_text_support

bundle = Path("omni-rf-detr-nano")
loaded = load_model_bundle(bundle, device="cpu")
model = loaded.model

labels = ["dinghy", "roller skate", "bus"]
recipe = (loaded.prompt or {}).get("metadata", {}).get("recipe", {})
templates = recipe.get("templates") or [recipe.get("template", "a photo of a {class}")]

bank = build_text_bank(labels, templates=templates)
support = prepare_text_support(bank.support(model), model.prompt_head)
prototypes = support.embeddings.numpy().astype(np.float32)  # [C, 768]
np.save(bundle / "prototypes.npy", prototypes)
```

At serving time load `np.load(bundle / "prototypes.npy").astype(np.float32)`; do not import `transformers`, run SigLIP 2, or call `prepare_text_support` in the serving loop. The bundled `examples/onnx_inference.py` supports `--save-prototypes PATH` (one-time build) and `--prototypes PATH` (cached load). Few-shot prototypes use the same flow: `model.encode_support(..., space="siglip2").embeddings.detach().cpu().numpy().astype(np.float32)`.

```python
import json
import numpy as np
import onnxruntime as ort
from PIL import Image

bundle = "omni-rf-detr-nano"
R = int(json.load(open(f"{bundle}/model.json"))["model"]["resolution"])  # 312 nano, 504 large
sess = ort.InferenceSession(f"{bundle}/onnx/omni_rfdetr.onnx",
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
img = Image.open("image.jpg").convert("RGB").resize((R, R), Image.BILINEAR)
x = ((np.asarray(img, dtype=np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
prototypes = np.load(f"{bundle}/prototypes.npy").astype(np.float32)
out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"images": x, "prototypes": prototypes})))
boxes, logits, masks = out["boxes"], out["logits"], out["masks"]
depth = out["depth"]                 # per-image [0, 1], larger = nearer
prompt_boxes, prompt_scores = out["prompt_boxes"], out["prompt_scores"]
prompt_masks = out["prompt_masks"]   # raw mask logits; apply sigmoid/threshold as needed
```

#### Output shapes and resolutions

| Output | `omni-rf-detr-nano` (`R=312`, prompt 576) | `omni-rf-detr-large` (`R=504`, prompt 504) |
|---|---|---|
| `boxes` | `[B, 100, 4]` | `[B, 200, 4]` |
| `logits` | `[B, 100, 91]` | `[B, 200, 91]` |
| `masks` | `[B, 100, 78, 78]` | `[B, 200, 126, 126]` |
| `depth` | `[B, 312, 312]` | `[B, 504, 504]` |
| `prompt_boxes` | `[B, 100, 4]` | `[B, 200, 4]` |
| `prompt_scores` | `[B, 100, C]` | `[B, 200, C]` |
| `prompt_masks` | `[B, 100, 144, 144]` | `[B, 200, 126, 126]` |

`C` is the class count (dynamic class axis). Closed-set `masks` are native-grid mask logits at `R/4` (`78x78` nano at 312, `126x126` large at 504); prompt paths resize in-graph to the prompt resolution, giving `prompt_masks` at `144x144` (nano at 576) or `126x126` (large at 504). Depth outputs are per-image relative inverse depth in `[0, 1]`. Prompt scores already include the bundle's calibration when stored.

## Notebooks

Install the notebook extras with `python -m pip install -e '.[viz]' jupyterlab ipykernel` (`video-realtime.ipynb` also needs `.[pseudo]` for `cv2`). Run them from the repository root so they can find downloaded bundles.

| Notebook | What it does |
|---|---|
| [inference.ipynb](notebooks/inference.ipynb) | Unified PyTorch inference across `det`, `seg`, `depth`, `prompt_det`, `prompt_seg`, and combined modes on one image. |
| [inference-onnx.ipynb](notebooks/inference-onnx.ipynb) | ONNX Runtime version of the unified inference walkthrough using the bundled `onnx/omni_rfdetr.onnx` graph. |
| [detection-segmentation-depth.ipynb](notebooks/detection-segmentation-depth.ipynb) | Joint `("det", "seg", "depth")` gallery on sample images. |
| [depth-inference.ipynb](notebooks/depth-inference.ipynb) | Depth-only inference and relative inverse-depth visualization alongside the input image. |
| [zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb) | Zero-shot open-vocabulary detection and segmentation with class-name text banks. |
| [zero-shot-comparison.ipynb](notebooks/zero-shot-comparison.ipynb) | Side-by-side comparison of the frozen COCO closed-set head and the trained prompt head from the same bundle. |
| [few-shot-inference.ipynb](notebooks/few-shot-inference.ipynb) | Few-shot detection with boxed visual support examples and optional SigLIP 2 text prompts. |
| [inference-benchmark.ipynb](notebooks/inference-benchmark.ipynb) | Export and benchmark nano and large bundles on depth and prompt paths across batch sizes. |
| [video-realtime.ipynb](notebooks/video-realtime.ipynb) | Real-time video streaming with `torch.compile bf16`, FPS measurement, and side-by-side output rendering. |

## How do I load and prompt?

| I want to... | Use | Notes |
|---|---|---|
| Run inference from a released or merged folder | `load_model_bundle(path)` | Verifies `model.json` hashes and loads the precombined checkpoint; returns `LoadedModel(model=...)` |
| Load only a combined `.pt` file | `load_omni_checkpoint(path)` | No manifest verification; `pytorch_models/omni_rfdetr.pt` embeds the base, no separate download needed |
| Build from base + separate adapter checkpoints | `load_omni_model(variant, weights=..., depth_checkpoint=..., prompt_checkpoint=...)` | Infers variant, resolution, and head architecture; use before packaging |
| Create a portable bundle | `build_model_bundle(out, depth_checkpoint=..., prompt_checkpoint=...)` | Writes the folder with card, combined PyTorch, ONNX, and provenance |

| Prompt workflow | Build support | Embedding / score range | `prompt_threshold` |
|---|---|---|---|
| Zero-shot (class names) | `bank = build_text_bank(names)` then `support = prepare_text_support(bank.support(model), model.prompt_head)` | `space="siglip2"` 768-d; calibrated probabilities `[0, 1]` on trained bundles, raw cosine `[-1, 1]` if uncalibrated | `[0, 1]` calibrated, `[-1, 1]` raw |
| Few-shot visual baseline | `model.encode_support(images, boxes, labels)` | `space="raw"` 384-d; cosine `[-1, 1]` | `[-1, 1]` |
| Few-shot trained adapter / ONNX | `model.encode_support(images, boxes, labels, space="siglip2")` | 768-d; calibrated `[0, 1]` with a trained bundle | `[0, 1]` |

### Glossary

- **task**: the `tasks={...}` names accepted by `model.predict` and path groups: `det`, `seg`, `depth`, `prompt_det`, `prompt_seg`. Pose/keypoints are not implemented.
- **mode**: `model.json["model"]["modes"]` lists the enabled tasks (`OmniRFDETR` does not expose a `.modes` attribute); `omni eval detect --mode {zsd,fsod,standard}` selects the evaluation partition and class bank. `zsd` is also an alias for the `prompt_det` path group.
- **path group**: the set of tasks exported into one graph by `omni inference export --paths` (`det`, `seg`, `depth`, `prompt_det`/`zsd`, `prompt_seg`, `all`, or a comma combination like `depth,zsd`).
- **support**: cached CPU class prototypes (`PromptSupport`) built either from a text bank or from boxed visual examples. `prepare_text_support` folds and adapts a SigLIP2 text bank; `predict` prepares an unprepared bank when a prompt head exists, and warns with raw cosine scores otherwise. Prepare once outside the loop (and before ONNX export) to cache it.
- **`--collection` vs `--dataset`**: depth commands use `--collection` (a depth dataset name, directory, or `dataset.json`; `omni train depth` also accepts `--dataset` as an alias). Detection commands use `--dataset` for an `omni-detection-dataset`. Both accept a bare name with `--root`, a directory, or a manifest path.
- **`omni train detect`**: trains the open-vocabulary prompt head shared by zero-shot and few-shot; it does not train the fixed-class detector or alter the frozen base.
- **`OMNI_DATA_HOME`**: data root; defaults to `~/.cache/omni-rfdetr/data` when unset.

Public imports used above: `from omni import (build_text_bank, prepare_text_support, DEFAULT_TEMPLATES, load_model_bundle, load_omni_model, load_omni_checkpoint, build_model_bundle, label_names, format_predictions)`.

## Metrics

### LVIS zero-shot detection

Federated box AP on the held-out OV-LVIS v1 protocol. Training uses base classes only, and checkpoint selection uses training-split validation only, never held-out LVIS.

| Model | Input | Epochs | Gen AP | APr | Novel AP |
|---|---:|---:|---:|---:|---:|
| Omni-RF-DETR nano | 576 | 20 | 19.20 | 13.98 | 16.77 |
| Omni-RF-DETR large | 504 | 20 | 20.70 | 15.85 | 19.30 |

For context, locally reproduced on the same OV-LVIS test split (19,809 images, 1,203 classes) with the same LVIS federated box evaluator (`max_dets=300`) through `scripts/benchmark_yolo_lvis.py`:

| Method | Training data | Eval split | AP | APr |
|---|---|---|---:|---:|
| Omni-RF-DETR nano (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 19.20 | 13.98 |
| Omni-RF-DETR large (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 20.70 | 15.85 |
| YOLO-Worldv2 S / M / L | O365 + GoldG | LVIS v1 val | 17.38 / 23.44 / 26.00 | 11.31 / 17.08 / 18.59 |
| YOLOE-v8 S / M / L | O365 + GoldG + GQA/Flickr | LVIS v1 val | 20.39 / 24.09 / 27.29 | 16.88 / 18.92 / 24.64 |
| YOLOE-11 S / M / L | O365 + GoldG + GQA/Flickr | LVIS v1 val | 20.22 / 24.41 / 26.26 | 17.29 / 19.16 / 21.27 |

All YOLO rows are local Ultralytics 8.4.268 runs at native 640 px (weights, prompts, NMS settings and per-model artifacts are produced by `scripts/benchmark_yolo_lvis.py`).

On these local OV-LVIS numbers, Omni-RF-DETR nano beats only **YOLO-Worldv2-S** (19.20 vs 17.38 AP) and trails YOLO-Worldv2-M/L and all YOLOE variants; Omni-RF-DETR large beats **YOLO-Worldv2-S** and edges **YOLOE-v8-S** and **YOLOE-11-S** (20.70 vs 20.39 and 20.22 AP), while trailing YOLO-Worldv2-M/L (23.44/26.00) and YOLOE-v8/11-M/L (24.09–27.29). The comparison is not a like-for-like training budget: Omni trains only a **1.29M-parameter prompt head on LVIS base classes** with the RF-DETR backbone frozen, whereas YOLO-Worldv2 trains the full detector end-to-end on **Objects365 v1 + GoldG** and YOLOE trains end-to-end on **Objects365 v1 + GoldG + GQA/Flickr**.

What sets Omni apart is not raw open-vocabulary AP against larger standalone detectors:
- **Frozen shared backbone:** Keeps the RF-DETR Seg base frozen and preserves bit-identical fixed-class detection and segmentation.
- **Tiny adapter:** Adds zero-shot detection and segmentation through a 1.29M-parameter prompt head trained on LVIS base classes only.
- **One bundle, multiple modes:** The same base and bundle also serve prompted/few-shot detection and segmentation and relative depth.

The local OV-LVIS benchmark script and its run artifacts record the protocol, resolution, and per-model settings.

### Depth

Held-out relative depth benchmarks. Values are AbsRel / δ1, with DA-2K pair accuracy. Depth is relative inverse depth (returned per-image normalized to `[0, 1]` at inference), not metric depth, and checkpoint selection uses training-split validation only.

| Model | Input | NYUv2 | KITTI | DIODE | DA-2K Pair Acc |
|---|---:|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 0.0753 / 93.38% | 0.1019 / 87.73% | 0.2429 / 78.75% | 90.57% |
| `seg-large` + depth adapter | 504 | 0.0718 / 93.80% | 0.0966 / 88.73% | 0.2365 / 79.15% | 92.84% |
| `DA3MONO-LARGE` teacher | 504 | 0.0592 / 95.17% | 0.0877 / 89.99% | 0.2244 / 81.05% | 95.89% |

What sets Omni apart for depth is efficiency on a shared backbone:
- **No second large model:** Attaches a 6.82M-parameter depth adapter to the same frozen RF-DETR Seg base already serving detection, segmentation, and zero-shot/few-shot prompting, instead of running a separate 334.17M-parameter depth model alongside your detector.
- **Lower VRAM footprint:** Shrinks the depth-path weights to 164.1 MB (`seg-nano`) or 170.8 MB (`seg-large`) in FP32 compared to 1,336.7 MB for `DA3MONO-LARGE` (~8.15x and ~7.83x smaller), with one shared backbone across all tasks.
- **Faster inference:** At the same 504px resolution on an RTX 5090, `seg-large` is ~1.9x faster at B=1 and ~2.6x higher throughput at B=16 in bf16 (~4.4x and ~5.1x in fp32).
- **Strong accuracy retention:** Stays within 1.3 to 1.9 δ1 points of the teacher on NYUv2, KITTI, and DIODE (93.80% / 88.73% / 79.15%) and reaches 92.84% pair accuracy on DA-2K.

### Model size

Depth-path weights in FP32. Omni totals include the frozen RF-DETR base; the adapter column is the trained depth decoder plus encoder adapters. DA3 is a standalone depth model rather than an adapter on the RF-DETR base.

| Model | Input | Total params | Depth adapter params | Weights (FP32) |
|---|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 41.02M | 6.82M | 164.1 MB |
| `seg-large` + depth adapter | 504 | 42.69M | 6.82M | 170.8 MB |
| `DA3MONO-LARGE` teacher | 504 | 334.17M | standalone | 1,336.7 MB |

### Throughput and latency

Raw tensor-forward latency and throughput, PyTorch, batch sizes 1 and 16, dynamic batch, 3 warmup iterations and 15 timed iterations. Timings exclude image loading and output postprocessing. Measurements are single-run on a shared GPU and will vary with driver, batch shape and system load.

- **Benchmark machine:** NVIDIA GeForce RTX 5090 (32 GB VRAM, driver `620.70.06`), Intel Core Ultra 9 285K (24 cores), 62 GiB RAM, CUDA `13.2`, PyTorch `2.14.1+cu132`.

#### Prompt

Prepared-text-bank `prompt_det` path:

| Model | Input | Precision | Latency B=1 (ms) | Throughput B=1 (img/s) | Throughput B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| Omni-RF-DETR nano | 576 | fp32 | 9.81 | 100.8 | 191.5 |
| Omni-RF-DETR nano | 576 | bf16 | 6.38 | 155.5 | 486.6 |
| Omni-RF-DETR large | 504 | fp32 | 6.26 | 157.7 | 363.2 |
| Omni-RF-DETR large | 504 | bf16 | 6.92 | 144.1 | 636.8 |

#### Depth

| Model | Input | Precision | Latency B=1 (ms) | Throughput B=1 (img/s) | Throughput B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| `seg-nano` | 312 | fp32 | 3.65 | 271.1 | 539.0 |
| `seg-nano` | 312 | bf16 | 4.26 | 230.7 | 822.8 |
| `seg-large` | 504 | fp32 | 6.64 | 151.0 | 197.4 |
| `seg-large` | 504 | bf16 | 4.72 | 209.4 | 310.6 |
| `DA3MONO-LARGE` | 504 | fp32 | 28.99 | 34.5 | 38.8 |
| `DA3MONO-LARGE` | 504 | bf16 | 9.06 | 110.4 | 119.4 |

## Datasets

Published training datasets on Hugging Face:

| Task | Dataset | Size | Labels |
|---|---|---|---|
| Depth | [hinsonan/omni-rfdetr-depth-images](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images) | 216,270 images (45.83 GiB, 23 shards) | Images only; DA3 pseudo-labels generated on first use |
| Zero-shot detection | [hinsonan/omni-lvis-v1-ovd-benchmark](https://huggingface.co/datasets/hinsonan/omni-lvis-v1-ovd-benchmark) | 97,353 train / 1,987 valid / 19,809 test (21.60 GiB, 6 shards) | OV-LVIS v1 (866 base / 337 rare novel) |

```bash
hf download hinsonan/omni-rfdetr-depth-images --repo-type dataset --local-dir omni-rfdetr-depth-images
python omni-rfdetr-depth-images/extract_dataset.py --output "$OMNI_DATA_HOME/omni-depth"
hf download hinsonan/omni-lvis-v1-ovd-benchmark --repo-type dataset --local-dir omni-lvis-v1-ovd-benchmark
python omni-lvis-v1-ovd-benchmark/extract_dataset.py --output "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark"
```

To make your own, pick from `omni train depth --images DIR` (+ optional `omni data cache fill`), `omni data prepare depth --auto-label`, `omni data prepare lvis`, `omni data prepare detection --protocol fsod`, or the `omni-detection-dataset` folder format. Full schemas, sample JSON, FSOD/ZSD instructions, disk estimates, and verification checklist: **[docs/datasets.md](docs/datasets.md)**.

## Training and merging

The RF-DETR base always stays frozen; training updates only adapter heads and selects checkpoints on the training data's validation split (never held-out benchmarks). `omni train detect` trains the open-vocabulary prompt head shared by zero-shot and few-shot.

```bash
# Depth adapter from an image folder (DA3 generates labels into the cache; needs pseudo + DA3 pin)
omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --batch-size 4 --accumulation 4 \
  --output "$OMNI_DATA_HOME/runs/depth/my-images"

# Zero-shot / few-shot prompt head from a detection dataset
omni train detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto \
  --output "$OMNI_DATA_HOME/runs/detection/my-zsd"
```

Add `--dry-run` first to validate inputs without training. Starting recipes, GPU/VRAM notes, evaluation, resume rules, merging adapters into a portable bundle, and what to watch: **[docs/training.md](docs/training.md)**.

## Reproduce the released models

The commands below match the training and evaluation flags recorded in the released `omni-rf-detr-nano` and `omni-rf-detr-large` bundles. They reproduce the checkpoints, evaluations, and merged bundles from a fresh machine.

### Hardware recommendations

| Workload | Minimum GPU | Recommended GPU | System RAM | Free disk |
|---|---|---|---|---|
| Inference (PyTorch or ONNX) | CPU or 4 GB GPU | 8+ GB GPU | 8 GB | 2 GB |
| Depth training (Omni-RF-DETR nano, 312px) | 16 GB VRAM (bf16) | 24+ GB VRAM | 32 GB | 150+ GB |
| Depth training (Omni-RF-DETR large, 504px) | 24 GB VRAM (bf16 + checkpointing) | 32+ GB VRAM (e.g. RTX 5090) | 32 GB | 150+ GB |
| Zero-shot training (`batch-size 64`) | 24 GB VRAM (lower batch if smaller) | 32+ GB VRAM (e.g. RTX 5090) | 32 GB | 60+ GB |

Lower `--batch-size` and raise `--accumulation` proportionally if you hit VRAM limits (for example `--batch-size 4 --accumulation 4` for depth or `--batch-size 16 --accumulation 4` for zero-shot).

### 0. Set one data root and resolve the base weights

Every path below is relative to `$OMNI_DATA_HOME`. Set it once in your shell:

```bash
export OMNI_DATA_HOME="$PWD/data"
mkdir -p "$OMNI_DATA_HOME"

# Official frozen RF-DETR Seg weights (RF-DETR caches these here; override the cache
# directory with RF_HOME if you store them elsewhere).
BASE_NANO="$HOME/.roboflow/models/rf-detr-seg-nano.pt"
BASE_LARGE="$HOME/.roboflow/models/rf-detr-seg-large.pt"
```

If `$BASE_NANO` / `$BASE_LARGE` do not exist yet, let RF-DETR download them once:

```bash
python -c "from rfdetr import RFDETRSegNano, RFDETRSegLarge; RFDETRSegNano(); RFDETRSegLarge()"
```

The default data root when `OMNI_DATA_HOME` is unset is `~/.cache/omni-rfdetr/data`; `omni doctor` reports the resolved data root, CUDA availability, and installed extras.

### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate omni-rfdetr

# environment.yml already installs the editable package with [train,eval,depth,export,dev].
# Add the remaining extras needed by depth labeling / NYUv2:
python -m pip install -e '.[data,pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

On the CPU environment (`environment-cpu.yml`), add the training extras too: `python -m pip install -e '.[train,depth,data,pseudo,export]'`.

### 2. Download and prepare the data

```bash
# Depth corpus (216,270 images, 45.83 GiB, images only)
hf download hinsonan/omni-rfdetr-depth-images \
  --repo-type dataset --local-dir "$OMNI_DATA_HOME/downloads/omni-rfdetr-depth-images"
python "$OMNI_DATA_HOME/downloads/omni-rfdetr-depth-images/extract_dataset.py" \
  --output "$OMNI_DATA_HOME/omni-depth"

# Warm the DA3 teacher cache once (shared by nano and large depth runs)
omni data cache fill \
  --images "$OMNI_DATA_HOME/omni-depth/images" \
  --cache "$OMNI_DATA_HOME/omni-depth/images.cache" \
  --batch-size 16 --device cuda

# Zero-shot detection dataset (OV-LVIS v1, 21.60 GiB)
hf download hinsonan/omni-lvis-v1-ovd-benchmark \
  --repo-type dataset --local-dir "$OMNI_DATA_HOME/downloads/omni-lvis-v1-ovd-benchmark"
python "$OMNI_DATA_HOME/downloads/omni-lvis-v1-ovd-benchmark/extract_dataset.py" \
  --output "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark"

# Held-out depth evaluation benchmarks (NYUv2, KITTI, DA-2K, DIODE).
# NYUv2 needs the `data` extra (h5py/scipy). Benchmark pixels stay under $OMNI_DATA_HOME/raw
# and their manifests under $OMNI_DATA_HOME/selections/<dataset>/heldout-full/.
omni data fetch da2k --root "$OMNI_DATA_HOME" --split test --role eval --full \
  --name heldout-full --accept-terms
omni data fetch diode --root "$OMNI_DATA_HOME" --split val --role eval --full \
  --name heldout-full --accept-terms
omni data fetch nyuv2 --root "$OMNI_DATA_HOME" --split test --role eval --full \
  --name heldout-full --accept-terms
omni data fetch kitti --root "$OMNI_DATA_HOME" --split eigen_benchmark --role eval --full \
  --name heldout-full --accept-terms

# Optional preflight
omni data status --root "$OMNI_DATA_HOME"
```

### 3. Train Omni-RF-DETR nano

```bash
# Depth adapter (312px; released checkpoint selected epoch 27 of 30).
# On a fresh extraction the first launch scans the image directory and writes the default
# 5% holdout split under "$OMNI_DATA_HOME/omni-depth/images.cache/splits"; later launches
# (and resume) reuse it. The released run recorded that split with `--split splits`.
omni train depth \
  --images "$OMNI_DATA_HOME/omni-depth/images" \
  --cache "$OMNI_DATA_HOME/omni-depth/images.cache" \
  --holdout-fraction 0.05 \
  --variant seg-nano --base-weights "$BASE_NANO" \
  --config src/omni/depth/training/configs/da-adapt-v3.yaml \
  --epochs 30 --device cuda:0 --precision bf16 --workers 2 \
  --selection-metric val_abs_rel_macro \
  --depth-adapters --depth-attention 1 --depth-rgb-refiner --depth-rgb-pyramid 4 \
  --depth-cross-stage --depth-film --depth-attention-rope \
  --depth-encoder-adapters --depth-encoder-lora-rank 16 --depth-encoder-adapter-rank 64 --depth-encoder-residual-adapters \
  --batch-size 8 --accumulation 2 --output "$OMNI_DATA_HOME/runs/depth/nano-enc"

# Zero-shot prompt head (576px; released checkpoint selected epoch 9, stopped at 14)
python -m omni train detect \
  --dataset "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark" \
  --output "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-nano-res576-e20" \
  --variant seg-nano --resolution 576 --epochs 20 --batch-size 64 \
  --precision auto --patience 5 --use-synonyms \
  --federated-negatives 64 --max-logit-scale 3.55 --mixup-weight 0.5
```

### 4. Train Omni-RF-DETR large

```bash
# Depth adapter (504px; released checkpoint selected epoch 23, stopped at 28)
omni train depth \
  --images "$OMNI_DATA_HOME/omni-depth/images" \
  --cache "$OMNI_DATA_HOME/omni-depth/images.cache" \
  --holdout-fraction 0.05 \
  --variant seg-large --base-weights "$BASE_LARGE" \
  --config src/omni/depth/training/configs/da-adapt-v3.yaml \
  --epochs 30 --device cuda:0 --precision bf16 --workers 2 \
  --selection-metric val_abs_rel_macro \
  --depth-adapters --depth-attention 1 --depth-rgb-refiner --depth-rgb-pyramid 4 \
  --depth-cross-stage --depth-film --depth-attention-rope \
  --depth-encoder-adapters --depth-encoder-lora-rank 16 --depth-encoder-adapter-rank 64 --depth-encoder-residual-adapters \
  --depth-encoder-checkpointing \
  --batch-size 8 --accumulation 2 --output "$OMNI_DATA_HOME/runs/depth/large-enc"

# Zero-shot prompt head (504px; released checkpoint selected epoch 15, stopped at 19)
python -m omni train detect \
  --dataset "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark" \
  --output "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-large-res504-e20" \
  --variant seg-large --resolution 504 --epochs 20 --batch-size 64 \
  --precision auto --patience 5 --use-synonyms \
  --federated-negatives 64 --max-logit-scale 3.55 --mixup-weight 0.5
```

### 5. Evaluate and merge into bundles

The held-out benchmarks live under `$OMNI_DATA_HOME/selections/*/heldout-full/`, so `omni eval depth --root "$OMNI_DATA_HOME"` discovers them automatically. Metrics stay strict; `--min-coverage 0.98` lets evaluation exit 0 when a small fraction of images fail (as recorded for the released runs).

```bash
# Omni-RF-DETR nano
omni eval depth --root "$OMNI_DATA_HOME" \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/nano-enc/checkpoints/best_model/best_model.pt" \
  --variant seg-nano --benchmarks nyuv2 kitti diode da2k \
  --output "$OMNI_DATA_HOME/runs/eval/nano-enc" --min-coverage 0.98

python -m omni eval detect \
  --dataset "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark" \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-nano-res576-e20/checkpoints/best_model/best_model.pt" \
  --output "$OMNI_DATA_HOME/runs/eval/nano-zsd" \
  --variant seg-nano --resolution 576 --mode zsd --generalized

omni model merge --out "$OMNI_DATA_HOME/runs/model-bundles/omni-rf-detr-nano" \
  --depth-checkpoint "$OMNI_DATA_HOME/runs/depth/nano-enc/checkpoints/best_model/best_model.pt" \
  --prompt-checkpoint "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-nano-res576-e20/checkpoints/best_model/best_model.pt" \
  --base-weights "$BASE_NANO" --include-base \
  --depth-eval "$OMNI_DATA_HOME/runs/eval/nano-enc" \
  --prompt-eval "$OMNI_DATA_HOME/runs/eval/nano-zsd" \
  --hf-repo hinsonan/omni-rf-detr-nano

# Omni-RF-DETR large
omni eval depth --root "$OMNI_DATA_HOME" \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/large-enc/checkpoints/best_model/best_model.pt" \
  --variant seg-large --benchmarks nyuv2 kitti diode da2k \
  --output "$OMNI_DATA_HOME/runs/eval/large-enc" --min-coverage 0.98

python -m omni eval detect \
  --dataset "$OMNI_DATA_HOME/datasets/detection/lvis-v1-ovd-benchmark" \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-large-res504-e20/checkpoints/best_model/best_model.pt" \
  --output "$OMNI_DATA_HOME/runs/eval/large-zsd" \
  --variant seg-large --resolution 504 --mode zsd --generalized

omni model merge --out "$OMNI_DATA_HOME/runs/model-bundles/omni-rf-detr-large" \
  --depth-checkpoint "$OMNI_DATA_HOME/runs/depth/large-enc/checkpoints/best_model/best_model.pt" \
  --prompt-checkpoint "$OMNI_DATA_HOME/runs/detection/lvis-v1-ovd-seg-large-res504-e20/checkpoints/best_model/best_model.pt" \
  --base-weights "$BASE_LARGE" --include-base \
  --depth-eval "$OMNI_DATA_HOME/runs/eval/large-enc" \
  --prompt-eval "$OMNI_DATA_HOME/runs/eval/large-zsd" \
  --hf-repo hinsonan/omni-rf-detr-large
```

The merged folders are local builds (`$OMNI_DATA_HOME/runs/model-bundles/...`); the published download locations are the Hugging Face repos above. To evaluate the DA3 teacher on the same protocol and compare student vs teacher:

```bash
omni eval depth --root "$OMNI_DATA_HOME" --model da3 \
  --benchmarks nyuv2 kitti diode da2k \
  --output "$OMNI_DATA_HOME/runs/eval/da3-teacher"

omni eval compare --student "$OMNI_DATA_HOME/runs/eval/nano-enc" \
  --teacher "$OMNI_DATA_HOME/runs/eval/da3-teacher" \
  --output "$OMNI_DATA_HOME/runs/eval/nano-teacher-gap.json"
```

## Troubleshooting and FAQ

First stop: run `omni doctor` (with `--bundle PATH` to verify a model bundle's manifest and SHA-256 hashes without loading weights).

- **Missing model bundle ("Bundle manifest not found"):** Download the released bundle with `hf download hinsonan/omni-rf-detr-nano --local-dir omni-rf-detr-nano` (or `omni-rf-detr-large`), or build locally with `omni model merge`.
- **DA3 teacher missing:** Depth auto-labeling (`omni data label-depth`, `prepare depth --auto-label`, `omni data cache fill`, cold-cache `omni train depth --images`) needs `python -m pip install -e '.[pseudo]'` plus the pinned DA3 git install with `--no-deps` from [Which extras do I need?](#which-extras-do-i-need).
- **SigLIP 2 download fails / offline use:** First `build_text_bank` downloads `google/siglip2-base-patch16-224` (text tower only). Relocate with `HF_HOME`, configure `HTTPS_PROXY`/`HF_TOKEN` if needed, then set `HF_HUB_OFFLINE=1` after caching. For ONNX serving, precompute `.npy` prototypes once so the serving loop needs neither `transformers` nor SigLIP 2.
- **Disk space runs out:** The depth corpus is 45.83 GiB compressed and ~100+ GiB while extracted alongside shards; delete the shard folder after `extract_dataset.py` verifies it. Check free space with `omni doctor`; raise `omni data fetch` budgets with `--max-transfer-gb`, `--max-storage-gb`, and `--reserve-gb`.
- **CUDA out of memory:** Lower `--batch-size` and raise `--accumulation` proportionally (e.g. depth `4 × 4`, zero-shot `16 × 4`). Use `--depth-encoder-checkpointing` for Omni-RF-DETR large depth, or `--teacher-device cuda:1` / pre-fill the DA3 cache.
- **Hash verification failure:** Re-download with `hf download hinsonan/omni-rf-detr-nano --local-dir omni-rf-detr-nano --force-download` and verify with `omni doctor --bundle omni-rf-detr-nano`. For dataset shards use `python <pack>/extract_dataset.py --verify-only`; for data roots use `omni data verify --root "$OMNI_DATA_HOME"`.
- **`$OMNI_DATA_HOME` unset:** Defaults to `~/.cache/omni-rfdetr/data`. `omni data view` searches `$OMNI_DATA_HOME`, the default root, `./data`, `./omni-depth-pilot`, and `./omni-depth-full` in that order.
- **Driver / CUDA mismatch:** `environment.yml` pins `torch==2.14.1+cu132` (Turing `sm_75`+ and R580+ driver, R595 for full cu132). Use `nvidia-smi` and `omni doctor` to verify, or switch to `environment-cpu.yml`.
- **Depth output looks wrong, overflows, or is not metric:** Inference depth is per-image relative inverse depth in `[0, 1]` (larger = nearer, not meters). Add your own display normalization (percentile clip, quantile, log, colormap). Use fp32 weights, bf16 on Ampere+, or fp16 autocast; avoid explicit `model.half()` / `model.to(torch.float16)`.
- **Prompt tasks fail or return unexpected scores:** Pass `support=prepare_text_support(build_text_bank(names).support(model), model.prompt_head)` or `model.encode_support(...)`. Calibrated SigLIP2 supports use `prompt_threshold` in `[0, 1]`; raw visual / uncalibrated supports use `[-1, 1]`. `prompt_labels` index `support.labels`; closed-set `labels` map via `model.classes`.
- **`omni eval depth` finds no benchmarks:** Held-out `role=eval` manifests must live under `$OMNI_DATA_HOME/selections/**/manifest.json` (or pass `--manifest`). Evaluation never overwrites `--output` and cannot resume; `--min-coverage 0.98` lets a small failure fraction exit 0 while keeping metrics strict.

## Documentation map

| Topic | Guide |
|---|---|
| Preparing & verifying datasets (depth, ZSD, FSOD) | [docs/datasets.md](docs/datasets.md) |
| Training, fine-tuning, evaluation & merging | [docs/training.md](docs/training.md) |
| Walkthrough notebooks (add `python -m pip install -e '.[viz]' jupyterlab ipykernel`; `video-realtime.ipynb` also needs `.[pseudo]` for `cv2`) | [notebooks/](notebooks/) |
| Data pipeline, formats, fetch, verify; detection data prep and audits | [src/omni/data/README.md](src/omni/data/README.md), [src/omni/data/detection/README.md](src/omni/data/detection/README.md) |
| Depth inference/CLI, training/eval, full runbook | [src/omni/depth/README.md](src/omni/depth/README.md), [src/omni/depth/training/README.md](src/omni/depth/training/README.md), [src/omni/depth/training/FULL_RUN.md](src/omni/depth/training/FULL_RUN.md) |
| Zero-shot and few-shot detection | [src/omni/zero_shot/README.md](src/omni/zero_shot/README.md) |
| Model bundles, packaging, upload | [src/omni/models/README.md](src/omni/models/README.md) |
| ONNX/TorchScript export and benchmarks | [src/omni/inference/README.md](src/omni/inference/README.md) |
| Scripts, shard packing, environment variables | [scripts/README.md](scripts/README.md) |
| Interactive model explorer & math guide (Depth + ZSD) | [docs/omni-rfdetr-model-explorer-and-guide.html](docs/omni-rfdetr-model-explorer-and-guide.html) |

## Credits and license

Omni-RF-DETR uses **[RF-DETR](https://github.com/roboflow/rf-detr)** by **[Roboflow](https://roboflow.com/)** as its frozen detection and instance-segmentation base. This repository adds adapter-based depth, open-vocabulary, and prompted heads around that frozen RF-DETR base. Omni-RF-DETR is not an official Roboflow product.

The depth teacher uses Depth Anything 3 (DA3), and prompt text encoding uses SigLIP 2. See the linked component repositories and dataset cards for their licenses and terms. This repository is licensed under the [Apache License 2.0](LICENSE).
