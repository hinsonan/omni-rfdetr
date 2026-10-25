# omni-rfdetr

A frozen pretrained RF-DETR Seg foundation for a multitask model. Currently supports
bounding boxes, instance masks, an experimental trainable relative-depth decoder,
and experimental visual/text prompt branches. Pose is not implemented.

```bash
conda activate omni-rfdetr
python -m pip install -e .
```

```python
from PIL import Image
from omni import OmniRFDETR

model = OmniRFDETR.from_pretrained("seg-nano")  # Auto-selects available device; downloads/caches weights.
prediction = model.predict(Image.open("image.jpg"), tasks={"det", "seg"}, threshold=0.4)
boxes_only = model.predict("image.jpg", tasks={"det"})  # Skips the mask head.
```

Predictions are CPU tensors: `boxes` (pixel xyxy), `scores`, `labels` (checkpoint class IDs),
and optional boolean `masks` (N,H,W). Supported bases: `seg-nano`, `seg-small`, `seg-medium`,
`seg-large`, `seg-xlarge` and `seg-2xlarge`. Use `device="cpu"` or `device="cuda"` to override device selection and
`weights="/path/to/compatible-seg-checkpoint.pt"` for a local base checkpoint. This loader does
not yet load multitask head bundles. All pretrained base parameters stay frozen.

See [notebooks/inference.ipynb](notebooks/inference.ipynb) for downloading an image and
displaying boxes/masks. Its first cell explains notebook-kernel setup. The native tensor
`forward()` accepts normalized BCHW input at the base's native square resolution and also
returns final query embeddings.

## Experimental depth (all Seg sizes)

See [notebooks/depth-inference.ipynb](notebooks/depth-inference.ipynb) for downloading
an image and displaying native/resized depth-head outputs before adaptation training.

```python
model = OmniRFDETR.from_pretrained("seg-nano", depth=True)
depth_only = model.predict("image.jpg", tasks={"depth"})  # Skips projector and detector.
joint = model.predict("image.jpg", tasks={"det", "seg", "depth"})  # One encoder pass.
```

The optional 2.73M-parameter DPT decoder starts from **Depth Anything V2 Small** weights
(Apache-2.0), without retaining its encoder. It reads RF-DETR's four raw encoder maps.
**These transferred weights still need training on RF-DETR features; depth quality is
not validated.** Use `depth_pretrained=False` for a random-initialization ablation.

All six sizes support `depth=True`, official or local Seg weights, and the same DPT
decoder architecture. Each base needs its own depth-head adaptation; sharing the
architecture does not establish that an adapted decoder transfers across sizes.

`forward(..., tasks={"depth"})` returns `pred_depth` at input stride 4:

| Variant | Native input | Raw depth |
|---|---|---|
| `seg-nano` | 312×312 | 78×78 |
| `seg-small` | 384×384 | 96×96 |
| `seg-medium` | 432×432 | 108×108 |
| `seg-large` | 504×504 | 126×126 |
| `seg-xlarge` | 624×624 | 156×156 |
| `seg-2xlarge` | 768×768 | 192×192 |

`predict()` returns a CPU `depth` map at the original image size.
Values are relative inverse depth (**larger = nearer**), not meters; resizing does
not recover fine detail. No per-image min/max normalization is applied.

For training, call `model.train()` and optimize `model.depth_head.parameters()`.
Only the depth decoder receives gradients; the entire base stays frozen and in eval
mode. Losses, datasets and a training loop are not included yet. Decoder weights can
be saved/loaded with `model.depth_head.state_dict()` / `load_state_dict()`; the base
`weights=` argument still loads only an RF-DETR Seg checkpoint.

## Experimental visual and SigLIP 2 prompts

See [notebooks/prompt-inference.ipynb](notebooks/prompt-inference.ipynb) for visual
matching, query-linked masks and an explicitly **untrained** text-path demo.

```python
import torch

model = OmniRFDETR.from_pretrained("seg-nano", prompts=True)
support = model.encode_support(
    ["example.jpg"],
    [torch.tensor([[20, 30, 180, 220]])],  # Original-image pixel xyxy, not normalized.
    [["widget"]],
)
prediction = model.predict(
    "query.jpg", tasks={"prompt_det", "prompt_seg"}, support=support,
    prompt_threshold=0.5, prompt_top_k=20,
)
```

- All six Seg sizes support prompting. Boxed examples are supported initially;
  multiple examples with the same label form a mean prototype. Support masks are
  not yet supported. Query segmentation uses the existing frozen query-linked masks.
- Default `space="raw"` compares normalized pooled RF-DETR features without an
  adapter. It is a training-free visual baseline, **not validated novel-object detection**.
- `space="siglip2"` uses a small **randomly initialized**, trainable region adapter.
  `model.encode_text(["a widget"], allow_untrained=True)` lazily uses pretrained
  `google/siglip2-base-patch16-224` text embeddings in the same target space. Text
  scores are arbitrary until this adapter is trained; this is **not pretrained zero-shot detection**.
- Text encoding temporarily loads its frozen text tower on CPU and caches vectors;
  no SigLIP image encoder runs or is saved inside Omni. Downloads may include the
  combined checkpoint. No SigLIP image-teacher/distillation training pipeline is included.
- Outputs are CPU `prompt_boxes`, cosine `prompt_scores` (**not probabilities**),
  `prompt_labels` indexing `support.labels`, `prompt_query_ids`, and optional
  boolean `prompt_masks`. Each query gets its best-matching class, followed by
  per-class NMS. Normal COCO selection is independent and retains its original keys.
- Cache supports once, but re-encode adapted visual supports after adapter updates.
  Text vectors are independent of adapter weights and remain reusable. Variant/encoder
  and adapter fingerprints reject incompatible or stale visual caches.
- Train only `model.prompt_head.parameters()`; `forward(..., support=support,
  tasks={"prompt_det"})` exposes differentiable adapted `prompt_embeddings` and
  cosine `prompt_scores`. The base remains frozen/eval. Save/load the adapter via
  `model.prompt_head.state_dict()` / `load_state_dict()` before encoding supports.

Prompt scoring uses all final decoder candidates, without a COCO score gate, but
cannot recover objects the frozen detector never proposes. Prototype scoring,
novel-object masks and score thresholds require held-out evaluation. The notebook's
self-match example only verifies wiring, not few-shot generalization.

## Dataset download CLI

The downloader supports **COCO 2017**, **LVIS v1**, **DA-2K**, **DIODE validation**,
**NYUv2's official 654-image test split**, and **KITTI's original 697-frame Eigen split**.
The CLI lists and accepts only these implemented datasets.
Download/list/verify commands do not import torch or load model weights. The
separate `label-depth` command intentionally loads a depth teacher.

```bash
# Supported datasets, splits and source terms.
omni data list

# Optional: choose a writable shared root (otherwise the user-cache default is used).
export OMNI_DATA_HOME="$HOME/datasets/omni"

# No network traffic or file writes: inspect the smoke profile first.
omni data fetch --profile smoke --dry-run

# Start small: three COCO images, plus subset box/mask/keypoint annotations.
omni data fetch coco --split val --max-images 3 --accept-terms

# LVIS has separate annotations, but reuses identical COCO JPEGs already present.
omni data fetch lvis --split val --max-images 200 --accept-terms

# Relative/dense depth evaluation subsets.
omni data fetch da2k --max-images 50 --accept-terms
omni data fetch diode --max-images 40 --accept-terms
```

**Small retained subsets do not always mean small downloads.** COCO/LVIS/DA-2K/DIODE
cache complete source packages before selecting files. NYUv2 and KITTI instead use
validator-pinned HTTP ranges and retain only selected samples:

| Dataset | Default split | Smoke images | Required archive download before cache reuse |
|---|---|---:|---|
| COCO | `val` | 100 | ~253 MB annotation ZIP + selected JPEGs |
| LVIS | `val` | 200 | ~64 MB annotation ZIP + missing JPEGs |
| DA-2K | `test` | 50 | ~681 MB ZIP, even for one image |
| DIODE | `val` | 40 | ~2.77 GB depth archive + ~0.8 MB enumeration file |
| NYUv2 | `test` | 20 in `depth-smoke` | Selected arrays from the ~2.97 GB HDF5 container + ~3 KB split file; not the whole container |
| KITTI | `eigen` | 5 in `depth-smoke` | Selected RGB/LiDAR/calibration ZIP members + ~36 KB split list; not whole drives |

The **smoke profile** selects those four subsets. DIODE selection interleaves
indoor/outdoor samples, so its 40-image smoke subset has 20 of each. It retains
RGB, depth and validity masks together, without downloading surface normals.

### NYUv2 and KITTI depth benchmarks

NYUv2's original MATLAB/HDF5 package needs two optional readers. KITTI preparation
uses core NumPy/Pillow; neither backend loads torch or model weights.

```bash
python -m pip install -e '.[data]'

# Small subsets of the official test selections, not newly randomized test splits.
omni data fetch nyuv2 --split test --max-images 20 --accept-terms
omni data fetch kitti --split eigen --max-images 5 --accept-terms

# DA-2K 50 + DIODE 40 + NYUv2 20 + KITTI 5. The original smoke profile is unchanged.
omni data fetch --profile depth-smoke --dry-run
omni data fetch --profile depth-smoke --accept-terms

# Complete benchmark selections for final evaluation.
omni data fetch nyuv2 --split test --full --role eval --accept-terms
omni data fetch kitti --split eigen --full --role eval --accept-terms
```

NYUv2 reads the original **`testNdxs`** indices (654 of 1,449 labeled images), fixes
only MATLAB/HDF5 axis order, and writes native **640×480 RGB PNGs**, floating-point
`depths` arrays in meters and positive/finite validity masks. Targets are the
original **inpainted, RGB-aligned depths**, not 8-bit visualization or a mirror's
quantized depth. Original one-based MATLAB IDs and zero-based test-list positions
are recorded. This does not download NYUv2 raw video or enable NYUv2 training.

KITTI pins the original **697-frame Eigen list**, downloads native RGB, matching
Velodyne scans and calibration through ZIP ranges, and derives sparse depth arrays.
The recorded convention is **Velodyne forward-x meters**, rectified projection,
rounded pixel coordinates minus the historical one-pixel offset, and nearest depth
at duplicate pixels. Zero depth is invalid. Native inputs are retained alongside
generated depth/validity arrays so the projection can be audited. Split metadata
comes from Monodepth2; its code is not imported or vendored.

**This is not the 652-frame `eigen_benchmark` improved/densified-ground-truth
variant.** KITTI results are comparable only when the split, target-generation
recipe, crop, valid range and alignment match the baseline. Neither new backend
applies evaluation crops, depth clipping, resizing or per-image alignment; those
belong in the evaluator. Small subsets are debugging selections, not official
benchmark scores. Both backends remain evaluation-only under project policy.

Ranged reads fail explicitly if the source stops supporting ranges or changes its
validator; they never silently download a whole drive/container. Manifests record
remote container sizes/validators and SHA256 hashes of retained outputs, **not a
whole-container SHA256**. Repeated calls still probe source metadata/ZIP directories
but reuse checksum-verified local sample files.

### Profiles, storage and manifests

```bash
omni data fetch --profile smoke --accept-terms \
  --max-transfer-gb 10 --max-storage-gb 20 --reserve-gb 1

# Full evaluation split instead of a subset. No implicit full downloads.
omni data fetch lvis --split val --full --role eval --accept-terms

# Inspect recorded state or rehash all recorded assets and source archives.
omni data status
omni data verify
```

**Defaults and storage:** a single-dataset fetch defaults to 100 images and seed
42. The default root is `~/.cache/omni-rfdetr/data`; set `OMNI_DATA_HOME` or pass
`--root` to override it. Budgets use decimal GB: 10 GB transferred per invocation,
30 GB total under the root, and a 1 GB filesystem free-space reserve by default.
Archives and temporary files count toward storage. Dry-run is an offline estimate,
not an exact retained/peak-size forecast; image sizes are unknown until metadata
is read. Runtime caps apply while fetching/extracting. Archives are kept, not
automatically deleted to make space.

**Reproducibility and resume:** selection hash-orders stable image keys using
`--seed`. Increasing `--max-images` with the same seed/exclusions retains the
previous selection. Rerun the same command to reuse checksum-verified files and
resume interrupted whole-file HTTP downloads when server validators/ranges permit.
Ranged benchmark reads restart at sample granularity and reuse completed files. Existing
unmanaged or corrupt files are never silently overwritten. Interrupted extraction
or stale lock files produce an explicit error for inspection. Only one downloader
may write to a root at once.

Each subset is recorded under
`manifests/<dataset>-<split>-<role>-<count-or-full>-seed<seed>/manifest.json`
(with an additional exclusion fingerprint when needed). Records contain exact IDs,
image paths, source/version, SHA256/byte counts, annotation references, source terms
and completion/errors. Missing downloads are not replaced by different examples;
incomplete subsets and failed integrity checks return a nonzero exit status.
COCO/LVIS annotations preserve original category IDs and LVIS federated metadata.
COCO also gets selected person-keypoint annotations. Original image pixels,
depth values, masks and DA-2K point-pair annotations are not resized or normalized.

**Training versus evaluation:** `--role train` or `--role dev` requires a `train`
split (currently COCO/LVIS). Benchmark splits are reserved for smoke/evaluation.
Use full intended evaluation manifests to exclude overlapping images before new-head
training; a small exclusion manifest excludes only its listed images:

```bash
omni data fetch coco --split train --max-images 2000 --role train \
  --exclude-manifest "$OMNI_DATA_HOME/manifests/lvis-val-eval-full-seed42/manifest.json" \
  --accept-terms
```

This is exact image-key exclusion, **not** near-duplicate detection, class-disjoint
splitting or few-shot episode generation. Those are not implemented yet. Smoke
subsets check pipeline correctness; do not tune on them and then claim independent
full-benchmark evaluation. Selecting a dataset does not remove exposure already
present in pretrained base/teacher checkpoints.

`--accept-terms` records acknowledgment of source terms; it does **not** certify
commercial clearance, filter individual image licenses, or relicense the data.
Source data keeps its own terms regardless of the code/model release license.
In particular, this initial CLI does not yet build a license-filtered training set.

## DA3 depth pseudo-label generation

`omni data label-depth` uses the **Apache-2.0 `depth-anything/DA3MONO-LARGE`**
checkpoint, not the non-commercial `DA3-LARGE` or Giant/Nested variants. Both the
weights and upstream inference source are pinned to exact revisions and recorded
with checksums/provenance. This is a relative-depth teacher: outputs are **not meters**.
The source images still retain their own terms; the teacher license does not clear
image rights or guarantee error-free labels.

### Install the minimal teacher core

Run from the repository root in the `omni-rfdetr` environment:

```bash
python -m pip install -e '.[pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

The upstream package declares many app/export dependencies and different NumPy/
XFormers requirements. We intentionally install its pinned source with **`--no-deps`**
and use only its inference core with the small `pseudo` extra. Do not install its
full dependency stack into the working environment blindly. No Open3D, app server,
Gaussian splatting or XFormers is needed by this command. Those other upstream
features and their full dependency declarations are not supported by this minimal
installation. This path was tested with the project's Torch/NumPy environment;
the pinned upstream package supports Python through 3.13.

### Pilot commands

For the existing pilot downloaded inside this repository:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# Inspect both source partitions; no teacher download/model load/output writes.
omni data label-depth --manifest \
  "$OMNI_DATA_HOME"/manifests/coco-train-train-3500*/manifest.json \
  "$OMNI_DATA_HOME"/manifests/coco-train-dev-300-seed42/manifest.json \
  --dry-run

# First test 20 training images.
omni data label-depth --manifest \
  "$OMNI_DATA_HOME"/manifests/coco-train-train-3500*/manifest.json \
  --max-images 20 --batch-size 2 --workers 4

# Then generate all 3,500 training + 300 development labels.
omni data label-depth --manifest \
  "$OMNI_DATA_HOME"/manifests/coco-train-train-3500*/manifest.json \
  "$OMNI_DATA_HOME"/manifests/coco-train-dev-300-seed42/manifest.json \
  --batch-size 2 --workers 4 --write-workers 2 --prefetch 16

# Includes derived label manifests as well as original downloaded data.
omni data verify
```

Only completed **COCO/LVIS `train` source splits with `train`/`dev` roles** are
accepted. Overlapping image keys across input manifests are rejected. DA-2K,
DIODE validation, NYUv2 test and KITTI Eigen are never relabeled by this command.
Original source manifests, pixels and benchmark ground truth remain unchanged.

### Performance and geometry

- CPU loader threads verify source-image checksums, decode and normalize ahead of
  inference; background workers encode/save labels. Queues and aspect-ratio buckets
  are bounded by `--prefetch`. Disk/budget updates use a short serialized critical
  section rather than unsafe concurrent updates.
- One GPU queue runs the teacher, avoiding replicated GPU models. Equal-sized
  teacher inputs are batched as **independent images**, never treated as related
  multi-view frames. CUDA OOM at batch sizes above one retries independent halves.
- Teacher processing defaults to longest side **504**, rounded to patch-size-14
  dimensions. There is **no crop**. Unlike the upstream multi-image convenience API,
  mixed-aspect inputs are not center-cropped to a shared field of view.
- `--precision auto` selects BF16 on supported CUDA devices, otherwise FP16 on CUDA,
  and FP32 on CPU. The DPT head stays FP32 as in upstream. GPU/T4 throughput and
  optimal batch size depend on hardware; reduce `--batch-size` or `--process-res`
  if a single image does not fit. CPU inference is supported but much slower.
  Explicit `--precision fp32` also disables TF32 for accuracy/reference runs.
- We use raw monocular backbone/DPT outputs, excluding pixels whose sky score is
  `>= --sky-threshold` (default 0.3). We deliberately do not use upstream's batch-global
  sky-fill quantile. Sky scores are **not** a general confidence estimate.
- Positive finite teacher depth is inverted to **relative inverse depth**, then
  valid-weighted bilinear resampling maps the entire image to `--label-size` square
  pixels (default **312×312** for the Nano pilot). Invalid interpolation boundaries
  are excluded. No per-image min/max normalization is applied.

### Saved data and resume

Labels and a training index are written to
`derived/depth/da3mono-<recipe-hash>/`. Each uncompressed `.npz` contains:

| Key | Meaning |
|---|---|
| `inverse_depth` | Float32 by default; larger means nearer, zero where invalid |
| `valid_mask` | Boolean supervision mask |
| `original_wh` | Source image width/height |
| `teacher_hw` | Uncropped teacher processing height/width |

The index preserves each sample's original `train`/`dev` role, image identity and
source manifest. It records native/label geometry, valid fraction, value statistics,
teacher/checkpoint/code revisions, precision, and input/output hashes. Nearly flat
targets are flagged in statistics, not silently dropped. Samples without valid
supervision fail explicitly instead of being replaced.

Use `np.load(path, allow_pickle=False)` to read labels. Training must apply the same
full-image geometry to RGB/targets and use `valid_mask`; these files do not implement
the training loop or make the unadapted Omni depth head trained.

Rerun the **same selection and recipe** to verify and skip completed labels without
loading the teacher if everything is cached. Individual atomic files/receipts let
resume recover saves completed just before an interrupted index checkpoint. Changes
to source selection, label geometry, precision or generator code create a separate
recipe directory, not an overwrite. Worker counts/batch size can change on resume.
The 20-image smoke run and full pilot therefore have separate recipe directories.
GPU batching/mixed precision can cause small numerical differences and mask decisions
near the sky threshold; bitwise identity across batch sizes/hardware is not promised.

For 3,800 images at 312×312, the Float32 arrays/masks require approximately **1.85 GB**
before receipts/headers. `--storage-dtype float16` reduces array storage to ~1.11 GB,
with additional quantization. `--max-storage-gb` / `--reserve-gb` protect the data
root as in downloads. Teacher weights (~1.4 GB) use the separate Hugging Face cache,
outside that root budget, and are downloaded only when uncached inference is needed.
