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

For training, use `omni train depth`, which optimizes only `model.depth_head` while the
entire base stays frozen and in eval mode. The default `da-adapt` recipe combines a
trimmed scale-shift-invariant loss, multi-scale gradient matching, a sampled ordinal
term and a positive-scale guard that matches held-out evaluation. Checkpoints are
selected on collection validation loss and stored as schema-1 eval checkpoints.
Benchmark images are never training rows, and NYUv2/KITTI/DA-2K/DIODE never select a
checkpoint.

```bash
omni train depth --self-check
omni train depth --dry-run --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2"
omni train depth --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2" \
  --output runs/depth-nano --config configs/depth/da-adapt.yaml
omni eval compare --student runs/depth-nano-eval --teacher runs/da3-teacher-eval \
  --output runs/teacher-gap.json
```

Training supports resume, EMA checkpoints, validation diagnostics and coverage-aware
teacher-gap reports. See [docs/training.md](docs/training.md) for the protocol,
loss semantics, T4 memory guidance and verification. Decoder weights can also be
saved/loaded with `model.depth_head.state_dict()` / `load_state_dict()`; the base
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
**NYUv2's official 654-image test split**, and **KITTI Eigen** with either original
697-frame raw LiDAR or improved 652-frame ground truth.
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
| KITTI improved | `eigen_benchmark` | Explicit selection | Selected RGB and official accumulated-LiDAR GT PNGs; not the whole 14 GB annotated archive |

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
omni data fetch diode --split val --full --role eval --accept-terms
omni data fetch kitti --split eigen_benchmark --full --role eval --accept-terms
# Optional legacy comparison, separate targets/manifests:
# omni data fetch kitti --split eigen --full --role eval --accept-terms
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

The separate **652-frame `eigen_benchmark`** implementation pins its own test list
and retrieves official **accumulated-LiDAR ground-truth PNGs** from the annotated
KITTI archive by byte ranges. It retains the native uint16 PNG, decodes depth to
float32 meters using **PNG value / 256**, and marks zero invalid. RGB files are
shared with the raw implementation where identities match; depth targets live in
separate directories. No raw LiDAR reprojection or whole-archive download is used
for improved targets. This is a public evaluation split, **not** the KITTI server's
hidden test set. Original 50-image subsets are not overwritten.

KITTI results are comparable only when the split, target-generation
recipe, crop, valid range and alignment match the baseline. Neither new backend
applies evaluation crops, depth clipping, resizing or per-image alignment; those
belong in the evaluator. Small subsets are debugging selections, not official
benchmark scores. Both backends remain evaluation-only under project policy.

**DIODE completeness:** the official validation archive contains **771 complete
RGB/depth/mask triples (325 indoor, 446 outdoor)**. The pinned devkit JSON enumerates
only 612. `--full` now inventories the checksum-verified native archive, includes all
159 previously unindexed images, and requires the official counts. Existing small
subsets keep their original deterministic devkit selection; full manifests record
the discrepancy and native-archive provenance.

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

## Unified train/validation collection

After generating depth labels, `omni data prepare` joins existing COCO images,
instance annotations, person keypoints and DA3 targets by **image identity**, not
file order. It writes indexes only: no images/labels are copied, moved, relabeled
or split again. The existing 3,500-image training selection remains training; the
300-image development selection becomes validation. Native depth benchmarks stay
outside both partitions.

From the repository root, for the current pilot:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

omni data prepare --name omni-pilot-v1 \
  --train-manifest "$OMNI_DATA_HOME"/manifests/coco-train-train-3500*/manifest.json \
  --val-manifest "$OMNI_DATA_HOME"/manifests/coco-train-dev-300-seed42/manifest.json \
  --depth-manifest "$OMNI_DATA_HOME"/derived/depth/da3mono-b122a666a414386a/manifest.json \
  --dry-run
```

Remove `--dry-run` to publish the collection. Replace the depth recipe directory
if your run generated another recipe. Choose a **single complete full-selection
manifest**, not a smoke run; the program never guesses between teacher recipes.
You can pass `--root ./omni-depth-pilot` instead of setting `OMNI_DATA_HOME`.

```text
collections/omni-pilot-v1/
├── collection.json     # Version, conventions, pinned input hashes and teacher recipe
├── taxonomy.json       # Original COCO categories, contiguous label mapping, pose skeleton
├── train.jsonl         # One joined record per training image
├── val.jsonl           # One joined record per validation image
└── report.json         # Coverage, overlap checks and low-depth-coverage warnings
```

Paths in these files are relative to the **data root**, not the collection directory.
You can move the entire root to Kaggle without editing paths. Native COCO JSON
annotations remain authoritative and usable by official evaluators; image records
reference their image IDs and annotation sets. Stable annotation IDs also link
person pose to the corresponding box/mask. Category IDs are kept in the COCO
namespace; the contiguous model-label mapping is explicitly recorded, not silently
substituted for upstream RF-DETR's own label convention.

Preparation checks **all selected RGB/depth and annotation SHA256 checksums**, actual
RGB/label dimensions, validity masks, COCO image/annotation relationships, and
pose/instance identities. It rejects missing/duplicate depth labels, wrong source
roles, benchmarks, overlapping image keys, and identical RGB bytes across train/val.
Extra unused teacher labels are counted in the report. Images with less than 10%
valid depth are listed but **retained**, not silently filtered or replaced.

Publication is atomic. Repeating an identical preparation verifies and reuses the
existing files; changed inputs, builder code or existing output contents require
a different `--name`. No force-overwrite option is provided. `omni data status`
lists collections and `omni data verify` verifies collection indexes, pinned inputs,
annotations and referenced assets alongside downloaded data.

### Pin the full held-out suite separately

After the full downloads, create a **new immutable collection** with the same
training/validation selections and a separate evaluation bundle:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni data prepare --name omni-pilot-v2 \
  --train-manifest "$OMNI_DATA_HOME"/manifests/coco-train-train-3500*/manifest.json \
  --val-manifest "$OMNI_DATA_HOME"/manifests/coco-train-dev-300-seed42/manifest.json \
  --depth-manifest "$OMNI_DATA_HOME"/derived/depth/da3mono-b122a666a414386a/manifest.json \
  --eval-manifest \
    "$OMNI_DATA_HOME"/manifests/da2k-test-eval-full-seed42/manifest.json \
    "$OMNI_DATA_HOME"/manifests/diode-val-eval-full-seed42/manifest.json \
    "$OMNI_DATA_HOME"/manifests/nyuv2-test-eval-full-seed42/manifest.json \
    "$OMNI_DATA_HOME"/manifests/kitti-eigen_benchmark-eval-full-seed42/manifest.json
```

The additional `evaluation.json` pins **1,033 DA-2K + 771 DIODE + 654 NYUv2 + 652
improved KITTI images** (3,110 benchmark image records), with manifest checksums,
counts, split names and full-benchmark flags. **None are added to train/val.** The
builder rejects held-out/train overlap by image key **or identical RGB bytes**.
The previous `omni-pilot-v1`, its splits and earlier results remain untouched.

Use the pinned bundle rather than discovering manifests again:

```bash
omni eval depth --root "$OMNI_DATA_HOME" \
  --collection "$OMNI_DATA_HOME"/collections/omni-pilot-v2 \
  --allow-untrained --variant seg-nano --precision fp32 --device cuda \
  --output ./runs/depth-baseline-full-seg-nano-fp32-v2
```

### Task-aware PyTorch loader

```python
from torch.utils.data import DataLoader
from omni import OmniDataset

dataset = OmniDataset(
    "omni-depth-pilot/collections/omni-pilot-v1",
    split="train",                 # "val" for the fixed development partition
    tasks=("depth", "pose"),       # Available: boxes, masks, pose, depth
    image_size=312,                 # Square; or (height, width); None = native RGB
    horizontal_flip=0.5,            # Train only; defaults to 0
    seed=42,
)
loader = DataLoader(
    dataset,
    batch_size=2,
    num_workers=4,
    collate_fn=OmniDataset.collate_fn,
    persistent_workers=False,
)

for epoch in range(2):
    dataset.set_epoch(epoch)        # Before creating this epoch's worker iterator
    for batch in loader:           # List of per-image dictionaries, not padded targets
        rgb = batch[0]["image"]    # Float32 RGB [3,H,W], [0,1]; NOT model-normalized
        depth = batch[0]["targets"]["depth"]
        inverse_depth = depth["inverse_depth"]  # [H,W], larger=nearer, invalid=0
        valid_mask = depth["valid_mask"]        # Bool [H,W]; use in the loss
        pose = batch[0]["targets"]["pose"]
        break                      # Example only; no training loop/loss implemented here
```

The loader verifies index/taxonomy/requested annotation checksums at construction;
run `omni data verify` for full payload integrity. It reads no depth arrays when
depth is not requested and parses no instance/keypoint annotation files for
depth-only loading. Masks require `pycocotools` (`pip install -e '.[train]'`);
boxes, pose and depth do not. Requesting `masks` also returns their instance boxes.

All requested targets share a **full-image resize and horizontal flip**, without
cropping. Depth is valid-weighted bilinearly resampled to the RGB output grid;
unsupported boundaries are invalidated. Masks use nearest-neighbor resize.
Keypoint flipping swaps left/right joints and preserves visibility 0/1/2, with
unlabeled coordinates kept at zero. Flips are reproducible by seed/epoch/sample,
independent of worker order. Persistent worker copies do not receive `set_epoch`
updates; leave `persistent_workers=False` for epoch-dependent augmentation.

Returned targets include:

- `instances`: absolute **xyxy** boxes, original `category_ids`, zero-based contiguous
  `labels`, stable `annotation_ids`, `area`, `iscrowd` and supervision state; optional
  boolean `[N,H,W]` masks and per-instance `valid_masks`.
- `pose`: the same instance metadata plus `[N,17,3]` xyv keypoints and a boolean
  `valid_keypoints` mask. Rows with no labeled joints are preserved, not interpreted
  as negative person examples.
- `depth`: relative inverse depth, validity mask, pseudo-supervision marker and
  source valid fraction. These targets are **not metric depth**.

Crowd flags and supervision validity are not automatically discarded: the training
loss must apply the appropriate ignore policy. Model-specific normalization,
losses, training loops, and visual/text support-query episode sampling are separate
work. The indexes retain the instance/category references needed for those episodes.
Teacher-label validation measures teacher agreement; independent accuracy still
requires the held-out benchmark protocols.

CPU-only collection/loader regression tests (no weights/downloads):

```bash
python -m unittest discover -s tests -v
```

## Held-out depth evaluation

`omni eval depth` evaluates **relative inverse depth**, independently of COCO
pseudo-label validation. It does not train a model or select a checkpoint. Default
inputs are completed eval-role manifests for DA-2K, DIODE validation, NYUv2 test
and **KITTI improved Eigen-652**. Full selections contain **1,033 DA-2K images
(2,068 pairs), 771 DIODE, 654 NYUv2 and 652 KITTI**. Earlier 50-image subsets are
preserved. Outputs always record selected/manifest/full counts.

### Commands

```bash
# Offline preflight: verify selected input SHA256 hashes, native geometry and pairs.
# No torch/model import, model download or output writes.
omni eval depth --root ./omni-depth-pilot --model da3 \
  --output ./runs/depth-eval-preflight --dry-run

# Explicit UNTRAINED baseline: RF-DETR Seg Nano + transferred DA-V2 Small decoder.
# Start with --max-images 2 for a smoke test; omit it to use every downloaded sample.
omni eval depth --root ./omni-depth-pilot --variant seg-nano \
  --allow-untrained --precision fp32 --device cuda \
  --output ./runs/depth-baseline-full-seg-nano-fp32-v2

# Same evaluation protocol, pinned Apache DA3MONO-LARGE teacher quality reference.
# Requires the minimal DA3 installation documented above.
omni eval depth --root ./omni-depth-pilot --model da3 \
  --precision fp32 --device cuda --output ./runs/depth-teacher-da3-fp32-v1

# Future trained head: use its matching base variant/checkpoint.
omni eval depth --root ./omni-depth-pilot --variant seg-nano \
  --checkpoint ./runs/depth-pilot/best.pt \
  --output ./runs/depth-trained-evaluation-v1
```

All six Seg variants are accepted. `--random-head --allow-untrained` is an explicit
random-decoder ablation. Neither random nor transferred initialization is a head
trained on RF-DETR features. No trained checkpoint or training loop is supplied yet.

`--benchmarks da2k nyuv2` selects tasks; `--manifest path1 path2` disambiguates roots
with multiple selections of a requested benchmark. Without an explicit selection,
one complete full-size manifest is preferred over preserved subsets; any remaining
ambiguity is rejected. `--collection` uses pinned bundle checksums instead of
discovery and cannot be combined with `--manifest`. `--max-images N` uses a deterministic image-key-sorted limit
**per benchmark** and marks counts/full-benchmark status accordingly. It never
modifies source manifests or assets. Each run requires a **new output directory**;
existing runs are not overwritten or resumed.

### Pinned evaluation protocol

The default saved protocol is **`omni-relative-depth-v2-improved-kitti`**. The
legacy `--kitti-split eigen` track retains `omni-relative-depth-v1`. These are
explicit project protocols, not a claim of reproducing every published setting.

- **DA-2K:** zero-based native `[row,column]` point indices; larger inverse depth
  means closer. Strict ordering is correct; exact ties count as incorrect. Aggregate
  by total correct pairs / total pairs, not the unweighted average of image accuracies.
  Coordinate semantics follow the pinned upstream DA-2K documentation.
- **Dense benchmarks:** resize inverse depth to native RGB/GT geometry, using
  bilinear interpolation with `align_corners=False`. Compute masks from **GT only**:
  native validity, finite depth, declared depth range and crop. Never drop pixels
  because the model considers them sky/low confidence.
- Fit **per-image affine inverse depth** in float64 using centered least squares:
  `scale * predicted_inverse + shift` fits `1 / gt_depth`. At least 16 GT-valid
  pixels and a positive scale are required. Constant/near-constant or reversed-order
  fits fail explicitly. Clip aligned inverse to `[1/max_depth, 1/min_depth]`, then
  reciprocate. This uses ground truth for alignment: scores are **not metric-depth
  performance**.
- **NYUv2:** native 480×640 inpainted RGB-aligned targets; exclusive depth range
  `(0.001, 10)` meters; crop `[45:471, 41:601]`. `--nyuv2-crop none` creates a
  separately recorded setting, not a comparable standard-crop result.
- **KITTI:** default `--kitti-split eigen_benchmark` uses official improved
  Eigen-652 **accumulated-LiDAR camera-z PNG/256** targets, with **no crop** by
  default. `--kitti-split eigen` selects original Eigen-697 **raw forward-x** GT,
  defaulting to Garg crop. Both use exclusive range `(0.001, 80)` meters.
  `--kitti-crop` explicitly overrides the crop; constants and rounding are saved.
  Never pool or directly compare scores across these two GT protocols. This is
  relative-depth evaluation on public frames, not a KITTI hidden-test submission.
- **DIODE:** native validity mask `>0`, no crop, exclusive range `(0.001, 150)` meters.
  Native target convention is retained. Indoor/outdoor results are also broken out.
- Dense metrics: **AbsRel, SqRel, RMSE, log-RMSE, log10, δ1/δ2/δ3**. Dataset scores
  are arithmetic means of per-image scores. There is no combined cross-dataset score.

Omni uses its native square input resolution, RF-DETR tensor resize/normalization,
and only the depth branch. DA3 uses its pinned full-field-of-view processor at
longest side 504 (change explicitly with `--process-res`). The teacher evaluator
uses the reciprocal of raw positive monocular depth, **without pseudo-label sky
masking or high-level batch-global sky filling**. Input resolutions may differ
between architectures and are recorded. No flip TTA is used.

Default precision is **FP32**, with TF32 disabled. CUDA FP16/BF16/auto are available
but produce separately recorded runtime settings. Inference is batch size one,
with configurable `--cpu-threads`; elapsed evaluation time includes CPU metrics,
I/O and previews and is **not a model latency benchmark**.

### Reports, failures and future checkpoints

```text
runs/<evaluation>/
├── protocol.json      # Version, exact masks/crops/ranges/alignment/aggregation
├── run.json           # Model/base/head/input/source hashes, versions and runtime
├── per_image.jsonl    # Incremental results, source assets, alignment or pair details
├── summary.json       # Dataset/domain metrics, coverage and full/subset labels
├── failures.json      # Explicit sample failure codes/messages
└── previews/          # A few RGB/prediction/GT visualizations; display-scaled only
```

NaN/Inf predictions anywhere, invalid shapes, negative inverse depth, degenerate
alignment and runtime errors do not silently disappear from averages. The command
returns nonzero on any failure. A dataset's primary `metrics` are **null** unless
all selected images succeed; `successful_only_metrics` are explicitly conditional,
alongside failure counts/coverage. `--fail-fast` stops early; reports distinguish
not-attempted images. Interruptions preserve partial reports with aborted status.

Use `--previews 0` to disable panels. `--save-predictions` additionally saves native
float32 inverse-depth NPZ files with checksums; this can require **many GB** and is
off by default. Display normalization never changes evaluation predictions.

The evaluator accepts compact head-only checkpoints constructed by:

```python
import torch
from omni.eval_depth import depth_checkpoint

# Only mark trained=True after an actual training run; metadata must be JSON-safe.
payload = depth_checkpoint(model, trained=True, metadata={"collection": "omni-pilot-v1"})
torch.save(payload, "best.pt")
```

The schema records the variant, relative-inverse-depth target, training status,
head state dict and **full base parameter/buffer fingerprint**. Loading uses
`torch.load(..., weights_only=True)`, strict head keys/shapes and an exact base
fingerprint check. Foreign/mismatched checkpoints are rejected, not transplanted.
`--base-weights` can select matching local official Seg weights. Future training
checkpoints can additionally carry optimizer/scheduler/RNG fields, but evaluation
does not apply them or replace the frozen base.

Use COCO pseudo-validation for model selection. Repeatedly adjusting a model based
on these held-out results would turn the benchmarks into development data.
