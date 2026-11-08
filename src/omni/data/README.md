# Generate depth and detection datasets

For a complete COCO training-data, DA3 labeling and held-out evaluation workflow,
see the [full depth runbook](../depth/training/FULL_RUN.md).

`omni.data` is the complete path from public source images to
immutable training and evaluation datasets. It implements the five-layer data
root:

```text
raw/ -> selections/ -> labels/ -> datasets/ -> runs/
```

- `raw/` holds every upstream byte once, verified and immutable.
- `selections/` records deterministic image subsets.
- `labels/` holds resumable teacher pseudo-depth targets and optional derived labels.
- `datasets/` holds standard detection, depth, and zero/few-shot detection datasets.
- `runs/` holds training and evaluation outputs.

The same COCO and Open Images sources and selections serve the depth and detection
pipelines. Dataset assets are relative symlinks by default; `--storage copy` makes
physical copies instead.

```text
omni data fetch / label-depth / prepare / migrate     (CLI: cli.py)
        |              |              |          |
   fetch.py      pseudo_labels.py  collection.py  migrate.py
   subset.py     label_session.py  collection_rows.py  detection.py
   transfer.py   teacher.py        prepare.py    taxonomy.py / fsod.py
        |              |              |          |
  raw/<ds>/<ver>/  labels/depth/   datasets/depth/  datasets/detection/
  selections/...   <name>/         <name>/          <name>/
```

`data/__init__.py` exports the Python API lazily; importing the package never
imports torch, OpenCV, h5py or scipy.

| Module | Responsibility |
|---|---|
| `sources.py` | Dataset catalog, source URLs, raw versions, licences and selection profiles |
| `catalog.py` | One verified record per raw source file |
| `transfer.py` | Resumable HTTP downloads, byte ranges, receipts and budgets |
| `subset.py` | `FetchJob`, `SubsetWriter`, selection names and deterministic row sampling |
| `fetch.py` | Per-dataset fetchers for COCO/LVIS/DA-2K and dispatch |
| `openimages.py` | Open Images V7 RGB images plus the raw boxable CSVs |
| `diode.py` | DIODE validation inventory, selection and extraction |
| `nyuv2.py` | NYUv2 official test preparation via HDF5 byte ranges |
| `kitti.py` | KITTI Eigen raw and improved ground-truth preparation |
| `teacher.py` | Pinned DA3MONO-LARGE preprocessing, inference and provenance |
| `pseudo_labels.py` | Label recipe, manifest and `generate_labels` entry point |
| `label_session.py` | Resumable label cache scan, batching and checkpointing |
| `prepare.py` | Resolves depth selections and chains `--auto-label` before collection build |
| `collection.py` | Joins COCO annotations, labels and held-out manifests; publishes `datasets/depth/` |
| `collection_rows.py` | Per-row join of COCO annotations with pseudo-depth labels |
| `detection.py` | Extracts normalized native detection boxes |
| `standard.py` | Builds supervised COCO-format split datasets |
| `layout.py` | Publishes split assets and integrity receipts atomically |
| `taxonomy.py` | Open Images -> COCO synonyms, blocklist and class split |
| `fsod.py` | Builds zero-shot (`zsd`) and few-shot (`fsod`) detection datasets |
| `migrate.py` | One-time legacy-root relocation and path rewrite |
| `cli.py` | `omni data` subcommands: fetch, label-depth, prepare, status, verify, migrate |

Loading and verifying a collection for training is in
[`../depth/training/build.py`](../depth/training/build.py) (`build_datasets`, `verify_datasets`); see
[the depth-training README](../depth/README.md#load-and-verify).

## Quick start

Install the project and the teacher core, then review source terms (the Apache-2.0
teacher license does not grant rights to the images):

```bash
python -m pip install -e '.[pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni data list
```

1. **Select and download** seeded COCO and Open Images subsets. The dev subset
   excludes the train images. Use `--dry-run` first; downloads are capped by
   `--max-transfer-gb`.

   ```bash
   omni data fetch coco --split train --role train --max-images 3500 --seed 42 --dry-run
   omni data fetch coco --split train --role train --max-images 3500 --seed 42 --accept-terms
   omni data fetch coco --split train --role dev --max-images 300 --seed 42 \
     --exclude-selection coco/train-train-3500-seed42 --accept-terms
   omni data fetch openimages --split train --role train --max-images 5000 --seed 42 --accept-terms
   omni data status
   ```

   Selections live at `selections/<dataset>/<name>/manifest.json`. Every command
   accepts the name (`coco/train-train-3500-seed42`) or a full path. The dev name
   includes an exclusion hash; use the name printed by fetch. Resuming reuses
   verified files.

2. **Build the depth dataset with `--auto-label`.** It computes the union of the
   train, val and extra selections, hashes the recipe, reuses
   `labels/depth/pilot-v3/` when it matches, and otherwise runs the teacher. The
   incomplete label caches can be resumed. The final dataset is published only
   after preparation checks pass.

   ```bash
   omni data prepare depth --name pilot-v3 --auto-label \
     --train-selection coco/train-train-3500-seed42 \
     --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
     --extra-selection openimages/train-train-5000-seed42
   omni data verify
   ```

   `--label-set NAME` joins an existing matching label set under another dataset name.

3. **Train** with `omni train depth --collection pilot-v3` (see the
   [training guide](../depth/training/README.md)).

Detection datasets reuse the same selections and never load a teacher:

```bash
# Standard supervised COCO-format dataset; validation is explicit here.
omni data prepare standard --name coco-detection \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --storage symlink

# Targeted novel-class selection.
omni data fetch openimages --split train --role train --max-images 2000 --seed 42 \
  --name train-novel-2000-seed42 \
  --require-classes configs/novel-classes.txt --accept-terms

# Zero-shot dataset.
omni data prepare detection --protocol zsd --name oi-coco-zsd \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --min-instances 20

# Few-shot datasets share the same boxes; only the shot count differs.
omni data prepare detection --protocol fsod --name oi-coco-5shot \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --min-instances 20 --shots 5 --seed 42
```

Detection preparation reads source annotations and writes
`datasets/detection/<name>/`. Few-shot preparation
enforces exactly `K` support images per novel class and disjoint support/query
images.

The Python equivalents take frozen configs:

```python
from omni.data.collection import CollectionConfig, prepare_collection
from omni.data.label_config import LabelConfig
from omni.data.prepare import prepare_depth

prepare_depth(
    CollectionConfig(
        root=root,
        name="pilot-v3",
        train_manifest=train_manifest,
        val_manifest=dev_manifest,
        label_set="pilot-v3",
    ),
    auto_label=True,
    label_options=LabelConfig(root=root, manifests=(), dry_run=True),
)
prepare_collection(
    CollectionConfig(
        root=root,
        name="pilot-v3",
        train_manifest=train_manifest,
        val_manifest=dev_manifest,
        label_set="pilot-v3",
        eval_manifests=(benchmark_manifest,),
        dry_run=True,
    )
)
```

## Outputs

```text
$OMNI_DATA_HOME/
├── raw/<dataset>/<raw_version>/            upstream bytes + catalog.json
├── selections/<dataset>/<name>/manifest.json
├── labels/depth/<name>/manifest.json       label index
├── labels/depth/<name>/recipe.json         content hash, inputs and teacher
├── labels/depth/<name>/labels/*.npz        per-image labels
├── labels/detection/<selection>/           boxes.jsonl + classes.json
├── datasets/<task>/<name>/                 dataset.json and asset receipt
│   ├── train/                              images and COCO annotations when available
│   ├── valid/                              validation images and annotations
│   └── test/                               optional test images and annotations
└── runs/<task>/<name>/                     checkpoints and history
```

RF-DETR calls its validation folder `valid/` and expects
`_annotations.coco.json` inside each annotated split. Depth targets and zero-shot
protocol metadata are Omni extensions. Linked datasets depend on their source
files; copied datasets contain independent assets. Existing outputs are never
overwritten.

For `--storage copy`, preparation reports the estimated physical payload and checks
available filesystem space, but does not reserve it or apply a separate dataset-copy
quota. DA3 label-generation storage limits apply to the label cache independently.

## Migrating a legacy root

`omni data migrate` relocates the old flat tree (`downloads/`, `images/`,
`manifests/`, `derived/depth/`, `collections/`, `runs/<name>`) into the five
layers and rewrites root-relative path values in selection and label manifests,
`collection.json`, `train/val/extra.jsonl`, `evaluation.json` and `.omni.json`
receipts. Manifest keys and numeric recipes do not change.

This command moves the old layered records; it does **not** convert an old
index-only collection or detection dataset to the current split-folder format.
Create a new dataset from the migrated selections and labels instead.

```bash
# Inspect every move and rewrite first; nothing is changed.
omni data migrate --root "$OMNI_DATA_HOME" --dry-run \
  --label-map b122a666a414386a=pilot-v3

# Apply it; rewritten originals are copied to .migrate-backup-<utc>/.
omni data migrate --root "$OMNI_DATA_HOME" \
  --label-map b122a666a414386a=pilot-v3
omni data verify
```

Moves whose source is absent are skipped. A non-empty destination is never
overwritten. Without `--label-map`, `da3mono-<hash>` becomes
`labels/depth/legacy-<hash[:8]>`. Keep the backup until `omni data verify` passes.

## Safety rules

- Train/dev inputs must be COCO/LVIS train-source selections with roles `train` or `dev`.
  Benchmark splits are rejected for training labels and never pseudo-labeled.
- Train/val overlap by image key or identical RGB bytes is rejected.
- Dense benchmark ground truth is never used to label or select a training sample.
- Teacher outputs are relative inverse depth, not metric depth or per-image normalized.

## Recipe identity and existing pilot

A named label set lives at `labels/depth/<name>/` and records its full recipe in
`recipe.json`: content hash, input selections, teacher and model/code revisions,
resolution, grid size, storage dtype and precision. The hash includes the SHA-256
of `pseudo_labels.py` and `teacher.py`, so any edit to those files, even a
refactor, makes an existing name stale. `prepare --auto-label` reuses a matching
set and fails with a clear stale-recipe message rather than silently reusing it.

The legacy pilot recipe (`da3mono-b122a666a414386a`) predates this package move.
`omni data migrate --label-map b122a666a414386a=pilot-v3` moves it to
`labels/depth/pilot-v3/` and rewrites the collections that reference it. Without
a map, the migration uses `legacy-<hash[:8]>`.

## Reference

## Download CLI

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
`selections/<dataset>/<split>-<role>-<count-or-full>-seed<seed>/manifest.json`
(with an additional exclusion fingerprint when needed; `--name` overrides the
generated tag). Records contain exact IDs,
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
  --exclude-selection lvis/val-eval-full-seed42 \
  --accept-terms
```

This is exact image-key exclusion, **not** near-duplicate detection. Class-disjoint
zero/few-shot detection datasets are built separately with
`omni data prepare detection`. Smoke subsets check pipeline correctness;
do not tune on them and then claim independent full-benchmark evaluation.
Selecting a dataset does not remove exposure already present in pretrained
base/teacher checkpoints.

`--accept-terms` records acknowledgment of source terms; it does **not** certify
commercial clearance, filter individual image licenses, or relicense the data.
Source data keeps its own terms regardless of the code/model release license.
In particular, this initial CLI does not yet build a license-filtered training set.

## DA3 pseudo-label generation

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
omni data label-depth --name pilot-v3 --manifest \
  "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json \
  "$OMNI_DATA_HOME"/selections/coco/train-dev-300-seed42-excl-bbb0bbf6/manifest.json \
  --dry-run

# First test 20 training images.
omni data label-depth --name pilot-smoke --manifest \
  "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json \
  --max-images 20 --batch-size 2 --workers 4

# Then generate all 3,500 training + 300 development labels.
omni data label-depth --name pilot-v3 --manifest \
  "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json \
  "$OMNI_DATA_HOME"/selections/coco/train-dev-300-seed42-excl-bbb0bbf6/manifest.json \
  --batch-size 2 --workers 4 --write-workers 2 --prefetch 16

# Includes named label manifests as well as original downloaded data.
omni data verify
```

Only completed **COCO/LVIS/Open Images `train` source splits with `train`/`dev` roles** are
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

Labels and a training index are written to `labels/depth/<name>/` (or the
legacy `derived/depth/da3mono-<recipe-hash>/` when `--name` is omitted). Each
uncompressed `.npz` contains:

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

## Depth dataset preparation

`omni data prepare depth` joins source images, available COCO annotations and DA3
targets by **image identity**, not file order. Explicit train and development
selections become `train/` and `valid/`; alternatively `--val-fraction` creates
a seeded split from the train selection. Native depth benchmarks stay separate.

From the repository root, for the current pilot:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

omni data prepare depth --name omni-pilot-v1 \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --label-set pilot-v3 --dry-run
```

Remove `--dry-run` to publish the collection. Add `--auto-label` to generate
missing labels for the train/val/extra union first. Choose a **single complete
full-selection** label set, not a smoke run; the program never guesses between
teacher recipes. You can pass `--root ./omni-depth-pilot` instead of setting
`OMNI_DATA_HOME`.

```text
datasets/depth/omni-pilot-v1/
├── dataset.json        # Task, split counts, DA3 recipe and references
├── _omni_assets.json   # Asset checksums and storage mode
├── taxonomy.json       # Original COCO taxonomy when available
├── train/              # Images, depth.jsonl, depth/*.npz and available COCO annotations
├── valid/              # Validation images and labels
├── test/               # Optional explicit non-benchmark test selection
├── evaluation.json     # Optional separate pinned held-out benchmark bundle
└── report.json         # Coverage and overlap report
```

Dataset asset paths are relative to the dataset directory. Relative symlinks work
when the entire data root is moved together; `--storage copy` makes the dataset's
training assets independent of the source root. Optional pinned benchmark manifests
remain separate from the dataset. Extra depth-only training images are excluded
from the COCO image list, so unknown annotations are not treated as negatives.

### Open Images as an extra corpus

```bash
omni data fetch openimages --split train --max-images 25000 --role train \
  --name openimages-depth-25000 --accept-terms --max-transfer-gb 40
omni data prepare depth --name omni-pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --extra-selection openimages/openimages-depth-25000
```

- The fetch pulls the image list, the boxable box CSV and the class names in one
  job into `raw/openimages/v7/`. Depth collections only join the selected RGB
  images, so Open Images rows carry depth targets only and never enter the COCO
  taxonomy. Detection datasets read the same raw CSVs to extract their own boxes.
- The per-image CC licence is recorded on every sample and aggregated in
  `manifest["licenses"]`. This project does **not** filter on it.
- Rows with a recorded `Rotation` other than `0`/`nan` are skipped, because the
  stored pixels and the box coordinates would otherwise disagree.
- Selection is hash-ordered by seed, so raising `--max-images` keeps every
  previously chosen image and reuses its downloaded bytes.

### Detection datasets (zero-shot and few-shot)

Detection preparation reads the same selections and raw CSVs, normalizes native
boxes, and assembles `datasets/detection/<name>/`. It never loads the depth teacher.

```bash
omni data prepare detection --protocol zsd --name oi-coco-zsd \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --min-instances 20

omni data prepare detection --protocol fsod --name oi-coco-5shot \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --min-instances 20 --shots 5 --seed 42
```

`--class-split auto` derives the base/novel split from the novel selection,
`--min-instances` and the curated synonym/blocklist taxonomy. Pass a JSON file to
pin a split. Base data supplies train and validation; novel data is reserved for
evaluation. Few-shot datasets additionally record disjoint support/query subsets.
Use the Omni evaluator for novel classes: an ordinary RF-DETR COCO test loader
uses the training-class mapping and cannot evaluate an unseen class bank.

### Scaling out

A 25,000-image corpus is dominated by per-image latency on both sides, so fetch
and labeling scale out independently. Selection, recipe identity and manifest
format are unchanged; only wall time is.

**Parallel downloads**

```bash
omni data fetch openimages --split train --max-images 25000 --role train \
  --accept-terms --download-workers 32 --checkpoint-every 500 --max-transfer-gb 40
```

- `--download-workers N` (default `8`) downloads per-image RGB assets with a
  thread pool. This is concurrency, not request batching: each image is still one
  HTTP request, so a larger pool does not reduce the request count.
- `--checkpoint-every N` (default `500`) writes the manifest every N completed
  images, so a long fetch shows progress and survives a crash. Cached receipts
  mean a rerun re-downloads nothing.
- Per-image requests retry 5 times; whole-file downloads still retry 3 times.
- The three Open Images metadata CSVs (image list, boxes, class names) are single
  whole-file downloads and stay sequential.
- `Budget` accounting is thread-safe, so `--max-transfer-gb` and
  `--max-storage-gb` remain exact under concurrency.
- Transfer is latency-bound (~150-300 ms per image to S3), so wall time is
  roughly `images × 0.2 s / workers`. Measure the first 200 images before
  committing to 25,000. If the per-image cost is dominated by the TLS handshake
  rather than the body, connection reuse (keep-alive / HTTP-2) is the next lever,
  not more threads.

**Multiple DA3 instances**

```bash
omni data label-depth --name openimages-depth-25000 \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-depth-25000/manifest.json \
  --devices 0,1,2,3 --batch-size 2 --process-res 504 --label-size 504 \
  --storage-dtype float16 --max-storage-gb 60
```

- `--devices 0,1,2,3` runs one child process per CUDA device; `--devices` and
  `--device` are mutually exclusive. Each child gets its own
  `CUDA_VISIBLE_DEVICES`. This is a subprocess fan-out, not `multiprocessing`,
  because CUDA cannot be initialised before `fork()`.
- Work is sharded deterministically by `sha256(image_key) % N`. The shard count
  and rank are **excluded from the recipe hash**, so every rank computes the same
  `labels/depth/<name>/` directory. Sharding the row list instead would produce N
  incompatible directories.
- The parent holds the root write lock for the whole run and pre-downloads the
  teacher weights once, so N children do not race the same 1.4 GB Hugging Face
  download.
- Each rank writes `manifest.part<rank>.json`; the parent then scans the cache
  over all rows and publishes the final `manifest.json`. If any row is still
  unlabelled the parent fails loudly and publishes nothing — rerun the
  incomplete rank(s) and the cached labels are reused.
- The storage cap is divided by dividing only the *headroom* above files already
  in the root, not the whole `--max-storage-gb`. N ranks each enforcing the full
  cap would otherwise allow N× the limit.
- `--shards N --shard-rank i` (plus the hidden `--no-lock`) are available for
  schedulers that launch one job per GPU themselves (SLURM, Ray, Kubernetes)
  instead of the local `--devices` fan-out.
- `--checkpoint-every N` (default `50`) bounds how often the manifest is
  rewritten; every checkpoint serializes the full row list, so a 25,000-image run
  should raise it (for example to `500`).
- `--dry-run` with `--devices` prints the per-rank image counts before any GPU
  time is spent.
- Deterministic shards mean a crashed rank leaves a hole until that rank is
  rerun. There is no work queue and no mid-run GPU addition; stragglers are
  accepted.

**Freeze the code first**

The recipe hash covers `pseudo_labels.py` and `teacher.py` (see
[Recipe identity](#recipe-identity-and-existing-pilot)). Editing either file
mid-run makes an existing label-set name stale and requires a new `--name`, which
relabels everything — at 25,000 images that is expensive. Freeze the code for the
whole run, on every rank.

**Runbook**

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# 0. Measure, do not assume: 200 images, one GPU, note images/s.
omni data fetch openimages --split train --max-images 200 --role train \
  --name openimages-measure --accept-terms --download-workers 16
omni data label-depth --name openimages-measure \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-measure/manifest.json \
  --process-res 504 --label-size 504 --storage-dtype float16 --max-images 200

# 1. Full fetch: parallel, resumable, selection-preserving.
omni data fetch openimages --split train --max-images 25000 --role train \
  --name openimages-depth-25000 --accept-terms --download-workers 32 --max-transfer-gb 40

# 2. Label across all GPUs: one recipe, four ranks, one merged manifest.
omni data label-depth --name openimages-depth-25000 \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-depth-25000/manifest.json \
  --devices 0,1,2,3 --batch-size 2 --process-res 504 --label-size 504 \
  --storage-dtype float16 --max-storage-gb 60

# 3. Collection, then train. Auto-label reuses the full label set.
omni data prepare depth --name omni-pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --extra-selection openimages/openimages-depth-25000
```

Labeling wall time is `ceil(images / GPUs) / rate + merge`, where `rate` is the
measured images/s per GPU from step 0 — do not guess it.

**Disk**

- 25,000 images need ≈ 6 GB of RGB plus ≈ 19 GB of labels at 504²/float16. Four
  ranks writing concurrently is ~15 MB/s at 20 img/s, so storage throughput is
  not the bottleneck.

Preparation checks **all selected RGB/depth and annotation SHA256 checksums**, actual
RGB/label dimensions, validity masks, COCO image/annotation relationships, and
pose/instance identities. It rejects missing/duplicate depth labels, wrong source
roles, benchmarks, overlapping image keys, and identical RGB bytes across train/val.
Extra unused teacher labels are counted in the report. Images with less than 10%
valid depth are listed but **retained**, not silently filtered or replaced.

Publication is atomic and requires a new dataset name; existing dataset directories
are never overwritten. DA3 label caches are independently resumable and can be
reused. `omni data status` lists datasets and `omni data verify` rehashes their
published assets alongside downloaded data.

### Pin the full held-out suite separately

After the full downloads, create a **new immutable collection** with the same
training/validation selections and a separate evaluation bundle:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni data prepare depth --name omni-pilot-v2 \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --label-set pilot-v3 \
  --eval-selection eval/da2k-full eval/diode-full \
                   eval/nyuv2-full eval/kitti-eigen_benchmark-full
```

The additional `evaluation.json` pins **1,033 DA-2K + 771 DIODE + 654 NYUv2 + 652
improved KITTI images** (3,110 benchmark image records), with manifest checksums,
counts, split names and full-benchmark flags. **None are added to train/val.** The
builder rejects held-out/train overlap by image key **or identical RGB bytes**.
The previous `omni-pilot-v1`, its splits and earlier results remain untouched.

Use the pinned bundle rather than discovering manifests again:

```bash
omni eval depth --root "$OMNI_DATA_HOME" \
  --collection omni-pilot-v2 \
  --allow-untrained --variant seg-nano --precision fp32 --device cuda \
  --output ./runs/depth/depth-baseline-full-seg-nano-fp32-v2
```

## Task-aware PyTorch loader

Loading is implemented in `training/depth/dataset.py`; it is included here because it reads
the collections this package creates.

```python
from torch.utils.data import DataLoader
from omni.depth.training.dataset import OmniDataset

dataset = OmniDataset(
    "omni-depth-pilot/datasets/depth/omni-pilot-v1",
    split="train",  # "val" for the fixed development partition
    tasks=("depth", "pose"),  # Available: boxes, masks, pose, depth
    image_size=312,  # Square; or (height, width); None = native RGB
    horizontal_flip=0.5,  # Train only; defaults to 0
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
    dataset.set_epoch(epoch)  # Before creating this epoch's worker iterator
    for batch in loader:  # List of per-image dictionaries, not padded targets
        rgb = batch[0]["image"]  # Float32 RGB [3,H,W], [0,1]; NOT model-normalized
        depth = batch[0]["targets"]["depth"]
        inverse_depth = depth["inverse_depth"]  # [H,W], larger=nearer, invalid=0
        valid_mask = depth["valid_mask"]  # Bool [H,W]; use in the loss
        pose = batch[0]["targets"]["pose"]
        break  # Example only; no training loop/loss implemented here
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

CPU-only dataset regression tests (no weights/downloads):

```bash
python -m pytest tests/depth_training -q
```
