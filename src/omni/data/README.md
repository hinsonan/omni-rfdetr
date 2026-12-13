# Data (`omni.data`)

Public source images to immutable training and evaluation datasets. For the full COCO,
DA3 and held-out workflow, see [FULL_RUN.md](../depth/training/FULL_RUN.md).

```text
raw/ -> selections/ -> labels/ -> datasets/ -> runs/
```

| Layer | Contents |
|---|---|
| `raw/<dataset>/<version>/` | Upstream bytes, verified and immutable, plus `catalog.json` |
| `selections/<dataset>/<name>/manifest.json` | Deterministic image subsets |
| `labels/depth/<name>/` | DA3 pseudo-depth labels (`recipe.json`, `manifest.json`, `labels/*.npz`) |
| `labels/detection/<selection>/` | Normalized boxes and classes |
| `datasets/<task>/<name>/` | Published `standard`, `depth`, `detection` datasets |
| `runs/<task>/<name>/` | Training and evaluation outputs |

- Assets are relative symlinks by default. `--storage copy` makes physical copies.
- Importing `omni.data` never imports torch, OpenCV, h5py or scipy.

## Modules

| Module | Responsibility |
|---|---|
| `sources.py` | URLs, versions, licences, selection profiles, split names; raw-file catalog (one verified record per raw file) |
| `transfer.py` | Resumable downloads, byte ranges, receipts, budgets |
| `subset.py` | `FetchJob`, `SubsetWriter`, selection names, deterministic sampling |
| `fetch.py` | Per-dataset fetchers (COCO, LVIS, DA-2K, DIODE, NYUv2, KITTI, Open Images) and dispatch |
| `openimages.py` | Open Images V7 RGB images and boxable CSVs |
| `diode.py`, `nyuv2.py`, `kitti.py` | Benchmark inventories and extraction |
| `teacher.py` | Pinned DA3MONO-LARGE preprocessing, inference, provenance |
| `teacher_pins.py` | Pinned teacher model/revision/code identity (torch-free, shared by labels and the in-training cache) |
| `pseudo_labels.py` | Label recipe, manifest, `generate_labels` |
| `label_config.py` | `LabelConfig` recipe (kept torch-free so dry runs never import models) |
| `label_session.py` | Resumable label scan, batching, checkpoints |
| `teacher_cache.py` | Content-addressed in-training teacher cache (`CacheSpec`, entry IO, `index.json`, coverage/verify) behind `omni train depth --images` and `omni data cache` |
| `cache_fill.py` | Batched, threaded prefill of that cache for an image directory (`omni data cache fill`) |
| `image_source.py` | Torch-free image-directory scan: deterministic train/valid partition (flat or stratified by directory), split lists and manifest, threaded stat rows |
| `split_index.py` | Binary `rows.idx` beside a split: per-image size/mtime so a launch reads rows instead of statting the corpus |
| `prepare.py` | Depth selections; chains `--auto-label` before collection build |
| `collection.py`, `collection_rows.py` | Joins COCO annotations, labels and held-out manifests |
| `annotation_export.py` | Streaming filtered COCO annotation documents for published splits |
| `detection.py` | `DetectionConfig` recipe; normalized native detection boxes |
| `standard.py` | Supervised COCO-format split datasets |
| `layout.py` | Atomic publication with integrity receipts |
| `datacard.py` | `DATACARD.md` generation for depth, detection and standard datasets, from the recorded metadata |
| `taxonomy.py` | Open Images to COCO synonyms, blocklist, class split |
| `fsod.py` | Zero-shot (`zsd`) and few-shot (`fsod`) detection datasets |
| `leakage.py` | Held-out registry and leakage audit |
| `viewer/` | Read-only Gradio browser for published depth/detection datasets (`omni data view`) |
| `cli.py` | `omni data` subcommands |

Loading and verifying a depth collection for training: `omni.depth.training.build`
(`build_datasets`, `verify_datasets`). See [depth/README.md](../depth/README.md).

## Quick start

Read the source terms first. The Apache-2.0 teacher licence does not grant rights to the images.

```bash
python -m pip install -e '.[pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni data list
```

**1. Select and download.** The dev subset excludes train images. Use `--dry-run` first.

```bash
omni data fetch coco --split train --role train --max-images 3500 --seed 42 --dry-run
omni data fetch coco --split train --role train --max-images 3500 --seed 42 --accept-terms
omni data fetch coco --split train --role dev --max-images 300 --seed 42 \
  --exclude-selection coco/train-train-3500-seed42 --accept-terms
omni data fetch openimages --split train --role train --max-images 5000 --seed 42 --accept-terms
omni data status
```

- Selections live at `selections/<dataset>/<name>/manifest.json`. Use the name printed by fetch. The dev name includes an exclusion hash.
- Resuming reuses verified files.

**2. Build the depth dataset.** `--auto-label` reuses `labels/depth/<name>/` when the recipe matches, and otherwise runs the teacher. Incomplete caches resume. The dataset is published only after checks pass.

```bash
omni data prepare depth --name pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --extra-selection openimages/train-train-5000-seed42
omni data verify
```

- `--label-set NAME` joins an existing matching label set under a new dataset name.

- **3. Train.**
  - Depth has two data sources: a published collection built above (`--collection`), or a
    plain image directory (`omni train depth --images <dir> --cache <dir>.cache`), where the
    DA3 teacher runs inside training, caches its predictions, and writes the train/valid
    split beside the cache on the first scan. For a large corpus, warm that cache first
    with `omni data cache fill`, which writes the same entries without a student on the
    GPU. See [depth/training/README.md](../depth/training/README.md#two-data-sources).
    The scan also writes `rows.idx` beside the split lists (`split_index.py`); later runs
    read that index instead of statting every image. It is keyed to the image root,
    manifest and both list digests, so a regenerated list, a moved root or a portable
    manifest falls back to a fresh threaded stat, with a message saying so. The index caches
    stats, not contents: changed bytes are still caught by the run's first-use check or
    `--verify-bytes`. A default `--images` launch reuses a matching `<cache>/splits` and
    prints its directory (`Reusing split ...`); images added since the scan are not picked
    up until `--rescan` rewrites the split. An explicit `--split` is read-only and never gets
    a `rows.idx`, except when it names `<cache>/splits` itself. An image reached through a
    symlink must resolve inside the image root; point the scan at the linked store instead
    of outside the root. A non-regular file carrying an image suffix (a FIFO or socket) stops
    the scan with a non-regular-file error instead of being skipped.
  - Zero-shot / few-shot detection: see [zero_shot/README.md](../zero_shot/README.md).

### Detection datasets (zero-shot and few-shot)

```bash
# Standard supervised COCO-format dataset (validation given explicitly).
omni data prepare standard --name coco-detection \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 --storage symlink

# Novel-class selection.
omni data fetch openimages --split train --role train --max-images 2000 --seed 42 \
  --name train-novel-2000-seed42 --require-classes novel-classes.txt --accept-terms

# Zero-shot and few-shot share boxes; only the shot count differs.
omni data prepare detection --protocol zsd --name oi-coco-zsd \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 --min-instances 20
omni data prepare detection --protocol fsod --name oi-coco-5shot --shots 5 --seed 42 \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 --min-instances 20
```

- Detection never loads the depth teacher.
- `--class-split` is off by default: the split is derived from the novel selection, `--min-instances` and the taxonomy. Pass a JSON file (`base`, `novel`, optional `synonyms`, `excluded`) to pin a split.
- Base data gives train and validation. Novel data is reserved for evaluation.
- Few-shot: exactly `K` support images per novel class, and disjoint support and query images.
- Use the Omni evaluator for novel classes (see [zero_shot/README.md](../zero_shot/README.md)). An ordinary RF-DETR COCO loader uses the training-class mapping and cannot evaluate an unseen class bank.

#### Leakage checks

- `--held-out registry.json` refuses base or validation selections that contain a registry image.
- Registry format: `{"entries": [{"dataset": "coco", "image_id": "...", "sha256": "..."}]}`. `sha256` is optional and matches the file digest.
- Ids match per dataset, so a COCO id never matches an Open Images id.

```bash
omni data prepare detection --protocol zsd --name oi-coco-zsd \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --held-out registry/held-out.json

omni data audit --name oi-coco-zsd --held-out registry/held-out.json
```

`omni data audit` recomputes checks from the published `train`, `valid` and `test`
indexes and image files. It writes `reports/leakage/<name>.json` and exits non-zero on
violations:
- the same source image, or identical decoded pixels, in two splits;
- a held-out image in train or valid;
- a novel-class box in train or valid;
- a base-class box in a non-generalized test split.

It is a deliberate recheck, not part of the build: `prepare detection` already rejects
duplicate image keys, duplicate image bytes and held-out hits while it assembles the
sources, and it drops novel boxes from the base rows. The audit re-derives those from the
published files and adds the checks the build does not make, at the cost of decoding
every image.

Near-duplicates (difference hash within 5 bits, across splits) are listed but never
fail the audit. Novel-class boxes dropped from base and validation are counted in
`dataset.json` (`known_novel_boxes_in_base`).

## CLI reference

| Command | Purpose |
|---|---|
| `list` | Datasets, versions, licences, source terms |
| `fetch` | Download a dataset, split or profile |
| `label-depth` | Resumable DA3 pseudo-labels |
| `prepare standard\|depth\|detection` | Publish a dataset |
| `audit` | Detection leakage audit |
| `cache status\|verify\|prune` | Inspect, re-check, or prune a depth teacher cache (`--cache`); `verify` re-checks entries against the cache's split manifest, `prune` requires at least one of `--orphans`/`--older-than` plus `--force` |
| `cache fill` | Warm a depth teacher cache for an image directory (`--images`, optional `--cache`) with batched teacher calls and pooled prepare/write threads |
| `status` | Incomplete subsets and collections |
| `verify` | Rehash every recorded artifact of selections, label sets and published datasets (teacher caches are checked with `cache verify` instead) |
| `view` | Browse a published depth or detection dataset in a local Gradio app |

Download and listing commands never import torch or load weights. Only the labeling paths (`label-depth`, `cache fill`, `prepare depth --auto-label`, or `omni train depth --images` on a cold cache) load the teacher.

### Dataset viewer

`omni data view --name <dataset>` serves a read-only browser on `127.0.0.1:7860`. Without `--root` it searches `$OMNI_DATA_HOME`, `~/.cache/omni-rfdetr/data`, `./omni-depth-pilot` and `./omni-depth-full` in that order. Use `--port` to change the port and `--kind depth|detection` if the name exists under both. It needs the viewer extra: `pip install -e ".[viewer]"`.

- Depth: RGB, colorized relative inverse depth at the image size, and a validity overlay (red = no label), with label geometry and valid fraction.
- Detection: the image with ground-truth boxes, a class filter (novel classes are flagged), and a box table.
- Split dropdown, sample slider, and exact `sample_id` search. Detection indexes are read through the checksum-verified reader; depth rows are read as plain JSONL.
- The viewer never writes. Images are resolved against the data root, so symlinked images work.

## Outputs

```text
$OMNI_DATA_HOME/
├── raw/<dataset>/<raw_version>/              upstream bytes + catalog.json
├── selections/<dataset>/<name>/manifest.json
├── labels/depth/<name>/{manifest.json,recipe.json,labels/*.npz}
├── labels/detection/<selection>/             boxes.jsonl + classes.json
├── datasets/<task>/<name>/
│   ├── dataset.json, _omni_assets.json, DATACARD.md
│   ├── train/   valid/   test/               images + _annotations.coco.json
│   ├── (depth: <split>/depth.jsonl, <split>/depth/*.npz, taxonomy.json, evaluation.json, report.json)
│   └── (detection: train.jsonl, valid.jsonl, [test.jsonl, support.jsonl, query.jsonl], classes.json)
└── runs/<task>/<name>/
```

- RF-DETR calls its validation folder `valid/`. Depth targets and zero-shot metadata are Omni extensions.
- Linked datasets depend on their source files. Copied datasets are independent.
- Existing outputs are never overwritten. Publication is atomic and needs a new name.
- `--storage copy` reports the physical payload and checks free space. It applies no separate dataset-copy quota.

## Dataset formats for training

`omni train` reads immutable, checksum-verified datasets published under `datasets/<task>/<name>/` (not raw `selections/` or `labels/`). Depth training additionally accepts a raw image directory with `--images` (plus its teacher `--cache`); that path is not a published dataset — the directory scan and holdout are written beside the cache and freshness is checked by entry stat (or `--verify-bytes`), not by dataset receipts. `omni data cache fill` writes those same entries ahead of time and is the recommended way to label a large directory:

| Task | Command | `dataset.json` kind (`schema`) | Training inputs & formatting |
|---|---|---|---|
| Depth | `omni train depth` | `omni-depth-dataset` (`1`) | `train/depth.jsonl` and `valid/depth.jsonl`; RGB images + uncompressed `.npz` labels (`inverse_depth` float32/float16, `valid_mask` bool, optional `sky_mask` bool, `original_wh`, `teacher_hw`). Relative inverse depth (larger = nearer, invalid = `0`, no per-image min/max norm) on a square label grid mapped from the whole image with no crop. See [depth/training/README.md](../depth/training/README.md#dataset-layout). |
| Zero-shot / few-shot detection | `omni train detect` | `omni-detection-dataset` (`2`) | Root-level `train.jsonl`, `valid.jsonl` (base classes only), `classes.json`, and `<split>/<sha256>.<ext>` RGB images. Boxes are native-pixel `xywh` (`width > 0`, `height > 0`, within image bounds); `DetectionDataset` resizes to square and normalizes to `[0,1]` `xyxy`. See [zero_shot/README.md](../zero_shot/README.md#dataset-format). |
| Standard COCO | — | `schema: 1`, `task: "standard"` | `<split>/_annotations.coco.json` + `<split>/` images for supervised RF-DETR training. |

## Safety rules

- Train and dev inputs must be COCO or Open Images `train` selections with role `train` or `dev`; label generation also accepts LVIS.
- Benchmark splits are rejected for training labels and are never pseudo-labeled.
- Train/val overlap by image key or identical RGB bytes is rejected.
- Dense benchmark ground truth never labels or selects a training sample.
- Teacher outputs are relative inverse depth, not metric depth or per-image normalized.

## Recipe identity

- A label set records its full recipe in `recipe.json`: content hash, inputs, teacher and code revisions, resolution, grid, storage dtype and precision.
- The hash includes SHA-256 of `pseudo_labels.py` and `teacher.py`. Any edit to them, even a refactor, makes an existing name stale.
- `prepare --auto-label` reuses a matching set. A stale one fails with a clear message. It is never reused silently.
- Changing source selection, geometry, precision or generator code creates a new recipe directory.

## Downloads

Supported: COCO 2017, LVIS v1, DA-2K, DIODE validation, NYUv2 official 654-image test,
and KITTI Eigen 652 improved.

```bash
omni data list
omni data fetch --profile smoke --dry-run                       # no network, no writes
omni data fetch coco --split val --max-images 3 --accept-terms
omni data fetch lvis --split val --max-images 200 --accept-terms
omni data fetch da2k --max-images 50 --accept-terms
omni data fetch diode --max-images 40 --accept-terms
```

Subsets do not mean small downloads for all sources:

| Dataset | Smoke images | Download before reuse |
|---|---:|---|
| COCO (`val`) | 100 | ~253 MB annotation ZIP + selected JPEGs |
| LVIS (`val`) | 200 | ~64 MB annotation ZIP + missing JPEGs |
| DA-2K (`test`) | 50 | ~681 MB ZIP, even for one image |
| DIODE (`val`) | 40 | ~2.77 GB depth archive + ~0.8 MB enumeration |
| NYUv2 (`test`) | 20 (`depth-smoke`) | Selected arrays from the ~2.97 GB HDF5 via byte ranges |
| KITTI improved (`eigen_benchmark`) | 5 (`depth-smoke`); explicit for full | Selected RGB and GT PNGs via ranges |

- The `smoke` profile selects COCO, LVIS, DA-2K and DIODE subsets. The `depth-smoke` profile selects DA-2K, DIODE, NYUv2 and KITTI subsets. DIODE interleaves indoor and outdoor samples.
- COCO, LVIS, DA-2K and DIODE cache full source packages. NYUv2 and KITTI use validator-pinned HTTP ranges. A ranged read fails rather than silently downloading a whole container.

### NYUv2 and KITTI

```bash
python -m pip install -e '.[data]'
omni data fetch nyuv2 --split test --max-images 20 --accept-terms
omni data fetch kitti --split eigen_benchmark --max-images 5 --accept-terms
omni data fetch --profile depth-smoke --accept-terms

# Complete evaluation selections.
omni data fetch nyuv2 --split test --full --role eval --accept-terms
omni data fetch diode --split val --full --role eval --accept-terms
omni data fetch kitti --split eigen_benchmark --full --role eval --accept-terms
```

- **NYUv2:** the 654 `testNdxs` images. Writes 640×480 RGB PNGs and float `depths` in meters, with validity masks. Targets are the original inpainted, RGB-aligned depths. No training data.
- **KITTI improved 652:** official accumulated-LiDAR PNGs, decoded as value / 256 meters, zero invalid. Public evaluation split, not the hidden test set. Split lists come from Monodepth2; its code is not imported. Original 50-image subsets are not overwritten.
- **DIODE:** the official validation archive has 771 complete triples (325 indoor, 446 outdoor). `--full` inventories the native archive, so the 159 images missing from the devkit JSON are included.
- Results are comparable only with matching split, GT recipe, crop, valid range and alignment.
- Manifests record remote sizes, validators and retained-file SHA-256, not a whole-container hash.

### Profiles, budgets and resume

- Default: 100 images, seed 42, root `~/.cache/omni-rfdetr/data` (override with `OMNI_DATA_HOME` or `--root`).
- Budgets are decimal GB: 10 GB transferred per run, 30 GB total under the root, 1 GB free-space reserve.
- Dry run is an offline estimate. Archives and temporary files count toward storage. Archives are never deleted automatically.
- Selection hash-orders stable image keys by seed. Raising `--max-images` keeps earlier images.
- Rerunning reuses verified files and resumes whole-file downloads when the server allows.
- Only one downloader may write to a root at a time.
- Corrupt or unmanaged files are never silently overwritten.

```bash
omni data fetch --profile smoke --accept-terms --max-transfer-gb 10 --max-storage-gb 20 --reserve-gb 1
omni data fetch lvis --split val --full --role eval --accept-terms
```

- Roles: `--role train` or `dev` requires a `train` split (COCO, LVIS, Open Images). Benchmark splits are for smoke and evaluation.
- Use `--exclude-selection` to remove benchmark images before training. It is exact image-key exclusion, **not** near-duplicate detection:

```bash
omni data fetch coco --split train --max-images 2000 --role train \
  --exclude-selection lvis/val-eval-full-seed42 --accept-terms
```

- Zero-shot and few-shot datasets are built with `omni data prepare detection`.
- Smoke subsets test the pipeline. Do not tune on them and then claim independent evaluation.
- Selecting a dataset does not remove exposure already present in pretrained base or teacher checkpoints.
- `--accept-terms` records acknowledgment of source terms. It does **not** certify commercial clearance, filter individual licences or relicense data. This CLI does not yet build a licence-filtered set.

### Parallel multi-dataset downloads

A single `omni data fetch` handles one dataset; `--plan` runs many at once, each with its
own file-level parallelism, under one shared budget. Parallelism has two levels: concurrent
datasets (`dataset_workers`) times concurrent files inside a dataset (`download_workers`),
bounded further by `max_host_connections` per host.

```yaml
schema: 1
name: depth-100k-01
root: /data/omni
budget: {max_transfer_gb: 150, max_storage_gb: 130, reserve_gb: 10}
defaults: {dataset_workers: 5, download_workers: 8, max_host_connections: 16, seed: 42}
jobs:
  - {dataset: openimages, split: train, role: train, max_images: 45000, name: oi-100k-01}
  - {dataset: hypersim,   split: train, role: train, max_images: 12000, max_per_group: 20,
     name: hs-100k-01}
```

```bash
omni data fetch --plan downloads/100k-plan.yaml --dry-run
omni data fetch --plan downloads/100k-plan.yaml --accept-terms --keep-going --detach
omni data fetch --plan downloads/100k-plan.yaml --status
```

- Plan fields: `schema`, `name`, `root`, `budget`, `defaults` and `jobs`. Each job takes
  `dataset`, `split`, `role`, `max_images` or `full`, `seed`, `name`, `download_workers`,
  `checkpoint_every`, `max_per_group`, `required_classes` and free-form `options`
  (`index=<path>`, `token=…`, `base_url=…`, `hf_repo=…`, `environments=…`). YAML and JSON
  both load.
- `max_per_group` caps frames per scene or sequence, so a 12 000-image selection is not
  three scenes repeated. Use it for Hypersim, Mapillary, BlendedMVS and TartanAir.
- The run is tracked in `raw/.omni-downloads/<plan>/state.json` with a `run.log`; `--status`
  prints it and `--detach` launches it in the background. `--keep-going` records a failed
  dataset and finishes the rest; the exit status is still non-zero.
- Concurrency is protected by a shared root lock (concurrent fetches may run, a writer
  cannot) and per-selection locks, so two processes cannot build the same selection twice.
  `--no-lock` is for an external scheduler that owns the lock.
- `--use-ledger` shares budget accounting across processes through `raw/.omni-budget.json`;
  without it each process keeps its own counter. Reservations are made before a byte is
  requested, so the budget holds under parallel writers.
- Zero-shot expansion sources registered for depth: `hypersim`, `mapillary`, `trans10k`,
  `blendedmvs`, `openaerialmap`, `suim`, `tartanair`. Mapillary needs
  `MAPILLARY_ACCESS_TOKEN` or an `index` option; BlendedMVS needs a mirror `base_url` or an
  `index`; OpenAerialMap keeps only CC BY 4.0 and CC BY-SA 4.0 scenes.
- `depth-100k` is the matching profile preset for the eight-dataset mix. `--plan` cannot be
  combined with `--profile` or a positional dataset, and `--plan` without `--dataset-workers`
  defaults to `min(6, jobs)`. The plan's own `budget` wins over the CLI budget flags.

## DA3 pseudo-labels

`omni data label-depth` uses the Apache-2.0 `depth-anything/DA3MONO-LARGE` checkpoint, pinned by revision and checksum. Outputs are **relative inverse depth**, not metres. Image rights are unchanged.

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# Inspect; no teacher download, model load or writes.
omni data label-depth --name pilot-v3 --dry-run \
  --manifest "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json \
  "$OMNI_DATA_HOME"/selections/coco/train-dev-300-seed42-excl-bbb0bbf6/manifest.json

# Smoke test on 20 images, then the full set.
omni data label-depth --name pilot-smoke --max-images 20 --batch-size 2 --workers 4 \
  --manifest "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json
omni data label-depth --name pilot-v3 --batch-size 2 --workers 4 --write-workers 2 --prefetch 16 \
  --manifest "$OMNI_DATA_HOME"/selections/coco/train-train-3500-seed42/manifest.json \
  "$OMNI_DATA_HOME"/selections/coco/train-dev-300-seed42-excl-bbb0bbf6/manifest.json
```

- Accepted inputs: completed COCO, LVIS or Open Images `train` selections with roles `train` or `dev`. Overlapping image keys are rejected.
- DA-2K, DIODE, NYUv2 and KITTI are never relabeled. Source manifests, pixels and benchmark ground truth are unchanged.

**Installation note.** Install the upstream package with `--no-deps`. Its full dependency stack (app, Open3D, Gaussian splatting, XFormers) is not needed and is not supported here. The minimal path was tested with the project's Torch/NumPy environment. Upstream supports Python through 3.13.

**Geometry and performance**
- Teacher input: longest side 504, rounded to patch-size-14 dimensions. No crop. Mixed aspect ratios are not centre-cropped to a shared view.
- Sky: pixels with sky score ≥ `--sky-threshold` (default 0.3) are excluded. Upstream's batch-global sky fill is not used. Sky scores are not a confidence estimate.
- Positive finite depth is inverted, then resampled (valid-weighted bilinear) to `--label-size` (default 312×312 for Nano). No per-image min/max normalization.
- `--precision auto`: BF16 on supported CUDA, FP16 on other CUDA, FP32 on CPU. `--precision fp32` also disables TF32.
- CPU loader threads prefetch and verify images. Background workers encode labels. A single GPU queue runs the teacher. Equal-sized inputs are batched as independent images. OOM retries with halves.
- Reduce `--batch-size` or `--process-res` if one image does not fit. CPU works but is much slower.

**Saved data and resume**

Each `.npz` (uncompressed) holds `inverse_depth` (float32 or float16; larger = nearer, zero where invalid), `valid_mask` (bool), `sky_mask` (bool, the interpolated sky score threshold), `original_wh` and `teacher_hw`.

- The index keeps each sample's role, identity, source manifest, geometry, valid fraction, value statistics, revisions, precision and hashes.
- Nearly flat targets are flagged, not dropped. An image the teacher finds entirely sky/invalid is recorded as `skipped_empty_supervision` instead of failing the run; collection preparation excludes it, reports it under `skipped_empty_supervision`, and fails if no usable image remains.
- Rerunning the same selection and recipe skips completed labels without loading the teacher.
- Atomic per-file receipts let resume recover saves done just before an interruption.
- Worker count and batch size can change on resume. Bitwise identity across batch sizes or hardware is not promised.
- Read with `np.load(path, allow_pickle=False)`. Training must apply the same full-image geometry to RGB and targets, and use `valid_mask`.

**Storage.** 3,800 images at 312×312 need about 2.2 GB (float32), or about 1.5 GB with `--storage-dtype float16` (inverse depth plus the valid and sky boolean masks). Teacher weights (~1.4 GB) live in the Hugging Face cache, outside the root budget.

## Depth dataset

```bash
omni data prepare depth --name omni-pilot-v1 \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --label-set pilot-v3 --dry-run
```

- Remove `--dry-run` to publish. Add `--auto-label` to generate missing labels first.
- Use one complete full-selection label set, not a smoke run. The tool never guesses between teacher recipes.
- `--val-fraction` makes a seeded split from the train selection instead.
- Joins are by image identity, not file order. Benchmarks stay separate.

```text
datasets/depth/omni-pilot-v1/
├── dataset.json, _omni_assets.json, taxonomy.json
├── train/   images, depth.jsonl, depth/*.npz, available COCO annotations
├── valid/   validation images and labels
├── test/    optional explicit non-benchmark test selection
├── evaluation.json   optional pinned held-out bundle
└── report.json       coverage and overlap report
```

Preparation checks all selected SHA-256 checksums, RGB and label dimensions, validity masks, COCO relationships and pose identities. It rejects missing or duplicate labels, wrong roles, benchmarks, overlapping image keys and identical RGB bytes across train and valid. Images with under 10% valid depth are listed but kept.

**Byte-identical source images.** Official COCO repeats a small number of images
byte-for-byte. `--dedupe-exact` resolves that by visiting images in image-key
order, keeping the lowest key of each identical pair and dropping the rest;
Without the flag, preparation stops at the first duplicate, because identical
bytes in two different selections are leakage rather than source repetition.
`report.json` records the total count and lists up to 100 pairs
(`exact_duplicates.listed_limit`); `DATACARD.md` records the count only.
Cross-selection and cross-corpus overlap always fails, with or without the flag.

**Portable copies and publishing.** The default `--storage symlink` links back into
`raw/` and `labels/`; it is not a standalone download. Use `--storage copy` to place the
images and pseudo-depth arrays inside the published dataset itself.

Publishing to Hugging Face is a separate path with its own layout:
`scripts/upload_depth.py` packs a plain image directory (for example
`raw/coco/2017/train2017`) plus its teacher cache (`<images>.cache`, from
`omni train depth --images`) into tar shards and uploads them — it does not pack a
published collection's `train/`/`valid/` tree. No train/val split is shipped either:
the pack is images (and optionally the cache, whose own `splits/` lists travel inside
it), `manifest.json`, a preview parquet and a card generated from the packed data.
Tar shards keep the repository inside Hugging Face's file limits. An images-only pack can
grow later without a repack: `--add-to <pack>` writes the new images as later shards and
appends them to the manifest, uploading only what changed. See
[scripts/README.md](../../../scripts/README.md) and the
[full-run publish section](../depth/training/FULL_RUN.md#4-publish).

**How publication streams.** A dataset is written in one pass: each asset is
copied (or linked) while its SHA-256 is computed, so the digest cache built while
verifying the rows is reused instead of hashing every file again. Generated
content — the per-split `depth.jsonl` indexes and the COCO annotation documents —
is produced straight into the staging directory instead of being assembled in
memory, and `dataset.json`, which records the digest and size of every payload
beside it, is written last. Peak memory therefore follows the number of files,
not the size of the dataset: publishing 118k images holds a few hundred MB
rather than several GB. `--dry-run` streams the same content into a counter and
reports the same byte estimate. Free space is checked before a fixed plan is
written and re-checked while streaming, so exhaustion is reported mid-write
rather than before the first byte.

### Open Images as an extra corpus

```bash
omni data fetch openimages --split train --max-images 25000 --role train \
  --name openimages-depth-25000 --accept-terms --max-transfer-gb 40
omni data prepare depth --name omni-pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --extra-selection openimages/openimages-depth-25000
```

- The fetch writes the image list, boxable CSV and class names into `raw/openimages/v7/`.
- Open Images rows carry depth targets only. They are excluded from COCO image lists, so unknown annotations are never negatives.
- Per-image CC licence is recorded and aggregated in `manifest["licenses"]`. It is not filtered.
- Rows with a `Rotation` other than `0`/`nan` are skipped, since pixels and boxes would disagree.
- Selection is hash-ordered by seed, so raising `--max-images` keeps earlier images and their bytes.

## Scaling out

Fetch and labeling scale independently. Selection, recipe identity and manifest format do not change.

**Parallel downloads**

```bash
omni data fetch openimages --split train --max-images 25000 --role train \
  --accept-terms --download-workers 32 --checkpoint-every 500 --max-transfer-gb 40
```

- `--download-workers` (default 8) is a thread pool, not request batching. Each image is still one HTTP request.
- `--checkpoint-every` (default 500) saves progress, so crashes lose little. Cached receipts mean reruns download nothing.
- Per-image requests retry 5 times. Whole-file downloads retry 3 times. The three metadata CSVs stay sequential.
- Budgets are thread-safe, so transfer and storage caps stay exact.
- Wall time ≈ `images × 0.2 s / workers` (latency-bound). Measure 200 images first. If TLS dominates, connection reuse is the next lever, not more threads.

**Multiple DA3 instances**

```bash
omni data label-depth --name openimages-depth-25000 \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-depth-25000/manifest.json \
  --devices 0,1,2,3 --batch-size 2 --process-res 504 --label-size 504 \
  --storage-dtype float16 --max-storage-gb 60
```

- `--devices` runs one child process per CUDA device, each with its own `CUDA_VISIBLE_DEVICES`. It is a subprocess fan-out, because CUDA cannot start before `fork()`. `--devices` and `--device` are mutually exclusive.
- Work is sharded by `sha256(image_key) % N`. The shard count and rank are excluded from the recipe hash, so every rank writes the same `labels/depth/<name>/`.
- The parent takes the root lock and pre-downloads the teacher once.
- Each rank writes `manifest.part<rank>.json`. The parent then scans all rows and publishes `manifest.json`. If any row is unlabeled, it fails and publishes nothing. Rerun the failed rank; cached labels are reused.
- The storage cap applies to the headroom above existing files, split across ranks. Otherwise N ranks could use N× the limit.
- `--shards N --shard-rank i` (plus hidden `--no-lock`) for external schedulers such as SLURM, Ray or Kubernetes.
- `--checkpoint-every` (default 50) rewrites the full manifest each time. Raise it to ~500 for 25,000 images.
- `--dry-run --devices` prints per-rank counts before any GPU time is spent.
- A crashed rank leaves a hole until it is rerun. There is no work queue.

**Freeze the code first.** Editing `pseudo_labels.py` or `teacher.py` mid-run makes the name stale and forces a new `--name`, which relabels everything.

**Runbook**

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# 0. Measure first: 200 images on one GPU.
omni data fetch openimages --split train --max-images 200 --role train \
  --name openimages-measure --accept-terms --download-workers 16
omni data label-depth --name openimages-measure \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-measure/manifest.json \
  --process-res 504 --label-size 504 --storage-dtype float16 --max-images 200

# 1. Full fetch (parallel, resumable).
omni data fetch openimages --split train --max-images 25000 --role train \
  --name openimages-depth-25000 --accept-terms --download-workers 32 --max-transfer-gb 40

# 2. Label on all GPUs, one merged manifest.
omni data label-depth --name openimages-depth-25000 \
  --manifest "$OMNI_DATA_HOME"/selections/openimages/openimages-depth-25000/manifest.json \
  --devices 0,1,2,3 --batch-size 2 --process-res 504 --label-size 504 \
  --storage-dtype float16 --max-storage-gb 60

# 3. Collection, then train.
omni data prepare depth --name omni-pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --extra-selection openimages/openimages-depth-25000
```

- Labeling time ≈ `ceil(images / GPUs) / rate + merge`, where `rate` is measured in step 0.
- Disk: 25,000 images need about 6 GB of RGB and about 25 GB of labels at 504² float16.

## Held-out depth suite

Create a new immutable dataset with the same train and valid selections and a separate evaluation bundle:

```bash
omni data prepare depth --name omni-pilot-v2 \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 \
  --label-set pilot-v3 \
  --eval-selection eval/da2k-full eval/diode-full \
                   eval/nyuv2-full eval/kitti-eigen_benchmark-full

omni eval depth --root "$OMNI_DATA_HOME" --collection omni-pilot-v2 \
  --allow-untrained --variant seg-nano --precision fp32 --device cuda \
  --output ./runs/depth/depth-baseline-full-seg-nano-fp32-v2
```

- `evaluation.json` pins 1,033 DA-2K, 771 DIODE, 654 NYUv2 and 652 improved KITTI images (3,110 records), with checksums and full-benchmark flags.
- None of them is added to train or valid. The builder rejects overlap by key or identical RGB bytes.
- The earlier `omni-pilot-v1` and its results are not changed.

## PyTorch loader

```python
from torch.utils.data import DataLoader
from omni.depth.training.dataset import OmniDataset

dataset = OmniDataset(
    "omni-depth-pilot/datasets/depth/omni-pilot-v1",
    split="train",                 # "val" for the fixed development partition
    tasks=("depth", "pose"),       # boxes, masks, pose, depth
    image_size=312,                # square, (h, w), or None for native
    horizontal_flip=0.5,           # train only
    seed=42,
)
loader = DataLoader(dataset, batch_size=2, num_workers=4,
                    collate_fn=OmniDataset.collate_fn, persistent_workers=False)

for epoch in range(2):
    dataset.set_epoch(epoch)       # before creating this epoch's worker iterator
    for batch in loader:           # list of per-image dicts
        rgb = batch[0]["image"]                              # float32 [3,H,W], [0,1], not normalized
        depth = batch[0]["targets"]["depth"]
        inverse_depth = depth["inverse_depth"]               # [H,W], larger = nearer, invalid = 0
        valid_mask = depth["valid_mask"]                     # bool [H,W]
        break
```

- Requesting `masks` requires `pycocotools` (`pip install -e '.[train]'`). Boxes, pose and depth do not.
- Index, taxonomy and annotation checksums are verified at construction. Run `omni data verify` for full payload integrity.
- Depth-only loading reads no instance or keypoint files.
- Targets share one full-image resize and horizontal flip, with no crop. Depth and masks use nearest-neighbour interpolation. Keypoint flips swap left and right joints.
- Flips are reproducible by seed, epoch and sample. Persistent workers do not get `set_epoch` updates, so leave `persistent_workers=False`.
- `instances`: absolute xyxy boxes, original `category_ids`, contiguous `labels`, `annotation_ids`, `area`, `iscrowd`, supervision state, optional masks.
- `pose`: `[N,17,3]` xyv keypoints and `valid_keypoints`. Rows with no labeled joints are kept, not read as negatives.
- `depth`: relative inverse depth, validity mask, pseudo-supervision marker, valid fraction. **Not metric depth.**
- The training loss must apply the crowd and supervision ignore policy itself.

## Tests

```bash
python -m pytest tests/data -q
```

CPU-only. No weights or downloads.
