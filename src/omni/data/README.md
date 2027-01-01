# Data (`omni.data`)

Public source images to immutable training and evaluation datasets.

- **Depth data** (DA3 pseudo-labels, teacher cache, depth collections, scaling, PyTorch loader): see [depth/README.md](depth/README.md).
- **Detection data** (OV-LVIS v1 zero-shot, FSOD few-shot, standard COCO, leakage audits): see [detection/README.md](detection/README.md).
- **Full depth runbook**: see [FULL_RUN.md](../depth/training/FULL_RUN.md).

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

## Contents

- [Modules](#modules)
- [Quick start](#quick-start)
  - [Depth](#depth)
  - [Detection](#detection)
- [CLI reference](#cli-reference)
  - [Dataset viewer](#dataset-viewer)
- [Outputs](#outputs)
- [Dataset formats for training](#dataset-formats-for-training)
- [Safety rules](#safety-rules)
- [Downloads](#downloads)
  - [NYUv2 and KITTI](#nyuv2-and-kitti)
  - [Profiles, budgets and resume](#profiles-budgets-and-resume)
  - [Parallel multi-dataset downloads](#parallel-multi-dataset-downloads)
- [Tests](#tests)

## Modules

| Module | Responsibility |
|---|---|
| `sources.py` | URLs, versions, licences, selection profiles, split names; raw-file catalog (one verified record per raw file) |
| `transfer.py` | Resumable downloads, byte ranges, receipts, budgets |
| `subset.py` | `FetchJob`, `SubsetWriter`, `read_manifest`, selection names, deterministic sampling |
| `fetch.py` | Per-dataset fetchers (COCO, LVIS, DA-2K, DIODE, NYUv2, KITTI, Open Images) and dispatch |
| `openimages.py` | Open Images V7 RGB images and boxable CSVs |
| `diode.py`, `nyuv2.py`, `kitti.py` | Benchmark inventories and extraction |
| `annotation_export.py` | Streaming filtered COCO annotation documents for published splits |
| `layout.py` | Atomic publication with integrity receipts |
| `datacard.py` | `DATACARD.md` generation for depth, detection and standard datasets, from the recorded metadata |
| `depth/` | Depth data preparation: DA3 teacher, pseudo-labels, teacher cache, image-dir splits, depth collections. See [depth/README.md](depth/README.md). |
| `detection/` | Detection data preparation: standard COCO, few-shot (`prepare detection`), OV-LVIS v1 (`prepare lvis`), leakage audits, verified readers. See [detection/README.md](detection/README.md). |
| `viewer/` | Read-only Gradio browser for published depth/detection datasets (`omni data view`) |
| `cli.py` | `omni data` subcommands |

## Quick start

Read the source terms first. The Apache-2.0 teacher licence does not grant rights to the images.

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni data list
```

### Depth

Install the pseudo-label extra and pinned DA3 teacher, fetch selections, and build a depth collection (or warm an image-directory cache with `omni data cache fill`):

```bash
python -m pip install -e '.[pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'

omni data fetch coco --split train --role train --max-images 3500 --seed 42 --accept-terms
omni data fetch coco --split train --role dev --max-images 300 --seed 42 \
  --exclude-selection coco/train-train-3500-seed42 --accept-terms

omni data prepare depth --name pilot-v3 --auto-label \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6
omni data verify
```

For full DA3 pseudo-labeling, `--images` / `--cache` training, scaling across GPUs, held-out suites, and the PyTorch loader, see [depth/README.md](depth/README.md).

### Detection

Detection never loads the depth teacher.

```bash
# Zero-shot detection (official OV-LVIS v1: 866 base / 337 rare novel).
omni data fetch lvis --split train --role train --full --name v1-train-full --accept-terms
omni data fetch lvis --split val --role eval --full --name v1-val-full --accept-terms
omni data prepare lvis --name lvis-v1-ovd \
  --train-selection lvis/v1-train-full --val-fraction 0.02 --seed 42 \
  --eval-selection lvis/v1-val-full --generalized --storage symlink

# Few-shot detection (K support images per novel class; reuses coco/train-train-3500-seed42 above).
cat <<'EOF' > novel-classes.txt
wheel
tire
helmet
EOF
omni data fetch openimages --split train --role train --max-images 2000 --seed 42 \
  --name train-novel-2000-seed42 --require-classes novel-classes.txt --accept-terms
omni data prepare detection --protocol fsod --name oi-coco-5shot --shots 5 --seed 42 \
  --base-selection coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 --min-instances 20

# Standard supervised COCO-format dataset.
omni data prepare standard --name coco-detection \
  --train-selection coco/train-train-3500-seed42 \
  --val-selection coco/train-dev-300-seed42-excl-bbb0bbf6 --storage symlink
```

For OV-LVIS details, FSOD class splits, and leakage audits (`omni data audit`), see [detection/README.md](detection/README.md) and [zero_shot/README.md](../zero_shot/README.md).

## CLI reference

| Command | Purpose |
|---|---|
| `list` | Datasets, versions, licences, source terms |
| `fetch` | Download a dataset, split or profile |
| `label-depth` | Resumable DA3 pseudo-labels |
| `prepare standard\|depth\|detection\|lvis` | Publish a dataset |
| `audit` | Detection leakage audit |
| `cache status\|verify\|prune` | Inspect, re-check, or prune a depth teacher cache (`--cache`); `verify` re-checks entries against the cache's split manifest, `prune` requires at least one of `--orphans`/`--older-than` plus `--force` |
| `cache fill` | Warm a depth teacher cache for an image directory (`--images`, optional `--cache`) with batched teacher calls and pooled prepare/write threads |
| `status` | Incomplete subsets and collections |
| `verify` | Rehash every recorded artifact of selections, label sets and published datasets (teacher caches are checked with `cache verify` instead) |
| `view` | Browse a published depth or detection dataset in a local Gradio app |

Download and listing commands never import torch or load weights. Only the labeling paths (`label-depth`, `cache fill`, `prepare depth --auto-label`, or `omni train depth --images` on a cold cache) load the teacher.

### Dataset viewer

`omni data view --name <dataset>` serves a read-only browser on `127.0.0.1:7860`. Without `--root` it searches, in order, `$OMNI_DATA_HOME`, the default `~/.cache/omni-rfdetr/data`, `./data` (resolved from the current directory), `./omni-depth-pilot` and `./omni-depth-full`, skipping duplicate roots. The default data root is `~/.cache/omni-rfdetr/data` when `OMNI_DATA_HOME` is unset; pass `--root` to select a data root explicitly. Use `--port` to change the port and `--kind depth|detection` if the name exists under both. It needs the viewer extra: `pip install -e ".[viewer]"`.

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

`omni train` reads immutable, checksum-verified datasets published under `datasets/<task>/<name>/` (not raw `selections/` or `labels/`). Depth training additionally accepts a raw image directory with `--images` (plus its teacher `--cache`); see [depth/README.md](depth/README.md#image-directory-cache--splits).

| Task | Command | `dataset.json` kind (`schema`) | Training inputs & formatting |
|---|---|---|---|
| Depth | `omni train depth` | `omni-depth-dataset` (`1`) | `train/depth.jsonl` and `valid/depth.jsonl`; RGB images + uncompressed `.npz` labels (`inverse_depth`, `valid_mask`, optional `sky_mask`, `original_wh`, `teacher_hw`). See [depth/README.md](depth/README.md) and [depth/training/README.md](../depth/training/README.md#dataset-layout). |
| Zero-shot / few-shot detection | `omni train detect` | `omni-detection-dataset` (`2`) | Root-level `train.jsonl`, `valid.jsonl` (base classes only), `classes.json`, and `<split>/<sha256>.<ext>` RGB images. See [detection/README.md](detection/README.md) and [zero_shot/README.md](../zero_shot/README.md#dataset-format). |
| Standard COCO | — | `schema: 1`, `task: "standard"` | `<split>/_annotations.coco.json` + `<split>/` images for supervised RF-DETR training. |

## Safety rules

- Train and dev inputs must be COCO or Open Images `train` selections with role `train` or `dev`; label generation and OV-LVIS also accept LVIS.
- Benchmark splits are rejected for training labels and are never pseudo-labeled.
- Train/val overlap by image key or identical RGB bytes is rejected.
- Dense benchmark ground truth never labels or selects a training sample.
- Teacher outputs are relative inverse depth, not metric depth or per-image normalized.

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

## Tests

```bash
python -m pytest tests/data -q
```

CPU-only. No weights or downloads.
