# `omni.data.depth`

Depth data preparation: downloading source images, building small smoke-test
datasets, using or publishing the full depth corpus
([`hinsonan/omni-rfdetr-depth-images`](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images)),
DA3 teacher caching (`omni data cache fill`), and immutable depth collections
(`omni data prepare depth`). For shared fetching, budgets, and CLI overview, see
[data/README.md](../README.md).

## Contents

- [Modules](#modules)
- [Using the published full dataset](#using-the-published-full-dataset)
- [Downloading original data](#downloading-original-data)
- [Creating a small smoke-test dataset](#creating-a-small-smoke-test-dataset)
- [Building and publishing the full dataset](#building-and-publishing-the-full-dataset)
- [Image-directory cache & splits](#image-directory-cache--splits)
- [Published depth collections (`prepare depth`)](#published-depth-collections-prepare-depth)
- [Dependency rules](#dependency-rules)

## Modules

- `label_config.py`: Torch-free `LabelConfig` recipe and pinned DA3 teacher
  identity (`TEACHER`, `MODEL_REVISION`, `CODE_REVISION`, `INSTALL_SOURCE`).
- `teacher.py`: DA3 teacher wrapper and image preparation (imports torch).
- `teacher_cache.py`, `cache_fill.py`: Content-addressed in-training teacher
  cache and batched prefill (`omni data cache fill|status|verify|prune`).
- `image_source.py`, `splits.py`: Torch-free image-directory scanning,
  deterministic train/val splitting, binary `rows.idx` stat index, and
  run-local `split-rows.json` snapshots behind `omni train depth --images`.
- `label_session.py`, `pseudo_labels.py`: Resumable DA3 pseudo-label generation
  for `omni data label-depth`.
- `collection_rows.py`, `collection.py`, `prepare.py`: Depth dataset validation,
  row joining, publication, and `omni data prepare depth` CLI.

## Using the published full dataset

The full curated depth image corpus is hosted on Hugging Face at
**[`hinsonan/omni-rfdetr-depth-images`](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images)**.

**1. Download and extract**

```bash
hf download hinsonan/omni-rfdetr-depth-images \
  --repo-type dataset --local-dir ./omni-rfdetr-depth-images

python ./omni-rfdetr-depth-images/extract_dataset.py --output /data/omni-depth
```

`extract_dataset.py` verifies every shard SHA-256 against `manifest.json` before unpacking.

**2. Install the pinned DA3 teacher**

```bash
python -m pip install -e '.[pseudo]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

**3. Warm the teacher cache and train**

Pre-filling the cache once with `omni data cache fill` runs batched teacher inference without a student on the GPU, then `omni train depth --images` trains directly from the warm cache:

```bash
omni data cache fill \
  --images /data/omni-depth/images \
  --cache /data/omni-depth/images.cache \
  --batch-size 16 --device cuda

omni train depth \
  --images /data/omni-depth/images \
  --cache /data/omni-depth/images.cache \
  --output ./runs/depth/full-run
```

If you skip `cache fill`, `omni train depth --images` fills the cache on the fly during epoch 0.

## Downloading original data

- **Small subsets** (COCO / Open Images): use `omni data fetch` with `--max-images` and `--dry-run` first.
- **Full depth corpus + held-out benchmarks**: use `scripts/download_depth_full.sh`, which fetches the four held-out benchmarks (`da2k`, `diode`, `nyuv2`, `kitti`) first and excludes them from COCO `train2017`.

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-full"
DRY_RUN=1 bash scripts/download_depth_full.sh   # offline estimate
bash scripts/download_depth_full.sh
```

- **Multi-dataset expansion**: `omni data fetch --plan <plan.yaml>` downloads additional depth corpora (`openimages`, `hypersim`, `mapillary`, `trans10k`, `blendedmvs`, `openaerialmap`, `suim`, `tartanair`) in parallel under one shared budget. See [data/README.md](../README.md#parallel-multi-dataset-downloads).

## Creating a small smoke-test dataset

For a fast end-to-end check without downloading the full corpus:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-smoke"

# 1. Fetch a small COCO train + dev split and depth-smoke benchmarks.
omni data fetch coco --split train --role train --max-images 200 --seed 42 --accept-terms
omni data fetch coco --split train --role dev --max-images 40 --seed 42 \
  --exclude-selection coco/train-train-200-seed42 --accept-terms
omni data fetch --profile depth-smoke --accept-terms

# 2. Option A (recommended): warm a teacher cache on the downloaded images.
omni data cache fill \
  --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
  --cache "$OMNI_DATA_HOME/smoke.cache" \
  --batch-size 4

# 2. Option B: publish a small immutable depth collection.
omni data prepare depth --name smoke-v1 --auto-label \
  --train-selection coco/train-train-200-seed42 \
  --val-selection coco/train-dev-40-seed42-excl-*
omni data verify
```

## Building and publishing the full dataset

To reproduce or extend [`hinsonan/omni-rfdetr-depth-images`](https://huggingface.co/datasets/hinsonan/omni-rfdetr-depth-images):

1. **Fetch & stage images:** Run `scripts/download_depth_full.sh` (or `omni data fetch --plan ...`), then optionally stage and QA additions with `scripts/stage_batch.py` and `scripts/qa_batch.py` to remove duplicates, benchmark leaks, and unusable images.
2. **Warm the teacher cache** (optional if publishing images-only):
   ```bash
   omni data cache fill \
     --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
     --cache "$OMNI_DATA_HOME/raw/coco/2017/train2017.cache" \
     --batch-size 16 --device cuda
   ```
3. **Pack and upload to Hugging Face** with `scripts/upload_depth.py`:
   ```bash
   # Images + teacher cache
   HF_TOKEN=hf_... python scripts/upload_depth.py \
     --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
     --repo-id hinsonan/omni-rfdetr-depth-images

   # Images only (no cache), or append a new staged batch as later shards
   HF_TOKEN=hf_... python scripts/upload_depth.py \
     --images /data/stage/new-batch/images \
     --without-cache \
     --add-to hinsonan/omni-rfdetr-depth-images
   ```

`upload_depth.py` writes verified tar shards (`shard-XXXX.tar`), `manifest.json`, a preview Parquet for the HF Dataset Viewer, `extract_dataset.py`, and `README.md`. See [scripts/README.md](../../../../scripts/README.md) and [FULL_RUN.md](../../depth/training/FULL_RUN.md).

## Image-directory cache & splits

When using `--images <dir> --cache <dir>.cache`:

- The first scan writes deterministic train/valid split lists under `<cache>/splits` plus a binary stat index `rows.idx` (`splits.py`), so later runs skip statting every image.
- Default launches reuse a matching `<cache>/splits` (`Reusing split ...`); pass `--rescan` after adding new images.
- Symlinks must resolve inside the image root, and non-regular files (FIFOs/sockets) fail the scan.
- Manage the cache with `omni data cache status|verify|prune --cache <dir>.cache`.
- Teacher outputs are **relative inverse depth** (larger = nearer, invalid = `0`, sky masked at `--sky-threshold`, no per-image min/max normalization) — not metric depth.

## Published depth collections (`prepare depth`)

For an immutable, checksum-verified collection under `datasets/depth/<name>/` (instead of `--images` + `--cache`):

- Run `omni data label-depth` (supports multi-GPU `--devices 0,1,2,3` and `--shards`/`--shard-rank`) or let `omni data prepare depth --auto-label` generate labels.
- Each label set records its recipe hash in `recipe.json` (including SHA-256 of `pseudo_labels.py` and `teacher.py`); stale recipes are never reused silently.
- Pass `--eval-selection` to pin the held-out benchmark bundle (`evaluation.json`: DA-2K, DIODE, NYUv2, KITTI) and `--dedupe-exact` if COCO contains byte-identical duplicates within a single selection.
- Load published collections in PyTorch with `omni.depth.training.dataset.OmniDataset` (`split="train"|"val"`, `set_epoch(epoch)` before each epoch, `persistent_workers=False`).

## Dependency rules

- May import shared root modules (`omni.data.subset`, `omni.data.layout`,
  `omni.data.datacard`, `omni.data.sources`) and `omni.core`.
- Must not import `omni.data.detection`.
