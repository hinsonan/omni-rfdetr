# `omni.data.depth`

Depth data preparation: DA3 teacher pseudo-labeling, content-addressed teacher
caching, image-directory split indexing, and immutable depth collection
publication. For shared fetching, budgets, and CLI overview, see
[data/README.md](../README.md).

## Contents

- [Modules](#modules)
- [Image-directory cache & splits](#image-directory-cache--splits)
- [DA3 pseudo-labels](#da3-pseudo-labels)
- [Recipe identity](#recipe-identity)
- [Depth dataset](#depth-dataset)
  - [Open Images as an extra corpus](#open-images-as-an-extra-corpus)
- [Scaling out](#scaling-out)
- [Held-out depth suite](#held-out-depth-suite)
- [PyTorch loader](#pytorch-loader)
- [Dependency rules](#dependency-rules)

## Modules

- `label_config.py`: Torch-free `LabelConfig` recipe and pinned DA3 teacher
  identity (`TEACHER`, `MODEL_REVISION`, `CODE_REVISION`, `INSTALL_SOURCE`).
- `teacher.py`: DA3 teacher wrapper and image preparation (imports torch).
- `label_session.py`, `pseudo_labels.py`: Resumable DA3 pseudo-label generation
  for `omni data label-depth`.
- `teacher_cache.py`, `cache_fill.py`: Content-addressed in-training teacher
  cache and batched prefill (`omni data cache fill|status|verify|prune`).
- `image_source.py`, `splits.py`: Torch-free image-directory scanning,
  deterministic train/val splitting, binary `rows.idx` stat index, and
  run-local `split-rows.json` snapshots behind `omni train depth --images`.
- `collection_rows.py`, `collection.py`, `prepare.py`: Depth dataset validation,
  row joining, publication, and `omni data prepare depth` CLI.

Loading and verifying a depth collection for training: `omni.depth.training.build`
(`build_datasets`, `verify_datasets`). See [depth/README.md](../../depth/README.md).

## Image-directory cache & splits

Depth has two data sources: a published collection (`--collection`), or a plain
image directory (`omni train depth --images <dir> --cache <dir>.cache`), where the
DA3 teacher runs inside training, caches its predictions, and writes the train/valid
split beside the cache on the first scan. For a large corpus, warm that cache first
with `omni data cache fill`, which writes the same entries without a student on the
GPU. See [depth/training/README.md](../../depth/training/README.md#two-data-sources).

- The scan writes `rows.idx` beside the split lists (`splits.py`); later runs read
  that index instead of statting every image. It is keyed to the image root,
  manifest and both list digests, so a regenerated list, a moved root or a portable
  manifest falls back to a fresh threaded stat, with a message saying so.
- The index caches stats, not contents: changed bytes are still caught by the run's
  first-use check or `--verify-bytes`.
- A default `--images` launch reuses a matching `<cache>/splits` and prints its
  directory (`Reusing split ...`); images added since the scan are not picked up
  until `--rescan` rewrites the split.
- An explicit `--split` is read-only and never gets a `rows.idx`, except when it
  names `<cache>/splits` itself.
- An image reached through a symlink must resolve inside the image root; point the
  scan at the linked store instead of outside the root.
- A non-regular file carrying an image suffix (a FIFO or socket) stops the scan
  with a non-regular-file error instead of being skipped.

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

## Recipe identity

- A label set records its full recipe in `recipe.json`: content hash, inputs, teacher and code revisions, resolution, grid, storage dtype and precision.
- The hash includes SHA-256 of `pseudo_labels.py` and `teacher.py`. Any edit to them, even a refactor, makes an existing name stale.
- `prepare --auto-label` reuses a matching set. A stale one fails with a clear message. It is never reused silently.
- Changing source selection, geometry, precision or generator code creates a new recipe directory.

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
[scripts/README.md](../../../../scripts/README.md) and the
[full-run publish section](../../depth/training/FULL_RUN.md#4-publish).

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

## Dependency rules

- May import shared root modules (`omni.data.subset`, `omni.data.layout`,
  `omni.data.datacard`, `omni.data.sources`) and `omni.core`.
- Must not import `omni.data.detection`.
