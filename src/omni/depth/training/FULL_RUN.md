# Full COCO depth training and held-out evaluation

This runbook prepares the eligible **COCO 2017 training split**, generates
Depth Anything 3 (DA3) pseudo-labels, trains an Omni depth head and evaluates
it on **DA-2K, DIODE, NYUv2 and KITTI**. The project is experimental: these
commands are a reproducible starting point, not a validated training recipe.

The held-out datasets are never pseudo-labeled, used for training, or used to
select a checkpoint. The COCO source is split into training and collection
validation; 10% is reserved for validation, so “full COCO” means all eligible
source images, **not** that all images enter training. Images excluded because
of held-out overlap are not included. Open Images is not included in this
recipe; see the [data guide](../../data/README.md) for optional extra selections.

## 1. Prepare the environment and budget

From the repository root, create the provided CUDA environment if necessary,
then install the optional readers and the pinned DA3 inference core:

```bash
conda env create -f environment.yml  # omit if the environment already exists
conda activate omni-rfdetr
python -m pip install -e '.[data,pseudo,train]'
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'

python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
omni data list
```

Use the provided `environment.yml` CUDA wheels (or `environment-cpu.yml` for
CPU); do not replace them with an unqualified PyTorch install. GPU, driver,
network access and source terms must be suitable for your environment. DA3's
model license does not grant rights to the source images; `--accept-terms`
records your acknowledgement, not commercial clearance.

Choose a **new data root** on a filesystem with substantial free space. The
following budget values are examples, not guarantees of sufficient space:

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-full"
export MAX_TRANSFER_GB=100  # per fetch command
export MAX_STORAGE_GB=250   # total data-root cap, not a disk reservation
export RESERVE_GB=10        # keep at least this much filesystem space free
mkdir -p "$OMNI_DATA_HOME"
df -h "$OMNI_DATA_HOME"
```

At 312×312, 118,287 float32 inverse-depth arrays plus boolean masks alone are
about **69 GB** in decimal units (measured at roughly 585 KB per label), before
NPZ headers, receipts, manifests, images, benchmark assets, temporary files and
model caches. The actual count may be lower after exclusions. COCO image
transfer and full benchmark sizes vary; fetch dry runs cannot predict their
total. A symlink data root is roughly 103 GB including the COCO source and the
four full benchmarks. A `--storage copy` dataset adds about another 88 GB of
images and labels, so a copy run needs a **300 GB+** volume with headroom. The
public tar-shard pack adds roughly another 88 GB, so the full publication path
needs a **400 GB+** volume.
The DA3 weights use a separate Hugging Face cache (about 1.4 GB). Ensure enough
space on both filesystems and adjust caps to your situation. `--storage symlink`
avoids a second image/label copy; symlink targets must remain available, and
moving the whole data root together preserves the relative links.

## 2. Fetch the four full held-out sets first

Use full **evaluation-role** selections and reserve them for evaluation. Each
command can be inspected with `--dry-run` first; that estimate does not access
the network or determine every image's size. The following commands actually
download or extract data and may take substantial time and bandwidth:

```bash
omni data fetch da2k --root "$OMNI_DATA_HOME" --split test --role eval --full \
  --name heldout-full --accept-terms --max-transfer-gb "$MAX_TRANSFER_GB" \
  --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB"

omni data fetch diode --root "$OMNI_DATA_HOME" --split val --role eval --full \
  --name heldout-full --accept-terms --max-transfer-gb "$MAX_TRANSFER_GB" \
  --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB"

omni data fetch nyuv2 --root "$OMNI_DATA_HOME" --split test --role eval --full \
  --name heldout-full --accept-terms --max-transfer-gb "$MAX_TRANSFER_GB" \
  --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB"

omni data fetch kitti --root "$OMNI_DATA_HOME" --split eigen_benchmark --role eval --full \
  --name heldout-full --accept-terms --max-transfer-gb "$MAX_TRANSFER_GB" \
  --max-storage-gb "$MAX_STORAGE_GB" --reserve-gb "$RESERVE_GB"
```

The expected full counts are DA-2K **1,033 images / 2,068 annotated pairs**,
DIODE **771**, NYUv2 **654** and KITTI Eigen **652**. KITTI uses the improved
accumulated-LiDAR ground truth; the legacy raw Eigen-697 path has been removed.
NYUv2 and KITTI use ranged reads; if the host
stops supporting ranges, fetching fails rather than silently downloading an
entire container. See the [data guide](../../data/README.md) for source details.

## 3. Fetch the COCO training source

Inspect the transfer estimate first, then fetch all eligible COCO train images.
`--exclude-selection` removes matching **image keys** from each full held-out
selection. Some datasets use different namespaces, so this is not a complete
cross-dataset duplicate check; the preparation preflight below also checks
identical RGB bytes. Neither check detects near-duplicates or re-encodings.

```bash
omni data fetch coco --root "$OMNI_DATA_HOME" --split train --role train --full \
  --name coco-train-full --seed 42 \
  --exclude-selection da2k/heldout-full --exclude-selection diode/heldout-full \
  --exclude-selection nyuv2/heldout-full --exclude-selection kitti/heldout-full \
  --max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" \
  --reserve-gb "$RESERVE_GB" --dry-run

omni data fetch coco --root "$OMNI_DATA_HOME" --split train --role train --full \
  --name coco-train-full --seed 42 \
  --exclude-selection da2k/heldout-full --exclude-selection diode/heldout-full \
  --exclude-selection nyuv2/heldout-full --exclude-selection kitti/heldout-full \
  --max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" \
  --reserve-gb "$RESERVE_GB" --accept-terms
```

The fetch dry run is an offline estimate; it does not prove that the exclusion
manifests or all source assets are present. The real fetch verifies inputs and
can reuse previously verified downloads. Rerun an interrupted fetch with the
same arguments; do not overwrite existing selections with different recipes.
`omni data status --root "$OMNI_DATA_HOME"` reports completion and counts.

### Optional: add the full eligible Open Images source

The main recipe is COCO-only. To additionally download the full eligible Open
Images V7 train list, first reassess transfer, storage and labeling time; this
can be **much larger** than COCO and the example caps above are not sized for
it. At the same label settings, every additional million images needs roughly
585 GB for float32 inverse-depth arrays and masks alone. The fetcher retains
upright images and records per-image licenses; it does not license-filter them.

```bash
omni data fetch openimages --root "$OMNI_DATA_HOME" --split train --role train --full \
  --name oi-train-full --seed 42 \
  --exclude-selection da2k/heldout-full --exclude-selection diode/heldout-full \
  --exclude-selection nyuv2/heldout-full --exclude-selection kitti/heldout-full \
  --max-transfer-gb "$MAX_TRANSFER_GB" --max-storage-gb "$MAX_STORAGE_GB" \
  --reserve-gb "$RESERVE_GB" --dry-run
```

Only after reviewing the estimate and increasing the caps and actual free space
as needed, remove `--dry-run` to fetch it. Add
`--extra-selection openimages/oi-train-full` to **both** preparation commands
in the next section, before generating labels. Use a fresh dataset name and
substitute it for `coco-depth-full` in the later training/evaluation commands.
Those extra images enter training only; COCO supplies validation. Preparation
checks byte overlap across COCO, Open Images and all pinned held-out sets.
If an exact duplicate is found, stop and resolve the inputs rather than bypassing
the check. The Open Images extra images have depth targets only and are excluded
from the dataset's COCO detection image list.

## 4. Preflight, generate DA3 labels and publish

First verify the selected source images and all held-out sets, with no teacher
load and no writes. The four `--eval-selection` arguments pin the complete
benchmark bundle and check every dataset split for image-key or byte overlap.
If the check finds overlap, **stop and resolve it**; do not omit a benchmark or
label its images. The automatic preflight cannot guarantee semantic or
near-duplicate disjointness.

```bash
omni data prepare depth --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --train-selection coco/coco-train-full --val-fraction 0.1 --seed 42 \
  --eval-selection da2k/heldout-full diode/heldout-full \
                   nyuv2/heldout-full kitti/heldout-full \
  --auto-label --storage symlink --device cuda --precision auto \
  --process-res 504 --label-size 312 --storage-dtype float32 \
  --batch-size 2 --workers 4 --max-storage-gb "$MAX_STORAGE_GB" \
  --reserve-gb "$RESERVE_GB" --checkpoint-every 500 --dedupe-exact --dry-run
```

If that succeeds, start the actual label and dataset build:

```bash
omni data prepare depth --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --train-selection coco/coco-train-full --val-fraction 0.1 --seed 42 \
  --eval-selection da2k/heldout-full diode/heldout-full \
                   nyuv2/heldout-full kitti/heldout-full \
  --auto-label --storage symlink --device cuda --precision auto \
  --process-res 504 --label-size 312 --storage-dtype float32 \
  --batch-size 2 --workers 4 --max-storage-gb "$MAX_STORAGE_GB" \
  --reserve-gb "$RESERVE_GB" --checkpoint-every 500 --dedupe-exact
```

The command repeats the overlap preflight before running the pinned Apache-2.0
`depth-anything/DA3MONO-LARGE` teacher on eligible COCO images only. It writes
relative inverse-depth arrays and validity masks under
`labels/depth/coco-depth-full/`, then atomically publishes
`datasets/depth/coco-depth-full/` with `train/` and `valid/` folders. Teacher
outputs are relative pseudo-labels, not ground-truth metric depth.

`--dedupe-exact` resolves the one duplicate case the official sources contain:
COCO repeats a small number of images byte-for-byte. The preflight and the
build visit images in image-key order, keep the lowest key of each identical
pair, drop the rest, and record the count in `report.json` and `DATACARD.md`
(`report.json` lists up to 100 pairs). The
default without the flag is to stop at the first duplicate, because identical
bytes across two different selections are leakage rather than source
repetition. `scripts/download_depth_full.sh` enables the flag by default; set
`DEDUPE_EXACT=0` to make the run stop instead.

Auto-label dry run cannot validate labels that have not yet been generated.
Label caches are independently resumable: if generation is interrupted before
dataset publication, rerun the same command with the same inputs and settings.
A stale recipe or incompatible cache is rejected; choose a fresh name rather
than overwriting it. Once the dataset directory exists, preparation refuses to
overwrite it. For multiple GPUs, replace `--device cuda` with e.g.
`--devices 0,1`; see the [labeling guide](../../data/README.md#da3-pseudo-labels)
for sharding, performance, and cache-identity limitations.

After preparation, run the full asset check (this rehashes recorded files and
can take a long time):

```bash
omni data verify --root "$OMNI_DATA_HOME"
omni train depth --root "$OMNI_DATA_HOME" --dataset coco-depth-full --dry-run
```

The training dry run checks dataset metadata, **not every asset**. The separate
`verify_datasets` Python API also loads individual depth targets and checks
geometry; see the [training guide](README.md#data-contract).

## 5. Train and select on collection validation

```bash
omni train depth --root "$OMNI_DATA_HOME" --dataset coco-depth-full \
  --output "$OMNI_DATA_HOME/runs/depth/coco-depth-full" \
  --variant seg-nano --device cuda --precision auto \
  --epochs 20 --batch-size 4 --accumulation 4 --seed 42
```

The first run may download RF-DETR and transferred DA-V2 Small weights. The
RF-DETR base stays frozen; only the depth head is trained. Batch size is an
example, not a memory guarantee. Each epoch uses only the COCO validation split
to select the EMA checkpoint at
`runs/depth/coco-depth-full/depth_head.pt`. Validation diagnostics compare to
DA3 pseudo-labels and are **not independent benchmark scores**.

Training resume is experimental. It checks the collection identity, variant,
precision and recipe, and restores RNG and FP16 scaler state, but an
interrupted-and-resumed GPU run has not been validated against an uninterrupted
one. Read the [resume limitations](README.md#resume-experimental)
before relying on it; use a fresh output directory for a new run.

## 6. Evaluate all four held-out sets

Evaluate the frozen, selected checkpoint and the DA3 teacher using the **same**
pinned benchmark bundle. Start with a dry run to validate the manifests without
loading a model or writing an output directory:

```bash
omni eval depth --root "$OMNI_DATA_HOME" --collection coco-depth-full \
  --benchmarks da2k diode nyuv2 kitti --model da3 \
  --device cuda --precision fp32 \
  --output "$OMNI_DATA_HOME/runs/eval/da3-full-preflight" --dry-run
```

Then run the full evaluations, using distinct, non-existing output directories:

```bash
omni eval depth --root "$OMNI_DATA_HOME" --collection coco-depth-full \
  --benchmarks da2k diode nyuv2 kitti --model da3 \
  --device cuda --precision fp32 \
  --output "$OMNI_DATA_HOME/runs/eval/da3-coco-depth-full"

omni eval depth --root "$OMNI_DATA_HOME" --collection coco-depth-full \
  --benchmarks da2k diode nyuv2 kitti --variant seg-nano \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/coco-depth-full/depth_head.pt" \
  --device cuda --precision fp32 \
  --output "$OMNI_DATA_HOME/runs/eval/omni-coco-depth-full"

omni eval compare \
  --student "$OMNI_DATA_HOME/runs/eval/omni-coco-depth-full" \
  --teacher "$OMNI_DATA_HOME/runs/eval/da3-coco-depth-full" \
  --output "$OMNI_DATA_HOME/runs/eval/coco-depth-teacher-gap.json"
```

For a wiring smoke test, add `--max-images 20` to **both** evaluation commands
and use different output names. This is 20 images **per benchmark**, explicitly
marked partial, not a full benchmark result. Evaluation cannot resume and never
overwrites an existing output. If a run fails, inspect `failures.json` and use
a new output directory for a rerun.

Each run writes `protocol.json`, `run.json`, `summary.json`, `per_image.jsonl`
and `failures.json`, plus previews unless disabled. Dense benchmarks use robust
per-image ground-truth-assisted inverse-depth alignment before reporting errors
such as AbsRel and accuracies such as δ1; DA-2K measures pairwise ordering
without alignment. These are **relative-depth** results, not unaligned metric
depth. If any selected sample fails, complete-set primary metrics are `null`;
successful-only metrics are diagnostic, not full scores.

The comparison reports paired coverage and teacher gaps, but does not prove all
inputs, protocol fields and metric code are identical: manually verify the two
run records before interpreting it. `publication_ready` is not a trustworthy
publication-readiness certification. Do not select or tune checkpoints using
these held-out results. See the [evaluation and comparison limitations](README.md#held-out-evaluation).

## 7. Publish a complete copy to Hugging Face

The full script defaults to `--storage symlink`, which is efficient locally but
is not directly portable: the published dataset's image and label files point
back into `raw/` and `labels/`. For a repository that others can download and
train from without rebuilding, present the dataset with `--storage copy`.

A copy dataset contains the RGB images and pseudo-depth arrays inside
`datasets/depth/<name>/`. Because a full copy has roughly 236k files, above
Hugging Face's file limits, publish it as a tar-shard pack: about 50 repository
files, no folder above 10k entries, and each shard far below the file-size
ceiling. `pack_depth_dataset.py` writes verified shards, a manifest, an
extractor and a README, and `--layout shards` uploads that pack as the repo
root.

The full script packs and uploads in one step for a copy dataset:

```bash
export OMNI_DATA_HOME=/mnt/omni-data
export MAX_STORAGE_GB=400
export RESERVE_GB=25

STORAGE=copy HF_REPO_ID=you/omni-depth-coco \
  bash scripts/download_depth_full.sh
```

Repositories are created **public** by default. Set `HF_PRIVATE=1` only to stage
a private copy; that flag does not change the visibility of a repository that
already exists. The pack lands in `$OMNI_DATA_HOME/exports/$DATASET`; override
with `PACK_DIR`, and set `SHARD_GB` (default 2) to change the shard size.

For an existing symlink dataset, reuse its label set and publish a new copy
dataset name (datasets are immutable; never overwrite the original), then pack
and upload:

```bash
omni data prepare depth --root "$OMNI_DATA_HOME" --name coco-depth-full-copy \
  --train-selection coco/coco-train-full --val-fraction 0.1 --seed 42 \
  --eval-selection da2k/heldout-full diode/heldout-full \
                   nyuv2/heldout-full kitti/heldout-full \
  --label-set coco-depth-full --storage copy

omni data verify --root "$OMNI_DATA_HOME"

python3 scripts/pack_depth_dataset.py --root "$OMNI_DATA_HOME" \
  --name coco-depth-full-copy --repo-id you/omni-depth-coco

python3 scripts/upload_depth_labels.py --root "$OMNI_DATA_HOME" \
  --name coco-depth-full-copy --repo-id you/omni-depth-coco \
  --layout shards

python3 scripts/verify_depth_upload.py --root "$OMNI_DATA_HOME" \
  --name coco-depth-full-copy --repo-id you/omni-depth-coco \
  --layout shards
```

A consumer can then run:

```bash
hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth-coco
python omni-depth-coco/extract_dataset.py --output coco-depth-full
omni train depth --collection coco-depth-full --dry-run
omni train depth --collection coco-depth-full --output runs/coco-depth-full
```

The extractor verifies every shard's size and SHA-256 before writing, so a
truncated download fails instead of producing a partial dataset; re-run
`hf download` to fetch the missing shard. Shards are deterministic and
dataset-relative, so extraction reproduces the copy-mode directory exactly.

Caveats:

- Disk: the symlink root is ~103 GB, the copy dataset ~88 GB and the shard pack
  ~88 GB, so the full public path peaks near 279 GB. Use a **400 GB+** volume;
  the packer refuses to start below the dataset size plus `RESERVE_GB`.
- The shard pack is not a Parquet/WebDataset export, so the Hugging Face dataset
  viewer does not index the shards themselves. `scripts/make_depth_preview.py`
  adds a 1,000-row Parquet preview and a `configs:` block so the dataset page is
  browsable; the pack stays the authoritative copy so
  `omni train depth --collection` works after extraction.
- Upload files in bounded commits. Small metadata is committed first; each shard
  (2 GB by default) is its own commit and LFS object. An interrupted upload
  resumes by skipping shards already in the repo.
- The raw `--layout dataset` tree is still available for a private repo, but it
  uploads ~236k files and exceeds the 100k per repo recommendation.
- A public repo counts against the account's public storage: best-effort with no
  published cap on Free, up to 10 TB on PRO. Check the quota before uploading
  ~88 GB. To stage privately, pass `--private`; making an existing repo public
  later is a settings change, not a re-upload.
- COCO annotations are CC BY 4.0, but the images keep their per-image Flickr
  licences. Review redistribution before publishing images; the labels-only
  layout (`--layout labels`) is the safer artifact if image rights are unclear.
- `--layout labels` remains the default for symlink datasets and uploads the
  label set, manifests and metadata needed to rebuild the collection.

### Release the pod automatically

`scripts/runpod-job.sh` wraps any command: it runs it under a log, verifies the
Hugging Face upload, and only then removes the pod. On failure the pod stays up
so the log and data root can be inspected, and the network volume always
survives pod removal.

```bash
# Whole pipeline (fetch, label, prepare, verify, upload).
export OMNI_DATA_HOME=/workspace/omni-data
export HF_TOKEN=hf_...        # write-scoped
export HF_REPO_ID=you/omni-depth-coco
export RUNPOD_API_KEY=...     # for runpodctl self-removal
tmux new -s build 'bash scripts/runpod-job.sh bash scripts/download_depth_full.sh'

# Or upload only, then verify and release.
tmux new -s upload 'bash scripts/runpod-job.sh --upload-only'

# Any other script or pipeline.
bash scripts/runpod-job.sh -- bash -c 'my-step-one.sh && my-step-two.sh'
```

The wrapper derives the dataset name from `VERIFY_NAME` (default
`$DATASET` or `coco-depth-full`), the repo from `HF_REPO_ID`, and the layout
from `dataset.json`. `scripts/verify_depth_upload.py` checks every expected
repository path against the local selection and spot-checks remote sizes; it
retries with `VERIFY_ATTEMPTS` and `VERIFY_DELAY`.

Safety switches:

- `--no-terminate` or `SELF_TERMINATE=0` leaves the pod running.
- `--stop` or `POD_ACTION=stop` stops the pod instead of removing it.
- `VERIFY=none` releases after a successful job without checking Hugging Face.
- `DRY_RUN=1` skips verification and release.

A completed run writes `$JOB_LOG_DIR/$JOB_NAME.complete` beside its log
(default `/workspace/logs`) and prints the command to delete the network
volume. Switch out of the pod first; a pod cannot safely delete the volume it
mounts, and the volume bills at $0.07/GB/month until removed.
