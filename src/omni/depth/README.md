# Depth (`omni.depth`)

Relative-depth data preparation, frozen-encoder adaptation and held-out evaluation.
Shared code lives in `omni.core` and `omni.data`.

- Data preparation & formats: [../data/README.md](../data/README.md)
- Training and evaluation protocol: [training/README.md](training/README.md)
- Full COCO, DA3 and four-benchmark runbook: [training/FULL_RUN.md](training/FULL_RUN.md)
- Zero-shot / few-shot detection sibling head: [../zero_shot/README.md](../zero_shot/README.md)

## Pipeline

```mermaid
flowchart TD
    subgraph Data["omni data: build once"]
        F["fetch: COCO train selections<br/>raw/ + selections/"] --> L["label-depth: DA3MONO-LARGE<br/>labels/depth/&lt;name&gt;/*.npz"]
        F --> P["prepare depth<br/>datasets/depth/&lt;name&gt;/dataset.json"]
        L --> P
        H["Held-out benchmarks<br/>NYUv2, KITTI, DA-2K, DIODE"] -. "pinned in collection, never trained on" .-> P
    end
    subgraph Train["omni train depth --collection"]
        P --> B["build_datasets<br/>train and val splits"]
        B --> O["OmniDataset<br/>RGB and teacher inverse depth"]
        O --> S["Frozen RF-DETR encoder<br/>trainable DPT decoder"]
        S --> LO["Masked adaptation loss<br/>SSI, gradient, ranking, penalty"]
        LO --> OP["AdamW, warmup/cosine, EMA"]
        OP --> V["Validation loss and diagnostics on val split"]
        V -->|best selection objective| C["checkpoints/epoch-NNNN/ + best_model/"]
        V --> J["history.jsonl, run.json, jobs/"]
        J --> W["CPU worker: plots/ and reports/"]
    end
    C --> E["omni eval depth<br/>held-out benchmarks"]
```

Data is prepared once. Training reads only the collection's train and val splits.
Test and eval manifests are pinned for `omni eval depth` and are never read by the trainer.

Training also accepts a plain image directory (`omni train depth --images <dir>
--cache <dir>.cache`): the pinned DA3 teacher then runs inside the training process,
caches each prediction on disk, and the first scan writes the train/valid partition
beside the cache. For a large corpus, warm the cache first with `omni data cache fill`,
which writes the same entries without a student competing for the GPU. No published
collection is involved in that path; see
[training/README.md](training/README.md#two-data-sources).

## Layout

| Path | Contents |
|---|---|
| `../cli.py` | Top-level `omni` dispatch |
| `training/cli.py`, `eval/cli.py` | `omni train` / `omni eval`; detect commands delegate to `omni.zero_shot.cli` |
| `head.py`, `encoder.py` | Trainable depth head (DA-V2 Small DPT + optional RGB refiner/pyramid, RoPE scene attention, cross-stage mixer, FiLM) and depth-only encoder side-stream adapters |
| `core/` | Checkpoints, metrics, diagnostics, depth array contracts |
| `training/` | Recipe, losses, optimizer, dataset, epochs, training run, `configs/da-adapt.yaml` |
| `eval/` | Preflight, predictors, run, reports, previews, teacher-gap compare |
| `../core/` | Storage, runtime, provenance/artifacts, paths, COCO indexing; shared training helpers (optimizer, schedule, run state, artifacts, plots, report worker, trainer helpers) |
| `../data/` | Sources, transfer, fetching, DA3 labels, collections, leakage audit |

## Install

```bash
python -m pip install -e ".[data]"    # NYUv2 readers (h5py, scipy)
python -m pip install -e ".[pseudo]"  # DA3 preprocessing (opencv, omegaconf)
python -m pip install -e ".[train]"   # pycocotools, tensorboard
python -m pip install --no-deps \
  "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

DA3 is pinned to a source revision and installed with `--no-deps`.

## Quick start

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# 1. Fetch source data.
omni data fetch coco --split train --role train --max-images 5000 --name train-5000 --accept-terms
omni data fetch coco --split train --role dev --max-images 500 --name dev-500 \
  --exclude-selection coco/train-5000 --accept-terms

# 2. Build labels and the dataset (dry run first).
omni data prepare depth --name pilot --auto-label \
  --train-selection coco/train-5000 --val-selection coco/dev-500 --dry-run
omni data prepare depth --name pilot --auto-label \
  --train-selection coco/train-5000 --val-selection coco/dev-500

# 3. Check, then train.
omni train depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" --output runs/pilot --dry-run
omni train depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" --output runs/pilot

# 4. Evaluate on held-out benchmarks, then compare with a teacher run.
omni eval depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" \
  --checkpoint runs/pilot/checkpoints/best_model/best_model.pt --output evals/pilot
omni eval compare --student evals/pilot --teacher evals/da3
```

Every command that downloads, loads a model or writes files supports `--dry-run`
(validates inputs, no network access or writes), except `omni eval compare`,
which has no dry run.

## CLI

### `omni data`

| Command | Purpose |
|---|---|
| `list` | Supported datasets, versions, licences, source terms |
| `fetch` | Download a dataset or profile |
| `label-depth` | Generate resumable DA3 pseudo-labels |
| `prepare standard\|depth\|detection` | Publish split-folder datasets |
| `audit` | Recheck a detection dataset for leakage |
| `cache status\|verify\|prune` | Inspect, re-check or prune a depth teacher cache |
| `cache fill` | Warm a teacher cache for an image directory ahead of `omni train depth --images` |
| `status` / `verify` | Show state / rehash every recorded artifact |
| `view` | Browse a published depth or detection dataset locally |

### `omni train depth`

| Flag | Meaning |
|---|---|
| `--collection`, `--dataset` | Prepared dataset directory, `dataset.json`, or bare name with `--root` |
| `--images`, `--cache` | Image directory to train on directly, with the teacher cache (defaults to the sibling `<images>.cache`) |
| `--split`, `--holdout`, `--holdout-fraction`, `--rescan` | Reuse the cache's written split, force validation paths, draw the holdout fraction (default 0.05), or rescan |
| `--stratify-by-dir` | Draw the holdout within each top-level image directory rather than over the whole tree |
| `--teacher-device`, `--teacher-precision`, `--teacher-resolution` | Teacher placement, precision and label grid for `--images` runs |
| `--selection-metric`, `--allow-low-disk` | Choose `val_abs_rel_macro` (default), `val_loss`, `val_abs_rel` or `val_delta1`; skip the cache disk preflight |
| `--output` | New run directory (or the resumed one) |
| `--resume` | Continue from `training_state.pt` |
| `--config` | Recipe YAML; the built-in defaults mirror `training/configs/da-adapt.yaml` |
| `--variant` | Seg variant; sets the native square size |
| `--depth-adapters` | Add one residual adapter per encoder stage between the frozen encoder and the DPT decoder |
| `--depth-attention` | Add N zero-initialized transformer blocks over the deepest encoder stage |
| `--depth-rgb-refiner/--no-depth-rgb-refiner` | Enable/disable the RGB-guided residual refiner (default enabled) |
| `--depth-rgb-pyramid` | RGB side-pyramid levels 0–4 (default 4) |
| `--depth-attention-dim`, `--depth-attention-rope/--no-depth-attention-rope` | Optional reduced attention width and 2D RoPE for SceneAttention (RoPE default enabled) |
| `--depth-cross-stage/--no-depth-cross-stage`, `--depth-film/--no-depth-film` | Cross-stage channel mixer and global-token FiLM on fused decoder maps (default enabled) |
| `--depth-encoder-adapters/--no-depth-encoder-adapters` | Run a depth-only side stream through frozen encoder blocks with mergeable low-rank adapters |
| `--depth-encoder-lora-rank`, `--depth-encoder-adapter-rank`, `--depth-encoder-residual-adapters/--no-depth-encoder-residual-adapters`, `--depth-encoder-layers`, `--depth-encoder-checkpointing` | Encoder-adapter ranks, affine residual adapters, selected block indices and activation checkpointing |
| `--space` | `inverse` (default) or `depth` objective |
| `--limit-samples`, `--limit-batches` | Deterministic smoke limits |
| `--dry-run` | Validate metadata and recipe only |

Outputs: `recipe.json`, `history.jsonl`, and under `checkpoints/`: `best_model/` (`best_model.pt` + task-named `depth_head.pt`), `training_state.pt`, and one `epoch-NNNN/` directory per kept epoch (`epoch-NNNN.pt`, its `depth_head.pt` copy and `state-NNNN.pt`).

### `omni eval depth`

| Flag | Meaning |
|---|---|
| `--benchmarks` | Any of `da2k`, `diode`, `nyuv2`, `kitti` |
| `--manifest` | Explicit manifests when a benchmark has several selections |
| `--collection` | Pinned held-out bundle from a collection |
| `--checkpoint` | Omni depth-head checkpoint; its RGB/scene/attention and encoder-adapter layout is reconstructed from stored architecture metadata |
| `--depth-adapters`, `--depth-attention` | Layout for a head with no checkpoint; optional when `--checkpoint` already records it |
| `--model` | `omni` or `da3` teacher |
| `--kitti-crop` | `none` (default, Eigen-652 ground truth), `garg` or `eigen` crop |
| `--max-images` | Deterministic per-benchmark limit; marked partial |
| `--previews`, `--save-predictions` | Optional artifacts |
| `--fail-fast`, `--dry-run` | Stop on first failure, or validate only |
| `--min-coverage` | Fraction of each benchmark that must succeed for exit 0 (default 1.0); metrics stay complete-set and stay `null` on any failure |

Outputs: `protocol.json`, `run.json`, `summary.json`, `failures.json`, `per_image.jsonl`,
optional `previews/` and `predictions/`.

### `omni eval compare`

Compares a student run with a same-protocol teacher run on paired images (or
complete-set metrics when per-image records are absent). Reports each metric's
student and teacher values, their difference, coverage and paired bootstrap
intervals. No pass/fail gates or allowances are applied.

## Depth-only layers

`omni.models.depth_head.DepthHead` is the trainable part of the model: a transferred
Depth Anything V2 Small DPT decoder on four frozen RF-DETR encoder maps. Optional
depth-only capacity keeps the shared detector/segmentation base untouched:

- `FeatureAdapter` — one residual conv adapter per stage, re-targeting the encoder
  features to the distribution the decoder was trained on. A stage wider than DA-V2's
  384 channels gets a 1x1 skip projection, so the head also works for a wider encoder.
- `RGBResidualRefiner` and `RGBSidePyramid` — tiny RGB-conditioned residual and
  multi-scale side branches around the decoder, for boundaries and fine structure.
- `SceneAttention` (with 2D RoPE), `CrossStageMixer` and `GlobalFiLM` — pre-norm
  transformer blocks over the deepest stage with 2D rotary position and cross-stage
  channel context, plus a global-token FiLM modulation of the fused decoder maps.
- `EncoderAdapters` (`omni.models.depth_encoder`) — optional depth-only side stream through the
  frozen windowed DINOv2 blocks: zero-initialized mergeable low-rank deltas on
  q/k/v/o and MLP projections plus affine residual bottleneck adapters. The detector
  and segmentation path always runs the original encoder weights.

The zero-initialized additions are the identity at initialization, so enabling them on
an untrained or augmented head does not disturb predictions until they train. Resume
validation requires the saved head architecture (including zero-parameter RoPE and
encoder-adapter layers) to match the requested flags; changing the head means a fresh
`--output` run. New head layers and encoder adapters were added for fresh training, and
old depth checkpoints are not guaranteed to load or reproduce predictions under them.
Select the checkpoint on the training data's validation split (default
`val_abs_rel_macro`, full validation every epoch, with per-source/ordinal reports and
selection guard).

## Python API

```python
from omni.depth.training.build import build_datasets
from omni.depth.training.dataset import OmniDataset
from omni.depth.training.recipe import DepthRecipe
from omni.depth.training.train import train_depth

train, val = build_datasets("/data/datasets/depth/pilot", image_size=312, horizontal_flip=0.5)
sample = train[0]
rgb = sample["image"]                                    # float32 [3,H,W], [0,1]
inverse = sample["targets"]["depth"]["inverse_depth"]    # float32 [H,W], larger = nearer
valid = sample["targets"]["depth"]["valid_mask"]         # bool [H,W]
```

`OmniDataset` reads any subset of boxes, masks, pose and depth. `DepthDataset` is the
depth-only view used by the trainer.

At inference, depth maps are normalized per image to `[0, 1]` (larger = nearer), preserving
relative ordering despite the scale-invariant training loss. The returned map is not metric;
add your own post-processing or display normalization (percentile, quantile, log, colormap)
when visualizing.

## Invariants

- Held-out NYUv2, KITTI, DA-2K and DIODE images never train or select a checkpoint.
- Datasets and manifests are immutable; existing outputs are never overwritten.
- Checkpoint selection uses an EMA validation objective on training data only — a collection's `valid` split, or the directory holdout written by `omni train depth --images`. The default objective is `val_abs_rel_macro`, the source-macro aligned inverse-depth `abs_rel` from full validation; `val_loss`, `val_abs_rel` and `val_delta1` remain selectable, with a tolerance guard on aggregate `val_abs_rel` and combined ordinal pair accuracy. Never a held-out benchmark.
- Evaluation failures are explicit; primary metrics are `null` unless every selected image succeeds.
- Evaluation runs record protocol, code and runtime provenance; training runs record identity, code and environment provenance in `run.json`. Both record the launching command and, for training, the resolved CLI arguments, so a run can be replayed and audited without guessing.
- `omni --help` and every subcommand help are model-free.

## Known limitations

- Trainer, resume and teacher-gap comparison are experimental. See [training/README.md](training/README.md#limitations).
- `--depth-attention` costs quadratic time in the stage grid; 2D RoPE supplies positional
  structure, but a stack with `--no-depth-attention-rope` has no learned relative bias.
- Encoder side-stream adapters differ from the frozen encoder starting at the first
  adapted block; joint detector/segmentation + depth serving can share only blocks before
  that point unless early adapters are pruned or merged overrides are used.
- `--images` teacher-cache entries do not store sky masks, so sky supervision
  (`sky_weight > 0`) currently requires collection labels carrying `sky_mask`.
- `omni train depth --dry-run` checks metadata and, with `--images`, scans the directory (writing
  nothing). Use `omni data prepare depth --dry-run` or `omni data verify` for full data preflight.

## Packaged depth adapters

`omni model merge --depth-checkpoint <depth_head.pt>` packages the depth adapter
inside the complete model folder under `pytorch_models/` (including the
precombined `pytorch_models/omni_rfdetr.pt` model and `pytorch_models/depth_head.pt`)
with attach, ONNX export and Python/ONNX inference instructions. The primary
combined graph is `onnx/omni_rfdetr.onnx`. See
[models/README.md](../models/README.md).
