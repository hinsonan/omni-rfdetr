# Depth training

Depth data preparation, frozen-encoder depth adaptation and held-out relative-depth
evaluation for `omni-rfdetr`.

Depth-specific code lives in `omni.depth`. Code shared with zero-shot lives in
`omni.core`, `omni.data` and `omni.training`. The top-level `omni` command is in
`omni/cli.py`.

| Path | Responsibility |
|---|---|
| `../cli.py` | Top-level `omni` dispatch to the data, depth training and evaluation command groups |
| `training/cli.py`, `eval/cli.py` | `omni train` and `omni eval` registration; detect commands are delegated to `omni.zero_shot.cli` |
| `../core/` | Shared storage, runtime, provenance, paths and COCO indexing |
| `../data/` | Source registry, transfer, subset fetching, DA3 pseudo-labels and collections |
| `../training/common/` | Optimizer, schedule, resolution and run-state helpers shared with zero-shot |
| `core/` | Depth checkpoints, metrics, diagnostics and depth array contracts |
| `training/` | Recipe, losses, optimizer, datasets, epochs and the training run |
| `eval/` | Preflight, predictors, evaluation run, reports, previews, gates and teacher-gap comparison |

Detailed workflows live in [`data/README.md`](../data/README.md) and
[`training/README.md`](training/README.md).

Within a subpackage, the first module in a group is the entry point; the rest are
internal collaborators. Read `core/storage.py` first if you are new: every module
that touches tool-owned data goes through it.

## Install

```bash
python -m pip install -e ".[data]"      # NYUv2 readers (h5py, scipy)
python -m pip install -e ".[pseudo]"    # DA3 preprocessing (opencv, omegaconf)
python -m pip install -e ".[train]"     # pycocotools, tensorboard
```

DA3 itself is installed separately from the pinned source revision:

```bash
python -m pip install --no-deps \
  "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

## Quick start

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# 1. Fetch source images and annotations.
omni data fetch coco --split train --role train --max-images 5000 --name train-5000 --accept-terms
omni data fetch coco --split train --role dev --max-images 500 --name dev-500 \
  --exclude-selection coco/train-5000 --accept-terms

# 2. Prepare split folders, generating DA3 pseudo-labels if needed.
# Use the selection names printed by fetch; make sure train and dev are disjoint.
omni data prepare depth --name pilot --auto-label \
  --train-selection coco/train-5000 --val-selection coco/dev-500 --dry-run
omni data prepare depth --name pilot --auto-label \
  --train-selection coco/train-5000 --val-selection coco/dev-500

# 4. Validate the recipe, then train.
omni train depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" --output runs/pilot --dry-run
omni train depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" --output runs/pilot

# 5. After preparing with --eval-selection (or supplying --manifest), evaluate
#    held-out benchmarks and compare with a same-protocol teacher run.
omni eval depth --collection "$OMNI_DATA_HOME/datasets/depth/pilot" \
  --checkpoint runs/pilot/depth_head.pt --output evals/pilot
omni eval compare --student evals/pilot --teacher evals/da3
```

Every command that can download, load a model or write files supports `--dry-run`.
A dry run validates inputs and prints the plan without network access or writes.

## CLI reference

### `omni data`

| Command | Purpose |
|---|---|
| `list` | Show supported datasets, versions, licences and source terms |
| `fetch` | Download one dataset or a named profile into a data root |
| `label-depth` | Generate resumable DA3 inverse-depth pseudo-labels |
| `prepare standard`, `prepare depth`, `prepare detection` | Validate and publish split-folder datasets |
| `status` | Report incomplete subsets and collections |
| `verify` | Rehash every recorded artifact |

`fetch` supports `--max-images`, `--full`, `--profile smoke|depth-smoke`,
`--role smoke|train|dev|eval`, `--exclude-manifest`, transfer/storage budgets and
`--accept-terms`. Cached archives are reused only when their receipt, size and
SHA256 still match.

### `omni train depth`

| Flag | Meaning |
|---|---|
| `--collection`, `--dataset` | Prepared depth dataset directory or `dataset.json` |
| `--output` | Fresh run directory, or the resumed run directory |
| `--resume` | Continue from `training_state.pt` |
| `--config` | Recipe YAML; defaults to `depth/training/configs/da-adapt.yaml` |
| `--variant` | RF-DETR Seg variant; selects the native square size |
| `--space` | `inverse` (default) or `depth` objective |
| `--limit-samples`, `--limit-batches` | Deterministic smoke limits |
| `--self-check` | Synthetic loss/optimizer/loop probe; no model or dataset |
| `--dry-run` | Validate the collection metadata and recipe only |

Outputs: `recipe.json`, `history.jsonl`, `depth_head.pt` (EMA-selected) and
`training_state.pt` (resume state).

### `omni eval depth`

| Flag | Meaning |
|---|---|
| `--benchmarks` | Any of `da2k`, `diode`, `nyuv2`, `kitti` |
| `--manifest` | Explicit manifests when a benchmark has multiple selections |
| `--collection` | Use the pinned held-out bundle from a collection |
| `--checkpoint` | Schema-1 Omni depth-head checkpoint |
| `--model` | `omni` or `da3` teacher |
| `--kitti-split` | `eigen_benchmark` (improved 652) or `eigen` (raw 697) |
| `--max-images` | Deterministic smoke limit, marked partial in reports |
| `--previews`, `--save-predictions` | Optional visual/array artifacts |
| `--fail-fast`, `--dry-run` | Stop on first failure, or validate only |

Outputs: `protocol.json`, `run.json`, `summary.json`, `failures.json`,
`per_image.jsonl`, and optional `predictions/` and `previews/`.

### `omni eval compare`

Compares a student run with a same-protocol teacher run. Gates use the paired
subset; `publication_ready` also requires complete full-benchmark coverage.

## Python API

```python
from omni.depth.training.dataset import OmniDataset
from omni.depth.training.build import DepthDataset, build_datasets
from omni.depth.training.recipe import DepthRecipe
from omni.depth.training.train import train_depth

train, val = build_datasets("/data/datasets/depth/pilot", image_size=312, horizontal_flip=0.5)
sample = train[0]
rgb = sample["image"]                       # float32 [3,H,W] in [0,1]
inverse = sample["targets"]["depth"]["inverse_depth"]  # float32 [H,W], larger = nearer
valid = sample["targets"]["depth"]["valid_mask"]       # bool [H,W]
```

`OmniDataset` reads any requested subset of boxes, masks, pose and depth.
`DepthDataset` is the depth-only view used by the trainer. Collections are
immutable; the held-out evaluation bundle is never a training split.

## Invariants

- Held-out NYUv2, KITTI, DA-2K and DIODE images never train or select a checkpoint.
- Collections and manifests are immutable; existing outputs are never overwritten.
- Checkpoint selection uses EMA collection-validation loss only.
- Evaluation failures are explicit; primary metrics are `null` unless every selected
  image succeeds.
- Every run records protocol, code and runtime provenance.
- `omni --help` and every subcommand help stay model-free.

## Known limitations

The trainer, resume and teacher-gap comparison are experimental. Read
[`training/README.md`](training/README.md) before training or interpreting scores.
`omni train depth --dry-run` checks collection metadata only; use
`omni data prepare depth --dry-run` or `omni data verify` for data preflight.
