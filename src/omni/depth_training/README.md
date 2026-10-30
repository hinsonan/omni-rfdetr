# Depth training and dataset preparation

All depth data, label, collection, training and evaluation code lives here. It
reuses one immutable multitask collection format, including the existing train/val
selections; nothing is copied or resplit. The command-line entry points remain
`omni data`, `omni train depth`, and `omni eval`. Import from `omni.depth_training`.

| Path | Responsibility |
|---|---|
| `generate_data/` | Download, DA3 pseudo-labels, collection indexes, `omni data` CLI, Python API and [its README](generate_data/README.md) |
| `multitask_dataset.py`, `dataset.py` | Shared loader, depth-only view and full verification |
| `recipe.py`, `losses.py`, `optim.py`, `loop.py`, `cli.py` | Experimental adaptation and `omni train depth` |
| `configs/da-adapt.yaml` | Default experimental depth-training recipe |
| `depth_metrics.py`, `eval_depth.py`, `eval/` | Held-out depth protocol and comparison |
| `notebooks/depth-inference.ipynb` | Inference walkthrough |

**Status:** dataset construction is supported, but the trainer, resume and
teacher-gap comparison need further validation. Read the
[review limitations](TRAINING.md#review-limitations) before training
or interpreting scores. No T4 memory or trained quality guarantee is implied.

## Prepare a dataset

Download, pseudo-label and publish collections with `omni data` as described in
[generate_data/README.md](generate_data/README.md). Those commands write the
immutable collection that `omni train depth --collection ...` reads.

## Load and verify

```python
from omni.depth_training.dataset import build_datasets, verify_datasets

train, val = build_datasets("/data/omni/collections/my-depth-collection", image_size=312, horizontal_flip=0.5, seed=42)
report = verify_datasets(train, val)  # Reads/hashes every RGB and label; can be slow.
train.set_epoch(0)  # Set before each non-persistent worker iterator.
sample = train[0]
rgb = sample["image"]  # float32 [3,H,W], [0,1], not normalized
inverse = sample["targets"]["depth"]["inverse_depth"]  # float32 [H,W]
valid = sample["targets"]["depth"]["valid_mask"]  # bool [H,W]
```

`DepthDataset(collection, "train" or "val", image_size=...)` is also available.
The collection must remain in `root/collections/<name>` because asset paths are
relative to the data root. Index and taxonomy checksums are verified on dataset
construction; full asset hashes are verified by `verify_datasets`, not every
`__getitem__`. Verification checks train/val identity and RGB byte overlap, loads
all target arrays, checks geometry and reports low source-mask coverage. It does
not revalidate held-out assets: use `omni data prepare --dry-run` with the original
evaluation manifests for that. Do not mutate data after verification.

Images and targets use full-image resize and synchronized deterministic horizontal
flips; validation flips are forbidden. Invalid label pixels are zero, and valid
pixels are positive and finite. Augmentation changes deterministically with epoch,
seed and sample ID, not worker order. `DepthDataset.collate_fn` returns a list;
this supports varying image sizes, although training requires a common size per
batch. Validation is never included in the train view and evaluation is not a split.

## Train

See [TRAINING.md](TRAINING.md) for the objective, configuration,
outputs, known issues and verification commands. `omni train depth --dry-run` only
checks metadata; it is not the full collection preflight above. The default 312px
Seg Nano recipe is a starting hypothesis, not a measured resource budget. Held-out
benchmarks are not used for checkpoint selection; never tune on them.
