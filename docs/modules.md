# Data, training and eval modules

Omni keeps three jobs apart: build an immutable collection, adapt the depth
decoder, and score held-out relative depth. Benchmark images never enter the
training collection. Checkpoints are never selected on NYUv2, KITTI, DA-2K or
DIODE.

```text
omni.data          download, integrity, DA3 labels, collection indexes
omni.dataset       OmniDataset: RGB in [0,1], inverse-depth targets
omni.training      da-adapt loop for the transferred DPT
omni.eval_depth    held-out protocol, schema-1 checkpoints
omni.eval          teacher-gap report on top of that protocol
```

`omni.data` stays a module. A `data/` package cannot coexist with `data.py`.

## Data

Prepare train and val from COCO/LVIS plus DA3MONO-LARGE inverse-depth labels.
Held-out manifests are pinned on the collection and are not trainable rows.

```bash
omni data fetch --profile pilot --root ~/.cache/omni-rfdetr/data --accept-terms
omni data label-depth --root ~/.cache/omni-rfdetr/data --manifest <train-or-dev>.json
omni data prepare --root ~/.cache/omni-rfdetr/data \
  --train-manifest <train>.json --val-manifest <dev>.json \
  --depth-manifest <labels>.json --eval-manifest <nyuv2>.json
```

`label-depth` and `prepare` accept `--dry-run` (no teacher download, no writes).
Labels are relative inverse depth, larger = nearer, from
`depth-anything/DA3MONO-LARGE`. They are not benchmark ground truth.

```python
from omni import OmniDataset

train = OmniDataset(collection, "train", ("depth",), image_size=312, horizontal_flip=0.5)
train.set_epoch(0)  # before each epoch iterator; persistent workers are unsupported
batch = OmniDataset.collate_fn([train[0]])
# batch[0]["image"] is float RGB in [0,1]
# batch[0]["targets"]["depth"]["inverse_depth"] and ["valid_mask"]
```

The training loop applies the frozen checkpoint's mean/std. Do not normalize in
the dataset.

## Training loop

`da-adapt` is the loop to use if the goal is to approach Depth Anything quality
**on Omni's protocol**.

Depth Anything V2 (Yang et al., arXiv:2406.09414) trains a synthetic teacher,
pseudo-labels real images, and distills students with a scale-shift invariant
loss plus gradient matching. Depth Anything 3 (Lin et al., arXiv:2511.10647)
predicts depth rather than disparity and is stronger on the authors' monocular
benchmark. This repo already stores that teacher's reciprocal as inverse depth.
The student is a frozen RF-DETR encoder plus the transferred V2 Small DPT
(2.73M). It is not a second copy of either paper's ViT, and Omni's crops,
ground truth, alignment and input size differ from the paper tables. Do not
paste those cells in as pass/fail numbers.

This is a **DA-inspired adaptation recipe, not a reproduction of either paper's
training run**. In particular, the trimmed inverse-depth L1, positive-scale
guard, native-grid term, optimizer schedule and sampled ordinal regularizer are
Omni engineering choices. The pairwise regularizer samples DA3 pseudo-label
pixels; it does not train on DA-2K annotations. Run ablations on the collection
validation split before treating any auxiliary term or default coefficient as
beneficial.

What transfers:

- Supervise inverse depth, not meters and not min-max normalized maps.
- Trimmed positive-scale SSI (20%) plus four-scale gradient matching, inspired
  by MiDaS / V2's scale-shift-invariant and gradient objectives. Trimming and
  these exact inverse-depth loss details are Omni-specific.
- A scale-normalized sampled ordinal term over pseudo-label pixels is an
  experimental regularizer. DA-2K measures pairwise order, but its annotations
  are held out and are not used by this loss.
- Positive scale only. The evaluator rejects a negative `scale*pred+shift` fit
  and constant maps. The loss clamps scale above zero, penalizes reversal, and
  pushes constant maps toward the target's shape.
- The primary map is bilinear-upsampled with `align_corners=False`, the same
  resize `predict()` and eval use. A quarter-weight native-grid SSI keeps the
  stride-4 head honest.
- Adapter layers (`reassemble`, `neck.convs`) use `1e-4`. The transferred fusion
  and head use `5e-5`. No decay on bias or norm. Epoch 0 trains adapters only.
- EMA `0.999`. Validation and the selected schema-1 checkpoint both use the
  same EMA weights.
- Augment with a deterministic horizontal flip and mild photometric jitter.
  Validation uses neither.
- Early stop on collection validation loss (`patience=5`). Empty/invalid
  validation supervision is an error; training loss is never used as a fallback.
  That split is not a benchmark.

Larger bases are the quality path: `seg-large` is 504, close to V2's 518.
`seg-nano` (312) remains the default smoke variant. Each size needs its own
head; a nano checkpoint does not transfer.

```bash
omni train depth --self-check
omni train depth --dry-run --collection /path/to/collection
omni train depth \
  --collection ~/.cache/omni-rfdetr/data/collections/omni-pilot-v1 \
  --output runs/depth-large \
  --config configs/depth/da-adapt.yaml \
  --variant seg-large \
  --device auto --precision fp32
```

`--config` overrides `DepthRecipe` defaults. CLI flags (`--epochs`,
`--batch-size`, `--lr`, `--limit-samples`, `--limit-batches`, ...) override the
file. `--random-head` is an ablation, not the quality recipe. `--self-check`
does not import RF-DETR or read a dataset. `--dry-run` does not download weights.

Outputs, never overwritten:

| File | Role |
|---|---|
| `depth_head.pt` | Schema-1 eval checkpoint, EMA weights, best collection-val epoch |
| `training_state.pt` | Latest raw head, EMA shadow, epoch (optimizer moments are not resumed) |
| `history.jsonl` | Per-epoch train/val loss |
| `recipe.json` | Exact hyperparameters |

```python
from omni.training import DepthRecipe
from omni.training.loop import fit_depth

recipe = DepthRecipe.from_yaml("configs/depth/da-adapt.yaml")
```

Effective batch is `batch_size * accumulation` (default 16). Gradient
accumulation weights each microbatch by its supervised-image count, including
the final partial window. Images with fewer than 16 valid pixels are skipped,
matching eval.
CUDA fp16 uses gradient scaling; an overflow skips that optimizer/EMA/scheduler
step. BF16 does not use a scaler. CPU is fp32-only.

## Eval

`omni eval depth` is unchanged: one native prediction, GT-assisted positive-scale
alignment, no TTA, no training. Primary metrics are null unless every selected
image succeeds.

```bash
omni eval depth --model omni --checkpoint runs/depth-large/depth_head.pt \
  --variant seg-large --output runs/student-eval --collection <collection>
omni eval depth --model da3 --output runs/da3-teacher --collection <collection>
omni eval compare --student runs/student-eval --teacher runs/da3-teacher \
  --output runs/teacher-gap.json
```

`compare` refuses different protocols. A gate passes only when the student is
close to **that teacher on this protocol**:

| Metric | Direction | Allowance |
|---|---|---|
| `abs_rel` | lower | relative gap ≤ 0.15 |
| `delta1` | higher | absolute drop ≤ 0.02 |
| `pair_accuracy` | higher | absolute drop ≤ 0.02 |

Other dense metrics are reported with wider allowances and are not gates.
`passed` can be true on a partial smoke subset. `publication_ready` is true
only when every overlapping dataset is a full benchmark and every gate passes.
Beating the teacher is allowed but not expected. Literature citations in the
JSON report are orientation only (`comparable: false` for paper tables).

## Verification

From a checkout, with PyTorch importable:

```bash
python -m omni train depth --self-check
python -m omni train depth --help
python -m omni eval compare --help
python -m pytest tests/test_depth_training.py tests/test_eval_compare.py \
  tests/test_depth_evaluation.py -q
```

`--self-check` asserts:

- a positive affine fit has near-zero SSI and is invariant to further positive scale/shift
- a constant map and a reversed map are worse than that fit
- fewer than 16 valid pixels are skipped
- a free inverse-depth map's loss falls under Adam
- adapter vs preserved learning rates, no decay on bias/norm, warmup-cosine, EMA
- a tiny stand-in loop writes a schema-1 checkpoint that reloads as `trained`

That does not measure NYUv2 or DA-2K. Closeness to V2/V3 is the teacher gap
above, after a real `da-adapt` run and a full `omni eval depth` of both the
student and `DA3MONO-LARGE`.
