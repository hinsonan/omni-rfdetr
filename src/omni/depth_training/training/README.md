# Depth adaptation and teacher-gap evaluation

Three jobs stay separate:

```text
omni.depth_training.data.sources / transfer / fetch     sources, transfer and fetching
omni.depth_training.data.pseudo_labels                  DA3 pseudo-label generation
omni.depth_training.data.collection                     immutable collection indexes
omni.depth_training.training.depth.build              depth-only RGB and inverse-depth view
omni.depth_training.training.depth.train / epoch           depth adaptation
omni.depth_training.eval.run / preflight / report       held-out protocol, checkpoints, failures
omni.depth_training.eval.compare / gates                 coverage-aware teacher-gap report
```

See [../README.md](../README.md) for the
preparation workflow and Python dataset API. The package is `omni.depth_training`. Benchmark images never enter a correctly prepared
training dataset, and checkpoints are never selected on NYUv2, KITTI, DA-2K or
DIODE. Held-out benchmark manifests are evaluated separately and are never
eligible for DA3 pseudo-labeling.

## Quick start

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# 1. Build labels and the depth dataset
omni data prepare depth --root "$OMNI_DATA_HOME" --name pilot-v3 --auto-label \
  --train-selection coco/train-3500-seed42 \
  --val-selection   coco/dev-300-seed42 \
  --extra-selection openimages/train-5000-seed42 \
  --eval-selection nyuv2/eval-full

# 2. Check the collection and recipe without loading a model
omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 --dry-run

# 3. Adapt the depth head
omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --output "$OMNI_DATA_HOME/runs/depth/pilot-v3" \
  --variant seg-nano --epochs 20 --batch-size 4 --accumulation 4 --precision auto

# 4. Evaluate the pinned, separate held-out benchmark selection
omni eval depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --benchmarks nyuv2 \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/pilot-v3/depth_head.pt" \
  --variant seg-nano --output "$OMNI_DATA_HOME/runs/eval/pilot-v3"
```

`--collection` accepts a bare name (`pilot-v3`), a directory, or a
`dataset.json`. A bare name needs `--root`. `--dry-run` reads metadata only;
`--self-check` runs synthetic loss/loop probes with no model or dataset.

Depth datasets contain `train/depth.jsonl` and `valid/depth.jsonl`, RGB files,
and `depth/*.npz` labels. Each JSONL row records dataset-relative image and
label receipts, geometry, validity fraction, source identity and teacher target
conventions. Optional `--test-selection` adds a separate ordinary-source test
split; it is never used for checkpoint selection. Alternatively,
`--val-fraction 0.1 --seed 42` deterministically partitions the train selection.
Extra Open Images selections are train-only and omitted from COCO image lists:
their missing annotations must not be interpreted as negative examples. COCO
annotations therefore cover only annotated source images, not every depth row.
Relative symlinks are the default; `--storage copy` makes the dataset portable
without source manifests or the original data root. A pre-existing complete,
matching cache can be joined using `--label-set NAME` instead of `--auto-label`.
Standalone `omni data label-depth` remains available for configurable and
resumable label generation. `--eval-selection` pins separate benchmark metadata
after checking for key and byte overlap with all dataset splits; evaluation may
also use explicit `--manifest` inputs. Benchmark files are not included in copied
training datasets and remain under the original data root.

## How training works

The RF-DETR encoder is frozen. Only the transferred DPT decoder adapts to the
frozen feature distribution, and the saved checkpoint contains only that head.

```mermaid
flowchart LR
    R["raw/"] --> S["selections/"]
    S --> L["labels/depth/&lt;name&gt;/"]
    L --> D["datasets/depth/&lt;name&gt;/"]
    D --> T["runs/depth/&lt;name&gt;/"]
    D --> E["runs/eval/&lt;name&gt;/"]
```

```mermaid
flowchart TD
    A["dataset.json<br/>train + valid"] --> B["OmniDataset<br/>RGB [0,1] + inverse depth"]
    B --> C["Frozen RF-DETR encoder<br/>no gradients"]
    C --> D["Transferred DPT decoder<br/>adapter projections + preserved head"]
    D --> E["Loss<br/>trimmed SSI + gradients + ranking + guard"]
    E --> F["AdamW<br/>adapter lr, preserve lr"]
    F --> G["EMA shadow"]
    G --> H["Validate on collection val<br/>never NYUv2/KITTI/DA-2K/DIODE"]
    H --> I{"val loss improved?"}
    I -- yes --> J["write depth_head.pt"]
    I -- no --> K{"patience reached?"}
    J --> K
    K -- no --> B
    K -- yes --> L["stop"]
```

Per epoch:

1. Train on the published `train` split, including any extra images; validate on `valid`.
2. Epoch 0 trains adapter projections only; later epochs train the full decoder.
3. Validation uses EMA weights; `depth_head.pt` keeps the best EMA state.
4. The base fingerprint is checked before and after the run.

```mermaid
flowchart LR
    A["omni eval depth"] --> B["preflight<br/>checksums + pinned bundle"]
    B --> C["predictor<br/>student or DA3 teacher"]
    C --> D["per-benchmark metrics<br/>DA-2K / DIODE / KITTI / NYUv2"]
    D --> E["summary.json + failures.json + previews"]
    E --> F["omni eval compare"]
```

## Data contract

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni train depth --dry-run --root "$OMNI_DATA_HOME" --collection pilot-v3
```

`OmniDataset` returns unnormalized RGB `[3,H,W]` in `[0,1]` and a depth target:

```python
{
    "image": Tensor,  # float32, [3,H,W]
    "targets": {
        "depth": {
            "inverse_depth": Tensor,  # float32, [H,W], larger = nearer
            "valid_mask": Tensor,  # bool, [H,W]
        }
    },
}
```

The loop applies the frozen checkpoint's `means`/`stds`; the dataset never
normalizes. Training resizes to the variant's native square size (`seg-nano` 312,
`seg-small` 384, `seg-medium` 432, `seg-large` 504, `seg-xlarge` 624,
`seg-2xlarge` 768). Each size needs its own head.

`omni data prepare depth --extra-selection` includes depth-only images in the
published `train` split. Validation remains the separately supplied or seeded
`valid` split, and checkpoint selection uses only its validation loss. Training
and validation losses may differ when the source corpora differ.

For labels produced by a multi-GPU `omni data label-depth` run, pass the source
selection to `--extra-selection` and the complete merged cache name to
`--label-set`. That cache must cover all selected train, valid, optional test and
extra images. Per-rank `manifest.part<rank>.json` files are transient and cannot
be used as the label set.

## Loss

Defaults follow [depth/configs/da-adapt.yaml](depth/configs/da-adapt.yaml):

- **Trimmed scale-shift-invariant L1** on inverse depth. A positive-scale
  centered OLS fit is computed per image, the largest 20% residuals are dropped,
  and the fit is recomputed. Ties at the cutoff are resolved in row-major order
  to keep the requested number of pixels. Alignment parameters are detached, so
  gradients reach the prediction, not the fit.
- **Multi-scale gradient matching** at four scales, masked at both endpoints.
  It is computed on the aligned prediction and only where the trimmed mask is
  valid. The default weight is `2.0`, i.e. the 1:2 SSI:gradient ratio of Depth
  Anything V2, which found sharpness rising monotonically from 0.5 to 4.0 on
  precise labels. Teacher pseudo-labels are precise, so that finding applies here.
- **Sampled ordinal term** over teacher-label pixels. Half the pairs are local
  neighbours, half are uniform; near-ties are ignored. This is a regularizer,
  not DA-2K supervision.
- **Positive-scale guard** mirroring evaluation: negative scales, constant maps
  and negative correlations are penalized instead of silently accepted.
- **Native-grid term** at quarter weight so the stride-4 output stays honest.
  Its target uses bilinear interpolation; a cell is supervised only when its
  entire area has valid source pixels.
- Images with fewer than 16 valid pixels are skipped, matching the evaluator's
  floor. Skips are counted and reported, never silently filtered.

`space: inverse` (default) matches Omni labels and evaluation. `space: depth`
converts both maps with a positive floor before the same alignment; this is a
different objective, not a new normalization. A penalty below the prediction
floor supplies a corrective gradient to the loss input, although a head whose
own activation is saturated may still block it. Test representation changes as
separate ablations.

## Optimizer and schedule

- Adapter projections (`reassemble`, `neck.convs`) use `lr`; the transferred
  fusion/head use `lr_preserve` (default `5e-6`, the rate Depth Anything V2 and V3
  give pretrained weights, versus `5e-5` for their new decoder). The frozen encoder
  cannot be fine-tuned here, so the transferred decoder is the only pretrained
  path left and is trained far below the new projections.
- No weight decay on bias or normalization parameters.
- Epoch 0 trains adapter projections only; later epochs train the full decoder.
- `batch_size * accumulation` is the effective batch (default 16).
- Warmup + cosine is driven by optimizer steps; gradient clipping is applied
  after accumulation.
- EMA (`0.999`) is evaluated on collection validation and is what the saved
  checkpoint contains.
- CUDA fp16 uses a gradient scaler; an overflow skips that optimizer/EMA/scheduler
  step. BF16 needs no scaler. CPU training is fp32-only.

Gradient accumulation is exact for the mean-over-images objective: each
microbatch is backward-weighted by its supervised image count and gradients are
divided once by the window's total. This includes the final partial window.

## `da-adapt.yaml` reference

The checked-in [recipe](depth/configs/da-adapt.yaml) is an experimental starting point,
not a tuned optimum. These values describe the training objective and loop;
variant, device and precision are selected separately on the CLI.

### Run and optimizer

| Key | Default | Meaning |
|---|---:|---|
| `name` | `da-adapt` | Recipe label recorded with the run; it does not change the computation. |
| `epochs` | `20` | Maximum number of epochs. Early stopping can end the run sooner. |
| `batch_size` | `4` | Images per microbatch. |
| `accumulation` | `4` | Microbatches accumulated per optimizer step; effective batch is `batch_size × accumulation` (16 by default), subject to skipped images. The final partial accumulation window is still stepped. |
| `workers` | `2` | DataLoader worker processes; use `0` to load in the main process. |
| `lr` | `0.0001` | Peak AdamW learning rate for adapter projections (`reassemble` and `neck.convs`). |
| `lr_preserve` | `0.000005` | Peak learning rate for the remaining transferred DPT fusion/head weights. |
| `weight_decay` | `0.01` | AdamW weight decay for eligible weight parameters; biases and normalization parameters receive none. |
| `warmup_fraction` | `0.05` | Fraction of optimizer steps used for linear warmup before cosine decay. |
| `min_lr` | `0.000001` | Absolute learning-rate floor for both parameter groups during cosine decay. |
| `grad_clip` | `1.0` | Maximum gradient norm, applied after accumulation and before the optimizer step. |
| `ema_decay` | `0.999` | Exponential moving-average decay. Collection validation and the saved best checkpoint use EMA weights. |
| `seed` | `42` | Seed for training order, augmentation and supported RNGs. It does not make the documented resume path fully reproducible. |

The CLI constructs the model before applying the training seed, so `--seed`
does not determine the initial weights of a `--random-head` run.

### Training augmentation

| Key | Default | Meaning |
|---|---:|---|
| `horizontal_flip` | `0.5` | Probability of a synchronized horizontal flip of RGB, depth and validity mask. Applies to training only; it is deterministic by seed, epoch and sample. |
| `photometric` | `true` | Apply color jitter to training RGB images only; validation is not augmented. |
| `brightness` | `0.2` | Brightness factor is sampled per image from `[0.8, 1.2]`. |
| `contrast` | `0.2` | Contrast factor is sampled per image from `[0.8, 1.2]`. |
| `saturation` | `0.2` | Saturation factor is sampled per image from `[0.8, 1.2]`. |
| `hue` | `0.02` | Hue offset is sampled per image from `[-0.02, 0.02]` in TorchVision's hue units. The four jitter ranges are inactive when `photometric: false`. |

### Objective and loss weights

| Key | Default | Meaning |
|---|---:|---|
| `space` | `inverse` | Apply alignment/losses to relative inverse depth, matching stored labels and evaluation. `depth` reciprocates predictions and targets (with a positive floor) and is a different objective. |
| `ssi_trim` | `0.2` | In the scale-shift-invariant term, discard the largest 20% of per-pixel fit residuals, then refit. |
| `gradient_weight` | `2.0` | Weight of multi-scale gradient matching, added to the aligned SSI loss. Depth Anything V2 found sharpness improves monotonically from 0.5 to 4.0 on precise labels and settled on a 1:2 SSI:gradient ratio. |
| `gradient_scales` | `4` | Number of gradient-loss levels, starting at full resolution and repeatedly downsampling by 2 where dimensions permit. |
| `ranking_weight` | `0.1` | Weight of the sampled ordinal/pairwise ordering loss. It uses teacher-label pixels, not DA-2K evaluation pairs. |
| `ranking_pairs` | `2048` | Maximum number of sampled ordering pairs per image; fewer may be usable when valid pixels or valid neighbors are scarce. |
| `ranking_temperature` | `1.0` | Temperature scaling the soft pairwise ranking loss; changing it changes the loss's softness/scale. |
| `ranking_local_fraction` | `0.5` | Fraction of sampled pairs drawn from local neighbors; the remainder are uniform pairs. Invalid/near-tie pairs can be discarded. |
| `stride_weight` | `0.25` | Weight of the auxiliary loss on the native stride-4 prediction, in addition to the upsampled-output loss. |
| `order_penalty` | `0.1` | Weight of the positive-scale guard, which penalizes reversed ordering and degenerate/near-constant predictions. |

### Adaptation and validation

| Key | Default | Meaning |
|---|---:|---|
| `adapt_only_epochs` | `1` | Number of initial epochs training only adapter projections. With this value, epoch 0 trains adapters; later epochs train the full depth decoder. The RF-DETR base remains frozen throughout. |
| `patience` | `5` | Stop after this many epochs without improved collection-validation loss. Best-checkpoint selection still uses that loss. |
| `min_valid_pixels` | `16` | Minimum valid target pixels for an image to contribute to the loss. Images below the floor are skipped and counted. |
| `val_diagnostics` | `64` | Maximum collection-validation images used for optional aligned teacher-label metric diagnostics per epoch. These diagnostics do not select checkpoints; `0` disables them. |

The CLI can override supported recipe values. `--variant`, `--device` and
`--precision` are CLI settings, not YAML keys; each variant requires its own
depth-head adaptation.

## Resume

**Experimental; not reproducible or integrity-safe yet.** The state stores the raw
head, EMA, optimizer, schedule position, Python RNG and CPU Torch RNG. Resume checks
the variant and base fingerprint against `depth_head.pt`, but does not bind the original
collection or precision, and does not restore CUDA RNG,
NumPy RNG or the FP16 scaler. Do not rely on resume for a real experiment.
The syntax currently requires the collection and the original arguments again:

```bash
omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --resume "$OMNI_DATA_HOME/runs/depth/pilot-v3" \
  --config src/omni/depth_training/training/depth/configs/da-adapt.yaml
```

Changing recipe parameters is refused except increasing `--epochs`. Changing that
horizon recomputes the cosine schedule rather than continuing the original one,
and can change the learning-rate trajectory abruptly. `--resume` and `--output`
must name the same directory.

## Outputs

| File | Contents |
|---|---|
| `depth_head.pt` | Schema-1 eval checkpoint: EMA weights, best collection-val epoch, diagnostics, provenance |
| `training_state.pt` | Latest raw head, EMA, optimizer, schedule and partial RNG state |
| `history.jsonl` | Per-epoch train/val losses and loss parts, stages, supervised/skipped counts, both learning rates, diagnostics and timings |
| `recipe.json` | Exact resolved hyperparameters |

Existing directories are never overwritten. Checkpoint metadata records
collection index hashes, variant, Python/torch versions, the selection rule and
the fact that held-out benchmarks were not used.

## Progress and training metrics

In an interactive terminal, the console shows separate `train` and `valid` batch
progress bars for each epoch. Their `loss` is the running mean objective over supervised images;
`supervised` counts images that contributed to the loss and `skipped` counts
images below `min_valid_pixels`. At epoch end, the summary prints the stage,
train/validation loss, best validation loss and its one-based epoch, whether this
epoch improved it, supervised/skipped counts, adapter and preserved-head learning
rates, and elapsed time. The validation pass uses EMA weights.

`history.jsonl` is the durable, machine-readable record. Its `epoch` and
`best_epoch` fields are zero-based; console epoch numbers are one-based.

| History field | Meaning |
|---|---|
| `train_loss`, `val_loss` | Mean total adaptation objective over contributing images in that split. Validation loss is computed with EMA weights and selects the checkpoint; lower is better. |
| `best_loss`, `best_epoch`, `improved`, `monitored_loss` | Best collection-validation loss so far, its zero-based epoch, whether this epoch improved it, and the current value used for selection (`val_loss`). |
| `parts` / `val_parts` | Per-image means of the individual loss terms for train / validation. These are raw component values, so they do not add directly to the total without applying the recipe weights. |
| `train_images`, `val_images` | Number of images that contributed to the reported split loss. |
| `train_skipped`, `val_skipped` | Images skipped because they had fewer than `min_valid_pixels`; these do not contribute to loss. |
| `stage` | `adapter` during the adapter-only warm-up stage, then `decoder` when the full depth decoder is trainable. The RF-DETR base remains frozen. |
| `lr`, `lr_preserve` | Current adapter-projection and remaining-decoder learning rates, respectively. `lr` is retained as the adapter-rate field. |
| `diagnostics` | Optional teacher-label depth metrics for up to `val_diagnostics` collection-validation images; see below. |
| `elapsed_seconds` | Wall time through training, validation, diagnostics and any best-checkpoint write; history/state serialization is excluded. |

The `parts` dictionaries can contain:

| Part | Meaning |
|---|---|
| `ssi` | Trimmed scale-shift-invariant absolute residual after per-image alignment. |
| `gradient` | Multi-scale gradient difference after alignment. |
| `ranking` | Sampled ordinal-ordering penalty from teacher pseudo-label pixels. |
| `penalty` | Positive-scale/order and non-degenerate-map guard. |
| `negative` | Penalty on negative inverse-depth predictions, or predictions below the positive floor in `depth` space. |
| `native` | Auxiliary objective on the native stride-4 output, before multiplying by `stride_weight`. It includes the prediction-floor penalty, but not ranking or the order penalty. |

The total upsampled loss is `ssi + gradient_weight*gradient + ranking_weight*ranking + order_penalty*penalty + negative`;
when present, `stride_weight*native` is added. Terms absent for a particular pass
are omitted. The displayed components are useful for spotting which objective is
dominating, not separate benchmark scores.

## Validation diagnostics

Each epoch evaluates the EMA head on the collection validation split. Selection
uses validation loss only. Optional `val_diagnostics: N` additionally reports
positive-scale-aligned AbsRel/δ1 against the **teacher pseudo-labels** for at most
N validation images. Those numbers monitor distillation quality; they are not
benchmark scores and do not select the checkpoint.

When present in the `diagnostics` object, `abs_rel`, `sq_rel`, `rmse`, `rmse_log`
and `log10` are error metrics (lower is better); `delta1`, `delta2` and `delta3`
are threshold accuracies (higher is better). `images` and `failures` report how
many sampled images produced metrics or failed alignment. The per-image scale/shift
alignment uses teacher labels, so these metrics indicate teacher agreement only;
they do not establish metric-depth accuracy or held-out benchmark performance.

## Training on a 16 GB T4

`seg-nano` at 312 with `batch_size: 4`, `accumulation: 4` is an intended starting
point, not a measured T4 memory guarantee. On CUDA, `--precision auto` selects FP16
when BF16 is unavailable. Actual memory, throughput and larger variants remain
unverified; reduce batch size if needed.

## Held-out evaluation

```bash
omni eval depth --root "$OMNI_DATA_HOME" \
  --collection pilot-v3 \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/pilot-v3/depth_head.pt" \
  --variant seg-nano --precision fp32 --device cuda \
  --output "$OMNI_DATA_HOME/runs/eval/pilot-v3"

omni eval depth --root "$OMNI_DATA_HOME" \
  --collection pilot-v3 --model da3 \
  --output "$OMNI_DATA_HOME/runs/eval/da3-teacher"
```

Dense benchmarks can legitimately finish with `nonpositive_alignment` failures.
Complete-set primary metrics are then `null`; `successful_only_metrics` remain
diagnostics. The comparison command handles this explicitly.

Per-image alignment is centered OLS followed by up to three refits that drop
pixels beyond one mean absolute deviation from the residual median (protocol
`omni-relative-depth-v3`). This follows the robust scale-shift fit in Depth
Anything V3: benchmark ground truth is noisy at mirrors and thin structures, and
a handful of bad annotations should not flip the fitted scale. The re-thresholding
is deterministic, so scores stay reproducible. It changes reported numbers, so
runs from `omni-relative-depth-v1` are not comparable and `omni eval compare`
will refuse the cross-protocol gap.

## Teacher-gap comparison

```bash
omni eval compare --student "$OMNI_DATA_HOME/runs/eval/pilot-v3" \
  --teacher "$OMNI_DATA_HOME/runs/eval/da3-teacher" \
  --output "$OMNI_DATA_HOME/runs/eval/teacher-gap.json"
```

- The command compares selected protocol fields, but does **not** currently prove
  that the selected images, annotations, all protocol fields or metric code match.
  Manually verify these before interpreting any comparison.
- **Paired** metrics are computed on the intersection of images both runs scored
  successfully, with per-image means for dense benchmarks and summed pair counts
  for DA-2K. Coverage and failure counts are reported.
- Gates use paired metrics: AbsRel relative gap ≤ 0.15, δ1 drop ≤ 0.02, DA-2K
  pair-accuracy drop ≤ 0.02. Other metrics are reported with wider allowances.
- `passed` can be true on a partial subset; `publication_ready` uses the runs'
  summary flags but is not a trustworthy publication-readiness certification.
- A paired bootstrap (`--bootstrap`, default 2000; `0` disables) reports the
  mean difference confidence interval and, for AbsRel, the share of images where
  the student beats the teacher.
- Literature values are orientation only (`comparable: false`). The fair ceiling
  is the pinned teacher on this protocol.

## Verification

```bash
python -m omni train depth --self-check
python -m omni train depth --dry-run --collection <collection>
python -m omni eval compare --help
python -m pytest tests/depth_training/test_training_recipe.py \
  tests/depth_training/test_training_losses.py \
  tests/depth_training/test_training_loop.py \
  tests/depth_training/test_eval_compare.py -q
```

The self-check covers SSI invariance, trimming, skipped images, ordinal ordering,
depth-space gradients, optimizer groups, warmup/cosine, EMA, checkpoint reload
and resume. It does not measure NYUv2 or DA-2K.

## Review limitations

- The trainer and losses are experimental. The order guard previously had no
  gradient because all fit statistics were detached; it now has a regression
  test, but its effect on real training is not established.
- Resume does not validate base/data/precision or restore all random/scaler state;
  interrupted artifact writes may also leave history and checkpoints inconsistent.
- The comparison can pair different selections or annotations with matching IDs,
  accepts incomplete protocol identity, and has a summary-only fallback. Its
  `comparable`, `passed` and `publication_ready` flags cannot establish fairness.
- Base fingerprints are checked only after checkpoint writes. A failed run can
  leave artifacts behind; do not use them if training did not finish successfully.
- `omni train depth --dry-run` checks collection metadata only. For full preflight
  use `omni data prepare depth --dry-run` and/or `verify_datasets` as documented in the
  depth-training README.
- No real optimization, T4 memory test, or trained benchmark quality has been
  established by the synthetic tests. Source image rights remain unresolved.
