# Depth training and evaluation

For the full COCO, DA3 and four-benchmark workflow, see [FULL_RUN.md](FULL_RUN.md).
Data preparation: [../../data/README.md](../../data/README.md). Package overview:
[../README.md](../README.md). Zero-shot detection sibling head:
[../../zero_shot/README.md](../../zero_shot/README.md).

## Commands

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

omni data prepare depth --root "$OMNI_DATA_HOME" --name pilot-v3 --auto-label \
  --train-selection coco/train-3500-seed42 \
  --val-selection   coco/dev-300-seed42 \
  --extra-selection openimages/train-5000-seed42 \
  --eval-selection  nyuv2/eval-full

omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 --dry-run
omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --output "$OMNI_DATA_HOME/runs/depth/pilot-v3" \
  --variant seg-nano --epochs 20 --batch-size 4 --accumulation 4 --precision auto

omni eval depth --root "$OMNI_DATA_HOME" --collection pilot-v3 --benchmarks nyuv2 \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/pilot-v3/checkpoints/best_model/best_model.pt" \
  --variant seg-nano --output "$OMNI_DATA_HOME/runs/eval/pilot-v3"
```

- `--collection` accepts a bare name (needs `--root`), a directory, or `dataset.json`.
- `--dry-run` reads metadata only; no model or dataset is loaded.

## Dataset layout

- `dataset.json` (`schema: 1`, `kind: "omni-depth-dataset"`), `_omni_assets.json`, `taxonomy.json`, `report.json`, and optional `evaluation.json`.
- `train/depth.jsonl`, `valid/depth.jsonl`, `<split>/<sha256>.<ext>` images, `<split>/depth/*.npz`, and available COCO `_annotations.coco.json`.
- Each `depth.jsonl` row records `sample_id`, dataset-relative `image` and `depth` asset receipts (`path`, `sha256`), source image `width`/`height`, `label_hw`, `teacher_hw`, `valid_fraction` under `targets.depth`, source identity, and teacher conventions.
- Each `.npz` label (uncompressed, read with `allow_pickle=False`) stores `inverse_depth` (`float32`/`float16`, larger = nearer, `0` where invalid), `valid_mask` (`bool`), optional `sky_mask` (`bool`), `original_wh`, and `teacher_hw`. Values are relative inverse depth (not metric, not per-image min/max normalized) on the square label grid, mapped from the whole image with no crop.
- `--test-selection` adds an ordinary test split. It is never used for selection.
- `--val-fraction 0.1 --seed 42` splits the train selection deterministically instead.
- `--extra-selection` (Open Images) is train-only and left out of COCO image lists, so missing annotations are not read as negatives.
- `--storage copy` makes the dataset portable. Symlinks are the default.
- `--label-set NAME` reuses a complete, matching label cache instead of `--auto-label`.
- `--eval-selection` pins held-out benchmarks after checking key and byte overlap with all splits. Benchmark files are not copied into training datasets.

## Training

The RF-DETR encoder is frozen. Only the transferred DPT decoder trains, and the
checkpoint stores only that head.

### Two data sources

`--collection` reads a published dataset as above. `--images DIR` trains straight from a
directory of images: the pinned DA3 teacher runs inside the training process and writes
each prediction to a cache, so only the first pass pays teacher cost.

```bash
# Optional but recommended for large corpora: warm the cache outside training.
omni data cache fill --images /data/frames --cache /data/frames.cache --batch-size 16

omni train depth --images /data/frames --cache /data/frames.cache \
    --variant seg-nano --epochs 10 --output runs/depth/imgdir-01
```

`omni data cache fill` writes the same `CacheSpec` entries the trainer reads, so a warm
cache makes the trainer find nothing to fill. It prepares images on a thread pool, groups
them by snapped grid to batch the teacher, and writes through a second pool. It is the
recommended path for a corpus of more than a few thousand images: in-loop filling calls the
teacher once per micro-batch on the training device, in series with the student step, and
cannot be parallelised across machines. Both paths can be mixed — a partly warm cache is
filled in-loop only for the missing entries.

| Flag | Meaning |
|---|---|
| `--cache` | Teacher cache; defaults to the sibling `<images>.cache` |
| `--split` | Read a named split directory (`train.txt`, `val.txt`, `manifest.json`) instead of walking the images; read-only, it only gets a `rows.idx` when it is `<cache>/splits` itself |
| `--holdout`, `--holdout-fraction` | Explicit validation paths, or the deterministic fraction (default 0.05) |
| `--stratify-by-dir` | Draw the holdout within each top-level image directory instead of over the whole tree |
| `--teacher-device`, `--teacher-precision`, `--teacher-resolution` | Teacher placement and label grid |
| `--rescan` | Bypass saved rows, the cached split and `--split`; walk the image directory and rewrite `<cache>/splits`. The only way to pick up new images |
| `--verify-bytes` | Bypass saved rows and check teacher-cache entries against per-image source digests |
| `--strict-split` | Refuse train/valid images that share an exact byte size |
| `--allow-low-disk` | Skip the cache disk preflight that refuses a cold fill which may not fit |

The scan writes `<cache>/splits/{train.txt,val.txt,manifest.json}` from a single pass, so
the partition is auditable and reproducible. `run.json` records the two list digests and
the digest of the image stat records. The same pass writes `rows.idx`, a binary index of
per-image size and modification time. A later launch reads that index instead of statting
the corpus: 216k images take seconds rather than about an hour. The index is keyed to the
image root, the manifest and both list digests, so a regenerated list, a moved root or a
portable manifest falls back to a fresh stat (with a message saying so). It caches stats,
not contents, and it is never written into a portable or read-only split. A cold read stats
with a bounded thread pool (`OMNI_SCAN_THREADS` overrides the worker count) and resolves each
directory once instead of twice per image.

A default `--images` launch reuses the cache's own split. When `<cache>/splits` was drawn from
the same image root, seed, holdout file (with the same digest), holdout fraction and
`--stratify-by-dir`, the launch prints `Reusing split <cache>/splits` and reads its rows
without walking the directory. Images added since the scan are therefore not picked up on
that path. Run with `--rescan` to walk the directory again, rewrite the split and count the
new images; a dry run with `--rescan` reports the new count but writes nothing. A stale or
incomplete generated split falls back to a scan automatically. An explicit `--split` is read
only: it never gets a `rows.idx`, so a split you supply keeps exactly its three files. Only
`<cache>/splits` itself, named explicitly, is indexed like the scan's own output.

Once an `--images` run passes preflight and its provenance is accepted, it saves
`split-rows.json` before the first epoch, so early checkpoints can reuse it. A resume with the
same image root, split files and selection options can reuse those rows without walking
the image tree or statting every image at startup. This trusts the saved membership:
new images are picked up only by a scan. As each listed image is first used, the batch
sampler resolves its path under the image root and checks its size and modification
time against the saved row before using or filling the teacher cache. A missing image or
a symlink that escapes the image root stops that resume. A changed stat stops a run-local
snapshot, but a split index (`rows.idx`) instead refreshes the stat and refills that
image's teacher label, printing a warning for the first three. `run.json` records the stat
digest of the rows the launch started from, so an image refreshed during training keeps its
earlier digest there and is refreshed again on the next launch. Same-size edits
that preserve mtime require `--verify-bytes` to detect stale teacher labels. Older runs
and unusable snapshots fall back to the usual scan or `--split` read. Use `--rescan`
to check the whole directory or `--verify-bytes` to keep an explicit split and refresh
its source stats; both bypass the index and rewrite it from current stats. A dry run
writes nothing, prints whether it reused the index (with its age) or statted fresh, and
still reads the index for an explicit `--split` unless `--verify-bytes` asks for a full
re-stat.

The cache is keyed on the resolved image root, the relative path, the teacher revision and
code revision, the teacher precision, the sky threshold, the preprocessing identity and
the storage dtype. A change to any of them is a different entry, never a stale hit. It
stores only float16 inverse depth (`0` where invalid); the mask is `depth > 0`.

Checkpoints are still selected on the validation split of the *training* data, now a
directory holdout. Never select on NYUv2, KITTI, DA-2K or DIODE.

```mermaid
flowchart TD
    A["dataset.json<br/>train + valid"] --> B["OmniDataset<br/>RGB [0,1] + inverse depth"]
    B --> C["Frozen RF-DETR encoder<br/>no gradients"]
    C --> D["Transferred DPT decoder"]
    D --> E["Loss<br/>trimmed SSI + gradients + ranking + guard"]
    E --> F["AdamW<br/>adapter lr, preserve lr"]
    F --> G["EMA"]
    G --> H["Validate on valid split<br/>never benchmarks"]
    H --> I{"selection objective improved?"}
    I -- yes --> J["write best_model.pt"]
    I -- no --> K{"patience reached?"}
    J --> K
    K -- no --> B
    K -- yes --> L["stop"]
```

Per epoch:
- By default (`adapt_only_epochs: 0`) the full decoder trains from epoch 0. Raise it to train only the adapter projections for the first N epochs.
- Validation uses EMA weights. `best_model.pt` keeps the best EMA state.
- Selection is on `selection_metric`: `val_loss` by default, or the evaluator-aligned `val_abs_rel` / `val_delta1` computed on the same validation split. Every mode is stored minimized (`val_delta1` as `1 - delta1`) so patience and best-epoch bookkeeping share one direction. Held-out benchmarks never select.
- The base fingerprint is checked before and after the run.

### Data contract

```python
{
    "image": Tensor,           # float32 [3,H,W], [0,1]; the loop applies the checkpoint's means/stds
    "targets": {"depth": {
        "inverse_depth": Tensor,   # float32 [H,W], larger = nearer
        "valid_mask": Tensor,      # bool [H,W]
    }},
}
```

- Native square sizes: `seg-nano` 312, `seg-small` 384, `seg-medium` 432, `seg-large` 504, `seg-xlarge` 624, `seg-2xlarge` 768.
- Extra depth-only images are in `train`. Validation and checkpoint selection use only `valid`.
- Validation loss is also grouped by source: a sample's explicit `source`, else its top-level directory, else `root`. Those per-source means are written to `history.jsonl` as `val_sources`.

### Loss

Defaults are in [configs/da-adapt.yaml](configs/da-adapt.yaml).
The optional [configs/da-adapt-v2.yaml](configs/da-adapt-v2.yaml) recipe targets ordinal ordering (DA-2K), SSI overfitting, and long-epoch EMA stability; select it with `--config`.

- **Trimmed SSI L1** on inverse depth: prediction and target are each normalized to zero median and unit mean absolute deviation on valid pixels (differentiable), so the loss is affine-invariant without a detached fit. The largest 20% residuals are dropped; validation keeps every pixel.
- **Multi-scale gradient matching** on a masked 2×2-average pyramid over the normalized maps, 4 levels, weight 2.0. Pooled cells are kept only where all four source pixels are valid, so a high-frequency edge is averaged rather than aliased by strided subsampling.
- **Sampled ordinal ranking**: half local neighbors, half uniform pairs on the normalized maps, weight 0.1. Uses teacher labels, not DA-2K pairs.
- **Positive-scale guard**: hinge when the prediction/target correlation drops below 0.1, plus a variance floor for constant maps.
- **Native-grid term**, weight 0.25, when the head output and target resolutions differ. The DPT head now predicts at the dataset resolution, so this term is inactive by default.
- Images with fewer than 16 valid pixels are skipped and counted.
- `space: inverse` (default) matches labels and evaluation. `space: depth` is a different objective.

### Optimizer and schedule

- Adapter projections (`reassemble`, `neck.convs`) use `lr` (2e-4). Transferred fusion/head weights use `lr_preserve` (4e-5).
- No weight decay on biases or normalization parameters.
- Warmup and cosine decay per optimizer step. Gradient clipping after accumulation.
- EMA decay is a ceiling: the step-based ramp `min(decay, (1+n)/(10+n))` reaches 0.995 after roughly 1,790 optimizer steps, or 0.999 after roughly 8,990 with v2. Effective batch is `batch_size × accumulation` (default 16).
- Gradient accumulation weights each microbatch by its supervised image count, so it matches a single batch over the window.
- CUDA FP16 uses a gradient scaler. A skipped overflow skips that optimizer, EMA and scheduler step. BF16 needs no scaler. CPU is FP32 only.

### Recipe reference (`da-adapt.yaml`)

The recipe is a starting point, not a tuned optimum. Variant, device and precision are CLI settings.

| Group | Key defaults |
|---|---|
| Run | `epochs` 20, `batch_size` 4, `accumulation` 4, `workers` 2, `grad_clip` 1.0, `seed` 42 |
| Optimizer | `lr` 2e-4, `lr_preserve` 4e-5, `weight_decay` 0.01, `warmup_fraction` 0.05, `min_lr` 1e-6, `ema_decay` 0.995 |
| Augmentation (train only) | `horizontal_flip` 0.5, `crop_prob` 0.5 with `crop_scale` 0.5–1.0 and `crop_ratio` 0.75–1.33 (depth and masks cropped with the RGB), `photometric: true`, brightness/contrast/saturation 0.2, hue 0.02 |
| Loss | `space` inverse, `ssi_trim` 0.2, `gradient_weight` 2.0, `gradient_scales` 4, `ranking_weight` 0.1, `ranking_pairs` 2048, `ranking_temperature` 1.0, `ranking_local_fraction` 0.5, `stride_weight` 0.25, `order_penalty` 0.1, `negative_weight` 1.0, `mask_erode_px` 0 |
| Schedule and validation | `adapt_only_epochs` 0, `patience` 5, `min_valid_pixels` 16, `val_diagnostics` 512 (0 disables), `selection_metric` `val_loss` |

Notes:
- The CLI seeds Python, NumPy and Torch before the model is built, so `--seed` also fixes the initial weights of a `--random-head` run.
- `val_diagnostics` samples the validation split by even stride and reports evaluator-aligned teacher agreement (`abs_rel`, `delta1`, …) plus a failure rate. It drives selection when `selection_metric` is `val_abs_rel` or `val_delta1`; it never reads a held-out benchmark.

## Outputs

| File | Contents |
|---|---|
| `checkpoints/best_model/best_model.pt`, `checkpoints/best_model/depth_head.pt` | The best checkpoint saved twice as separate identical wrapped payloads (schema/kind/fingerprint + `depth_head_state_dict`), both inside the `best_model/` directory |
| `checkpoints/training_state.pt` | Latest raw head, EMA, optimizer, schedule, FP16 scaler, Python/NumPy/CPU/CUDA RNG state |
| `history.jsonl` | Per-epoch losses, per-source validation losses, selection metric and objective, diagnostic failure rate, loss parts, stage, counts, learning rates, timing, peak GPU memory |
| `recipe.json` | Resolved hyperparameters |
| `run.json` | Provenance written at start: the launching command (`argv`, shell-quoted `line`, `cwd`), the resolved CLI arguments, git commit and dirty flag, identity hashes, hardware and versions. Updated at the end with status and final/best epoch |
| `checkpoints/epoch-NNNN/` | One directory per epoch, holding the EMA head (`epoch-NNNN.pt`), its task-named copy (`depth_head.pt`) and the resumable snapshot (`state-NNNN.pt`). Newest `--keep-checkpoints` (default 5) epoch directories are kept, plus the best epoch (`--keep-best`, default 1), which is also saved to `checkpoints/best_model/best_model.pt` and `checkpoints/best_model/depth_head.pt`. All model files live under `checkpoints/`; earlier flat/grouped layouts are still recognized on resume and pruned by the same rule |
| `jobs/epoch-NNNN.json` | Commit records written after each epoch's checkpoint and history row are on disk |
| `jobs/final.json` | Final commit record written when the run finishes |
| `plots/*.png` | Loss, loss parts, learning rate, supervision, timing, memory, diagnostics; regenerated by the background worker |
| `reports/epoch-NNNN/status.json` | Plot status per epoch: `done`, `skipped` (superseded by a newer epoch) or `failed` with the reason |
| `cache-stats.json` | `--images` runs only: cache path, fill counters, failure count, best epoch and loss |
| `split-rows.json` | `--images` runs only: source stat pairs bound to the split files for reuse on resume |

- Plots and reports are produced by a CPU-only worker process that reads only `history.jsonl` and `jobs/`. It never imports torch or uses the GPU. Training continues if it fails; `--no-report` disables it.
- Metrics use torchmetrics inside the synchronous validation pass, on CPU-side values. Zero-shot validation mAP50 selects checkpoints; mAP50-95 is logged but not used for selection. Depth diagnostics come from `omni.metrics.depth.DepthDiagnostics`, which matches `pseudo_label_diagnostics` exactly.
- Resume checks collection, variant and precision; `--allow-mismatch` can relax collection and precision differences, and the override is recorded in `run.json`.
- Existing run directories are never overwritten.
- Checkpoints record collection hashes, variant, Python and torch versions, and that benchmarks were not used.
- `history.jsonl` epoch fields are zero-based. Console epochs are one-based.
- Loss parts are raw per-image means. They do not add to the total without the recipe weights.
- Total: `ssi + gradient_weight·gradient + ranking_weight·ranking + order_penalty·penalty + negative_weight·negative`, plus `stride_weight·native` when present.

## Resume (experimental)

Not reproducible or integrity-safe yet. Do not rely on it for a real experiment.

```bash
omni train depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --resume "$OMNI_DATA_HOME/runs/depth/pilot-v3" \
  --config src/omni/depth/training/configs/da-adapt.yaml
```

- Checks the collection identity, variant, precision and recipe against `best_model.pt`. `--allow-mismatch` can relax collection and precision differences and is recorded in `run.json`.
- Restores optimizer, scheduler, EMA, RNG and FP16 scaler state.
- On `--resume`, `--epochs`, `--patience` and `--selection-metric` can be adjusted. Changing `selection_metric` re-selects `best_model.pt` from the saved history; changing `--epochs` recomputes the cosine schedule and can change the learning rate abruptly.
- The recipe gained `selection_metric`, `negative_weight` and `mask_erode_px`, and `val_diagnostics` defaulted to 64 before this revision. A run started under the old recipe will fail the identity check on resume; `--allow-mismatch` records the difference and proceeds.
- `--resume` and `--output` must name the same directory.

## Held-out evaluation

```bash
omni eval depth --root "$OMNI_DATA_HOME" --collection pilot-v3 \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/pilot-v3/checkpoints/best_model/best_model.pt" \
  --variant seg-nano --precision fp32 --device cuda \
  --output "$OMNI_DATA_HOME/runs/eval/pilot-v3"

omni eval depth --root "$OMNI_DATA_HOME" --collection pilot-v3 --model da3 \
  --output "$OMNI_DATA_HOME/runs/eval/da3-teacher"
```

- Dense benchmarks can finish with `nonpositive_alignment` failures. Complete-set primary metrics are then `null`, and `successful_only_metrics` are diagnostics only.
- Alignment: centered OLS followed by up to three robust refits; `protocol.json` records the version as `omni-relative-depth-v4-improved-kitti`. Runs from `omni-relative-depth-v1` or `-v3` are not comparable, and `omni eval compare` refuses the gap.

## Teacher-gap comparison

```bash
omni eval compare --student "$OMNI_DATA_HOME/runs/eval/pilot-v3" \
  --teacher "$OMNI_DATA_HOME/runs/eval/da3-teacher" \
  --output "$OMNI_DATA_HOME/runs/eval/teacher-gap.json"
```

- Paired metrics use images both runs scored successfully.
- Gates: AbsRel relative gap ≤ 0.15, δ1 drop ≤ 0.02, DA-2K pair-accuracy drop ≤ 0.02.
- `--bootstrap` (default 2000, 0 disables) gives confidence intervals.
- `passed` can be true on a partial subset. `publication_ready` is not a trustworthy certification.
- Literature values are for orientation only (`comparable: false`). The fair ceiling is the pinned teacher on this protocol.

## Verification

```bash
python -m omni train depth --dry-run --collection <collection>
python -m pytest tests/depth/training/test_training_recipe.py \
  tests/depth/training/test_training_losses.py \
  tests/depth/training/test_training_loop.py \
  tests/depth/eval/test_eval_compare.py -q
```

The loss and loop tests cover SSI invariance, trimming, skipped images, ordinal ordering,
depth-space gradients, optimizer groups, warmup/cosine, EMA, checkpoint reload and
resume. They run on synthetic CPU fixtures and do not measure NYUv2 or DA-2K.

## Limitations

- Trainer, losses, resume and comparison are experimental.
- The order guard had no gradient before, because all fit statistics were detached. It has a regression test now, but its effect on real training is not established.
- Resume checks the base fingerprint, collection identity, variant, precision and recipe, and restores RNG and FP16 scaler state. It has only been tested on CPU fixtures and one short CUDA smoke run; an interrupted-and-resumed GPU run has not been compared with an uninterrupted one. Interrupted writes before the job file can leave history and checkpoints out of step; the job file is the commit point.
- The comparison can pair different selections with matching IDs and accepts incomplete protocol identity. Its flags cannot establish fairness. Verify selections and metric code manually.
- Base fingerprints are checked only after checkpoint writes. A failed run can leave artifacts. Do not use them if training did not finish.
- `--dry-run` checks collection metadata only. Use `omni data prepare depth --dry-run` or `omni data verify` for data preflight.
- No real optimization, T4 memory test, or trained benchmark quality is established by the synthetic tests. Memory on a 16 GB T4 at `seg-nano`, 312, batch 4 × accumulation 4 is an intended starting point, not a measured guarantee. Reduce the batch size if needed.
- Source image rights remain unresolved.
- The image-directory path keys the cache on path and stat, not on image bytes. A rename is a miss; a same-size in-place edit that preserves the modification time is served stale. Add `--verify-bytes` for a corpus that is restored or copied rather than written once.
- A cache entry is verified once per training process and then trusted for the remaining epochs; only `--verify-bytes` re-verifies every epoch. A file replaced mid-run with an identical size and mtime is not detected without it.
- `omni data cache fill` and the trainer must agree on `--teacher-resolution`, `--teacher-precision`, `--sky-threshold` and the image root, or the prefill is a miss and the trainer fills in-loop.
- A second GPU (`--teacher-device cuda:1`) removes VRAM contention but not serialisation: the in-loop fill runs synchronously inside the batch sampler on the main thread, so the training step still waits for each fill. Warm the cache with `omni data cache fill` to take that serialisation out of the run.
- `mtime_ns` granularity is a filesystem property. On a 1-second-tick network volume, two writes with equal size in the same tick are indistinguishable. Measure before relying on sub-second freshness.
- A teacher cache is not append-only across settings: changing `--teacher-precision`, `--teacher-resolution` or the sky threshold writes a disjoint key set into the same tree. `omni data cache prune` reports those entries as orphans.
