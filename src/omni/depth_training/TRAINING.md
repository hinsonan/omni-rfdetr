# Depth adaptation and teacher-gap evaluation

Three jobs stay separate:

```text
omni.depth_training.generate_data.download               download, integrity and CLI
omni.depth_training.generate_data.labels       DA3 pseudo-label generation
omni.depth_training.generate_data.collection         immutable multitask collection indexes
omni.depth_training.dataset            depth-only RGB and inverse-depth view
omni.depth_training.loop               depth adaptation
omni.depth_training.eval_depth         held-out protocol, checkpoints, failures
omni.depth_training.eval.compare       coverage-aware teacher-gap report
```

See [README.md](README.md) for the
preparation workflow and Python dataset API. The package is `omni.depth_training`. Benchmark images never enter a correctly prepared
training collection, and checkpoints are never
selected on NYUv2, KITTI, DA-2K or DIODE. `omni data prepare` already rejects
train/val overlap with the pinned held-out bundle, including identical RGB bytes
under a different image key.

## Data contract

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"
omni train depth --dry-run --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2"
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

## Loss

Defaults follow [configs/da-adapt.yaml](configs/da-adapt.yaml):

- **Trimmed scale-shift-invariant L1** on inverse depth. A positive-scale
  centered OLS fit is computed per image, the largest 20% residuals are dropped,
  and the fit is recomputed. Alignment parameters are detached, so gradients
  reach the prediction, not the fit.
- **Multi-scale gradient matching** at four scales, masked at both endpoints.
  It is computed on the aligned prediction and only where the trimmed mask is
  valid.
- **Sampled ordinal term** over teacher-label pixels. Half the pairs are local
  neighbours, half are uniform; near-ties are ignored. This is a regularizer,
  not DA-2K supervision.
- **Positive-scale guard** mirroring evaluation: negative scales, constant maps
  and negative correlations are penalized instead of silently accepted.
- **Native-grid term** at quarter weight so the stride-4 output stays honest.
- Images with fewer than 16 valid pixels are skipped, matching the evaluator's
  floor. Skips are counted and reported, never silently filtered.

`space: inverse` (default) matches Omni labels and evaluation. `space: depth`
converts both maps with a positive floor before the same alignment; this is a
different objective, not a new normalization. Test representation changes as
separate ablations.

## Optimizer and schedule

- Adapter projections (`reassemble`, `neck.convs`) use `lr`; the transferred
  fusion/head use `lr_preserve` (default half).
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

## Resume

**Experimental; not reproducible or integrity-safe yet.** The state stores the raw
head, EMA, optimizer, schedule position, Python RNG and CPU Torch RNG. It does not
bind the original base, collection or precision, and does not restore CUDA RNG,
NumPy RNG or the FP16 scaler. Do not rely on resume for a real experiment.
The syntax currently requires the collection and the original arguments again:

```bash
omni train depth --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2" \
  --resume runs/depth-nano --config src/omni/depth_training/configs/da-adapt.yaml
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
| `history.jsonl` | Per-epoch train/val loss, stages, skips, diagnostics, timings |
| `recipe.json` | Exact resolved hyperparameters |

Existing directories are never overwritten. Checkpoint metadata records
collection index hashes, variant, Python/torch versions, the selection rule and
the fact that held-out benchmarks were not used.

## Validation diagnostics

Each epoch evaluates the EMA head on the collection validation split. Selection
uses validation loss only. Optional `val_diagnostics: N` additionally reports
positive-scale-aligned AbsRel/δ1 against the **teacher pseudo-labels** for at most
N validation images. Those numbers monitor distillation quality; they are not
benchmark scores and do not select the checkpoint.

## Training on a 16 GB T4

`seg-nano` at 312 with `batch_size: 4`, `accumulation: 4` is an intended starting
point, not a measured T4 memory guarantee. On CUDA, `--precision auto` selects FP16
when BF16 is unavailable. Actual memory, throughput and larger variants remain
unverified; reduce batch size if needed.

## Held-out evaluation

```bash
omni eval depth --root "$OMNI_DATA_HOME" \
  --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2" \
  --checkpoint runs/depth-nano/depth_head.pt --variant seg-nano \
  --precision fp32 --device cuda --output runs/depth-nano-eval

omni eval depth --root "$OMNI_DATA_HOME" \
  --collection "$OMNI_DATA_HOME/collections/omni-pilot-v2" \
  --model da3 --output runs/da3-teacher-eval
```

Dense benchmarks can legitimately finish with `nonpositive_alignment` failures.
Complete-set primary metrics are then `null`; `successful_only_metrics` remain
diagnostics. The comparison command handles this explicitly.

## Teacher-gap comparison

```bash
omni eval compare --student runs/depth-nano-eval --teacher runs/da3-teacher-eval \
  --output runs/teacher-gap.json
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
python -m pytest tests/test_training_recipe.py tests/test_training_losses.py \
  tests/test_training_loop.py tests/test_eval_compare.py -q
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
  use `omni data prepare --dry-run` and/or `verify_datasets` as documented in the
  depth-training README.
- No real optimization, T4 memory test, or trained benchmark quality has been
  established by the synthetic tests. Source image rights remain unresolved.
