# Training, fine-tuning, and merging guide

A short, practical guide to training your own depth or zero-shot adapter on a frozen RF-DETR Seg base, evaluating it, and packaging it into a portable bundle.

For full flag references and internals, see [src/omni/depth/training/README.md](../src/omni/depth/training/README.md), [src/omni/zero_shot/README.md](../src/omni/zero_shot/README.md), and [src/omni/models/README.md](../src/omni/models/README.md).

## Before you start

- The RF-DETR base always stays **frozen**. Fixed-class `det` and `seg` outputs do not change.
- Checkpoint selection always uses the training data's **validation split** (`valid` or the `--images` holdout), never held-out benchmarks (`nyuv2`, `kitti`, `da2k`, `diode`, or LVIS test).
- Use a new `--output` directory for every fresh run.
- `--resume` only continues an interrupted run on the **same** dataset, variant, and recipe. There is no `--init-checkpoint` flag to continue training from a different released adapter on new data.
- Data root: commands below use `$OMNI_DATA_HOME`. When it is unset, Omni defaults to `~/.cache/omni-rfdetr/data` (`omni data status` shows the resolved paths). Export it first if you want a different location, for example `export OMNI_DATA_HOME="$PWD/data"`.
- Environment: `environment.yml` already installs the core dependencies plus `[train,eval,depth,export,dev]`; `environment-cpu.yml` installs `[eval,export,dev]`. Each section below lists the extra packages or pinned sources its commands need beyond those.

## Starting recipes

Pick a starting point by dataset size and GPU:

| Task | Dataset size | Model | Epochs | Batch x Accum | LR | Notes |
|---|---|---|---:|---:|---:|---|
| Depth | 500 to 5k images | Omni-RF-DETR nano (312px) | 10 to 20 | 4 x 4 | `2e-4` | Good on 16 GB GPUs |
| Depth | 50k+ images | Omni-RF-DETR nano or Omni-RF-DETR large | 20 to 30 | 4 x 4 | `2e-4` | Warm cache first with `omni data cache fill` |
| Zero-shot | 5k to 20k images | Omni-RF-DETR nano (576px) | 10 | 8 x 1 | `1e-3` | Uses `zsd-adapt.yaml` defaults |
| Zero-shot | OV-LVIS full (97k) | Omni-RF-DETR large (504px) | 20 | 8 x 1 | `1e-3` | Matches the released Omni-RF-DETR large recipe |

Default configs live in:
- Depth: `src/omni/depth/training/configs/da-adapt.yaml`
- Zero-shot: `src/omni/zero_shot/training/configs/zsd-adapt.yaml`

Pass `--precision bf16` on Ampere+ GPUs (or leave `--precision auto`).

---

## 1. Train the depth adapter

### Dependencies

The `environment.yml` GPU environment already includes `train`, `depth`, `eval`, `export`, and `dev`. The DA3 teacher used by `omni data cache fill`, `omni data label-depth`, `omni data prepare depth --auto-label`, and `omni train depth --images` additionally needs the `pseudo` extra and the pinned DA3 source; NYUv2 data preparation and evaluation need the `data` extra. From the repository root:

```bash
# GPU environment.yml: only the extras it does not preinstall.
python -m pip install -e '.[pseudo,data]'
# CPU environment-cpu.yml: add the training/depth extras as well.
# python -m pip install -e '.[train,depth,pseudo,data,export]'

# Pinned DA3 source; --no-deps keeps its application/export dependencies from
# replacing torch or downgrading numpy.
python -m pip install --no-deps \
  'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
```

Training from a published collection without teacher auto-labeling needs only the `train`/`eval` extras (and `depth` for the transformers pin).

### From your own image folder (no labels needed)

```bash
# Optional for large folders: prefill the DA3 teacher cache once
omni data cache fill --images /data/my-images --cache /data/my-images.cache \
  --batch-size 16 --device cuda

# Preflight check (no training, no writes)
omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --batch-size 4 --accumulation 4 \
  --output runs/depth/my-images --dry-run

# Train
omni train depth --images /data/my-images --cache /data/my-images.cache \
  --variant seg-nano --epochs 10 --batch-size 4 --accumulation 4 \
  --output runs/depth/my-images
```

### From a published depth collection

```bash
omni train depth --root "$OMNI_DATA_HOME" --collection my-depth \
  --variant seg-nano --epochs 20 --batch-size 4 --accumulation 4 \
  --output "$OMNI_DATA_HOME/runs/depth/my-depth"
```

Useful depth architecture flags (recorded automatically in checkpoints):
- Default flags already include the RGB residual refiner, RGB side pyramid, cross-stage mixer, and global FiLM.
- `--depth-encoder-adapters` adds optional depth-only LoRA/residual deltas on a separate side stream without touching detector/segmentation weights.
- `--selection-metric` defaults to `val_abs_rel_macro` (also accepts `val_loss`, `val_abs_rel`, `val_delta1`).

### Evaluate depth

```bash
omni eval depth --root "$OMNI_DATA_HOME" --collection my-depth \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/my-depth/checkpoints/best_model/best_model.pt" \
  --variant seg-nano --benchmarks nyuv2 \
  --output "$OMNI_DATA_HOME/runs/eval/my-depth"
```

Compare against the DA3 teacher with the same protocol:

```bash
omni eval compare --student "$OMNI_DATA_HOME/runs/eval/my-depth" \
  --teacher "$OMNI_DATA_HOME/runs/eval/da3-teacher"
```

Output depth is **relative inverse depth** (larger = nearer), not metric depth. Inference
normalizes each depth map to `[0, 1]` per image while preserving ordering; apply your own
post-processing or display normalization (percentile, quantile, log, colormap) as needed.

---

## 2. Train the zero-shot adapter

The same checkpoint powers both **zero-shot** (class names only) and **few-shot** (boxed support examples).

`omni train detect` and `omni eval detect` need the `train`/`eval` extras (both include `scipy`; the conda environments also provide it). On the first run that builds a text bank, Omni downloads the frozen SigLIP 2 text encoder `google/siglip2-base-patch16-224` from Hugging Face, so that first run needs network access. Later runs reuse the Hugging Face cache; set `HF_HOME` to relocate it or `HF_HUB_OFFLINE=1` after the first download. `transformers` comes from the `depth` extra or the `rfdetr` dependency.

```bash
# Preflight check (validates indexes and hashes)
omni train detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto \
  --output "$OMNI_DATA_HOME/runs/detection/my-zsd" --dry-run

# Train
omni train detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto \
  --output "$OMNI_DATA_HOME/runs/detection/my-zsd"
```

Useful zero-shot flags:
- `--resolution`: custom square input size (multiple of 12 for `seg-nano`, 24 for other variants).
- `--use-synonyms`: adds synonym prompts from `classes.json`.
- `--patience`: early stopping on base validation `mAP50` (default `3`).
- `--template`: text template containing `{class}` (default primary template `a photo of a {class}`). Supplying it replaces the default 9-template ensemble listed under `templates` in `zsd-adapt.yaml` with that single template. `omni eval detect --template` likewise overrides the checkpoint's template(s) with one single template.

### Evaluate zero-shot or few-shot

```bash
# Zero-shot on novel classes
omni eval detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --mode zsd --output "$OMNI_DATA_HOME/runs/eval/my-zsd"

# Sanity check on base validation split
omni eval detect --root "$OMNI_DATA_HOME" --dataset my-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --mode standard --output "$OMNI_DATA_HOME/runs/eval/my-zsd-base"

# Few-shot curve (requires support.jsonl and query.jsonl)
omni eval detect --root "$OMNI_DATA_HOME" --dataset my-fsod \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --mode fsod --shots 1 2 5 10 --alpha 0.5 \
  --output "$OMNI_DATA_HOME/runs/eval/my-fsod"
```

---

## 3. Resume an interrupted run

`--resume` and `--output` must point to the same run directory:

```bash
omni train depth --root "$OMNI_DATA_HOME" --collection my-depth \
  --resume "$OMNI_DATA_HOME/runs/depth/my-depth" \
  --output "$OMNI_DATA_HOME/runs/depth/my-depth"
```

Same pattern works for `omni train detect`. Resume checks variant, base fingerprint, precision, and recipe. Resume is experimental; verify the restored epoch and metrics in `history.jsonl`.

---

## 4. What to watch during training

Every run writes:
- `checkpoints/best_model/best_model.pt`: the best EMA adapter checkpoint.
- `history.jsonl`: one JSON line per epoch (train/val loss, selection metric, learning rate, timing).
- `plots/*.png`: updated by a background CPU worker (use `--no-report` to disable).
- `run.json`: launching command, git commit, hardware, and resolved settings.

Healthy signs:
- **Depth:** validation `abs_rel` trends down and `delta1` trends up; `selection_guard` rejections appear only occasionally.
- **Zero-shot:** base validation `mAP50` climbs smoothly before plateauing and triggering early stopping.
- **Quick sanity check first:** add `--epochs 1 --limit-batches 20` on a new dataset before launching a long run.

---

## 5. Merge adapters into a portable bundle

You can package **both** adapters together, or just **one** adapter (depth-only or prompt-only). Both heads must come from the same RF-DETR Seg variant and frozen base.

```bash
omni model merge --out releases/omni-rf-detr-nano \
  --variant seg-nano \
  --depth-checkpoint "$OMNI_DATA_HOME/runs/depth/my-depth/checkpoints/best_model/best_model.pt" \
  --prompt-checkpoint "$OMNI_DATA_HOME/runs/detection/my-zsd/checkpoints/best_model/best_model.pt" \
  --base-weights ~/.roboflow/models/rf-detr-seg-nano.pt --include-base \
  --depth-eval "$OMNI_DATA_HOME/runs/eval/my-depth" \
  --prompt-eval "$OMNI_DATA_HOME/runs/eval/my-zsd" \
  --hf-repo hinsonan/omni-rf-detr-nano
```

Note on mixed resolutions: in the nano bundle, closed-set det/seg and depth run at the native `312px` input; prompt paths resize to the `576px` prompt-head resolution inside the model/ONNX graph. `model.json` records `resolution`, `prompt_resolution` and `depth_resolution` automatically.

### Verify the merged bundle

```python
from omni import load_model_bundle

model = load_model_bundle("releases/omni-rf-detr-nano", device="cuda").model
out = model.predict("image.jpg", tasks={"det", "seg", "depth"})
print(sorted(out.keys()))
```

`load_model_bundle` verifies every SHA-256 hash in `model.json` before loading `pytorch_models/omni_rfdetr.pt`. When ready to publish to Hugging Face, run `omni model upload releases/omni-rf-detr-nano --repo-id hinsonan/omni-rf-detr-nano --dry-run` first.
