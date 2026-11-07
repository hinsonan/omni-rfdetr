# Zero-shot detection adapter

Train one small open-vocabulary adapter on COCO base classes so the frozen
RF-DETR detector can name objects it was never trained on. The adapter maps
pooled region features into the frozen SigLIP 2 text space; at evaluation the
class bank is swapped for novel class names, so no novel image is needed.

The same checkpoint also serves few-shot evaluation: support-image prototypes
replace the text vectors, with no second training run.

## Data flow

```mermaid
flowchart LR
    R["raw/"] --> S["selections/"]
    S --> L["labels/detection/&lt;selection&gt;/"]
    L --> D["datasets/detection/&lt;name&gt;/"]
    D --> T["runs/detection/&lt;name&gt;/"]
    D --> E["runs/eval/&lt;name&gt;/"]
```

## Layout

| Module | Role |
|---|---|
| `recipe.py` | `ZeroShotRecipe`, `ZeroShotHead`, YAML/JSON loading and validation |
| `dataset.py` | `DetectionDataset` and collation over `base.jsonl` |
| `index.py` | torch-free `read_partition`, `deterministic_split`, `image_key` |
| `text.py` | `TextBank`, `build_text_bank`, prompt templates and synonyms |
| `matching.py` | `iou_matrix`, greedy `match_queries` |
| `losses.py` | sigmoid `focal_alignment_loss` |
| `epoch.py` | one train/validation epoch and its summary |
| `train.py` | `train_zero_shot`: frozen base, optimizer, EMA, selection |
| `checkpoint.py` | `save_zero_shot_head` / `load_zero_shot_head` |
| `metrics.py` | `detection_metrics`, `average_precision`, `iou_matrix` |
| `eval.py` | `detect_open_vocab`, `score_rows`, `evaluate_detection` |
| `eval_config.py` | `ZeroShotEvalConfig` |
| `fsod.py` | `evaluate_fsod`, `support_prototypes`, `nested_support_rows` |
| `cli.py` | `omni train detect` and `omni eval detect` |
| `configs/zsd-adapt.yaml` | default recipe |

## Prerequisites

Build detection datasets first. `oi-coco-zsd` supplies `base.jsonl` and
`novel.jsonl`; `oi-coco-10shot` adds `support.jsonl` and `query.jsonl`.

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

omni data prepare --root "$OMNI_DATA_HOME" --kind detection --protocol zsd \
  --name oi-coco-zsd \
  --base-selection  coco/train-3500-seed42 \
  --novel-selection openimages/train-5000-seed42 \
  --min-instances 20

omni data prepare --root "$OMNI_DATA_HOME" --kind detection --protocol fsod \
  --name oi-coco-10shot --shots 10 \
  --base-selection  coco/train-3500-seed42 \
  --novel-selection openimages/train-5000-seed42 \
  --min-instances 20
```

Build the few-shot dataset once at the largest shot count you want: 1, 2, 5 and
10 shots are nested subsets of the same deterministic ordering.

## CLI

### Train

```bash
omni train detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd \
  --output "$OMNI_DATA_HOME/runs/detection/zsd" \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto
```

| Flag | Meaning |
|---|---|
| `--dataset` | Detection dataset name, directory or `dataset.json` |
| `--output` | Fresh run directory; required unless `--resume` pins it |
| `--config` | Recipe YAML or JSON; defaults match `configs/zsd-adapt.yaml` |
| `--variant` | RF-DETR Seg variant; the frozen base must match the checkpoint |
| `--epochs`, `--batch-size`, `--accumulation` | Run length and effective batch |
| `--lr`, `--weight-decay`, `--warmup-fraction`, `--min-lr`, `--ema-decay` | Optimizer and schedule |
| `--template` | Text prompt containing `{class}` |
| `--use-synonyms` | Render each class's synonyms as extra prompts |
| `--match-iou`, `--ignore-iou` | Greedy query-assignment band |
| `--focal-alpha`, `--focal-gamma` | Sigmoid focal loss |
| `--val-fraction`, `--patience` | Deterministic base holdout and early stopping |
| `--proto-weight`, `--ways`, `--shots` | Reserved episodic settings; keep `proto-weight` at 0 |
| `--limit-samples`, `--limit-batches` | Smoke limits |
| `--dry-run` | Read dataset metadata only; no torch, model or writes |
| `--self-check` | Synthetic CPU loss/loop probe; no RF-DETR or dataset |

```bash
# Inspect first
omni train detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd --dry-run

# Wiring smoke test
omni train detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd \
  --output "$OMNI_DATA_HOME/runs/detection/smoke" \
  --epochs 1 --limit-batches 20
```

### Evaluate

```bash
# Zero-shot: novel text bank only
omni eval detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/detection_head.pt" \
  --mode zsd --output "$OMNI_DATA_HOME/runs/eval/zsd"

# Zero-shot: also report the base plus novel bank
omni eval detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/detection_head.pt" \
  --mode zsd --generalized --output "$OMNI_DATA_HOME/runs/eval/zsd-generalized"

# Base sanity check: did alignment preserve COCO accuracy?
omni eval detect --root "$OMNI_DATA_HOME" --dataset oi-coco-zsd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/detection_head.pt" \
  --mode standard --output "$OMNI_DATA_HOME/runs/eval/standard"

# Few-shot curve from one 10-shot build
omni eval detect --root "$OMNI_DATA_HOME" --dataset oi-coco-10shot \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/detection_head.pt" \
  --mode fsod --shots 1 2 5 10 --alpha 0.5 \
  --output "$OMNI_DATA_HOME/runs/eval/fsod"
```

| Flag | Meaning |
|---|---|
| `--mode {zsd,fsod,standard}` | Which partition and class bank to score |
| `--generalized` | Add a base ∪ novel block for `zsd` |
| `--alpha` | Text weight when blending text and visual scores |
| `--shots` | Few-shot counts to report as one curve |
| `--support-aggregate {per_image,per_box}` | How support boxes become a prototype |
| `--threshold` | Minimum cosine score; **not** a probability |
| `--nms-iou`, `--top-k` | Per-class NMS and cap |
| `--previews` | Detection preview panels; `0` disables |
| `--dry-run` | Validate dataset paths; no model or writes |

## How training works

The RF-DETR base never receives gradients. Only `PromptHead.adapter` and a
scalar log-temperature are optimized, so the checkpoint stays a small sibling
head like `depth_head.pt`.

```mermaid
flowchart TD
    A["base.jsonl<br/>COCO base images + boxes"] --> B["DetectionDataset<br/>square resize + normalize"]
    B --> C["Frozen RF-DETR<br/>encode_queries"]
    C --> D["Q query boxes<br/>+ pooled 384-d features"]
    D --> E["PromptHead adapter<br/>384 -> 512 -> 768"]
    E --> F["L2-normalize"]
    F --> G["cosine vs SigLIP 2<br/>text bank"]
    G --> H["greedy IoU matching<br/>+ sigmoid focal loss"]
    H --> I["AdamW + warmup/cosine"]
    I --> J["EMA adapter"]
    J --> K["validate on 10% base holdout<br/>mAP50"]
    K --> L{"best mAP50?"}
    L -- yes --> M["write detection_head.pt"]
    L -- no --> N{"patience reached?"}
    M --> N
    N -- no --> A
    N -- yes --> O["stop"]
```

Per step:

1. `DetectionDataset` reads `base.jsonl`, resizes to the variant's native square
   resolution, normalizes with the checkpoint's `means`/`stds`, and converts
   native xywh boxes to normalized xyxy.
2. `model.encode_queries(images)` runs the frozen detector once and returns the
   query boxes plus pooled 384-d region features.
3. The adapter projects those features to 768-d and L2-normalizes them.
4. The frozen SigLIP 2 text bank provides one vector per base class.
5. `match_queries` greedily assigns GT boxes to queries by IoU.
6. `focal_alignment_loss` trains the cosine scores with positives, background and
   an ignore band.
7. AdamW updates the adapter; warmup/cosine drives the LR; EMA shadows it.
8. After each epoch the EMA adapter is scored on a deterministic 10% base
   holdout. The best `mAP50` wins.

### Frozen-base contract

Three independent guards:

- `OmniRFDETR.train()` forces `self.base.eval()`.
- `encode_queries` runs under `torch.no_grad()`.
- `fingerprint(model.base)` is stored in the checkpoint and checked before and
  after the run.

### Matching

For each image:

- IoU between GT boxes and query boxes, both normalized xyxy.
- Visit GT in descending area; assign the best unused query when IoU ≥ `match_iou`.
- A GT with no query above threshold is counted as `unmatched_gt`.
- Unassigned query with max IoU < `ignore_iou` becomes background; in the band
  between `ignore_iou` and `match_iou` it is ignored.

The target tensor uses `1` positive, `0` background, `-1` ignore.

### Loss

Sigmoid focal loss over the class dimension, no softmax and no per-class bias:

```
loss = sum(pos * a * (1-p)^g * -log(p)
         + neg * (1-a) * p^g * -log(1-p)) / max(1, positives)
```

Defaults `alpha=0.25`, `gamma=2.0`. Ignore entries contribute nothing. There is
no box-regression term: boxes always come from the frozen detector.

### Text bank

`build_text_bank` renders the template, encodes it with the frozen SigLIP 2 text
tower, averages templates/synonyms per class, and L2-normalizes. The bank is
cached in the run directory as `text_bank.pt` and never under `labels/`.

### Validation and selection

`--val-fraction 0.1` holds out base images by a stable SHA-256 bucket, so the
split is independent of RNG and worker order. Selection is highest validation
mAP50; internally the shared run state stores `-mAP50` because it minimizes its
objective. Novel classes never enter training or selection.

## Evaluation modes

```mermaid
flowchart TD
    A["detection_head.pt"] --> B{"--mode"}
    B -- zsd --> C["novel text bank"]
    B -- standard --> D["base text bank"]
    B -- fsod --> E["support prototypes<br/>+ optional text blend"]
    C --> F["detect_open_vocab<br/>one frozen forward"]
    D --> F
    E --> F
    F --> G["threshold + per-class NMS"]
    G --> H["mAP50 / mAP50-95 / per-class AP"]
```

| Mode | Partition | Class vectors | What it answers |
|---|---|---|---|
| `zsd` | `novel.jsonl` | novel text bank | can the adapter name unseen classes? |
| `zsd --generalized` | `novel.jsonl` | base ∪ novel text bank | does the base still work alongside novel names? |
| `standard` | `base.jsonl` | base text bank | did alignment preserve base accuracy? |
| `fsod` | `query.jsonl` | support prototypes (+ text) | how well does K-shot adaptation work? |

`detect_open_vocab` runs one frozen forward, scores every bank, blends with
`alpha * text + (1 - alpha) * visual` when both exist, then applies the threshold
and per-class NMS.

### Few-shot details

- `nested_support_rows` sorts each class's support candidates by
  `sha256(f"{seed}:{sample_id}")`; the first `k` are the `k`-shot selection, so
  1/2/5/10 are nested.
- `support_prototypes` calls
  `encode_support(..., space="siglip2", aggregate="per_image")`, so boxes inside
  one image are averaged before images are averaged.
- Support and query are disjoint by `sample_id` and RGB digest; the evaluator
  re-checks the `sample_id` sets.
- `alpha=1` is zero-shot, `alpha=0` is pure prototypes, and intermediate values
  shrink toward the text prior.

## Checkpoint and outputs

`detection_head.pt` is schema 1, kind `omni-zero-shot-head`:

```json
{
  "schema": 1,
  "kind": "omni-zero-shot-head",
  "variant": "seg-nano",
  "base_fingerprint": "...",
  "adapter_state_dict": {"adapter.0.weight": "..."},
  "logit_scale": 2.659,
  "text": {"model": "google/siglip2-base-patch16-224", "template": "a photo of a {class}", "dim": 768},
  "training_status": "trained",
  "metadata": {"recipe": {}, "epoch": 7, "best_val_map50": 0.31, "provenance": {}}
}
```

Training writes:

| File | Contents |
|---|---|
| `recipe.json` | Exact resolved recipe and text-bank provenance |
| `history.jsonl` | Per-epoch train loss, val mAP50, LR, matching counts, timing |
| `detection_head.pt` | Best EMA adapter plus base fingerprint and metadata |
| `training_state.pt` | Raw adapter, EMA, optimizer, scheduler, RNG and epoch |
| `text_bank.pt` | Base-class bank used during training |

Evaluation writes `summary.json`, `protocol.json`, `run.json`,
`per_image.jsonl`, `failures.json` and up to `--previews` panels.

- `zsd` / `standard` use kind `omni-zero-shot-eval` with `benchmarks.novel`,
  `benchmarks.generalized` and/or `benchmarks.base`.
- `fsod` uses kind `omni-fsod-eval` with `benchmarks["fsod-<k>shot"]`.

## Metrics

`metrics.py` implements COCO-style 101-point AP with no pycocotools dependency:

| Key | Meaning |
|---|---|
| `mAP50` | Macro mean AP at IoU 0.50 |
| `mAP50_95` | Mean over IoU 0.50:0.05:0.95 |
| `per_class_ap50` | AP per class; `null` when the class has no GT |
| `num_images`, `num_gt`, `num_detections` | Counts for context |

The macro average only includes classes with at least one GT box. Classes with
no GT are reported as `null`, never counted as zero.

## Notebooks

All demos live in the top-level `notebooks/` directory:

- `zero-shot-inference.ipynb` — trained adapter, arbitrary class list, generalized.
- `few-shot-inference.ipynb` — support prototypes, alpha sweep, shots curve.
- `detection-modes.ipynb` — `det`, `seg`, `depth`, `prompt_det`, `prompt_seg`, combined.
- `detection-training.ipynb` — `train detect` → `eval detect` workflow.

## Limitations

- `--proto-weight` is reserved for episodic prototype training and must stay 0.
- Cosine scores are ranking values, not probabilities; `--threshold` is not
  comparable to a COCO confidence threshold.
- The base is frozen, so there is no box regression and no backbone fine-tuning.
- Novel classes come from the dataset's class split; broad Open Images classes
  (`wheel`, `tire`, `table`) produce noisy per-class AP until curated.
- Validation uses a base-class holdout from the same selection; it can contain
  near-duplicate images. Prefer a separate COCO dev selection for stricter
  model selection when one is available.
- `omni/zero_shot` still imports shared helpers from `omni.depth_training.core`
  and `omni.depth_training.training.common`.
