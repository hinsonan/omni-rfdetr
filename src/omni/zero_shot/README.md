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
    S --> D["datasets/detection/&lt;name&gt;/"]
    D --> T["runs/detection/&lt;name&gt;/"]
    D --> E["runs/eval/&lt;name&gt;/"]
```

## Layout

| Module | Role |
|---|---|
| `core/index.py` | torch-free `read_partition`, `deterministic_split`, `image_key` |
| `core/dataset.py` | `DetectionDataset` and collation over published split indexes |
| `core/text.py` | `TextBank`, `build_text_bank`, prompt templates and synonyms |
| `core/matching.py` | `iou_matrix`, greedy `match_queries` |
| `core/metrics.py` | `detection_metrics`, `average_precision`, `iou_matrix` |
| `core/checkpoint.py` | `save_zero_shot_head` / `load_zero_shot_head` |
| `training/recipe.py` | `ZeroShotRecipe`, `ZeroShotHead`, YAML/JSON loading and validation |
| `training/losses.py` | sigmoid `focal_alignment_loss` |
| `training/epoch.py` | one train/validation epoch and its summary |
| `training/train.py` | `train_zero_shot`: frozen base, optimizer, EMA, selection |
| `training/self_check.py` | synthetic probe of the zero-shot training wiring |
| `eval/eval.py` | `detect_open_vocab`, `score_rows`, `evaluate_detection` |
| `eval/eval_config.py` | `ZeroShotEvalConfig` |
| `eval/fsod.py` | `evaluate_fsod`, `support_prototypes`, `nested_support_rows` |
| `cli.py` | `omni train detect` and `omni eval detect` |

| `training/configs/zsd-adapt.yaml` | default recipe |

## Prerequisites

Build detection datasets first. Each has disjoint base-only `train/` and `valid/`
and their JSONL indexes. An optional `test/` contains novel images; FSOD also
publishes `support.jsonl` and `query.jsonl` referencing test image and annotation
IDs. Assets are relative symlinks by default; `--storage copy` makes a dataset
usable after moving it away from its source root.

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

omni data prepare detection --root "$OMNI_DATA_HOME" --protocol zsd \
  --name oi-coco-zsd \
  --base-selection  coco/train-3500-seed42 \
  --novel-selection openimages/train-5000-seed42 \
  --min-instances 20 --val-fraction 0.1 --seed 42

omni data prepare detection --root "$OMNI_DATA_HOME" --protocol fsod \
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
| `--config` | Recipe YAML or JSON; defaults match `training/configs/zsd-adapt.yaml` |
| `--variant` | RF-DETR Seg variant; the frozen base must match the checkpoint |
| `--epochs`, `--batch-size`, `--accumulation` | Run length and effective batch |
| `--lr`, `--weight-decay`, `--warmup-fraction`, `--min-lr`, `--ema-decay` | Optimizer and schedule |
| `--template` | Text prompt containing `{class}` |
| `--use-synonyms` | Render each class's synonyms as extra prompts |
| `--match-iou`, `--ignore-iou` | Greedy query-assignment band |
| `--focal-alpha`, `--focal-gamma` | Sigmoid focal loss |
| `--patience` | Early stopping on the published base validation split |
| `--proto-weight`, `--ways`, `--shots` | Reserved episodic settings; keep `proto-weight` at 0 |
| `--limit-samples`, `--limit-batches` | Smoke limits |
| `--dry-run` | Validate indexes and rehash images; model-free and write-free, but may read all assets |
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

`--generalized` is not available for the Open Images test selection above.
It requires a separately prepared dataset with a fully annotated COCO novel
test selection containing base boxes and no crowd boxes; see the limitations
below. Use a class split and checkpoint appropriate to that dataset.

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
| `--dry-run` | Validate indexes and rehash images; model-free and write-free, but may read all assets |

## How training works

The RF-DETR base never receives gradients. Only `PromptHead.adapter` and a
scalar log-temperature are optimized, so the checkpoint stays a small sibling
head like `depth_head.pt`.

```mermaid
flowchart TD
    A["train.jsonl<br/>base images + boxes"] --> B["DetectionDataset<br/>square resize + normalize"]
    B --> C["Frozen RF-DETR<br/>encode_queries"]
    C --> D["Q query boxes<br/>+ pooled 384-d features"]
    D --> E["PromptHead adapter<br/>384 -> 512 -> 768"]
    E --> F["L2-normalize"]
    F --> G["cosine vs SigLIP 2<br/>text bank"]
    G --> H["greedy IoU matching<br/>+ sigmoid focal loss"]
    H --> I["AdamW + warmup/cosine"]
    I --> J["EMA adapter"]
    J --> K["validate on published valid split<br/>mAP50"]
    K --> L{"best mAP50?"}
    L -- yes --> M["write detection_head.pt"]
    L -- no --> N{"patience reached?"}
    M --> N
    N -- no --> A
    N -- yes --> O["stop"]
```

Per step:

1. `DetectionDataset` reads `train.jsonl`, resizes to the variant's native square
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
8. After each epoch the EMA adapter is scored on the published base validation
   split. The best `mAP50` wins.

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
Each microbatch is normalized by its own positive count before gradient
accumulation. Consequently, an accumulated update is not generally equivalent
to a single larger batch normalized by its combined positive count, especially
when positive counts differ or a microbatch has no positives. This is the
established training objective, not a global-positive normalization.
An incomplete final accumulation group is averaged over its actual number of
microbatches. Reported loss is the image-count-weighted mean of batch losses,
not an average of individually normalized per-image losses.

### Text bank

`build_text_bank` renders the template, encodes it with the frozen SigLIP 2 text
tower, averages templates/synonyms per class, and L2-normalizes. The bank is
cached in the run directory as `text_bank.pt` and never under `labels/`.
Newly built bank digests include ordered class names, rendered prompts and
embedding bytes. Loading an older bank preserves its original digest.

### Validation and selection

Preparation fixes validation membership using `--val-fraction` and `--seed`, or
an explicit `--val-selection`; training never repartitions it. Selection is highest validation
mAP50; internally the shared run state stores `-mAP50` because it minimizes its
objective. Novel classes never enter training or selection.

Validation keeps each query's best class only when its cosine score is above
zero, without NMS or a detection cap. Evaluation instead uses its configured
threshold, filters invalid boxes, applies per-class NMS and caps detections.
Validation mAP and evaluation mAP therefore need not agree even on the same
images and classes; changing validation postprocessing would change checkpoint
selection.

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
| `zsd` | `test.jsonl` | novel text bank | can the adapter name unseen classes? |
| `zsd --generalized` | `test.jsonl` | base ∪ novel text bank | base and novel accuracy where both are fully annotated |
| `standard` | `valid.jsonl` | base text bank | base sanity check on the checkpoint-selection set, not an independent test |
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
  re-checks identities, digests and their references to the test index.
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
- Open Images annotations are partial. Its positive-only novel test metrics can
  penalize detections of unlabeled instances and are not exhaustive COCO AP;
  generalized evaluation is rejected for these test sets. Base images may also
  contain unlabeled novel objects. COCO's train-derived class map cannot support
  upstream RF-DETR novel evaluation; use Omni's evaluator.
- Known novel-class boxes in base source selections are counted in dataset
  metadata but filtered out of base targets. Validation warns when that count is
  nonzero: the affected objects may be treated as background. This is not a
  closed-world safety guarantee, even when the recorded count is zero.
- Generalized evaluation additionally requires base boxes on the COCO novel test
  images and no crowd boxes: the Omni AP implementation does not model COCO crowd
  ignore regions. Other evaluation modes on data containing crowds have the same
  limitation and should not be treated as official COCO AP.
- Validation uses a base-class holdout from the same selection; it can contain
  near-duplicate images. Prefer a separate COCO dev selection for stricter
  model selection when one is available.
- The CLI constructs the randomly initialized prompt adapter before the trainer
  applies the recipe seed. The seed alone therefore does not reproduce the
  adapter's initial weights.
- Resume validates the recipe, variant, base fingerprint and saved text-bank
  embeddings before rewriting `text_bank.pt`. It cannot verify the original
  dataset/split or precision, and CUDA gradient-scaler state is not restored.
  Resume remains experimental; use exactly the same data and settings.
- `omni/zero_shot` still imports shared helpers from `omni.core`
  and `omni.training.common`.
