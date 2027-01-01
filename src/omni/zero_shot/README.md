# Zero-shot detection adapter

Trains one small open-vocabulary adapter on COCO base classes. The frozen RF-DETR
detector's pooled region features are projected into the frozen SigLIP 2 text space.
At evaluation the class bank is swapped for novel class names, so no novel
training image is needed. The same checkpoint serves few-shot evaluation: support
prototypes are blended with text vectors, with no second training run.

- Data preparation & formats: [../data/detection/README.md](../data/detection/README.md)
- Sibling depth head: [../depth/README.md](../depth/README.md) ([training/README.md](../depth/training/README.md))
- Interactive model explorer & guide: [../../../docs/omni-rfdetr-model-explorer-and-guide.html](../../../docs/omni-rfdetr-model-explorer-and-guide.html)

```mermaid
flowchart TD
    subgraph Data["omni data: build once"]
        F["fetch: COCO base classes and Open Images novel<br/>raw/ + selections/"] --> P["prepare detection<br/>datasets/detection/&lt;name&gt;/dataset.json"]
        P --> SP["Published partitions<br/>base train, base valid, novel test, few-shot support and query"]
    end
    subgraph Train["omni train detect --dataset"]
        SP --> IN["_detect_inputs<br/>validate splits and class split"]
        IN --> TB["build_text_bank<br/>frozen SigLIP 2 vectors for base classes"]
        IN --> DS["DetectionDataset<br/>base train and base valid rows"]
        BASE["Frozen RF-DETR base"] --> Q["Query boxes and pooled region features"]
        DS --> Q
        Q --> M["match_queries<br/>Hungarian IoU matching"]
        M --> L["Sigmoid focal alignment loss<br/>against the text bank + GT-box RoIs"]
        L --> OP["prompt_head adapter, scale and bias<br/>AdamW, warmup/cosine, EMA"]
        OP --> V["Validation on base valid<br/>calibrated mAP50 and mAP50-95"]
        V -->|best mAP50| C["best_model.pt + text_bank.pt"]
        V --> J["history.jsonl, run.json, jobs/"]
        J --> W["CPU worker: plots/ and reports/"]
    end
    C --> EV["omni eval detect<br/>novel text bank, base sanity, few-shot curve"]
    TB --> EV
```

Only the prompt head (adapter, log-temperature and logit bias) trains. Novel classes enter only at evaluation, through a swapped text bank.

## Layout

| Path | Role |
|---|---|
| `core/index.py` | Torch-free split reading, deterministic split, image keys |
| `core/dataset.py` | `DetectionDataset` and collation over published indexes |
| `core/text.py` | Text bank, prompt templates, synonyms |
| `core/matching.py` | IoU and Hungarian query matching |
| `core/metrics.py` | COCO-style 101-point AP |
| `core/checkpoint.py` | `save_zero_shot_head` / `load_zero_shot_head` |
| `training/recipe.py` | Recipe loading and validation |
| `training/losses.py` | Sigmoid focal alignment loss |
| `training/epoch.py` | One train or validation epoch |
| `training/train.py` | `train_zero_shot`: frozen base, optimizer, EMA, selection |
| `training/configs/zsd-adapt.yaml` | Default recipe |
| `eval/eval.py` | `detect_open_vocab`, `score_rows`, `evaluate_detection` |
| `eval/common.py` | Shared eval helpers and `ZeroShotEvalConfig` |
| `eval/fsod.py` | Few-shot evaluation and support prototypes |
| `cli.py` | `omni train detect`, `omni eval detect` |

## Prerequisites

Build a detection dataset first (see [detection data README](../data/detection/README.md)).

- `train/` and `valid/` are base-only and disjoint, each with an index.
- `test/` (optional) holds novel images. Few-shot datasets also publish `support.jsonl` and `query.jsonl`.
- Assets are relative symlinks by default. Use `--storage copy` for a portable dataset.
- Training/evaluation need the `train`/`eval` extras (including `scipy`). The first text-bank build downloads the frozen SigLIP 2 text encoder `google/siglip2-base-patch16-224` from Hugging Face, so it needs network access or a pre-populated cache (`HF_HOME` relocates the cache; set `HF_HUB_OFFLINE=1` after the first download).

```bash
export OMNI_DATA_HOME="$PWD/omni-depth-pilot"

# Zero-shot detection (official OV-LVIS v1: 866 base / 337 rare novel).
omni data fetch lvis --root "$OMNI_DATA_HOME" --split train --role train --full \
  --name v1-train-full --accept-terms
omni data fetch lvis --root "$OMNI_DATA_HOME" --split val --role eval --full \
  --name v1-val-full --accept-terms
omni data prepare lvis --root "$OMNI_DATA_HOME" --name lvis-v1-ovd \
  --train-selection lvis/v1-train-full --val-fraction 0.02 --seed 42 \
  --eval-selection lvis/v1-val-full --generalized

# Few-shot detection (10-shot build; 1, 2, 5 and 10 shots are nested subsets).
cat <<'EOF' > novel-classes.txt
wheel
tire
helmet
EOF
omni data fetch coco --root "$OMNI_DATA_HOME" --split train --role train \
  --max-images 3500 --seed 42 --accept-terms
omni data fetch openimages --root "$OMNI_DATA_HOME" --split train --role train \
  --max-images 2000 --seed 42 --name train-novel-2000-seed42 \
  --require-classes novel-classes.txt --accept-terms
omni data prepare detection --root "$OMNI_DATA_HOME" --protocol fsod --name oi-coco-10shot --shots 10 \
  --base-selection  coco/train-train-3500-seed42 \
  --novel-selection openimages/train-novel-2000-seed42 \
  --min-instances 20
```

Build the few-shot dataset once at the largest shot count. 1, 2, 5 and 10 shots are nested subsets of one deterministic ordering.

## Dataset format

`omni train detect` and `omni eval detect` read an immutable detection dataset published by `omni data prepare detection` (see [data README](../data/README.md#dataset-formats-for-training)):

```text
datasets/detection/<name>/
├── dataset.json                 # schema: 2, kind: "omni-detection-dataset", splits, counts, file hashes
├── classes.json                 # base[], novel[], synonyms{}, category_ids{}
├── train.jsonl                  # base train rows (novel-class boxes stripped)
├── valid.jsonl                  # base valid rows (novel-class boxes stripped)
├── test.jsonl                   # optional novel test rows
├── support.jsonl / query.jsonl  # fsod only: disjoint K-shot support and query partitions
├── episodes.jsonl               # optional fsod episodes
└── train/ valid/ test/          # <sha256>.<ext> RGB images + _annotations.coco.json
```

- **Row format (`*.jsonl`):** each line has `sample_id`, `partition`, `source`, `image` (`path`, `sha256`, `width`, `height`), and `targets.detection.boxes[]` (`class`, `class_id`, `bbox`, `iscrowd`).
- **Box formatting requirements:** `bbox` is **native-pixel `[x, y, width, height]`** with `width > 0`, `height > 0`, and `x + width <= image_width`, `y + height <= image_height`. `train.jsonl` and `valid.jsonl` must contain base classes only; `classes.json` defines the `base` and `novel` split.
- **Training loader contract (`DetectionDataset`):** converts RGB images to `[3, R, R]` float32 tensors (square-resized to the variant's native resolution, or the custom `--resolution`, without aspect-preserving padding and ImageNet-normalized) and maps `xywh` boxes to normalized, clipped `[0, 1]` `xyxy` tensors with `int64` class IDs.

## Train

```bash
omni train detect --root "$OMNI_DATA_HOME" --dataset lvis-v1-ovd \
  --output "$OMNI_DATA_HOME/runs/detection/zsd" \
  --variant seg-nano --epochs 10 --batch-size 8 --precision auto
```

| Flag | Meaning |
|---|---|
| `--dataset` | Dataset name, directory or `dataset.json` |
| `--output` | New run directory (required unless `--resume`) |
| `--config` | Recipe YAML or JSON; the built-in defaults mirror `training/configs/zsd-adapt.yaml` |
| `--variant` | Seg variant; must match the checkpoint's frozen base |
| `--resolution` | Optional custom square input resolution; multiple of 12 for `seg-nano`, 24 for other variants (default: variant native resolution) |
| `--epochs`, `--batch-size`, `--accumulation` | Run length and effective batch |
| `--lr`, `--weight-decay`, `--warmup-fraction`, `--min-lr`, `--ema-decay` | Optimizer and schedule |
| `--template` | Text template containing `{class}`; replaces the default 9-template ensemble (`templates` in `zsd-adapt.yaml`) with that single template |
| `--use-synonyms` | Add each class's synonyms as extra prompts |
| `--match-iou`, `--ignore-iou` | Hungarian assignment band |
| `--focal-alpha`, `--focal-gamma` | Sigmoid focal loss |
| `--federated-negatives`, `--max-logit-scale`, `--mixup-weight`, `--mixup-alpha` | Tier 1 OVD regularization |
| `--no-multi-level` | Ablate encoder-level fusion; pool only the deepest frozen map |
| `--no-text-adapter` | Ablate the cached residual text adapter |
| `--no-template-weighting` | Ablate learned per-template folding; use the plain template average |
| `--patience` | Early stop on the base validation split |
| `--proto-weight`, `--ways`, `--shots` | Reserved; keep `proto-weight` at 0 |
| `--limit-samples`, `--limit-batches` | Smoke limits |
| `--dry-run` | Validate indexes and image receipts; writes nothing |

```bash
omni train detect --root "$OMNI_DATA_HOME" --dataset lvis-v1-ovd --dry-run
omni train detect --root "$OMNI_DATA_HOME" --dataset lvis-v1-ovd \
  --output "$OMNI_DATA_HOME/runs/detection/smoke" --epochs 1 --limit-batches 20
```

## Evaluate

```bash
# Zero-shot: novel text bank only.
omni eval detect --root "$OMNI_DATA_HOME" --dataset lvis-v1-ovd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/checkpoints/best_model/best_model.pt" \
  --mode zsd --output "$OMNI_DATA_HOME/runs/eval/zsd"

# Base sanity check on the validation split.
omni eval detect --root "$OMNI_DATA_HOME" --dataset lvis-v1-ovd \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/checkpoints/best_model/best_model.pt" \
  --mode standard --output "$OMNI_DATA_HOME/runs/eval/standard"

# Few-shot curve from one 10-shot build.
omni eval detect --root "$OMNI_DATA_HOME" --dataset oi-coco-10shot \
  --checkpoint "$OMNI_DATA_HOME/runs/detection/zsd/checkpoints/best_model/best_model.pt" \
  --mode fsod --shots 1 2 5 10 --alpha 0.5 \
  --output "$OMNI_DATA_HOME/runs/eval/fsod"
```

| Flag | Meaning |
|---|---|
| `--mode {zsd,fsod,standard}` | Partition and class bank to score |
| `--resolution` | Square input resolution for evaluation; must match the checkpoint's recorded resolution (defaults to the variant native resolution) |
| `--template` | Override the checkpoint's template(s) with one text template containing `{class}` |
| `--generalized` | Base ∪ novel bank for `zsd`; requires a test split that retains base annotations |
| `--alpha` | Text weight in `alpha·text + (1-alpha)·visual` |
| `--shots` | Few-shot counts reported as one curve |
| `--support-aggregate {per_image,per_box}` | How support boxes become a prototype |
| `--visual-space {siglip2,raw}` | Embedding space for FSOD visual prototypes |
| `--base-bias` | Additive calibration offset for base classes in generalized ZSD |
| `--threshold` | Minimum calibrated probability, or cosine score when the bank is uncalibrated |
| `--nms-iou`, `--top-k` | Class-aware NMS and cap (LVIS ZSD always uses 300 per image) |
| `--previews` | Preview panels; `0` disables |
| `--dry-run` | Validate and rehash; writes nothing |

## Method

The `PromptHead` adapter, query-gated region fusion, query-to-text cross-attention,
multi-level encoder fusion, a residual text adapter, per-template weighting, a
scalar log-temperature and a scalar logit bias train. The RF-DETR base never
gets gradients, so the checkpoint is a small sibling head like `best_model.pt`.
The three real-time upgrades are zero-initialized, so a fresh head and legacy v13
checkpoints start from the previous behavior; each can be disabled for ablation
with the `--no-*` flags above.

```mermaid
flowchart TD
    A["train.jsonl<br/>base images + boxes"] --> B["DetectionDataset<br/>square resize + normalize + photometric"]
    B --> C["Frozen RF-DETR<br/>encode_queries_with_context"]
    C --> D["Query boxes<br/>4-level fused 384-d regions<br/>decoder query vectors"]
    D --> E["PromptHead<br/>LayerNorm + gated query fusion<br/>384 -> 512 -> 768"]
    E --> F["L2-normalize"]
    F --> G["Query-to-text cross-attention<br/>vs folded + adapted text bank"]
    G --> H["Hungarian IoU matching<br/>+ jittered GT-box RoIs<br/>+ sigmoid focal loss"]
    H --> I["AdamW + warmup/cosine"]
    I --> J["EMA adapter, scale, bias"]
    J --> K["Validate on valid split<br/>calibrated mAP50"]
    K --> L{"best mAP50?"}
    L -- yes --> M["write best_model.pt"]
    L -- no --> N{"patience reached?"}
    M --> N
    N -- no --> A
    N -- yes --> O["stop"]
```

### Frozen-base guards

- `OmniRFDETR.train()` forces `base.eval()`.
- `encode_queries` runs under `torch.no_grad()`.
- `fingerprint(model.base)` is stored in the checkpoint and checked before and after the run.

### Matching

- IoU between GT and query boxes (normalized xyxy).
- Optimal bipartite matching (`scipy.optimize.linear_sum_assignment`) maximizes total IoU; pairs below `match_iou` are left unassigned. Unmatched GT is counted as `unmatched_gt`.
- An unused query with max IoU ≥ `ignore_iou` is ignored; below it the query is background.
- Targets: `1` positive, `0` background, `-1` ignore.

### Loss

Sigmoid focal loss over classes after adding a learnable scalar logit bias. There is no
softmax and no per-class-bias table:

```
p = sigmoid(exp(logit_scale) * cosine + logit_bias)
loss = sum(pos * a * (1-p)^g * -log(p) + neg * (1-a) * p^g * -log(1-p)) / normalizer
```

- Defaults: `alpha=0.25`, `gamma=2.0`, `logit_bias_init=-4.6`. Ignored entries contribute nothing. There is no box regression.
- Positives include matched queries and GT boxes pooled from the frozen encoder feature map with small coordinate jitter, which keeps supervision on the region instead of only the detector's proposal.
- `normalizer` is the microbatch positive count. A microbatch with no positives uses an EMA of recent positive counts instead of `max(1, positives)`, avoiding a gradient spike.
- Each microbatch is normalized before accumulation. The accumulated update is therefore not equal to one larger batch normalized globally. This is the established objective, not a bug.
- An incomplete final accumulation group is averaged over its actual microbatch count.
- Reported loss is the image-weighted mean of batch losses.

### Text bank and prompt-head components

- `build_text_bank` renders the templates (lowercased, nine defaults with scene/size/detail variants), encodes them with the frozen SigLIP 2 text tower, stores both the averaged class vector and per-template class vectors, and L2-normalizes them.
- `PromptHead` fuses all four frozen encoder maps with zero-initialized residual projections from the shallower levels into the deepest map. One encoder forward is still used; the cost is extra tiny ROIAligns plus small projections.
- The residual text adapter (`768 -> 128 -> 768`, zero-initialized output) and learned template weighter (zero-initialized scorer, uniform average initially) are folded and cached once per class vocabulary through `prepare_text` / `prepare_text_support`. Per-image inference therefore runs only the small cross-attention against cached class vectors.
- All three components start as the identity and are recorded in the recipe metadata (`multi_level`, `text_adapter`, `template_weighting`), so checkpoints remain ablatable and old v13 checkpoints load with the new modules at their identity initialization.
- Cached as `text_bank.pt` in the run directory, never under `labels/`.
- New banks record ordered class names, rendered prompts, template embeddings and embedding bytes. Older banks keep their original digest and fall back to the averaged vector.

### Validation and selection

- Validation membership is fixed at preparation (`--val-fraction` with `--seed`, or `--val-selection`). Training never repartitions it.
- Selection is highest validation mAP50. Internally the run state stores `-mAP50`, since it minimizes.
- Novel classes never enter training or selection.
- Validation calibrates `sigmoid(exp(logit_scale) * cosine + logit_bias)`, keeps multi-label query/class pairs above `0.001`, and applies class-aware NMS with a top-K cap. Evaluation uses the same decoding, so validation and evaluation mAP stay comparable.

## Evaluation modes

```mermaid
flowchart TD
    A["best_model.pt"] --> B{"--mode"}
    B -- zsd --> C["novel text bank"]
    B -- standard --> D["base text bank"]
    B -- fsod --> E["support prototypes<br/>+ optional text blend"]
    C --> F["detect_open_vocab<br/>one frozen forward"]
    D --> F
    E --> F
    F --> G["calibrated threshold + class-aware NMS"]
    G --> H["mAP50 / mAP50-95 / per-class AP"]
```

| Mode | Partition | Class vectors | Question answered |
|---|---|---|---|
| `zsd` | `test.jsonl` | novel text bank | Can the adapter name unseen classes? |
| `zsd --generalized` | `test.jsonl` | base ∪ novel text bank | Base and novel accuracy, where both are fully annotated |
| `standard` | `valid.jsonl` | base text bank | Base sanity check (selection set, not an independent test) |
| `fsod` | `query.jsonl` | support prototypes (+ text) | How well does K-shot adaptation work? |

### Few-shot details

- `nested_support_rows` sorts each class's candidates by the same key as the published build, `support_order_key(seed=..., group=<class>, sample_id=...)` in `omni.data.fsod`. Shots 1/2/5/10 are nested.
- Protocol note: few-shot evaluations at `k` below the declared shots that ran before this key change selected a different support subset. Do not compare their mAP with results produced after the change.
- `support_prototypes` uses `encode_support(..., space=visual_space, aggregate=...)`. `--visual-space siglip2` uses the adapted head; `raw` uses normalized pooled backbone features. Boxes in one image are averaged before images under `per_image`.
- Support and query are disjoint by `sample_id` and RGB digest. The evaluator rechecks identities, digests and references to the test index.
- `alpha=1` is zero-shot, `alpha=0` is pure prototypes. Blended text and visual scores are distribution-aligned before mixing; the run records `calibrate_blend: true` in its protocol.
- `--visual-space raw` scores the frozen 384-d space the adapter was not trained for. AP is ranking-based and still meaningful, but the checkpoint's probability calibration and threshold are not.
- Crowd regions (`iscrowd`) are excluded from both detections and ground truth; cached query features avoid a second encoder pass per shot.

## Outputs

`best_model.pt` (schema 2, kind `omni-zero-shot-head`):

```json
{
  "schema": 2,
  "kind": "omni-zero-shot-head",
  "variant": "seg-nano",
  "base_fingerprint": "...",
  "adapter_state_dict": {"adapter.0.weight": "..."},
  "logit_scale": 2.659,
  "logit_bias": -4.6,
  "text": {"model": "google/siglip2-base-patch16-224", "template": "a photo of a {class}", "dim": 768},
  "training_status": "trained",
  "metadata": {"recipe": {}, "epoch": 7, "best_val_map50": 0.31, "provenance": {}}
}
```

| Training file | Contents |
|---|---|
| `recipe.json` | Resolved recipe |
| `history.jsonl` | Per-epoch loss, val mAP50, LR, match counts, timing |
| `checkpoints/best_model/best_model.pt`, `checkpoints/best_model/detection_head.pt` | Best EMA adapter saved twice as separate identical wrapped payloads (base fingerprint + `adapter_state_dict`), both inside the `best_model/` directory; each `epoch-NNNN/` directory holds the same task-named copy for that epoch |
| `checkpoints/training_state.pt` | Raw adapter, EMA, optimizer, scheduler, scaler, RNG, recipe and epoch |
| `text_bank.pt` | Base-class bank used in training |

Evaluation writes `summary.json`, `protocol.json`, `run.json`, `per_image.jsonl`,
`failures.json` and up to `--previews` panels. Kinds: `omni-zero-shot-eval` (`zsd`,
`standard`; `benchmarks.novel`, `benchmarks.generalized`, `benchmarks.base`) and
`omni-fsod-eval` (`benchmarks["fsod-<k>shot"]`).

## Metrics

`core/metrics.py` implements COCO-style 101-point AP without pycocotools.

| Key | Meaning |
|---|---|
| `mAP50` | Macro mean AP at IoU 0.50 |
| `mAP50_95` | Mean over IoU 0.50:0.05:0.95 |
| `per_class_ap50` | Per-class AP; `null` when the class has no GT |
| `num_images`, `num_gt`, `num_detections` | Counts |

The macro average includes only classes with at least one GT box. Classes with no GT are `null`, never zero.

OV-LVIS v1 `--mode zsd` scores federated box AP locally using the bundled LVIS
annotation JSON; it does not need the `lvis` package. Use `--generalized` on a
dataset prepared with `omni data prepare lvis --generalized`.
Compare `benchmarks.generalized.APr` (rare-class **box AP**) against papers using
the full LVIS v1 validation split and the combined vocabulary. LVIS blocks report
federated `AP`, `AP50`, `AP75`, `APr`, `APc` and `APf` as fractions, with `-1`
for frequency groups without evaluable ground truth. `mAP50` and `mAP50_95` are
aliases for federated `AP50` and `AP`. The separate `benchmarks.novel` block scores
the rare-only vocabulary. Sample-limited runs and runs with image failures are
partial evaluations.

## Zero-shot implementation history

Earlier experimental decoder adapters/LoRA and proposal sidecars were removed and
are no longer part of the runtime or CLI.

The current implementation uses the prompt-head path: query-gated region/query
fusion, query-to-text cross-attention, multi-level encoder fusion, a residual text
adapter, learned per-template weighting, and the 9-template text bank (1.29M
trainable parameters). See the top-level [README](../../../README.md#metrics) for
current Omni-RF-DETR nano and Omni-RF-DETR large metrics.

## Notebooks

In the top-level `notebooks/` directory:
- `inference.ipynb`: unified PyTorch inference across `det`, `seg`, `depth`, `prompt_det`, `prompt_seg`, and combined modes.
- `inference-onnx.ipynb`: ONNX Runtime equivalent using a packaged `omni_rfdetr.onnx` bundle.
- `zero-shot-inference.ipynb`: trained adapter, arbitrary class list, generalized.
- `zero-shot-comparison.ipynb`: pretrained COCO head vs adapted zero-shot prompt head and parameter sweeps.
- `few-shot-inference.ipynb`: support prototypes, alpha sweep, shots curve.

## Limitations

- `--proto-weight` is reserved and must stay 0.
- Uncalibrated/raw cosine scores are ranking values, not probabilities, and their threshold is not comparable to a COCO confidence threshold. Trained bundles with stored calibration expose sigmoid-calibrated probabilities; raw visual or uncalibrated banks still use cosine values in `[-1, 1]`.
- The base is frozen: no box regression and no backbone fine-tuning.
- Novel classes come from the class split. Broad Open Images classes (`wheel`, `tire`, `table`) give noisy per-class AP until curated.
- Open Images boxes are partial. Positive-only novel metrics penalize unlabeled instances and are not exhaustive COCO AP. Generalized evaluation is rejected for these test sets. Base images may contain unlabeled novel objects.
- COCO's train-derived class map cannot support upstream RF-DETR novel evaluation. Use Omni's evaluator.
- Known novel-class boxes in base selections are counted in `dataset.json` (`known_novel_boxes_in_base`) and dropped from base targets. Validation warns when the count is nonzero. Not a closed-world guarantee, even at zero.
- Outside LVIS, generalized evaluation needs base boxes on COCO novel test images. Omni's generic AP does not model crowd ignore regions and is not official COCO AP.
- Validation is a base-class holdout from the same selection. It can contain near-duplicates. Use a separate COCO dev selection for stricter selection when available.
- The CLI seeds Python, NumPy and Torch before it builds the randomly initialized adapter, so `--seed` fixes the initial weights.
- Resume checks the recipe, variant, precision, base fingerprint and saved text-bank embeddings. It restores RNG and gradient-scaler state but cannot verify the original split. Use identical data and settings. Experimental.
- `omni/zero_shot` imports shared helpers from `omni.core`.

## Packaged prompt adapters

`omni model merge --prompt-checkpoint <detection_head.pt>` packages the prompt
adapter inside the complete model folder under `pytorch_models/` (including the
precombined `pytorch_models/omni_rfdetr.pt` model and
`pytorch_models/prompt_head.pt`) with text-prototype setup, attach, ONNX export
and inference instructions. The primary combined graph is
`onnx/omni_rfdetr.onnx`. See [models/README.md](../models/README.md).
