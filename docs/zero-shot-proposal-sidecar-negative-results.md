# Zero-shot proposal-sidecar experiments that did not work

This note records the zero-shot / open-vocabulary detection (OV-LVIS) experiments tried after the v2 prompt-adapter baseline. All sidecar code and flags have since been removed; the working tree again implements the v2 path only.

## Constraints

- RF-DETR Seg base weights stay frozen and fixed-class `det` / `seg` outputs stay bit-identical.
- The depth path and `checkpoints/v4-nano-enc` are separate and untouched.
- Zero-shot adapters and any proposal module must work on more than the `seg-nano` width.
- Training selects checkpoints only on the training split's held-out validation split, never on the held-out LVIS-v1 test benchmark.
- Dataset: `data/datasets/detection/lvis-v1-ovd-benchmark` (866 base classes, 337 novel classes, federated ZSD).
- Metric: generalized LVIS federated box AP over base + novel classes (and novel-only AP / APr), `max_dets=300`.

## Kept baseline: v2 prompt adapter

v2 is the current best zero-shot checkpoint. It uses the frozen base, pooled region features + decoder-query fusion, the SigLIP 2 text bank, and these Tier 1 training changes:

- federated negative sampling: `--federated-negatives 64`
- clamped logit scale: `--max-logit-scale 3.55`
- ProxyDet classwise mixup: `--mixup-weight 0.5`
- synonym-expanded text templates: `--use-synonyms`
- batch size 64, `seg-nano`, 30-epoch budget with patience 5

Best checkpoint was epoch 16 (`val_map50 = 0.3378`):

| Generalization | AP | AP50 | AP75 | APr | APc | APf | Novel AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 full (best @ 16) | 16.33 | 24.04 | 16.85 | 13.05 | 14.73 | 19.56 | 15.56 |

## What was tried and rejected

### v3 — first class-agnostic OLN-style proposal sidecar

Added a sibling proposal sidecar on the frozen encoder feature map, appended deduplicated sidecar boxes to the decoder queries, and scored them through the existing prompt head and text bank.

Recipe: 10 epochs, sidecar enabled, top-k 100, proposal loss weight 1.0, 128 federated negatives, mixup 0.5.

Result: best `val_map50 = 0.3328` at epoch 9, but held-out generalized AP collapsed.

| Metric | v3 sidecar |
|---|---:|
| Generalized AP | 4.71 |
| AP50 | 12.18 |
| AP75 | 2.75 |
| APr | 3.21 |
| APc | 3.40 |
| APf | 6.83 |
| Novel AP | 3.93 |

### v4 — revised sidecar fusion and weighting

Reworked sidecar proposal handling/scoring and deduplication, then retrained with the same 10-epoch recipe. The sidecar raised matched training GT boxes from roughly `493k` to `595k`, but held-out AP stayed far below v2.

Best checkpoint was epoch 8 (`val_map50 = 0.3211`):

| Metric | v4 sidecar |
|---|---:|
| Generalized AP | 10.41 |
| AP50 | 20.15 |
| AP75 | 8.50 |
| APr | 7.93 |
| APc | 8.22 |
| APf | 13.95 |
| Novel AP | 7.67 |

The extra matched proposals did not translate into better open-vocabulary detection; high-IoU and rare-class metrics were especially damaged.

### v5 — multi-level pseudo-FPN sidecar + negative sampling

Attempted to address the single-level limitation with extra shallow/deep pyramid levels built from the frozen map and added sidecar negative sampling. Training was stopped at epoch 7 after plateauing (`val_map50 = 0.3215`). It was not evaluated on the held-out benchmark because the design was already being rolled back.

The copied-level pyramid was not a true multi-scale FPN with independently capable features, and it did not recover v2-level performance. This experiment is the reason the later cleanup explicitly removed the fake P3/P5 levels and sidecar negative sampling.

### v6 — OLN-Box second-stage IoU quality head

Rebuilt the sidecar with two stages:

1. stage 1 predicts class-agnostic normalized boxes and centerness/IoU quality from the deepest frozen encoder map;
2. stage 2 pools the top proposals through the prompt head and predicts per-proposal IoU quality.

Small post-review fixes were also applied at this point: FCOS-style center-sampled positives, explicit `proposal_loss_weight=0.2`, component loss logging, removal of query dropout, unified proposal constants/threshold/top-k, masking padded sidecar rows, and checkpoint compatibility for old v4 heads missing `box_quality.*`.

Training budget was only 5 epochs; best `val_map50 = 0.3124` at epoch 5. Training had not converged (`focal` loss was still `0.1005` at epoch 5 vs v2's converged `0.0678`).

| Metric | v6 OLN-Box (5 epochs) |
|---|---:|
| Generalized AP | 6.96 |
| AP50 | 15.68 |
| AP75 | 4.96 |
| APr | 4.82 |
| APc | 5.11 |
| APf | 9.96 |
| Novel AP | 5.25 |

### v7 — longer sidecar run

A 30-epoch v6 continuation was launched and then stopped at user request before producing a result. No checkpoint or evaluation was kept.

## Equal-epoch control

The original v2 best checkpoint was trained much longer (best at epoch 16) than the 5–10 epoch sidecar runs, so a clean 5-epoch v2 control was trained with identical v2 settings and no sidecar.

| Metric | v2 @ 5 epochs | v6 sidecar @ 5 epochs | v2 full @ 16 |
|---|---:|---:|---:|
| Generalized AP | **15.26** | 6.96 | 16.33 |
| AP50 | **22.00** | 15.68 | 24.04 |
| AP75 | **15.89** | 4.96 | 16.85 |
| APr | **11.98** | 4.82 | 13.05 |
| APc | **13.01** | 5.11 | 14.73 |
| APf | **19.22** | 9.96 | 19.56 |
| Novel AP | **12.31** | 5.25 | 15.56 |
| Base `val_map50` | 0.3141 | 0.3124 | 0.3378 |

At equal epochs v2 is still more than twice v6 on generalized AP and novel AP. Undertraining explains only about 1 AP (v2 5-epoch `15.26` vs v2 full `16.33`); the sidecar design accounts for the remaining gap.

## Why the sidecar underperformed

1. **Single-scale localization.** The sidecar read only the deepest frozen feature map. FCOS/OLN-style proposal heads use multi-scale features so small objects get adequate resolution. LVIS is small-object heavy; one coarse grid with large softplus box offsets cannot localize those well. v5's copied-level pseudo-FPN was not a real replacement.

2. **Quality was used as objectness without background supervision.** Stage-1 loss was positive-only on center-sampled GT cells. Background cells received no gradient and relied only on a `-2.0` bias initialization. Inference then treated `sqrt(centerness * IoU)` as objectness. That quantity is conditional localization quality given an object, not `P(object)`, so arbitrary background boxes could still score highly against text embeddings.

3. **Stage-2 background labels conflict with novel classes.** OLN-Box regressed `max IoU(proposal, GT)` against base-class GT. During base-only training, unannotated novel objects look like background (target `0`), so the quality head was trained to suppress novel objects.

4. **Sidecar training also changed the prompt adapter.** Sidecar proposals participated in matching and focal loss, so the shared prompt head was trained on both frozen decoder queries and arbitrary sidecar RoIs. Bad sidecar boxes could degrade base-query calibration as well, explaining the drop in base-class and generalized AP.

5. **Proposal recall was not proven to be the bottleneck.** The frozen RF-DETR decoder already emits 300 class-agnostic proposals. Adding candidate boxes mainly created more surfaces for miscalibrated text scores to become false positives and consume the 300-detection budget.

6. **Validation metric hid the regression.** Selection used base-class `val_map50` at IoU 0.5. v2 and v6 had almost identical `val_map50` (`0.3141` vs `0.3124`), while held-out AP75 and novel AP differed by 2–3x. Base validation could not reject the sidecar.

## What was changed in the repository

- Deleted the sidecar implementation and CLI/recipe/eval/checkpoint hooks.
- Restored strict prompt-head checkpoint loading.
- Kept the Tier 1 v2 training features and component loss logging.
- Removed `runs/detection/lvis-v1-ovd-v3-sidecar`, `v4-sidecar`, `v5-fpn-sidecar`, `v6-olnbox` and their evaluation outputs. The v2 checkpoints and the 5-epoch v2 control remain.
- Left `checkpoints/v4-nano-enc` and `checkpoints/v4-large-enc` untouched (depth path).

## Recommended next steps

- Measure oracle localization recall of frozen decoder boxes (and merged boxes) before building another proposal generator.
- If proposals are not the bottleneck, focus on decoder/query-side adapters, score calibration and class/text alignment rather than adding boxes.
- If a proposal sidecar is revisited, it needs true multi-scale features, genuine objectness/background learning with careful handling of unannotated novel objects, and evaluation gates on novel AP/AP75 rather than base `val_map50` alone.
