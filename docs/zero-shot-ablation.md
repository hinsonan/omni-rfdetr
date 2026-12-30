# Zero-shot / OV-LVIS ablation record

> Interactive model explorer & guide: [`omni-rfdetr-model-explorer-and-guide.html`](omni-rfdetr-model-explorer-and-guide.html).

Concise record of the zero-shot / open-vocabulary detection experiments on
Omni-RF-DETR. The decoder-adapter, LoRA, and proposal-sidecar code has been
removed; those results remain here as negative-result history. The current
prompt-head path keeps the frozen RF-DETR base frozen and adds three
zero-initialized, real-time-compatible components: four-level encoder pooling
and fusion, a cached residual text adapter, and learned per-template text-bank
weighting.

## Protocol

- Base weights frozen; fixed `det`/`seg` outputs stay bit-identical.
- Dataset: `data/datasets/detection/lvis-v1-ovd-benchmark` (866 base classes,
  337 novel classes, federated ZSD).
- Metric: LVIS federated box AP (`lvis-federated-bbox`) on full LVIS v1 val,
  `max_dets=300`; novel-only AP is the 337-novel subset and is easier than
  generalized APr.
- Selection: base-validation `val_map50` on the training split only; never on
  held-out LVIS val. Seed 42; new output directory per run.
- Shared recipe: 5 epochs unless noted, federated negatives 64, max logit scale
  3.55, mixup weight 0.5, synonym-expanded prompts, 9-template text bank.

## Retained checkpoints

| Model | Input | Epochs | Best epoch | Base val mAP50 | Gen AP | AP50 | AP75 | APr | APc | APf | Novel AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v17 seg-nano | 576 | 5 | 5 | 38.01 | 19.06 | 26.57 | 19.83 | 15.37 | 18.45 | 21.35 | 17.13 |
| v17 seg-nano | 576 | 20 | 10 | 38.71 | 19.20 | 27.34 | 19.84 | 13.98 | 19.61 | 21.04 | 16.77 |
| v18 seg-large | 504 | 5 | 5 | 38.67 | 19.48 | 27.59 | 20.18 | 13.13 | 18.56 | 23.29 | 17.90 |
| **v18 seg-large** | **504** | **20** | **16** | **40.42** | **20.70** | **29.61** | **21.27** | **15.85** | **21.01** | 22.47 | **19.30** |

The 20-epoch `seg-large` 504px checkpoint is the best overall and leads
`seg-nano` on every reported metric. The 20-epoch `seg-nano` run early-stopped
after epoch 15 (`patience 5`). The 5-epoch checkpoints remain for schedule
comparison. Trainable prompt-head parameters: 1,286,626 (912,609 for v13).

## Resolution sweep (seg-nano, 5 epochs, v15 recipe)

| Resolution | Base val mAP50 | Gen AP | APr | Novel AP | Train time | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 312 (v15) | 34.26 | 15.93 | 12.93 | 14.25 | ~18 min | 1.95 GB |
| 384 | 34.67 | 17.26 | 15.18 | 16.71 | ~23 min | 2.78 GB |
| 480 | 36.83 | 17.88 | 14.63 | 16.65 | ~31 min | 4.15 GB |
| **576** | **38.01** | **19.06** | 15.37 | **17.13** | ~43 min | 5.84 GB |
| 648 (v16) | 37.80 | 19.09 | **15.45** | 16.73 | ~53 min | 7.30 GB |
| 720 | 37.77 | 18.94 | 14.60 | 16.91 | ~65 min | 8.94 GB |

576px is the cost/accuracy knee: 648px adds only `+0.03` Gen AP for ~24% more
training time and ~25% more VRAM, while 720px loses accuracy. The retained 504px
`seg-large` run later surpassed both.

## What we tried

| Experiment | Result | Decision |
|---|---|---|
| No-adapter control (v2 5-ep, old prompt head) | 15.26 Gen AP, 11.98 APr, 12.31 novel | Baseline |
| Decoder residual adapters, ranks 64–1024 (v8–v10) | Best: rank-64 post-layer 15.54 Gen AP / 13.22 APr; larger ranks did not improve | Removed |
| Residual adapters at all decoder sites (v11) | 15.43 Gen AP / 12.95 APr, 537k adapter params | Removed |
| Decoder LoRA only (v14) | 15.25 Gen AP, 31.02 base-val mAP50 | Removed |
| LoRA + prompt head (v12) | 16.18 Gen AP / 12.88 APr vs v13 16.21 / 13.36; higher novel AP 14.83 | Not adopted; extra params do not pay on primary metric |
| Prompt-head only (v13: gated fusion, query-to-text cross-attention, 9 templates) | 16.21 Gen AP, 13.36 APr, 13.27 novel at 312px | Adopted as core |
| v15 real-time upgrades (multi-level fusion, text adapter, template weighting) | 15.93 Gen AP / 14.25 novel at 312px; zero-initialized | Adopted as scaled recipe |
| Proposal sidecars (v3–v6) | 4.71–10.41 Gen AP; v5 stopped unevaluated; worse than 15.26 control | Removed |
| Longer schedule (20 epochs) | seg-large `+1.22` Gen AP (`19.48 -> 20.70`); seg-nano `+0.14` (`19.06 -> 19.20`) | 20-ep seg-large primary; seg-nano smaller alternative |

Why the rejected ideas failed: larger decoder adapters and LoRA added params
without improving generalized accuracy; proposal sidecars used single-scale
localization, applied background supervision that suppressed novel objects, and
disturbed prompt-head calibration; their failure was hidden by base-val mAP50.
The frozen-base guardrails worked throughout: no fixed det/seg regression and
checkpoints reject base-fingerprint changes.

## Comparison with YOLO-World and YOLOE

These are context tables, not a single leaderboard. External rows are reported
by their authors and have not been reproduced locally; the evaluation splits
and training budgets differ, and Omni rows are single-seed runs.

### Same-protocol LVIS v1 val comparison (box AP)

| Method | Backbone / model | Training data | Eval set | AP | APr | APc | APf | Source |
|---|---|---|---|---:|---:|---:|---:|---|
| Omni v18 seg-large 504px, 20 ep (ours) | RF-DETR Seg-large, frozen, 504px | LVIS base only | LVIS v1 val | 20.70 | 15.85 | 21.01 | 22.47 | this repo |
| Omni v17 seg-nano 576px, 20 ep (ours) | RF-DETR Seg-nano, frozen, 576px | LVIS base only | LVIS v1 val | 19.20 | 13.98 | 19.61 | 21.04 | this repo |
| YOLO-Worldv2-S | YOLOv8-S, 640px | O365 + GoldG | LVIS val 1.0 | 17.3 | 11.3 | 14.9 | 22.7 | YOLO-World repo |
| YOLO-Worldv2-M | YOLOv8-M, 640px | O365 + GoldG | LVIS val 1.0 | 23.5 | 17.1 | 20.0 | 30.1 | YOLO-World repo |
| YOLO-Worldv2-L | YOLOv8-L, 640px | O365 + GoldG | LVIS val 1.0 | 26.0 | 18.6 | 23.0 | 32.6 | YOLO-World repo |

On this shared protocol, Omni sits between YOLO-Worldv2-S and YOLO-Worldv2-M;
it does not claim to beat the larger standalone models.

### YOLOE reported context (LVIS minival, not directly comparable)

| Method | Backbone / model | Training data | Eval set | AP | APr | APc | APf | Source |
|---|---|---|---|---:|---:|---:|---:|---|
| YOLOE-v8-S | YOLOE-v8-S, 12M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 27.9 | 22.3 | 27.8 | 29.0 | YOLOE repo |
| YOLOE-v8-M | YOLOE-v8-M, 27M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 32.6 | 26.9 | 31.9 | 34.4 | YOLOE repo |
| YOLOE-v8-L | YOLOE-v8-L, 45M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 35.9 | 33.2 | 34.8 | 37.3 | YOLOE repo |
| YOLOE-11-S | YOLOE-11-S, 10M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 27.5 | 21.4 | 26.8 | 29.3 | YOLOE repo |
| YOLOE-11-M | YOLOE-11-M, 21M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 33.0 | 26.9 | 32.5 | 34.5 | YOLOE repo |
| YOLOE-11-L | YOLOE-11-L, 26M, 640px | O365 + GoldG + GQA/Flickr | LVIS minival | 35.2 | 29.1 | 35.0 | 36.5 | YOLOE repo |

YOLOE reports higher absolute AP, but on a different split and with end-to-end
training on much larger external datasets at 640px. Do not mix these rows with
LVIS v1 val numbers until YOLOE is re-evaluated on the same split and evaluator.

### What makes Omni different

- **Frozen base, preserved outputs.** Open-vocabulary capability is added with a
  1.29M-parameter trainable prompt head while the RF-DETR Seg base stays frozen;
  fixed-class detection and segmentation outputs remain bit-identical.
- **One base, several tasks.** The same model serves fixed-class detection and
  instance segmentation, zero-shot detection and segmentation, prompted/few-shot
  detection and segmentation, and relative depth through sibling adapters.
- **Small training budget.** The retained zero-shot recipe trains only the
  prompt head on LVIS base classes; YOLO-World and YOLOE train whole detectors
  end-to-end on O365 + GoldG (and GQA/Flickr for YOLOE).
- **One deployable bundle.** A single portable folder and combined ONNX graph
  carry detection, segmentation, depth and prompt paths together, with bf16
  PyTorch and fp32 ONNX support.
- **Honest scope.** YOLO-World and YOLOE are stronger standalone open-vocabulary
  detectors on the reported numbers. Omni's thesis is compositional adaptation
  on one frozen base, not replacing those detectors on a raw-AP leaderboard.

## Next steps

1. Use 20-epoch `v18 seg-large 504px` as primary; keep 20-epoch `v17 seg-nano
   576px` as the smaller-base alternative. See `notebooks/zero-shot-comparison.ipynb`
   for live boxes, masks, latency, throughput, and VRAM.
2. Repeat the 20-epoch schedule with 2–3 seeds for both variants.
3. Isolate the three v15 prompt-head additions with `--no-*` flags at 576px
   `seg-nano` and 504px `seg-large`.
4. Evaluate ZSD mask quality/calibration and run proposal-recall diagnostics
   before revisiting ZSD-only extra queries or dense branches.
5. Re-evaluate YOLO-Worldv2/YOLOE locally through the exact LVIS evaluator before
   external claims.

## Artifacts

Retained on disk:

- v17 `seg-nano` 576px, 5 epochs: `runs/detection/lvis-v1-ovd-v17-res576-prompt-head`,
  eval `runs/eval/lvis-v1-ovd-v17-res576-prompt-head-zsd`
- v17 `seg-nano` 576px, 20 epochs: `runs/detection/lvis-v1-ovd-v17-res576-prompt-head-e20`,
  eval `runs/eval/lvis-v1-ovd-v17-res576-prompt-head-e20-zsd`
- v18 `seg-large` 504px, 5 epochs:
  `runs/detection/lvis-v1-ovd-v18-seg-large-res504-prompt-head`,
  eval `runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-zsd`
- v18 `seg-large` 504px, 20 epochs:
  `runs/detection/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20`,
  eval `runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20-zsd`

Earlier ablation run directories were deleted; their results are recorded above.

## Sources

- YOLO-World v2: https://github.com/AILab-CVC/YOLO-World/blob/master/docs/yoloworld_v2_results.md
- YOLOE: https://github.com/THU-MIG/yoloe/blob/main/README.md
