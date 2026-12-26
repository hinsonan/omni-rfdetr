# Zero-shot / OV-LVIS ablation record

> Interactive visual explainer: open [`zsd-explainer.html`](zsd-explainer.html) in a browser for a clickable walkthrough of the model pipeline, prompt-head pieces, text bank, loss/matching, eval calibration, experiment history, and resolution tradeoffs.

This is the single record for the zero-shot / open-vocabulary detection (OV-LVIS)
experiments on Omni-RF-DETR. It consolidates the decoder-adapter rank sweep,
placement tests, LoRA and prompt-head ablations, rejected proposal sidecars, and
external LVIS/OV-LVIS comparison notes.

The decoder-adapter/LoRA code, proposal sidecar code, and their CLI flags have
been removed from the runtime; this document preserves their results as
negative-result history. The current implementation builds on the v13
prompt-head path with three zero-initialized, real-time-preserving components:
four-level frozen encoder pooling/fusion, a cached residual text adapter, and
learned per-template text-bank weighting (all ablatable through recipe fields or
`--no-*` train flags). All zero-initialized modules start as exact v13 behavior;
their 312px (v15) and 648px (v16) held-out OV-LVIS numbers are recorded below.

## Scope and constraints

- RF-DETR Seg base weights stay frozen; fixed-class `det` / `seg` outputs remain
  bit-identical.
- The depth path and `checkpoints/v4-nano-enc` / `v4-large-enc` stay separate and
  untouched.
- ZSD adapters and prompt heads must stay variant-agnostic (channel/layer widths
  read from the frozen transformer where needed).
- Checkpoints are selected only on the training split's base validation split
  (`val_map50`), never on held-out LVIS test benchmarks.
- Dataset: `data/datasets/detection/lvis-v1-ovd-benchmark` (866 base classes, 337
  novel/rare classes, federated ZSD).
- Metric: LVIS federated **box AP** (`lvis-federated-bbox`) on full LVIS v1 val,
  `max_dets=300`. Generalized uses base + novel classes; novel-only uses the 337
  novel classes and is easier than generalized APr.
- All runs use `seg-nano`, seed 42, the same 5-epoch recipe, and base-validation
  selection, except the 16-epoch v2 reference, the 648px v16 run noted below,
  the 384/480/576/720px v17 resolution-sweep runs noted below, and the sidecar
  runs noted below.
- Runs are executed sequentially on the single GPU.

## Current best

### Selected model: v17 at 576px

`v17` at **576px** is the selected zero-shot checkpoint — the cost/accuracy knee
from the resolution sweep. It uses the v15 real-time prompt-head recipe (v13 core
+ multi-level encoder fusion + cached residual text adapter + learned template
weighting), the frozen RF-DETR Seg-nano base, no decoder adapter, seed 42,
5 epochs, and base-validation checkpoint selection.

| Metric | Value |
|---|---:|
| Input resolution | 576 |
| Best epoch (1-based) | 5 |
| Generalized AP | **19.06** |
| Generalized AP50 | **26.57** |
| Generalized AP75 | **19.83** |
| Generalized APr | **15.37** |
| Generalized APc | **18.45** |
| Generalized APf | **21.35** |
| Novel-only AP | **17.13** |
| Base validation mAP50 | **38.01** |
| Trainable prompt-head parameters | 1,286,626 |

Compared with the native-312px v13 baseline, 576px improves generalized AP by
`+2.85` (`16.21 -> 19.06`), generalized APr by `+2.01` (`13.36 -> 15.37`),
novel-only AP by `+3.86` (`13.27 -> 17.13`) and base-val mAP50 by `+5.03`
(`32.98 -> 38.01`). Training the five epochs took about 43 minutes total with
5.84 GB peak allocated VRAM (bf16, batch 64).

The 648px `v16` anchor reached `19.09` generalized AP (`+0.03`) and `15.45` APr
(`+0.08`), but costs ~24% more training time and ~25% more peak allocated VRAM,
and is lower on novel-only AP (`16.73` vs `17.13`) and base-val mAP50 (`37.80`
vs `38.01`). **576px is therefore retained as the selected model**, and the other
trained run directories (including 648px and all older/rejected models) were
deleted after the sweep; this document keeps their historical results.

### Best native-resolution (312px) 5-epoch configuration: v13 prompt-head only

`v13` uses the frozen base, the improved prompt head (per-query gated
region/query fusion + zero-initialized query-to-text cross-attention), and the
expanded 9-template text bank, with **no decoder adapter**.

| Metric | Value |
|---|---:|
| Generalised AP | 16.21 |
| Generalized AP50 | 23.34 |
| Generalized AP75 | 16.87 |
| Generalized APr | 13.36 |
| Generalized APc | 14.05 |
| Generalized APf | 19.86 |
| Novel-only AP | 13.27 |
| Base validation mAP50 | 32.98 |
| Trainable prompt-head parameters | 912,609 |

### Native-resolution 16-epoch reference: v2

The 16-epoch v2 reference reached generalized AP `16.33` / APr `13.05` with the
old prompt head/templates and was not retrained with the v13 prompt-head
improvements. It remains the highest native-312px absolute result, but is now
below the 648px v16 result.

## Real-time prompt-head upgrades (v15, 5-epoch benchmark)

Three follow-up components are implemented on top of v13 and stay compatible
with the frozen-base/real-time constraints. All are zero-initialized, so their
initial behavior is exactly v13, and each can be disabled with
`--no-multi-level`, `--no-text-adapter` or `--no-template-weighting`:

| Component | What it does | Added params | Runtime cost |
|---|---|---:|---|
| Multi-level encoder fusion | Pools all four frozen encoder maps and learns zero-initialized residual projections into the deepest map | 148,800 | Extra ROIAligns on existing maps + small MLPs; still one frozen forward |
| Text adapter | Residual `768 -> 128 -> 768` adapter on SigLIP class vectors, folded and cached per vocabulary | 199,040 | Cached once per class bank; no per-image adapter pass |
| Template weighting | Stores per-template vectors in `TextBank` and learns a zero-initialized mix folded into the cached class vector | 26,177 | Folded during `prepare_text_support`; no per-image cost |

The three additions bring the trainable prompt head to 1,286,626 parameters
(from 912,609). Checkpoints record the three recipe booleans; legacy v13
checkpoints load with the new modules at their identity initialization.

The equal-epoch 5-epoch `seg-nano` run (v15) selected epoch 4 on base validation
(`val_map50 = 0.3426`, up from `0.3298` for v13). Held-out LVIS generalized box
AP is `15.93` (`APr 12.93`, `APf 18.58`) vs v13 `16.21` (`APr 13.36`, `APf 19.86`),
while novel-only AP rises to `14.25` from `13.27` and generalized APc rises to
`14.73` from `14.05`. Training took 1,112 s vs 1,083 s for v13 (+2.7% wall time);
the full generalized evaluation took about 405 s vs 292 s. This single-seed
5-epoch result does not establish a generalized-AP gain over v13; it shows the
upgrades train without breaking the frozen-base contract and improve novel-only
AP, with per-component ablations and the full 16-epoch recipe still needed.

At **648px** (v16), the same recipe selected epoch 4 on base validation
(`val_map50 = 0.3780`) and reached held-out LVIS generalized box AP `19.09`
(`APr 15.45`, `APc 17.94`, `APf 21.97`), novel-only AP `16.73`, AP50 `26.23` and
AP75 `19.90`. This was the nominal highest generalized AP by `+0.03` over 576px,
but 576px was selected as the deployed checkpoint on lower cost and higher
novel-only/base-validation accuracy; component isolation at 576/648px and
full-model latency measurement are still needed before changing the 312px
default.

## Resolution sweep (v17, same v15 recipe, seed 42, 5 epochs)

To locate the accuracy/compute knee, the v15 recipe was retrained at 384, 480,
576 and 720px (`v17` runs) alongside the existing 312px v15 and 648px v16
anchors. Every run uses the same recipe, seed, 5 epochs, and base-validation
`val_map50` checkpoint selection. The 648px run was resumed from its saved
epoch-1 state, so its wall time (`3,194 s`) includes the earlier interruption;
per-epoch time at 648px is about `640 s`.

| Resolution | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP | 5-epoch train time | Peak allocated VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 312px (v15) | 4 | 34.26 | 15.93 | 23.67 | 16.37 | 12.93 | 14.73 | 18.58 | 14.25 | 1,064 s (~18 min) | 1.95 GB |
| 384px (v17) | 5 | 34.67 | 17.26 | 24.94 | 17.81 | 15.18 | 15.95 | 19.65 | 16.71 | 1,382 s (~23 min) | 2.78 GB |
| 480px (v17) | 5 | 36.83 | 17.88 | 25.27 | 18.60 | 14.63 | 16.56 | 20.77 | 16.65 | 1,870 s (~31 min) | 4.15 GB |
| 576px (v17) | 5 | 38.01 | 19.06 | 26.57 | 19.83 | 15.37 | 18.45 | 21.35 | 17.13 | 2,581 s (~43 min) | 5.84 GB |
| 648px (v16) | 4 | 37.80 | **19.09** | 26.23 | 19.90 | **15.45** | 17.94 | 21.97 | 16.73 | 3,194 s (~53 min)* | 7.30 GB |
| 720px (v17) | 4 | 37.77 | 18.94 | 26.08 | **19.95** | 14.60 | 18.08 | 21.80 | 16.91 | 3,915 s (~65 min) | 8.94 GB |

Tokens at patch 12 are `(R/12)^2`: 676, 1,024, 1,600, 2,304, 2,916, and 3,600
for 312/384/480/576/648/720. Pixels scale as `(R/312)^2` (1.00× to 5.33×).

### Finding: 576px is the cost/accuracy knee; 720px is past the plateau

- **576px nearly ties 648px** on generalized AP (`19.06` vs `19.09`, a `-0.03`
  difference) while using ~19% less training time and ~20% less peak allocated
  VRAM. It is slightly better on base-val mAP50 (`38.01` vs `37.80`), novel-only
  AP (`17.13` vs `16.73`), AP50 (`26.57` vs `26.23`), and APc (`18.45` vs `17.94`);
  648px remains slightly higher on APr (`15.45` vs `15.37`) and APf (`21.97` vs
  `21.35`).
- **720px is not worth it.** It reaches the best AP75 (`19.95`) but generalized AP
  falls to `18.94` and APr to `14.60`; it costs ~23% more training time and ~22%
  more peak VRAM than 648px, and ~52% / ~53% more than 576px.
- **The curve rises steeply from 312 → 576px:** 312 → 384 adds `+1.33` Gen AP
  for ~30% more time; 384 → 480 adds `+0.62`; 480 → 576 adds `+1.18` for ~38%
  more time. After 576px, 576 → 648 adds `+0.03` Gen AP for ~24% more time, and
  648 → 720 loses `-0.15`.
- **Recommendation:** use **576px** when custom resolution is acceptable and cost
  matters — it delivers effectively the same generalized accuracy as the 648px
  nominal best at lower training/VRAM cost and with the best novel-only AP of
  the sweep. Keep **648px** if the absolute maximum generalized AP (`+0.03`) is
  the only criterion. Keep native **312px** as the default until full-model
  inference latency/VRAM is measured and the resolution choice is made explicitly
  via `--resolution`.

## Main ablation results

All values are LVIS federated box AP (%). `—` means not applicable or not
reported. Adapter params excludes the prompt head; total trainable includes the
prompt head.

| Run | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP | Adapter params | Total trainable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 5-ep control (no adapter) | 4 | 31.41 | 15.26 | 22.00 | 15.89 | 11.98 | 13.01 | 19.22 | 12.31 | 0 | 691,073 |
| v8 rank-64 residual post-layer | 3 | 31.34 | 15.54 | 22.46 | 16.20 | 13.22 | 13.15 | 19.23 | 13.26 | 134,404 | 825,477 |
| v10 rank-128 residual | 4 | 31.40 | 15.36 | 22.28 | 15.99 | 12.60 | 13.07 | 19.12 | 12.92 | 265,732 | 956,805 |
| v10 rank-256 residual | 3 | 31.28 | 15.36 | 22.34 | 15.97 | 12.48 | 13.10 | 19.14 | 13.46 | 528,388 | 1,219,461 |
| v10 rank-512 residual | 3 | 31.34 | 15.42 | 22.42 | 15.96 | 12.71 | 13.13 | 19.15 | 13.11 | 1,053,700 | 1,744,773 |
| v9 rank-1024 residual | 4 | 31.36 | 15.30 | 22.34 | 15.89 | 12.31 | 13.08 | 19.09 | 12.67 | 2,104,324 | 2,795,397 |
| v11 rank-64 residual all sites | 3 | 31.60 | 15.43 | 22.31 | 16.03 | 12.95 | 13.06 | 19.18 | 13.30 | 537,616 | 1,228,689 |
| **v13 prompt-head only** | 5 | 32.98 | 16.21 | 23.34 | 16.87 | 13.36 | 14.05 | 19.86 | 13.27 | 0 | 912,609 |
| v15 multi-level + text adapter + template weighting | 4 | 34.26 | 15.93 | 23.67 | 16.37 | 12.93 | 14.73 | 18.58 | 14.25 | 0 | 1,286,626 |
| **v16 v15 recipe at 648px** | 4 | **37.80** | **19.09** | **26.23** | **19.90** | **15.45** | **17.94** | **21.97** | **16.73** | 0 | 1,286,626 |
| v14 LoRA only (old prompt head + 7 templates) | 3 | 31.02 | 15.25 | 22.03 | 15.87 | 12.40 | 13.06 | 18.94 | 12.99 | 399,360 | 1,311,969 |
| v12 rank-16 LoRA + prompt head | 3 | **33.44** | 16.18 | **23.41** | 16.77 | 12.88 | **14.18** | 19.85 | **14.83** | 399,360 | 1,311,969 |
| v2 reference 16 epochs | 15 | 33.78 | 16.33 | 24.04 | 16.85 | 13.05 | 14.73 | 19.56 | 15.56 | 0 | 691,073 |

### Decoder adapter rank/placement notes

- Rank 64 post-layer residual was the original best decoder-adapter setting
  (`15.54` generalized AP / `13.22` APr vs `15.26` / `11.98` control).
- Increasing residual rank to 128/256/512/1024 did not improve generalized AP;
  rank 1024 fell back to `15.30` and below the control on APr.
- Adding adapters at every decoder site (`layer,self_attn,cross_attn,ffn`, 16
  adapters, 537,616 params) gave `15.43` / `12.95`, below post-layer-only rank 64.
- Decoder adapter params for `seg-nano` (`d_model=256`, 4 layers): one residual
  adapter is `769 + 513r`, total `3,076 + 2,052r`.
- Base decoder parameter count is `6,084,992`; base model is `33,577,475`.
- Implementation detail: hook the whole `self_attn` module for sublayer adapters,
  not `self_attn.out_proj`; PyTorch's MHA fast path can bypass calling `out_proj`
  as a module. The hook adapts the first tensor of `(attention_output, weights)`.

### Decoder LoRA notes

- LoRA rank 16 was applied to decoder FFN (`linear1`, `linear2`) and cross-attn
  projections (`sampling_offsets`, `attention_weights`, `value_proj`,
  `output_proj`) on all 4 layers: `399,360` parameters.
- LoRA alone (`v14`) did not improve generalized AP (`15.25` vs `15.26` control)
  and lowered base-val mAP50 (`31.02` vs `31.41`).
- LoRA + prompt head (`v12`) did not beat prompt-head-only (`v13`) on generalized
  AP/APr (`16.18/12.88` vs `16.21/13.36`), though v12 had higher novel-only AP
  (`14.83` vs `13.27`), APc (`14.18` vs `14.05`) and base-val mAP50 (`33.44` vs
  `32.98`).
- Prompt head excluding LoRA has `912,609` parameters; total trainable v12/v14
  is `1,311,969` (`3.91%` of base).

## What worked

1. **Prompt-head improvements are the primary driver.** Query-gated fusion,
   zero-initialized query-to-text cross-attention, and the expanded 9-template
   text bank (`v13`) improved generalized AP and APr over the 5-epoch control and
   over rank-64 residual, while keeping the base frozen and using only 912,609
   trainable parameters.
2. **Rank-64 post-layer residual adapters helped at equal epochs** (`+0.28` Gen
   AP, `+1.24` Gen APr vs 5-epoch control) but were later superseded by prompt-head
   improvements; they remain a valid opt-in baseline, not the default.
3. **Tier-1 OVD recipe** used throughout: federated negatives 64, max logit scale
   3.55, mixup weight 0.5, synonym-expanded prompts, base-val selection.
4. **Resolution sweep found the knee at 576px:** Gen AP rises `15.93 -> 19.06`
   from 312 to 576px; 648px is effectively tied at `19.09` for ~24% more
   training time, and 720px drops to `18.94` despite higher cost. The 576px
   run has the best novel-only AP (`17.13`) of the sweep.
5. **Frozen-base guardrails worked:** no fixed det/seg regression, adapter hooks
   temporary/ZSD-only, checkpoints strictly reject base-fingerprint changes.

## What did not work

1. **Scaling decoder residual rank past 64** (128/256/512/1024): no generalized
   AP improvement; rank 1024 worse than no adapter on generalized AP/APr.
2. **Putting residual adapters at every decoder site** (`v11`, all 4 sites × 4
   layers): lower generalized AP/APr than post-layer-only rank 64, 4x params.
3. **Decoder LoRA alone** (`v14`): no generalized-AP gain over the no-adapter
   control and lower base-val mAP50.
4. **Decoder LoRA + prompt head** (`v12`): not better than prompt-head-only on
   generalized AP/APr; the extra 399k params do not pay for themselves on the
   primary OV-LVIS generalized metric. Keep LoRA opt-in if novel-only AP is the
   target, and re-check with seed repeats.
5. **Proposal sidecars** (`v3`–`v6`): see the next section; all failed badly.
6. **No prompt-head component isolation yet:** v13 bundles query gate,
   cross-attention and 9 templates; separate ablations are still needed to know
   which part gives the gain.

## Rejected proposal-sidecar experiments

The proposal sidecar code and flags were removed; the working tree keeps the
prompt-head path. Sidecar runs were 5–10 epochs, whereas v2 control was 5 epochs
and v2 full 16 epochs.

| Run | Design | Epochs | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | First OLN-style class-agnostic sidecar | 10 | 9 | 0.3328 | 4.71 | 12.18 | 2.75 | 3.21 | 3.40 | 6.83 | 3.93 |
| v4 | Revised sidecar fusion/weighting | 10 | 8 | 0.3211 | 10.41 | 20.15 | 8.50 | 7.93 | 8.22 | 13.95 | 7.67 |
| v5 | Copied-level pseudo-FPN sidecar | 7 (stopped) | 7 | 0.3215 | not evaluated | — | — | — | — | — | — |
| v6 | Three-stage OLN-Box + IoU quality head | 5 | 5 | 0.3124 | 6.96 | 15.68 | 4.96 | 4.82 | 5.11 | 9.96 | 5.25 |
| v2 control | No sidecar | 5 | 4 | 0.3141 | **15.26** | **22.00** | **15.89** | **11.98** | **13.01** | **19.22** | **12.31** |
| v2 full | No sidecar | 16 | 15 | 0.3378 | 16.33 | 24.04 | 16.85 | 13.05 | 14.73 | 19.56 | 15.56 |

Why the sidecar underperformed:

1. **Single-scale localization** — deepest frozen map only; coarse grid and
   softplus offsets cannot localize small LVIS objects; v5's copied-level
   pseudo-FPN was not a true multi-scale FPN.
2. **Quality treated as objectness without background supervision** — positive-only
   center sampling plus `-2.0` bias let background boxes score highly.
3. **Stage-2 background target conflicts with novel classes** — base-only GT makes
   unannotated novel objects look like background and suppresses them.
4. **Sidecar proposals altered prompt-head training** — bad sidecar boxes could
   degrade calibration of the frozen base queries as well.
5. **Proposal recall was not proven to be the bottleneck** — adding boxes created
   more false-positive surfaces against the text bank and consumed detection budget.
6. **Base val `val_map50` hid the regression** — v2 and v6 had similar base-val
   mAP50 while held-out AP75/novel AP differed by 2–3x.

Sidecar artifacts were removed except the v2 checkpoints and v2 5-epoch control.

## External LVIS / OV-LVIS comparison snapshot

### Metric caveat

- Standard OV-LVIS papers (ViLD, RegionCLIP, DetPro, OV-DETR, Detic, F-VLM,
  CoDet, RALF, CLIPSelf) report **mask AP** on the 866/337 split.
- Our benchmark reports **box AP** on full LVIS v1 val (`max_dets=300`).
- YOLO-World/YOLOE report **box AP**, but train end-to-end on large external
  datasets and use larger resolution/backbones.
- Therefore our box AP is not directly comparable to mask-AP OV-LVIS tables;
  generalized box AP/APr is the only reasonable metric-type match to
  YOLO-World/YOLOE, still with training-protocol caveats.

### OV-LVIS / LVIS benchmark comparison — all models

This single table places the current Omni model beside the published OV-LVIS
literature and modern LVIS zero-shot detectors. **Read the Metric and Eval columns
before comparing numbers**: standard OV-LVIS papers report mask AP, while Omni
and YOLO-World/YOLOE report box AP. YOLOE numbers are on LVIS minival, not val.

| Method | Backbone / model | Training data | Metric | Eval set | AP | APr | APc | APf | Source |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **Omni v16 v15 recipe at 648px (ours)** | Seg-nano, frozen RF-DETR, 648px | LVIS base only | **Box AP** | LVIS v1 val | **19.09** | **15.45** | 17.94 | 21.97 | this repo |
| Omni v13 prompt-head only (ours) | Seg-nano, frozen RF-DETR, 312px | LVIS base only | Box AP | LVIS v1 val | 16.21 | 13.36 | 14.05 | 19.86 | this repo |
| Omni v15 real-time upgrades (ours) | Seg-nano, frozen RF-DETR, 312px | LVIS base only | Box AP | LVIS v1 val | 15.93 | 12.93 | 14.73 | 18.58 | this repo |
| Omni v2 16-ep reference (ours) | Seg-nano, frozen RF-DETR | LVIS base only | Box AP | LVIS v1 val | 16.33 | 13.05 | 14.73 | 19.56 | this repo |
| Omni v12 LoRA + prompt head (ours) | Seg-nano, frozen RF-DETR | LVIS base only | Box AP | LVIS v1 val | 16.18 | 12.88 | 14.18 | 19.85 | this repo |
| YOLO-Worldv2-S | YOLOv8-S, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 17.3 | 11.3 | 14.9 | 22.7 | YOLO-World repo |
| YOLO-Worldv2-M | YOLOv8-M, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 23.5 | 17.1 | 20.0 | 30.1 | YOLO-World repo |
| YOLO-Worldv2-L | YOLOv8-L, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 26.0 | 18.6 | 23.0 | 32.6 | YOLO-World repo |
| YOLO-Worldv2-L | YOLOv8-L, 640px | O365 + GoldG + CC3M-Lite | Box AP | LVIS val 1.0 | 26.6 | 20.3 | 23.2 | 33.2 | YOLO-World repo |
| YOLO-Worldv2-L (CLIP-Large) | YOLOv8-L, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 27.1 | 19.9 | 23.9 | 33.9 | YOLO-World repo |
| YOLO-Worldv2-X | YOLOv8-X, 640px | O365 + GoldG + CC3M-Lite | Box AP | LVIS val 1.0 | 28.4 | 20.6 | 25.6 | 35.0 | YOLO-World repo |
| YOLO-Worldv2-XL | YOLOv8-XL, 640px | O365 + GoldG + CC3M-Lite | Box AP | LVIS val 1.0 | 29.1 | 21.1 | 26.3 | 35.8 | YOLO-World repo |
| YOLOE-v8-S | YOLOE-v8-S, 12M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 27.9 | 22.3 | 27.8 | 29.0 | YOLOE repo |
| YOLOE-v8-M | YOLOE-v8-M, 27M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 32.6 | 26.9 | 31.9 | 34.4 | YOLOE repo |
| YOLOE-v8-L | YOLOE-v8-L, 45M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 35.9 | 33.2 | 34.8 | 37.3 | YOLOE repo |
| YOLOE-11-S | YOLOE-11-S, 10M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 27.5 | 21.4 | 26.8 | 29.3 | YOLOE repo |
| YOLOE-11-M | YOLOE-11-M, 21M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 33.0 | 26.9 | 32.5 | 34.5 | YOLOE repo |
| YOLOE-11-L | YOLOE-11-L, 26M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 35.2 | 29.1 | 35.0 | 36.5 | YOLOE repo |
| ViLD | RN50-FPN | CLIP | Mask AP | OV-LVIS val | 22.5 | 16.1 | 20.0 | 28.3 | OV-DETR project table |
| ViLD-Ens | RN50-FPN | CLIP | Mask AP | OV-LVIS val | 25.5 | 16.6 | 24.6 | 30.3 | CoDet Table 1 / F-VLM |
| RegionCLIP | RN50-C4 | Caption | Mask AP | OV-LVIS val | 28.2 | 17.1 | 27.4 | 34.0 | CoDet Table 1 |
| DetPro | RN50-FPN | CLIP | Mask AP | OV-LVIS val | 25.9 | 19.8 | 25.6 | 28.9 | CoDet Table 1 |
| OV-DETR | RN50-C4 | Caption | Mask AP | OV-LVIS val | 26.6 | 17.4 | 25.0 | 32.5 | CoDet / OV-DETR |
| PromptDet | RN50-FPN | Caption | Mask AP | OV-LVIS val | 21.4 | 19.0 | 18.5 | 25.8 | CoDet Table 1 |
| Detic | RN50 | Caption | Mask AP | OV-LVIS val | 30.9 | 19.5 | — | — | CoDet Table 1 |
| F-VLM | RN50-FPN | CLIP | Mask AP | OV-LVIS val | 24.2 | 18.6 | — | — | F-VLM Table 1 |
| VLDet | RN50 | Caption | Mask AP | OV-LVIS val | 30.1 | 21.7 | 29.8 | 34.3 | CoDet Table 1 |
| BARON | RN50-FPN | CLIP | Mask AP | OV-LVIS val | 27.6 | 22.6 | 27.6 | 29.8 | CoDet Table 1 |
| OADP | RN50 | CLIP | Mask AP | OV-LVIS val | 26.0 | 19.9 | 26.0 | 28.7 | RALF Table 2 |
| OADP + RALF | RN50 | CLIP + retrieval/LLM | Mask AP | OV-LVIS val | 26.6 | 21.9 | 26.2 | 29.1 | RALF Table 2 |
| CoDet | RN50 | Caption (CC3M) | Mask AP | OV-LVIS val | 30.7 | 23.4 | 30.0 | 34.6 | CoDet Table 1 |
| CORA | RN50x4 | CLIP | Mask AP | OV-LVIS val | — | 22.2 | — | — | CORA paper |
| CORA+ | RN50x4 | CLIP + pseudo boxes | Mask AP | OV-LVIS val | — | 28.1 | — | — | CORA paper |
| F-VLM | RN50x64 | CLIP | Mask AP | OV-LVIS val | 34.9 | 32.8 | — | — | F-VLM Table 1 |
| F-ViT | ViT-B/16 | CLIP | Mask AP | OV-LVIS val | 15.4 | 11.5 | 12.3 | 20.6 | CLIPSelf Table A7 |
| F-ViT | ViT-L/14 | CLIP | Mask AP | OV-LVIS val | 28.7 | 24.2 | 27.9 | 31.5 | CLIPSelf Table A7 |
| F-ViT + CLIPSelf | ViT-B/16 | CLIP + self-distill | Mask AP | OV-LVIS val | 25.2 | 25.3 | 21.8 | 29.1 | CLIPSelf Table A7 |
| F-ViT + CLIPSelf | ViT-L/14 | CLIP + self-distill | Mask AP | OV-LVIS val | 35.1 | 34.9 | 34.6 | 35.6 | CLIPSelf Table A7 |
| OWL-ViT | ViT-L/14 | Web image-text | Mask AP | OV-LVIS val | 34.7 | 25.6 | — | — | CLIPSelf Table A7 |
| RO-ViT | ViT-L/16 | CLIP/contrastive | Mask AP | OV-LVIS val | 34.0 | 32.1 | — | — | CLIPSelf Table A7 |
| CFM-ViT | ViT-L/16 | CLIP/contrastive | Mask AP | OV-LVIS val | 36.6 | 33.9 | — | — | CLIPSelf Table A7 |
| CoDet | Swin-B | Caption (CC3M) | Mask AP | OV-LVIS val | 39.2 | 29.4 | 39.5 | 43.0 | CoDet Table 1 |
| CoDet | EVA02-L | Caption (CC3M) | Mask AP | OV-LVIS val | 44.7 | 37.0 | 46.3 | 46.3 | CoDet Table 1 |

Interpretation:

- Our v16 648px generalized box AP `19.09` / APr `15.45` exceeds the published
  YOLO-Worldv2-S `17.3` AP / `11.3` APr in box-AP metric type. This is not a
  matched-protocol comparison: YOLO-World trains end-to-end with external
  Objects365+GoldG data at 640px and a smaller model (~13M params vs our ~34.9M
  frozen Seg-nano with 1.29M trainable prompt-head params), while we train only
  on LVIS base classes and keep the RF-DETR base frozen.
- Standard OV-LVIS mask-AP tables require mask evaluation for our model or box
  evaluation of those models through our exact evaluator before direct
  comparison.
- YOLOE rows are LVIS minival box AP and must not be mixed with LVIS val rows
  without re-evaluation.

## Recommended next steps

1. Keep **v17 at 576px** as the selected model (Gen AP `19.06`, APr `15.37`, novel AP `17.13`, ~43 min / 5.84 GB training). Do not use 720px; 648px is the historical nominal max by `+0.03` Gen AP but costs more and was not retained. Keep native 312px as the default CLI resolution until full-model inference latency/VRAM is measured.
2. Run v16 at the full 16-epoch recipe and 2–3 seeds, and compare against 312px v13/v15 under the same schedule.
3. Isolate prompt-head components and the three v15 additions with the `--no-*` flags, at both 312px and 648px.
4. Profile per-image inference latency/VRAM for v13 (312px) vs v15 (312px) vs v16 (648px), especially multi-level ROIAlign cost and 648px base cost.
5. Run proposal-recall@100 / oracle-box diagnostics and tiled-inference
   diagnostics to measure candidate-generation headroom.
6. If recall is the bottleneck, revisit ZSD-only extra queries/dense branch rather
   than decoder LoRA; do not rebuild the failed sidecar unchanged.
7. Test the winning prompt head on `seg-large`; verify `feature_dim` for each
   variant (PromptHead currently defaults to 384).
8. Before paper/release claims, add external local evaluations (YOLO-Worldv2-S/M,
   YOLOE-v8-S/M) through our exact LVIS evaluator and state protocol differences.

## Artifacts

**Retained on disk (selected 576px model):**
- v17 selected model: `runs/detection/lvis-v1-ovd-v17-res576-prompt-head`, eval
  `runs/eval/lvis-v1-ovd-v17-res576-prompt-head-zsd`

Other run directories were deleted after the resolution sweep; the paths below
record the historical runs documented in this file.

- v2 5-epoch control: `runs/detection/lvis-v1-ovd-v2-5ep`, eval
  `runs/eval/lvis-v1-ovd-v2-5ep-zsd`
- v2 16-epoch reference: `runs/detection/lvis-v1-ovd-v2`, eval
  `runs/eval/lvis-v1-ovd-v2-zsd`
- v8 rank-64 residual: `runs/detection/lvis-v1-ovd-v8-decoder-adapter`, eval
  `runs/eval/lvis-v1-ovd-v8-decoder-adapter-zsd`
- Ranks 128/256/512: `runs/detection/lvis-v1-ovd-v10-decoder-adapter-r{128,256,512}`,
  evals `runs/eval/lvis-v1-ovd-v10-decoder-adapter-r{128,256,512}-zsd`
- Rank 1024: `runs/detection/lvis-v1-ovd-v9-decoder-adapter-r1024`, eval
  `runs/eval/lvis-v1-ovd-v9-decoder-adapter-r1024-zsd`
- v11 all-sites residual: `runs/detection/lvis-v1-ovd-v11-decoder-adapter-all-r64`,
  eval `runs/eval/lvis-v1-ovd-v11-decoder-adapter-all-r64-zsd`
- v13 prompt-head only: `runs/detection/lvis-v1-ovd-v13-prompt-head-only`, eval
  `runs/eval/lvis-v1-ovd-v13-prompt-head-only-zsd`
- v15 real-time upgrades: `runs/detection/lvis-v1-ovd-v15-realtime-prompt-head`, eval
  `runs/eval/lvis-v1-ovd-v15-realtime-prompt-head-zsd`
- v16 v15 recipe at 648px: `runs/detection/lvis-v1-ovd-v16-res648-prompt-head`,
  eval `runs/eval/lvis-v1-ovd-v16-res648-prompt-head-zsd`
- v17 resolution sweep: `runs/detection/lvis-v1-ovd-v17-res{384,480,576,720}-prompt-head`,
  evals `runs/eval/lvis-v1-ovd-v17-res{384,480,576,720}-prompt-head-zsd`
- v14 LoRA only: `runs/detection/lvis-v1-ovd-v14-lora-only`, eval
  `runs/eval/lvis-v1-ovd-v14-lora-only-zsd`
- v12 LoRA + prompt head: `runs/detection/lvis-v1-ovd-v12-lora-r16-prompt`, eval
  `runs/eval/lvis-v1-ovd-v12-lora-r16-prompt-zsd`
- Sidecar code/artifacts were removed; numbers above are kept as negative-result
  documentation.

## Sources for external tables

- F-VLM: https://arxiv.org/html/2209.15639v2 (Table 1)
- OV-DETR: https://mmlab-ntu.github.io/project/ovdetr (Table 1)
- CoDet: https://arxiv.org/html/2310.16667v1 (Table 1)
- RALF: https://arxiv.org/html/2404.05687v1 (Table 2)
- CLIPSelf: https://arxiv.org/html/2310.01403v2 (Table A7)
- CORA: https://arxiv.org/html/2303.13076v1
- YOLO-World v2: https://github.com/AILab-CVC/YOLO-World/blob/master/docs/yoloworld_v2_results.md
- YOLOE: https://github.com/THU-MIG/yoloe/blob/main/README.md
