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
their 312px (v15), 576px (v17 seg-nano), 648px (v16), and 504px (v18 seg-large)
held-out OV-LVIS numbers are recorded below. The two retained checkpoints are
`seg-nano` 576px and `seg-large` 504px.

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
  selection, except the 16-epoch v2 reference, the 648px v16 run, the
  384/480/576/720px v17 resolution-sweep runs, the 504px v18 `seg-large` run,
  and the sidecar runs noted below.
- Runs are executed sequentially on the single GPU.

## Retained models

Both retained checkpoints use the same real-time prompt-head recipe (v13 core +
multi-level encoder fusion + cached residual text adapter + learned template
weighting), no decoder adapter, seed 42, 5 epochs, and base-validation checkpoint
selection. They differ only in the frozen RF-DETR Seg base and input resolution.

### Selected seg-nano model: v17 at 576px

`v17` at **576px** is the retained cost/accuracy `seg-nano` checkpoint — the knee
from the resolution sweep. It uses the frozen RF-DETR Seg-nano base.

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
| 5-epoch training time | ~43 min |
| Peak allocated training VRAM | 5.84 GB |

Compared with the native-312px v13 baseline, 576px improves generalized AP by
`+2.85` (`16.21 -> 19.06`), generalized APr by `+2.01` (`13.36 -> 15.37`),
novel-only AP by `+3.86` (`13.27 -> 17.13`) and base-val mAP50 by `+5.03`
(`32.98 -> 38.01`).

The 648px `v16` anchor reached `19.09` generalized AP (`+0.03`) and `15.45` APr
(`+0.08`), but costs ~24% more training time and ~25% more peak allocated VRAM,
and is lower on novel-only AP (`16.73` vs `17.13`) and base-val mAP50 (`37.80`
vs `38.01`). The 576px checkpoint is therefore retained; the other resolution-sweep
runs were deleted after the sweep, while this document keeps their historical
results.

### Retained seg-large model: v18 at 504px

`v18` applies the same recipe to the frozen RF-DETR **Seg-large** base at its
native **504px** resolution.

| Metric | Value |
|---|---:|
| Input resolution | 504 |
| Best epoch (1-based) | 5 |
| Generalized AP | **19.48** |
| Generalized AP50 | **27.59** |
| Generalized AP75 | **20.18** |
| Generalized APc | **18.56** |
| Generalized APf | **23.29** |
| Generalized APr | 13.13 |
| Novel-only AP | **17.90** |
| Base validation mAP50 | **38.67** |
| Trainable prompt-head parameters | 1,286,626 |
| 5-epoch training time | 2,171 s (~36 min) |
| Peak allocated training VRAM | 4.65 GB |

Compared with the retained `seg-nano` 576px checkpoint, `seg-large` 504px gains
`+0.42` generalized AP, `+1.02` AP50, `+0.35` AP75, `+0.11` APc, `+1.94` APf,
`+0.77` novel-only AP, and `+0.66` base-val mAP50, while losing `-2.24` APr. It
trains in ~36 min vs ~43 min and uses 4.65 GB vs 5.84 GB peak allocated VRAM,
because 504px has fewer tokens than 576px. Both checkpoints are retained:
`seg-nano` 576px keeps the stronger rare-class APr, while `seg-large` 504px is
stronger on generalized/frequent accuracy. See
`notebooks/zero-shot-comparison.ipynb` for side-by-side boxes, ZSD masks,
latency/throughput, and VRAM.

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
below the retained 504px `seg-large` and 576px `seg-nano` checkpoints.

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
AP75 `19.90`. It was the nominal highest `seg-nano` resolution-sweep point by
`+0.03` AP over 576px, but 576px was preferred on lower cost and higher
novel-only/base-validation accuracy; the later 504px `seg-large` run superseded
both on generalized AP.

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
  the only criterion. The comparison notebook now reports live inference
  latency/throughput/VRAM for the retained 576px `seg-nano` and 504px
  `seg-large` checkpoints.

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
| v16 v15 recipe at 648px | 4 | 37.80 | 19.09 | 26.23 | 19.90 | **15.45** | 17.94 | 21.97 | 16.73 | 0 | 1,286,626 |
| **v17 v15 recipe at 576px (seg-nano, retained)** | 5 | 38.01 | 19.06 | 26.57 | 19.83 | 15.37 | 18.45 | 21.35 | 17.13 | 0 | 1,286,626 |
| **v18 v15 recipe at 504px (seg-large, retained)** | 5 | **38.67** | **19.48** | **27.59** | **20.18** | 13.13 | **18.56** | **23.29** | **17.90** | 0 | 1,286,626 |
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
6. **Scaling the frozen base to `seg-large` at 504px helped:** generalized AP rose
   from `19.06` to `19.48` and APf from `21.35` to `23.29` at lower training time
   and allocated VRAM than `seg-nano` 576px, while `seg-nano` kept the stronger APr
   (`15.37` vs `13.13`).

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

- Our benchmark reports **box AP** on full LVIS v1 val (`max_dets=300`) for the
  retained `seg-nano` 576px and `seg-large` 504px checkpoints.
- The table below keeps only similar-size real-time open-vocabulary detectors with
  box-AP LVIS results: the YOLO-Worldv2 and YOLOE families. Larger or older
  non-real-time OV-LVIS papers mostly report mask AP on the 866/337 split and are
  excluded because they are neither size-matched nor metric-matched.
- YOLO-World/YOLOE train end-to-end on large external datasets at 640px;
  YOLOE entries are on LVIS **minival**, not val. These are protocol differences,
  not matched-protocol rankings.

### Similar-size real-time comparison — box AP

| Method | Backbone / model | Training data | Metric | Eval set | AP | APr | APc | APf | Source |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **Omni v18 seg-large 504px (ours)** | RF-DETR Seg-large, frozen, 504px | LVIS base only | **Box AP** | LVIS v1 val | **19.48** | 13.13 | **18.56** | **23.29** | this repo |
| **Omni v17 seg-nano 576px (ours)** | RF-DETR Seg-nano, frozen, 576px | LVIS base only | Box AP | LVIS v1 val | 19.06 | **15.37** | 18.45 | 21.35 | this repo |
| YOLO-Worldv2-S | YOLOv8-S, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 17.3 | 11.3 | 14.9 | 22.7 | YOLO-World repo |
| YOLO-Worldv2-M | YOLOv8-M, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 23.5 | 17.1 | 20.0 | 30.1 | YOLO-World repo |
| YOLO-Worldv2-L | YOLOv8-L, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 26.0 | 18.6 | 23.0 | 32.6 | YOLO-World repo |
| YOLO-Worldv2-L | YOLOv8-L, 640px | O365 + GoldG + CC3M-Lite | Box AP | LVIS val 1.0 | 26.6 | 20.3 | 23.2 | 33.2 | YOLO-World repo |
| YOLO-Worldv2-L (CLIP-Large) | YOLOv8-L, 640px | O365 + GoldG | Box AP | LVIS val 1.0 | 27.1 | 19.9 | 23.9 | 33.9 | YOLO-World repo |
| YOLOE-v8-S | YOLOE-v8-S, 12M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 27.9 | 22.3 | 27.8 | 29.0 | YOLOE repo |
| YOLOE-v8-M | YOLOE-v8-M, 27M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 32.6 | 26.9 | 31.9 | 34.4 | YOLOE repo |
| YOLOE-v8-L | YOLOE-v8-L, 45M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 35.9 | 33.2 | 34.8 | 37.3 | YOLOE repo |
| YOLOE-11-S | YOLOE-11-S, 10M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 27.5 | 21.4 | 26.8 | 29.3 | YOLOE repo |
| YOLOE-11-M | YOLOE-11-M, 21M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 33.0 | 26.9 | 32.5 | 34.5 | YOLOE repo |
| YOLOE-11-L | YOLOE-11-L, 26M, 640px | O365 + GoldG + GQA/Flickr | Box AP | LVIS minival | 35.2 | 29.1 | 35.0 | 36.5 | YOLOE repo |

Interpretation:

- On full LVIS val box AP, `seg-large` 504px (`19.48` AP) and `seg-nano` 576px
  (`19.06` AP) both beat YOLO-Worldv2-S (`17.3` AP / `11.3` APr) and sit below
  YOLO-Worldv2-M (`23.5` AP / `17.1` APr) and the larger YOLO-Worldv2-L variants.
  This is not a matched-protocol comparison: YOLO-World trains end-to-end with
  external Objects365 + GoldG data at 640px and a ~13M-parameter S model, while
  our RF-DETR base stays frozen (~35M parameters plus a 1.29M trainable prompt
  head) and trains only on LVIS base classes.
- YOLOE rows are LVIS minival box AP and must not be mixed with LVIS val rows
  without re-evaluation. Their higher reported AP reflects both the different
  validation split and much larger external training data.

## Recommended next steps

1. Keep both retained checkpoints: `v17 seg-nano 576px` for rare-class APr and
   `v18 seg-large 504px` for generalized/frequent AP. Use
   `notebooks/zero-shot-comparison.ipynb` for the live boxes, masks, latency,
   throughput, and VRAM comparison.
2. Run both retained configurations for the full 16-epoch recipe and 2–3 seeds to
   check whether the 504px `seg-large` gain over 576px `seg-nano` holds under a
   longer schedule.
3. Isolate the three v15 prompt-head additions with the `--no-*` flags at both
   576px `seg-nano` and 504px `seg-large`.
4. Evaluate ZSD segmentation-mask quality and mask calibration; masks are currently
   visualized from the frozen class-agnostic query heads but are not mask-AP
   benchmarked for novel classes.
5. Run proposal-recall@100 / oracle-box diagnostics and tiled-inference
   diagnostics to measure candidate-generation headroom.
6. If recall is the bottleneck, revisit ZSD-only extra queries/dense branch rather
   than decoder LoRA; do not rebuild the failed sidecar unchanged.
7. Before paper/release claims, add external local evaluations (YOLO-Worldv2-S/M,
   YOLOE-v8-S/M) through our exact LVIS evaluator and state protocol differences.

## Artifacts

**Retained on disk (selected models):**
- v17 `seg-nano` 576px: `runs/detection/lvis-v1-ovd-v17-res576-prompt-head`, eval
  `runs/eval/lvis-v1-ovd-v17-res576-prompt-head-zsd`
- v18 `seg-large` 504px: `runs/detection/lvis-v1-ovd-v18-seg-large-res504-prompt-head`,
  eval `runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-zsd`
- Comparison notebook: `notebooks/zero-shot-comparison.ipynb`

Other historical run directories were deleted; the paths below record the
historical runs documented in this file.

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

- YOLO-World v2: https://github.com/AILab-CVC/YOLO-World/blob/master/docs/yoloworld_v2_results.md
- YOLOE: https://github.com/THU-MIG/yoloe/blob/main/README.md
