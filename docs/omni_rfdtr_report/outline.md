# Omni-RF-DETR: Parameter-Efficient Multi-Task Adaptation of Frozen RF-DETR for Zero-Shot Detection and Relative Depth

- **Artifact:** `Omni-RF-DETR` (`seg-nano`, `seg-large`)
- **Repository:** `https://github.com/hinsonan/omni-rfdetr`
- **Datasets:** `hinsonan/omni-rfdetr-depth-images`, `hinsonan/omni-lvis-v1-ovd-benchmark`
- **Status:** Outline only (no prose)

---

## Abstract

- Problem: deploying detection, segmentation, open-vocabulary prompting, and relative depth typically requires multiple heavy backbones
- Method: parameter-efficient, non-destructive multi-task adaptation on one frozen RF-DETR Seg backbone
- Key numbers: `6.82M` depth adapter, `1.29M` prompt head, bit-identical fixed-class outputs, `seg-large` within 1.3 to 1.9 δ1 of `DA3MONO-LARGE` at ~7.7x smaller FP32 weights, `seg-nano` joint `det+seg+depth` at `141.4 FPS` forward-only (`torch.compile bf16`, RTX 5090)
- Scope: relative inverse depth (not metric depth); single-seed runs unless marked `[TODO]`

---

## 1. Introduction

- 1.1 Motivation: multi-task perception without duplicating backbones or regressing base accuracy
- 1.2 Core idea: parameter-efficient, non-destructive multi-task adaptation
- 1.3 Summary of contributions
  - Frozen RF-DETR Seg base with bit-identical `det` / `seg` outputs
  - `6.82M`-param depth side-stream + DPT adapter distilled from `DA3MONO-LARGE`
  - `1.29M`-param prompt head for zero-shot (text-only) and few-shot (box-exemplar) detection and segmentation
  - Reproducible provenance, validation-only model selection, PyTorch + ONNX bundles, real-time streaming benchmark
- **Figure 1:** Hero multi-task overview (`det`, `seg`, `zero-shot`, `few-shot`, `depth` from one frozen base)
  - Source assets: composite task panels from `README.md` / `docs/images/` + `assets/indoor_demo_omni_nano.mp4` frame

---

## 2. Related Work

- 2.1 Real-time transformer detectors and segmenters (RF-DETR)
- 2.2 Parameter-efficient / non-destructive adaptation (LoRA, residual side-stream adapters, weight folding)
- 2.3 Open-vocabulary and prompted detection (YOLO-Worldv2, YOLOE, SigLIP2 text/visual prototypes)
- 2.4 Monocular relative depth distillation (Depth Anything V2 DPT, Depth Anything 3 teacher)

---

## 3. Method

### 3.1 Frozen Backbone & Non-Destructive Contract

- Base models: `RF-DETR Seg Nano` (100 queries; `312x312` native input for closed-set det/seg/depth, prompt branch resized internally to `576x576`), `RF-DETR Seg Large` (200 queries, `504x504` all tasks)
- Guarantee: zero base parameter updates; fixed-class `det` / `seg` tensors stay bit-identical when adapters are attached
- **Figure 2:** Side-by-side `seg-nano` and `seg-large` architecture graph
  - Source: `docs/omni-rfdetr-model-explorer-and-guide.html` (`#models-graph`)

| Component | `seg-nano` | `seg-large` | Trainable |
|---|---:|---:|:---:|
| RF-DETR Seg base (frozen) | 33.58M | 36.21M | No |
| Depth adapter (DPT + side-stream) | 6.82M | 6.82M | Yes |
| Prompt head (ZSD / FSOD) | 1.29M | 1.29M | Yes |
| Queries | 100 | 200 | n/a |
| Mask resolution | `78x78` closed-set (312 input); `144x144` prompt branch (576) | `126x126` | n/a |
| Combined ONNX (fp32, opset 17) | 258.2 MB | 263.6 MB | n/a |

### 3.2 Depth Adapter (`6.82M` params)

- Side-stream `EncoderAdapters`: 12 frozen DINOv2 blocks (`384-d`, FFN `1536`), LoRA rank `16`, residual adapter rank `64`, folded at eval/ONNX export
- `SceneAttention`: 1 block, 8 heads, `384-d`, 2D RoPE
- `CrossStageMixer`: 4 stages, hidden `32` (`29,120` params)
- `GlobalFiLM`: hidden `32` (`17,568` params)
- `RGBSidePyramid`: 4 neck levels, hidden `32` (`37,088` params)
- `RGBResidualRefiner`: hidden `192` (`13,842` params)
- `FeatureAdapter`: per-stage conv adapter, hidden `96`
- Decoder: transferred DA-V2 Small DPT head
- **Figure 3:** Depth adapter data flow and side-stream adapter folding diagram
  - Source: `docs/omni-rfdetr-model-explorer-and-guide.html` (`#depth-arch`)

### 3.3 Depth Distillation Objective

- Normalization: `_median_mad` with `max(MAD(d), 1e-2)`
- Terms (`src/omni/depth/training/configs/da-adapt-v3.yaml`):
  - Trimmed SSI L1 (`ssi_trim = 0.2`)
  - Local-patch SSI (`weight = 0.5`, ~8-tile grid, `spread_floor = 0.05`)
  - Multi-scale gradient matching (`weight = 2.0`, 4 scales, L1)
  - Sampled ordinal ranking (`weight = 0.5`, `4096` pairs, margin `0.05`, temp `0.3`, denom `τ * σ_z`)
  - Negative inverse-depth penalty (`weight = 1.0`)
  - Order/correlation hinge (`weight = 0.1`, corr `< 0.1` + variance ramp `< 1e-6`)
  - Native stride supervision (`weight = 0.25`, excludes ranking and order penalty)

### 3.4 Prompt Head for Zero-Shot & Few-Shot Detection (`1.29M` params)

- Zero-shot mode: SigLIP2 (`768-d`) class-name prototypes with learned per-class template weighting
- Few-shot / prompted mode: boxed support crops (`encode_support`, `space="siglip2"` for `768-d` adapter)
- Architecture: 4-level ROI + gated query fusion + cross-attention against prototypes
- Calibration: learned `logit_scale` / `logit_bias`
  - `seg-nano`: `scale = 3.2327`, `bias = -4.5687`
  - `seg-large`: `scale = 3.3451`, `bias = -4.5895`
- **Figure 4:** Prompt head flow and template-weight distribution
  - Source: `docs/omni-rfdetr-model-explorer-and-guide.html` (`#pipeline`, `#text`, `#eval`)

---

## 4. Datasets & Evaluation Protocol

### 4.1 Training Data & Validation-Only Selection

| Task | Dataset | Split | Held-out eval (never used for selection) |
|---|---|---|---|
| Depth | `omni-rfdetr-depth-images` (RGB only) | 205,455 train / 10,815 valid | NYUv2, KITTI, DIODE, DA-2K |
| ZSD | `omni-lvis-v1-ovd-benchmark` (OV-LVIS v1) | 97,353 train / 1,987 valid / 19,809 test | 866 base / 337 rare novel |
| FSOD | `[TODO]` COCO + Open Images protocol summary | `[TODO]` | `[TODO]` |

### 4.2 Pseudo-Label Teacher & Training Recipes

- Depth teacher: `DA3MONO-LARGE` (`bf16`, `da3-upper-bound-504`, sky threshold `0.3`, commit `3d835ec1`)
- Depth training: `da-adapt-v3.yaml`, 30 epochs, `batch 8 x accum 2`, `lr=2e-4`, `lr_preserve=4e-5`, `ema=0.9995`, selected by `val_abs_rel_macro` (`seg-nano` ep 27: `0.0966`; `seg-large` ep 23: `0.0923`)
- Prompt training: 20 epochs, `batch 64`, `patience 5`, `--use-synonyms`, `--federated-negatives 64`, `--max-logit-scale 3.55`, `--mixup-weight 0.5` (`seg-nano` ep 9; `seg-large` ep 15)

### 4.3 Integrity, Provenance & Leakage Controls

- Immutable schema-2 dataset manifests (`storage`, `counts`, `files` SHA-256 receipts)
- Exact `support.jsonl` / `query.jsonl` partition of `test.jsonl`
- Bundle hash verification via `load_model_bundle`

---

## 5. Experiments

### 5.1 Relative Depth Benchmarks

| Model | Input | NYUv2 (AbsRel / δ1) | KITTI (AbsRel / δ1) | DIODE (AbsRel / δ1) | DA-2K Pair Acc |
|---|---:|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 0.0753 / 93.38% | 0.1019 / 87.73% | 0.2429 / 78.75% | 90.57% |
| `seg-large` + depth adapter | 504 | 0.0718 / 93.80% | 0.0966 / 88.73% | 0.2365 / 79.15% | 92.84% |
| `DA3MONO-LARGE` teacher | 504 | 0.0592 / 95.17% | 0.0877 / 89.99% | 0.2244 / 81.05% | 95.89% |

- **Figure 5:** Qualitative depth visualizations and display-scale comparison
  - Source: `notebooks/depth-inference.ipynb` (linear, percentile, `log1p`, quantile-equalized `turbo`) + `assets/indoor_demo_omni_nano.mp4`

### 5.2 Model Size, Peak VRAM & Two-Model Baseline

| Model | Input | Total params | Depth adapter params | Weights (FP32) | Measured peak VRAM |
|---|---:|---:|---:|---:|---:|
| `seg-nano` + depth adapter | 312 | 40.40M | 6.82M | 161.9 MB | `[TODO]` |
| `seg-large` + depth adapter | 504 | 43.03M | 6.82M | 172.5 MB | `[TODO]` |
| `DA3MONO-LARGE` teacher | 504 | 334.17M | standalone | 1,336.7 MB | `[TODO]` |
| RF-DETR `seg-large` + `DA3MONO-LARGE` (separate) | 504 | `[TODO]` | n/a | `[TODO]` | `[TODO]` |

### 5.3 Throughput, Latency & Real-Time Video Streaming

#### Depth path (RTX 5090, PyTorch, dynamic batch)

| Model | Input | Precision | B=1 latency (ms) | B=1 (img/s) | B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| `seg-nano` | 312 | fp32 | 3.65 | 271.1 | 539.0 |
| `seg-nano` | 312 | bf16 | 4.26 | 230.7 | 822.8 |
| `seg-large` | 504 | fp32 | 6.64 | 151.0 | 197.4 |
| `seg-large` | 504 | bf16 | 4.72 | 209.4 | 310.6 |
| `DA3MONO-LARGE` | 504 | fp32 | 28.99 | 34.5 | 38.8 |
| `DA3MONO-LARGE` | 504 | bf16 | 9.06 | 110.4 | 119.4 |

#### Prompt path (`prompt_det`, RTX 5090, PyTorch)

| Model | Input | Precision | B=1 latency (ms) | B=1 (img/s) | B=16 (img/s) |
|---|---:|---|---:|---:|---:|
| `seg-nano` | 576 | fp32 | 9.81 | 100.8 | 191.5 |
| `seg-nano` | 576 | bf16 | 6.38 | 155.5 | 486.6 |
| `seg-large` | 504 | fp32 | 6.26 | 157.7 | 363.2 |
| `seg-large` | 504 | bf16 | 6.92 | 144.1 | 636.8 |


#### Joint video streaming (`seg-nano`, `576x576`, `det+seg+depth`, `assets/indoor_demo.mp4`, 537 frames, RTX 5090)

| Metric | Value |
|---|---:|
| Forward-only B=1 median (`torch.compile bf16`, no D2H copy) | 7.07 ms (141.4 FPS) |
| Mean inference latency (incl. D2H copy) | 10.07 ms (99.3 FPS) |
| Mean end-to-end latency (decode + prep + infer + render) | 18.67 ms (53.6 FPS) |
| Separate RF-DETR + `DA3MONO-LARGE` joint B=1 latency | `[TODO]` |

- **Figure 6:** Latency vs. accuracy Pareto plot (Omni `seg-nano`/`seg-large` vs. `DA3MONO-LARGE`) and multi-frame filmstrip from `assets/indoor_demo_omni_nano.mp4`

### 5.4 Zero-Shot & Few-Shot Detection

#### OV-LVIS v1 federated box AP (Omni, LVIS base only, frozen base)

| Model | Input | Epochs | Gen AP | APr | Novel AP |
|---|---:|---:|---:|---:|---:|
| `seg-nano` | 576 | 20 | 19.20 | 13.98 | 16.77 |
| `seg-large` | 504 | 20 | 20.70 | 15.85 | 19.30 |

#### External context (author-reported, not locally reproduced)

| Method | Training data | Eval split | AP | APr |
|---|---|---|---:|---:|
| Omni `seg-large` (ours) | LVIS base only, frozen RF-DETR | LVIS v1 val | 20.70 | 15.85 |
| YOLO-Worldv2 S / M / L | O365 + GoldG | LVIS v1 val | 17.3 / 23.5 / 26.0 | 11.3 / 17.1 / 18.6 |
| YOLOE-v8/11 S / M / L | O365 + GoldG + GQA/Flickr | LVIS minival | 27.5-35.9 | 21.4-33.2 |

- **Figure 7:** ZSD post-processing sensitivity (`threshold`, `nms_iou`, `top_k`)
  - Source: `notebooks/zero-shot-comparison.ipynb`
- `[TODO]` Local re-evaluation of YOLO-Worldv2 / YOLOE through identical LVIS evaluator
- `[TODO]` FSOD summary table (`omni eval detect --mode fsod`)

### 5.5 Non-Destructive Verification

| Check | `seg-nano` | `seg-large` |
|---|---|---|
| Base `det` / `seg` diff vs. unmodified RF-DETR | `[TODO]` max abs diff | `[TODO]` max abs diff |
| Adapter weight folding diff (`eval()` vs. unfolded) | `[TODO]` | `[TODO]` |

---

## 6. Ablation Studies

### 6.1 Depth Adapter Ablation `[TODO]`

| Configuration | NYUv2 AbsRel / δ1 | KITTI AbsRel / δ1 | DA-2K | Params |
|---|---:|---:|---:|---:|
| DPT decoder only | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + Encoder LoRA (`r=16`) | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + Residual adapters (`r=64`) | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + RoPE `SceneAttention` + `CrossStageMixer` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| + `RGBSidePyramid` + `RGBResidualRefiner` + `GlobalFiLM` (full) | 0.0718 / 93.80% | 0.0966 / 88.73% | 92.84% | 6.82M |

### 6.2 Prompt Head & ZSD Ablation

- Source: repo run history and evaluation summaries under `runs/`
- Key factors: resolution sweep, synonym mapping, federated negatives, mixup weight, logit-scale cap, rejected designs

### 6.3 Multi-Seed Variance `[TODO]`

| Task | Model | Seeds | Mean ± std |
|---|---|---:|---:|
| Depth | `seg-nano` / `seg-large` | `[TODO]` (3 seeds) | `[TODO]` |
| ZSD | `seg-nano` / `seg-large` | `[TODO]` (3 seeds) | `[TODO]` |

---

## 7. Limitations & Future Work

- Relative inverse depth only (not metric depth)
- Raw inverse-depth output magnitude quirk (`~1e16-1e18` observed on `bf16` indoor/outdoor frames; relative ordering unaffected) -> resolved at inference by per-image max normalization to `[0, 1]` (ordering preserved; no retraining).
- Single-seed headline runs -> `[TODO]` add variance table
- ZSD AP gap vs. large standalone detectors trained on O365 + GoldG + GQA/Flickr
- Scope exclusions: no metric depth claims, no pose/keypoints

---

## 8. Reproducibility & Release Checklist

- Exact training commands & configs: `README.md` (**Reproduce the released models**), `docs/training.md`, `src/omni/depth/training/configs/da-adapt-v3.yaml`
- Dataset schemas & verification: `docs/datasets.md`
- Interactive architecture/math guide: `docs/omni-rfdetr-model-explorer-and-guide.html`
- Release bundles: `runs/model-bundles/omni-rf-detr-nano`, `runs/model-bundles/omni-rf-detr-large`
- `[TODO]` Hugging Face model repo upload (`omni model upload` -> `hinsonan/omni-rf-detr-nano`, `hinsonan/omni-rf-detr-large`)

---

## Appendix

- A. Full provenance JSON fields & SHA-256 bundle layout
- B. ONNX export signatures (`omni_rfdetr.onnx`, opset 17, dynamic batch)
- C. Additional qualitative frames (indoor, outdoor, LVIS ZSD, few-shot)
- D. Negative/rejected ZSD experiments (historical notes; no longer included in the repository)
