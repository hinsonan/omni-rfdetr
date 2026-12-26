# LVIS / OV-LVIS model comparison

This note collects published OV-LVIS and modern LVIS zero-shot results found in
papers and official repositories, and places our current results beside them.

## Important metric caveat

Two conventions appear in the literature:

1. **Standard OV-LVIS** (ViLD, RegionCLIP, DetPro, OV-DETR, Detic, F-VLM, CoDet,
   RALF, CLIPSelf, etc.) uses the LVIS v1 866-base / 337-novel split and reports
   **mask AP** (`AP^m`, `AP_r^m`, `AP_c^m`, `AP_f^m`) on LVIS v1 val.
2. **LVIS zero-shot detection tables** such as YOLO-World and YOLOE report
   **box AP** (`AP`, `AP_r`, etc.) on LVIS val or minival. They also train the
   full detector on large external datasets, so their protocol is not our
   frozen-base/LVIS-base-only protocol.

Our current LVIS benchmark reports **box AP** (`lvis-federated-bbox`) on full
LVIS v1 val (19,809 images, `max_dets=300`) with 866 base / 337 novel classes.
Therefore:

- Our box AP is **not directly comparable** to the standard OV-LVIS mask AP
  tables.
- Our generalized box AP/APr can be compared in metric type to YOLO-World/YOLOE,
  but **not** in training protocol, resolution, backbone, or compute.
- Our **generalized APr** (rare/novel classes scored inside the full 1,203-class
  vocabulary) is the right number to place next to external `APr`/novel AP;
  our novel-only `benchmarks.novel` AP is easier and not comparable.

## Our results

`seg-nano`, seed 42, LVIS base-only training, box AP on LVIS v1 val:

| Model | Epochs | Base val mAP50 | Gen AP | Gen APr | Gen APc | Gen APf | Novel-only AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Omni v2 control (no adapter) | 5 | 31.41 | 15.26 | 11.98 | 13.01 | 19.22 | 12.31 |
| Omni v8 rank-64 residual post-layer | 5 | 31.34 | 15.54 | 13.22 | 13.15 | 19.23 | 13.26 |
| Omni v13 prompt-head only | 5 | 32.98 | **16.21** | **13.36** | 14.05 | 19.86 | 13.27 |
| Omni v14 LoRA only (old prompt head) | 5 | 31.02 | 15.25 | 12.40 | 13.06 | 18.94 | 12.99 |
| Omni v12 rank-16 LoRA + prompt head | 5 | 33.44 | 16.18 | 12.88 | **14.18** | **19.85** | **14.83** |
| Omni v2 reference | 16 | 33.78 | 16.33 | 13.05 | 14.73 | 19.56 | 15.56 |

## Standard OV-LVIS literature (mask AP)

Verified from paper tables / official project pages. `—` means the source did
not report the column in the table used.

| Method | Backbone | Extra training data | AP^m | AP_r^m / novel | AP_c^m | AP_f^m | Source |
|---|---|---|---:|---:|---:|---:|---|
| ViLD | RN50-FPN | CLIP | 22.5 | 16.1 | 20.0 | 28.3 | OV-DETR project table |
| ViLD-Ens | RN50-FPN | CLIP | 25.5 | 16.6 | 24.6 | 30.3 | CoDet Table 1 / F-VLM |
| RegionCLIP | RN50-C4 | Caption | 28.2 | 17.1 | 27.4 | 34.0 | CoDet Table 1 |
| DetPro | RN50-FPN | CLIP | 25.9 | 19.8 | 25.6 | 28.9 | CoDet Table 1 |
| OV-DETR | RN50-C4 | Caption | 26.6 | 17.4 | 25.0 | 32.5 | CoDet Table 1 / OV-DETR |
| PromptDet | RN50-FPN | Caption | 21.4 | 19.0 | 18.5 | 25.8 | CoDet Table 1 |
| Detic | RN50 | Caption | 30.9 | 19.5 | — | — | CoDet Table 1 |
| F-VLM | RN50-FPN | CLIP | 24.2 | 18.6 | — | — | F-VLM Table 1 |
| VLDet | RN50 | Caption | 30.1 | 21.7 | 29.8 | 34.3 | CoDet Table 1 |
| BARON | RN50-FPN | CLIP | 27.6 | 22.6 | 27.6 | 29.8 | CoDet Table 1 |
| OADP | RN50 | CLIP | 26.0 | 19.9 | 26.0 | 28.7 | RALF Table 2 |
| OADP + RALF | RN50 | CLIP + retrieval/LLM concepts | 26.6 | 21.9 | 26.2 | 29.1 | RALF Table 2 |
| CoDet | RN50 | Caption (CC3M) | 30.7 | 23.4 | 30.0 | 34.6 | CoDet Table 1 |
| F-VLM | RN50x64 | CLIP | 34.9 | 32.8 | — | — | F-VLM Table 1 |
| OWL-ViT | ViT-L/14 | Web image-text/grounding | 34.7 | 25.6 | — | — | CLIPSelf Table A7 |
| RO-ViT | ViT-L/16 | CLIP/contrastive | 34.0 | 32.1 | — | — | CLIPSelf Table A7 |
| CFM-ViT | ViT-L/16 | CLIP/contrastive | 36.6 | 33.9 | — | — | CLIPSelf Table A7 |
| F-ViT + CLIPSelf | ViT-L/14 | CLIP + patch self-distill | 35.1 | 34.9 | 34.6 | 35.6 | CLIPSelf Table A7 |
| CoDet | Swin-B | Caption (CC3M) | 39.2 | 29.4 | 39.5 | 43.0 | CoDet Table 1 |
| CoDet | EVA02-L | Caption (CC3M) | 44.7 | 37.0 | 46.3 | 46.3 | CoDet Table 1 |

Additional CORA numbers: CORA RN50x4 reaches `AP_r = 22.2`; CORA+ reaches
`AP_r = 28.1` with extra pseudo-box data (CORA paper; mask AP on OV-LVIS). The
source table used here did not list overall AP for CORA.

## Modern LVIS box-AP zero-shot detectors

YOLO-World v2 official repository, `docs/yoloworld_v2_results.md`, box AP on
LVIS **val 1.0** at 640px, zero-shot with text prompts:

| Model | Pretrain data | AP | APr | APc | APf |
|---|---|---:|---:|---:|---:|
| YOLO-Worldv2-S | O365 + GoldG | 17.3 | 11.3 | 14.9 | 22.7 |
| YOLO-Worldv2-M | O365 + GoldG | 23.5 | 17.1 | 20.0 | 30.1 |
| YOLO-Worldv2-L | O365 + GoldG | 26.0 | 18.6 | 23.0 | 32.6 |
| YOLO-Worldv2-L | O365 + GoldG + CC3M-Lite | 26.6 | 20.3 | 23.2 | 33.2 |
| YOLO-Worldv2-L (CLIP-Large) | O365 + GoldG | 27.1 | 19.9 | 23.9 | 33.9 |
| YOLO-Worldv2-X | O365 + GoldG + CC3M-Lite | 28.4 | 20.6 | 25.6 | 35.0 |
| YOLO-Worldv2-XL | O365 + GoldG + CC3M-Lite | 29.1 | 21.1 | 26.3 | 35.8 |

YOLOE official repository (`THU-MIG/yoloe` README), text-prompt **fixed AP on
LVIS minival** at 640px (box detection table; not LVIS val):

| Model | Params | Pretrain data | AP | APr | APc | APf |
|---|---:|---|---:|---:|---:|---:|
| YOLOE-v8-S | 12M | O365 + GoldG + GQA/Flickr | 27.9 | 22.3 | 27.8 | 29.0 |
| YOLOE-v8-M | 27M | O365 + GoldG + GQA/Flickr | 32.6 | 26.9 | 31.9 | 34.4 |
| YOLOE-v8-L | 45M | O365 + GoldG + GQA/Flickr | 35.9 | 33.2 | 34.8 | 37.3 |
| YOLOE-11-S | 10M | O365 + GoldG + GQA/Flickr | 27.5 | 21.4 | 26.8 | 29.3 |
| YOLOE-11-M | 21M | O365 + GoldG + GQA/Flickr | 33.0 | 26.9 | 32.5 | 34.5 |
| YOLOE-11-L | 26M | O365 + GoldG + GQA/Flickr | 35.2 | 29.1 | 35.0 | 36.5 |

## Interpretation

- Against the **standard OV-LVIS mask-AP literature**, our box-AP numbers cannot
  be placed in the same leaderboard row. Our 16.18 box AP is within the range of
  older RN50 OV-LVIS mask-AP systems on overall AP (roughly 22–31 mask AP), but
  box AP is typically more forgiving than mask AP, so we must either evaluate
  masks for our model or evaluate published detectors as boxes on our exact
  evaluator before claiming any head-to-head result.
- Against **box-AP LVIS zero-shot** references, our best equal-epoch result
  (v13 prompt-head only) has generalized AP `16.21` and generalized APr `13.36`;
  v12 (LoRA + prompt head) has generalized AP `16.18` / APr `12.88` and the best
  novel-only AP `14.83`. The generalized AP is close to YOLO-Worldv2-S `17.3`
  on LVIS val, and generalized APr is above YOLO-Worldv2-S APr `11.3`. This
  comparison must be qualified heavily: YOLO-World uses end-to-end training,
  external Objects365+GoldG data, 640px, and a much larger detector backbone.
  It is **not** a matched-protocol win.
- YOLOE's numbers are on LVIS minival, so they must not be mixed with LVIS val
  rows without re-evaluating them on the same split/evaluator.
- For a fair paper table, evaluate any locally runnable external models
  (e.g. YOLO-Worldv2-S/M and YOLOE-v8-S/M) on our exact LVIS v1 val evaluator
  and report split, resolution, pretraining data, backbone, and metric type.

## Sources

- F-VLM paper: https://arxiv.org/html/2209.15639v2 (Table 1)
- OV-DETR project page: https://mmlab-ntu.github.io/project/ovdetr (Table 1)
- CoDet paper: https://arxiv.org/html/2310.16667v1 (Table 1)
- RALF paper: https://arxiv.org/html/2404.05687v1 (Table 2)
- CLIPSelf paper: https://arxiv.org/html/2310.01403v2 (Table A7)
- CORA paper: https://arxiv.org/html/2303.13076v1 (abstract, Table 2)
- YOLO-World v2 results: https://github.com/AILab-CVC/YOLO-World/blob/master/docs/yoloworld_v2_results.md
- YOLOE official repo: https://github.com/THU-MIG/yoloe/blob/main/README.md
