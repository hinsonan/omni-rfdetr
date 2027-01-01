# Omni-RF-DETR Model Verification Plan

**Claim:** A frozen RF-DETR Seg backbone supports depth, pose and visual-prompt detection while preserving boxes/masks and reducing compute versus separate specialists.

## Required evaluations

| Task | Datasets | Metrics |
|---|---|---|
| Detection + segmentation | **COCO val2017** | Box AP and mask AP with `pycocotools` |
| Person pose | **COCO person keypoints**; optional **OCHuman** | End-to-end OKS AP/AR; occlusion robustness |
| Relative depth | **DA-2K, NYUv2, KITTI Eigen, DIODE** | DA-2K pairwise accuracy; aligned AbsRel and δ1 |
| Depth Anything comparison | Add **MPI Sintel and ETH3D** | Same zero-shot protocol as Depth Anything V2 |
| Visual-prompt detection | **Full RF100-VL**, official splits | Macro AP over 100 datasets and per-domain AP |
| Novel-class analysis | **LVIS v1 validation** | Rare/common/frequent AP and class-agnostic proposal recall |
| Efficiency | Fixed mixed evaluation subset | T4 latency, p90 latency and peak memory |

A 20-dataset RF100-VL subset is for development only; broad generalization claims require all 100.

## Baselines

- **Boxes/masks:** exact official `RFDETRSegNano`; Detect Nano only as a separate reference.
- **Depth:** Depth Anything V2 Small, RF-DETR Seg + Depth Anything, random versus pretrained DPT initialization; DA3MONO-LARGE as an optional quality reference.
- **Pose:** RF-DETR Keypoint Preview and one comparable lightweight pose model.
- **Prompts:** raw prototypes, learned adapter, same-detector K-shot fine-tuning and a visual-prompt specialist when reproducible.

## Protocol

1. Freeze dataset versions, splits, checkpoints, dependencies and evaluation settings before final training.
2. Never tune on final test sets or train on benchmark splits used for zero-shot claims.
3. Hash base parameters/buffers before and after training; verify raw and final box/mask parity.
4. Compare every task alone against all tasks enabled; outputs must remain unchanged.
5. Evaluate pose end-to-end—ground-truth boxes are diagnostics only.
6. Use identical valid masks, crops and disparity-space alignment for every depth model.
7. Measure proposal recall before and after decoder selection to identify missing-object failures.
8. Use repeated few-shot support episodes and report mean/std or confidence intervals.
9. COCO’s 60/20 split is not novel-class evidence for COCO-pretrained RF-DETR; use LVIS/RF100-VL instead.

## Core ablations

- **Depth:** initialization, raw versus projected features, gradient loss and supervision source.
- **Pose:** ROI-only versus query-conditioned ROI features.
- **Prompts:** raw prototypes versus adapter; class gating versus no gating.
- **Shared model:** single-task versus joint execution; any unfrozen variant requires full box/mask regression checks.

## Efficiency

On a **16 GB T4**, batch size 1:

- Run 20 warm-ups and at least 100 timed runs.
- Report median/p90 latency, peak memory and parameter counts.
- Compare each task, all tasks and the equivalent collection of separate specialists.
- Use the same runtime and precision for every comparison.
- Report prompt-support construction separately from per-image inference.

## Publication gates

- Box/mask outputs remain within declared tolerance.
- Joint routing preserves every task’s outputs.
- Depth, pose and few-shot claims use their complete required benchmarks.
- Every model size claimed in the paper receives core-suite evaluation.
- Proposal-recall and accuracy limitations are disclosed.
- Efficiency and accuracy are reported together without implying dominance when quality substantially regresses.
