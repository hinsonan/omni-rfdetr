# Omni-RF-DETR: arXiv paper outline and release plan

This document records the assessment of the current Omni-RF-DETR results and a
practical plan for a non-peer-reviewed arXiv technical report and public code /
adapter release. It is a planning document, not an experimental record; the
experiment details live in [`zero-shot-ablation.md`](zero-shot-ablation.md) and
the depth READMEs under `src/omni/depth/`.

## Bottom line

Omni-RF-DETR is close to a publishable arXiv technical report and a useful
open-source release. The central thesis is already demonstrated end to end:
keep an RF-DETR Seg checkpoint 100% frozen so closed-set detection and
instance segmentation stay bit-identical, then attach small, modular adapters
for relative depth and open-vocabulary detection.

The report should not claim full-backbone open-vocabulary SOTA. Its strongest
contribution is a **frozen-base multi-task adapter system** with:

1. **Zero-regression closed-set parity** for detection and segmentation.
2. **Strong low-cost depth distillation** from a much larger depth teacher.
3. **Fast, single-GPU, low-parameter open-vocabulary detection** trained only
   on LVIS base classes, plus honest ablations and negative results showing the
   frozen-proposal ceiling.
4. **A transparent, reproducible comparison** against same-size real-time
   open-vocabulary models with protocol differences disclosed.

## Current results snapshot

### Model sizes and added trainable parameters

| Variant | Frozen RF-DETR Seg base | Depth adapter | ZSD prompt adapter | Total added trainable params |
|---|---:|---:|---:|---:|
| `seg-nano` | 33.58M | 6.82M (incl. 2.51M depth-only encoder side-stream) | 1.29M | 8.11M (~24% of base) |
| `seg-large` | 35.87M | 6.82M (incl. 2.51M depth-only encoder side-stream) | 1.29M | 8.11M (~23% of base) |

Notable property: for `seg-large`, closed-set det/seg, depth, and ZSD all run
at the native **504px** resolution. For `seg-nano`, ZSD is evaluated at 576px
while the native closed-set/depth path is 312px. The 504px `seg-large` system
is the cleanest "one forward pass, all tasks" configuration.

### Depth results vs DA3MONO-LARGE teacher

All depth numbers are from held-out benchmarks; checkpoints were selected only
on the training-data validation split. Coverage is shown where the comparison
used paired images.

| Model | NYUv2 AbsRel ↓ / δ1 ↑ | KITTI AbsRel ↓ / δ1 ↑ | DIODE AbsRel ↓ / δ1 ↑ | DA-2K Pair Acc ↑ |
|---|---:|---:|---:|---:|
| `DA3MONO-LARGE` teacher | 0.0592 / 95.17% | 0.0877 / 89.99% | 0.2241 / 81.03% | 95.89% |
| Omni `seg-nano` + 6.82M depth | 0.0741 / 93.67% | 0.1019 / 87.74% | 0.2422 / 78.89% | 90.57% |
| Omni `seg-large` + 6.82M depth | 0.0745 / 93.53% | 0.1018 / 87.88% | 0.2376 / 78.90% | 92.99% |

Paired coverage used for comparison:

- DA-2K: 1,033 / 1,033 images.
- KITTI: 652 / 652 images.
- NYUv2: 652 / 654 images.
- DIODE: 760–761 / 771 images (`seg-large` / `seg-nano` paired evaluations).

Key takeaway: a 6.82M adapter on a frozen ~34–36M detector backbone comes
within roughly 1.5–2.2 δ1 points of a much larger depth teacher on NYUv2,
KITTI, and DIODE, and within about 2.9–5.3 points of paired relative-depth
accuracy on DA-2K, while preserving the detector and segmentation outputs.

### Zero-shot detection results vs similar-size real-time models

Retained checkpoints, selected on training-split base validation only:

| Variant | Input resolution | General. AP | AP50 | AP75 | APr | APc | APf | Novel AP | Base-val mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `seg-nano` v17 | 576 | 19.06 | 26.57 | 19.83 | 15.37 | 18.45 | 21.35 | 17.13 | 38.01 |
| `seg-large` v18 | 504 | 19.48 | 27.59 | 20.18 | 13.13 | 18.56 | 23.29 | 17.90 | 38.67 |

Training cost: `seg-nano` 576px ~43 min / 5.84 GB peak allocated VRAM;
`seg-large` 504px ~36 min / 4.65 GB peak allocated VRAM. The comparison
notebook reports single-image GPU latency around 9–10 ms median and ~60–71
img/s mean throughput, with desktop/shared-GPU variance caveats.

External comparison scope in the ablation doc is intentionally limited to
similar-size real-time box-AP models (YOLO-Worldv2 and YOLOE families):

- On full LVIS v1 val box AP, Omni `seg-large` (19.48) and `seg-nano` (19.06)
  beat YOLO-Worldv2-S (17.3 AP; 11.3 APr vs Omni `seg-nano` 15.37 APr).
- They sit below YOLO-Worldv2-M (23.5 AP) and larger YOLO-Worldv2-L variants.
- YOLOE rows are on LVIS minival rather than LVIS val and are not directly
  comparable without re-evaluation.

Protocol differences to disclose clearly:

- YOLO-World/YOLOE train the **full detector end to end** on large external
  datasets (`Objects365 + GoldG + GQA/Flickr`, etc.) at 640px.
- Omni-RF-DETR freezes the entire RF-DETR Seg base, trains only the 1.29M
  prompt head, trains only on **LVIS base classes**, and finishes in under
  45 minutes on a single 16 GB GPU.
- YOLOE benchmark numbers are on LVIS minival, not val.
- ZSD masks are produced by the frozen COCO segmentation head; novel-class
  mask quality is not trained or benchmarked yet. Box-only `detect_open_vocab`
  remains the official latency/VRAM path.

## Contributions for the paper

1. **Frozen-base multi-task architecture with zero-regression closed-set
   outputs.** Modular adapters share one frozen RF-DETR Seg base while closed
   set boxes, labels, and instance masks remain bit-identical to the base
   model. New tasks do not require retraining or replacing the detector.

2. **Parameter-efficient depth distillation from a large teacher.** A 6.82M
   trainable adaptation stack (transferred DPT decoder, depth-only encoder
   side-stream adapters, RGB refiner/pyramid, scene attention, cross-stage
   mixing, FiLM) distills a large DA3 teacher onto frozen detector encoder
   features, approaching teacher accuracy on four held-out benchmarks.

3. **Fast frozen-base open-vocabulary detection and a negative-results study.**
   A 1.29M prompt head trained only on LVIS base classes reaches usable LVIS
   box AP in under 45 minutes on one GPU. Ablations cover decoder adapter rank
   sweeps, LoRA placement, prompt-head components, resolution sweeps, rejected
   proposal sidecars, and ZSD mask transfer; they clarify where frozen proposals
   bottleneck novel-class recall.

4. **Practical open-source release.** Code, CLI, reproducible dataset
   preparation/labeling/evaluation protocols, notebooks, and adapter weights
   with provenance/fingerprints, so others can attach better depth teachers or
   larger grounding-data prompt heads and measure improvements against a common
   protocol.

## Suggested paper structure (6–8 pages)

### Working title

**Omni-RF-DETR: Frozen-Base Multi-Task Adapters for Real-Time Detection,
Segmentation, Relative Depth, and Open-Vocabulary Detection**

### Abstract sketch

State the architecture (one frozen RF-DETR Seg base, small task adapters), the
zero-regression property, and the main numbers: 6.82M depth adapter on frozen
base reaches close to a much larger DA3 teacher on NYUv2/KITTI/DIODE/DA-2K;
1.29M ZSD prompt head trains in ~36–43 min on one GPU and reaches 19.06–19.48
LVIS box AP, beating YOLO-Worldv2-S while keeping closed-set parity. Disclose
that the system is not a full open-vocabulary SOTA claim and that external
protocols differ.

### Section outline

1. **Introduction**
   - Motivation: strong closed-set detectors/segmenters are deployed, but users
     need depth and open-vocabulary additions without replacing or retraining
     the base model.
   - Gap: separate specialist models multiply memory/latency and lose
     closed-set parity; full end-to-end open-vocabulary training is expensive
     and replaces closed-set behavior.
   - Contributions list (the four above).

2. **Related work**
   - RF-DETR / DETR-based real-time detection and segmentation.
   - Parameter-efficient adaptation and frozen-base multi-task systems.
   - Monocular relative depth and distillation from depth foundation models.
   - Open-vocabulary detection: YOLO-World/YOLOE, LVIS OVD protocols.

3. **Method**
   - Frozen-base invariant and base fingerprint checks.
   - Task routing: single frozen encoder pass; closed-set det/seg unchanged.
   - Depth adapter: transferred DPT decoder, optional encoder side-stream
     adapters, RGB refiner/pyramid, scene attention/cross-stage/FiLM.
   - ZSD prompt head: text bank and templates, encoder pooling/fusion,
     residual text adapter, template weighting, calibration, class-aware NMS.
   - Checkpoint selection protocol on training-split validation only.

4. **Experiments and results**
   - Closed-set parity / bit-identical verification.
   - Depth setup, data/pseudo-label corpus, held-out benchmarks, teacher gap.
   - ZSD setup, LVIS base-only training, retained model comparison, training
     cost and ablation summary.
   - System-level comparison: one Omni instance (det+seg+depth+ZSD) vs separate
     standalone models on parameters, peak VRAM, and latency.
   - Protocol caveats and metric definitions.

5. **Ablations and negative results**
   - ZSD components, resolution tradeoff, decoder Adapter/LoRA failures,
     proposal sidecar rejection.
   - Depth head components and side-stream adapter contributions.
   - What did not work and why (frozen proposal recall ceiling, ZSD mask
     calibration/training gap).

6. **Limitations**
   - No full OVD SOTA; frozen proposals limit novel recall.
   - ZSD masks are transferred from frozen COCO segmentation head, not trained
     or evaluated for novel mask quality.
   - Depth is relative inverse depth, not metric; teacher license/provenance
     notes.
   - Limited seeds / 5-epoch main schedule; latency benchmark caveats on shared
     desktop GPU; YOLOE minival mismatch.

7. **Release and reproducibility**
   - Code layout, CLI commands, notebook contracts, checkpoint fingerprints.
   - Dataset preparation and evaluation protocol; how to plug in new teachers
     or grounding corpora.

8. **Conclusion and future work**
   - Better novel proposals without breaking closed-set parity, larger
     grounding corpus training, multi-seed/full-schedule validation, ZSD mask
     calibration, and additional task adapters.

## Before publishing: must-have engineering checklist

1. **One-call multi-task loading API.**
   `OmniRFDETR.from_pretrained(...)` currently does not load trained depth or
   prompt checkpoints directly, and `OmniRFDETR.predict()` uses raw cosine
   thresholds for prompts rather than the checkpoint's learned sigmoid
   calibration (`logit_scale`, `logit_bias`). Add an ergonomic loader, e.g.:

   ```python
   model = OmniRFDETR.from_pretrained(
       "seg-large",
       depth_checkpoint="...",
       prompt_checkpoint="...",
   )
   out = model.predict(
       image,
       tasks={"det", "seg", "depth", "prompt_det", "prompt_seg"},
       support=support,
   )
   ```

   Ensure prompt predictions match the evaluator's calibrated decode.

2. **Update public docs and notebook hygiene.**
   - Replace stale `README.md` warnings ("Depth quality is unvalidated", "Not
     pretrained zero-shot detection", "loader does not yet read multitask head
     bundles") with current guidance and caveats.
   - Strip committed outputs from `notebooks/detection-segmentation-depth.ipynb` so
     `python -m pytest tests/test_notebooks.py -q` passes cleanly.
   - Publish retained adapter checkpoints (`seg-nano` and `seg-large`, depth and
     ZSD) with SHA256 hashes and base fingerprints.

3. **License and provenance check.**
   Verify and document exact terms for RF-DETR Seg checkpoints (base), DA3
   teacher labels, Depth Anything V2 Small decoder weights, SigLIP 2 text tower,
   and datasets used (COCO, Open Images, LVIS, evaluation-only benchmarks).
   If any teacher/data restriction applies, split code vs weight licenses rather
   than overclaiming one blanket license.

4. **Write a depth ablation record.**
   Mirror `zero-shot-ablation.md`: document the pseudo-label corpus size and
   sources, the progression from plain DPT to the full depth head +
   encoder side-stream, paired coverage counts, and any rejected variants.

5. **Add the system-level comparison table/figure.**
   On one fixed GPU, report total parameters, peak VRAM, and median/p90
   latency for closed-set only, depth only, prompt only, all-tasks Omni, and
   separate specialist models. This is the clearest practical motivation for the
   system.

## Nice-to-have experiments (not blocking arXiv v1)

- Run the 16-epoch ZSD schedule on both retained sizes (~2–2.5 hours total) and
  optionally 2–3 seeds to report variance.
- Evaluate novel-class ZSD mask quality/calibration with a clearly labeled
  protocol, or keep it explicitly as future work.
- Re-evaluate at least one YOLO-World/YOLOE variant through the exact LVIS
  evaluator and hardware setup to reduce protocol ambiguity.
- Add a small "attach a new adapter in N minutes" tutorial showing the drop-in
  workflow for external users.

## Release checklist

- [ ] Multi-task loader API and calibrated prediction path verified.
- [ ] README and depth/ZSD docs updated; stale warnings removed.
- [ ] All notebook contract tests pass with no committed outputs.
- [ ] Adapter checkpoints uploaded with hashes, fingerprints, licenses.
- [ ] Depth ablation document written.
- [ ] System-level resource comparison added.
- [ ] Paper draft written from this outline with all protocol caveats intact.
- [ ] Tagged release / reproducibility manifest and citation file prepared.
