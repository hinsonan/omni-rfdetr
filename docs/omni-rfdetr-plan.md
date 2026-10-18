# Omni-RFDETR (working title): Datasets and Training Guide

Updated 2026-10-18

## Overview

v1 adds dense depth, person keypoints and visual-prompt few-shot detection to frozen RF-DETR Seg Nano, Small, Medium and Large checkpoints, targeting an Apache 2.0 release after license verification. Seg checkpoints already predict bounding boxes, classes and instance masks, so no new mask head needs training. Keep all pretrained Seg weights and buffers unchanged, and verify box/mask output parity rather than assuming accuracy is preserved from frozen weights alone.

The baseline is the chosen **Seg checkpoint**, not the detection-only checkpoint of the same size. See [the concise architecture plan](model-architecture-plan.md) for the design and verification record: an official pretrained Seg Nano CUDA smoke check confirmed boxes, class logits and masks, and skipping its mask head left box predictions unchanged on the same synthetic input. COCO accuracy and T4 performance still need evaluation.

**Scope of v1**

- Detection and segmentation: reuse the released RF-DETR Seg checkpoint's box/class and mask heads, unchanged.
- Depth: a new dense head trained on pseudo-labels from an Apache-licensed teacher.
- Few-shot detection: class prototypes built from support-image examples, with an optional small adapter.
- Keypoints: train a new downstream ROI pose head on frozen spatial features and person queries (Stage 3). Upstream keypoints require specialized decoder processing, so its final prediction layer is not a drop-in pose head. Joint fine-tuning remains a separate optional variant (Stage 3b).

**Task control:** callers choose which paths run, for example depth only, detection plus masks, or everything at once. See Architecture and task routing.

**Before you start**

- One 16 GB GPU (a free Kaggle T4 works for Nano and Small), roughly 100 GB of free disk, and Python 3.10 or newer.
- Basic PyTorch experience. No custom CUDA is needed.
- Read the license rules next. They decide which teachers and data you may use.

Numbers marked "starting point" are defaults to try first, not tuned values. Adjust them against the acceptance check in each stage.

## License rules

The final weights can be Apache 2.0 only if nothing used to train them forbids it. The licenses below are from memory, so verify each one on its official page before use.

1. Base model: RF-DETR Seg Nano, Small, Medium or Large (verify Apache 2.0 for the chosen code and checkpoint). Do not use XL or 2XL, which carry a separate platform license.
2. Depth teacher: Depth Anything V2 Small only (Apache 2.0 as I recall). The Base, Large and Giant checkpoints are, as I recall, non-commercial, and labels from them put your weights in a gray area.
3. Backbone: DINOv2, which RF-DETR already uses. Do not swap in DINOv3, which has its own Meta license.
4. Text encoder (optional, Stage 3b): SigLIP, not MobileCLIP2, which has an Apple license.
5. Evaluation-only data (never train on it, never redistribute): NYUv2, KITTI, DA-2K, RF100-VL.
6. Record every item above in the provenance table at the end of this doc, with a link to the license text and the date you checked.

## Datasets

The frozen-core model trains new heads on COCO images, person-keypoint annotations and depth pseudo-labels. Existing masks need no retraining; COCO masks are used for regression evaluation and optional joint-tuning experiments. The prompt-adapter variant below may additionally use explicitly separated LVIS training episodes; evaluation classes/images must remain held out.

| Dataset | Role | License (verify) | Notes |
| --- | --- | --- | --- |
| COCO 2017 train | Depth pseudo-label images; mask and person-keypoint labels; few-shot base classes | Annotations CC BY 4.0; images carry Flickr terms | 118k images; use a 30k subset for depth |
| COCO 2017 val | Regression check: box and mask AP must match the base Seg model | Same as above | 5k images |
| LVIS v1 | Class-agnostic recall and rare-class few-shot evaluation | Annotations CC BY 4.0 | Annotation files only; images are COCO's |
| NYUv2 labeled test | Indoor depth evaluation | Check terms; evaluation only | 654 test images |
| KITTI Eigen split | Outdoor depth evaluation | Non-commercial; evaluation only | 697 test images |
| DA-2K | Relative depth on diverse scenes | Check terms; evaluation only | Sparse relative-depth pairs |
| RF100-VL | Few-shot evaluation with the official 10-shot splits | Per-dataset licenses; evaluation only | 100 datasets; start with a 20-dataset subset |

**Building the depth pseudo-label set**

1. Pick 30,000 random COCO train2017 images with a fixed seed. Exclude any image that appears in an evaluation set.
2. Run Depth Anything V2 Small on each image at its default input size.
3. Save each output as a 16-bit PNG at half the detector's input resolution. Write an index CSV with image id, teacher name, teacher commit and date.
4. Open 100 random outputs and check them by eye. Drop images where the output is flat or contains NaN values.

The teacher outputs relative depth, not metric depth. Training therefore uses an affine-invariant loss, and evaluation aligns each prediction to the ground truth with a per-image scale and shift before computing errors.

## Setup

Pin every version so others can rerun the work. `pyproject.toml` holds the package and its
extras, `environment.yml` and `environment-cpu.yml` hold the conda environments, and
`docs/model-architecture-plan.md` explains the model design. The `rf-detr/` checkout is reference only and is
gitignored; the code depends on the released `rfdetr` package.

conda for GPU work (recommended):

```bash
conda env create -f environment.yml
conda activate omni-rfdetr
# Environment/compatibility CLI is planned; only the barebones entry point exists now.
pip freeze > requirements.lock.txt   # full transitive pin for the run
```

venv for CPU or CI:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,export]"      # add [depth] for the teacher, [dev] for tooling
pip freeze > requirements.lock.txt
```

Suggested repository layout:

```text
omni-rfdetr/
  pyproject.toml     package metadata, dependencies and extras
  environment.yml    conda env, GPU training (T4 / cu132)
  environment-cpu.yml conda env, CPU and CI
  configs/           one YAML per stage and model size
  data/              index CSVs and split lists only, never raw images
  scripts/           thin entry points: make_depth_labels.py, train_depth.py,
                     train_fewshot.py, eval_coco.py, eval_depth.py, eval_fewshot.py,
                     export.py, bench.py
  src/omni/          package: frozen Seg adapter, new depth/pose heads, prompt scorer, CLI
  results/           JSON metrics per run
```

Rules for every run:

- Fix random seeds (Python, NumPy, PyTorch) and store them in the config.
- Log the git commit, library versions and GPU name beside each metrics file.
- Evaluate detection only with pycocotools. Ultralytics' built-in evaluator can inflate AP by up to about 2.7 points, per the RF100-VL authors.
- Train one model size first (Nano). Move to the next size only after the Nano stage passes its acceptance check.

## Architecture and task routing

The encoder runs once per image. Detection, masks, keypoints and prompts share one frozen projector/decoder pass. Depth reads the encoder's intermediate features, so a depth-only call skips both the detection projector and decoder. Reuse the Seg checkpoint's native configuration; do not substitute Detect settings.

| Task | Needs decoder | Extra module | Notes |
| --- | --- | --- | --- |
| Depth | No | New depth head | Reads intermediate encoder features only |
| Detection | Yes | Existing box and class heads | Seg checkpoint's box predictions |
| Segmentation | Yes | Existing pretrained mask head | Frozen; reads decoder queries and projected pixel features |
| Keypoints | Yes | New ROI pose head | Reads person queries, boxes and frozen projected features |
| Few-shot detection | Yes | Prototype scorer | Reads decoder queries; negligible added cost |

```text
Image
  -> Frozen Seg encoder (runs once)
       -> New depth head -> depth map; projector and decoder skipped for depth only
       -> Frozen Seg projector + decoder (one shared pass)
            -> Pretrained box + class heads -> boxes and classes
            -> Pretrained mask head -> instance masks (optional)
            -> New ROI pose head + projected features -> person keypoints (optional)
            -> Prototype scorer -> prompted detections (optional)
```

**Model structure**

Frozen modules, including the mask head, come from the released RF-DETR Seg checkpoint. Only depth, pose and an optional prompt adapter are trained.

```mermaid
flowchart TD
    IMG["Input image"] --> BB["DINOv2 backbone (frozen)"]
    BB --> PROJ["Projector (frozen)"]
    BB -->|"intermediate feature maps"| DEPTH["Depth head (trained, Stage 1)"]
    DEPTH --> DOUT["Relative inverse depth map"]

    PROJ --> DEC["Decoder, one shared pass (frozen)"]
    DEC --> Q["Query embeddings + boxes"]
    Q --> BOX["Box + class heads (frozen)"]
    BOX --> DETOUT["Boxes, COCO classes, scores"]

    Q --> GATE{"Score above score_thresh?"}
    GATE -->|"yes, after parity-checked routing"| MASK["Pretrained Seg mask head (frozen)"]
    PROJ -->|"per-pixel features"| MASK
    MASK --> MOUT["Instance masks"]
    GATE -->|"yes and class = person"| KPT["ROI pose head (trained, Stage 3)"]
    PROJ -->|"ROI spatial features"| KPT
    KPT --> KOUT["17 keypoints per person"]

    SUP["Support images + K boxes"] -.->|"offline, same frozen path"| PROTO["Class prototypes"]
    Q --> SCORE["Prototype scorer (adapter optional, Stage 2)"]
    PROTO --> SCORE
    SCORE --> FSOUT["Few-shot detections"]

    classDef frozen fill:#e8e8e8,stroke:#666
    classDef trained fill:#d4f0d4,stroke:#2a7a2a
    class BB,PROJ,DEC,BOX,MASK frozen
    class DEPTH,KPT,SCORE trained
```

**Inference flow**

The wrapper runs only the graphs the requested tasks need (see Export). Few-shot prototypes are built once, ahead of time, and reused.

```mermaid
sequenceDiagram
    participant C as Caller
    participant W as Wrapper
    participant B as Frozen Seg encoder
    participant D as Depth head
    participant X as Frozen projector + decoder + box/class heads
    participant H as Mask / keypoint heads
    participant P as Prototype scorer

    opt Few-shot setup (once per class set)
        C->>W: support images + boxes
        W->>B: encode support images
        W->>X: decode, match query to each support box
        X-->>W: query embeddings
        W-->>C: prototypes (mean of K embeddings)
    end

    C->>W: model(image, tasks, score_thresh, prototypes)
    W->>B: run once
    B-->>W: features
    opt "depth" in tasks
        W->>D: features
        D-->>W: depth map
    end
    alt any of det, seg, kpt, prompt in tasks
        W->>X: features (one decoder pass)
        X-->>W: queries, boxes, class scores
        opt "prompt" in tasks
            W->>P: all queries (before top-k) + prototypes
            P-->>W: few-shot scores
        end
        W->>W: independent COCO/prompt top-k and thresholds, retain query indices
        opt "seg" in tasks
            W->>H: frozen mask path (preserve all spatial blocks)
            H-->>W: masks
        end
        opt "kpt" in tasks
            W->>H: kept person queries + boxes + projected ROI features
            H-->>W: keypoints
        end
    else depth only
        Note over W,X: projector and decoder skipped
    end
    W-->>C: outputs for requested tasks only
```

Depth reads encoder features and stops. The other tasks share decoder outputs. First preserve the upstream mask computation; selected-query mask generation is a later parity-checked optimization. The pose head runs on selected person queries at inference, not on confidence-filtered queries during training.

**How callers control it**

This is a sketch of the interface to build, not an existing API.

```python
out = model(image, tasks={"depth"})                        # backbone + depth head only
out = model(image, tasks={"det", "seg"})                   # decoder, boxes, masks
out = model(image, tasks={"det", "kpt"}, score_thresh=0.4)
out = model(image, tasks={"prompt"}, prototypes=protos)
```

Rules:

- Tasks that need the decoder share one decoder pass. Asking for boxes, masks and keypoints together costs one decoder run plus the small heads.
- Skip the mask head entirely when masks are not requested. Initially retain its full upstream computation when requested; later compute selected-query masks only after verifying numerical parity. Keep every pretrained spatial block: passing only the final query layer to the ordinary head executes too few blocks.
- The ROI pose head runs only on selected person queries at inference. During training, use matched person queries regardless of confidence. Resolve person IDs through the checkpoint's class mapping.
- Keep decoder depth and mask-head configuration fixed to preserve the pretrained Seg baseline. Decoder pruning is a separate accuracy/latency experiment, not the default routed model.
- Upstream postprocessing rejects simultaneous masks and keypoints. Implement joint postprocessing while preserving original box/mask selection, query indices and coordinate transforms. Prompt selection must not alter COCO detections.
- In training, each batch item adds loss only to the heads whose labels it has (per-sample task masks).

**How separate should the paths be?**

| Option | What it is | Saved when a task is off | Cost |
| --- | --- | --- | --- |
| A. Shared decoder, task heads (v1) | One decoder, a small head per task | Decoder skipped for depth only; heads skipped one by one | Lowest: few new parameters, decoder stays frozen |
| B. Separate decoder per task | A decoder branch for each task | Whole branches skipped | Many new parameters, each branch trained, more memory |
| C. Task-conditioned decoder | One decoder with learned task tokens or adapters | Few FLOPs; saves parameters | Needs decoder training and risks regressing detection |

Build A, retaining the existing mask head. Try B or C only if Stage 3 shows frozen features limit pose quality, and report box and mask regression as well as cost.

**Automatic routing by input**

A learned router that picks paths from the image alone is not part of v1. Explicit flags are predictable, testable and exportable, and the score-threshold gating above already gives the input-dependent saving.

**Export**

Dynamic control flow inside one exported graph is often fragile on edge runtimes. Start with fixed native resolutions and optional component graphs (encoder, projector/decoder, depth head, mask head, ROI pose head), routed by a thin wrapper. Keep a fused Seg export as a reference and benchmark split-graph overhead. Depth must receive raw encoder maps without requiring the detection projector.

## Stage 0: Baseline checks

Run this before training anything. It confirms your setup and decides whether few-shot can work with a fully frozen detector.

1. Load `RFDETRSegNano` and evaluate both COCO box AP and mask AP with pycocotools. Compare against the published metrics for that exact Seg checkpoint and evaluation protocol, not Detect Nano's AP. Set the allowed deviation before running. Record detection-only latency with the mask head skipped as well as full Seg latency.
2. Inspect the model code and record the shapes of the backbone outputs, the projector outputs and the final decoder query embeddings. These are your attachment points for the new heads. The exact module names depend on the library version, so read the source rather than assuming.
3. Measure class-agnostic recall on LVIS: for each ground-truth box, check whether any of the top 100 predicted boxes overlaps it at IoU 0.5 or more, ignoring class labels. Report it separately for COCO classes and for LVIS classes outside COCO's 80.
4. Write down your pass threshold for step 3 before running. Also measure recall over all decoder boxes: low top-100 recall may reflect ranking rather than missing proposals. The transformer's class-ranked selection before decoding is a further bottleneck; a similarity adapter alone cannot recover absent boxes.
5. Verify the wrapper's raw logits, boxes and masks match the unmodified Seg checkpoint on identical preprocessed inputs. Record tolerances and confirm masks-off execution leaves box outputs unchanged.

## Stage 1: Depth head

Train a dense depth head on frozen features. Only the head's weights get gradients.

**Architecture (starting point)**

- Input: the Seg encoder's four same-resolution intermediate feature maps, reassembled into a pyramid by the head. Inspect the actual attention schedule and global-context coverage; do not change the pretrained backbone's attention configuration.
- Head: a DPT-style decoder with reassemble blocks and progressive fusion, followed by a small convolutional output stage. Predict at 1/4 of input resolution and upsample bilinearly.
- Output: relative inverse depth, one channel.

**Loss**

- Scale-and-shift-invariant loss, as in MiDaS, computed per image against the teacher's output.
- Plus a multi-scale gradient-matching term (weight 0.5 as a starting point) to keep edges sharp.

**Training settings (starting point)**

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 1e-4, cosine decay, 500-step warmup |
| Batch size | 16 (use gradient accumulation if memory is short) |
| Epochs | 20 over the 30k-image set |
| Precision | Mixed precision (bf16 if supported, otherwise fp16) |
| Resolution | Each model's native input size, from its config |
| Augmentation | Horizontal flip and random resized crop, applied identically to image and depth; no heavy color jitter |

**Acceptance checks**

1. Hash all base Seg parameters and buffers, including the mask head, before and after training. They must be identical. Keep the base in evaluation mode even while new heads train.
2. Re-run COCO box and mask evaluation. Both must match the Stage 0 baseline within the predefined numerical/evaluation tolerance.
3. Evaluate depth on NYUv2 and KITTI with per-image affine alignment, reporting AbsRel and δ1. Run Depth Anything V2 Small under the same protocol and report the gap. The gap is a result, whichever way it goes.

If depth is very blurry, first try tapping an earlier backbone layer and adding skip connections to the head, before unfreezing anything.

## Stage 2: Visual-prompt few-shot detection

The user supplies K example boxes per new class. The model detects that class in new images without retraining the detector.

**Method**

1. Run each support image through the frozen detector and take the final decoder embedding of the query whose box best matches each support box.
2. Reject or flag poorly localized support matches. Normalize each embedding, average the K examples per class, and renormalize the resulting prototype.
3. Score all final queries before prompt-specific top-k using cosine similarity and a fixed/calibrated temperature initially (learned only in the adapter variant). Keep the Seg model's boxes. A best-COCO-class score is not class-agnostic objectness: compare scoring with and without this gate, which may suppress novel objects. Keep COCO selection independent.

**Two variants (build in this order)**

- Training-free: use raw embeddings as above. This is the baseline and costs nothing to train.
- With adapter: train a small projection (a two-layer MLP, 256 to 256) and the temperature on episodes sampled from COCO and LVIS. Each episode picks N classes and K support examples per class. Hold out the novel classes entirely, and use LVIS classes outside COCO's 80 as novel. Loss: focal loss on the similarity scores. Starting point: AdamW, learning rate 1e-3, 5k episodes.

**If Stage 0 recall on non-COCO classes was low**

Similarity scoring cannot recover boxes that were never proposed. Diagnose ranking versus proposal coverage first. A prompt-aware proposal/refinement branch is a separate experiment; changing only the final decoder layer does not remove earlier class-based proposal selection. Any base unfreezing is a separate variant and must re-evaluate both box and mask AP.

**Evaluation**

- RF100-VL official 10-shot splits, with pycocotools, on the dataset subset you chose in Setup.
- LVIS rare-class AP with K = 1, 5 and 10 support examples.
- Compare against the same detector fine-tuned on the same K shots, so readers see the trade between zero training and best accuracy.
- Acceptance: results are reproducible from the config and seed alone; base COCO box/mask outputs remain unchanged whether the prompt path is on or off, because selection is independent.

## Stage 3: Pretrained mask routing and new keypoint head

Keep the pretrained Seg mask head unchanged; no mask-training stage is needed. Train only a new independent person-pose branch over frozen features and queries.

**Method**

1. Preserve the complete Seg checkpoint, including its existing mask-head spatial blocks. Make mask execution optional and verify any selected-query optimization against the original final masks.
2. Add a query-conditioned ROI pose head: ROIAlign frozen projected features using predicted person boxes, condition on their final query embeddings, then predict 17 heatmaps plus findability/visibility. Any ROI projection belongs to the new trainable branch, not the pretrained mask path.
3. Labels: COCO train2017 person keypoints. Retain full instance boxes/classes for assignment; COCO masks are needed for regression evaluation, not mask retraining.
4. Assignment: use box/class Hungarian matching against all annotated instances, then select matched persons. Do not use new pose predictions to change matching initially, and do not apply inference confidence thresholds during training.
5. Losses: supervised heatmap loss for labeled points plus findability/visibility BCE. Define heatmap targets and ROI-to-image transforms consistently; add coordinate/OKS losses only as measured experiments. Skip pose loss for samples missing pose annotations.
6. Settings (starting point): AdamW, learning rate 1e-4 on the new pose branch only, effective batch size 8 via accumulation if necessary, 12 epochs, mixed precision. Keep all base Seg modules in evaluation mode and use `no_grad()` for frozen feature extraction.

**Acceptance checks**

1. All base Seg parameters/buffers hash identically; COCO box AP and mask AP match Stage 0 within predefined tolerance.
2. Evaluate COCO person keypoint AP (OKS) with pycocotools. Compare with the available upstream keypoint preview, recording its different architecture, input size and compute; do not assume a matching sized pose checkpoint exists. Report the pose-quality gap.
3. Routing check: for the same image, running one task alone returns the same outputs as running all tasks together, within a tolerance you set in advance.
4. A mask regression is an integration bug to fix, not a reason to retrain masks. If pose quality misses the predefined target, consider the separately labeled joint fine-tune in Stage 3b.

## Stage 3b (optional): Joint tuning and text prompts

Do this only after Stages 1 and 2 are released and measured. Each item is its own experiment.

- Partial unfreezing: make the last two backbone blocks trainable at a learning rate of 1e-5 with detection, mask, depth and prompt supervision as available. Report box AP, mask AP, depth error and few-shot AP before and after. Stop if either base task regresses beyond its predefined limit.
- Full joint fine-tune: an optional pose-quality upgrade from Stage 3. Unfreeze the decoder and train task heads with per-sample task masks, retaining box and mask supervision to limit forgetting. This changes base Seg weights, so release it as a separate, clearly labeled variant and re-evaluate all tasks.
- Text zero-shot: precompute class-name embeddings with the SigLIP text encoder and train a linear projection from decoder embeddings into that space on COCO and LVIS. Expect lower rare-class accuracy than large open-vocabulary models; report that plainly.

## Stage 4: Export and edge benchmarks

This stage produces the numbers that justify one shared model over separate specialists.

1. Export each Seg size to ONNX using the fixed-resolution graph boundaries above, preserving all pretrained mask spatial blocks. Compare split graphs against a fused Seg export. Check ONNX/PyTorch outputs on 50 images using predefined tolerances.
2. Make an INT8 version with static post-training quantization, using 300 COCO train images that are not in any evaluation set. Try ONNX Runtime and OpenVINO (NNCF) separately.
3. Re-run COCO box/mask/keypoint AP, depth AbsRel and few-shot AP on the INT8 models. If a layer group causes a large drop, keep it in FP16 and note which one. Quantized results have separate tolerances from the unchanged FP32 baseline.
4. Benchmark on every device you have, for example an x86 laptop CPU, a Raspberry Pi 5 and a Jetson Orin Nano.

**Benchmark protocol**

- 20 warm-up runs, then at least 100 timed runs at batch size 1. Report median and 90th-percentile latency.
- Fix the thread count and power mode, and report both.
- Record peak memory and, if you can measure it, energy per frame.
- Compare identical inputs: the shared model with every path on, each single path alone (depth only, boxes only, boxes plus masks), RF-DETR Seg plus Depth Anything V2 Small as two models, and RF-DETR Seg alone. Include Detect as a separate box-only accuracy/latency reference, not the parity baseline.
- Report the runtime and version used for each number. Runtime choice can change latency several times over.

## Evaluation checklist and release

**Checklist before publishing**

- [ ] COCO val box AP and mask AP match the base Seg checkpoint within predefined tolerance for every size
- [ ] All base Seg parameters and buffers hash unchanged after depth, prompt-adapter and pose training
- [ ] Depth AbsRel and δ1 on NYUv2 and KITTI, with Depth Anything V2 Small under the same protocol
- [ ] Few-shot AP on RF100-VL (10-shot) and LVIS rare classes, with training-free and adapter variants separate
- [ ] FP32, FP16 and INT8 results for each metric
- [ ] Latency, memory and thread settings on each device
- [ ] Every number reproducible from a config file and a seed
- [ ] Pretrained Seg mask AP is preserved; COCO person keypoint AP and the gap to the upstream keypoint specialist are reported
- [ ] Each routed path alone matches the full run, and latency per path is measured

**Release contents**

- Weights per size (Nano, Small, Medium, Large) under Apache 2.0, plus ONNX and INT8 exports.
- Training and evaluation scripts, configs, pinned requirements and a Dockerfile.
- A model card with the provenance table below, intended use, and known limits (for example, weak outdoor depth if you trained only on COCO).
- Check Roboflow's trademark guidance before using "RF-DETR" in the name, or pick a distinct name.

**Provenance table (fill in before release)**

| Item | Used for | License | License link | Date checked |
| --- | --- | --- | --- | --- |
| RF-DETR Seg checkpoint (size) | Frozen box detector and mask head | | | |
| DINOv2 | Backbone (inherited) | | | |
| Depth Anything V2 Small | Depth pseudo-labels | | | |
| COCO 2017 | Training images, evaluation | | | |
| LVIS v1 | Few-shot episodes, evaluation | | | |
| NYUv2, KITTI, DA-2K, RF100-VL | Evaluation only | | | |
| SigLIP (if used) | Text encoder | | | |
