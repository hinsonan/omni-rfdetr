# Model architecture plan

## Goal

Start from a pretrained **RF-DETR Seg checkpoint**, which already predicts bounding boxes,
class scores and instance masks. Add depth, person keypoints and visual-prompt detection while
keeping the pretrained box and mask paths frozen.

Use `RFDETRSegNano` first, then train separate new-head weights for Seg Large. The release ships only the Nano and Large variants.
Our accuracy baseline is the **Seg checkpoint**, not the detection-only checkpoint of the same
size. Seg and Detect share the model family, but differ in configuration and trained weights.

## Verified before choosing Seg

- The source returns `pred_logits` and `pred_boxes`, plus `pred_masks` when the mask head is
  enabled (`rf-detr/src/rfdetr/models/lwdetr.py:567–572`). The mask postprocessor also returns
  boxes, scores and labels; a separate Detect model is not needed.
- A CUDA smoke check used the official pretrained Seg Nano checkpoint in the `omni-rfdetr`
  conda environment (RF-DETR 1.11.2, PyTorch 2.14.1+cu132, RTX 5090).
- On one synthetic FP32 input `[1,3,312,312]`, outputs were boxes `[1,100,4]`, logits
  `[1,100,91]` and mask logits `[1,100,78,78]`, all finite. Postprocessing returned boxes,
  scores, labels and full-resolution masks.
- Skipping only the mask head gave identical boxes and class logits (maximum absolute
  difference `0.0`). This verifies routing feasibility, **not COCO accuracy or T4 performance**.

## Architecture

```text
Image -> Frozen DINOv2 encoder
           |
           +-> Depth head --------------------------> relative inverse depth
           |
           +-> Frozen detection projector + transformer
                 |
                 +-> Pretrained box/class heads ----> boxes + classes (frozen)
                 +-> Pretrained mask head ----------> instance masks (frozen)
                 +-> Final queries + prototypes ----> prompted detections
                 +-> Person queries + boxes + projected features
                           -> New ROI pose head ----> 17 person keypoints
```

Run only requested branches. Depth-only execution skips the detection projector and
transformer. Detection-only calls skip the mask head. Pose reads frozen projected features
through its own trainable ROI branch; it does not modify or require the mask head.

## Why the changes are needed—and what is trained

| Component | Proposed change and reason | What is trained |
| --- | --- | --- |
| Detection core | Reuse the Seg encoder, projector, transformer and box/class heads. Seg already does bounding-box detection. | Nothing; all base parameters remain frozen. |
| Depth | Add a lightweight DPT-style head over the encoder's four intermediate feature maps. RF-DETR does not predict depth. | New depth head, using relative-depth pseudo-labels. |
| Segmentation | Keep the existing pretrained mask head and its input features. No replacement pixel neck or mask-training stage is needed. | Nothing in v1; verify the original mask outputs are preserved. |
| Keypoints | Add a query-conditioned ROI pose head. Upstream keypoints require specialized decoder layers and an extra projector, not just a detachable final head. Copying that architecture would change the base paths. | New pose branch, including any ROI feature projection, using COCO person keypoints. |
| Visual prompts | Compare final query embeddings with class prototypes built from support boxes. | Nothing for the initial cosine-similarity baseline; optionally train a small projection adapter and temperature later. |

### What starts from scratch?

- **Boxes and masks:** already pretrained together; keep the complete Seg checkpoint, not just
  a mask head transplanted onto a Detect checkpoint. No retraining is planned for either.
- **Depth and pose:** new heads start with newly initialized weights on frozen Seg features. The
  upstream final keypoint layer alone cannot transfer its full pose capability.
- **Prompts:** prototypes need no gradient training initially; a learned adapter is optional.

## Head designs

- **Depth:** project four same-resolution encoder feature maps to a starting width of 128,
  reassemble/fuse them, and predict inverse depth at input stride 4. Use scale-and-shift-invariant
  depth loss plus gradient matching. The experimental loop is `omni.depth` (`da-adapt`);
  see [the training guide](../src/omni/depth/training/README.md).
- **Masks:** retain the upstream spatial blocks and query projection with all pretrained
  weights. First reproduce the full upstream computation. Only then optimize selected-query
  mask generation, preserving every spatial block and verifying final-mask parity; passing
  just the final query layer to the ordinary head would otherwise execute too few blocks.
- **Pose:** ROIAlign frozen projected features using person boxes, condition on their query embeddings,
  and predict 17 heatmaps plus visibility/findability. Map ROI coordinates back to the image.
- **Prompts:** normalize support embeddings, average and renormalize per class, then score all
  final queries before prompt-specific top-k selection. Measure novel-object proposal recall:
  similarity scoring cannot recover boxes that the frozen detector never proposes.

## Integration and training rules

- Keep RF-DETR internals behind one small adapter exposing encoder features and decoder queries;
  do not fork the detector or depend on persistent forward hooks.
- Keep the frozen detector in evaluation mode even while new heads train. Use `no_grad()` for
  frozen feature extraction during training and optimize only new parameters.
- Reuse box/class Hungarian matching against the full annotated instance set, then train pose
  on matched persons. Confidence-threshold gating is for inference, not training.
- Skip a new task's loss when its annotations are missing. Do not update the pretrained mask
  path while training pose or depth. Keep all base parameters and buffers unchanged.
- Preserve preprocessing, class mappings, box decoding and detection selection. Frozen weights
  alone do not guarantee identical predictions; verify numerical parity.
- Implement joint postprocessing: upstream rejects masks and keypoints together. Retain query
  indices, compute heads once per unique selected query, and keep COCO and prompt selection
  independent so enabling prompts cannot alter ordinary detections.
- Save new-head weights with the exact base-checkpoint identity, configuration and checksum.

## Build order

1. **Frozen Seg integration:** expose features/queries and verify logits, boxes and masks match
   upstream. Record both COCO box AP and mask AP for the chosen Seg checkpoint.
2. **Depth:** train the head and confirm depth-only calls skip the detection path.
3. **Prompt baseline:** build prototypes and measure support matching and novel-class recall.
4. **Mask routing:** keep pretrained masks, skip them when not requested, and verify any
   selected-query optimization against the unmodified Seg output. No mask training.
5. **Pose:** train only the new ROI pose branch; evaluate COCO keypoint AP and recheck box/mask AP.
6. **Routing/export:** verify single-task versus combined outputs, measure T4 memory/latency,
   then export fixed-native-resolution graphs.

Any experiment that unfreezes base Seg weights is a separate variant and must report box and
mask regression. Preserve the Seg baseline within measured tolerance; do not claim its box AP
or detection-only latency equals the corresponding Detect checkpoint. Pose quality remains an
experiment to compare against the upstream keypoint specialist.

## Source references

Reviewed against the local checkout and installed RF-DETR `1.11.2`. Seg Nano output shapes and
box-only routing were smoke-checked as above; wrapper parity, dataset metrics, other sizes and
T4 performance remain acceptance checks.

- Overall research stages: [omni-rfdetr-plan.md](omni-rfdetr-plan.md).
- Detector orchestration: `rf-detr/src/rfdetr/models/lwdetr.py`.
- Encoder/projector split: `rf-detr/src/rfdetr/models/backbone/backbone.py`.
- Integrated pose decoding: `rf-detr/src/rfdetr/models/transformer.py`.
- Existing mask design: `rf-detr/src/rfdetr/models/heads/segmentation.py`.
- Joint-output limitation: `rf-detr/src/rfdetr/models/postprocess.py`.
