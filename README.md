# omni-rfdetr

Frozen RF-DETR Seg foundation for multitask use.

- **Stable:** boxes and instance masks.
- **Experimental:** relative depth head, visual/text prompt branches.
- **Not implemented:** pose.

## Install

```bash
conda activate omni-rfdetr
python -m pip install -e .
```

## Detection and segmentation

```python
from PIL import Image
from omni import OmniRFDETR

model = OmniRFDETR.from_pretrained("seg-nano")  # Auto device; downloads/caches weights.
prediction = model.predict(Image.open("image.jpg"), tasks={"det", "seg"}, threshold=0.4)
boxes_only = model.predict("image.jpg", tasks={"det"})  # Skips the mask head.
```

- Output: CPU tensors `boxes` (pixel xyxy), `scores`, `labels` (checkpoint class IDs), optional bool `masks` (N,H,W).
- Variants: `seg-nano`, `seg-small`, `seg-medium`, `seg-large`, `seg-xlarge`, `seg-2xlarge`.
- Options: `device="cpu"|"cuda"`, `weights=` for a local Seg checkpoint.
- Base parameters stay frozen. Use `omni.load_omni_model(...)` to attach trained depth and/or prompt head checkpoints to one base.
- Demo: [notebooks/inference.ipynb](notebooks/inference.ipynb).

## Experimental depth

```python
model = OmniRFDETR.from_pretrained("seg-nano", depth=True)
depth_only = model.predict("image.jpg", tasks={"depth"})
joint = model.predict("image.jpg", tasks={"det", "seg", "depth"})
```

- Decoder: 2.73M-parameter DPT, initialized from Depth Anything V2 Small (Apache-2.0), without its encoder.
- **Transferred weights are not validated on RF-DETR features. Depth quality is unvalidated.**
- Random-init ablation: `depth_pretrained=False`.
- Output: relative inverse depth (larger = nearer), at the original image size, with no per-image normalization. Not meters.
- Each Seg size needs its own depth-head adaptation.
- Demo: [notebooks/depth-inference.ipynb](notebooks/depth-inference.ipynb).
- Training, data and evaluation: [src/omni/depth](src/omni/depth/README.md).

## Experimental prompts (visual and SigLIP 2)

```python
import torch

model = OmniRFDETR.from_pretrained("seg-nano", prompts=True)
support = model.encode_support(
    ["example.jpg"], [torch.tensor([[20, 30, 180, 220]])], [["widget"]],  # Pixel xyxy.
)
prediction = model.predict(
    "query.jpg", tasks={"prompt_det", "prompt_seg"}, support=support,
    prompt_threshold=0.5, prompt_top_k=20,
)
```

- Support: boxed examples only; same-label examples average into one prototype. No support masks.
- `space="raw"` (default): training-free visual baseline. **Not validated novel-object detection.**
- `space="siglip2"`: uses a **randomly initialized**, trainable adapter. `encode_text(..., allow_untrained=True)` gives text scores that are arbitrary until the adapter is trained. **Not pretrained zero-shot detection.**
- Text encoding loads the frozen SigLIP 2 text tower on CPU and returns L2-normalized vectors. No image encoder runs in Omni.
- Scores are cosine values, **not probabilities** unless a trained checkpoint's calibration is applied. Every query/class pair above `prompt_threshold` is kept, then class-aware NMS.
- Visual supports must be re-encoded after adapter updates. Text vectors stay reusable.
- Train only the prompt head plus the scalar log-temperature and logit bias. Save and load with `state_dict()` / `load_state_dict()`.
- Prompt scoring cannot recover objects the frozen detector never proposes.
- Demo: [notebooks/few-shot-inference.ipynb](notebooks/few-shot-inference.ipynb) and [notebooks/zero-shot-inference.ipynb](notebooks/zero-shot-inference.ipynb).

## Inference export and benchmarking

Export combined models to TorchScript/ONNX and compare raw, compiled,
TorchScript, and ONNX latency/throughput for any path group (`depth`, `zsd`,
`depth,zsd`, or `all`):

```bash
omni inference export --out-dir exports/ --paths depth --paths zsd \
  --batch-sizes 1 --dynamic-batch

omni inference benchmark --paths depth --paths zsd \
  --runtimes raw compile torchscript onnx --batch-sizes 1 2 --dynamic-batch \
  --out runs/inference/benchmark.json
```

See [src/omni/inference/README.md](src/omni/inference/README.md) for path names,
artifact naming, dynamic/static batch modes, methodology and limitations.

## Other docs

- Data: [src/omni/data/README.md](src/omni/data/README.md)
- Depth: [src/omni/depth/README.md](src/omni/depth/README.md)
- Inference export & benchmarking: [src/omni/inference/README.md](src/omni/inference/README.md)
- Zero-shot: [src/omni/zero_shot/README.md](src/omni/zero_shot/README.md)
- Full depth runbook: [src/omni/depth/training/FULL_RUN.md](src/omni/depth/training/FULL_RUN.md)
- Scripts and their environment variables: [scripts/README.md](scripts/README.md)
