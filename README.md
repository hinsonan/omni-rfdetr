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
- Demo: [notebooks/inference.ipynb](notebooks/inference.ipynb); ONNX version: [notebooks/inference-onnx.ipynb](notebooks/inference-onnx.ipynb).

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


## Packaged models and ONNX

Merge trained heads into one self-contained model folder with a Hugging
Face-ready model card, provenance snapshots, combined ONNX graph and adapter
attach/export snippets:

```bash
omni model merge --out releases/omni-seg-large-all \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20/checkpoints/best_model/best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --prompt-eval runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20-zsd

omni model upload releases/omni-seg-large-all --repo-id <owner>/<name> --dry-run
```

One bundle holds the full model (base plus every adapter head), combined ONNX
graph, runnable Python/ONNX examples, per-adapter attach/export snippets and
provenance. Packaged PyTorch weights live under `pytorch_models/`: the
self-contained `pytorch_models/omni_rfdetr.pt` combines the base and every
attached head, with individual `depth_head.pt` and `prompt_head.pt` checkpoints
(and `base.pt` when built with `--include-base`) alongside it for adapter-only
use. The primary combined ONNX graph
is `onnx/omni_rfdetr.onnx`. Every bundle links to
[https://github.com/hinsonan/omni-rfdetr](https://github.com/hinsonan/omni-rfdetr),
and records training recipes, dataset snapshots, evaluation metrics and file
hashes. See [notebooks/inference-onnx.ipynb](notebooks/inference-onnx.ipynb)
for a notebook walkthrough of the exported ONNX graph, and
[src/omni/models/README.md](src/omni/models/README.md) for the folder layout and
upload behavior.

## Other docs

- Data: [src/omni/data/README.md](src/omni/data/README.md)
- Depth: [src/omni/depth/README.md](src/omni/depth/README.md)
- Model bundles: [src/omni/models/README.md](src/omni/models/README.md)
- Inference export & benchmarking: [src/omni/inference/README.md](src/omni/inference/README.md)
- Zero-shot: [src/omni/zero_shot/README.md](src/omni/zero_shot/README.md)
- Full depth runbook: [src/omni/depth/training/FULL_RUN.md](src/omni/depth/training/FULL_RUN.md)
- Scripts and their environment variables: [scripts/README.md](scripts/README.md)
