# omni-rfdetr

A frozen pretrained RF-DETR Seg foundation for a multitask model. Currently supports
bounding boxes, instance masks and an experimental trainable relative-depth decoder.
Pose and visual prompts are not implemented.

```bash
conda activate omni-rfdetr
python -m pip install -e .
```

```python
from PIL import Image
from omni import OmniRFDETR

model = OmniRFDETR.from_pretrained("seg-nano")  # Auto-selects available device; downloads/caches weights.
prediction = model.predict(Image.open("image.jpg"), tasks={"det", "seg"}, threshold=0.4)
boxes_only = model.predict("image.jpg", tasks={"det"})  # Skips the mask head.
```

Predictions are CPU tensors: `boxes` (pixel xyxy), `scores`, `labels` (checkpoint class IDs),
and optional boolean `masks` (N,H,W). Supported bases: `seg-nano`, `seg-small`, `seg-medium`,
`seg-large`, `seg-xlarge` and `seg-2xlarge`. Use `device="cpu"` or `device="cuda"` to override device selection and
`weights="/path/to/compatible-seg-checkpoint.pt"` for a local base checkpoint. This loader does
not yet load multitask head bundles. All pretrained base parameters stay frozen.

See [notebooks/inference.ipynb](notebooks/inference.ipynb) for downloading an image and
displaying boxes/masks. Its first cell explains notebook-kernel setup. The native tensor
`forward()` accepts normalized BCHW input at the base's native square resolution and also
returns final query embeddings.

## Experimental depth (all Seg sizes)

```python
model = OmniRFDETR.from_pretrained("seg-nano", depth=True)
depth_only = model.predict("image.jpg", tasks={"depth"})  # Skips projector and detector.
joint = model.predict("image.jpg", tasks={"det", "seg", "depth"})  # One encoder pass.
```

The optional 2.73M-parameter DPT decoder starts from **Depth Anything V2 Small** weights
(Apache-2.0), without retaining its encoder. It reads RF-DETR's four raw encoder maps.
**These transferred weights still need training on RF-DETR features; depth quality is
not validated.** Use `depth_pretrained=False` for a random-initialization ablation.

All six sizes support `depth=True`, official or local Seg weights, and the same DPT
decoder architecture. Each base needs its own depth-head adaptation; sharing the
architecture does not establish that an adapted decoder transfers across sizes.

`forward(..., tasks={"depth"})` returns `pred_depth` at input stride 4:

| Variant | Native input | Raw depth |
|---|---|---|
| `seg-nano` | 312×312 | 78×78 |
| `seg-small` | 384×384 | 96×96 |
| `seg-medium` | 432×432 | 108×108 |
| `seg-large` | 504×504 | 126×126 |
| `seg-xlarge` | 624×624 | 156×156 |
| `seg-2xlarge` | 768×768 | 192×192 |

`predict()` returns a CPU `depth` map at the original image size.
Values are relative inverse depth (**larger = nearer**), not meters; resizing does
not recover fine detail. No per-image min/max normalization is applied.

For training, call `model.train()` and optimize `model.depth_head.parameters()`.
Only the depth decoder receives gradients; the entire base stays frozen and in eval
mode. Losses, datasets and a training loop are not included yet. Decoder weights can
be saved/loaded with `model.depth_head.state_dict()` / `load_state_dict()`; the base
`weights=` argument still loads only an RF-DETR Seg checkpoint.
