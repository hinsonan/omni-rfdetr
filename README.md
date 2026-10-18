# omni-rfdetr

A frozen pretrained RF-DETR Seg foundation for a multitask model. Currently supports
bounding boxes and instance masks; depth, pose and visual prompts are planned, not implemented.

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
and `seg-large`. Use `device="cpu"` or `device="cuda"` to override device selection and
`weights="/path/to/compatible-seg-checkpoint.pt"` for a local base checkpoint. This loader does
not yet load multitask head bundles. All pretrained base parameters stay frozen.

See [notebooks/inference.ipynb](notebooks/inference.ipynb) for downloading an image and
displaying boxes/masks. Its first cell explains notebook-kernel setup. The native tensor
`forward()` accepts normalized BCHW input at the base's native square resolution and also
returns final query embeddings.
