# omni-rfdetr

A frozen pretrained RF-DETR Seg foundation for a multitask model. Currently supports
bounding boxes, instance masks, an experimental trainable relative-depth decoder,
and experimental visual/text prompt branches. Pose is not implemented.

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

See [depth-inference notebook](notebooks/depth-inference.ipynb) for downloading
an image and displaying native/resized depth-head outputs before adaptation training.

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

The experimental `omni.depth` package contains the depth dataset and trainer;
see its [README](src/omni/depth/README.md) for preparation and Python APIs.
For full COCO download, DA3 pseudo-labeling and all four held-out evaluations,
see the [full depth runbook](src/omni/depth/training/FULL_RUN.md).
The trainer is not yet validated for a full training run; see the
[review limitations](src/omni/depth/training/README.md#review-limitations) before using its results.
`omni train depth` optimizes only `model.depth_head` while the
entire base stays frozen and in eval mode. The default `da-adapt` recipe combines a
trimmed scale-shift-invariant loss, multi-scale gradient matching, a sampled ordinal
term and an experimental positive-scale guard. Checkpoints are
selected on collection validation loss and stored as schema-1 eval checkpoints.
Benchmark images are never training rows, and NYUv2/KITTI/DA-2K/DIODE never select a
checkpoint.

```bash
omni train depth --self-check
omni train depth --root "$OMNI_DATA_HOME" --dataset my-depth-dataset --dry-run
omni train depth --root "$OMNI_DATA_HOME" --dataset my-depth-dataset \
  --output "$OMNI_DATA_HOME/runs/depth/depth-nano"
omni eval compare --student runs/depth-nano-eval --teacher runs/da3-teacher-eval \
  --output runs/teacher-gap.json
```

The experimental trainer includes EMA checkpoints and validation diagnostics. Resume
and teacher-gap comparison have important limitations described in
[training guide](src/omni/depth/training/README.md). See that document for the protocol,
loss semantics, T4 memory guidance and verification. Decoder weights can also be
saved/loaded with `model.depth_head.state_dict()` / `load_state_dict()`; the base
`weights=` argument still loads only an RF-DETR Seg checkpoint.

## Experimental visual and SigLIP 2 prompts

See [notebooks/prompt-inference.ipynb](notebooks/prompt-inference.ipynb) for visual
matching, query-linked masks and an explicitly **untrained** text-path demo.

```python
import torch

model = OmniRFDETR.from_pretrained("seg-nano", prompts=True)
support = model.encode_support(
    ["example.jpg"],
    [torch.tensor([[20, 30, 180, 220]])],  # Original-image pixel xyxy, not normalized.
    [["widget"]],
)
prediction = model.predict(
    "query.jpg", tasks={"prompt_det", "prompt_seg"}, support=support,
    prompt_threshold=0.5, prompt_top_k=20,
)
```

- All six Seg sizes support prompting. Boxed examples are supported initially;
  multiple examples with the same label form a mean prototype. Support masks are
  not yet supported. Query segmentation uses the existing frozen query-linked masks.
- Default `space="raw"` compares normalized pooled RF-DETR features without an
  adapter. It is a training-free visual baseline, **not validated novel-object detection**.
- `space="siglip2"` uses a small **randomly initialized**, trainable region adapter.
  `model.encode_text(["a widget"], allow_untrained=True)` lazily uses pretrained
  `google/siglip2-base-patch16-224` text embeddings in the same target space. Text
  scores are arbitrary until this adapter is trained; this is **not pretrained zero-shot detection**.
- Text encoding temporarily loads its frozen text tower on CPU and caches vectors;
  no SigLIP image encoder runs or is saved inside Omni. Downloads may include the
  combined checkpoint. No SigLIP image-teacher/distillation training pipeline is included.
- Outputs are CPU `prompt_boxes`, cosine `prompt_scores` (**not probabilities**),
  `prompt_labels` indexing `support.labels`, `prompt_query_ids`, and optional
  boolean `prompt_masks`. Each query gets its best-matching class, followed by
  per-class NMS. Normal COCO selection is independent and retains its original keys.
- Cache supports once, but re-encode adapted visual supports after adapter updates.
  Text vectors are independent of adapter weights and remain reusable. Variant/encoder
  and adapter fingerprints reject incompatible or stale visual caches.
- Train only `model.prompt_head.parameters()`; `forward(..., support=support,
  tasks={"prompt_det"})` exposes differentiable adapted `prompt_embeddings` and
  cosine `prompt_scores`. The base remains frozen/eval. Save/load the adapter via
  `model.prompt_head.state_dict()` / `load_state_dict()` before encoding supports.

Prompt scoring uses all final decoder candidates, without a COCO score gate, but
cannot recover objects the frozen detector never proposes. Prototype scoring,
novel-object masks and score thresholds require held-out evaluation. The notebook's
self-match example only verifies wiring, not few-shot generalization.

## Dataset generation

Download, pseudo-label and collection generation live in
[`src/omni/data`](src/omni/data/README.md),
including the `omni data` commands, the DA3 teacher and the Python API. Start there.

## Held-out depth evaluation

`omni eval depth` evaluates **relative inverse depth**, independently of COCO
pseudo-label validation. It does not train a model or select a checkpoint. Default
inputs are completed eval-role manifests for DA-2K, DIODE validation, NYUv2 test
and **KITTI improved Eigen-652**. Full selections contain **1,033 DA-2K images
(2,068 pairs), 771 DIODE, 654 NYUv2 and 652 KITTI**. Earlier 50-image subsets are
preserved. Outputs always record selected/manifest/full counts.

### Commands

```bash
# Offline preflight: verify selected input SHA256 hashes, native geometry and pairs.
# No torch/model import, model download or output writes.
omni eval depth --root ./omni-depth-pilot --model da3 \
  --output ./runs/depth-eval-preflight --dry-run

# Explicit UNTRAINED baseline: RF-DETR Seg Nano + transferred DA-V2 Small decoder.
# Start with --max-images 2 for a smoke test; omit it to use every downloaded sample.
omni eval depth --root ./omni-depth-pilot --variant seg-nano \
  --allow-untrained --precision fp32 --device cuda \
  --output ./runs/depth-baseline-full-seg-nano-fp32-v2

# Same evaluation protocol, pinned Apache DA3MONO-LARGE teacher quality reference.
# Requires the minimal DA3 installation documented above.
omni eval depth --root ./omni-depth-pilot --model da3 \
  --precision fp32 --device cuda --output ./runs/depth-teacher-da3-fp32-v1

# Trained head: use its matching base variant/checkpoint.
omni eval depth --root ./omni-depth-pilot --variant seg-nano \
  --checkpoint ./runs/depth-pilot/depth_head.pt \
  --output ./runs/depth-trained-evaluation-v1
```

All six Seg variants are accepted. `--random-head --allow-untrained` is an explicit
random-decoder ablation. Neither random nor transferred initialization is a head
trained on RF-DETR features. Train a head before evaluating an adapted checkpoint.

`--benchmarks da2k nyuv2` selects tasks; `--manifest path1 path2` disambiguates roots
with multiple selections of a requested benchmark. Without an explicit selection,
one complete full-size manifest is preferred over preserved subsets; any remaining
ambiguity is rejected. `--collection` uses pinned bundle checksums instead of
discovery and cannot be combined with `--manifest`. `--max-images N` uses a deterministic image-key-sorted limit
**per benchmark** and marks counts/full-benchmark status accordingly. It never
modifies source manifests or assets. Each run requires a **new output directory**;
existing runs are not overwritten or resumed.

### Pinned evaluation protocol

The default saved protocol is **`omni-relative-depth-v3-improved-kitti`**. The
legacy `--kitti-split eigen` track uses `omni-relative-depth-v3`. These are
explicit project protocols, not a claim of reproducing every published setting.

- **DA-2K:** zero-based native `[row,column]` point indices; larger inverse depth
  means closer. Strict ordering is correct; exact ties count as incorrect. Aggregate
  by total correct pairs / total pairs, not the unweighted average of image accuracies.
  Coordinate semantics follow the pinned upstream DA-2K documentation.
- **Dense benchmarks:** resize inverse depth to native RGB/GT geometry, using
  bilinear interpolation with `align_corners=False`. Compute masks from **GT only**:
  native validity, finite depth, declared depth range and crop. Never drop pixels
  because the model considers them sky/low confidence.
- Fit **per-image affine inverse depth** in float64 using centered least squares
  followed by up to three robust residual-trimming refits:
  `scale * predicted_inverse + shift` fits `1 / gt_depth`. At least 16 GT-valid
  pixels and a positive scale are required. Constant/near-constant or reversed-order
  fits fail explicitly. Clip aligned inverse to `[1/max_depth, 1/min_depth]`, then
  reciprocate. This uses ground truth for alignment: scores are **not metric-depth
  performance**.
- **NYUv2:** native 480×640 inpainted RGB-aligned targets; exclusive depth range
  `(0.001, 10)` meters; crop `[45:471, 41:601]`. `--nyuv2-crop none` creates a
  separately recorded setting, not a comparable standard-crop result.
- **KITTI:** default `--kitti-split eigen_benchmark` uses official improved
  Eigen-652 **accumulated-LiDAR camera-z PNG/256** targets, with **no crop** by
  default. `--kitti-split eigen` selects original Eigen-697 **raw forward-x** GT,
  defaulting to Garg crop. Both use exclusive range `(0.001, 80)` meters.
  `--kitti-crop` explicitly overrides the crop; constants and rounding are saved.
  Never pool or directly compare scores across these two GT protocols. This is
  relative-depth evaluation on public frames, not a KITTI hidden-test submission.
- **DIODE:** native validity mask `>0`, no crop, exclusive range `(0.001, 150)` meters.
  Native target convention is retained. Indoor/outdoor results are also broken out.
- Dense metrics: **AbsRel, SqRel, RMSE, log-RMSE, log10, δ1/δ2/δ3**. Dataset scores
  are arithmetic means of per-image scores. There is no combined cross-dataset score.

Omni uses its native square input resolution, RF-DETR tensor resize/normalization,
and only the depth branch. DA3 uses its pinned full-field-of-view processor at
longest side 504 (change explicitly with `--process-res`). The teacher evaluator
uses the reciprocal of raw positive monocular depth, **without pseudo-label sky
masking or high-level batch-global sky filling**. Input resolutions may differ
between architectures and are recorded. No flip TTA is used.

Default precision is **FP32**, with TF32 disabled. CUDA FP16/BF16/auto are available
but produce separately recorded runtime settings. Inference is batch size one,
with configurable `--cpu-threads`; elapsed evaluation time includes CPU metrics,
I/O and previews and is **not a model latency benchmark**.

### Reports, failures and future checkpoints

```text
runs/<evaluation>/
├── protocol.json      # Version, exact masks/crops/ranges/alignment/aggregation
├── run.json           # Model/base/head/input/source hashes, versions and runtime
├── per_image.jsonl    # Incremental results, source assets, alignment or pair details
├── summary.json       # Dataset/domain metrics, coverage and full/subset labels
├── failures.json      # Explicit sample failure codes/messages
└── previews/          # A few RGB/prediction/GT visualizations; display-scaled only
```

NaN/Inf predictions anywhere, invalid shapes, negative inverse depth, degenerate
alignment and runtime errors do not silently disappear from averages. The command
returns nonzero on any failure. A dataset's primary `metrics` are **null** unless
all selected images succeed; `successful_only_metrics` are explicitly conditional,
alongside failure counts/coverage. `--fail-fast` stops early; reports distinguish
not-attempted images. Interruptions preserve partial reports with aborted status.

Use `--previews 0` to disable panels. `--save-predictions` additionally saves native
float32 inverse-depth NPZ files with checksums; this can require **many GB** and is
off by default. Display normalization never changes evaluation predictions.

The evaluator accepts compact head-only checkpoints constructed by:

```python
import torch
from omni.depth.core.checkpoint import save_depth_head

# Only mark trained=True after an actual training run; metadata must be JSON-safe.
payload = save_depth_head(model, trained=True, metadata={"collection": "omni-pilot-v1"})
torch.save(payload, "best.pt")
```

The schema records the variant, relative-inverse-depth target, training status,
head state dict and **full base parameter/buffer fingerprint**. Loading uses
`torch.load(..., weights_only=True)`, strict head keys/shapes and an exact base
fingerprint check. Foreign/mismatched checkpoints are rejected, not transplanted.
`--base-weights` can select matching local official Seg weights. Future training
checkpoints can additionally carry optimizer/scheduler/RNG fields, but evaluation
does not apply them or replace the frozen base.

Use COCO pseudo-validation for model selection. Repeatedly adjusting a model based
on these held-out results would turn the benchmarks into development data.
