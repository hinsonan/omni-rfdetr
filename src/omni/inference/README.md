# Inference export and benchmarking (`omni.inference`)

Serializable inference path groups and a small latency/throughput benchmark
harness for combined Omni-RF-DETR (`OmniRFDETR`) models.

## Layout

| Path | Role |
|---|---|
| `wrappers.py` | Path normalization, tensor-only wrappers, deterministic example inputs |
| `export.py` | TorchScript and ONNX export plus `export_manifest.json` |
| `benchmark.py` | Raw / compiled / TorchScript / ONNX latency and throughput measurement |
| `cli.py` | `omni inference export` and `omni inference benchmark` |

`OmniRFDETR.tensor_forward(images, paths, prototypes)` runs canonical tensor paths
without PIL decoding or postprocessing. `wrappers.py` delegates to it so export,
compile and eager execution share one implementation.

## Path groups

Canonical paths and outputs (in deterministic order from `tensor_path_names`):

| Path | Outputs |
|---|---|
| `det` | `boxes` (normalized center-size), `logits` |
| `seg` | `boxes`, `logits`, `masks` (raw mask logits) |
| `depth` | `depth` (`[B,R,R]` per-image normalized relative inverse depth in `[0, 1]`) |
| `prompt_det` | `prompt_boxes` (normalized xyxy), `prompt_scores` (calibrated or raw) |
| `prompt_seg` | `prompt_boxes`, `prompt_scores`, `masks` (or `prompt_masks` when requested with `seg`) |
| `all` | all five paths in one graph |

Depth outputs are per-image relative inverse depth normalized to `[0, 1]`
(larger = nearer), not metres; apply your own post-processing or display
normalization (percentile, quantile, log, colormap) as needed. Under fp16
autocast the depth branch runs in fp32 to avoid overflow.

`zsd` is an alias for `prompt_det`. A group is one exported graph. When a
variant's native resolution differs from its prompt resolution, the graph input
uses the native resolution: closed-set `det`/`seg`/`depth` run at native size,
and prompt paths resize the input to the prompt resolution inside the graph.
When both `seg` and `prompt_seg` are requested, `masks` is the native closed-set
mask output and `prompt_masks` is the prompt-branch mask output.

```bash
# Separate depth and ZSD graphs
--paths depth --paths zsd

# Combined depth + ZSD graph
--paths depth,zsd

# Whole model, all paths
--paths all
```

Prompt groups take a second input, `prototypes [C, 768]` (prepared SigLIP 2
class vectors or normalized raw 384-d visual vectors). `num_classes` fixes the
placeholder vocabulary width for tracing/static exports; dynamic prompt exports
keep the class dimension symbolic, so one graph accepts any vocabulary size.
Batch and spatial resolution shapes are fixed or dynamic as selected below.

## Export

```bash
omni inference export --out-dir exports/ \
  --paths depth --paths zsd --paths depth,zsd \
  --formats torchscript onnx \
  --batch-sizes 1 8 16 --dynamic-batch \
  --variant seg-large \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-seg-large-prompt-head-e20/checkpoints/best_model/best_model.pt
```

Artifacts are named `<path_group>_b<B>.<format>` for static batch sizes and
`<path_group>_dynamic.<format>` for dynamic batch sizes:

```text
depth_b1.pt            depth_dynamic.pt
depth_b1.onnx          depth_dynamic.onnx
depth_b2.pt            depth_prompt_det_dynamic.pt
...
export_manifest.json
```

The manifest records schema/kind, model variant, `resolution`, `prompt_resolution`,
`depth_resolution`, calibration, and per-artifact path group, format, batch mode,
input/output names, example shapes, device, bytes and SHA-256.

Export behavior:

- TorchScript uses tracing on the model's current device; the trace is
  device-specific (use the same device for export and runtime).
- ONNX uses the legacy TorchScript exporter (`opset 17`) on CPU for portability.
- Dynamic exports keep the batch axis (and prompt prototype class axis) dynamic;
  query count and spatial resolution stay fixed. The exported input resolution is
  the model's primary/closed-set resolution; prompt paths resize in-graph to
  their training resolution.
- DINOv2 position encodings are frozen for each export grid (primary, prompt and
  depth) and mask depthwise
  custom-autograd blocks use plain `conv2d` during tracing; training/inference
  math is unchanged.
- Depth encoder adapters (`EncoderAdapters`) fold automatically into depth-only
  linear weights during `eval()` + `no_grad()` inference and export, leaving the
  frozen RF-DETR base weights untouched for all other paths.
- Use `--dtype {fp32,fp16,bf16}` to export or benchmark in reduced precision
  (non-`fp32` artifacts include `_fp16`/`_bf16` before the batch suffix; prefer
  `bf16` for PyTorch/TorchScript on Ampere+ GPUs since `fp16` can overflow in
  some depth layers).
- Export leaves the model on its original device and dtype.

## Benchmark

```bash
omni inference benchmark \
  --variant seg-large \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/lvis-v1-ovd-seg-large-prompt-head-e20/checkpoints/best_model/best_model.pt \
  --paths depth --paths zsd \
  --runtimes raw compile torchscript onnx \
  --batch-sizes 1 8 16 --dynamic-batch \
  --num-classes 1203 --warmup 10 --iterations 50 \
  --export-dir exports/ --out runs/inference/benchmark.json
```

Runtimes:

- `raw`: eager PyTorch wrapper under `inference_mode`.
- `compile`: `torch.compile(wrapper, mode=..., dynamic=...)`.
- `torchscript`: loaded `<group>_*.pt` artifact.
- `onnx`: `onnxruntime.InferenceSession`; on CUDA, uses `CUDAExecutionProvider`
  with GPU `io_binding` so timed iterations exclude CPU↔GPU copies, and reuses
  loaded artifacts across batch sizes in `--dynamic-batch` mode. Otherwise CPU
  fallback is recorded in `provider`.

Methodology:

- Timing covers forward model computation on synthetic normalized tensors with
  cached prompt prototypes. PIL decode/resize, SigLIP text encoding, thresholding,
  NMS and output resizing are excluded.
- Inputs are deterministic for a given batch size/vocabulary and reused across
  runtimes. Warmup runs before each `iterations` measurement loop.
- Every result first runs a parity check against eager output (mean relative
  error; `0.02` for raw/TorchScript, `0.75` for `compile` and ONNX because fused
  kernels can drift numerically on the frozen RF-DETR transformer) and records
  `parity_max_abs_diff` and `parity_mean_rel_error`.
- Large batch sizes can exceed GPU VRAM; per-row failures are recorded and do not abort the sweep.
- Report rows are keyed by `(paths, runtime, batch_size)` and include
  `latency_ms` (`mean`, `median`, `p90`), `latency_ms_per_image`,
  `throughput_img_s`, `status`, `error`, `artifact`, `provider` and parity fields.
- When ONNX runs on the CPU provider while PyTorch runs on CUDA, its parity
  reference is computed on CPU and the provider is visible in each row; label
  comparisons accordingly.

Python API:

```python
from omni import load_omni_model
from omni.inference import benchmark_paths, export_paths

loaded = load_omni_model(
    "seg-large",
    depth_checkpoint="checkpoints/v4-large-enc/best_model.pt",
    prompt_checkpoint="runs/detection/lvis-v1-ovd-seg-large-prompt-head-e20/checkpoints/best_model/best_model.pt",
)
report = benchmark_paths(
    loaded.model,
    groups=(("depth",), ("zsd",), ("all",)),
    runtimes=("raw", "compile", "torchscript", "onnx"),
    batch_sizes=(1, 2),
    dynamic_batch=True,
    export_dir="exports/",
)
```

A combined model can contain any attached heads; requesting a path whose head is
missing raises `ValueError`. A merged depth + ZSD model requires checkpoints
built on the same frozen base and resolution (for example Omni-RF-DETR large and its 504px
`v4-large-enc` depth checkpoint plus the 504px ZSD checkpoint).

## Packaged models

`omni model merge` wraps this exporter into one complete model folder for
Omni-RF-DETR with a Hugging Face model card, a precombined
`pytorch_models/omni_rfdetr.pt` full model, individual PyTorch weight files
under `pytorch_models/`, the `assets/omni-rfdetr-banner.svg` source and
`assets/omni-rfdetr-banner.png` rendition, provenance snapshots and Python/ONNX
examples; see [models/README.md](../models/README.md). The manifest records
`model.parameters` (`base`, `depth_head`, `prompt_head`, `total`, `adapters`),
`model.text_encoder` (`google/siglip2-base-patch16-224`, 768-d embeddings,
64-token maximum, lowercasing, text-only prototypes; no SigLIP 2 image tower),
and `model.banner` (the bundled SVG/PNG asset paths) so the card and examples
describe the packaged model without inspecting checkpoints. In a model bundle the default combined graph is written as
`onnx/omni_rfdetr.onnx`. Dynamic ONNX prompt exports keep the prototype class
dimension symbolic, so one graph supports any vocabulary size.

`examples/onnx_inference.py` separates offline prototype preparation from ONNX
Runtime inference: it can build prototypes with the SigLIP 2 text flow and the
prompt head, save them with `--save-prototypes PATH`, load cached prepared
`[C, 768]` or raw `[C, 384]` prototypes with `--prototypes PATH`, and run
graphs with images only when they have no `prototypes` input.

## Extras

TorchScript runs with PyTorch alone. ONNX export/benchmark uses the existing
`[export]` extra:

```bash
python -m pip install -e '.[export]'
```
