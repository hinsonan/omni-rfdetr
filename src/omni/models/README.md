# Models, bundles and adapters (`omni.models`)

Omni-RF-DETR (`OmniRFDETR`) wraps one frozen RF-DETR Seg checkpoint with
optional trainable sibling heads. Depth and prompt heads stay in their own
small checkpoints; `load_omni_model()` validates compatibility against the same
frozen base and merges them at load time. Model bundles make that merged model
portable and self-describing.

## Modules

| Path | Role |
|---|---|
| `rfdetr.py` | `OmniRFDETR`: frozen base, tensor paths, `predict`, prompt/depth forward |
| `depth_head.py`, `depth_encoder.py` | Depth decoder and mergeable depth-only encoder adapters |
| `prompts.py` | Prompt regions, SigLIP 2 text encoding, `PromptHead` |
| `loader.py` | `load_omni_model`, `load_omni_checkpoint`, `save_omni_checkpoint`, `LoadedModel`, `read_checkpoint` |
| `bundle.py` | Build, verify and load self-contained model bundles |
| `provenance.py` | Sanitized training, dataset and evaluation snapshots + source links |
| `card.py` | Hugging Face-style model card renderer |
| `examples.py` | Runnable Python and ONNX inference examples embedded in bundles |
| `upload.py` | Validate and upload a bundle to a Hugging Face model repository |
| `cli.py` | `omni model merge`, `omni model upload` |

## Bundle formats

Combined model folder (`omni model merge`):

```text
<model-folder>/
├── README.md                      # model card: banner, uniqueness, use cases, metrics, datasets, all snippets
├── model.json                     # manifest: links, variant, checkpoints, model specs, ONNX I/O, file hashes
├── assets/
│   ├── omni-rfdetr-banner.svg     # project banner source
│   └── omni-rfdetr-banner.png     # PNG rendition for reliable Hugging Face rendering
├── pytorch_models/
│   ├── omni_rfdetr.pt             # precombined full model: base + all attached heads
│   ├── depth_head.pt              # adapter checkpoint (when supplied)
│   ├── prompt_head.pt             # adapter checkpoint (when supplied)
│   └── base.pt                    # optional explicit base copied with --include-base
├── onnx/
│   ├── omni_rfdetr.onnx           # fp32 combined graph (dynamic batch by default)
│   └── export_manifest.json       # ONNX inputs, outputs, hashes and metadata
├── examples/                      # python_inference.py, onnx_inference.py
└── provenance/                    # training recipes/runs, dataset snapshots, evaluation protocols
```

One folder is self-sufficient: `pytorch_models/omni_rfdetr.pt` always contains
the full combined model (base plus every attached head), and the primary
combined ONNX graph is always named `onnx/omni_rfdetr.onnx`. The folder also
carries every individual trained adapter checkpoint, runnable examples, and
README sections for each included adapter with attach-only and export-only
snippets. `model.json` records the primary `resolution` (native closed-set and
depth input), the optional `prompt_resolution` and `depth_resolution`. When the
prompt head was trained at a different resolution, closed-set and depth paths
run at the native resolution while prompt paths resize to `prompt_resolution`
inside the model/ONNX graph using the same frozen weights and exact per-resolution
DINOv2 position tables.

All bundles record `https://github.com/hinsonan/omni-rfdetr` and can optionally
record a Hugging Face link. Pass `--include-base --base-weights <path>` to also
copy the explicit frozen base checkpoint to `pytorch_models/base.pt` for
adapter-only loading; the precombined `omni_rfdetr.pt` already embeds those base
weights, so loading it does not need the separate base file or a download.

`model.json` records model specifications under `model`:

- `parameters`: parameter counts for `base`, `depth_head`, `prompt_head`,
  `total`, and `adapters` (depth plus prompt adapters).
- `text_encoder`: the frozen text-side encoder used for prompt prototypes:
  `model` `google/siglip2-base-patch16-224`, `dim` `768`, `max_tokens` `64`,
  `lowercase` `true`, and `used_for` `text_prototypes_only`. No SigLIP 2 image
  tower runs; the text encoder only turns class labels into `[C, 768]` vectors.
- `preprocessing`: normalization `mean`/`std`, square bilinear resize, RGB
  channel order, NCHW layout, and `float32` dtype. Input resolutions are
  recorded as `model.resolution`, `model.prompt_resolution` and
  `model.depth_resolution`.

The banner paths are stored under `model.banner` and listed in the manifest
file records, and the banner is rendered at the top of the Hugging Face model
card.

`examples/onnx_inference.py` keeps the offline prototype build separate from
runtime inference: `--prototypes PATH` loads cached prepared `[C, 768]` or raw
`[C, 384]` prototypes, and `--save-prototypes PATH` writes prototypes built
once through the offline SigLIP 2 text flow and prompt head. Graphs without a
`prototypes` input run with images only.

When multiple ONNX graphs are requested with `--paths`, static batch sizes or
non-fp32 dtypes, the primary graph (dynamic batch, fp32, largest path group) is
named `onnx/omni_rfdetr.onnx` and the remaining artifacts keep their descriptive
path/batch/dtype names.

## Commands

```bash
omni model merge --out releases/omni-rf-detr-large \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/.../best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --prompt-eval runs/eval/... \
  --hf-repo hinsonan/omni-rf-detr-large \
  --dataset-link depth=https://huggingface.co/datasets/<owner>/<repo> \
  --dataset-link lvis=https://huggingface.co/datasets/<owner>/<repo>

# Build the card/manifest plan without writing or touching the network:
omni model upload releases/omni-rf-detr-large --repo-id hinsonan/omni-rf-detr-large --dry-run

# Actual upload (creates a model repo and uploads the folder as its root):
omni model upload releases/omni-rf-detr-large --repo-id hinsonan/omni-rf-detr-large
```

`omni model upload` uses `huggingface_hub.HfApi` and the normal `HF_TOKEN`
credential flow. It updates `model.json` and `README.md` with the
real Hugging Face URL before uploading.

## Python API

```python
from omni import build_model_bundle, load_model_bundle, load_omni_checkpoint

manifest = build_model_bundle(
    "releases/omni-rf-detr-large",
    depth_checkpoint="checkpoints/v4-large-enc/best_model.pt",
    prompt_checkpoint="runs/detection/.../best_model.pt",
    prompt_evals=["runs/eval/lvis-v1-ovd-seg-large-prompt-head-e20-zsd"],
)
loaded = load_model_bundle("releases/omni-rf-detr-large", device="cuda")
model = loaded.model

# Or load the precombined full-model file directly:
loaded = load_omni_checkpoint(
    "releases/omni-rf-detr-large/pytorch_models/omni_rfdetr.pt",
    device="cuda",
)
```

`load_model_bundle` verifies every file size and SHA-256 digest recorded in
`model.json`, then loads the precombined `pytorch_models/omni_rfdetr.pt` through
`load_omni_checkpoint`. That checkpoint stores the complete model state plus
variant, resolution, depth-head architecture, prompt calibration and training
metadata; it is weights-only safe and falls back to the bundled `base.pt` or
temporary extraction of the stored base tensors when constructing the model.

Inference depth outputs are per-image relative inverse depth normalized to
`[0, 1]` (larger = nearer, not metres). The training loss is scale-invariant, so
the head's raw scale is unconstrained; normalization preserves ordering and
keeps the PyTorch, TorchScript and ONNX outputs bounded. Apply your own
post-processing or display normalization (percentile, quantile, log, colormap)
as needed. During fp16 autocast the depth branch runs in fp32 to prevent
overflow.

## Dataset and training traceability

- The README includes every adapter's checkpoint hash, attach snippet,
  adapter-only ONNX export command and ONNX input/output note in addition to the
  combined Python/ONNX snippets.
- Training recipes, original commands, environment/git metadata, selection
  rules, image counts, teacher pins and evaluation protocols are captured from
  checkpoint metadata and associated run files.
- Published detection datasets contribute `summary.json`, `DATACARD.md` and
  `classes.json` snapshots; depth collections contribute their dataset summary,
  card and report. Raw-image depth runs record counts, split digests and teacher
  pins.
- Dataset links come from source-catalog terms URLs plus explicit
  `--dataset-link LABEL=URL` values. Absolute local paths are stripped from
  public cards and manifests.
- Card metrics are rendered only from supplied evaluation summaries; missing
  evaluations are stated explicitly rather than filled with placeholders.

## ONNX notes

- The default export is one fp32 dynamic-batch graph for `all` paths, written as
  `onnx/omni_rfdetr.onnx` in the model bundle.
- Prompt inputs are `images [B,3,S,S]` at the primary/closed-set resolution and
  `prototypes [C,D]`; prompt paths resize images inside the graph to the prompt
  resolution. Dynamic exports keep the class dimension symbolic, so one graph
  accepts any vocabulary size. When both `seg` and `prompt_seg` are requested,
  `masks` is the closed-set native mask output and `prompt_masks` is the prompt
  mask output.
- `prototypes` must be prepared text banks (`prepare_text_support`) with width
  768 or raw visual prototypes with width 384. Text encoding and postprocessing
  stay outside the graph.
- ONNX remains fp32; PyTorch/TorchScript support bf16 on supported GPUs.
