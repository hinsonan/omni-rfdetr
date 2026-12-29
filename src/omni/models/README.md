# Models, bundles and adapters (`omni.models`)

`OmniRFDETR` wraps one frozen RF-DETR Seg checkpoint with optional trainable
sibling heads. Depth and prompt heads stay in their own small checkpoints;
`load_omni_model()` validates compatibility against the same frozen base and
merges them at load time. Model bundles make that merged model portable and
self-describing.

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
├── README.md                      # model card: uniqueness, use cases, metrics, datasets, all snippets
├── model.json                     # manifest: links, variant, checkpoints, ONNX I/O, file hashes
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
snippets. `model.json` records both the detector/prompt `resolution` and the
depth `depth_resolution`; when they differ, the shared frozen base serves
detector/prompt tasks at the former and depth at the latter.

All bundles record `https://github.com/hinsonan/omni-rfdetr` and can optionally
record a Hugging Face link. Pass `--include-base --base-weights <path>` to also
copy the explicit frozen base checkpoint to `pytorch_models/base.pt` for
adapter-only loading; the precombined `omni_rfdetr.pt` already embeds those base
weights, so loading it does not need the separate base file or a download.

When multiple ONNX graphs are requested with `--paths`, static batch sizes or
non-fp32 dtypes, the primary graph (dynamic batch, fp32, largest path group) is
named `onnx/omni_rfdetr.onnx` and the remaining artifacts keep their descriptive
path/batch/dtype names.

## Commands

```bash
omni model merge --out releases/omni-seg-large-all \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/.../best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --prompt-eval runs/eval/... \
  --dataset-link depth=https://huggingface.co/datasets/<owner>/<repo> \
  --dataset-link lvis=https://huggingface.co/datasets/<owner>/<repo>

# Build the card/manifest plan without writing or touching the network:
omni model upload releases/omni-seg-large-all --repo-id <owner>/<name> --dry-run

# Actual upload (creates a model repo and uploads the folder as its root):
omni model upload releases/omni-seg-large-all --repo-id <owner>/<name>
```

`omni model upload` uses `huggingface_hub.HfApi` and the normal `HF_TOKEN`
credential flow. It updates `model.json` and `README.md` with the
real Hugging Face URL before uploading.

## Python API

```python
from omni import build_model_bundle, load_model_bundle, load_omni_checkpoint

manifest = build_model_bundle(
    "releases/omni-seg-large-all",
    depth_checkpoint="checkpoints/v4-large-enc/best_model.pt",
    prompt_checkpoint="runs/detection/.../best_model.pt",
    prompt_evals=["runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20-zsd"],
)
loaded = load_model_bundle("releases/omni-seg-large-all", device="cuda")
model = loaded.model

# Or load the precombined full-model file directly:
loaded = load_omni_checkpoint(
    "releases/omni-seg-large-all/pytorch_models/omni_rfdetr.pt",
    device="cuda",
)
```

`load_model_bundle` verifies every file size and SHA-256 digest recorded in
`model.json`, then loads the precombined `pytorch_models/omni_rfdetr.pt` through
`load_omni_checkpoint`. That checkpoint stores the complete model state plus
variant, resolution, depth-head architecture, prompt calibration and training
metadata; it is weights-only safe and falls back to the bundled `base.pt` or
temporary extraction of the stored base tensors when constructing the model.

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
- Prompt inputs are `images [B,3,S,S]` and `prototypes [C,D]`; dynamic exports
  keep the class dimension symbolic, so one graph accepts any vocabulary size.
- `prototypes` must be prepared text banks (`prepare_text_support`) with width
  768 or raw visual prototypes with width 384. Text encoding and postprocessing
  stay outside the graph.
- ONNX remains fp32; PyTorch/TorchScript support bf16 on supported GPUs.
