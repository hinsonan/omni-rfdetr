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
| `loader.py` | `load_omni_model`, `LoadedModel`, `read_checkpoint` |
| `bundle.py` | Build combined model bundles and standalone adapter bundles; load bundles |
| `provenance.py` | Sanitized training, dataset and evaluation snapshots + source links |
| `card.py` | Hugging Face-style model/adapter card renderer |
| `examples.py` | Runnable Python and ONNX inference examples embedded in bundles |
| `upload.py` | Validate and upload a bundle to a Hugging Face model repository |
| `cli.py` | `omni model merge`, `omni model adapter`, `omni model upload` |

## Bundle formats

Combined model folder (`omni model merge`):

```text
<model-folder>/
├── README.md                 # model card: uniqueness, use cases, metrics, datasets, all snippets
├── model.json                # manifest: links, variant, checkpoints, ONNX I/O, file hashes
├── checkpoints/              # depth_head.pt, prompt_head.pt and optional base.pt copied verbatim
├── onnx/                     # fp32 combined graph + export_manifest.json
├── examples/                 # python_inference.py, onnx_inference.py
└── provenance/               # training recipes/runs, dataset snapshots, evaluation protocols
```

One combined folder is self-sufficient: it carries every trained adapter checkpoint,
the combined ONNX graph, runnable combined examples, and README sections for each
included adapter with attach-only and export-only snippets. Separate adapter bundles
(`omni model adapter`) remain optional when only one small head should be published.

Standalone adapter folder (`omni model adapter`):

```text
<adapter-folder>/
├── README.md                 # attach, export-to-ONNX and inference instructions
├── adapter.json
├── depth_head.pt | prompt_head.pt
├── examples/
└── provenance/
```

All bundles record `https://github.com/hinsonan/omni-rfdetr` and can optionally
record a Hugging Face link. Frozen base weights are referenced by variant by
default (and embedded inside the ONNX graph); pass `--include-base --base-weights
<path>` to copy the explicit base checkpoint to `checkpoints/base.pt` so the one
folder is also fully self-contained for offline Python loading.

## Commands

```bash
omni model merge --out releases/omni-seg-large-all \
  --depth-checkpoint checkpoints/v4-large-enc/best_model.pt \
  --prompt-checkpoint runs/detection/.../best_model.pt \
  --base-weights ~/.roboflow/models/rf-detr-seg-large.pt --include-base \
  --prompt-eval runs/eval/... \
  --dataset-link depth=https://huggingface.co/datasets/<owner>/<repo> \
  --dataset-link lvis=https://huggingface.co/datasets/<owner>/<repo>

omni model adapter --out releases/depth-adapter-seg-large \
  --checkpoint checkpoints/v4-large-enc/best_model.pt

# Build the card/manifest plan without writing or touching the network:
omni model upload releases/omni-seg-large-all --repo-id <owner>/<name> --dry-run

# Actual upload (creates a model repo and uploads the folder as its root):
omni model upload releases/omni-seg-large-all --repo-id <owner>/<name>
```

`omni model upload` uses `huggingface_hub.HfApi` and the normal `HF_TOKEN`
credential flow. It updates `model.json`/`adapter.json` and `README.md` with the
real Hugging Face URL before uploading.

## Python API

```python
from omni import build_model_bundle, load_model_bundle

manifest = build_model_bundle(
    "releases/omni-seg-large-all",
    depth_checkpoint="checkpoints/v4-large-enc/best_model.pt",
    prompt_checkpoint="runs/detection/.../best_model.pt",
    prompt_evals=["runs/eval/lvis-v1-ovd-v18-seg-large-res504-prompt-head-e20-zsd"],
)
loaded = load_model_bundle("releases/omni-seg-large-all", device="cuda")
model = loaded.model
```

`load_model_bundle` verifies file sizes and SHA-256 digests, then calls
`load_omni_model` with the bundled checkpoints and recorded variant/resolution.

## Dataset and training traceability

- The combined README includes every adapter's checkpoint hash, attach snippet,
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

- The default export is one fp32 dynamic-batch graph for `all` paths.
- Prompt inputs are `images [B,3,S,S]` and `prototypes [C,D]`; dynamic exports
  keep the class dimension symbolic, so one graph accepts any vocabulary size.
- `prototypes` must be prepared text banks (`prepare_text_support`) with width
  768 or raw visual prototypes with width 384. Text encoding and postprocessing
  stay outside the graph.
- ONNX remains fp32; PyTorch/TorchScript support bf16 on supported GPUs.
