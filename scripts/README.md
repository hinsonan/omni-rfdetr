# Scripts

Two jobs only: **download** a dataset, and **upload** one to Hugging Face. Staging and QA
scripts prepare an addition but ship nothing themselves. Labelling is not a script: warm
the cache with `omni data cache fill` before training, or let `omni train depth --images`
fill it in-loop.

| Script | What it does |
|---|---|
| `download_depth_full.sh` | Fetch the four held-out benchmarks and the full COCO train split into `$OMNI_DATA_HOME/raw` |
| `upload_depth.py` | Pack an image directory and its teacher cache into tar shards and push them to the Hub |
| `upload_dataset.py` | Pack any formatted Omni dataset (all splits, e.g. OV-LVIS / ZSD / COCO) into tar shards with a partial per-split HF viewer preview |
| `stage_batch.py` | Turn completed selection manifests into `images/<source>/...` plus `provenance.jsonl` for an addition |
| `qa_batch.py` | Drop duplicates, benchmark leaks and unusable images from a staged batch before it is packed |
| `extract_dataset.py` | Consumer side: verify the shard digests and unpack a repository |
| `benchmark_yolo_lvis.py` | Local YOLO-Worldv2 / YOLOE inference and LVIS federated box AP scoring against a published OV-LVIS dataset |
| `measure_depth_table.py` | Measure Table 3 depth-path parameter counts, FP32 weights and peak VRAM for the released bundles and DA3MONO-LARGE baseline |
| `measure_nondestructive_table.py` | Measure Table 9 frozen-base det/seg parity and folded-vs-unfolded depth adapter differences for the released bundles |
| `common.sh` | Shared data root, budgets and the `omni_run` wrapper |

## Download

```bash
DRY_RUN=1 bash scripts/download_depth_full.sh    # offline estimate
bash scripts/download_depth_full.sh
```

Environment: `OMNI_DATA_HOME` (scripts only: defaults to `./omni-depth-full`; the `omni` CLI defaults to `~/.cache/omni-rfdetr/data`), `MAX_TRANSFER_GB`,
`MAX_STORAGE_GB`, `RESERVE_GB`, `DRY_RUN`.

The held-out benchmarks are fetched first and excluded from the COCO corpus, so a
zero-shot number cannot be trained on by accident.

## Train (no script)

```bash
omni data cache fill --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
    --cache "$OMNI_DATA_HOME/coco-train.cache" --batch-size 16

omni train depth --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
    --cache "$OMNI_DATA_HOME/coco-train.cache" \
    --variant seg-nano --epochs 10 --output runs/depth/coco
```

The prefill labels the directory once, in batched, pooled teacher calls with no student on
the GPU; every epoch is then pure disk reads. Without it, epoch 1 fills the cache inside
the batch sampler, in series with training. Either way the validation split and its
digests are written to `<cache>/splits/` and recorded in `run.json`.

## Benchmark YOLO baselines

`benchmark_yolo_lvis.py` downloads the pretrained YOLO-Worldv2 and YOLOE
weights into `checkpoints/yolo/`, runs Ultralytics inference on the
`lvis-v1-ovd-benchmark` test split, and scores detections with Omni's LVIS
federated box evaluator (`max_dets=300`). It uses multi-label class-aware NMS
at 640 px, `conf=0.001`, NMS IoU 0.7, and the official first-caption LVIS
prompts. Requires the optional `ultralytics` dependency (and its CLIP /
MobileCLIP text encoders, downloaded on first use).

```bash
python scripts/benchmark_yolo_lvis.py --batch 16 --chunk 64
python scripts/benchmark_yolo_lvis.py --models yoloe-v8s --limit-samples 64 --overwrite
```

## Measure depth-table numbers

`measure_depth_table.py` loads the released `omni-rf-detr-nano` and
`omni-rf-detr-large` bundles, removes the prompt head so the measurement is
depth-path only, and counts base + adapter parameters and FP32 weight size. On
CUDA it also reports peak allocated/reserved VRAM for a B=1 depth forward and
prints paste-ready LaTeX rows for Table 3. When the pinned teacher dependencies
are available, it adds the `DA3MONO-LARGE` row and the two-model
`RF-DETR seg-large + DA3MONO-LARGE` baseline (det+seg + teacher depth).

```bash
python scripts/measure_depth_table.py --skip-teacher
python scripts/measure_depth_table.py --device cuda --json-out runs/table3.json
python scripts/measure_depth_table.py --skip-teacher --skip-vram  # counts only, CPU
```

## Measure non-destructive verification rows

`measure_nondestructive_table.py` loads the released `omni-rf-detr-nano` and
`omni-rf-detr-large` bundles together with each bundle's frozen `base.pt`. With
strict fp32 matmul precision it compares frozen `det`/`seg` tensors from the
combined model against the unmodified base model (max abs diff), then compares
depth outputs with folded and unfolded encoder-adapter weights (max abs and
max relative diff) on deterministic inputs.

```bash
python scripts/measure_nondestructive_table.py --json-out runs/table9.json
python scripts/measure_nondestructive_table.py --device cpu --batch-size 1 --num-batches 1
```

## Upload

```bash
HF_TOKEN=hf_... python scripts/upload_depth.py \
    --images /data/frames --cache /data/frames.cache \
    --repo-id you/omni-depth-coco
```

It writes `shard-XXXX.tar` plus `manifest.json`, an `extract_dataset.py`, and a dataset
card, then uploads the folder. The card and the manifest are built from what was packed:
image and cache-entry counts, the cache schema and teacher pins are read from `index.json`,
and the manifest records the packing command.
`--shard-gb` controls shard size, `--dry-run` lists the payload without writing.

**No train/val split is packed.** The artifact is an image directory; the trainer makes the
partition itself when it first scans the images, so there is nothing to keep in step with the
data. `--holdout-fraction` and `--holdout` control it at training time.

**The cache is optional.** `--without-cache` packs images only; the consumer's first epoch
then labels locally. Prefer this for a public release: a shipped cache is only warm when the
consumer extracts to the producer's absolute image root.

**Preview.** `--preview-rows 1000` also writes `preview/dataset-preview.parquet` (evenly
spaced samples, RGB plus an 8-bit depth render) and adds the viewer config to the card, so
the dataset page is browsable without downloading the shards. Depth comes from the packed
cache, or from `--preview-labels <dir>` of `<image-stem>.npz` files when no cache is
shipped; with neither it is RGB only. Requires `pyarrow` (plus `numpy`/`Pillow`). The preview
is a display artifact, never a training target.

**The cache is keyed on the absolute image root.** The packer refuses a cache whose
recorded root does not match `--images`, because every key would miss on the other side.

**Adding to a published pack.** `--add-to <pack>` appends a directory of new images to an
existing images-only pack instead of repacking it:

```bash
HF_TOKEN=hf_... python scripts/upload_depth.py \
    --images /data/more-frames --add-to /data/frames.export --without-cache
```

The new files are written as later `shard-XXXX.tar` names after the highest shard the
manifest already lists; no existing shard is read for packing or rewritten, and only the new
shards, `manifest.json`, the card and `extract_dataset.py` are uploaded. The manifest's
`dataset_files`/`dataset_bytes` are extended and each addition is recorded under `additions`
with its source root and shard names. Files whose `images/<relative>` member name is already
present are skipped, so re-running the same addition is a no-op rather than a duplicate.
`--dry-run` reports the next shard number without writing.

An addition is images-only: `--cache` and `--preview-rows` are refused, because neither can
be built from the new files alone — pack the whole image directory for a cache, and re-cut
the preview the same way. `--add-to` also requires a pack without a shipped cache; `--repo-id`
defaults to the one recorded in the manifest, and a different value is refused.

**`--add-to` reads the whole pack.** Every shard the manifest lists must already be in the
pack directory, because member-name deduplication and the image totals come from walking
them. Download the published pack first (`hf download <repo> --repo-type dataset --local-dir
<pack>`); a missing or resized shard is an error, not a skipped file. Deduplication is by
tar member name only, so content duplicates are the staging gate's job, below.

**Provenance.** `--provenance <batch>/provenance.jsonl --batch <name>` records where each new
file came from. The ledger is copied to `provenance/<name>.jsonl` with the shard each member
landed in, `provenance/index.json` accumulates per-source file counts, bytes and licences,
`manifest.json` gains an `additions` entry with the source summary, and the card gains a
`## Provenance` table. Uploaded with the shards. `--upload-only` retries the last addition's
push without repacking.

**Card text and base sources.** `--description "..."` sets the card's intro paragraph and is
stored in the manifest, so later additions keep it instead of regenerating boilerplate.
`--base-provenance <json>` records the sources already inside a pack that has no per-file
ledger (a pack repacked from an earlier dataset), as
`{"sources": {"<name>": {"versions": [...], "files": N, "bytes": N, "licenses": [...],
"dataset": "owner/repo"}}}`. Both are written to `manifest.json` and rendered on the card;
`--refresh-card --add-to <pack>` re-renders and uploads only `README.md` and `manifest.json`,
so an already-published pack can be relabelled without repacking or re-uploading shards.

### Stage, QA and append

Three steps, because `omni data fetch` writes selection manifests rather than pack members:

```bash
python scripts/stage_batch.py \
    --selection /data/omni/selections/hypersim/hs-100k-01/manifest.json \
    --batch 20261211-hypersim-01 \
    --out /data/stage/20261211-hypersim-01

python scripts/qa_batch.py --stage /data/stage/20261211-hypersim-01 \
    --pack /data/packs/omni-depth-images \
    --benchmark /data/omni/selections/nyuv2/eval-full/manifest.json

python scripts/upload_depth.py --images /data/stage/20261211-hypersim-01/images \
    --add-to /data/packs/omni-depth-images --without-cache \
    --provenance /data/stage/20261211-hypersim-01/provenance.jsonl
```

`stage_batch.py` symlinks images by default (`--copy` to duplicate), so a batch costs
directory entries, not bytes, until it is packed. It refuses samples whose `status` is not
`complete` unless `--allow-incomplete` is passed. Members are named
`images/<source>/<group>/<safe_id><ext>`, so the origin survives extraction even without the
ledger.

`qa_batch.py` is the content gate: exact SHA-256 duplicates (inside the batch, against the
existing pack, against held-out benchmarks), dHash near-duplicates including horizontal
flips (default threshold 5), unreadable images, a 64 px minimum side and a 6.0 aspect limit.
Rejected files are deleted from the batch and their rows dropped from `provenance.jsonl`;
`qa.json` records every reason. Run it with `--dry-run` first when the drop counts matter.

Consumer side:

```bash
hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth
python omni-depth/extract_dataset.py --output /data
omni train depth --images /data/images --cache /data/cache
```

Extraction restores the packed layout: `images/` plus, when a cache was shipped,
`cache/` (including its own `splits/` lists). Extract to the same absolute path the
producer used, or the first epoch re-labels everything. No top-level split is shipped:
the trainer draws the holdout on its first scan and writes it under the cache
(`<cache>/splits/`), and `--split <cache>/splits` reuses that local partition instead
of rescanning.
