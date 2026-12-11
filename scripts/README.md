# Scripts

Two jobs only: **download** a dataset, and **upload** one to Hugging Face. Labelling is
no longer a script — the DA3 teacher runs inside `omni train depth --images` and writes
its cache beside the images.

| Script | What it does |
|---|---|
| `download_depth_full.sh` | Fetch the four held-out benchmarks and the full COCO train split into `$OMNI_DATA_HOME/raw` |
| `download_zero_shot_full.sh` | Fetch the zero-shot detection corpus (COCO base + bounded Open Images novel set) and publish it |
| `upload_depth.py` | Pack an image directory and its teacher cache into tar shards and push them to the Hub |
| `extract_dataset.py` | Consumer side: verify the shard digests and unpack a repository |
| `common.sh` | Shared data root, budgets and the `omni_run` wrapper |

## Download

```bash
DRY_RUN=1 bash scripts/download_depth_full.sh    # offline estimate
bash scripts/download_depth_full.sh
```

Environment: `OMNI_DATA_HOME` (default `./omni-depth-full`), `MAX_TRANSFER_GB`,
`MAX_STORAGE_GB`, `RESERVE_GB`, `DRY_RUN`.

The held-out benchmarks are fetched first and excluded from the COCO corpus, so a
zero-shot number cannot be trained on by accident.

## Train (no script)

```bash
omni train depth --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
    --cache "$OMNI_DATA_HOME/coco-train.cache" \
    --variant seg-nano --epochs 10 --output runs/depth/coco
```

Epoch 1 runs the teacher and fills the cache; epochs 2+ are pure disk reads. The
validation split and its digests are written to `<cache>/splits/` and recorded in
`run.json`.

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
