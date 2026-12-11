# Full run: download, train, publish

The depth pipeline is three steps. Labelling is not one of them: the DA3 teacher runs
inside training and writes a cache beside the images.

1. **Download** the sources (benchmarks + COCO train).
2. **Train** from the image directory; epoch 1 labels, epochs 2+ read the cache.
3. **Publish** the images and the warm cache to Hugging Face as tar shards.

Use a **400 GB+** volume for the full COCO corpus: ~103 GB of images, ~36 GB of cache
at 504, and staging room for the shard pack.

## 1. Download

```bash
export OMNI_DATA_HOME=/mnt/omni-data
export MAX_STORAGE_GB=250
export RESERVE_GB=25

DRY_RUN=1 bash scripts/download_depth_full.sh   # offline estimate first
bash scripts/download_depth_full.sh
```

The four held-out benchmarks land under `selections/*/heldout-full` and their pixels
under `raw/*`. They are excluded from the COCO train fetch, so a zero-shot number
cannot be trained on by accident.

## 2. Train

```bash
omni train depth \
  --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
  --cache "$OMNI_DATA_HOME/coco-train.cache" \
  --variant seg-nano --epochs 10 \
  --batch-size 4 --accumulation 4 --workers 2 \
  --holdout-fraction 0.05 \
  --output "$OMNI_DATA_HOME/runs/depth/coco"
```

What the first run does:

- scans the directory once and writes `coco-train.cache/splits/{train,val}.txt` plus a
  manifest recording the seed, fraction and list digests;
- fills the cache batch by batch in the main process, one teacher call per snapped
  shape, and trains on each batch as it is filled;
- selects `best_model.pt` on the holdout split — never on a benchmark.

Expect a cold epoch to be teacher-bound. It is not 12 hours: the eval path's 2.4 img/s is
a per-image fp32 latency, while a batched bf16 fill runs at tens of images per second.
Measure once with a 100-image timing run before planning storage time.

`cache-stats.json` records hits, misses, skips and failures. `run.json` records the image
root, the split digests and a digest of every image's `(path, size, mtime)`.

### Variants

`--variant` sets the student grid from the same cache:

| Variant | Input | Cache at 504 is… |
|---|---|---|
| `seg-nano` | 312 | downsampled |
| `seg-large` | 504 | 1:1 on the max side |
| `seg-2xlarge` | 768 | upsampled |

A warm cache serves every size, so a variant sweep costs no new labels. Larger variants
need more VRAM; `--teacher-device cuda:1` keeps the teacher off the student's card.
`--teacher-resolution 630` or `770` is the opt-in if the student is finer than the
teacher.

### Resume

```bash
omni train depth --images ... --cache ... --resume "$OMNI_DATA_HOME/runs/depth/coco" \
  --output "$OMNI_DATA_HOME/runs/depth/coco"
```

Resume must target the original output directory. A different image root or holdout is
refused, because both are in the run identity.

## 3. Evaluate

```bash
omni eval depth --root "$OMNI_DATA_HOME" --output "$OMNI_DATA_HOME/runs/eval/student" \
  --checkpoint "$OMNI_DATA_HOME/runs/depth/coco/checkpoints/best_model/best_model.pt"

omni eval depth --model da3 --root "$OMNI_DATA_HOME" --output "$OMNI_DATA_HOME/runs/eval/teacher"

omni eval compare --student "$OMNI_DATA_HOME/runs/eval/student" \
  --teacher "$OMNI_DATA_HOME/runs/eval/teacher" \
  --output "$OMNI_DATA_HOME/runs/eval/teacher-gap.json"
```

For a wiring smoke test add `--max-images 20` to both evaluation commands; that is a
partial benchmark, explicitly marked, never a score. Evaluation cannot resume and never
overwrites an existing output.

These are **relative-depth** results after per-image ground-truth-assisted inverse-depth
alignment, not metric depth. If any selected sample fails, complete-set metrics are
`null`; successful-only metrics are diagnostic. Do not select or tune checkpoints on
these numbers.

## 4. Publish

```bash
export HF_TOKEN=hf_...

python scripts/upload_depth.py \
  --images "$OMNI_DATA_HOME/raw/coco/2017/train2017" \
  --cache  "$OMNI_DATA_HOME/coco-train.cache" \
  --repo-id you/omni-depth-coco \
  --shard-gb 2
```

It writes `shard-XXXX.tar`, `manifest.json` with each shard's size, SHA-256 and the packing
command, a copy of `extract_dataset.py` and a dataset card, then uploads the folder. The
card reports the packed counts, cache schema and teacher pins it reads from the cache's
`index.json`, so it cannot drift from the shards beside it; its split row states that no
split is shipped (the trainer partitions the directory at first scan). Repositories are
created public; pass `--private` to stage a private copy.

**Ship images only unless the cache will actually be warm.** `--without-cache` packs pixels
only; every consumer labels locally on epoch 1 and makes its own partition, since the packer
ships no train/val split. `--preview-rows 1000` adds a browsable
`preview/dataset-preview.parquet` (RGB + rendered depth) and the viewer config on the card;
add `--preview-labels <old collection train/depth dir>` if there is no cache to render from.

Re-publishing over an existing repository does not delete its old files: remove the previous
layout first (e.g. the old `shards/dataset-*.tar` of the collection-format pack) or publish
to a fresh repo id, then verify the tree and a round-trip extract before announcing it.

**Growing a pack later.** Adding images to an already published images-only pack does not
need a repack: `--add-to <pack>` writes the new files as later shards and appends them to
`manifest.json`, so only the new shards are uploaded. See
[scripts/README.md](../../../scripts/README.md#upload) for the flags it refuses and why.

Two things to know before publishing:

- **The cache is keyed on the absolute image root.** The packer refuses a cache whose
  recorded root differs from `--images`, because every key would miss for the consumer.
  Publish the pair only if the consumer can mount the images at the same path.
- **Image rights.** COCO annotations are CC BY 4.0 but the images keep their per-image
  Flickr licences. Review redistribution before publishing pixels.

Consumer side:

```bash
hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth
python omni-depth/extract_dataset.py --output /mnt/omni-data
omni train depth --images /mnt/omni-data/images --cache /mnt/omni-data/cache --dry-run
```

The extractor verifies every shard's size and SHA-256 before writing anything, so a
truncated download fails instead of producing a partial dataset. Extract to the
producer's absolute image path to reuse the cache without re-labelling.

## 5. Running on a pod

The scripts are plain shell, so wrap them yourself:

```bash
export OMNI_DATA_HOME=/workspace/omni-data
tmux new -s build 'bash scripts/download_depth_full.sh 2>&1 | tee /workspace/logs/download.log'
tmux new -s train 'omni train depth --images ... --cache ... 2>&1 | tee /workspace/logs/train.log'
```

Upload from the pod with `HF_TOKEN` set, then stop the pod with `runpodctl`. A pod cannot
safely delete the network volume it mounts; switch out first, and remember the volume
bills monthly until removed.
