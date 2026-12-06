# Scripts

Operator entry points for the long-running data and training workflows. The
data and training scripts call the `omni` CLI, so install the package first
(`environment.yml` for CUDA, `environment-cpu.yml` for CPU) and confirm
`omni --help` works. Deeper protocol notes live in
[`data/README.md`](../src/omni/data/README.md),
[`depth/README.md`](../src/omni/depth/README.md),
[`depth/training/README.md`](../src/omni/depth/training/README.md) and
[`zero_shot/README.md`](../src/omni/zero_shot/README.md); the complete depth
run is specified in
[`FULL_RUN.md`](../src/omni/depth/training/FULL_RUN.md).

Run scripts with `bash scripts/<name>.sh` from anywhere in the repository, or
`python3 scripts/<name>.py`. They resolve the repository root themselves.

| Script | Purpose | Compute | Downloads |
|---|---|---|---|
| `download_depth_full.sh` | Full COCO depth dataset with DA3 pseudo-labels, verify, shard pack, public HF upload | CUDA (hard-coded `--device cuda`) | COCO train + 4 benchmarks |
| `download_zero_shot_full.sh` | Zero-shot detection dataset: COCO base + bounded Open Images novel split | CPU | COCO train + Open Images |
| `train_depth.sh` | Adapt the depth head on the published depth dataset | `cuda` by default | No |
| `train_zero_shot.sh` | Adapt the detection prompt head on the published zero-shot dataset | `auto` (CUDA when present) | No |
| `pack_depth_dataset.py` | Pack a copy dataset into verified tar shards for public publication | CPU | No |
| `upload_depth_labels.py` | Publish depth labels, a copy dataset, or a shard pack to Hugging Face (public by default) | CPU | No |
| `verify_depth_upload.py` | Check a Hugging Face repo against the local upload manifest | CPU | No |
| `extract_dataset.py` | Verify and extract a published shard pack (standalone, standard library only) | CPU | No |
| `make_depth_preview.py` | Write a small Parquet preview and the matching README so the Hugging Face viewer can browse a shard pack | CPU | No |
| `runpod-job.sh` | Run any command on a pod, verify the upload, then release the pod | Per command | Per command |
| `common.sh` | Shared defaults; sourced by the shell scripts, never run directly | - | - |

## Shared settings

`common.sh` is sourced by the shell scripts. Export these before running if the
defaults do not fit. All shell scripts use `OMNI_DATA_HOME` and `DRY_RUN`; the
download scripts also use the budget caps.

| Variable | Default | Meaning |
|---|---|---|
| `OMNI_DATA_HOME` | `<repo>/omni-depth-full` | Data root for `raw/`, `selections/`, `labels/`, `datasets/` and `runs/`. The `omni` CLI's own default is `~/.cache/omni-rfdetr/data`, so set this explicitly if you rely on the CLI elsewhere. |
| `MAX_TRANSFER_GB` | `100` | Per-`fetch` transfer cap. |
| `MAX_STORAGE_GB` | `250` | Total data-root cap. It is a ceiling, not a reservation. Raise it to about `300` for a full copy publication. |
| `RESERVE_GB` | `10` | Free filesystem space kept unused. |
| `DRY_RUN` | `0` | `1` appends `--dry-run` to every `omni` call. Preflight only: it does not prove a full run will succeed. |

```bash
export OMNI_DATA_HOME=/mnt/omni-data
export MAX_STORAGE_GB=300 RESERVE_GB=25
```

`omni data fetch` downloads require `--accept-terms`; the scripts pass it for
you. Fetch dry runs are offline estimates, not total transfer or storage bounds.

## download_depth_full.sh

Builds the complete depth dataset: fetches the four held-out benchmarks, then
the full COCO train split without those benchmark image keys, runs DA3
inference (`--auto-label`), publishes the dataset, verifies every recorded
artifact, and optionally uploads it.

```bash
# Local symlink dataset (default).
bash scripts/download_depth_full.sh

# Self-contained copy, packed as tar shards, then uploaded publicly.
STORAGE=copy HF_REPO_ID=hinsonan/omni-depth-coco \
  HF_TOKEN=hf_... bash scripts/download_depth_full.sh

# Rehearse the flow without network or writes.
DRY_RUN=1 bash scripts/download_depth_full.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `coco-depth-full` | Published dataset and label-set name. |
| `STORAGE` | `symlink` | `symlink` links into `raw/` and `labels/`; `copy` embeds images and labels in the dataset. |
| `UPLOAD_LAYOUT` | `shards` for `copy`, `labels` for `symlink` | `shards` builds and uploads the tar-shard pack (recommended); `dataset` uploads the raw copy directory (~236k files); `labels` uploads labels and metadata only. |
| `PACK_DIR` | `$OMNI_DATA_HOME/exports/$DATASET` | Shard pack directory for `UPLOAD_LAYOUT=shards`. |
| `SHARD_GB` | `2` | Approximate size of one tar shard. |
| `DEDUPE_EXACT` | `1` | `1` passes `--dedupe-exact`: official COCO repeats a few images byte-for-byte, so the lowest image key of each identical pair is kept and the rest are listed in `report.json`. `0` stops at the first duplicate instead. |
| `HF_REPO_ID` | unset | Target dataset repo. Upload happens only when set. |
| `HF_TOKEN` | unset | Write-scoped Hugging Face token; required with `HF_REPO_ID`. |
| `HF_PRIVATE` | `0` | `0` creates a public repo. `1` creates it private; it does not change an existing repo's visibility. |

Outputs: `labels/depth/$DATASET/`, `datasets/depth/$DATASET/` (with
`DATACARD.md`, `dataset.json`, `_omni_assets.json`), selections under
`selections/`. The script runs `omni data verify` before any upload.

Budget: a symlink data root is about 103 GB; a copy adds about 88 GB, so a copy
run peaks near 190 GB and wants a 300 GB+ volume. Building the shard pack adds
another ~88 GB of tar files, so the full public path peaks near 279 GB: use a
**400 GB+** volume. Labels alone are about 69 GB at 585 KB each. The GPU
labeling step is the only part that needs CUDA; the script hard-codes
`--device cuda`. The packer refuses to start when free space is below the
dataset size plus `RESERVE_GB`.

Dry runs on a fresh root skip the prepare step, because `data fetch --dry-run`
writes no selection manifests. Build a small real dataset to test wiring.

## download_zero_shot_full.sh

Publishes a zero-shot detection dataset and audits it for leakage. No GPU and
no DA3 labels are involved.

```bash
bash scripts/download_zero_shot_full.sh

NOVEL_IMAGES=20000 DATASET=zsd-coco-20k \
  bash scripts/download_zero_shot_full.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `NOVEL_IMAGES` | `5000` | Open Images novel-class image cap. A full Open Images pull is far larger. |
| `DATASET` | `zsd-coco-full` | Published dataset name under `datasets/detection/`. |
| `HELD_OUT` | unset | Registry JSON of held-out classes that base and validation must not contain; passed to prepare and audit. |

Outputs: `datasets/detection/$DATASET/`. The script fetches full COCO train as
`coco/zsd-base-full`, Open Images as `openimages/zsd-novel-$NOVEL_IMAGES`,
publishes with a 10% validation split, then runs `omni data audit`.

## train_depth.sh

Trains the depth head on a published depth dataset. It always runs
`omni train depth --dry-run` first, then the real run.

```bash
bash scripts/train_depth.sh

DATASET=coco-depth-full-copy EPOCHS=10 DEVICE=cuda OUTPUT=runs/depth/copy \
  bash scripts/train_depth.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `coco-depth-full` | Dataset under `datasets/depth/` to train on. |
| `VARIANT` | `seg-nano` | RF-DETR variant. |
| `EPOCHS` | `20` | Epoch horizon. |
| `BATCH_SIZE` | `4` | Per-step batch. |
| `ACCUMULATION` | `4` | Gradient accumulation steps. |
| `DEVICE` | `cuda` | `cuda` or `cpu`. |
| `OUTPUT` | `$OMNI_DATA_HOME/runs/depth/$DATASET` | Run directory. |

Prints `$OUTPUT/depth_head.pt` at the end. Checkpoint selection uses collection
validation only; do not tune on the held-out benchmarks.

## train_zero_shot.sh

Trains the detection prompt head on a published zero-shot dataset.

```bash
bash scripts/train_zero_shot.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `DATASET` | `zsd-coco-full` | Dataset under `datasets/detection/` to train on. |
| `VARIANT` | `seg-nano` | RF-DETR variant. |
| `EPOCHS` | `10` | Epoch horizon. |
| `BATCH_SIZE` | `8` | Per-step batch. |
| `OUTPUT` | `$OMNI_DATA_HOME/runs/detection/$DATASET` | Run directory. |

Also runs a dry run first and prints `$OUTPUT/detection_head.pt`. The CLI
resolves `--device auto`, so it uses CUDA when available and falls back to CPU
(slow for a full run).

## pack_depth_dataset.py

Turns a published dataset into the public-release pack: verified tar shards plus
a manifest, an extractor, a README and `.gitattributes`. This is what keeps the
repository inside Hugging Face's limits: ~50 files instead of ~236k, with no
folder above 10k entries.

A `--storage symlink` dataset is packed too: the packer resolves the links, so
the archive carries the real bytes, and it rewrites `dataset.json`,
`_omni_assets.json` and `DATACARD.md` to record `storage: "copy"` with fresh
digests. That makes packing a verified symlink publication the cheapest route to
a public repository — one read and one write instead of republishing a copy
first. The result is byte-identical to packing a dataset prepared with
`--storage copy`.

```bash
export OMNI_DATA_HOME=/mnt/omni-data
python3 scripts/pack_depth_dataset.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --repo-id hinsonan/omni-depth-coco \
  --output "$OMNI_DATA_HOME/exports/coco-depth-full" \
  --shard-gb 2
```

| Flag | Default | Meaning |
|---|---|---|
| `--name` | required | Dataset under `datasets/depth/`, symlink or copy. |
| `--repo-id` | required | Repository ID used in the generated README commands. |
| `--root` | `$OMNI_DATA_HOME` or `./omni-depth-full` | Omni data root. |
| `--output` | `<root>/exports/<name>` | Pack directory; must be empty unless `--force`. |
| `--shard-gb` | `2` | Approximate bytes per tar shard. |
| `--reserve-gb` | `10` | Free space kept unused on the destination filesystem. |
| `--force` | off | Replace an existing pack directory. |
| `--dry-run` | off | Print the shard plan; write nothing. |

The dataset must be a complete publication; the packer validates its metadata
the same way the uploader does. Run `omni data verify --root "$OMNI_DATA_HOME"`
first (the full script does) so the pack is built from checksum-verified files.
Packing a symlink dataset does not skip verification — it reuses it, because the
receipt already records the digest of every asset.
Shards are written deterministically (sorted paths, zero mtime/uid/gid, mode
0644) and hashed while writing, so the manifest digest is the hash of the bytes
that were written.

Pack contents:

```text
README.md               dataset card plus download/extract commands
manifest.json           shard paths, sizes, SHA-256 and file counts
extract_dataset.py      standalone extractor (copied from this folder)
.gitattributes          *.tar is Git LFS
shards/dataset-000.tar  dataset-relative files, sorted by path
```

Peak disk use is the source dataset plus the pack. Packing a symlink dataset
adds only the pack (~88 GB for a full COCO copy) instead of an intermediate
copy dataset, which is why a 400 GB volume is comfortable rather than tight.

The pack's README records the full repository and dataset trees. It never
advertises symlink storage: a symlinked publication is flipped to
`storage: "copy"` before the page is written, matching the archived documents.

## make_depth_preview.py

Hugging Face's dataset viewer only indexes Parquet, JSON/CSV and WebDataset, so
a tar-shard pack is not browsable on its own. This script adds the smallest
thing that makes the dataset page work: the first 1,000 samples as
`preview/dataset-preview.parquet`, plus a regenerated `README.md` whose YAML
`configs:` block points the viewer at that file and whose Preview section says
what it is and is not.

```bash
python3 scripts/make_depth_preview.py \
  --pack-dir "$OMNI_DATA_HOME/exports/coco-depth-full" --rows 1000

hf upload you/omni-depth-coco "$OMNI_DATA_HOME/exports/coco-depth-full/preview" \
  preview --repo-type dataset
hf upload you/omni-depth-coco "$OMNI_DATA_HOME/exports/coco-depth-full/README.md" \
  README.md --repo-type dataset
```

Columns: `key`, `split`, `image` (the published JPEG, unchanged), `depth` (an
8-bit inferno render of `inverse_depth` through `valid_mask`, black where the
teacher had no supervision) and `depth_valid_fraction`.

- Requires `pip install datasets pyarrow`; `matplotlib` supplies the inferno
  ramp and the render falls back to grayscale without it.
- The preview is a display artifact. Training targets stay the float `.npz`
  files in the shards; the PNG is lossy and not normalized like the label.
- It covers the first samples of one split only. The README states the
  percentage (about 0.85% of a full COCO copy) and that benchmarks are excluded.
- The scan pairs images with labels across shards, so keep at least the first
  shard and the shard where `train/depth/` starts in the pack directory.
- A later `pack_depth_dataset.py` run rewrites `README.md`; re-run this script
  afterwards, or the page loses its viewer configuration.
- Once added, the preview is uploaded with the pack and checked like any other
  file. `verify_depth_upload.py` only reports expected files that are missing, so
  extra repository files pass.

## upload_depth_labels.py

Publishes a depth dataset to a Hugging Face dataset repository. Requires
`HF_TOKEN` with write access. Uploads are resumable: files already in the repo
are skipped.

### Public publication

Public is the default. New repositories are created public; omit `--private`
and leave `HF_PRIVATE` unset for a public release. For this project the target
is `hinsonan/omni-depth-coco` (substitute your own namespace).

```bash
export HF_REPO_ID=hinsonan/omni-depth-coco
export HF_TOKEN=hf_...            # write token

# Recommended for a copy dataset: pack, then upload ~50 files.
python3 scripts/pack_depth_dataset.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full --repo-id "$HF_REPO_ID"
python3 scripts/upload_depth_labels.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --repo-id "$HF_REPO_ID" --layout shards

# Label-only publication (labels, manifests and metadata).
python3 scripts/upload_depth_labels.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --repo-id "$HF_REPO_ID" --layout labels
```

The raw `--layout dataset` tree is still available for a private or temporary
repo, but it uploads ~236k files (above the 100k recommendation) and is not the
public path:

```bash
python3 scripts/upload_depth_labels.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --repo-id "$HF_REPO_ID" --layout dataset
```

Before publishing publicly:

- **Visibility is fixed at creation.** `create_repo(exist_ok=True)` does not
  flip an existing private repo. Change it in the repository settings, or use
  a new name.
- **Public storage is still a quota.** A Free account's public storage is
  best-effort with no published cap; PRO includes up to 10 TB. The dataset is
  about 88 GB and counts against it. Check usage under your account billing
  settings.
- **The shard layout fits the file limits.** ~50 files, no folder above 10k
  entries, and each shard is far below the recommended file-size ceiling. The
  raw `dataset` layout is the one that exceeds them. The labels-only layout is
  smaller but still has about 118k `.npz` files in one folder, so treat it as a
  rebuild source rather than the primary public artifact.
- **Image rights.** COCO annotations are CC BY 4.0, but images keep their
  per-image Flickr licences. The labels-only layout avoids redistributing the
  images. The generated `README.md`/`DATACARD.md` provides the required dataset
  card.

To stage a private copy first, pass `--private` (or `HF_PRIVATE=1` in
`download_depth_full.sh`); private storage is 100 GB on a Free account. Making
it public later is a settings change, not a re-upload. Both a dry run and a real
upload print `Repository: <id> (public|private)`, so the visibility is explicit
before anything is created.

```bash
# Inspect selection, sizes and commit plan without uploading.
python3 scripts/upload_depth_labels.py --root "$OMNI_DATA_HOME" \
  --name coco-depth-full --repo-id "$HF_REPO_ID" \
  --layout shards --dry-run
```

| Flag | Default | Meaning |
|---|---|---|
| `--name` | required | Depth label set and dataset name. |
| `--repo-id` | required | `user/repo` dataset repository. |
| `--root` | `$OMNI_DATA_HOME` or `./omni-depth-full` | Omni data root. |
| `--layout` | `labels` | `shards` uploads a pack as the repo root (recommended); `labels` uploads labels, manifests and metadata; `dataset` uploads the raw `--storage copy` directory. |
| `--pack-dir` | `<root>/exports/<name>` | Pack directory for `--layout shards`. |
| `--private` | off | Create the repo private instead of public. It does not change an existing repo. |
| `--batch-gb` | `0.9` | Approximate bytes per commit; a single larger file (a shard) is uploaded alone. |
| `--max-files-per-commit` | `1500` | Files per commit. |
| `--num-threads` | `8` | Concurrent upload threads per commit. |
| `--no-readme` | off | Do not generate a root `README.md` for `--layout dataset`. |
| `--dry-run` | off | List the plan; upload nothing. |

`--layout shards` validates `manifest.json`, the extractor, the README and every
shard's recorded size before uploading; the pack's own `README.md` is used, so
no README is generated. `--layout dataset` refuses symlinked datasets and
generates `README.md` from `DATACARD.md` when the repo has none. `--layout
labels` uploads the label set and metadata without images.

Verify after any upload with `verify_depth_upload.py`; visibility does not change
what is uploaded, only who can read it.

## verify_depth_upload.py

Confirms that a Hugging Face repository contains every file the uploader would
have sent. It reuses the uploader's path selection, so all layouts agree, and
it spot-checks remote sizes to catch truncated objects.

```bash
HF_TOKEN=hf_... python3 scripts/verify_depth_upload.py \
  --root "$OMNI_DATA_HOME" --name coco-depth-full \
  --repo-id hinsonan/omni-depth-coco --layout auto
```

| Flag | Default | Meaning |
|---|---|---|
| `--name` | required | Dataset name to verify. |
| `--repo-id` | required | Dataset repository to check. |
| `--root` | `$OMNI_DATA_HOME` or `./omni-depth-full` | Local data root. |
| `--layout` | `auto` | `auto` prefers a shard pack, then `dataset.json` (copy → `dataset`, symlink → `labels`); or force `shards`/`labels`/`dataset`. |
| `--pack-dir` | `<root>/exports/<name>` | Pack directory for `--layout shards`. |
| `--attempts` | `30` | Repository listings before failing. |
| `--delay` | `10` | Seconds between listings. |

Exit status 0 means every expected path is present (and the sampled sizes
match); 1 means the upload is incomplete or unreadable. A shard pack has only a
handful of files, so every shard's remote size is checked. `HF_TOKEN` must be
able to read the repo, which includes private repos owned by the token.

## extract_dataset.py

Standalone consumer-side extractor. It verifies every shard's size and SHA-256
from `manifest.json` before writing, rejects archive paths that escape the
output directory, and rejects links and devices. It uses only the standard
library, so it runs anywhere Python does; the shard pack ships its own copy.

```bash
hf download hinsonan/omni-depth-coco --repo-type dataset --local-dir omni-depth-coco
python omni-depth-coco/extract_dataset.py --output coco-depth-full
omni train depth --collection coco-depth-full --dry-run
```

| Flag | Default | Meaning |
|---|---|---|
| `--manifest` | `manifest.json` beside the script | Pack manifest. |
| `--output` | dataset name from the manifest | Extraction directory. |
| `--force` | off | Extract over a non-empty output directory. |
| `--verify-only` | off | Check the shards without extracting. |

Extraction is refused on a checksum or size mismatch, so a truncated download
fails before any partial dataset is used. Re-run `hf download` to resume the
missing shard, then extract again.

## runpod-job.sh

Runs one command on a Runpod pod, waits for the Hugging Face upload to verify,
then removes the pod. It is a thin supervisor, so use it with any script or
pipeline above. Run it under `tmux` or `nohup`: removing the pod ends the SSH
session, and a disconnect otherwise kills the job.

```bash
export OMNI_DATA_HOME=/workspace/omni-data
export HF_TOKEN=hf_... HF_REPO_ID=hinsonan/omni-depth-coco
export RUNPOD_API_KEY=...        # lets the pod remove itself

# Whole depth pipeline.
tmux new -s build 'bash scripts/runpod-job.sh bash scripts/download_depth_full.sh'

# Upload only, then verify and release. --package builds the shard pack if needed.
tmux new -s upload 'bash scripts/runpod-job.sh --upload-only --package'

# Any other command or pipeline.
bash scripts/runpod-job.sh -- bash -c './step-one.sh && ./step-two.sh'

# Labeling-only pod: release without an upload check.
VERIFY=none bash scripts/runpod-job.sh omni data prepare depth ...
```

Options:

| Flag | Effect |
|---|---|
| `--name NAME` | Log and marker name (default `job-<UTC timestamp>`). |
| `--upload-only` | Run `upload_depth_labels.py` for `VERIFY_NAME` and `VERIFY_LAYOUT`, then verify and release. |
| `--package` | With `--upload-only`, build the shard pack first (or reuse an existing one) and upload `--layout shards`. |
| `--no-terminate` | Same as `SELF_TERMINATE=0`; leave the pod running. |
| `--stop` | Same as `POD_ACTION=stop`; stop instead of remove. |

| Variable | Default | Meaning |
|---|---|---|
| `HF_REPO_ID` | unset | Repo to verify (via `VERIFY_REPO_ID`). |
| `HF_TOKEN` | unset | Token for the upload and the verifier. |
| `HF_PRIVATE` | `0` | `0` creates a public repo in `--upload-only` mode; `1` passes `--private` instead. |
| `VERIFY` | `strict` | `none` releases after a successful job without checking Hugging Face. |
| `VERIFY_NAME` | `$DATASET` or `coco-depth-full` | Dataset name to verify. |
| `VERIFY_REPO_ID` | `$HF_REPO_ID` | Repo to verify. |
| `VERIFY_ROOT` | `$OMNI_DATA_HOME` | Data root to verify. |
| `VERIFY_LAYOUT` | `auto` | `auto` prefers a shard pack, then a copy dataset (`shards`), then `labels`; or force `shards`/`labels`/`dataset`. |
| `VERIFY_ATTEMPTS` | `30` | Listings before failing. |
| `VERIFY_DELAY` | `10` | Seconds between listings. |
| `PACK_DIR` | `$VERIFY_ROOT/exports/$VERIFY_NAME` | Shard pack directory. |
| `SHARD_GB` | `2` | Target shard size for `--package`. |
| `SELF_TERMINATE` | `1` | `0` leaves the pod running. |
| `POD_ACTION` | `remove` | `remove`, `stop` or `none`. |
| `JOB_NAME` | `job-<UTC timestamp>` | Log file and `.complete` marker name. |
| `JOB_LOG_DIR` | `/workspace/logs` | Log directory; falls back to `./.runpod-logs`. |
| `RUNPODCTL` | `runpodctl` | Binary used to release the pod. |
| `DRY_RUN` | `0` | `1` skips verification and release. |

Behaviour:

- Every run appends to `<JOB_LOG_DIR>/<job>.log`.
- Success (and a verified upload, unless `VERIFY=none`) writes
  `<job>.complete` and runs `runpodctl pod remove "$RUNPOD_POD_ID"`.
- Job failure or unverified upload: leaves the pod running and exits non-zero,
  so you can inspect the log and rerun the upload.
- `--upload-only --package` packs the dataset with `pack_depth_dataset.py`
  (reusing an existing pack at `PACK_DIR`) and uploads `--layout shards`. Either
  storage mode works: the packer resolves a symlink publication.
- The network volume is never deleted from inside the pod. Remove it after
  confirming the repo:
  ```bash
  runpodctl network-volume list
  runpodctl network-volume delete <volume-id>
  ```
- Preflight fails before the long job starts when self-release is enabled and
  `RUNPOD_POD_ID`, `RUNPOD_API_KEY` or `runpodctl` is missing, and when
  `HF_TOKEN`/`HF_REPO_ID` are missing while `VERIFY=strict`. Pass
  `--no-terminate` when running outside a pod. Do not use `--stop-after` or
  `--terminate-after`: the backend never enforced them and they were removed.

## Root-level workflow

`run-openimages-v7.sh` sits at the repository root, not in this folder. It is a
plain, edited-in-place pilot pipeline for COCO + Open Images depth and
few-shot detection datasets; it hard-codes `OMNI_DATA_HOME` and its own
dataset names. Read it before running it and set your own paths and sizes.
