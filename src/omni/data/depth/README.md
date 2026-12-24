# `omni.data.depth`

Depth data preparation: DA3 teacher pseudo-labeling, content-addressed teacher
caching, image-directory split indexing, and immutable depth collection
publication.

## Contents

- [Modules](#modules)
- [Dependency rules](#dependency-rules)

## Modules

- `label_config.py`: Torch-free `LabelConfig` recipe and pinned DA3 teacher
  identity (`TEACHER`, `MODEL_REVISION`, `CODE_REVISION`, `INSTALL_SOURCE`).
- `teacher.py`: DA3 teacher wrapper and image preparation (imports torch).
- `label_session.py`, `pseudo_labels.py`: Resumable DA3 pseudo-label generation
  for `omni data label-depth`.
- `teacher_cache.py`, `cache_fill.py`: Content-addressed in-training teacher
  cache and batched prefill (`omni data cache fill|status|verify|prune`).
- `image_source.py`, `splits.py`: Torch-free image-directory scanning,
  deterministic train/val splitting, binary `rows.idx` stat index, and
  run-local `split-rows.json` snapshots behind `omni train depth --images`.
- `collection_rows.py`, `collection.py`, `prepare.py`: Depth dataset validation,
  row joining, publication, and `omni data prepare depth` CLI.

## Dependency rules

- May import shared root modules (`omni.data.subset`, `omni.data.layout`,
  `omni.data.datacard`, `omni.data.sources`) and `omni.core`.
- Must not import `omni.data.detection`.
