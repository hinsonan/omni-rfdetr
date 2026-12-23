#!/usr/bin/env python3
"""Pack a formatted Omni dataset (all splits) into tar shards and push to Hugging Face.

Works with any published Omni dataset directory containing ``dataset.json``
(OV-LVIS v1, zero-shot/few-shot detection, standard COCO, or depth collections).
Relative symlinks inside the published directory are dereferenced into regular
files inside ``shard-XXXX.tar``, making the archive self-contained.

Because full datasets (such as LVIS v1 or COCO) are large and packed into tar
shards, ``--preview-rows`` writes a small, evenly sampled Parquet preview per
split (``preview/<split>.parquet``) with Hugging Face image metadata and a
``configs: preview`` YAML block in ``README.md``. That gives the Hugging Face
Dataset Viewer a browsable preview across ``train``, ``valid``, and ``test``
without uploading uncompressed images or exceeding viewer limits.

Usage:
    HF_TOKEN=hf_... python scripts/upload_dataset.py \\
        --dataset ~/.cache/omni-rfdetr/data/datasets/detection/lvis-v1-ovd \\
        --repo-id you/omni-lvis-v1-ovd

    # Stage locally without uploading (or dry-run first):
    python scripts/upload_dataset.py --dataset datasets/detection/lvis-v1-ovd --dry-run
    python scripts/upload_dataset.py --dataset datasets/detection/lvis-v1-ovd \\
        --repo-id you/omni-lvis-v1-ovd --preview-rows 200 --no-upload

Consumer side:
    hf download you/omni-lvis-v1-ovd --repo-type dataset --local-dir lvis-v1-ovd
    python lvis-v1-ovd/extract_dataset.py --output /data/lvis-v1-ovd
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import sys
import tarfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Read size for hashing and copying.
CHUNK = 1024 * 1024
#: Directories and suffixes that never belong in a published shard.
SKIP_NAMES = {"__pycache__", "tmp"}
SKIP_SUFFIXES = (".lock", ".tmp", ".pyc")


def main(argv: list[str] | None = None) -> int:
    """Run the dataset packer and optional Hugging Face upload.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    if args.preview_rows < 0:
        raise SystemExit("--preview-rows must not be negative.")
    dataset_dir = args.dataset.expanduser().resolve()
    dataset_json = dataset_dir / "dataset.json"
    if not dataset_json.is_file():
        raise SystemExit(f"Not a published Omni dataset (missing dataset.json): {dataset_dir}")

    dataset_doc = json.loads(dataset_json.read_text(encoding="utf-8"))
    files = list(_iter_dataset_files(dataset_dir))
    if not files:
        raise SystemExit(f"Nothing to pack under {dataset_dir}.")

    total_bytes = sum(size for _rel, size, _path in files)
    splits = _discover_splits(dataset_dir, dataset_doc)
    task = dataset_doc.get("task", "unknown")
    name = dataset_doc.get("name", dataset_dir.name)
    print(f"Dataset: {dataset_dir} ({task} / {name})")
    print(f"Splits: {', '.join(splits) if splits else 'none'}")
    print(f"Payload: {len(files)} file(s), {total_bytes / 2**30:.2f} GiB")

    if args.dry_run:
        for rel, size, _path in files[:10]:
            print(f"  {rel} ({size / 1024:.0f} KiB)")
        if len(files) > 10:
            print(f"  ... {len(files) - 10} more")
        if args.preview_rows > 0 and splits:
            print(f"Would write up to {args.preview_rows} preview row(s) per split ({', '.join(splits)}).")
        print(f"Would write shards to {_staging_path(args, dataset_dir)} and upload to {args.repo_id}.")
        return 0

    staging = _prepare_staging(args, dataset_dir)
    shards = _write_shards(files, staging, args.shard_gb)
    preview = _write_previews(dataset_dir, dataset_doc, splits, staging, args.preview_rows) if args.preview_rows else {}

    manifest = {
        "schema": 1,
        "kind": "omni-dataset-shards",
        "name": args.repo_id.split("/")[-1] if args.repo_id else dataset_dir.name,
        "repo_id": args.repo_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": shlex.join(sys.argv if argv is None else ["upload_dataset.py", *argv]),
        "task": dataset_doc.get("task"),
        "dataset_name": dataset_doc.get("name", dataset_dir.name),
        "splits": splits,
        "dataset_files": len(files),
        "dataset_bytes": total_bytes,
        "shards": shards,
        "preview": preview,
        "description": args.description or "",
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _copy_extractor(staging)
    (staging / "README.md").write_text(
        _readme(args.repo_id or manifest["name"], dataset_doc, manifest, preview),
        encoding="utf-8",
    )
    print(f"Staged {len(shards)} shard(s) in {staging}")

    if args.no_upload:
        return 0
    if not args.repo_id:
        raise SystemExit("--repo-id is required unless --no-upload or --dry-run is passed.")
    _upload(staging, args.repo_id, args.private)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Published Omni dataset directory.")
    parser.add_argument("--repo-id", default="", help="Hugging Face dataset repository (owner/name).")
    parser.add_argument("--out", type=Path, default=None, help="Staging directory (default: <dataset>.export).")
    parser.add_argument("--shard-gb", type=float, default=4.0, help="Target shard size in GiB (default: 4.0).")
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=200,
        help="Max preview rows per split for the HF Dataset Viewer (0 disables; default: 200).",
    )
    parser.add_argument("--description", default="", help="Optional intro paragraph for README.md.")
    parser.add_argument("--private", action="store_true", help="Create the Hugging Face repository as private.")
    parser.add_argument("--no-upload", action="store_true", help="Stage shards and preview locally without uploading.")
    parser.add_argument("--dry-run", action="store_true", help="Print payload summary without writing files.")
    return parser.parse_args(argv)


def _staging_path(args: argparse.Namespace, dataset_dir: Path) -> Path:
    """Return the staging directory path."""
    if args.out is not None:
        return args.out.expanduser().resolve()
    return dataset_dir.parent / f"{dataset_dir.name}.export"


def _prepare_staging(args: argparse.Namespace, dataset_dir: Path) -> Path:
    """Create a fresh staging directory."""
    staging = _staging_path(args, dataset_dir)
    if staging.exists() and any(staging.iterdir()):
        raise SystemExit(f"Staging directory is not empty: {staging} (pass a fresh --out or remove it).")
    staging.mkdir(parents=True, exist_ok=True)
    return staging


def _iter_dataset_files(dataset_dir: Path) -> Iterator[tuple[str, int, Path]]:
    """Yield ``(relative_posix_path, byte_size, resolved_path)`` for every file in ``dataset_dir``."""
    for root, dirs, filenames in os.walk(dataset_dir, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in SKIP_NAMES)
        root_path = Path(root)
        for filename in sorted(filenames):
            if filename.endswith(SKIP_SUFFIXES):
                continue
            entry = root_path / filename
            resolved = entry.resolve()
            if not resolved.is_file():
                raise SystemExit(f"Broken or non-file symlink in dataset: {entry} -> {resolved}")
            rel = entry.relative_to(dataset_dir).as_posix()
            yield rel, resolved.stat().st_size, resolved


def _discover_splits(dataset_dir: Path, dataset_doc: dict[str, Any]) -> list[str]:
    """Return the ordered list of published split names."""
    partitions = dataset_doc.get("partitions")
    if isinstance(partitions, dict) and partitions:
        return [name for name in ("train", "valid", "test") if name in partitions] + [
            name for name in sorted(partitions) if name not in {"train", "valid", "test"}
        ]
    return [name for name in ("train", "valid", "test") if (dataset_dir / f"{name}.jsonl").is_file()]


def _write_shards(files: list[tuple[str, int, Path]], staging: Path, shard_gb: float) -> list[dict[str, Any]]:
    """Pack ``files`` into ``shard-XXXX.tar`` archives under ``staging``."""
    limit = max(1, int(shard_gb * (2**30)))
    shards: list[dict[str, Any]] = []
    index = 0
    archive: tarfile.TarFile | None = None
    current_bytes = 0
    current_files = 0

    def _close() -> None:
        nonlocal archive, current_bytes, current_files, index
        if archive is None:
            return
        archive.close()
        archive = None
        shard_path = staging / f"shard-{index:04d}.tar"
        shards.append(
            {
                "name": shard_path.name,
                "files": current_files,
                "bytes": shard_path.stat().st_size,
                "sha256": _file_digest(shard_path),
            }
        )
        index += 1
        current_bytes = 0
        current_files = 0

    try:
        for rel, size, resolved in files:
            if archive is not None and current_files > 0 and current_bytes + size > limit:
                _close()
            if archive is None:
                archive = tarfile.open(staging / f"shard-{index:04d}.tar", "w")
            info = tarfile.TarInfo(name=rel)
            info.size = size
            info.mode = 0o644
            with resolved.open("rb") as handle:
                archive.addfile(info, handle)
            current_bytes += size
            current_files += 1
        _close()
    finally:
        if archive is not None:
            archive.close()
    return shards


def _file_digest(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_extractor(staging: Path) -> None:
    """Copy ``extract_dataset.py`` beside the shards."""
    source = Path(__file__).resolve().parent / "extract_dataset.py"
    if not source.is_file():
        raise SystemExit(f"Missing extractor script: {source}")
    shutil.copy2(source, staging / "extract_dataset.py")


def _write_previews(
    dataset_dir: Path,
    dataset_doc: dict[str, Any],
    splits: list[str],
    staging: Path,
    max_rows: int,
) -> dict[str, dict[str, Any]]:
    """Write partial per-split Parquet previews for the Hugging Face Dataset Viewer."""
    previews: dict[str, dict[str, Any]] = {}
    partitions = dataset_doc.get("partitions") if isinstance(dataset_doc.get("partitions"), dict) else {}
    for split in splits:
        entry = partitions.get(split)
        rel_path = entry.get("path") if isinstance(entry, dict) else f"{split}.jsonl"
        jsonl_path = dataset_dir / str(rel_path)
        if not jsonl_path.is_file():
            continue
        rows = _sample_jsonl_rows(jsonl_path, max_rows)
        if not rows:
            continue
        preview_rows = [_to_preview_row(dataset_dir, split, row) for row in rows]
        out_path = staging / "preview" / f"{split}.parquet"
        _write_preview_parquet(preview_rows, out_path)
        previews[split] = {
            "path": f"preview/{split}.parquet",
            "rows": len(preview_rows),
            "bytes": out_path.stat().st_size,
        }
    return previews


def _sample_jsonl_rows(path: Path, max_rows: int) -> list[dict[str, Any]]:
    """Evenly sample up to ``max_rows`` JSONL records from ``path``."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    if len(lines) <= max_rows:
        return [json.loads(line) for line in lines]
    step = len(lines) / max_rows
    return [json.loads(lines[int(i * step)]) for i in range(max_rows)]


def _to_preview_row(dataset_dir: Path, split: str, row: dict[str, Any]) -> dict[str, Any]:
    """Convert one published JSONL row into a viewer-friendly preview record."""
    image_rel = row.get("image", {}).get("path") or row.get("rgb", {}).get("path")
    if not image_rel:
        raise SystemExit(f"Row {row.get('sample_id')!r} in {split} has no image path.")
    image_path = (dataset_dir / str(image_rel)).resolve()
    det = row.get("targets", {}).get("detection", {}) if isinstance(row.get("targets"), dict) else {}
    boxes = det.get("boxes", []) if isinstance(det, dict) else []
    classes = sorted({str(box.get("class", "")) for box in boxes if box.get("class")})
    federated = row.get("federated") if isinstance(row.get("federated"), dict) else {}
    return {
        "sample_id": str(row.get("sample_id", "")),
        "split": split,
        "image": image_path.read_bytes(),
        "num_boxes": len(boxes),
        "classes": ", ".join(classes),
        "boxes_json": json.dumps(boxes),
        "federated_neg_count": len(federated.get("negative_category_ids", ())),
        "federated_not_exhaustive_count": len(federated.get("not_exhaustive_category_ids", ())),
    }


def _write_preview_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    """Write preview rows as Parquet with Hugging Face ``Image`` viewer metadata."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("Install the preview dependency: pip install pyarrow") from error

    image_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    fields = [
        pa.field("sample_id", pa.string()),
        pa.field("split", pa.string()),
        pa.field("image", image_type),
        pa.field("num_boxes", pa.int32()),
        pa.field("classes", pa.string()),
        pa.field("boxes_json", pa.string()),
        pa.field("federated_neg_count", pa.int32()),
        pa.field("federated_not_exhaustive_count", pa.int32()),
    ]
    data: dict[str, Any] = {
        "sample_id": pa.array([row["sample_id"] for row in rows], pa.string()),
        "split": pa.array([row["split"] for row in rows], pa.string()),
        "image": pa.array([{"bytes": row["image"], "path": None} for row in rows], image_type),
        "num_boxes": pa.array([row["num_boxes"] for row in rows], pa.int32()),
        "classes": pa.array([row["classes"] for row in rows], pa.string()),
        "boxes_json": pa.array([row["boxes_json"] for row in rows], pa.string()),
        "federated_neg_count": pa.array([row["federated_neg_count"] for row in rows], pa.int32()),
        "federated_not_exhaustive_count": pa.array([row["federated_not_exhaustive_count"] for row in rows], pa.int32()),
    }
    features = {
        "sample_id": {"dtype": "string", "_type": "Value"},
        "split": {"dtype": "string", "_type": "Value"},
        "image": {"_type": "Image"},
        "num_boxes": {"dtype": "int32", "_type": "Value"},
        "classes": {"dtype": "string", "_type": "Value"},
        "boxes_json": {"dtype": "string", "_type": "Value"},
        "federated_neg_count": {"dtype": "int32", "_type": "Value"},
        "federated_not_exhaustive_count": {"dtype": "int32", "_type": "Value"},
    }
    metadata = {b"huggingface": json.dumps({"info": {"features": features}}).encode("utf-8")}
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(data, schema=pa.schema(fields, metadata=metadata))
    pq.write_table(table, path, row_group_size=min(100, len(rows) or 1), write_page_index=True)


def _readme(
    title: str,
    dataset_doc: dict[str, Any],
    manifest: dict[str, Any],
    preview: dict[str, dict[str, Any]],
) -> str:
    """Render the Hugging Face dataset card with optional partial preview viewer config."""
    lines: list[str] = []
    if preview:
        lines += ["---", "configs:", "  - config_name: preview", "    data_files:"]
        for split, info in preview.items():
            lines += [f"      - split: {split}", f"        path: {info['path']}"]
        lines += ["---", ""]

    intro = str(manifest.get("description") or "").strip() or (
        f"Published Omni `{dataset_doc.get('task', 'dataset')}` dataset (`{manifest['dataset_name']}`) "
        "packed into verified tar shards with all splits intact."
    )
    lines += [
        f"# {title}",
        "",
        intro,
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Task | `{dataset_doc.get('task', 'unknown')}` |",
        f"| Splits | {', '.join(f'`{s}`' for s in manifest['splits']) or 'none'} |",
        f"| Shards | {len(manifest['shards'])} |",
        f"| Packed files | {manifest['dataset_files']} ({manifest['dataset_bytes'] / 2**30:.2f} GiB) |",
    ]
    coverage = dataset_doc.get("annotation_coverage")
    if isinstance(coverage, dict) and coverage.get("scheme"):
        lines.append(f"| Annotation scheme | `{coverage['scheme']}` |")
    if preview:
        preview_summary = ", ".join(f"{split}: {info['rows']} rows" for split, info in preview.items())
        lines.append(f"| Viewer preview | Partial sample ({preview_summary}) — display only, not for training |")
    lines += [
        "",
        "## Download & Extract",
        "",
        "```bash",
        f"hf download {title} --repo-type dataset --local-dir {manifest['name']}",
        f"python {manifest['name']}/extract_dataset.py --output /data/{manifest['name']}",
        "```",
        "",
        "`extract_dataset.py` verifies every shard's byte size and SHA-256 checksum against",
        "`manifest.json` before extracting. Run with `--verify-only` to check integrity without writing.",
        "",
        "## Training & Evaluation",
        "",
        "Once extracted, point `omni` at the extracted directory:",
        "",
        "```bash",
        f"omni train detect --dataset /data/{manifest['name']} --output runs/detect/{manifest['name']}",
        f"omni eval detect --dataset /data/{manifest['name']} --mode zsd --output runs/eval/{manifest['name']}",
        "```",
        "",
        "The extracted directory also contains `DATACARD.md` with full provenance, split statistics,",
        "and integrity receipts.",
        "",
    ]
    return "\n".join(lines)


def _upload(staging: Path, repo_id: str, private: bool) -> None:
    """Create the Hugging Face dataset repository and upload ``staging``."""
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN to a write-scoped token before uploading.")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Publish formatted Omni dataset shards and partial preview",
    )
    print(f"Uploaded {staging} to https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    raise SystemExit(main())
