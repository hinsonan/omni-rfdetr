#!/usr/bin/env python3
"""Stage completed Omni selection manifests into a provenance-tracked image batch.

Each image is placed at ``<out>/images/<source>/<group>/<safe_id><ext>`` so the
dataset origin is readable directly from the tar member name after extraction,
and every file gets a matching row in ``<out>/provenance.jsonl``.

Usage:
    python scripts/stage_batch.py \
        --selection /data/omni/selections/openimages/oi-100k-01/manifest.json \
        --batch 20261211-openimages-01 \
        --out /data/stage/20261211-openimages-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

#: Read chunk size when hashing files lacking a recorded digest.
CHUNK = 1024 * 1024
#: Supported image suffixes.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def main(argv: list[str] | None = None) -> int:
    """Stage one or more selection manifests into ``images/`` plus ``provenance.jsonl``.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    out = args.out.expanduser().resolve()
    images_root = out / "images"
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"Output directory is not empty: {out}. Pass --force to overwrite.")
    if out.exists() and args.force:
        shutil.rmtree(out)
    images_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seen_members: set[str] = set()
    for manifest_arg in args.selection:
        manifest_path = manifest_arg.expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_root = _infer_data_root(manifest_path, args.root)
        dataset = str(manifest.get("dataset") or "unknown")
        version = str(manifest.get("version") or "unknown")
        selection_rel = (
            manifest_path.relative_to(data_root).as_posix()
            if manifest_path.is_relative_to(data_root)
            else str(manifest_path)
        )
        for sample in manifest.get("samples") or []:
            if sample.get("status") != "complete":
                if args.allow_incomplete:
                    continue
                raise SystemExit(
                    f"Selection {manifest_path} contains incomplete sample {sample.get('id')!r}; "
                    "finish the fetch or pass --allow-incomplete."
                )
            row = _stage_one(
                sample=sample,
                dataset=dataset,
                version=version,
                selection_rel=selection_rel,
                data_root=data_root,
                images_root=images_root,
                batch=args.batch,
                copy=args.copy,
                seen_members=seen_members,
            )
            if row is not None:
                rows.append(row)

    if not rows:
        raise SystemExit("No complete image samples were staged.")
    provenance_path = out / "provenance.jsonl"
    with provenance_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"Staged {len(rows)} image(s) into {images_root} with provenance {provenance_path}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--selection",
        type=Path,
        action="append",
        required=True,
        help="Path to a selection manifest.json; repeatable.",
    )
    parser.add_argument("--root", type=Path, help="Optional Omni data root override.")
    parser.add_argument("--batch", required=True, help="Batch identifier recorded in provenance.jsonl.")
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Skip samples whose status != complete.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output directory.")
    return parser.parse_args(argv)


def _infer_data_root(manifest_path: Path, explicit: Path | None) -> Path:
    """Resolve the Omni data root owning ``manifest_path``."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    parts = manifest_path.parts
    if "selections" in parts:
        idx = parts.index("selections")
        return Path(*parts[:idx]).resolve()
    return manifest_path.parent.resolve()


def _stage_one(
    *,
    sample: dict[str, Any],
    dataset: str,
    version: str,
    selection_rel: str,
    data_root: Path,
    images_root: Path,
    batch: str,
    copy: bool,
    seen_members: set[str],
) -> dict[str, Any] | None:
    """Stage one sample file and return its provenance row."""
    assets = sample.get("assets") or []
    asset = assets[0] if assets else {}
    rel_asset = str(asset.get("path") or sample.get("path") or "")
    if not rel_asset:
        return None
    source_path = (data_root / rel_asset).resolve()
    if not source_path.is_file():
        raise SystemExit(f"Missing downloaded asset for {sample.get('id')!r}: {source_path}")
    suffix = source_path.suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        return None
    image_meta = sample.get("image") or {}
    source_id = str(image_meta.get("source_id") or sample.get("id") or source_path.stem)
    group_id = str(sample.get("group_id") or image_meta.get("group_id") or "")
    safe_source = _sanitize(dataset)
    safe_id = _sanitize(source_id)
    if group_id:
        rel_member = f"{safe_source}/{_sanitize(group_id)}/{safe_id}{suffix}"
    else:
        rel_member = f"{safe_source}/{safe_id}{suffix}"
    member = f"images/{rel_member}"
    if member in seen_members:
        return None
    seen_members.add(member)

    target = images_root / rel_member
    target.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(source_path, target)
    else:
        os.symlink(source_path, target)

    digest = str(asset.get("sha256") or _sha256(source_path))
    size = int(asset.get("bytes") or source_path.stat().st_size)
    return {
        "member": member,
        "sha256": digest,
        "bytes": size,
        "source": dataset,
        "source_version": version,
        "source_id": source_id,
        "group_id": group_id or None,
        "source_url": str(sample.get("url") or asset.get("source") or ""),
        "license": str(image_meta.get("license") or "see-source-terms"),
        "license_url": str(image_meta.get("license_url") or ""),
        "batch": batch,
        "selection": selection_rel,
    }


def _sanitize(value: str) -> str:
    """Normalize an identifier into a safe posix path segment."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return cleaned or "item"


def _sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
