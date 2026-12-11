#!/usr/bin/env python3
"""QA and leakage gate for a staged image batch before adding it to a Hugging Face pack.

Checks each staged image for:
1. Exact SHA-256 duplicates within the batch, against an existing pack, or against
   held-out benchmark manifests (NYUv2, KITTI, DA-2K, DIODE).
2. Near-duplicate 64-bit difference hashes (dHash <= threshold, including horizontal
   flips) against held-out benchmarks.
3. Image decodability, minimum side length, and aspect ratio bounds.

Rejected images are removed from ``<stage>/images/``, ``provenance.jsonl`` is
rewritten with only the kept rows, and ``<stage>/qa.json`` records the full report.

Usage:
    python scripts/qa_batch.py --stage /data/stage/20261211-openimages-01 \
        --pack /data/packs/omni-images \
        --benchmark /data/omni/selections/nyuv2/eval-full/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

#: Read chunk size for SHA-256 hashing.
CHUNK = 1024 * 1024


def main(argv: list[str] | None = None) -> int:
    """Run QA and leakage filtering over a staged batch directory.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    stage = args.stage.expanduser().resolve()
    provenance_path = stage / "provenance.jsonl"
    if not provenance_path.is_file():
        raise SystemExit(f"Missing provenance.jsonl in {stage}")

    rows = [json.loads(line) for line in provenance_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pack_hashes = _pack_sha256s(args.pack.expanduser().resolve()) if args.pack else set()
    bench_hashes, bench_dhashes = _benchmark_hashes(args.benchmark)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen_batch: set[str] = set()

    for row in rows:
        member = str(row["member"])
        rel = member[len("images/") :] if member.startswith("images/") else member
        image_path = stage / "images" / rel
        reason = _check_row(
            row=row,
            image_path=image_path,
            seen_batch=seen_batch,
            pack_hashes=pack_hashes,
            bench_hashes=bench_hashes,
            bench_dhashes=bench_dhashes,
            min_side=args.min_side,
            max_aspect=args.max_aspect,
            dhash_threshold=args.dhash_threshold,
        )
        if reason is None:
            seen_batch.add(str(row["sha256"]))
            kept.append(row)
        else:
            counts[reason] = counts.get(reason, 0) + 1
            dropped.append({"member": member, "reason": reason})
            if not args.dry_run and image_path.exists() or image_path.is_symlink():
                if not args.dry_run:
                    image_path.unlink(missing_ok=True)

    report = {
        "schema": 1,
        "stage": str(stage),
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_rows": len(dropped),
        "drop_counts": counts,
        "dropped_sample": dropped[:100],
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        with provenance_path.open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        (stage / "qa.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"QA complete: kept={len(kept)} dropped={len(dropped)} reasons={counts}")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=Path, required=True, help="Staged batch directory from stage_batch.py.")
    parser.add_argument("--pack", type=Path, help="Optional existing HF pack directory for exact dedupe.")
    parser.add_argument(
        "--benchmark",
        type=Path,
        action="append",
        default=[],
        help="Held-out benchmark selection manifest.json for exact + dHash leakage checks; repeatable.",
    )
    parser.add_argument("--min-side", type=int, default=64, help="Minimum image width/height in pixels (default: 64).")
    parser.add_argument("--max-aspect", type=float, default=6.0, help="Maximum aspect ratio max(w,h)/min(w,h).")
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=5,
        help="Maximum 64-bit dHash Hamming distance treated as a benchmark near-duplicate (default: 5).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report drops without modifying staged files.")
    return parser.parse_args(argv)


def _check_row(
    *,
    row: dict[str, Any],
    image_path: Path,
    seen_batch: set[str],
    pack_hashes: set[str],
    bench_hashes: set[str],
    bench_dhashes: list[int],
    min_side: int,
    max_aspect: float,
    dhash_threshold: int,
) -> str | None:
    """Validate one staged image and return a drop reason or ``None`` if kept."""
    if not image_path.is_file():
        return "missing_file"
    digest = str(row.get("sha256") or "")
    if digest in seen_batch:
        return "duplicate_in_batch"
    if digest in pack_hashes:
        return "duplicate_in_pack"
    if digest in bench_hashes:
        return "benchmark_exact_match"
    try:
        with Image.open(image_path) as opened:
            rgb = opened.convert("RGB")
            width, height = rgb.size
            if min(width, height) < min_side:
                return "too_small"
            if max(width, height) / max(1, min(width, height)) > max_aspect:
                return "extreme_aspect"
            row["width"] = width
            row["height"] = height
            if bench_dhashes:
                h_orig = _dhash(rgb)
                h_flip = _dhash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                for ref in bench_dhashes:
                    if (h_orig ^ ref).bit_count() <= dhash_threshold or (h_flip ^ ref).bit_count() <= dhash_threshold:
                        return "benchmark_near_duplicate"
    except (OSError, UnidentifiedImageError):
        return "unreadable_image"
    return None


def _pack_sha256s(pack: Path) -> set[str]:
    """Collect known SHA-256 digests from an existing pack's provenance ledgers or shards."""
    hashes: set[str] = set()
    prov_dir = pack / "provenance"
    if prov_dir.is_dir():
        for ledger in sorted(prov_dir.glob("*.jsonl")):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                digest = json.loads(line).get("sha256")
                if isinstance(digest, str) and digest:
                    hashes.add(digest)
        if hashes:
            return hashes
    manifest_path = pack / "manifest.json"
    if not manifest_path.is_file():
        return hashes
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("shards") or []:
        shard = pack / str(entry["path"])
        if not shard.is_file():
            continue
        with tarfile.open(shard, "r") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                with extracted:
                    digest = hashlib.sha256()
                    while chunk := extracted.read(CHUNK):
                        digest.update(chunk)
                    hashes.add(digest.hexdigest())
    return hashes


def _benchmark_hashes(paths: list[Path]) -> tuple[set[str], list[int]]:
    """Collect exact SHA-256s and 64-bit dHashes from held-out benchmark manifests."""
    exact: set[str] = set()
    dhashes: list[int] = []
    for manifest_arg in paths:
        manifest_path = manifest_arg.expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        parts = manifest_path.parts
        root = Path(*parts[: parts.index("selections")]).resolve() if "selections" in parts else manifest_path.parent
        for sample in manifest.get("samples") or []:
            for asset in sample.get("assets") or []:
                if asset.get("sha256"):
                    exact.add(str(asset["sha256"]))
                rel = asset.get("path")
                if not rel:
                    continue
                img_path = root / str(rel)
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"} or not img_path.is_file():
                    continue
                try:
                    with Image.open(img_path) as opened:
                        dhashes.append(_dhash(opened.convert("RGB")))
                except (OSError, UnidentifiedImageError):
                    continue
    return exact, dhashes


def _dhash(image: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash on a 9x8 grayscale thumbnail."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = gray.tobytes()
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | int(pixels[offset + col] < pixels[offset + col + 1])
    return bits


if __name__ == "__main__":
    sys.exit(main())
