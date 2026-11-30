#!/usr/bin/env python3
"""Add a browsable Parquet preview to a published depth shard pack.

Hugging Face's dataset viewer cannot index tar shards, so a pack on its own is
not browsable. This script reads the first samples out of the pack, writes
``preview/dataset-preview.parquet`` with the RGB image plus a rendered depth
image, and regenerates ``README.md`` with the ``configs:`` block the viewer
needs, a preview section, and the full repository and dataset trees.

The preview is a display artifact. The training targets stay the float ``.npz``
files inside the shards; the preview image is an 8-bit rendering.

Usage:
    python3 scripts/make_depth_preview.py --pack-dir "$OMNI_DATA_HOME/exports/coco-depth-full"
    hf upload you/omni-depth-coco <pack>/preview preview --repo-type dataset
    hf upload you/omni-depth-coco <pack>/README.md README.md --repo-type dataset

Requires the optional preview dependencies: ``pip install datasets pyarrow``.
``matplotlib`` is used for the depth color ramp when it is installed; otherwise
the render falls back to grayscale.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from PIL import Image

#: Rows per Parquet row group, small enough for the viewer to scan the first rows.
ROW_GROUP = 100
#: Percentile used to scale the render, so a few near pixels do not flatten it.
DEPTH_PERCENTILE = 99.0


def main(argv: list[str] | None = None) -> int:
    """Write the preview Parquet file and the regenerated README.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If the pack, its manifest or the preview dependencies are
            missing, or if a preview already exists and ``--force`` was not given.
    """
    args = _parse_args(argv)
    pack = args.pack_dir.expanduser().resolve()
    manifest = _load_manifest(pack)

    datacard, receipt, receipt_bytes, rows = _scan_pack(pack, manifest, args.split, args.rows)
    if not rows:
        raise SystemExit(
            f"No {args.split} sample with both an image and a depth label was found in {pack}.\n"
            "The first shard holds the split's images and a later shard holds their labels; "
            "keep both in the pack directory."
        )
    if len(rows) < args.rows:
        print(f"Note: the pack holds only {len(rows):,} complete {args.split} samples.")

    preview_path = pack / "preview" / "dataset-preview.parquet"
    if preview_path.exists() and not args.force:
        raise SystemExit(f"{preview_path} exists; pass --force to replace it.")
    _write_parquet(rows, preview_path)

    samples = _count_samples(receipt) if receipt else len(rows)
    preview = {
        "path": preview_path.relative_to(pack).as_posix(),
        "rows": len(rows),
        "bytes": preview_path.stat().st_size,
        "samples": samples,
        "split": args.split,
    }
    _write_readme(pack, datacard, receipt, receipt_bytes, manifest["shards"], preview, manifest)

    print(f"Preview: {preview['path']}: {len(rows):,} rows, {preview['bytes'] / 1e6:.1f} MB")
    print(f"Share:   {len(rows) / samples:.2%} of {samples:,} samples ({args.split} split)")
    print(f"README:  {pack / 'README.md'}")
    print(f"Upload with: hf upload {manifest['repo_id']} {pack / 'preview'} preview --repo-type dataset")
    print(f"             hf upload {manifest['repo_id']} {pack / 'README.md'} README.md --repo-type dataset")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pack-dir",
        type=Path,
        required=True,
        help="Pack directory holding manifest.json, shards/ and README.md.",
    )
    parser.add_argument("--rows", type=int, default=1000, help="Samples to include (default: 1000).")
    parser.add_argument("--split", default="train", help="Split to preview (default: train).")
    parser.add_argument("--force", action="store_true", help="Replace an existing preview Parquet file.")
    args = parser.parse_args(argv)
    if args.rows <= 0:
        raise SystemExit("--rows must be positive.")
    return args


def _load_manifest(pack: Path) -> dict[str, Any]:
    """Read and sanity-check the pack manifest.

    Args:
        pack: Pack directory.

    Returns:
        The parsed manifest.

    Raises:
        SystemExit: If the manifest is missing or is not a shard pack.
    """
    path = pack / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read {path}: {error}") from error
    if manifest.get("kind") != "omni-depth-shards" or not manifest.get("shards"):
        raise SystemExit(f"{path} is not an omni-depth-shards manifest.")
    return manifest


def _scan_pack(
    pack: Path, manifest: dict[str, Any], split: str, rows: int
) -> tuple[bytes, dict[str, Any] | None, int, list[dict[str, Any]]]:
    """Collect the first samples of a pack with their rendered depth.

    Shards are opened in path order, so the first walking images are the
    dataset's first samples. Their labels live in a later shard because the pack
    stores sorted paths: every image, then every label. The scan therefore keeps
    the wanted image keys and renders each label when its shard comes up,
    stopping as soon as every wanted sample is complete.

    Args:
        pack: Pack directory holding the shards.
        manifest: Parsed pack manifest.
        split: Split to preview.
        rows: Maximum number of samples to keep.

    Returns:
        The archived dataset card, the parsed asset receipt (or ``None``), the
        receipt's byte length, and the preview rows in dataset order.
    """
    datacard = b""
    receipt: dict[str, Any] | None = None
    receipt_bytes = 0
    images: dict[str, bytes] = {}
    order: list[str] = []
    rendered: dict[str, tuple[bytes, float]] = {}
    image_prefix = f"{split}/"
    depth_prefix = f"{split}/depth/"

    for record in manifest["shards"]:
        if len(images) >= rows and len(rendered) >= len(images):
            break
        shard = pack / record["path"]
        if not shard.is_file():
            continue
        with tarfile.open(shard, "r") as archive:
            for member in archive:
                name = member.name
                if name == "DATACARD.md":
                    datacard = _member_bytes(archive, member)
                elif name == "_omni_assets.json":
                    payload = _member_bytes(archive, member)
                    receipt_bytes = len(payload)
                    receipt = json.loads(payload)
                elif name.startswith(image_prefix) and name.count("/") == 1 and name.endswith(".jpg"):
                    if len(images) < rows:
                        key = Path(name).stem
                        images[key] = _member_bytes(archive, member)
                        order.append(key)
                elif name.startswith(depth_prefix) and name.endswith(".npz"):
                    key = Path(name).stem
                    if key in images and key not in rendered:
                        rendered[key] = _render_depth(_member_bytes(archive, member))

    samples = [
        {
            "key": key,
            "split": split,
            "image": images[key],
            "depth": rendered[key][0],
            "depth_valid_fraction": rendered[key][1],
        }
        for key in order
        if key in rendered
    ]
    return datacard, receipt, receipt_bytes, samples


def _member_bytes(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    """Read one regular archive member fully.

    Args:
        archive: Open tar archive.
        member: Member to read.

    Returns:
        The member's bytes.

    Raises:
        SystemExit: If the member cannot be read as a file.
    """
    handle = archive.extractfile(member)
    if handle is None:
        raise SystemExit(f"Cannot read archive member: {member.name!r}")
    with handle:
        return handle.read()


def _render_depth(payload: bytes) -> tuple[bytes, float]:
    """Render one ``.npz`` depth label as an 8-bit PNG.

    Invalid pixels are black. Valid values are scaled by their 99th percentile
    and mapped through a color ramp, so the render shows the label's structure
    without promising a metric scale.

    Args:
        payload: Raw ``.npz`` bytes from the shard.

    Returns:
        The encoded PNG and the fraction of pixels carrying a valid label.
    """
    with np.load(io.BytesIO(payload), allow_pickle=False) as label:
        depth = np.asarray(label["inverse_depth"], dtype=np.float32)
        valid = np.asarray(label["valid_mask"], dtype=bool) if "valid_mask" in label else depth > 0
    valid = valid & np.isfinite(depth) & (depth > 0)
    fraction = float(valid.mean()) if valid.size else 0.0
    ramp = np.zeros(depth.shape, dtype=np.float32)
    if valid.any():
        ceiling = float(np.percentile(depth[valid], DEPTH_PERCENTILE))
        ceiling = ceiling if ceiling > 0 else float(depth[valid].max())
        ramp = np.clip(depth / ceiling, 0.0, 1.0)
    rgb = np.rint(_colormap(ramp) * 255.0).astype(np.uint8)
    rgb[~valid] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), fraction


def _colormap(values: np.ndarray) -> np.ndarray:
    """Map ``[0, 1]`` floats to RGB, using inferno when matplotlib is installed.

    Args:
        values: Array of floats in ``[0, 1]``.

    Returns:
        An ``(..., 3)`` float array in ``[0, 1]``.
    """
    try:
        from matplotlib import colormaps
    except ImportError:  # pragma: no cover - optional dependency
        return np.repeat(values[..., None], 3, axis=-1)
    return np.asarray(colormaps["inferno"](values))[..., :3]


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the preview rows as Parquet with Hugging Face image features.

    Args:
        rows: Preview rows holding raw JPEG and PNG bytes.
        path: Destination Parquet file.

    Raises:
        SystemExit: If the optional preview dependencies are missing.
    """
    try:
        import pyarrow.parquet as pq
        from datasets import Dataset, Features, Value
        from datasets import Image as ImageFeature
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise SystemExit("Install the preview dependencies: pip install datasets pyarrow") from error

    features = Features(
        {
            "key": Value("string"),
            "split": Value("string"),
            "image": ImageFeature(),
            "depth": ImageFeature(),
            "depth_valid_fraction": Value("float32"),
        }
    )
    columns = {name: [row[name] for row in rows] for name in features}
    table = Dataset.from_dict(columns, features=features).data.table
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=ROW_GROUP, write_page_index=True)


def _count_samples(receipt: dict[str, Any]) -> int:
    """Count the dataset's samples from its asset receipt.

    Args:
        receipt: Parsed ``_omni_assets.json``.

    Returns:
        The number of split-level JPEG images, which is one per sample.
    """
    return sum(
        1 for path in receipt.get("files", {}) if path.count("/") == 1 and path.endswith(".jpg")
    )


def _write_readme(
    pack: Path,
    datacard: bytes,
    receipt: dict[str, Any] | None,
    receipt_bytes: int,
    shards: list[dict[str, Any]],
    preview: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    """Regenerate the pack README with the preview and both directory trees.

    Args:
        pack: Pack directory.
        datacard: Dataset card archived in the shards, which records copy storage.
        receipt: Parsed asset receipt, or ``None`` when the pack has none.
        receipt_bytes: Byte length of the receipt itself.
        shards: Manifest records for the published shards.
        preview: Preview record written by this run.
        manifest: Parsed pack manifest, supplying the repository id and name.
    """
    dataset_files = None
    if receipt:
        dataset_files = [(path, record["bytes"]) for path, record in receipt["files"].items()]
        dataset_files.append(("_omni_assets.json", receipt_bytes))
    packer = _load_packer()
    readme = packer.build_readme(
        manifest["repo_id"],
        manifest["name"],
        datacard,
        shards,
        dataset_files,
        preview,
    )
    (pack / "README.md").write_bytes(readme)


def _load_packer() -> ModuleType:
    """Import ``pack_depth_dataset.py`` so preview and pack share one README builder.

    Returns:
        The imported packer module.

    Raises:
        SystemExit: If the sibling script cannot be loaded.
    """
    path = Path(__file__).resolve().with_name("pack_depth_dataset.py")
    spec = importlib.util.spec_from_file_location("_omni_pack_depth_dataset", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
