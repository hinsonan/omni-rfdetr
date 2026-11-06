"""NYUv2 labeled-test preparation from the official HDF5 package via byte ranges."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import cached_file, extract_stream, safe_path, save_npy_array
from omni.depth_training.data.catalog import record_source
from omni.depth_training.data.sources import DATASETS, NYUV2, NYUV2_SPLIT
from omni.depth_training.data.subset import FetchJob, SubsetWriter, sample_rows
from omni.depth_training.data.transfer import RangeReader, download


def fetch_nyuv2(job: FetchJob, writer: SubsetWriter) -> None:
    """Select the official 654 test indices from the original labeled HDF5 file."""
    try:
        import h5py  # type: ignore[import-untyped]
        from scipy.io import loadmat  # type: ignore[import-untyped]
    except ImportError as error:
        raise ValueError('NYUv2 requires optional readers: python -m pip install -e ".[data]"') from error

    version, raw = _raw_location()
    split = download(NYUV2_SPLIT, f"{raw}/{NYUV2_SPLIT.filename}", writer.budget)
    writer.manifest["sources"].append(split)
    record_source(writer.budget.root, "nyuv2", version, split)
    ids = np.asarray(loadmat(safe_path(writer.budget.root, split["path"]))["testNdxs"]).reshape(-1)
    if len(ids) != 654 or len(set(ids.tolist())) != 654 or (ids < 1).any() or (ids > 1449).any():
        raise ValueError("NYUv2 split must contain 654 unique one-based indices in [1,1449].")
    rows = [
        {"id": int(index), "image_key": f"nyuv2:labeled:{int(index)}", "benchmark_index": order}
        for order, index in enumerate(ids)
    ]
    writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
    writer.manifest["benchmark"] = {
        "name": "NYUv2 official labeled test",
        "full_count": 654,
        "target": "depths (inpainted RGB-aligned camera depth)",
        "units": "meters",
        "indexing": "id is original one-based MATLAB index; benchmark_index is zero-based test-list order",
        "crop": "none; apply the chosen benchmark crop/mask in the evaluator",
    }
    writer.manifest["backend_sha256"] = code_fingerprint([Path(__file__), Path(__file__).with_name("transfer.py")])
    writer.write()
    with RangeReader(NYUV2.url, writer.budget) as reader, h5py.File(reader, "r") as original:
        if NYUV2.size is not None and reader.size != NYUV2.size:
            raise ValueError("Unexpected NYUv2 labeled-package size.")
        writer.manifest.setdefault("remote_archives", []).append(
            {"url": reader.url, "bytes": reader.size, "validator": reader.validator, "format": "HDF5"}
        )
        images, depths = original["images"], original["depths"]
        if images.ndim != 4 or images.shape[:2] != (1449, 3) or depths.shape != (1449, *images.shape[2:]):
            raise ValueError("Unexpected NYUv2 MATLAB/HDF5 dimensions; refusing to guess axis order.")
        for sample in writer.manifest["samples"]:
            _extract_nyuv2_sample(sample, images, depths, reader, writer)

    writer.write()


def _raw_location() -> tuple[str, str]:
    """Return NYUv2's short raw version and relative raw prefix.

    Returns:
        A tuple of the short raw version and the ``raw/nyuv2/<version>`` prefix
        used for downloads and extracted assets.
    """
    spec = DATASETS["nyuv2"]
    version = spec.raw_version or spec.version
    return version, f"raw/nyuv2/{version}"


def _extract_nyuv2_sample(
    sample: dict[str, Any], images: Any, depths: Any, reader: RangeReader, writer: SubsetWriter
) -> None:
    """Write one NYUv2 labeled sample's RGB, metric depth and validity mask.

    Existing assets with valid receipts are reused as a whole instead of rewritten.

    Args:
        sample: Sample row updated in place with assets and status.
        images: HDF5 ``images`` dataset, indexed by the one-based sample id.
        depths: HDF5 ``depths`` dataset, transposed to (H, W) on read.
        reader: Range reader whose validator is pinned into each receipt.
        writer: Subset writer supplying the data root and budget.

    Raises:
        ValueError: If the image or depth array has an unexpected dtype.
    """
    index = sample["id"] - 1
    prefix = f"{_raw_location()[1]}/labeled/{sample['id']:04d}"
    source = f"{NYUV2.url}#validator={reader.validator};matlab-index={sample['id']};transpose-v1"
    suffixes = ((".png", "rgb"), ("_depth.npy", "depth"), ("_valid.npy", "valid_mask"))
    cached = [
        cached_file(safe_path(writer.budget.root, prefix + suffix), source, writer.budget.root)
        for suffix, _ in suffixes
    ]
    if all(asset is not None for asset in cached):
        sample["assets"] = [
            {**asset, "role": role}
            for asset, (_, role) in zip(cached, suffixes, strict=True)
            if asset is not None
        ]
        sample["status"] = "complete"
        return
    rgb = np.asarray(images[index]).transpose(2, 1, 0)
    depth = np.asarray(depths[index]).T
    if rgb.dtype != np.uint8 or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Unexpected NYUv2 image/depth types.")
    image_stream = io.BytesIO()
    Image.fromarray(rgb).save(image_stream, format="PNG")
    image_stream.seek(0)
    image = extract_stream(
        image_stream, image_stream.getbuffer().nbytes, f"{prefix}.png", source, writer.budget
    )
    target = save_npy_array(depth, f"{prefix}_depth.npy", source, writer.budget)
    valid = save_npy_array(np.isfinite(depth) & (depth > 0), f"{prefix}_valid.npy", source, writer.budget)
    sample["assets"] = [
        {**asset, "role": role} for asset, role in ((image, "rgb"), (target, "depth"), (valid, "valid_mask"))
    ]
    sample["status"] = "complete"
