"""KITTI Eigen benchmark (652 improved ground-truth) preparation.

No evaluator crops, scale alignment or depth clipping are applied here. Numeric
targets retain their documented convention; benchmark metrics belong in evaluators.
"""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.core.artifacts import code_fingerprint
from omni.core.storage import (
    cached_file,
    extract_stream,
    safe_path,
    save_npy_array,
)
from omni.data.sources import KITTI_IMPROVED_INDEX, raw_location, record_source
from omni.data.subset import FetchJob, SubsetWriter, sample_rows
from omni.data.transfer import RangeReader, download

#: Base URL for the per-drive and per-date raw archives.
KITTI_RAW_BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


KITTI_ANNOTATED_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip"


KITTI_ANNOTATED_SIZE = 14241086697


#: Official Eigen benchmark frame count (improved ground truth).
KITTI_IMPROVED_COUNT = 652


def fetch_kitti(job: FetchJob, writer: SubsetWriter) -> None:
    if job.split != "eigen_benchmark":
        raise ValueError(f"Unknown KITTI split {job.split!r}; use 'eigen_benchmark'.")
    fetch_kitti_improved(job, writer)


def fetch_kitti_improved(job: FetchJob, writer: SubsetWriter) -> None:
    version, raw = raw_location('kitti')
    index = download(KITTI_IMPROVED_INDEX, f"{raw}/{KITTI_IMPROVED_INDEX.filename}", writer.budget)
    writer.manifest["sources"].append(index)
    record_source(writer.budget.root, "kitti", version, index)
    rows = kitti_rows(safe_path(writer.budget.root, index["path"]).read_text().splitlines(), KITTI_IMPROVED_COUNT)
    if any(row["camera"] != "image_02" for row in rows):
        raise ValueError("The pinned Eigen benchmark split must use the left camera.")
    writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
    writer.manifest["benchmark"] = {
        "name": "KITTI Eigen benchmark 652 improved ground truth",
        "full_count": KITTI_IMPROVED_COUNT,
        "units": "meters",
        "target": "official accumulated-LiDAR camera-z PNG depth /256; zero is invalid; no raw reprojection",
        "source": KITTI_ANNOTATED_URL,
        "crop": "none; evaluator must select crop/range explicitly",
        "not_equivalent_to": "original Eigen-697 raw LiDAR forward-x targets or the KITTI server hidden test set",
    }
    writer.manifest["backend_sha256"] = code_fingerprint([Path(__file__), Path(__file__).with_name("transfer.py")])
    writer.write()
    groups = _group_by_folder(writer.manifest["samples"])
    with RangeReader(KITTI_ANNOTATED_URL, writer.budget) as targets_reader, zipfile.ZipFile(targets_reader) as targets:
        if targets_reader.size != KITTI_ANNOTATED_SIZE:
            raise ValueError("Official KITTI annotated-depth archive size changed; refusing an unreviewed revision.")
        writer.manifest["remote_archives"] = [
            {"url": targets_reader.url, "bytes": targets_reader.size, "validator": targets_reader.validator}
        ]
        members = {s["id"]: improved_member(targets, s) for s in writer.manifest["samples"]}
        completed = 0
        for folder, samples in groups.items():
            drive = folder.split("/")[1]
            url = f"{KITTI_RAW_BASE_URL}/{drive.removesuffix('_sync')}/{drive}.zip"
            with RangeReader(url, writer.budget) as reader, zipfile.ZipFile(reader) as archive:
                writer.manifest["remote_archives"].append(
                    {"url": reader.url, "bytes": reader.size, "validator": reader.validator}
                )
                for sample in samples:
                    _extract_improved_sample(sample, targets, targets_reader, archive, reader, members, writer)
                    completed += 1
                    if completed % 25 == 0:
                        print(f"KITTI improved: {completed}/{len(writer.manifest['samples'])} complete.", flush=True)
                        writer.write()
    writer.write()


def kitti_rows(lines: list[str], expected_count: int) -> list[dict[str, Any]]:
    """Parse ``folder frame side`` test-list lines into ordered sample rows.

    Rejects a wrong count, duplicate lines, or any folder/frame/camera that does
    not match the native KITTI layout.
    """
    if len(lines) != expected_count or len(set(lines)) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} unique KITTI test frames.")
    rows = []
    for order, line in enumerate(lines):
        folder, frame, side = line.split()
        if (
            not re.fullmatch(r"(\d{4}_\d{2}_\d{2})/\1_drive_\d{4}_sync", folder)
            or not frame.isdigit()
            or side not in {"l", "r"}
        ):
            raise ValueError(f"Unexpected KITTI split entry: {line}")
        camera = "image_02" if side == "l" else "image_03"
        key = f"{folder}/{camera}/data/{int(frame):010d}"
        rows.append(
            {
                "id": key,
                "image_key": f"kitti:{key}",
                "folder": folder,
                "frame": int(frame),
                "camera": camera,
                "benchmark_index": order,
                "assets": [],
            }
        )
    if len({row["id"] for row in rows}) != expected_count:
        raise ValueError("KITTI split contains duplicate canonical frame IDs.")
    return rows


def improved_member(archive: zipfile.ZipFile, sample: dict[str, Any]) -> str:
    drive = sample["folder"].split("/")[1]
    suffix = f"{drive}/proj_depth/groundtruth/{sample['camera']}/{sample['frame']:010d}.png"
    candidates = [f"{split}/{suffix}" for split in ("train", "val")]
    matches = [name for name in candidates if name in archive.NameToInfo]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one official improved GT PNG for {sample['id']}, found {len(matches)}.")
    return matches[0]


def decode_improved_depth(path: Path, wh: tuple[int, int]) -> Any:
    """Decode the official uint16 PNG scale exactly, without raw LiDAR reprojection."""
    with Image.open(path) as image:
        encoded = np.asarray(image)
        if image.format != "PNG":
            raise ValueError(f"Expected PNG ground truth: {path}")
        if image.size != wh:
            raise ValueError(f"Ground-truth size {image.size} disagrees with RGB {wh}: {path}")
        if encoded.ndim != 2 or encoded.dtype.kind not in "ui" or encoded.dtype.itemsize < 2:
            raise ValueError(f"Expected a 16-bit 2D integer array: {path}")
        if encoded.min() < 0 or encoded.max() > 65535 or not (encoded > 0).any():
            raise ValueError(f"Invalid 16-bit depth encoding: {path}")
        return encoded.astype(np.float32) / 256.0


def _zip_asset(
    archive: zipfile.ZipFile,
    reader: RangeReader,
    member: str,
    budget: Any,
    *,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Extract one native KITTI asset and bind its receipt to the archive validator.

    The receipt source includes the range reader's validator, so a re-published
    archive invalidates every cached copy of its members.

    Args:
        archive: Open archive that contains the asset.
        reader: Range reader that produced ``archive``; its validator identifies the revision.
        member: Member path inside the archive.
        budget: Shared storage budget.
        prefix: Data-root prefix for the extracted copy; defaults to the raw KITTI tree.

    Returns:
        The stored-file receipt for the member, plus ``zip_crc32`` of the archive entry.

    Raises:
        ValueError: If the member is a directory or a symlink rather than a regular file.
    """
    prefix = prefix or f"{raw_location('kitti')[1]}/raw"
    info = archive.getinfo(member)
    if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
        raise ValueError(f"Selected KITTI member is not a regular file: {member}")
    source = f"{reader.url}#{member};validator={reader.validator}"
    cached = cached_file(safe_path(budget.root, f"{prefix}/{member}"), source, budget.root)
    if cached is not None:
        return {**cached, "zip_crc32": f"{info.CRC:08x}"}
    with archive.open(info) as stream:
        asset = extract_stream(stream, info.file_size, f"{prefix}/{member}", source, budget)
    return {**asset, "zip_crc32": f"{info.CRC:08x}"}


def _group_by_folder(samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group selected frames by drive folder so each archive is opened once."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[sample["folder"]].append(sample)
    return groups


def _extract_improved_sample(
    sample: dict[str, Any],
    targets: zipfile.ZipFile,
    targets_reader: RangeReader,
    archive: zipfile.ZipFile,
    reader: RangeReader,
    members: dict[str, str],
    writer: SubsetWriter,
) -> None:
    """Extract one improved-GT sample and write its metric depth targets.

    Args:
        sample: Sample row updated in place with assets and status.
        targets: Annotated-depth archive holding the official GT PNG.
        targets_reader: Range reader pinning that archive's validator.
        archive: Raw drive archive holding the RGB frame.
        reader: Range reader for the raw drive archive.
        members: Sample id -> GT member name inside ``targets``.
        writer: Subset writer supplying the data root and budget.
    """
    rgb = _zip_asset(archive, reader, f"{sample['id']}.png", writer.budget)
    png = _zip_asset(
        targets,
        targets_reader,
        members[sample["id"]],
        writer.budget,
        prefix=f"{raw_location('kitti')[1]}/improved",
    )
    with Image.open(safe_path(writer.budget.root, rgb["path"])) as image:
        wh = image.size
    depth = decode_improved_depth(safe_path(writer.budget.root, png["path"]), wh)
    prefix = f"{raw_location('kitti')[1]}/eigen_benchmark/{sample['id']}"
    source = f"kitti-eigen-improved-camera-z-png256-v1:{rgb['sha256']}:{png['sha256']}"
    target = save_npy_array(depth, f"{prefix}_depth.npy", source, writer.budget)
    valid = save_npy_array(depth > 0, f"{prefix}_valid.npy", source, writer.budget)
    sample["assets"] = [
        {**asset, "role": role}
        for asset, role in ((rgb, "rgb"), (png, "depth_png"), (target, "depth"), (valid, "valid_mask"))
    ]
    sample["status"] = "complete"



