"""KITTI Eigen raw and improved ground-truth preparation.

No evaluator crops, scale alignment or depth clipping are applied here. Numeric
targets retain their documented convention; benchmark metrics belong in evaluators.
KITTI projection is implemented using calibration matrices, not imported vendor code.
"""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import (
    cached_file,
    extract_stream,
    safe_path,
    save_npy_array,
)
from omni.depth_training.data.catalog import record_source
from omni.depth_training.data.sources import DATASETS, KITTI_IMPROVED_INDEX, KITTI_INDEX
from omni.depth_training.data.subset import FetchJob, SubsetWriter, sample_rows
from omni.depth_training.data.transfer import RangeReader, download

#: Base URL for the per-drive and per-date raw archives.
KITTI_RAW_BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


KITTI_ANNOTATED_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip"


KITTI_ANNOTATED_SIZE = 14241086697


#: Official Eigen benchmark frame count (improved ground truth) and legacy raw count.
KITTI_IMPROVED_COUNT = 652


KITTI_RAW_COUNT = 697


#: Camera directory -> the ``P_rect_XX`` id used by that camera's calibration.
CAMERA_PROJECTION_IDS = {"image_02": "02", "image_03": "03"}


CALIBRATION_FIELDS = frozenset({"R", "T", "R_rect_00", "P_rect_02", "P_rect_03"})


def fetch_kitti(job: FetchJob, writer: SubsetWriter) -> None:
    if job.split == "eigen_benchmark":
        fetch_kitti_improved(job, writer)
        return
    if job.split == "eigen":
        fetch_kitti_raw(job, writer)
        return
    raise ValueError(f"Unknown KITTI split {job.split!r}; use 'eigen' or 'eigen_benchmark'.")


def _raw_location() -> tuple[str, str]:
    """Return KITTI's short raw version and relative raw prefix.

    Returns:
        A tuple of the short raw version and the ``raw/kitti/<version>`` prefix
        used for downloads and extracted assets.
    """
    spec = DATASETS["kitti"]
    version = spec.raw_version or spec.version
    return version, f"raw/kitti/{version}"


def fetch_kitti_improved(job: FetchJob, writer: SubsetWriter) -> None:
    version, raw = _raw_location()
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


def fetch_kitti_raw(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch selected original 697-frame Eigen RGB/LiDAR/calibration and project GT."""
    version, raw = _raw_location()
    index = download(KITTI_INDEX, f"{raw}/{KITTI_INDEX.filename}", writer.budget)
    writer.manifest["sources"].append(index)
    record_source(writer.budget.root, "kitti", version, index)
    lines = safe_path(writer.budget.root, index["path"]).read_text().splitlines()
    rows = kitti_rows(lines, KITTI_RAW_COUNT)
    writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
    writer.manifest["benchmark"] = {
        "name": "KITTI original Eigen 697 raw LiDAR",
        "full_count": KITTI_RAW_COUNT,
        "units": "meters",
        "target": "Velodyne forward-x depth, rounded projection minus one pixel, nearest depth per pixel; v1",
        "invalid": "depth == 0",
        "crop": "none; evaluator must select Eigen/Garg crop and depth range explicitly",
        "not_equivalent_to": "652-frame eigen_benchmark improved/densified ground truth",
    }
    writer.manifest["backend_sha256"] = code_fingerprint([Path(__file__), Path(__file__).with_name("transfer.py")])
    writer.write()
    groups = _group_by_folder(writer.manifest["samples"])
    for folder, samples in groups.items():
        date, drive = folder.split("/")
        calib_url = f"{KITTI_RAW_BASE_URL}/{date}_calib.zip"
        with RangeReader(calib_url, writer.budget) as reader, zipfile.ZipFile(reader) as archive:
            cam = _zip_asset(archive, reader, f"{date}/calib_cam_to_cam.txt", writer.budget)
            velo = _zip_asset(archive, reader, f"{date}/calib_velo_to_cam.txt", writer.budget)
            writer.manifest.setdefault("remote_archives", []).append(
                {"url": reader.url, "bytes": reader.size, "validator": reader.validator}
            )
        drive_url = f"{KITTI_RAW_BASE_URL}/{drive.removesuffix('_sync')}/{drive}.zip"
        with RangeReader(drive_url, writer.budget) as reader, zipfile.ZipFile(reader) as archive:
            writer.manifest["remote_archives"].append(
                {"url": reader.url, "bytes": reader.size, "validator": reader.validator}
            )
            for sample in samples:
                _extract_raw_sample(sample, folder, archive, reader, cam, velo, writer)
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
        if encoded.max() > 65535 or not (encoded > 0).any():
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
    prefix = prefix or f"{_raw_location()[1]}/raw"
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


def _calibration(path: Path) -> dict[str, Any]:
    """Read only the numeric rigid transforms and projection matrices we need."""
    values: dict[str, Any] = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition(":")
        if separator and key in CALIBRATION_FIELDS:
            values[key] = np.fromstring(value, sep=" ")
    missing = CALIBRATION_FIELDS - values.keys()
    if missing:
        raise ValueError(f"Calibration {path} is missing {sorted(missing)}.")
    return values


def _project_lidar(
    lidar: Path,
    camera_calib: Path,
    velo_calib: Path,
    camera: str,
    width: int,
    height: int,
) -> Any:
    """Rasterize sparse raw-Eigen targets: Velodyne forward-x meters, nearest per pixel.

    Points that are non-finite, behind the camera, or outside the image are dropped,
    and the smallest forward-x wins where several points land on one pixel.

    Args:
        lidar: Velodyne ``.bin`` file of float32 x/y/z/intensity rows.
        camera_calib: ``calib_cam_to_cam.txt`` of the drive.
        velo_calib: ``calib_velo_to_cam.txt`` of the drive.
        camera: Native camera directory (``image_02`` or ``image_03``) selecting the projection.
        width: Output width in pixels.
        height: Output height in pixels.

    Returns:
        A (H, W) float32 target in meters; pixels without a LiDAR return are 0, which
        callers treat as invalid.
    """
    camera_data, velo_data = _calibration(camera_calib), _calibration(velo_calib)
    rigid, rectify = np.eye(4), np.eye(4)
    rigid[:3, :3], rigid[:3, 3] = velo_data["R"].reshape(3, 3), velo_data["T"]
    rectify[:3, :3] = camera_data["R_rect_00"].reshape(3, 3)
    projection = camera_data[f"P_rect_{CAMERA_PROJECTION_IDS[camera]}"].reshape(3, 4) @ rectify @ rigid
    points = np.fromfile(lidar, dtype="<f4").reshape(-1, 4)
    points = points[np.isfinite(points).all(1) & (points[:, 0] >= 0)]
    homogeneous = np.ones((len(points), 4))
    homogeneous[:, :3] = points[:, :3]
    projected = homogeneous @ projection.T
    forward = np.isfinite(projected).all(1) & (projected[:, 2] > 0)
    projected, points = projected[forward], points[forward]
    pixels = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int64) - 1
    inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels, distances = pixels[inside], points[inside, 0]
    depth = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(depth, (pixels[:, 1], pixels[:, 0]), distances)
    depth[~np.isfinite(depth)] = 0
    return depth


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
        prefix=f"{_raw_location()[1]}/improved",
    )
    with Image.open(safe_path(writer.budget.root, rgb["path"])) as image:
        wh = image.size
    depth = decode_improved_depth(safe_path(writer.budget.root, png["path"]), wh)
    prefix = f"{_raw_location()[1]}/eigen_benchmark/{sample['id']}"
    source = f"kitti-eigen-improved-camera-z-png256-v1:{rgb['sha256']}:{png['sha256']}"
    target = save_npy_array(depth, f"{prefix}_depth.npy", source, writer.budget)
    valid = save_npy_array(depth > 0, f"{prefix}_valid.npy", source, writer.budget)
    sample["assets"] = [
        {**asset, "role": role}
        for asset, role in ((rgb, "rgb"), (png, "depth_png"), (target, "depth"), (valid, "valid_mask"))
    ]
    sample["status"] = "complete"


def _extract_raw_sample(
    sample: dict[str, Any],
    folder: str,
    archive: zipfile.ZipFile,
    reader: RangeReader,
    cam: dict[str, Any],
    velo: dict[str, Any],
    writer: SubsetWriter,
) -> None:
    """Extract one raw Eigen sample and rasterize its LiDAR depth target.

    Args:
        sample: Sample row updated in place with assets and status.
        folder: Drive folder of the frame, used to locate the Velodyne scan.
        archive: Raw drive archive holding the RGB frame and LiDAR scan.
        reader: Range reader for the raw drive archive.
        cam: Already extracted camera calibration asset.
        velo: Already extracted LiDAR calibration asset.
        writer: Subset writer supplying the data root and budget.
    """
    rgb = _zip_asset(archive, reader, f"{sample['id']}.png", writer.budget)
    lidar = _zip_asset(archive, reader, f"{folder}/velodyne_points/data/{sample['frame']:010d}.bin", writer.budget)
    sample["assets"] = [
        {**asset, "role": role}
        for asset, role in (
            (rgb, "rgb"),
            (lidar, "lidar"),
            (cam, "camera_calibration"),
            (velo, "lidar_calibration"),
        )
    ]
    with Image.open(safe_path(writer.budget.root, rgb["path"])) as image:
        width, height = image.size
    depth = _project_lidar(
        safe_path(writer.budget.root, lidar["path"]),
        safe_path(writer.budget.root, cam["path"]),
        safe_path(writer.budget.root, velo["path"]),
        sample["camera"],
        width,
        height,
    )
    prefix = f"{_raw_location()[1]}/eigen/{sample['id']}"
    source = "kitti-eigen-raw-forward-x-v1:" + ":".join(asset["sha256"] for asset in sample["assets"])
    for values, suffix, role in ((depth, "depth", "depth"), (depth > 0, "valid", "valid_mask")):
        asset = save_npy_array(values, f"{prefix}_{suffix}.npy", source, writer.budget)
        sample["assets"].append({**asset, "role": role})
    sample["status"] = "complete"
