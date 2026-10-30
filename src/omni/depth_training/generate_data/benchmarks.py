"""NYUv2 labeled-test and KITTI raw Eigen benchmark preparation.

No evaluator crops, scale alignment or depth clipping are applied here. Numeric
targets retain their documented convention; benchmark metrics belong in evaluators.
KITTI projection is implemented using calibration matrices, not imported vendor code.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from collections import defaultdict
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from omni.depth_training.generate_data import download

KITTI_HOST = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
KITTI_ANNOTATED_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip"
KITTI_ANNOTATED_SIZE = 14241086697


def _save_array(array: Any, relative: str, source: str, budget: download.Budget) -> dict[str, Any]:
    """Save numerical targets without lossy PNG quantization or pickled objects."""
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    stream.seek(0)
    return download._extract(stream, stream.getbuffer().nbytes, relative, source, budget)


def fetch_nyuv2(
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: download.Budget,
) -> None:
    """Select the official 654 test indices from the original labeled HDF5 file."""
    try:
        import h5py  # type: ignore[import-untyped]
        from scipy.io import loadmat  # type: ignore[import-untyped]
    except ImportError as error:
        raise ValueError('NYUv2 requires optional readers: python -m pip install -e ".[data]"') from error

    split = download._download(download.NYUV2_SPLIT, f"downloads/{download.NYUV2_SPLIT.filename}", budget)
    manifest["sources"].append(split)
    ids = np.asarray(loadmat(download._path(budget.root, split["path"]))["testNdxs"]).reshape(-1)
    if len(ids) != 654 or len(set(ids.tolist())) != 654 or (ids < 1).any() or (ids > 1449).any():
        raise ValueError("NYUv2 split must contain 654 unique one-based indices in [1,1449].")
    rows = [
        {"id": int(index), "image_key": f"nyuv2:labeled:{int(index)}", "benchmark_index": order}
        for order, index in enumerate(ids)
    ]
    manifest["samples"] = download._select(rows, count, seed, excluded)
    manifest["benchmark"] = {
        "name": "NYUv2 official labeled test",
        "full_count": 654,
        "target": "depths (inpainted RGB-aligned camera depth)",
        "units": "meters",
        "indexing": "id is original one-based MATLAB index; benchmark_index is zero-based test-list order",
        "crop": "none; apply the chosen benchmark crop/mask in the evaluator",
    }
    manifest["backend_sha256"] = download._hash(Path(__file__))
    download._json_write(download._path(budget.root, f"{base}/manifest.json"), manifest, budget)
    with _RangeReader(download.NYUV2.url, budget) as reader, h5py.File(reader, "r") as original:
        if download.NYUV2.size is not None and reader.size != download.NYUV2.size:
            raise ValueError("Unexpected NYUv2 labeled-package size.")
        manifest.setdefault("remote_archives", []).append(
            {"url": reader.url, "bytes": reader.size, "validator": reader.validator, "format": "HDF5"}
        )
        images, depths = original["images"], original["depths"]
        if images.ndim != 4 or images.shape[:2] != (1449, 3) or depths.shape != (1449, *images.shape[2:]):
            raise ValueError("Unexpected NYUv2 MATLAB/HDF5 dimensions; refusing to guess axis order.")
        for sample in manifest["samples"]:
            index = sample["id"] - 1
            prefix = f"datasets/nyuv2/labeled/{sample['id']:04d}"
            source = f"{download.NYUV2.url}#validator={reader.validator};matlab-index={sample['id']};transpose-v1"
            suffixes = ((".png", "rgb"), ("_depth.npy", "depth"), ("_valid.npy", "valid_mask"))
            cached = [
                download._cached(download._path(budget.root, prefix + suffix), source, budget.root)
                for suffix, _ in suffixes
            ]
            if all(asset is not None for asset in cached):
                sample["assets"] = [
                    {**asset, "role": role}
                    for asset, (_, role) in zip(cached, suffixes, strict=True)
                    if asset is not None
                ]
                sample["status"] = "complete"
                continue
            rgb = np.asarray(images[index]).transpose(2, 1, 0)
            depth = np.asarray(depths[index]).T
            if rgb.dtype != np.uint8 or not np.issubdtype(depth.dtype, np.floating):
                raise ValueError("Unexpected NYUv2 image/depth types.")
            image_stream = io.BytesIO()
            Image.fromarray(rgb).save(image_stream, format="PNG")
            image_stream.seek(0)
            image = download._extract(image_stream, image_stream.getbuffer().nbytes, f"{prefix}.png", source, budget)
            target = _save_array(depth, f"{prefix}_depth.npy", source, budget)
            valid = _save_array(np.isfinite(depth) & (depth > 0), f"{prefix}_valid.npy", source, budget)
            sample["assets"] = [
                {**asset, "role": role} for asset, role in ((image, "rgb"), (target, "depth"), (valid, "valid_mask"))
            ]
            sample["status"] = "complete"


class _RangeReader(io.RawIOBase):
    """Seekable, validator-pinned HTTP file for ZIP/HDF5 subsets, never a full fallback.

    Byte-range traffic counts toward the command transfer cap. It is held in a
    bounded read cache, not counted as a downloaded archive on disk. ZIP CRC checks
    and SHA256 receipts verify the selected extracted members.
    """

    def __init__(self, url: str, budget: download.Budget) -> None:
        super().__init__()
        self.url, self.budget, self.position = url, budget, 0
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
            self.validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
        if not self.validator:
            raise ValueError("Remote ZIP has no stable validator; refusing potentially mixed-version ranges.")
        self.cache_start, self.cache = 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek origin.")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError("Cannot seek before the archive.")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        size = max(0, self.size - self.position) if size < 0 else min(size, max(0, self.size - self.position))
        if not size:
            return b""
        start = self.position
        if self.cache_start <= start and start + size <= self.cache_start + len(self.cache):
            self.position += size
            return self.cache[start - self.cache_start : start - self.cache_start + size]
        # Coalesce tiny ZIP header/name reads, without ever reading a whole drive.
        length = min(max(size, 65536), self.size - start)
        if length > 32 * download.CHUNK:
            raise ValueError("Remote archive requested an unexpectedly large metadata read.")
        if self.budget.transferred + length > self.budget.transfer_limit:
            raise ValueError("Transfer budget exceeded while reading selected ZIP ranges.")
        headers = {
            "Range": f"bytes={start}-{start + length - 1}",
            "If-Range": self.validator,
            "Accept-Encoding": "identity",
            "User-Agent": "omni-rfdetr-data/1",
        }
        for attempt in range(3):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=60) as response:
                    expected = f"bytes {start}-{start + length - 1}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Remote ZIP changed or byte ranges are unsupported; no whole-drive fallback.")
                    chunks, received = [], 0
                    while received < length:
                        if self.budget.transferred + length - received > self.budget.transfer_limit:
                            raise ValueError("Transfer budget exceeded while retrying ZIP ranges.")
                        chunk = response.read(min(download.CHUNK, length - received))
                        if not chunk:
                            raise OSError("Truncated remote ZIP range.")
                        self.budget.transferred += len(chunk)
                        received += len(chunk)
                        chunks.append(chunk)
                payload = b"".join(chunks)
                self.cache_start, self.cache = start, payload if len(payload) <= download.CHUNK else b""
                self.position += size
                return payload[:size]
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("Unreachable range retry state")

    def readinto(self, buffer: Any) -> int:
        payload = self.read(len(buffer))
        buffer[: len(payload)] = payload
        return len(payload)


def _zip_asset(
    archive: zipfile.ZipFile,
    reader: _RangeReader,
    member: str,
    budget: download.Budget,
    *,
    prefix: str = "datasets/kitti/raw",
) -> dict[str, Any]:
    """Extract one native KITTI asset and bind its receipt to the archive validator."""
    info = archive.getinfo(member)
    if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
        raise ValueError(f"Selected KITTI member is not a regular file: {member}")
    source = f"{reader.url}#{member};validator={reader.validator}"
    cached = download._cached(download._path(budget.root, f"{prefix}/{member}"), source, budget.root)
    if cached is not None:
        return {**cached, "zip_crc32": f"{info.CRC:08x}"}
    with archive.open(info) as stream:
        asset = download._extract(stream, info.file_size, f"{prefix}/{member}", source, budget)
    return {**asset, "zip_crc32": f"{info.CRC:08x}"}


def _calibration(path: Path) -> dict[str, Any]:
    """Read only the numeric rigid transforms and projection matrices we need."""
    fields = {"R", "T", "R_rect_00", "P_rect_02", "P_rect_03"}
    return {
        key: np.fromstring(value, sep=" ")
        for line in path.read_text().splitlines()
        if ":" in line
        for key, value in [line.split(":", 1)]
        if key in fields
    }


def _project_lidar(
    lidar: Path,
    camera_calib: Path,
    velo_calib: Path,
    camera: str,
    width: int,
    height: int,
) -> Any:
    """Rasterize sparse raw-Eigen targets: Velodyne forward-x meters, nearest per pixel.

    Projection uses rectified camera calibration. Rounded image coordinates have
    the historical MATLAB one-pixel offset. This is NOT the 652-frame densified
    Eigen benchmark or Euclidean range/camera-z depth. Zero marks missing samples.
    """
    camera_data, velo_data = _calibration(camera_calib), _calibration(velo_calib)
    rigid, rectify = np.eye(4), np.eye(4)
    rigid[:3, :3], rigid[:3, 3] = velo_data["R"].reshape(3, 3), velo_data["T"]
    rectify[:3, :3] = camera_data["R_rect_00"].reshape(3, 3)
    projection = camera_data[f"P_rect_{camera[-2:]}"].reshape(3, 4) @ rectify @ rigid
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


def _kitti_rows(lines: list[str], expected: int) -> list[dict[str, Any]]:
    """Preserve native test-list order/IDs while validating folder/frame/camera."""
    if len(lines) != expected or len(set(lines)) != expected:
        raise ValueError(f"Expected exactly {expected} unique KITTI test frames.")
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
    if len({row["id"] for row in rows}) != expected:
        raise ValueError("KITTI split contains duplicate canonical frame IDs.")
    return rows


def _improved_member(archive: zipfile.ZipFile, sample: dict[str, Any]) -> str:
    drive = sample["folder"].split("/")[1]
    suffix = f"{drive}/proj_depth/groundtruth/{sample['camera']}/{sample['frame']:010d}.png"
    candidates = [f"{split}/{suffix}" for split in ("train", "val")]
    matches = [name for name in candidates if name in archive.NameToInfo]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one official improved GT PNG for {sample['id']}, found {len(matches)}.")
    return matches[0]


def _decode_improved_depth(path: Path, wh: tuple[int, int]) -> Any:
    """Decode the official uint16 PNG scale exactly, without raw LiDAR reprojection."""
    with Image.open(path) as image:
        encoded = np.asarray(image)
        if (
            image.format != "PNG"
            or image.size != wh
            or encoded.ndim != 2
            or encoded.dtype.kind not in "ui"
            or encoded.dtype.itemsize < 2
            or encoded.min() < 0
            or encoded.max() > 65535
            or not (encoded > 0).any()
        ):
            raise ValueError(f"Expected a native, nonempty 16-bit KITTI GT PNG matching RGB: {path}")
        return encoded.astype(np.float32) / 256.0


def _fetch_kitti_improved(
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: download.Budget,
) -> None:
    index = download._download(
        download.KITTI_IMPROVED_INDEX, f"downloads/{download.KITTI_IMPROVED_INDEX.filename}", budget
    )
    manifest["sources"].append(index)
    rows = _kitti_rows(download._path(budget.root, index["path"]).read_text().splitlines(), 652)
    if any(row["camera"] != "image_02" for row in rows):
        raise ValueError("The pinned Eigen benchmark split must use the left camera.")
    manifest["samples"] = download._select(rows, count, seed, excluded)
    manifest["benchmark"] = {
        "name": "KITTI Eigen benchmark 652 improved ground truth",
        "full_count": 652,
        "units": "meters",
        "target": "official accumulated-LiDAR camera-z PNG depth /256; zero is invalid; no raw reprojection",
        "source": KITTI_ANNOTATED_URL,
        "crop": "none; evaluator must select crop/range explicitly",
        "not_equivalent_to": "original Eigen-697 raw LiDAR forward-x targets or the KITTI server hidden test set",
    }
    manifest["backend_sha256"] = download._hash(Path(__file__))
    download._json_write(download._path(budget.root, f"{base}/manifest.json"), manifest, budget)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in manifest["samples"]:
        groups[sample["folder"]].append(sample)
    with _RangeReader(KITTI_ANNOTATED_URL, budget) as targets_reader, zipfile.ZipFile(targets_reader) as targets:
        if targets_reader.size != KITTI_ANNOTATED_SIZE:
            raise ValueError("Official KITTI annotated-depth archive size changed; refusing an unreviewed revision.")
        manifest["remote_archives"] = [
            {"url": targets_reader.url, "bytes": targets_reader.size, "validator": targets_reader.validator}
        ]
        # Validate all requested GT identities before transferring any image payloads.
        members = {s["id"]: _improved_member(targets, s) for s in manifest["samples"]}
        completed = 0
        for folder, samples in groups.items():
            drive = folder.split("/")[1]
            url = f"{KITTI_HOST}/{drive.removesuffix('_sync')}/{drive}.zip"
            with _RangeReader(url, budget) as reader, zipfile.ZipFile(reader) as archive:
                manifest["remote_archives"].append(
                    {"url": reader.url, "bytes": reader.size, "validator": reader.validator}
                )
                for sample in samples:
                    rgb = _zip_asset(archive, reader, f"{sample['id']}.png", budget)
                    png = _zip_asset(
                        targets, targets_reader, members[sample["id"]], budget, prefix="datasets/kitti/improved"
                    )
                    with Image.open(download._path(budget.root, rgb["path"])) as image:
                        wh = image.size
                    depth = _decode_improved_depth(download._path(budget.root, png["path"]), wh)
                    prefix = f"datasets/kitti/eigen_benchmark/{sample['id']}"
                    source = f"kitti-eigen-improved-camera-z-png256-v1:{rgb['sha256']}:{png['sha256']}"
                    target = _save_array(depth, f"{prefix}_depth.npy", source, budget)
                    valid = _save_array(depth > 0, f"{prefix}_valid.npy", source, budget)
                    sample["assets"] = [
                        {**asset, "role": role}
                        for asset, role in ((rgb, "rgb"), (png, "depth_png"), (target, "depth"), (valid, "valid_mask"))
                    ]
                    sample["status"] = "complete"
                    completed += 1
                    if completed % 25 == 0:
                        print(f"KITTI improved: {completed}/{len(manifest['samples'])} complete.", flush=True)
                        download._json_write(download._path(budget.root, f"{base}/manifest.json"), manifest, budget)


def fetch_kitti(
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: download.Budget,
) -> None:
    """Fetch selected original 697-frame Eigen RGB/LiDAR/calibration and project GT."""
    if manifest["split"] == "eigen_benchmark":
        _fetch_kitti_improved(count, seed, excluded, manifest, base, budget)
        return
    index = download._download(download.KITTI_INDEX, f"downloads/{download.KITTI_INDEX.filename}", budget)
    manifest["sources"].append(index)
    lines = download._path(budget.root, index["path"]).read_text().splitlines()
    rows = _kitti_rows(lines, 697)
    manifest["samples"] = download._select(rows, count, seed, excluded)
    manifest["benchmark"] = {
        "name": "KITTI original Eigen 697 raw LiDAR",
        "full_count": 697,
        "units": "meters",
        "target": "Velodyne forward-x depth, rounded projection minus one pixel, nearest depth per pixel; v1",
        "invalid": "depth == 0",
        "crop": "none; evaluator must select Eigen/Garg crop and depth range explicitly",
        "not_equivalent_to": "652-frame eigen_benchmark improved/densified ground truth",
    }
    manifest["backend_sha256"] = download._hash(Path(__file__))
    download._json_write(download._path(budget.root, f"{base}/manifest.json"), manifest, budget)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in manifest["samples"]:
        groups[sample["folder"]].append(sample)
    for folder, samples in groups.items():
        date, drive = folder.split("/")
        calib_url = f"{KITTI_HOST}/{date}_calib.zip"
        with _RangeReader(calib_url, budget) as reader, zipfile.ZipFile(reader) as archive:
            cam = _zip_asset(archive, reader, f"{date}/calib_cam_to_cam.txt", budget)
            velo = _zip_asset(archive, reader, f"{date}/calib_velo_to_cam.txt", budget)
            manifest.setdefault("remote_archives", []).append(
                {"url": reader.url, "bytes": reader.size, "validator": reader.validator}
            )
        drive_url = f"{KITTI_HOST}/{drive.removesuffix('_sync')}/{drive}.zip"
        with _RangeReader(drive_url, budget) as reader, zipfile.ZipFile(reader) as archive:
            manifest["remote_archives"].append({"url": reader.url, "bytes": reader.size, "validator": reader.validator})
            for sample in samples:
                rgb = _zip_asset(archive, reader, f"{sample['id']}.png", budget)
                lidar = _zip_asset(archive, reader, f"{folder}/velodyne_points/data/{sample['frame']:010d}.bin", budget)
                sample["assets"] = [
                    {**asset, "role": role}
                    for asset, role in (
                        (rgb, "rgb"),
                        (lidar, "lidar"),
                        (cam, "camera_calibration"),
                        (velo, "lidar_calibration"),
                    )
                ]
                with Image.open(download._path(budget.root, rgb["path"])) as image:
                    width, height = image.size
                depth = _project_lidar(
                    download._path(budget.root, lidar["path"]),
                    download._path(budget.root, cam["path"]),
                    download._path(budget.root, velo["path"]),
                    sample["camera"],
                    width,
                    height,
                )
                prefix = f"datasets/kitti/eigen/{sample['id']}"
                source = "kitti-eigen-raw-forward-x-v1:" + ":".join(asset["sha256"] for asset in sample["assets"])
                for values, suffix, role in ((depth, "depth", "depth"), (depth > 0, "valid", "valid_mask")):
                    asset = _save_array(values, f"{prefix}_{suffix}.npy", source, budget)
                    sample["assets"].append({**asset, "role": role})
                sample["status"] = "complete"
