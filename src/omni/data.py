"""Small, resumable dataset downloader. No torch or model imports are required.

Training on a prepared collection lives in ``omni.training``; see docs/modules.md.

Dataset annotation semantics are retained; depth backends document numerical
conversions. Subset manifests describe assets/provenance, not a new universal
training format. Cached archives are kept; some backends instead use HTTP ranges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.client import IncompleteRead
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from typing import IO, Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from omni import __version__

GB = 1_000_000_000
CHUNK = 1024 * 1024
COCO_HOST = "https://s3.amazonaws.com/images.cocodataset.org"


@dataclass(frozen=True)
class Source:
    """An official archive or metadata file, with published integrity when known."""

    url: str
    filename: str
    size: int | None = None
    md5: str | None = None
    sha256: str | None = None


COCO = Source(
    f"{COCO_HOST}/annotations/annotations_trainval2017.zip",
    "annotations_trainval2017.zip",
    252907541,
    md5="f4bbac642086de4f52a3fdda2de5fa2c",
)
DA2K = Source(
    "https://huggingface.co/datasets/depth-anything/DA-2K/resolve/528f83c26f02a6a7a11c5a036dfc9ee19907ebd9/DA-2K.zip",
    "DA-2K.zip",
    681035686,
    sha256="ff0e48e7cc53273efd1312610e51f1ec87bea0b8a22daf37125fd81246592b81",
)
DIODE = Source(
    "https://diode-dataset.s3.amazonaws.com/val.tar.gz",
    "diode-val.tar.gz",
    2774625282,
    md5="5c895d09201b88973c8fe4552a67dd85",
)
DIODE_INDEX = Source(
    "https://raw.githubusercontent.com/diode-dataset/diode-devkit/"
    "8b1765b7d801a5f5e2877c434ffe164e62ce8c90/diode_meta.json",
    "diode_meta.json",
    811851,
)
NYUV2 = Source(
    "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    "nyu_depth_v2_labeled.mat",
    2972037809,
)
NYUV2_SPLIT = Source(
    "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat",
    "nyuv2_splits.mat",
    2626,
    sha256="6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee",
)
KITTI_INDEX = Source(
    "https://raw.githubusercontent.com/nianticlabs/monodepth2/"
    "b017a8164fae339b0ce01f3a9e5048104d5abd0e/splits/eigen/test_files.txt",
    "kitti_eigen_697_test_files.txt",
    35547,
    sha256="e226d4ca16e0e6e9695435014347dcf973588531330536fd8a68d298ef091a6b",
)
KITTI_IMPROVED_INDEX = Source(
    "https://raw.githubusercontent.com/nianticlabs/monodepth2/"
    "b017a8164fae339b0ce01f3a9e5048104d5abd0e/splits/eigen_benchmark/test_files.txt",
    "kitti_eigen_benchmark_652_test_files.txt",
    28471,
    sha256="d56e5e509e6960a01fb93795f85028ac6e4a82ad40e64b6e968988e4db95b9be",
)

# Keep the initial registry in code, rather than introducing another config layer.
DATASETS: dict[str, dict[str, Any]] = {
    "coco": {
        "version": "2017",
        "terms": "https://cocodataset.org/#termsofuse",
        "license": "Annotations CC BY 4.0; images retain their own source terms.",
        "sources": {"val": COCO, "train": COCO},
    },
    "lvis": {
        "version": "v1",
        "terms": "https://www.lvisdataset.org/?p=dataset",
        "license": "Annotations CC BY 4.0; images reuse COCO sources and their terms.",
        "sources": {
            split: Source(
                f"https://dl.fbaipublicfiles.com/LVIS/lvis_v1_{split}.json.zip",
                f"lvis_v1_{split}.json.zip",
                64026968 if split == "val" else None,
            )
            for split in ("val", "train")
        },
    },
    "da2k": {
        "version": "528f83c26f02a6a7a11c5a036dfc9ee19907ebd9",
        "terms": "https://huggingface.co/datasets/depth-anything/DA-2K",
        "license": "Official dataset card: Apache-2.0. Evaluation-only project policy.",
        "sources": {"test": DA2K},
    },
    "diode": {
        "version": "2019-depth",
        "terms": "https://diode-dataset.org/",
        "license": "Official dataset: MIT. Validation is evaluation-only project policy.",
        "sources": {"val": DIODE},
    },
    "nyuv2": {
        "version": "labeled-1449-test-654",
        "terms": "https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html",
        "license": "Original NYUv2 source terms apply; evaluation-only project policy, no mirror relicensing.",
        "sources": {"test": NYUV2},
        "range_primary": True,
        "download_note": "The 2.97 GB labeled HDF5 file is read by HTTP ranges; only selected RGB/depth arrays "
        "are saved. Small official split metadata is also downloaded. No whole-file fallback.",
    },
    "kitti": {
        "version": "eigen-697-raw-b017a816",
        "terms": "https://www.cvlibs.net/datasets/kitti/",
        "license": "KITTI CC BY-NC-SA 3.0; split metadata from Monodepth2. Evaluation-only project policy.",
        "sources": {"eigen": KITTI_INDEX, "eigen_benchmark": KITTI_IMPROVED_INDEX},
        "download_note": "Primary source is the split list only; native RGB/raw or improved GT use HTTP ZIP ranges. "
        "eigen_benchmark uses official accumulated-LiDAR PNGs, not raw reprojection. No whole-drive fallback.",
    },
}
SMOKE = {"coco": 100, "lvis": 200, "da2k": 50, "diode": 40}
PROFILES = {"smoke": SMOKE, "depth-smoke": {"da2k": 50, "diode": 40, "nyuv2": 20, "kitti": 5}}


def _path(root: Path, relative: str) -> Path:
    """Reject absolute/traversal paths and symlinks escaping the selected root."""
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative or not posix.parts:
        raise ValueError(f"Unsafe dataset path: {relative!r}")
    target = root.joinpath(*posix.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path escapes root: {relative!r}")
    return target


def _hash(path: Path, algorithm: str = "sha256") -> str:
    """Hash without loading large archives into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Budget:
    """Per-command transfer cap and total-root storage cap, including archives."""

    root: Path
    transfer_limit: int
    storage_limit: int
    reserve: int
    transferred: int = 0
    stored: int = field(init=False)

    def __post_init__(self) -> None:
        self.stored = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def check(self, size: int, *, network: bool = False) -> None:
        """Check both actual bytes and known remaining lengths before writing."""
        if self.stored + size > self.storage_limit:
            raise ValueError("Storage budget exceeded; increase --max-storage-gb or choose a smaller subset.")
        if network and self.transferred + size > self.transfer_limit:
            raise ValueError("Transfer budget exceeded; increase --max-transfer-gb (archives may be required in full).")
        if shutil.disk_usage(self.root).free < size + self.reserve:
            raise ValueError("Insufficient free disk space including --reserve-gb.")


def _json_write(path: Path, value: Any, budget: Budget) -> None:
    """Atomically update a tool-owned manifest or receipt within the data root."""
    payload = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()
    budget.check(len(payload))  # Old and temporary files coexist until replace.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _path(budget.root, str(path.relative_to(budget.root)) + ".tmp")
    if temporary.exists():
        raise ValueError(f"Temporary file already exists; inspect it before retrying: {temporary}")
    previous_size = path.stat().st_size if path.exists() else 0
    with temporary.open("xb") as stream:
        stream.write(payload)
    temporary.replace(path)
    budget.stored += len(payload) - previous_size


def _receipt_path(path: Path, root: Path) -> Path:
    return _path(root, str(path.relative_to(root)) + ".omni.json")


def _cached(path: Path, source: str, root: Path) -> dict[str, Any] | None:
    """Reuse only files whose receipt, size and SHA256 still match."""
    receipt = _receipt_path(path, root)
    if not path.exists():
        return None
    if not receipt.exists():
        raise ValueError(f"Unmanaged file already exists; not overwriting it: {path}")
    record: dict[str, Any] = json.loads(receipt.read_text())
    if record["source"] != source or path.stat().st_size != record["bytes"] or _hash(path) != record["sha256"]:
        raise ValueError(f"Cached file failed integrity/source checks; inspect it before retrying: {path}")
    return record


def _record(path: Path, source: str, budget: Budget) -> dict[str, Any]:
    record = {
        "path": path.relative_to(budget.root).as_posix(),
        "source": source,
        "bytes": path.stat().st_size,
        "sha256": _hash(path),
    }
    _json_write(_receipt_path(path, budget.root), record, budget)
    return record


def _download(source: Source, relative: str, budget: Budget) -> dict[str, Any]:
    """Download with bounded retries, validator-aware resume and atomic completion."""
    target = _path(budget.root, relative)
    cached = _cached(target, source.url, budget.root)
    if cached is not None:
        return cached
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = _path(budget.root, relative + ".part")
    resume = _path(budget.root, relative + ".part.json")
    print(f"Downloading {relative}", flush=True)
    for attempt in range(3):
        state = json.loads(resume.read_text()) if resume.exists() else {}
        if partial.exists() and state.get("url") != source.url:
            raise ValueError(f"Unmanaged partial download: {partial}")
        offset = partial.stat().st_size if partial.exists() else 0
        validator = state.get("etag") or state.get("last_modified")
        headers = {"User-Agent": "omni-rfdetr-data/1", "Accept-Encoding": "identity"}
        if offset and validator:
            headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
        try:
            with urlopen(Request(source.url, headers=headers), timeout=60) as response:
                append = bool(offset and validator and response.status == 206)
                total = None
                if response.status == 206:
                    interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if interval is None or int(interval[1]) != offset or int(interval[2]) >= int(interval[3]):
                        raise ValueError("Server returned an unexpected byte range; refusing to combine downloads.")
                    total = int(interval[3])
                length = response.headers.get("Content-Length")
                remaining = int(length) if length is not None else None
                if not append:
                    budget.stored -= offset
                    offset = 0
                    if partial.exists():
                        partial.write_bytes(b"")
                if remaining is not None:
                    budget.check(remaining, network=True)
                _json_write(
                    resume,
                    {
                        "url": source.url,
                        "etag": response.headers.get("ETag"),
                        "last_modified": response.headers.get("Last-Modified"),
                    },
                    budget,
                )
                received = 0
                with partial.open("ab" if append else "wb") as stream:
                    while remaining is None or received < remaining:
                        allowance = budget.transfer_limit - budget.transferred
                        if allowance <= 0:
                            raise ValueError("Transfer budget reached before response completion.")
                        read_size = min(CHUNK, allowance, remaining - received if remaining is not None else CHUNK)
                        chunk = response.read(read_size)
                        if not chunk:
                            break
                        budget.transferred += len(chunk)
                        budget.check(len(chunk))
                        stream.write(chunk)
                        received += len(chunk)
                        budget.stored += len(chunk)
                if remaining is not None and received != remaining:
                    raise OSError("Incomplete HTTP response; the partial download can be resumed.")
                if total is not None and partial.stat().st_size != total:
                    raise OSError("Partial byte-range response; more bytes are needed before publishing the file.")
            if source.size is not None and partial.stat().st_size != source.size:
                raise ValueError(f"Unexpected source size: {relative}")
            for algorithm, expected in (("md5", source.md5), ("sha256", source.sha256)):
                if expected is not None and _hash(partial, algorithm) != expected:
                    raise ValueError(f"Published {algorithm} mismatch for {relative}; inspect the partial file.")
            partial.replace(target)
            record = _record(target, source.url, budget)
            if resume.exists():
                budget.stored -= resume.stat().st_size
                resume.unlink()
            return record
        except (HTTPError, URLError, OSError, IncompleteRead) as error:
            if attempt == 2:
                raise OSError(f"Download failed after 3 attempts: {source.url}: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("Unreachable download retry state")


def _extract(stream: IO[bytes], size: int, relative: str, source: str, budget: Budget) -> dict[str, Any]:
    """Copy one explicitly selected regular archive member, never extractall()."""
    target = _path(budget.root, relative)
    cached = _cached(target, source, budget.root)
    if cached is not None:
        return cached
    budget.check(size)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = _path(budget.root, relative + ".extracting")
    if temporary.exists():
        raise ValueError(f"Interrupted extraction exists; inspect before retrying: {temporary}")
    copied = 0
    try:
        with temporary.open("xb") as output:
            while chunk := stream.read(CHUNK):
                if copied + len(chunk) > size:
                    raise ValueError("Archive member exceeds its declared size.")
                budget.check(len(chunk))
                output.write(chunk)
                copied += len(chunk)
                budget.stored += len(chunk)
        if copied != size:
            raise ValueError("Truncated archive member.")
        temporary.replace(target)
    except BaseException:
        if temporary.exists():
            budget.stored -= temporary.stat().st_size
            temporary.unlink()  # Only our just-created incomplete member.
        raise
    return _record(target, source, budget)


def _select(rows: list[dict[str, Any]], count: int | None, seed: int, excluded: set[str]) -> list[dict[str, Any]]:
    """Hash-order stable IDs; increasing the limit preserves previous selections."""
    eligible = [row for row in rows if row["image_key"] not in excluded]
    eligible.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['image_key']}".encode()).digest())
    if count is not None and count > len(eligible):
        raise ValueError(f"Requested {count} images but only {len(eligible)} are eligible; no silent substitution.")
    return eligible if count is None else eligible[:count]


def _archive_json(archive: Path, filename: str) -> dict[str, Any]:
    with zipfile.ZipFile(archive) as bundle, bundle.open(filename) as stream:
        result: dict[str, Any] = json.load(stream)
    return result


def _coco_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve actual source paths, not annotation IDs, for COCO/LVIS sharing."""
    rows = []
    for image in metadata["images"]:
        parsed = urlparse(image["coco_url"])
        if parsed.hostname != "images.cocodataset.org":
            raise ValueError(f"Unexpected COCO image source: {image['coco_url']}")
        relative = parsed.path.lstrip("/")
        if len(PurePosixPath(relative).parts) != 2 or PurePosixPath(relative).parts[0] not in {
            "train2017",
            "val2017",
            "test2017",
        }:
            raise ValueError(f"Unexpected COCO image path: {relative}")
        rows.append(
            {
                "id": image["id"],
                "image_key": f"coco2017:{relative}",
                "image": image,
                "url": f"{COCO_HOST}/{relative}",
                "path": f"images/coco2017/{relative}",
            }
        )
    return rows


def _subset_annotations(metadata: dict[str, Any], ids: set[int]) -> dict[str, Any]:
    """Preserve category IDs, licenses and LVIS federated image metadata."""
    return {
        **metadata,
        "images": [row for row in metadata["images"] if row["id"] in ids],
        "annotations": [row for row in metadata["annotations"] if row["image_id"] in ids],
    }


def _generated(relative: str, value: Any, budget: Budget) -> dict[str, Any]:
    target = _path(budget.root, relative)
    if target.exists():
        if json.loads(target.read_text()) != value:
            raise ValueError(f"Existing generated annotations differ; not overwriting: {target}")
        cached = _cached(target, "generated-subset", budget.root)
        assert cached is not None
        return cached
    _json_write(target, value, budget)
    return _record(target, "generated-subset", budget)


def _fetch_images(manifest: dict[str, Any], budget: Budget) -> None:
    for sample in manifest["samples"]:
        try:
            sample["assets"] = [_download(Source(sample["url"], ""), sample["path"], budget)]
            sample["status"] = "complete"
        except (ValueError, OSError) as error:
            sample["status"] = "missing"
            sample["error"] = str(error)
            raise  # Keep the exact selected IDs; do not silently replace failures.


def _fetch_coco(
    name: str,
    split: str,
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: Budget,
) -> None:
    source: Source = DATASETS[name]["sources"][split]
    record = _download(source, f"downloads/{source.filename}", budget)
    manifest["sources"].append(record)
    archive = _path(budget.root, record["path"])
    member = f"annotations/instances_{split}2017.json" if name == "coco" else f"lvis_v1_{split}.json"
    metadata = _archive_json(archive, member)
    manifest["samples"] = _select(_coco_rows(metadata), count, seed, excluded)
    _json_write(_path(budget.root, f"{base}/manifest.json"), manifest, budget)
    ids = {row["id"] for row in manifest["samples"]}
    manifest["annotations"].append(_generated(f"{base}/annotations.json", _subset_annotations(metadata, ids), budget))
    if name == "coco":
        keypoints = _archive_json(archive, f"annotations/person_keypoints_{split}2017.json")
        manifest["annotations"].append(
            _generated(f"{base}/person_keypoints.json", _subset_annotations(keypoints, ids), budget)
        )
    _fetch_images(manifest, budget)


def _zip_member(archive: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
    """Resolve exact names first, then unambiguously recover unflagged UTF-8 bytes.

    DA-2K contains a Chinese filename encoded as UTF-8 without ZIP flag 0x800.
    Python consequently decodes it as CP437. Recover the original bytes only for
    unflagged entries; never fuzzy-match names or rewrite annotation/image IDs.
    """
    try:
        return archive.getinfo(name)
    except KeyError:
        matches = []
        for info in archive.infolist():
            if info.flag_bits & 0x800:
                continue
            try:
                recovered = info.filename.encode("cp437").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            if recovered == name:
                matches.append(info)
        if len(matches) != 1:
            raise ValueError(f"ZIP member {name!r} is missing or has ambiguous filename encoding.") from None
        return matches[0]


def _fetch_da2k(
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: Budget,
) -> None:
    record = _download(DA2K, f"downloads/{DA2K.filename}", budget)
    manifest["sources"].append(record)
    with zipfile.ZipFile(_path(budget.root, record["path"])) as archive:
        names = archive.namelist()
        annotations = [name for name in names if PurePosixPath(name).name == "annotations.json"]
        if len(annotations) != 1:
            raise ValueError("Expected exactly one DA-2K annotations.json.")
        with archive.open(annotations[0]) as stream:
            metadata = json.load(stream)
        prefix = PurePosixPath(annotations[0]).parent
        rows = [{"id": key, "image_key": f"da2k:{key}"} for key in metadata]
        manifest["samples"] = _select(rows, count, seed, excluded)
        _json_write(_path(budget.root, f"{base}/manifest.json"), manifest, budget)
        subset = {row["id"]: metadata[row["id"]] for row in manifest["samples"]}
        manifest["annotations"].append(_generated(f"{base}/annotations.json", subset, budget))
        for sample in manifest["samples"]:
            member = str(prefix / sample["id"])
            _path(budget.root, member)  # Validate untrusted annotation/archive paths.
            info = _zip_member(archive, member)
            sample["archive_member"] = info.filename
            if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("DA-2K image is not a regular archive member.")
            with archive.open(info) as stream:
                sample["assets"] = [
                    _extract(stream, info.file_size, f"datasets/da2k/{sample['id']}", f"{DA2K.url}#{member}", budget)
                ]
            sample["status"] = "complete"


def _diode_archive_rows(path: Path, root: Path) -> list[dict[str, Any]]:
    """Enumerate all native triples; the devkit index omits 159 validation images."""
    entries: dict[str, set[str]] = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            key = str(PurePosixPath(member.name))
            for suffix, role in (("_depth_mask.npy", "valid_mask"), ("_depth.npy", "depth"), (".png", "rgb")):
                if not key.endswith(suffix):
                    continue
                _path(root, key)
                if not member.isfile():
                    raise ValueError(f"DIODE asset is not a regular file: {key}")
                prefix = key[: -len(suffix)]
                parts = PurePosixPath(prefix).parts
                if (
                    len(parts) != 5
                    or parts[0] != "val"
                    or parts[1] not in {"indoors", "outdoor"}
                    or not re.fullmatch(r"scene_\d+", parts[2])
                    or not re.fullmatch(r"scan_\d+", parts[3])
                ):
                    raise ValueError(f"Unexpected native DIODE asset path: {key}")
                roles = entries.setdefault(prefix, set())
                if role in roles:
                    raise ValueError(f"Duplicate DIODE archive asset: {key}")
                roles.add(role)
                break
    if not entries or any(roles != {"rgb", "depth", "valid_mask"} for roles in entries.values()):
        raise ValueError("DIODE archive has empty/incomplete RGB/depth/mask triples.")
    return [
        {
            "id": key,
            "image_key": f"diode:{key}",
            "domain": PurePosixPath(key).parts[1],
            "scene": PurePosixPath(key).parts[2],
            "assets": [],
        }
        for key in sorted(entries)
    ]


def _fetch_diode(
    count: int | None,
    seed: int,
    excluded: set[str],
    manifest: dict[str, Any],
    base: str,
    budget: Budget,
) -> None:
    index = _download(DIODE_INDEX, f"downloads/{DIODE_INDEX.filename}", budget)
    manifest["sources"].append(index)
    metadata = json.loads(_path(budget.root, index["path"]).read_text())
    rows = []
    for domain, scenes in metadata["val"].items():
        for scene, scans in scenes.items():
            for scan, ids in scans.items():
                for image_id in ids:
                    prefix = f"val/{domain}/{scene}/{scan}/{image_id}"
                    rows.append(
                        {"id": prefix, "image_key": f"diode:{prefix}", "domain": domain, "scene": scene, "assets": []}
                    )
    indexed_keys = {row["id"] for row in rows}
    archive_record = None
    if count is None:
        archive_record = _download(DIODE, f"downloads/{DIODE.filename}", budget)
        print("Indexing complete DIODE archive (the devkit index is incomplete).", flush=True)
        rows = _diode_archive_rows(_path(budget.root, archive_record["path"]), budget.root)
        if len(rows) != 771 or {d: sum(row["domain"] == d for row in rows) for d in ("indoors", "outdoor")} != {
            "indoors": 325,
            "outdoor": 446,
        }:
            raise ValueError("Expected the official 771-image DIODE validation archive (325 indoor, 446 outdoor).")
        if not indexed_keys <= {row["id"] for row in rows}:
            raise ValueError("DIODE devkit references assets absent from the archive.")
    manifest["benchmark"] = {
        "name": "DIODE official validation",
        "full_count": 771,
        "units": "meters",
        "domains": {"indoors": 325, "outdoor": 446},
        "devkit_index_count": len(indexed_keys),
        "selection_source": "complete native archive" if count is None else "legacy devkit subset index",
        "unindexed_archive_images": len({row["id"] for row in rows} - indexed_keys) if count is None else None,
        "validity": "native depth_mask >0; evaluator applies the chosen range; no depth conversion",
    }
    # Interleave deterministic per-domain orders so 40 samples means 20+20.
    groups = [_select([r for r in rows if r["domain"] == d], None, seed, excluded) for d in sorted(metadata["val"])]
    ordered = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
    if count is not None and count > len(ordered):
        raise ValueError(f"Requested {count} DIODE images, only {len(ordered)} eligible.")
    manifest["samples"] = ordered if count is None else ordered[:count]
    _json_write(_path(budget.root, f"{base}/manifest.json"), manifest, budget)
    needed = {}
    for sample in manifest["samples"]:
        for suffix, role in ((".png", "rgb"), ("_depth.npy", "depth"), ("_depth_mask.npy", "valid_mask")):
            needed[sample["id"] + suffix] = (sample, role)
    archive_record = archive_record or _download(DIODE, f"downloads/{DIODE.filename}", budget)
    manifest["sources"].append(archive_record)
    with tarfile.open(_path(budget.root, archive_record["path"]), "r|gz") as archive:
        for member in archive:
            key = str(PurePosixPath(member.name))
            if key not in needed:
                continue
            if not member.isfile():
                raise ValueError(f"Selected DIODE member is not a regular file: {key}")
            sample, role = needed.pop(key)
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                asset = _extract(stream, member.size, f"datasets/diode/{key}", f"{DIODE.url}#{key}", budget)
            sample["assets"].append({**asset, "role": role})
            if len(sample["assets"]) == 3:
                sample["status"] = "complete"
    if needed:
        raise ValueError(f"DIODE archive lacks {len(needed)} selected files; subset is incomplete.")


@contextmanager
def _lock(root: Path) -> Iterator[None]:
    """One writer per root; never delete another process's lock automatically."""
    lock = _path(root, ".omni-data.lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"Downloader lock exists: {lock}. Check for another writer or a stale lock.") from error
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def _fetch_one(
    name: str,
    split: str,
    count: int | None,
    args: argparse.Namespace,
    excluded: set[str],
    budget: Budget,
) -> None:
    tag = f"{name}-{split}-{args.role}-{'full' if count is None else count}-seed{args.seed}"
    # Different exclusion lists must never overwrite an existing subset recipe.
    exclusion_hash = hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest()
    if excluded:
        tag += f"-exclude{exclusion_hash[:12]}"
    base = f"manifests/{tag}"
    path = _path(budget.root, f"{base}/manifest.json")
    manifest: dict[str, Any] = {
        "schema": 1,
        "downloader_version": __version__,
        "downloader_sha256": _hash(Path(__file__)),
        "dataset": name,
        "version": (
            "eigen-benchmark-652-improved-b017a816"
            if name == "kitti" and split == "eigen_benchmark"
            else DATASETS[name]["version"]
        ),
        "split": split,
        "role": args.role,
        "seed": args.seed,
        "requested_images": count,
        "exclusion_sha256": exclusion_hash,
        "terms": DATASETS[name]["terms"],
        "license_note": DATASETS[name]["license"],
        "license_acknowledged": True,
        "sampling": "sha256-image-key" if name != "diode" else "sha256-with-domain-interleave",
        "status": "incomplete",
        "samples": [],
        "sources": [],
        "annotations": [],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("schema") != 1 or any(
            previous.get(k) != manifest[k]
            for k in ("dataset", "version", "split", "role", "seed", "requested_images", "exclusion_sha256")
        ):
            raise ValueError(f"Existing manifest has another recipe; choose a different root: {path}")
    _json_write(path, manifest, budget)
    try:
        if name in {"coco", "lvis"}:
            _fetch_coco(name, split, count, args.seed, excluded, manifest, base, budget)
        elif name == "da2k":
            _fetch_da2k(count, args.seed, excluded, manifest, base, budget)
        elif name == "diode":
            _fetch_diode(count, args.seed, excluded, manifest, base, budget)
        else:
            # Optional HDF5/scipy dependencies and numeric code are needed only by
            # the benchmark backends, not list/help/dry-run or ordinary downloads.
            from omni.depth_data import fetch_kitti, fetch_nyuv2

            backend = fetch_nyuv2 if name == "nyuv2" else fetch_kitti
            backend(count, args.seed, excluded, manifest, base, budget)
        manifest["status"] = "complete"
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        manifest["error"] = str(error)
        raise
    finally:
        _json_write(path, manifest, budget)
    print(f"Complete: {len(manifest['samples'])} images → {path}")


def _manifests(root: Path) -> list[Path]:
    return sorted([*(root / "manifests").glob("*/manifest.json"), *(root / "derived/depth").glob("*/manifest.json")])


def _status(root: Path, verify: bool) -> int:
    """Report incomplete subsets and optionally rehash every recorded artifact."""
    failures = 0
    checked: set[str] = set()
    for path in _manifests(root):
        manifest = json.loads(path.read_text())
        complete = sum(row.get("status") == "complete" for row in manifest["samples"])
        print(f"{path.parent.name}: {manifest['status']}, {complete}/{len(manifest['samples'])} selected images")
        if manifest["status"] != "complete":
            failures += 1
            if manifest.get("error"):
                print(f"  {manifest['error']}")
        if verify:
            records = manifest["sources"] + manifest["annotations"]
            records += [asset for row in manifest["samples"] for asset in row.get("assets", [])]
            for record in records:
                if record["path"] in checked:
                    continue
                checked.add(record["path"])
                asset = _path(root, record["path"])
                if not asset.is_file() or asset.stat().st_size != record["bytes"] or _hash(asset) != record["sha256"]:
                    print(f"  FAILED integrity: {record['path']}")
                    failures += 1
    for path in sorted((root / "collections").glob("*/collection.json")):
        from omni.collection import collection_records

        collection = json.loads(path.read_text())
        print(f"{path.parent.name}: collection, {collection['counts']}")
        if verify:
            for record in collection_records(root, collection):
                if record["path"] in checked:
                    continue
                checked.add(record["path"])
                asset = _path(root, record["path"])
                if not asset.is_file() or asset.stat().st_size != record["bytes"] or _hash(asset) != record["sha256"]:
                    print(f"  FAILED integrity: {record['path']}")
                    failures += 1
    if not _manifests(root):
        print(f"No subset manifests in {root}")
    if verify:
        print(f"Verified {len(checked)} distinct files; {failures} failure(s).")
    return int(failures > 0)


def add_parser(subparsers: Any) -> None:
    """Register data commands without importing model/deep-learning dependencies."""
    parser = subparsers.add_parser("data", help="Download deterministic dataset subsets")
    commands = parser.add_subparsers(dest="data_command", required=True)
    commands.add_parser("list", help="List supported datasets")
    default_root = os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")
    for command in ("status", "verify"):
        sub = commands.add_parser(command, help=f"{command.title()} recorded subsets")
        sub.add_argument("--root", type=Path, default=Path(default_root))
    fetch = commands.add_parser("fetch", help="Fetch selected data; see dry-run for archive/range costs")
    fetch.add_argument("dataset", nargs="?", choices=sorted(DATASETS))
    fetch.add_argument("--profile", choices=sorted(PROFILES))
    fetch.add_argument("--root", type=Path, default=Path(default_root))
    fetch.add_argument("--split", choices=["train", "val", "test", "eigen", "eigen_benchmark"])
    selection = fetch.add_mutually_exclusive_group()
    selection.add_argument("--max-images", type=int, help="Image count for a single dataset (default: 100)")
    selection.add_argument("--full", action="store_true", help="All images in this dataset split")
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--role", choices=["smoke", "train", "dev", "eval"], default="smoke")
    fetch.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="Exclude these image keys")
    fetch.add_argument("--accept-terms", action="store_true", help="Acknowledge source terms; not a rights guarantee")
    fetch.add_argument("--dry-run", action="store_true", help="Offline estimate only; no network or writes")
    fetch.add_argument("--max-transfer-gb", type=float, default=10)
    fetch.add_argument("--max-storage-gb", type=float, default=30)
    fetch.add_argument("--reserve-gb", type=float, default=1)
    labels = commands.add_parser("label-depth", help="Generate relative inverse-depth labels with Apache DA3MONO-LARGE")
    labels.add_argument("--root", type=Path, default=Path(default_root))
    labels.add_argument(
        "--manifest", type=Path, nargs="+", required=True, help="Completed COCO/LVIS train/dev manifests"
    )
    labels.add_argument("--max-images", type=int, help="Limit this pilot run across all supplied manifests")
    labels.add_argument("--batch-size", type=int, default=2)
    labels.add_argument("--workers", type=int, default=4, help="CPU image loading/preprocessing threads")
    labels.add_argument("--write-workers", type=int, default=2, help="Background array encoding/writing threads")
    labels.add_argument("--prefetch", type=int, default=16, help="Bounded lookahead and shape-bucketing capacity")
    labels.add_argument("--process-res", type=int, default=504, help="Teacher longest-side resolution, multiple of 14")
    labels.add_argument("--label-size", type=int, default=312, help="Saved square grid; maps the entire original image")
    labels.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    labels.add_argument("--storage-dtype", choices=["float32", "float16"], default="float32")
    labels.add_argument("--device", default="auto")
    labels.add_argument("--sky-threshold", type=float, default=0.3, help="Invalidate sky >= threshold (not confidence)")
    labels.add_argument("--max-storage-gb", type=float, default=30)
    labels.add_argument("--reserve-gb", type=float, default=1)
    labels.add_argument(
        "--dry-run", action="store_true", help="Validate inputs/estimate label storage; no model download"
    )
    prepare = commands.add_parser("prepare", help="Join COCO annotations and DA3 labels into train/val indexes")
    prepare.add_argument("--root", type=Path, default=Path(default_root))
    prepare.add_argument("--name", default="omni-pilot-v1", help="New immutable collection name")
    prepare.add_argument("--train-manifest", type=Path, required=True)
    prepare.add_argument("--val-manifest", type=Path, required=True, help="Existing COCO dev-role selection")
    prepare.add_argument("--depth-manifest", type=Path, required=True)
    prepare.add_argument(
        "--eval-manifest", type=Path, nargs="+", help="Pin separate held-out benchmarks; never add to train/val"
    )
    prepare.add_argument("--dry-run", action="store_true", help="Validate all joins/checksums without writing")


def run(args: argparse.Namespace) -> int:
    """Execute a parsed data command, returning a process exit status."""
    try:
        if args.data_command == "prepare":
            from omni.collection import prepare_collection

            return prepare_collection(args)
        if args.data_command == "label-depth":
            from omni.depth_labels import run_labels

            return run_labels(args)
        if args.data_command == "list":
            for name, dataset in DATASETS.items():
                print(f"{name:12} READY    {dataset['version']}  splits={','.join(dataset['sources'])}")
                print(f"  {dataset['license']} {dataset['terms']}")
            return 0
        root = args.root.expanduser().resolve()
        if args.data_command in {"status", "verify"}:
            return _status(root, args.data_command == "verify")
        if bool(args.dataset) == bool(args.profile):
            raise ValueError("Choose exactly one dataset or --profile.")
        if args.profile and (args.split or args.max_images is not None or args.full):
            raise ValueError("--split/--max-images/--full apply to single datasets, not profiles.")
        if args.max_images is not None and args.max_images <= 0:
            raise ValueError("--max-images must be positive.")
        if not all(0 < n < float("inf") for n in (args.max_transfer_gb, args.max_storage_gb)):
            raise ValueError("Transfer/storage budgets must be positive finite GB values.")
        if not 0 <= args.reserve_gb < float("inf"):
            raise ValueError("--reserve-gb must be nonnegative and finite.")
        jobs = []
        for name, count in (
            PROFILES[args.profile].items()
            if args.profile
            else [(args.dataset, None if args.full else args.max_images or 100)]
        ):
            split = args.split or next(iter(DATASETS[name]["sources"]))
            if split not in DATASETS[name]["sources"]:
                raise ValueError(f"{name} supports only splits {tuple(DATASETS[name]['sources'])}.")
            if args.role in {"train", "dev"} and split != "train":
                raise ValueError("Use a train split for training/development; reserve benchmark splits for evaluation.")
            jobs.append((name, split, count))
        if args.dry_run:
            known = 0
            print(f"Root: {root}\nOffline estimate; no network, metadata downloads or file writes.")
            seen = set()
            for name, split, count in jobs:
                source = DATASETS[name]["sources"][split]
                ranged = DATASETS[name].get("range_primary", False)
                if source.filename not in seen and not ranged:
                    known += source.size or 0
                    seen.add(source.filename)
                print(
                    f"{name}/{split}: {'FULL' if count is None else count} images; "
                    f"{'ranged container' if ranged else 'primary source'}="
                    f"{source.size / GB if source.size else 'unknown'} GB; {DATASETS[name]['terms']}"
                )
                if "download_note" in DATASETS[name]:
                    print(f"  {DATASETS[name]['download_note']}")
            print(f"Known non-ranged primary-source transfer: {known / GB:.3f} GB (not a total bound).")
            print("Image payloads, retained bytes and peak extraction size depend on metadata; unknown at this stage.")
            print(
                "COCO/LVIS/DA-2K/DIODE need source packages; NYUv2/KITTI use byte ranges. "
                "Fetch enforces transfer/storage/free-space caps."
            )
            return 0
        if not args.accept_terms:
            raise ValueError(
                "Review `omni data list` source terms, then pass --accept-terms. This does not clear image rights."
            )
        if any(name == "nyuv2" for name, _, _ in jobs) and any(
            find_spec(module) is None for module in ("h5py", "scipy")
        ):
            raise ValueError('NYUv2 requires optional readers: python -m pip install -e ".[data]"')
        excluded: set[str] = set()
        for manifest_path in args.exclude_manifest:
            excluded.update(row["image_key"] for row in json.loads(manifest_path.read_text())["samples"])
        root.mkdir(parents=True, exist_ok=True)
        with _lock(root):
            budget = Budget(
                root, int(args.max_transfer_gb * GB), int(args.max_storage_gb * GB), int(args.reserve_gb * GB)
            )
            for name, split, count in jobs:
                _fetch_one(name, split, count, args, excluded, budget)
            print(
                f"Transferred this command: {budget.transferred / GB:.3f} GB; root storage: {budget.stored / GB:.3f} GB"
            )
        return 0
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"Data error: {error}", file=sys.stderr)
        return 1
