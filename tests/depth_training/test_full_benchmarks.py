"""Full DIODE inventory and improved KITTI fixtures, with no external downloads."""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

from omni.depth_training.generate_data import download as dl
from omni.depth_training.generate_data.benchmarks import (
    KITTI_ANNOTATED_URL,
    KITTI_HOST,
    _decode_improved_depth,
    _fetch_kitti_improved,
    _improved_member,
    _kitti_rows,
)


def record(root: Path, path: Path) -> dict[str, Any]:
    return {"path": path.relative_to(root).as_posix(), "sha256": dl._hash(path), "bytes": path.stat().st_size}


def array_bytes(array: Any) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def png_bytes(array: Any) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


class FullBenchmarkTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-full-benchmark-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "downloads").mkdir()

    def test_full_diode_includes_images_absent_from_devkit(self) -> None:
        archive = self.root / "downloads/diode-val.tar.gz"
        index = self.root / "downloads/diode_meta.json"
        metadata: dict[str, Any] = {"val": {}}
        rgb = png_bytes(np.zeros((2, 3, 3), dtype=np.uint8))
        depth = array_bytes(np.ones((2, 3, 1), dtype=np.float32))
        mask = array_bytes(np.ones((2, 3), dtype=np.float32))
        with tarfile.open(archive, "w:gz") as stream:
            for domain, total, indexed in (("indoors", 325, 220), ("outdoor", 446, 392)):
                names = []
                for i in range(total):
                    name = f"00001_00001_{domain}_{i:03d}_000"
                    prefix = f"val/{domain}/scene_00001/scan_00001/{name}"
                    for suffix, payload in ((".png", rgb), ("_depth.npy", depth), ("_depth_mask.npy", mask)):
                        member = tarfile.TarInfo(prefix + suffix)
                        member.size = len(payload)
                        stream.addfile(member, io.BytesIO(payload))
                    if i < indexed:
                        names.append(name)
                metadata["val"][domain] = {"scene_00001": {"scan_00001": names}}
        index.write_text(json.dumps(metadata))
        self.assertEqual(len(dl._diode_archive_rows(archive, self.root)), 771)
        manifest: dict[str, Any] = {"sources": [], "samples": [], "annotations": []}
        budget = dl.Budget(self.root, 0, 100_000_000, 0)

        def download(source: dl.Source, relative: str, budget: dl.Budget) -> dict[str, Any]:
            return record(self.root, archive if source == dl.DIODE else index)

        with patch("omni.depth_training.generate_data.download._download", side_effect=download):
            dl._fetch_diode(None, 42, set(), manifest, "manifests/full-diode", budget)
        self.assertEqual(len(manifest["samples"]), 771)
        self.assertTrue(all(s["status"] == "complete" and len(s["assets"]) == 3 for s in manifest["samples"]))
        self.assertEqual(manifest["benchmark"]["devkit_index_count"], 612)
        self.assertEqual(manifest["benchmark"]["unindexed_archive_images"], 159)
        full_keys = {s["image_key"] for s in manifest["samples"]}
        subset: dict[str, Any] = {"sources": [], "samples": [], "annotations": []}
        with patch("omni.depth_training.generate_data.download._download", side_effect=download):
            dl._fetch_diode(50, 42, set(), subset, "manifests/subset-diode", budget)
        self.assertEqual(sum(s["domain"] == "indoors" for s in subset["samples"]), 25)
        self.assertTrue({s["image_key"] for s in subset["samples"]} <= full_keys)

    def test_diode_archive_rejects_missing_duplicate_and_unsafe_assets(self) -> None:
        prefix = "val/indoors/scene_00001/scan_00001/image"
        for case, names in (
            ("missing", [prefix + ".png"]),
            ("duplicate", [prefix + ".png", prefix + ".png"]),
            ("traversal", ["../outside.png"]),
        ):
            path = self.root / f"{case}.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                for name in names:
                    info = tarfile.TarInfo(name)
                    info.size = 1
                    archive.addfile(info, io.BytesIO(b"x"))
            with self.subTest(case=case), self.assertRaises(ValueError):
                dl._diode_archive_rows(path, self.root)

    def test_improved_kitti_native_gt_range_fixture_and_resume(self) -> None:
        folder = "2011_09_26/2011_09_26_drive_0002_sync"
        drive = folder.split("/")[1]
        index = self.root / "downloads/index.txt"
        index.write_text("\n".join(f"{folder} {i} l" for i in range(652)) + "\n")
        gt = np.array([[0, 256, 512], [2560, 128, 65535]], dtype=np.uint16)
        rgb = png_bytes(np.zeros((2, 3, 3), dtype=np.uint8))
        png = png_bytes(gt)
        target_stream, raw_stream = io.BytesIO(), io.BytesIO()
        with zipfile.ZipFile(target_stream, "w") as archive, zipfile.ZipFile(raw_stream, "w") as raw:
            for i in range(652):
                split = "val" if i % 2 else "train"
                archive.writestr(f"{split}/{drive}/proj_depth/groundtruth/image_02/{i:010d}.png", png)
                raw.writestr(f"{folder}/image_02/data/{i:010d}.png", rgb)
        target_body, raw_body = target_stream.getvalue(), raw_stream.getvalue()
        bodies = {KITTI_ANNOTATED_URL: target_body, f"{KITTI_HOST}/{drive.removesuffix('_sync')}/{drive}.zip": raw_body}

        class FixtureReader(io.BytesIO):
            def __init__(self, url: str, budget: dl.Budget) -> None:
                super().__init__(bodies[url])
                self.url, self.validator, self.size = url, '"fixture-validator"', len(bodies[url])

        def download(source: dl.Source, relative: str, budget: dl.Budget) -> dict[str, Any]:
            return record(self.root, index)

        budget = dl.Budget(self.root, 0, 100_000_000, 0)
        for _ in range(2):
            manifest: dict[str, Any] = {"split": "eigen_benchmark", "sources": [], "samples": [], "annotations": []}
            with (
                patch("omni.depth_training.generate_data.benchmarks._RangeReader", FixtureReader),
                patch("omni.depth_training.generate_data.benchmarks.KITTI_ANNOTATED_SIZE", len(target_body)),
                patch("omni.depth_training.generate_data.download._download", side_effect=download),
            ):
                _fetch_kitti_improved(2, 42, set(), manifest, "manifests/improved", budget)
            self.assertEqual(manifest["benchmark"]["full_count"], 652)
            self.assertEqual(len(manifest["samples"]), 2)
            for sample in manifest["samples"]:
                assets = {a["role"]: a for a in sample["assets"]}
                self.assertEqual(set(assets), {"rgb", "depth_png", "depth", "valid_mask"})
                depth = np.load(self.root / assets["depth"]["path"], allow_pickle=False)
                valid = np.load(self.root / assets["valid_mask"]["path"], allow_pickle=False)
                np.testing.assert_array_equal(depth, gt.astype(np.float32) / 256)
                np.testing.assert_array_equal(valid, gt > 0)
                self.assertEqual(depth.dtype, np.float32)
                self.assertEqual(valid.dtype, bool)

    def test_improved_png_and_native_split_guards(self) -> None:
        path = self.root / "depth.png"
        Image.fromarray(np.ones((2, 3), dtype=np.uint8)).save(path)
        with self.assertRaises(ValueError):
            _decode_improved_depth(path, (3, 2))
        Image.fromarray(np.array([[0, 256, 512], [2560, 128, 65535]], dtype=np.uint16)).save(path)
        np.testing.assert_array_equal(_decode_improved_depth(path, (3, 2)), [[0, 1, 2], [10, 0.5, 65535 / 256]])
        with self.assertRaises(ValueError):
            _decode_improved_depth(path, (2, 3))
        folder = "2011_09_26/2011_09_26_drive_0002_sync"
        rows = _kitti_rows([f"{folder} 1 l", f"{folder} 2 l"], 2)
        self.assertEqual(rows[1]["benchmark_index"], 1)
        self.assertTrue(rows[0]["id"].endswith("0000000001"))
        with self.assertRaises(ValueError):
            _kitti_rows([f"{folder} 1 l", f"{folder} 01 l"], 2)
        stream = io.BytesIO()
        suffix = "2011_09_26_drive_0002_sync/proj_depth/groundtruth/image_02/0000000001.png"
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("train/" + suffix, b"a")
            archive.writestr("val/" + suffix, b"b")
        with zipfile.ZipFile(stream) as archive, self.assertRaises(ValueError):
            _improved_member(archive, rows[0])


if __name__ == "__main__":
    unittest.main()
