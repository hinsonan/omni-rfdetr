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
from factories import manifest_asset_record
from PIL import Image

from omni.core.storage import Budget
from omni.data.diode import diode_archive_rows, fetch_diode
from omni.data.kitti import (
    KITTI_ANNOTATED_URL,
    KITTI_RAW_BASE_URL,
    decode_improved_depth,
    fetch_kitti_improved,
    improved_member,
    kitti_rows,
)
from omni.data.sources import DIODE, Source
from omni.data.subset import FetchJob, SubsetWriter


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
        (self.root / "raw/diode/2019-depth").mkdir(parents=True)
        (self.root / "raw/kitti/eigen-b017a816").mkdir(parents=True)

    def test_full_diode_includes_images_absent_from_devkit(self) -> None:
        archive = self.root / "raw/diode/2019-depth/diode-val.tar.gz"
        index = self.root / "raw/diode/2019-depth/diode_meta.json"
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
        self.assertEqual(len(diode_archive_rows(archive, self.root)), 771)
        manifest: dict[str, Any] = {"sources": [], "samples": [], "annotations": []}
        budget = Budget(self.root, 0, 100_000_000, 0)

        def download(source: Source, relative: str, budget: Budget) -> dict[str, Any]:
            return manifest_asset_record(self.root, archive if source == DIODE else index)

        with patch("omni.data.fetch.download", side_effect=download), patch(
            "omni.data.diode.download", side_effect=download
        ):
            job = FetchJob("diode", "val", None, 42, "smoke", frozenset())
            fetch_diode(job, SubsetWriter(self.root, "selections/full-diode", manifest, budget))
        self.assertEqual(len(manifest["samples"]), 771)
        self.assertTrue(all(s["status"] == "complete" and len(s["assets"]) == 3 for s in manifest["samples"]))
        self.assertEqual(manifest["benchmark"]["devkit_index_count"], 612)
        self.assertEqual(manifest["benchmark"]["unindexed_archive_images"], 159)
        full_keys = {s["image_key"] for s in manifest["samples"]}
        subset: dict[str, Any] = {"sources": [], "samples": [], "annotations": []}
        with patch("omni.data.fetch.download", side_effect=download), patch(
            "omni.data.diode.download", side_effect=download
        ):
            job = FetchJob("diode", "val", 50, 42, "smoke", frozenset())
            fetch_diode(job, SubsetWriter(self.root, "selections/subset-diode", subset, budget))
        self.assertEqual(sum(s["domain"] == "indoors" for s in subset["samples"]), 25)
        self.assertTrue({s["image_key"] for s in subset["samples"]} <= full_keys)
        self.assertEqual(subset["benchmark"]["selection_source"], "complete native archive")
        self.assertEqual(subset["benchmark"]["unindexed_archive_images"], 159)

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
                diode_archive_rows(path, self.root)

    def test_improved_kitti_native_gt_range_fixture_and_resume(self) -> None:
        folder = "2011_09_26/2011_09_26_drive_0002_sync"
        drive = folder.split("/")[1]
        index = self.root / "raw/kitti/eigen-b017a816/index.txt"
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
        drive_url = f"{KITTI_RAW_BASE_URL}/{drive.removesuffix('_sync')}/{drive}.zip"
        bodies = {KITTI_ANNOTATED_URL: target_body, drive_url: raw_body}

        class FixtureReader(io.BytesIO):
            def __init__(self, url: str, budget: Budget) -> None:
                super().__init__(bodies[url])
                self.url, self.validator, self.size = url, '"fixture-validator"', len(bodies[url])

        def download(source: Source, relative: str, budget: Budget) -> dict[str, Any]:
            return manifest_asset_record(self.root, index)

        budget = Budget(self.root, 0, 100_000_000, 0)
        for _ in range(2):
            manifest: dict[str, Any] = {"split": "eigen_benchmark", "sources": [], "samples": [], "annotations": []}
            with (
                patch("omni.data.kitti.RangeReader", FixtureReader),
                patch("omni.data.kitti.KITTI_ANNOTATED_SIZE", len(target_body)),
                patch("omni.data.fetch.download", side_effect=download),
                patch("omni.data.kitti.download", side_effect=download),
            ):
                job = FetchJob("kitti", "eigen_benchmark", 2, 42, "smoke", frozenset())
                fetch_kitti_improved(job, SubsetWriter(self.root, "selections/improved", manifest, budget))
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
            decode_improved_depth(path, (3, 2))
        Image.fromarray(np.array([[0, 256, 512], [2560, 128, 65535]], dtype=np.uint16)).save(path)
        np.testing.assert_array_equal(decode_improved_depth(path, (3, 2)), [[0, 1, 2], [10, 0.5, 65535 / 256]])
        with self.assertRaises(ValueError):
            decode_improved_depth(path, (2, 3))
        folder = "2011_09_26/2011_09_26_drive_0002_sync"
        rows = kitti_rows([f"{folder} 1 l", f"{folder} 2 l"], 2)
        self.assertEqual(rows[1]["benchmark_index"], 1)
        self.assertTrue(rows[0]["id"].endswith("0000000001"))
        with self.assertRaises(ValueError):
            kitti_rows([f"{folder} 1 l", f"{folder} 01 l"], 2)
        stream = io.BytesIO()
        suffix = "2011_09_26_drive_0002_sync/proj_depth/groundtruth/image_02/0000000001.png"
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("train/" + suffix, b"a")
            archive.writestr("val/" + suffix, b"b")
        with zipfile.ZipFile(stream) as archive, self.assertRaises(ValueError):
            improved_member(archive, rows[0])

    def test_kitti_calibration_split_fields_lidar_x_gt_zero_and_signed_depth_guard(self) -> None:
        from omni.data.kitti import _project_lidar

        cam_calib = self.root / "calib_cam_to_cam.txt"
        cam_calib.write_text(
            "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
            "P_rect_02: 1 0 2 0 0 1 1 0 0 0 1 0\n"
            "P_rect_03: 1 0 2 0 0 1 1 0 0 0 1 0\n"
        )
        velo_calib = self.root / "calib_velo_to_cam.txt"
        velo_calib.write_text(
            "R: 0 -1 0 0 0 -1 1 0 0\n"
            "T: 0 0 0\n"
        )
        # First point has x=0 (must be dropped by x > 0), second has x=5.0 -> camera z=5, u=2-1=1, v=1-1=0.
        lidar = self.root / "scan.bin"
        pts = np.array([[0.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, 1.0]], dtype="<f4")
        lidar.write_bytes(pts.tobytes())
        depth = _project_lidar(lidar, cam_calib, velo_calib, "image_02", 4, 3)
        self.assertEqual(float(depth[0, 1]), 5.0)
        self.assertEqual(int((depth > 0).sum()), 1)

        # Signed integer array with a negative entry must be rejected by decode_improved_depth.
        path = self.root / "signed.png"
        Image.fromarray(np.array([[0, 256], [512, 1024]], dtype=np.uint16)).save(path)
        signed = np.array([[-1, 256], [512, 1024]], dtype=np.int32)
        with patch("omni.data.kitti.np.asarray", return_value=signed), self.assertRaises(ValueError):
            decode_improved_depth(path, (2, 2))


if __name__ == "__main__":
    unittest.main()
