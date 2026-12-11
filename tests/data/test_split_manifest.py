"""Split manifests: one scan, few opens, exact round-trip and no re-listing."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omni.data.image_source import read_split, scan_image_directory, write_split


class SplitManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write(self, count: int) -> list[str]:
        """Write ``count`` flat files and return their relative paths."""
        relatives = []
        for index in range(count):
            relative = f"img-{index:05d}.jpg"
            (self.images / relative).write_bytes(b"x" * 3)
            relatives.append(relative)
        return relatives

    def _holdout(self, relatives: list[str]) -> Path:
        """Write a holdout file forcing the given relatives into validation."""
        path = self.root / "holdout.txt"
        path.write_text("\n".join(relatives) + "\n")
        return path

    def _scan(self, *, split_out: Path | None = None) -> list[dict]:
        """Scan the fixture images with a holdout large enough for the floor."""
        relatives = [f"img-{index:05d}.jpg" for index in range(150)]
        rows = scan_image_directory(
            self.images,
            holdout=self._holdout(relatives[:120]),
            split_out=split_out,
        )
        return rows

    def test_scan_calls_scandir_exactly_once(self) -> None:
        self._write(150)
        real_scandir = os.scandir
        calls: list[object] = []

        def counted(path: object = ".") -> object:
            calls.append(path)
            return real_scandir(path)  # type: ignore[arg-type]

        with patch("os.scandir", counted):
            self._scan()
        self.assertEqual(len(calls), 1)

    def test_split_write_uses_at_most_three_opens(self) -> None:
        self._write(150)
        real_open = builtins.open
        calls: list[object] = []

        def counted(file: object, *args: object, **kwargs: object) -> object:
            calls.append(file)
            return real_open(file, *args, **kwargs)  # type: ignore[arg-type]

        with patch("builtins.open", counted):
            self._scan(split_out=self.root / "splits")
        self.assertLessEqual(len(calls), 3)

    def test_write_then_read_round_trips_the_scanned_rows(self) -> None:
        self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        loaded = read_split(split, self.images)
        self.assertEqual(scanned, loaded)
        manifest = json.loads((split / "manifest.json").read_text())
        self.assertEqual(manifest["kind"], "omni-image-split")
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["image_root"], str(self.images.resolve()))
        self.assertEqual(manifest["counts"], {"train": 30, "valid": 120})
        self.assertEqual(manifest["train_txt_sha256"],
                         hashlib.sha256((split / "train.txt").read_bytes()).hexdigest())
        self.assertEqual(manifest["val_txt_sha256"],
                         hashlib.sha256((split / "val.txt").read_bytes()).hexdigest())

    def test_read_split_never_lists_and_bounds_stats_per_path(self) -> None:
        relatives = self._write(150)
        split = self.root / "splits"
        self._scan(split_out=split)
        real_stat = os.stat
        counts: dict[str, int] = {}

        def counted_stat(path: object, *args: object, **kwargs: object) -> object:
            name = os.path.basename(str(path))
            if name in set(relatives):
                counts[name] = counts.get(name, 0) + 1
            return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

        def forbidden(*args: object, **kwargs: object) -> object:
            raise AssertionError("read_split must not list the image directory")

        with (
            patch("os.listdir", forbidden),
            patch("os.scandir", forbidden),
            patch("os.stat", counted_stat),
        ):
            loaded = read_split(split, self.images)
        self.assertEqual(len(loaded), 150)
        # One stat per image plus the symlink-safe resolution done by ``safe_path``.
        self.assertTrue(all(count <= 3 for count in counts.values()), counts)
        self.assertEqual(set(counts), set(relatives))
        self.assertLessEqual(max(counts.values()), 3)

    def test_tampering_with_the_train_list_changes_its_digest(self) -> None:
        split = self.root / "splits"
        meta = {"image_root": str(self.images), "algorithm": "manual", "seed": 1,
                "holdout_fraction": 0.1, "holdout_file": None}
        write_split(split, ["a.jpg"], [], meta)
        first = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
        self.assertEqual(first, hashlib.sha256(b"a.jpg\n").hexdigest())
        write_split(split, ["a.jpg", "b.jpg"], [], meta)
        second = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b"a.jpg\nb.jpg\n").hexdigest())

    def test_read_split_rejects_a_mismatched_image_root(self) -> None:
        self._write(150)
        split = self.root / "splits"
        self._scan(split_out=split)
        other = self.root / "other"
        other.mkdir()
        with self.assertRaisesRegex(ValueError, "image root"):
            read_split(split, other)

    def test_read_split_accepts_a_portable_manifest_from_another_root(self) -> None:
        self._write(150)
        split = self.root / "splits"
        self._scan(split_out=split)
        manifest = json.loads((split / "manifest.json").read_text())
        manifest["portable"] = True
        (split / "manifest.json").write_text(json.dumps(manifest))
        moved = self.root / "moved"
        moved.mkdir()
        for entry in self.images.iterdir():
            (moved / entry.name).write_bytes(entry.read_bytes())
        self.assertEqual(len(read_split(split, moved)), 150)

    def test_read_split_requires_a_manifest(self) -> None:
        (self.root / "splits").mkdir()
        with self.assertRaisesRegex(ValueError, "without --split"):
            read_split(self.root / "splits", self.images)


if __name__ == "__main__":
    unittest.main()
