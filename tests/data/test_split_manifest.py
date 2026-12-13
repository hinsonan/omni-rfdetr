"""Split manifests: one scan, few opens, exact round-trip and no re-listing."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from omni.data.image_source import (
    read_split,
    read_split_index,
    read_split_rows,
    scan_image_directory,
    write_split,
)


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

    def test_read_split_reuses_the_index_without_touching_images(self) -> None:
        relatives = self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        self.assertTrue((split / "rows.idx").is_file())
        images = set(relatives)
        real_stat, real_lstat = os.stat, os.lstat

        def guard(original: object) -> object:
            """Reject a metadata call naming an image, delegating everything else."""

            def checked(path: object, *args: object, **kwargs: object) -> object:
                if os.path.basename(str(path)) in images:
                    raise AssertionError(f"read_split touched image metadata: {path}")
                return original(path, *args, **kwargs)  # type: ignore[operator]

            return checked

        def forbidden(*args: object, **kwargs: object) -> object:
            raise AssertionError("read_split must not list the image directory")

        with (
            patch("os.listdir", forbidden),
            patch("os.scandir", forbidden),
            patch("os.stat", guard(real_stat)),
            patch("os.lstat", guard(real_lstat)),
        ):
            loaded = read_split(split, self.images)
        self.assertEqual(loaded, scanned)

    def test_read_split_without_index_stats_each_image_once_and_rewrites_it(self) -> None:
        relatives = self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        (split / "rows.idx").unlink()
        images = set(relatives)
        counts: dict[str, int] = {}
        real_lstat = os.lstat

        def counted_lstat(path: object, *args: object, **kwargs: object) -> object:
            name = os.path.basename(str(path))
            if name in images:
                counts[name] = counts.get(name, 0) + 1
            return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

        with patch("os.lstat", counted_lstat):
            loaded = read_split(split, self.images)
        self.assertEqual(loaded, scanned)
        self.assertEqual(set(counts), images)
        self.assertEqual(max(counts.values()), 1)
        self.assertTrue((split / "rows.idx").is_file())
        self.assertEqual(read_split(split, self.images), scanned)

    def test_corrupt_index_falls_back_and_is_replaced(self) -> None:
        self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        index = split / "rows.idx"
        index.write_bytes(b"not an index")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(read_split(split, self.images), scanned)
        self.assertIn("is unusable", stderr.getvalue())
        self.assertNotEqual(index.read_bytes(), b"not an index")

    def test_scan_index_is_accepted_and_bound_to_the_written_manifest(self) -> None:
        self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        rows, cached, paths, digests = read_split_rows(split, self.images)
        self.assertIs(cached, True)
        self.assertEqual(rows, scanned)
        self.assertEqual(paths, [(row["sample_id"], row["partition"]) for row in scanned])
        self.assertEqual((paths, digests), read_split_index(split, self.images))
        manifest_bytes = (split / "manifest.json").read_bytes()
        self.assertEqual(digests["manifest_sha256"], hashlib.sha256(manifest_bytes).hexdigest())

    def test_read_split_rows_without_index_returns_the_same_paths_and_digests(self) -> None:
        self._write(150)
        split = self.root / "splits"
        scanned = self._scan(split_out=split)
        (split / "rows.idx").unlink()
        rows, cached, paths, digests = read_split_rows(split, self.images)
        self.assertIs(cached, False)
        self.assertEqual(rows, scanned)
        self.assertEqual((paths, digests), read_split_index(split, self.images))

    def test_index_binding_follows_the_lists_and_root(self) -> None:
        self._write(150)
        split = self.root / "splits"
        self._scan(split_out=split)
        index = split / "rows.idx"
        original = index.read_bytes()
        (split / "train.txt").write_text("different.jpg\n")
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            read_split(split, self.images)
        self.assertEqual(index.read_bytes(), original)

    def test_portable_split_is_read_but_never_indexed(self) -> None:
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
        before = (split / "rows.idx").read_bytes()
        self.assertEqual(len(read_split(split, moved)), 150)
        self.assertEqual((split / "rows.idx").read_bytes(), before)

    def test_tampering_with_the_train_list_changes_its_digest(self) -> None:
        split = self.root / "splits"
        meta = {"image_root": str(self.images), "algorithm": "manual", "seed": 1,
                "holdout_fraction": 0.1, "holdout_file": None}
        write_split(split, ["a.jpg"], [], meta)
        first = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
        self.assertEqual(first, hashlib.sha256(b"a.jpg\n").hexdigest())
        document = write_split(split, ["a.jpg", "b.jpg"], [], meta)
        second = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b"a.jpg\nb.jpg\n").hexdigest())
        self.assertEqual(document["train_txt_sha256"], second)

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

    def test_threaded_stat_failure_names_the_missing_image(self) -> None:
        for index in range(1500):
            (self.images / f"img-{index:05d}.jpg").write_bytes(b"x" * 3)
        relatives = [f"img-{index:05d}.jpg" for index in range(1500)]
        split = self.root / "splits"
        with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "4"}):
            scan_image_directory(self.images, holdout=self._holdout(relatives[:300]), split_out=split)
            (split / "rows.idx").unlink()
            (self.images / "img-00700.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "missing file: 'img-00700.jpg'"):
                read_split(split, self.images)

    def test_read_split_requires_a_manifest(self) -> None:
        (self.root / "splits").mkdir()
        with self.assertRaisesRegex(ValueError, "without --split"):
            read_split(self.root / "splits", self.images)


if __name__ == "__main__":
    unittest.main()
