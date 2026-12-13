"""Image source scanning: extensions, seeded splits, holdouts and guards."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from omni.data.image_source import scan_image_directory


class ImageSourceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_flat(self, count: int, *, prefix: str = "img", ext: str = ".jpg",
                   size: int = 3, start: int = 0) -> list[str]:
        """Write ``count`` flat image files and return their relative paths."""
        relatives = []
        for index in range(start, start + count):
            relative = f"{prefix}-{index:05d}{ext}"
            (self.images / relative).write_bytes(b"x" * size)
            relatives.append(relative)
        return relatives

    def _holdout(self, relatives: list[str], *, extra: tuple[str, ...] = ()) -> Path:
        """Write a holdout file with a comment and a blank line, plus any extra lines."""
        path = self.root / "holdout.txt"
        path.write_text("# forced validation\n\n" + "\n".join([*relatives, *extra]) + "\n")
        return path

    def test_extension_filtering(self) -> None:
        jpg = self._make_flat(130, prefix="jpg")
        self._make_flat(5, prefix="png", ext=".png")
        self._make_flat(3, prefix="txt", ext=".txt")
        self._make_flat(2, prefix="webp", ext=".webp")
        rows = scan_image_directory(
            self.images, extensions=(".jpg",), holdout=self._holdout(jpg[:110])
        )
        self.assertEqual(len(rows), 130)
        self.assertTrue(all(row["sample_id"].endswith(".jpg") for row in rows))

    def test_hidden_files_are_included_but_cache_directories_are_not(self) -> None:
        normal = self._make_flat(130)
        (self.images / ".hidden.jpg").write_bytes(b"x")
        (self.images / ".hidden").mkdir()
        (self.images / ".hidden" / "inside.jpg").write_bytes(b"x")
        (self.images / ".cache").mkdir()
        (self.images / ".cache" / "skip.jpg").write_bytes(b"x")
        rows = scan_image_directory(self.images, holdout=self._holdout(normal[:110]))
        paths = {row["sample_id"] for row in rows}
        self.assertIn(".hidden.jpg", paths)
        self.assertIn(".hidden/inside.jpg", paths)
        self.assertNotIn(".cache/skip.jpg", paths)

    def test_symlinks_resolve_or_are_skipped_when_dangling(self) -> None:
        relatives = self._make_flat(200)
        (self.images / "alias.jpg").symlink_to(self.images / relatives[0])
        (self.images / "broken.jpg").symlink_to(self.images / "missing.jpg")
        rows = scan_image_directory(self.images, holdout=self._holdout(relatives[:120]))
        paths = {row["sample_id"] for row in rows}
        self.assertIn("alias.jpg", paths)
        self.assertNotIn("broken.jpg", paths)
        self.assertEqual(len(rows), 201)

    def test_sorted_and_deterministic(self) -> None:
        relatives = self._make_flat(200)
        first = scan_image_directory(self.images, holdout=self._holdout(relatives[:120]))
        second = scan_image_directory(self.images, holdout=self._holdout(relatives[:120]))
        self.assertEqual(first, second)
        self.assertEqual([row["sample_id"] for row in first], sorted(row["sample_id"] for row in first))

    def test_seeded_fraction_is_approximately_requested(self) -> None:
        relatives = self._make_flat(2000)
        rows = scan_image_directory(self.images, holdout_fraction=0.2)
        valid = sum(1 for row in rows if row["partition"] == "valid")
        self.assertLessEqual(abs(valid - 0.2 * len(relatives)), 0.02 * len(relatives))
        other = scan_image_directory(self.images, holdout_fraction=0.2, seed=7)
        self.assertNotEqual(
            {row["sample_id"] for row in rows if row["partition"] == "valid"},
            {row["sample_id"] for row in other if row["partition"] == "valid"},
        )

    def test_holdout_comments_and_blanks_are_ignored(self) -> None:
        relatives = self._make_flat(200)
        rows = scan_image_directory(self.images, holdout=self._holdout(relatives[:120]))
        valid = [row["sample_id"] for row in rows if row["partition"] == "valid"]
        self.assertEqual(sorted(valid), sorted(relatives[:120]))

    def test_unknown_holdout_entry_names_the_path(self) -> None:
        relatives = self._make_flat(200)
        holdout = self._holdout(relatives[:120], extra=("missing.jpg",))
        with self.assertRaisesRegex(ValueError, "missing.jpg"):
            scan_image_directory(self.images, holdout=holdout)

    def test_valid_floor_rejects_a_single_image(self) -> None:
        self._make_flat(1)
        with self.assertRaisesRegex(ValueError, "Validation split has"):
            scan_image_directory(self.images, holdout_fraction=0.5)

    def test_benchmark_match_warns_and_can_be_silenced(self) -> None:
        relatives = self._make_flat(199)
        (self.images / "sub").mkdir()
        (self.images / "sub" / "target.jpg").write_bytes(b"x" * 123)
        (self.images / "evaluation.json").write_text(
            '{"benchmarks": {"da2k": {"records": [{"path": "sub/target.jpg", "bytes": 123}]}}}'
        )
        holdout = self._holdout(relatives[:120])
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rows = scan_image_directory(self.images, holdout=holdout)
        self.assertIn("sub/target.jpg", stderr.getvalue())
        self.assertIn("sub/target.jpg", {row["sample_id"] for row in rows})
        quiet = io.StringIO()
        with redirect_stderr(quiet):
            scan_image_directory(self.images, holdout=holdout, allow_benchmark_path=True)
        self.assertNotIn("sub/target.jpg", quiet.getvalue())

    def test_unparseable_benchmark_bundle_warns_instead_of_crashing(self) -> None:
        relatives = self._make_flat(200)
        (self.images / "evaluation.json").write_text("{not json")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            rows = scan_image_directory(self.images, holdout=self._holdout(relatives[:120]))
        self.assertEqual(len(rows), 200)
        self.assertIn("cannot parse benchmark file", stderr.getvalue())

    def test_equal_size_cross_split_warns_and_strict_split_raises(self) -> None:
        relatives = self._make_flat(200, size=7)
        holdout = self._holdout(relatives[:120])
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            scan_image_directory(self.images, holdout=holdout)
        self.assertIn("share byte size 7", stderr.getvalue())
        self.assertIn("more cross-split equal-size pairs", stderr.getvalue())
        with self.assertRaisesRegex(ValueError, "equal-size"):
            scan_image_directory(self.images, holdout=holdout, strict_split=True)

    def test_threaded_rows_match_the_serial_scan(self) -> None:
        relatives = self._make_flat(3000)
        holdout = self._holdout(relatives[:120])
        with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "1"}):
            serial = scan_image_directory(self.images, holdout=holdout)
        with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "4"}):
            threaded = scan_image_directory(self.images, holdout=holdout)
        self.assertEqual(serial, threaded)

    def test_invalid_worker_count_is_rejected(self) -> None:
        self._make_flat(1100)
        with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "zero"}):
            with self.assertRaisesRegex(ValueError, "OMNI_SCAN_THREADS"):
                scan_image_directory(self.images, holdout_fraction=0.5)

    def test_scan_never_opens_an_image(self) -> None:
        self._make_flat(200)
        with (
            patch("builtins.open", side_effect=AssertionError("scan must not open files")),
            patch("PIL.Image.open", side_effect=AssertionError("scan must not decode images")),
        ):
            rows = scan_image_directory(self.images, holdout_fraction=0.9)
        self.assertEqual(len(rows), 200)
        self.assertTrue(all("sha256" not in row["image"] for row in rows))


if __name__ == "__main__":
    unittest.main()
