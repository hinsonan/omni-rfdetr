"""Open Images V7 fetching: row selection, licence recording and raw metadata."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from omni.core.storage import Budget, sha256
from omni.data.openimages import fetch_openimages, openimages_rows
from omni.data.subset import FetchJob, SubsetWriter

BY = "https://creativecommons.org/licenses/by/4.0/"
BY_NC = "https://creativecommons.org/licenses/by-nc/4.0/"

IMAGE_LIST = (
    "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,"
    "OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n"
    f"aaa,train,http://x/a.jpg,http://x,{BY},http://x,A,T,11,ma,http://x/t.jpg,0.0\n"
    f"bbb,train,http://x/b.jpg,http://x,{BY_NC},http://x,B,T,12,mb,http://x/t.jpg,\n"
    f"ccc,train,http://x/c.jpg,http://x,{BY},http://x,C,T,13,mc,http://x/t.jpg,90.0\n"
    f"ddd,validation,http://x/d.jpg,http://x,{BY},http://x,D,T,14,md,http://x/t.jpg,0.0\n"
)
BOXES = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,"
    "IsGroupOf,IsDepiction,IsInside\n"
    "aaa,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
    "aaa,xclick,/m/02,1,0.5,0.6,0.7,0.8,0,0,0,0,0\n"
    "bbb,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
    "ccc,xclick,/m/03,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
)
CLASSES = "LabelName,DisplayName\n/m/01,Person\n/m/02,Chair\n/m/03,Unused\n"

CSVS = {
    "openimages-v7-train-images.csv": IMAGE_LIST,
    "oidv6-train-annotations-bbox.csv": BOXES,
    "oidv7-class-descriptions-boxable.csv": CLASSES,
}


def _fake_download(source: Any, relative: str, budget: Budget) -> dict[str, Any]:
    """Write a fixture CSV in place of the real transfer and return its receipt."""
    path = budget.root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CSVS[source.filename])
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)}


class OpenImagesRowsTest(unittest.TestCase):
    def test_rows_keep_every_licence_and_drop_rotated_or_other_splits(self) -> None:
        import csv
        import io

        rows = openimages_rows(csv.DictReader(io.StringIO(IMAGE_LIST)), "train")
        self.assertEqual([row["id"] for row in rows], ["aaa", "bbb"])
        self.assertEqual(rows[1]["image"]["license"], BY_NC)
        self.assertEqual(rows[0]["image_key"], "openimages-v7:aaa")
        self.assertEqual(rows[0]["image"]["original_bytes"], 11)

    def test_rotation_filter_accepts_unrotated_and_unknown_angles(self) -> None:
        import csv
        import io

        header = (
            "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,"
            "OriginalSize,OriginalMD5,Thumbnail300KURL,Rotation\n"
        )
        body = "".join(
            f"{image_id},train,http://x,http://x,{BY},http://x,A,T,1,m,http://x,{rotation}\n"
            for image_id, rotation in (
                ("upright", "0.0"),
                ("unknown", ""),
                ("nan", "nan"),
                ("quarter", "90.0"),
                ("half", "180.0"),
                ("three-quarter", "270.0"),
            )
        )
        rows = openimages_rows(csv.DictReader(io.StringIO(header + body)), "train")
        self.assertEqual([row["id"] for row in rows], ["upright", "unknown", "nan"])


class OpenImagesFetchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-openimages-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.budget = Budget(self.root, 10_000_000, 10_000_000, 0)
        self.writer = self.make_writer("selections/openimages")

    def make_writer(self, base: str) -> SubsetWriter:
        return SubsetWriter(self.root, base, {"sources": [], "annotations": [], "samples": []}, self.budget)

    def fetch(self, count: int, required_classes: frozenset[str] = frozenset()) -> None:
        job = FetchJob(
            "openimages", "train", count, 42, "train", frozenset(), required_classes=required_classes
        )
        with patch("omni.data.openimages.download", _fake_download), patch(
            "omni.data.openimages.fetch_images"
        ):
            fetch_openimages(job, self.writer)

    def test_fetch_records_licences_and_raw_paths(self) -> None:
        self.fetch(1)
        manifest = self.writer.manifest
        selected = manifest["samples"][0]
        self.assertEqual(len(manifest["samples"]), 1)
        self.assertIn(selected["id"], {"aaa", "bbb"})
        self.assertTrue(selected["url"].startswith("https://open-images-dataset.s3.amazonaws.com/train/"))
        self.assertTrue(selected["path"].startswith("raw/openimages/v7/train/"))
        self.assertEqual(sum(manifest["licenses"].values()), 1)
        self.assertEqual(set(manifest["licenses"]), {selected["image"]["license"]})
        self.assertEqual(manifest["annotations"], [])
        for filename in CSVS:
            self.assertTrue((self.root / f"raw/openimages/v7/{filename}").is_file())

    def test_required_classes_filter_images_and_record_the_filter(self) -> None:
        for index, required in enumerate((frozenset({"chair"}), frozenset({"/m/02"}))):
            with self.subTest(required=required):
                self.writer = self.make_writer(f"selections/openimages-filter-{index}")
                self.fetch(1, required_classes=required)
                manifest = self.writer.manifest
                self.assertEqual([sample["id"] for sample in manifest["samples"]], ["aaa"])
                self.assertEqual(
                    manifest["selection_filter"], {"required_classes": sorted(required)}
                )
                self.assertEqual(manifest["annotations"], [])

    def test_refetch_with_a_larger_selection_reuses_metadata(self) -> None:
        self.fetch(1)
        first = self.writer.manifest["samples"][0]["id"]
        self.writer = self.make_writer("selections/openimages-2")
        self.fetch(2)
        self.assertEqual(len(self.writer.manifest["samples"]), 2)
        self.assertIn(first, {sample["id"] for sample in self.writer.manifest["samples"]})

    def test_unknown_required_class_raises_and_tag_and_recipe_hash_classes(self) -> None:
        from omni.data.fetch import fetch_one
        from omni.data.subset import selection_tag

        with self.assertRaisesRegex(ValueError, "Unknown Open Images class"):
            self.fetch(1, required_classes=frozenset({"Chair", "DefinitelyNotAClass"}))

        job_a = FetchJob("openimages", "train", 1, 42, "train", frozenset(), required_classes=frozenset({"Chair"}))
        job_b = FetchJob("openimages", "train", 1, 42, "train", frozenset(), required_classes=frozenset({"Person"}))
        job_none = FetchJob("openimages", "train", 1, 42, "train", frozenset())
        self.assertNotEqual(selection_tag(job_a), selection_tag(job_b))
        self.assertNotEqual(selection_tag(job_a), selection_tag(job_none))
        self.assertIn("-cls-", selection_tag(job_a))

        named_a = FetchJob(
            "openimages", "train", 1, 42, "train", frozenset(), name="same-tag", required_classes=frozenset({"Chair"})
        )
        named_b = FetchJob(
            "openimages", "train", 1, 42, "train", frozenset(), name="same-tag", required_classes=frozenset({"Person"})
        )
        with patch("omni.data.openimages.download", _fake_download), patch("omni.data.openimages.fetch_images"):
            fetch_one(named_a, self.budget)
            with self.assertRaisesRegex(ValueError, "another recipe"):
                fetch_one(named_b, self.budget)


if __name__ == "__main__":
    unittest.main()
