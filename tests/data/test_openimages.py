"""Open Images V7 fetching: row selection, licence recording and raw metadata."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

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


def test_rows_keep_every_licence_and_drop_rotated_or_other_splits() -> None:
    rows = openimages_rows(csv.DictReader(io.StringIO(IMAGE_LIST)), "train")
    assert [row["id"] for row in rows] == ["aaa", "bbb"]
    assert rows[1]["image"]["license"] == BY_NC
    assert rows[0]["image_key"] == "openimages-v7:aaa"
    assert rows[0]["image"]["original_bytes"] == 11


def test_rotation_filter_accepts_unrotated_and_unknown_angles() -> None:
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
    assert [row["id"] for row in rows] == ["upright", "unknown", "nan"]


@pytest.fixture
def budget(tmp_path: Path) -> Budget:
    return Budget(tmp_path, 10_000_000, 10_000_000, 0)


def _writer(root: Path, budget: Budget, base: str) -> SubsetWriter:
    return SubsetWriter(root, base, {"sources": [], "annotations": [], "samples": []}, budget)


def _fetch(writer: SubsetWriter, budget: Budget, count: int, required_classes: frozenset[str] = frozenset()) -> None:
    job = FetchJob("openimages", "train", count, 42, "train", frozenset(), required_classes=required_classes)
    with patch("omni.data.openimages.download", _fake_download), patch("omni.data.openimages.fetch_images"):
        fetch_openimages(job, writer)


def test_fetch_records_licences_and_raw_paths(tmp_path: Path, budget: Budget) -> None:
    writer = _writer(tmp_path, budget, "selections/openimages")
    _fetch(writer, budget, 1)
    manifest = writer.manifest
    selected = manifest["samples"][0]
    assert len(manifest["samples"]) == 1
    assert selected["id"] in {"aaa", "bbb"}
    assert selected["url"].startswith("https://open-images-dataset.s3.amazonaws.com/train/")
    assert selected["path"].startswith("raw/openimages/v7/train/")
    assert sum(manifest["licenses"].values()) == 1
    assert set(manifest["licenses"]) == {selected["image"]["license"]}
    assert manifest["annotations"] == []
    for filename in CSVS:
        assert (tmp_path / f"raw/openimages/v7/{filename}").is_file()


@pytest.mark.parametrize(
    ("index", "required", "expected_id"),
    [(0, frozenset({"chair"}), "aaa"), (1, frozenset({"/m/02"}), "aaa")],
)
def test_required_classes_filter_images_and_record_the_filter(
    tmp_path: Path, budget: Budget, index: int, required: frozenset[str], expected_id: str
) -> None:
    writer = _writer(tmp_path, budget, f"selections/openimages-filter-{index}")
    _fetch(writer, budget, 1, required_classes=required)
    manifest = writer.manifest
    assert [sample["id"] for sample in manifest["samples"]] == [expected_id]
    assert manifest["selection_filter"] == {"required_classes": sorted(required)}
    assert manifest["annotations"] == []


def test_refetch_with_a_larger_selection_reuses_metadata(tmp_path: Path, budget: Budget) -> None:
    writer = _writer(tmp_path, budget, "selections/openimages")
    _fetch(writer, budget, 1)
    first = writer.manifest["samples"][0]["id"]
    writer = _writer(tmp_path, budget, "selections/openimages-2")
    _fetch(writer, budget, 2)
    assert len(writer.manifest["samples"]) == 2
    assert first in {sample["id"] for sample in writer.manifest["samples"]}


def test_unknown_required_class_raises_and_tag_and_recipe_hash_classes(tmp_path: Path, budget: Budget) -> None:
    from omni.data.fetch import fetch_one
    from omni.data.subset import selection_tag

    writer = _writer(tmp_path, budget, "selections/openimages")
    with pytest.raises(ValueError, match="Unknown Open Images class"):
        _fetch(writer, budget, 1, required_classes=frozenset({"Chair", "DefinitelyNotAClass"}))

    job_a = FetchJob("openimages", "train", 1, 42, "train", frozenset(), required_classes=frozenset({"Chair"}))
    job_b = FetchJob("openimages", "train", 1, 42, "train", frozenset(), required_classes=frozenset({"Person"}))
    job_none = FetchJob("openimages", "train", 1, 42, "train", frozenset())
    assert selection_tag(job_a) != selection_tag(job_b)
    assert selection_tag(job_a) != selection_tag(job_none)
    assert "-cls-" in selection_tag(job_a)

    named_a = FetchJob(
        "openimages", "train", 1, 42, "train", frozenset(), name="same-tag", required_classes=frozenset({"Chair"})
    )
    named_b = FetchJob(
        "openimages", "train", 1, 42, "train", frozenset(), name="same-tag", required_classes=frozenset({"Person"})
    )
    with patch("omni.data.openimages.download", _fake_download), patch("omni.data.openimages.fetch_images"):
        fetch_one(named_a, budget)
        with pytest.raises(ValueError, match="another recipe"):
            fetch_one(named_b, budget)
