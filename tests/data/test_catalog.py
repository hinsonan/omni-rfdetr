"""Raw catalog round-trips and filename-keyed deduplication."""

from __future__ import annotations

import json
from pathlib import Path

from omni.data.sources import read_catalog, record_source

NAME = "openimages-v7-train-images.csv"
RECORD = {
    "url": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "bytes": 638123456,
    "sha256": "0" * 64,
    "path": f"raw/openimages/v7/{NAME}",
    "status": "complete",
}


def test_record_source_writes_a_schema_one_catalog(tmp_path: Path) -> None:
    record_source(tmp_path, "openimages", "v7", RECORD)
    path = tmp_path / "raw/openimages/v7/catalog.json"
    assert path.is_file()
    on_disk = json.loads(path.read_text())
    assert on_disk["schema"] == 1
    assert on_disk["dataset"] == "openimages"
    assert on_disk["version"] == "v7"
    assert NAME in on_disk["sources"]


def test_read_catalog_returns_the_recorded_source(tmp_path: Path) -> None:
    record_source(tmp_path, "openimages", "v7", RECORD)
    source = read_catalog(tmp_path, "openimages", "v7")["sources"][NAME]
    assert source["url"] == RECORD["url"]
    assert source["bytes"] == RECORD["bytes"]
    assert source["sha256"] == RECORD["sha256"]
    assert source["path"] == RECORD["path"]
    assert source["status"] == "complete"
    assert "created_utc" in source


def test_recording_the_same_filename_updates_one_entry(tmp_path: Path) -> None:
    record_source(tmp_path, "openimages", "v7", RECORD)
    created = read_catalog(tmp_path, "openimages", "v7")["sources"][NAME]["created_utc"]
    record_source(tmp_path, "openimages", "v7", {**RECORD, "bytes": 42})
    catalog = read_catalog(tmp_path, "openimages", "v7")
    assert list(catalog["sources"]) == [NAME]
    assert catalog["sources"][NAME]["bytes"] == 42
    assert catalog["sources"][NAME]["created_utc"] == created
