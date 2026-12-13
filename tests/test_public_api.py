"""Happy-path checks for shared storage and the fetch entry point."""

from __future__ import annotations

import json
from pathlib import Path

from factories import run_stub_fetch

from omni.core.storage import atomic_json, file_record, safe_path, verify_record


def test_atomic_json_and_receipt_round_trip(tmp_path: Path) -> None:
    path = safe_path(tmp_path, "nested/value.json")
    path.parent.mkdir(parents=True)
    atomic_json(path, {"answer": 42})
    assert json.loads(path.read_text()) == {"answer": 42}
    record = file_record(tmp_path, path)
    checked: dict[str, str] = {}
    assert verify_record(tmp_path, record, checked) == path
    assert record["bytes"] == path.stat().st_size


def test_fetch_config_dispatches_and_publishes_a_manifest(tmp_path: Path) -> None:
    assert run_stub_fetch(tmp_path) == 0
    manifest = json.loads((tmp_path / "selections/da2k/test-smoke-1-seed42/manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["dataset"] == "da2k"
