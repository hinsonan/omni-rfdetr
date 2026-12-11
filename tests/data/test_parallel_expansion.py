"""Tests for multi-dataset parallel downloads, locks, budgets, plans and expansion fetchers."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from omni.core.storage import Budget, selection_lock, shared_lock, write_lock
from omni.data.cli import add_parser, run
from omni.data.downloads import PlanState, format_plan_status, load_plan, read_plan_status
from omni.data.fetch import FETCHERS, FetchConfig, fetch
from omni.data.sources import DATASETS, PROFILES, Source
from omni.data.subset import FetchJob, sample_grouped_rows
from omni.data.transfer import HostLimiter


def _make_zip_bytes(members: dict[str, bytes]) -> bytes:
    """Create an in-memory ZIP archive with the given member map."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _fake_download_factory(payloads: dict[str, bytes]) -> Any:
    """Build a stub ``download`` that writes bytes from ``payloads`` and returns a receipt."""

    def _stub(
        source: Any,
        relative: str,
        budget: Budget,
        *,
        attempts: int = 3,
        verbose: bool = True,
        client: Any = None,
        host_limiter: Any = None,
        headers: Any = None,
    ) -> dict[str, Any]:
        del attempts, verbose, client, headers
        if host_limiter is not None:
            with host_limiter.acquire(source.url):
                time.sleep(0.005)
        data = payloads.get(source.url, source.url.encode())
        target = budget.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        budget.spend(transferred=len(data), stored=len(data))
        return {"path": relative, "source": source.url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    return _stub


def test_shared_exclusive_and_selection_locks(tmp_path: Path) -> None:
    """Shared fetch locks coexist, mutually exclude write_lock, and selection locks isolate tags."""
    with shared_lock(tmp_path):
        with shared_lock(tmp_path):
            with pytest.raises(ValueError, match="Exclusive root lock busy"):
                with write_lock(tmp_path):
                    pass
    with write_lock(tmp_path):
        with pytest.raises(ValueError, match="Exclusive root lock exists"):
            with shared_lock(tmp_path):
                pass
    with selection_lock(tmp_path, "hypersim", "hs-01"):
        with selection_lock(tmp_path, "mapillary", "mp-01"):
            with pytest.raises(ValueError, match="Selection lock exists"):
                with selection_lock(tmp_path, "hypersim", "hs-01"):
                    pass


def test_budget_reservation_and_cross_process_ledger(tmp_path: Path) -> None:
    """Reservations prevent concurrent overshoot and ledger_path syncs totals across instances."""
    ledger = tmp_path / "raw/.omni-budget.json"
    b1 = Budget(tmp_path, 1000, 2000, 0, ledger_path=ledger)
    b2 = Budget(tmp_path, 1000, 2000, 0, ledger_path=ledger)

    with b1.reservation(600, network=True):
        assert b1.transfer_allowance() == 400
        with pytest.raises(ValueError, match="Transfer budget exceeded"):
            b1.reserve_bytes(500, network=True)
    assert b1.transfer_allowance() == 1000

    b1.spend(transferred=400, stored=400)
    assert b2.transfer_allowance() == 600
    with pytest.raises(ValueError, match="Transfer budget exceeded"):
        b2.check(601, network=True)


def test_host_limiter_caps_concurrency() -> None:
    """HostLimiter enforces the per-host ceiling across concurrent threads."""
    limiter = HostLimiter(max_per_host=2)
    active = 0
    peak = 0
    guard = threading.Lock()

    def _worker() -> None:
        nonlocal active, peak
        with limiter.acquire("https://images.example.test/a.jpg"):
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with guard:
                active -= 1

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak <= 2


def test_sample_grouped_rows_caps_per_scene() -> None:
    """Grouped sampling caps frames per scene while remaining deterministic."""
    rows = [
        {"id": f"s{s}_{i}", "image_key": f"k:{s}:{i}", "group_id": f"scene_{s}"}
        for s in range(3)
        for i in range(5)
    ]
    picked = sample_grouped_rows(rows, count=6, seed=42, excluded=frozenset(), max_per_group=2)
    assert len(picked) == 6
    by_group: dict[str, int] = {}
    for row in picked:
        by_group[row["group_id"]] = by_group.get(row["group_id"], 0) + 1
    assert all(n <= 2 for n in by_group.values())


def test_all_expansion_datasets_registered() -> None:
    """Every Tier-A expansion dataset is registered in DATASETS, FETCHERS and depth-100k."""
    expected = {"hypersim", "mapillary", "trans10k", "blendedmvs", "openaerialmap", "suim", "tartanair"}
    assert expected.issubset(DATASETS)
    assert expected.issubset(FETCHERS)
    assert expected.issubset(PROFILES["depth-100k"])
    assert sum(PROFILES["depth-100k"].values()) == 100_000


def test_parallel_multi_dataset_plan_fetch_and_state(tmp_path: Path) -> None:
    """A YAML plan runs multiple datasets in parallel (direct images + archives) and persists state."""
    zip_bytes = _make_zip_bytes(
        {
            "scene_a/frame_0000.jpg": b"img-a0",
            "scene_a/frame_0001.jpg": b"img-a1",
            "scene_b/frame_0000.jpg": b"img-b0",
        }
    )
    hs_index = tmp_path / "hypersim.jsonl"
    hs_rows = [
        {
            "id": "a_0",
            "group_id": "scene_a",
            "archive_url": "https://h.test/s.zip",
            "archive_member": "scene_a/frame_0000.jpg",
        },
        {
            "id": "a_1",
            "group_id": "scene_a",
            "archive_url": "https://h.test/s.zip",
            "archive_member": "scene_a/frame_0001.jpg",
        },
        {
            "id": "b_0",
            "group_id": "scene_b",
            "archive_url": "https://h.test/s.zip",
            "archive_member": "scene_b/frame_0000.jpg",
        },
    ]
    hs_index.write_text("\n".join(json.dumps(row) for row in hs_rows) + "\n")
    oam_index = tmp_path / "oam.jsonl"
    oam_index.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "oam_ok_1", "group_id": "p1", "url": "https://oam.test/1.jpg", "license": "CC-BY 4.0"},
                {"id": "oam_nc", "group_id": "p1", "url": "https://oam.test/nc.jpg", "license": "CC-BY-NC 4.0"},
                {"id": "oam_ok_2", "group_id": "p2", "url": "https://oam.test/2.jpg", "license": "CC-BY-SA-4.0"},
            ]
        )
        + "\n"
    )
    mp_index = tmp_path / "mapillary.jsonl"
    mp_index.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": f"mp_{i}", "group_id": "seq_1", "url": f"https://mp.test/{i}.jpg"} for i in range(4)
            ]
        )
        + "\n"
    )

    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(
        f"""
schema: 1
name: test-parallel-100k
root: {tmp_path / "data"}
budget:
  max_transfer_gb: 1
  max_storage_gb: 2
  reserve_gb: 0
defaults:
  dataset_workers: 3
  download_workers: 2
  checkpoint_every: 1
jobs:
  - dataset: hypersim
    split: train
    role: train
    max_images: 2
    max_per_group: 1
    name: hs-batch
    options:
      index: {hs_index}
  - dataset: openaerialmap
    split: train
    role: train
    max_images: 2
    name: oam-batch
    options:
      index: {oam_index}
  - dataset: mapillary
    split: train
    role: train
    max_images: 2
    max_per_group: 2
    name: mp-batch
    options:
      index: {mp_index}
"""
    )

    plan = load_plan(plan_path)
    assert plan.name == "test-parallel-100k"
    assert len(plan.jobs) == 3

    stub = _fake_download_factory({"https://h.test/s.zip": zip_bytes})
    with patch("omni.data.subset.download", stub):
        status = fetch(
            FetchConfig(
                root=plan.root or tmp_path / "data",
                jobs=plan.jobs,
                transfer_limit=100_000_000,
                storage_limit=100_000_000,
                reserve=0,
                accept_terms=True,
                dataset_workers=3,
                max_host_connections=4,
                plan_name=plan.name,
            )
        )
    assert status == 0

    data_root = tmp_path / "data"
    state = read_plan_status(data_root, plan.name)
    assert state["status"] == "complete"
    assert all(j["status"] == "complete" for j in state["jobs"].values())
    rendered = format_plan_status(state)
    assert "hypersim/hs-batch" in rendered

    # OAM filtered out the CC-BY-NC entry.
    oam_manifest = json.loads((data_root / "selections/openaerialmap/oam-batch/manifest.json").read_text())
    assert {s["id"] for s in oam_manifest["samples"]} == {"oam_ok_1", "oam_ok_2"}

    # Hypersim respected max_per_group=1 (one from scene_a, one from scene_b).
    hs_manifest = json.loads((data_root / "selections/hypersim/hs-batch/manifest.json").read_text())
    assert {s["group_id"] for s in hs_manifest["samples"]} == {"scene_a", "scene_b"}


def test_keep_going_records_failure_and_completes_other_datasets(tmp_path: Path) -> None:
    """With keep_going=True, one failing dataset does not abort sibling parallel datasets."""
    good_index = tmp_path / "suim.jsonl"
    good_index.write_text(json.dumps({"id": "u1", "url": "https://suim.test/u1.jpg"}) + "\n")
    bad_job = FetchJob("blendedmvs", "train", 1, 42, "train", frozenset(), name="bad-bmvs")
    good_job = FetchJob(
        "suim", "train", 1, 42, "train", frozenset(), name="good-suim", options=(("index", str(good_index)),)
    )
    stub = _fake_download_factory({})
    with patch("omni.data.subset.download", stub):
        rc = fetch(
            FetchConfig(
                root=tmp_path / "root",
                jobs=(bad_job, good_job),
                transfer_limit=10_000_000,
                storage_limit=10_000_000,
                reserve=0,
                accept_terms=True,
                dataset_workers=2,
                keep_going=True,
                plan_name="keep-going-test",
            )
        )
    assert rc == 1
    state = read_plan_status(tmp_path / "root", "keep-going-test")
    assert state["status"] == "completed_with_failures"
    assert state["jobs"]["blendedmvs/bad-bmvs"]["status"] == "failed"
    assert state["jobs"]["suim/good-suim"]["status"] == "complete"


def test_cli_plan_dry_run_and_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``omni data fetch --plan --dry-run`` and ``--status`` work offline without writes."""
    import argparse

    plan_path = tmp_path / "p.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "cli-plan",
                "root": str(tmp_path / "root"),
                "jobs": [{"dataset": "hypersim", "split": "train", "role": "train", "max_images": 10}],
            }
        )
    )
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args(["data", "fetch", "--plan", str(plan_path), "--dry-run"])
    assert run(args) == 0
    assert "hypersim/train: 10 images" in capsys.readouterr().out

    job = FetchJob("hypersim", "train", 10, 42, "train", frozenset())
    PlanState(tmp_path / "root", "cli-plan", (job,)).mark_complete(job, 10)
    status_args = parser.parse_args(["data", "fetch", "--plan", str(plan_path), "--status"])
    assert run(status_args) == 0
    assert "cli-plan" in capsys.readouterr().out


def test_download_retries_pool_protocol_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pooled-connection ProtocolError is retried and surfaces as OSError, not a bare transport error."""
    from urllib3.exceptions import ProtocolError

    import omni.data.transfer as transfer_module

    calls: list[str] = []

    def _raise(url: str, headers: Any, client: Any) -> Any:
        del headers, client
        calls.append(url)
        raise ProtocolError("Remote end closed connection without response")

    monkeypatch.setattr(transfer_module, "_open_stream", _raise)
    monkeypatch.setattr(transfer_module, "time", type("T", (), {"sleep": staticmethod(lambda _s: None)})())

    budget = Budget(tmp_path, 1_000_000, 1_000_000, 0)
    source = Source("https://images.example.test/a.jpg", "a.jpg")
    with pytest.raises(OSError, match="Download failed after 3 attempts"):
        transfer_module.download(source, "raw/a.jpg", budget, attempts=3, verbose=False)
    assert len(calls) == 3


def test_unexpected_error_still_marks_the_job_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-OSError fetcher failure reaches the plan ledger instead of leaving the job 'running'."""

    def _boom(job: Any, writer: Any) -> None:
        del job, writer
        raise TypeError("unexpected shape")

    monkeypatch.setitem(FETCHERS, "suim", _boom)
    job = FetchJob("suim", "train", 1, 42, "train", frozenset(), name="boom")
    rc = fetch(
        FetchConfig(
            root=tmp_path / "root",
            jobs=(job,),
            transfer_limit=10_000_000,
            storage_limit=10_000_000,
            reserve=0,
            accept_terms=True,
            dataset_workers=1,
            keep_going=True,
            plan_name="boom-plan",
        )
    )
    assert rc == 1
    state = read_plan_status(tmp_path / "root", "boom-plan")
    assert state["status"] == "completed_with_failures"
    assert state["jobs"]["suim/boom"]["status"] == "failed"
    assert "unexpected shape" in state["jobs"]["suim/boom"]["error"]
