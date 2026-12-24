"""Sharded label generation: stable ranks, merge gating and fan-out commands."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from factories import FakeTeacher, fake_prepare

from omni.core.storage import Budget, extract_stream, sha256
from omni.data.depth.label_config import LabelConfig
from omni.data.depth.label_session import LabelSession, shard_of
from omni.data.depth.pseudo_labels import _child_command, generate_labels
from omni.data.depth.teacher import PreparedImage

BASE = "labels/depth/test"
SOURCE = "omni-depth-labels:test"


def _rows(root: Path, keys: list[str]) -> list[dict[str, Any]]:
    """Write one tiny RGB file per key and return label-shaped source rows."""
    rows: list[dict[str, Any]] = []
    for index, key in enumerate(keys):
        relative = f"images/{index}.png"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"image-{key}".encode())
        image = {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}
        selection = "selections/coco/manifest.json"
        rows.append({"id": index, "image_key": key, "role": "train", "input_manifest": selection, "image": image})
    return rows


def _source_manifest(root: Path, keys: list[str]) -> Path:
    """Write RGB files and a completed COCO train manifest for row selection."""
    rows = _rows(root, keys)
    manifest = {
        "schema": 1,
        "status": "complete",
        "dataset": "coco",
        "split": "train",
        "role": "train",
        "samples": [
            {"id": row["id"], "image_key": row["image_key"], "status": "complete", "assets": [row["image"]]}
            for row in rows
        ],
        "sources": [],
        "annotations": [],
    }
    path = root / "selections/coco/manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest))
    return path


def _session(root: Path, config: LabelConfig, rows: list[dict[str, Any]], budget: Budget) -> LabelSession:
    """Build a CPU label session over a fixed test directory."""
    return LabelSession(
        root,
        config,
        rows,
        torch.device("cpu"),
        "fp32",
        {"test": True},
        {"schema": 1, "kind": "depth-pseudo-labels", "status": "incomplete", "samples": []},
        root / f"{BASE}/manifest.json",
        BASE,
        SOURCE,
        budget,
        threading.Lock(),
    )


def _write_label(root: Path, key: str, budget: Budget) -> None:
    """Write one pseudo-label npz and receipt the same way a label session does."""
    relative = f"{BASE}/labels/{hashlib.sha256(key.encode()).hexdigest()}.npz"
    inverse = np.tile(np.arange(1, 5, dtype=np.float32), (4, 1))
    valid = np.ones((4, 4), dtype=bool)
    payload = io.BytesIO()
    np.savez(
        payload,
        inverse_depth=inverse,
        valid_mask=valid,
        original_wh=np.array([8, 6]),
        teacher_hw=np.array([28, 42]),
    )
    payload.seek(0)
    extract_stream(payload, payload.getbuffer().nbytes, relative, SOURCE, budget)


@contextmanager
def _fake_labelling() -> Iterator[None]:
    """Swap the DA3 teacher and image preparation for CPU fakes."""
    with (
        patch("omni.data.depth.label_session.Teacher", FakeTeacher),
        patch("omni.data.depth.label_session._prepare_row", fake_prepare),
    ):
        yield


def test_prepare_row_keeps_the_label_row_and_reads_the_image(tmp_path: Path) -> None:
    from PIL import Image

    from omni.data.depth.label_session import _prepare_row

    path = tmp_path / "images/a.png"
    path.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(path)
    row = {"image_key": "k", "image": {"path": "images/a.png", "sha256": sha256(path), "bytes": path.stat().st_size}}
    prepared = _prepare_row(row, tmp_path, 28)
    assert prepared.row is row
    assert prepared.original_wh == (8, 6)
    assert tuple(prepared.tensor.shape[:1]) == (3,)


def test_ranks_partition_keys_stably_and_order_independently() -> None:
    keys = [f"coco2017:train2017/{index:012}.jpg" for index in range(200)]
    shards = 4
    ranks = [shard_of(key, shards) for key in keys]
    buckets = [set() for _ in range(shards)]
    for key, rank in zip(keys, ranks, strict=True):
        buckets[rank].add(key)
    assert set().union(*buckets) == set(keys)
    assert sum(map(len, buckets)) == len(keys)
    assert [shard_of(key, shards) for key in reversed(keys)] == list(reversed(ranks))
    assert shard_of(keys[0], shards) == ranks[0]
    assert shard_of(keys[0], 1) == 0
    with pytest.raises(ValueError):
        shard_of(keys[0], 0)


def test_merge_refuses_while_labels_are_missing(tmp_path: Path) -> None:
    config = LabelConfig(root=tmp_path, manifests=(), label_size=4)
    session = _session(tmp_path, config, _rows(tmp_path, ["k1", "k2"]), Budget(tmp_path, 0, 10_000_000_000, 0))
    with pytest.raises(ValueError, match="2 of 2 images still lack labels"):
        session.merge()


def test_merge_publishes_one_manifest_with_part_provenance(tmp_path: Path) -> None:
    from omni.core.artifacts import code_fingerprint
    from omni.data.depth import label_session as ls_mod
    from omni.data.depth import pseudo_labels as pl_mod
    from omni.data.depth import teacher as t_mod
    from omni.data.depth.pseudo_labels import _label_recipe

    config = LabelConfig(root=tmp_path, manifests=(), label_size=4)
    rows = _rows(tmp_path, ["k1", "k2"])
    budget = Budget(tmp_path, 0, 10_000_000_000, 0)
    session = _session(tmp_path, config, rows, budget)
    for row in rows:
        _write_label(tmp_path, row["image_key"], budget)
    (tmp_path / BASE / "manifest.part0.json").write_text(json.dumps({"teacher": {"model": "da3", "gpu": "GPU-0"}}))
    (tmp_path / BASE / "manifest.part1.json").write_text(json.dumps({"teacher": {"model": "da3", "gpu": "GPU-1"}}))
    session.merge(record={"shards": 2})
    manifest = session.manifest
    assert manifest["status"] == "complete"
    assert all(sample["status"] == "complete" for sample in manifest["samples"])
    assert manifest["last_run"]["reused_images"] == 2
    assert manifest["last_run"]["new_images"] == 0
    assert manifest["last_run"]["shards"] == 2
    assert manifest["teacher"]["gpu"] == "GPU-0"
    assert len(manifest["teacher"]["shard_provenance"]) == 2
    expected_fp = code_fingerprint([Path(pl_mod.__file__), Path(t_mod.__file__), Path(ls_mod.__file__)])
    assert _label_recipe(config, rows, "fp32")["generator_sha256"] == expected_fp


def test_command_forwards_sharding_and_label_settings() -> None:
    root = Path("/tmp/omni-child-command")
    config = LabelConfig(
        root=root,
        manifests=(root / "a.json", root / "b.json"),
        max_images=100,
        devices=(0, 1),
        checkpoint_every=25,
    )
    command = _child_command(config, rank=1, device=1, precision="bf16", storage_gb=12.5)
    assert command[:5] == [sys.executable, "-m", "omni", "data", "label-depth"]
    assert command[command.index("--root") + 1] == str(root)
    assert command[command.index("--shards") + 1] == "2"
    assert command[command.index("--shard-rank") + 1] == "1"
    assert "--no-lock" in command
    assert command[command.index("--device") + 1] == "cuda"
    assert command[command.index("--precision") + 1] == "bf16"
    assert command[command.index("--max-images") + 1] == "100"
    assert command[command.index("--max-storage-gb") + 1] == "12.5"
    assert command[command.index("--checkpoint-every") + 1] == "25"
    manifests = command[command.index("--manifest") + 1 : command.index("--shards")]
    assert manifests == [str(root / "a.json"), str(root / "b.json")]


def test_two_ranks_write_parts_then_merge_publishes_one_manifest(tmp_path: Path) -> None:
    manifest = _source_manifest(tmp_path, ["k1", "k2", "k3", "k4"])
    config = LabelConfig(
        root=tmp_path,
        manifests=(manifest,),
        label_size=4,
        batch_size=2,
        shards=2,
        device="cpu",
        precision="fp32",
        name="sharded",
    )
    with _fake_labelling():
        for rank in range(2):
            assert generate_labels(replace(config, shard_rank=rank)) == 0
        assert generate_labels(replace(config, shards=1, shard_rank=0)) == 0

    directory = tmp_path / "labels/depth/sharded"
    assert (directory / "manifest.part0.json").is_file()
    assert (directory / "manifest.part1.json").is_file()
    merged = json.loads((directory / "manifest.json").read_text())
    assert merged["status"] == "complete"
    assert [sample["status"] for sample in merged["samples"]] == ["complete"] * 4
    assert sorted(sample["image_key"] for sample in merged["samples"]) == ["k1", "k2", "k3", "k4"]
    assert merged["last_run"]["reused_images"] == 4
    assert merged["last_run"]["new_images"] == 0


def _named_config(root: Path, **changes: Any) -> LabelConfig:
    """Return the named ``pilot-v3`` label recipe over a two-image source."""
    config = LabelConfig(
        root=root,
        manifests=(_source_manifest(root, ["k1", "k2"]),),
        label_size=4,
        batch_size=2,
        device="cpu",
        precision="fp32",
        name="pilot-v3",
    )
    return replace(config, **changes)


def test_named_label_set_writes_manifest_and_recipe(tmp_path: Path) -> None:
    with _fake_labelling():
        assert generate_labels(_named_config(tmp_path)) == 0

    directory = tmp_path / "labels/depth/pilot-v3"
    assert (directory / "manifest.json").is_file()
    recipe = json.loads((directory / "recipe.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    assert recipe["schema"] == 1
    assert recipe["name"] == "pilot-v3"
    assert recipe["inputs"] == ["selections/coco/manifest.json"]
    assert len(recipe["hash"]) == 64
    assert recipe["hash"] == hashlib.sha256(json.dumps(manifest["recipe"], sort_keys=True).encode()).hexdigest()
    assert manifest["status"] == "complete"


def test_named_label_set_refuses_a_changed_recipe(tmp_path: Path) -> None:
    with _fake_labelling():
        assert generate_labels(_named_config(tmp_path)) == 0
        with pytest.raises(ValueError, match="label set pilot-v3 is stale for this recipe; choose a new --name"):
            generate_labels(_named_config(tmp_path, label_size=8))


def test_children_run_before_the_merge_gate(tmp_path: Path) -> None:
    manifest = _source_manifest(tmp_path, ["k1", "k2", "k3"])
    config = LabelConfig(root=tmp_path, manifests=(manifest,), devices=(0, 1))
    launched: list[list[list[str]]] = []

    def fake_launch(commands: list[list[str]], devices: tuple[int, ...]) -> None:
        launched.append(commands)
        assert devices == (0, 1)

    with (
        patch("omni.data.depth.pseudo_labels.resolve_device_precision", return_value=(torch.device("cuda"), "fp32")),
        patch("omni.data.depth.pseudo_labels._launch", new=fake_launch),
        patch("omni.data.depth.pseudo_labels.download_teacher_files"),
        pytest.raises(ValueError, match="images still lack labels"),
    ):
        generate_labels(config)
    assert len(launched) == 1
    assert len(launched[0]) == 2


def test_prepare_image_keeps_raw_orientation_on_exif_rotate(tmp_path: Path) -> None:
    from PIL import Image

    from omni.data.depth.teacher import prepare_image

    path = tmp_path / "images/rot.jpg"
    path.parent.mkdir(parents=True)
    img = Image.new("RGB", (28, 14), (10, 20, 30))
    exif = img.getexif()
    exif[274] = 6  # A viewer would rotate 90 degrees CW; raw pixels stay 28x14.
    img.save(path, format="JPEG", exif=exif)
    asset = {"path": "images/rot.jpg", "sha256": sha256(path), "bytes": path.stat().st_size}
    prepared = prepare_image(asset, tmp_path, 28)
    # Labels must share the raw asset geometry, which is what readers use.
    assert prepared.original_wh == (28, 14)
    assert tuple(prepared.tensor.shape) == (3, 14, 28)


def test_save_clamps_fp16_preserves_sky_mask_and_handles_all_sky(tmp_path: Path) -> None:
    from omni.data.depth.label_session import _save

    rows = _rows(tmp_path, ["k_near", "k_sky"])
    budget = Budget(tmp_path, 0, 100_000_000, 0)
    lock = threading.Lock()
    near_item = PreparedImage(row=rows[0], tensor=torch.zeros(3, 28, 28), original_wh=(8, 6))
    inv = np.full((4, 4), 100000.0, dtype=np.float32)
    valid = np.ones((4, 4), dtype=bool)
    sky = np.zeros((4, 4), dtype=bool)
    sky[0, :] = True
    rec = _save(near_item, inv, valid, f"{BASE}/labels/near.npz", SOURCE, "float16", budget, lock, sky_mask=sky)
    assert rec["status"] == "complete"
    with np.load(tmp_path / f"{BASE}/labels/near.npz", allow_pickle=False) as arrays:
        assert np.isfinite(arrays["inverse_depth"]).all()
        assert float(arrays["inverse_depth"].max()) <= 65000.0
        np.testing.assert_array_equal(arrays["sky_mask"], sky)

    sky_item = PreparedImage(row=rows[1], tensor=torch.zeros(3, 28, 28), original_wh=(8, 6))
    all_sky_rec = _save(
        sky_item,
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((4, 4), dtype=bool),
        f"{BASE}/labels/sky.npz",
        SOURCE,
        "float32",
        budget,
        lock,
        sky_mask=np.ones((4, 4), dtype=bool),
    )
    assert all_sky_rec["status"] == "skipped_empty_supervision"
    assert all_sky_rec["valid_fraction"] == 0.0


def test_collection_accepts_but_excludes_skipped_depth_samples(tmp_path: Path) -> None:
    from omni.data.depth.collection import _load_depth
    from omni.data.depth.collection_rows import read_manifest

    path = tmp_path / BASE / "manifest.json"
    path.parent.mkdir(parents=True)
    manifest = {
        "schema": 1,
        "status": "complete",
        "kind": "depth-pseudo-labels",
        "recipe": {"teacher": "depth-anything/DA3MONO-LARGE"},
        "samples": [
            {"image_key": "k_ok", "status": "complete"},
            {"image_key": "k_sky", "status": "skipped_empty_supervision"},
        ],
    }
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        read_manifest(tmp_path, path)
    _, _, depth_rows, skipped = _load_depth(tmp_path, path)
    assert set(depth_rows) == {"k_ok"}
    assert skipped == {"k_sky"}


if __name__ == "__main__":
    pytest.main([__file__])
