"""Sharded label generation: stable ranks, merge gating and fan-out commands."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from omni.core.storage import Budget, extract_stream, sha256
from omni.data.label_config import LabelConfig
from omni.data.label_session import LabelSession, shard_of
from omni.data.pseudo_labels import _child_command, generate_labels
from omni.data.teacher import PreparedImage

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
        rows.append(
            {
                "id": index,
                "image_key": key,
                "role": "train",
                "input_manifest": "selections/coco/manifest.json",
                "image": {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size},
            }
        )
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


def _session(
    root: Path,
    config: LabelConfig,
    rows: list[dict[str, Any]],
    budget: Budget,
    base: str = BASE,
    source: str = SOURCE,
) -> LabelSession:
    """Build a CPU label session over a fixed test directory."""
    return LabelSession(
        root,
        config,
        rows,
        torch.device("cpu"),
        "fp32",
        {"test": True},
        {"schema": 1, "kind": "depth-pseudo-labels", "status": "incomplete", "samples": []},
        root / f"{base}/manifest.json",
        base,
        source,
        budget,
        threading.Lock(),
    )


def _write_label(root: Path, key: str, budget: Budget, base: str = BASE, source: str = SOURCE) -> None:
    """Write one pseudo-label npz and receipt the same way a label session does."""
    relative = f"{base}/labels/{hashlib.sha256(key.encode()).hexdigest()}.npz"
    inverse = np.tile(np.arange(1, 5, dtype=np.float32), (4, 1))
    valid = np.ones((4, 4), dtype=bool)
    inverse[~valid] = 0
    payload = io.BytesIO()
    np.savez(
        payload,
        inverse_depth=inverse,
        valid_mask=valid,
        original_wh=np.array([8, 6]),
        teacher_hw=np.array([28, 42]),
    )
    payload.seek(0)
    extract_stream(payload, payload.getbuffer().nbytes, relative, source, budget)


class _FakeTeacher:
    """Stand in for DA3 with a constant fully-valid inverse-depth prediction."""

    def __init__(self, device: Any, precision: str) -> None:
        self.provenance = {"model": "fixture", "license": "Apache-2.0"}

    def predict(self, batch: list[Any], label_size: int, sky_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ones for inverse depth and an all-true validity mask."""
        shape = (len(batch), label_size, label_size)
        return torch.ones(shape), torch.ones(shape, dtype=torch.bool)


def _fake_prepare(row: dict[str, Any], root: Path, resolution: int) -> PreparedImage:
    """Prepare a label row without decoding a real image."""
    del root, resolution
    return PreparedImage(row=row, tensor=torch.zeros(3, 28, 28), original_wh=(8, 6))


class PrepareRowTest(unittest.TestCase):
    def test_prepare_row_keeps_the_label_row_and_reads_the_image(self) -> None:
        from PIL import Image

        from omni.data.label_session import _prepare_row

        with tempfile.TemporaryDirectory(prefix="omni-prepare-row-") as temporary:
            root = Path(temporary)
            path = root / "images/a.png"
            path.parent.mkdir(parents=True)
            Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(path)
            row = {
                "image_key": "k",
                "image": {"path": "images/a.png", "sha256": sha256(path), "bytes": path.stat().st_size},
            }
            prepared = _prepare_row(row, root, 28)
        self.assertIs(prepared.row, row)
        self.assertEqual(prepared.original_wh, (8, 6))
        self.assertEqual(tuple(prepared.tensor.shape[:1]), (3,))


class ShardOfTest(unittest.TestCase):
    def test_ranks_partition_keys_stably_and_order_independently(self) -> None:
        keys = [f"coco2017:train2017/{index:012}.jpg" for index in range(200)]
        shards = 4
        ranks = [shard_of(key, shards) for key in keys]
        buckets = [set() for _ in range(shards)]
        for key, rank in zip(keys, ranks, strict=True):
            buckets[rank].add(key)
        self.assertEqual(set().union(*buckets), set(keys))
        self.assertEqual(sum(map(len, buckets)), len(keys))
        self.assertEqual([shard_of(key, shards) for key in reversed(keys)], list(reversed(ranks)))
        self.assertEqual(shard_of(keys[0], shards), ranks[0])
        self.assertEqual(shard_of(keys[0], 1), 0)
        with self.assertRaises(ValueError):
            shard_of(keys[0], 0)


class MergeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-sharding-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_merge_refuses_while_labels_are_missing(self) -> None:
        config = LabelConfig(root=self.root, manifests=(), label_size=4)
        rows = _rows(self.root, ["k1", "k2"])
        session = _session(self.root, config, rows, Budget(self.root, 0, 10_000_000_000, 0))
        with self.assertRaises(ValueError) as caught:
            session.merge()
        self.assertIn("2 of 2 images still lack labels", str(caught.exception))

    def test_merge_publishes_complete_manifest_when_every_row_is_cached(self) -> None:
        config = LabelConfig(root=self.root, manifests=(), label_size=4)
        rows = _rows(self.root, ["k1", "k2"])
        budget = Budget(self.root, 0, 10_000_000_000, 0)
        session = _session(self.root, config, rows, budget)
        for row in rows:
            _write_label(self.root, row["image_key"], budget)
        session.merge(record={"shards": 2})
        self.assertEqual(session.manifest["status"], "complete")
        self.assertTrue(all(sample["status"] == "complete" for sample in session.manifest["samples"]))
        self.assertEqual(session.manifest["last_run"]["reused_images"], 2)
        self.assertEqual(session.manifest["last_run"]["new_images"], 0)
        self.assertEqual(session.manifest["last_run"]["shards"], 2)


class ChildCommandTest(unittest.TestCase):
    def test_command_forwards_sharding_and_label_settings(self) -> None:
        root = Path("/tmp/omni-child-command")
        config = LabelConfig(
            root=root,
            manifests=(root / "a.json", root / "b.json"),
            max_images=100,
            devices=(0, 1),
            checkpoint_every=25,
        )
        command = _child_command(config, rank=1, device=1, precision="bf16", storage_gb=12.5)
        self.assertEqual(command[:5], [sys.executable, "-m", "omni", "data", "label-depth"])
        self.assertEqual(command[command.index("--root") + 1], str(root))
        self.assertEqual(command[command.index("--shards") + 1], "2")
        self.assertEqual(command[command.index("--shard-rank") + 1], "1")
        self.assertIn("--no-lock", command)
        self.assertEqual(command[command.index("--device") + 1], "cuda")
        self.assertEqual(command[command.index("--precision") + 1], "bf16")
        self.assertEqual(command[command.index("--max-images") + 1], "100")
        self.assertEqual(command[command.index("--max-storage-gb") + 1], "12.5")
        self.assertEqual(command[command.index("--checkpoint-every") + 1], "25")
        self.assertEqual(
            command[command.index("--manifest") + 1 : command.index("--shards")],
            [str(root / "a.json"), str(root / "b.json")],
        )


class ShardedRunTest(unittest.TestCase):
    def test_two_ranks_write_parts_then_merge_publishes_one_manifest(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="omni-sharded-run-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        manifest = _source_manifest(root, ["k1", "k2", "k3", "k4"])
        config = LabelConfig(
            root=root,
            manifests=(manifest,),
            label_size=4,
            batch_size=2,
            shards=2,
            device="cpu",
            precision="fp32",
            name="sharded",
        )
        with (
            patch("omni.data.label_session.Teacher", _FakeTeacher),
            patch("omni.data.label_session._prepare_row", _fake_prepare),
        ):
            for rank in range(2):
                self.assertEqual(generate_labels(replace(config, shard_rank=rank)), 0)
            self.assertEqual(generate_labels(replace(config, shards=1, shard_rank=0)), 0)

        directory = root / "labels/depth/sharded"
        self.assertTrue((directory / "manifest.part0.json").is_file())
        self.assertTrue((directory / "manifest.part1.json").is_file())
        merged = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(merged["status"], "complete")
        self.assertEqual([sample["status"] for sample in merged["samples"]], ["complete"] * 4)
        self.assertEqual(sorted(sample["image_key"] for sample in merged["samples"]), ["k1", "k2", "k3", "k4"])
        self.assertEqual(merged["last_run"]["reused_images"], 4)
        self.assertEqual(merged["last_run"]["new_images"], 0)


class NamedLabelSetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-named-labels-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = _source_manifest(self.root, ["k1", "k2"])
        self.config = LabelConfig(
            root=self.root,
            manifests=(self.manifest,),
            label_size=4,
            batch_size=2,
            device="cpu",
            precision="fp32",
            name="pilot-v3",
        )

    def test_named_label_set_writes_manifest_and_recipe(self) -> None:
        with (
            patch("omni.data.label_session.Teacher", _FakeTeacher),
            patch("omni.data.label_session._prepare_row", _fake_prepare),
        ):
            self.assertEqual(generate_labels(self.config), 0)

        directory = self.root / "labels/depth/pilot-v3"
        self.assertTrue((directory / "manifest.json").is_file())
        recipe = json.loads((directory / "recipe.json").read_text())
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(recipe["schema"], 1)
        self.assertEqual(recipe["name"], "pilot-v3")
        self.assertEqual(recipe["inputs"], ["selections/coco/manifest.json"])
        self.assertEqual(len(recipe["hash"]), 64)
        expected = hashlib.sha256(json.dumps(manifest["recipe"], sort_keys=True).encode()).hexdigest()
        self.assertEqual(recipe["hash"], expected)
        self.assertEqual(manifest["status"], "complete")

    def test_named_label_set_refuses_a_changed_recipe(self) -> None:
        with (
            patch("omni.data.label_session.Teacher", _FakeTeacher),
            patch("omni.data.label_session._prepare_row", _fake_prepare),
        ):
            self.assertEqual(generate_labels(self.config), 0)
            with self.assertRaises(ValueError) as caught:
                generate_labels(replace(self.config, label_size=8))
        self.assertIn("label set pilot-v3 is stale for this recipe; choose a new --name", str(caught.exception))


class FanOutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-fanout-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_children_run_before_the_merge_gate(self) -> None:
        manifest = _source_manifest(self.root, ["k1", "k2", "k3"])
        config = LabelConfig(root=self.root, manifests=(manifest,), devices=(0, 1))
        launched: list[list[list[str]]] = []

        def fake_launch(commands: list[list[str]], devices: tuple[int, ...]) -> None:
            launched.append(commands)
            self.assertEqual(devices, (0, 1))

        with (
            patch(
                "omni.data.pseudo_labels.resolve_device_precision",
                return_value=(torch.device("cuda"), "fp32"),
            ),
            patch("omni.data.pseudo_labels._launch", new=fake_launch),
            patch("omni.data.pseudo_labels.download_teacher_files"),
        ):
            with self.assertRaises(ValueError) as caught:
                generate_labels(config)
        self.assertEqual(len(launched), 1)
        self.assertEqual(len(launched[0]), 2)
        self.assertIn("images still lack labels", str(caught.exception))


class TeacherAndLabelSessionFixesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-label-fixes-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_prepare_image_keeps_raw_orientation_on_exif_rotate(self) -> None:
        from PIL import Image

        from omni.data.teacher import prepare_image

        path = self.root / "images/rot.jpg"
        path.parent.mkdir(parents=True)
        img = Image.new("RGB", (28, 14), (10, 20, 30))
        exif = img.getexif()
        exif[274] = 6  # A viewer would rotate 90 degrees CW; raw pixels stay 28x14.
        img.save(path, format="JPEG", exif=exif)
        asset = {"path": "images/rot.jpg", "sha256": sha256(path), "bytes": path.stat().st_size}
        prepared = prepare_image(asset, self.root, 28)
        # Labels must share the raw asset geometry, which is what readers use.
        self.assertEqual(prepared.original_wh, (28, 14))
        self.assertEqual(tuple(prepared.tensor.shape), (3, 14, 28))

    def test_save_clamps_fp16_preserves_sky_mask_and_handles_all_sky(self) -> None:
        from omni.data.label_session import _save

        rows = _rows(self.root, ["k_near", "k_sky"])
        budget = Budget(self.root, 0, 100_000_000, 0)
        lock = threading.Lock()
        near_item = PreparedImage(row=rows[0], tensor=torch.zeros(3, 28, 28), original_wh=(8, 6))
        inv = np.full((4, 4), 100000.0, dtype=np.float32)
        valid = np.ones((4, 4), dtype=bool)
        sky = np.zeros((4, 4), dtype=bool)
        sky[0, :] = True
        rec = _save(near_item, inv, valid, f"{BASE}/labels/near.npz", SOURCE, "float16", budget, lock, sky_mask=sky)
        self.assertEqual(rec["status"], "complete")
        with np.load(self.root / f"{BASE}/labels/near.npz", allow_pickle=False) as arrays:
            self.assertTrue(np.isfinite(arrays["inverse_depth"]).all())
            self.assertLessEqual(float(arrays["inverse_depth"].max()), 65000.0)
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
        self.assertEqual(all_sky_rec["status"], "skipped_empty_supervision")
        self.assertEqual(all_sky_rec["valid_fraction"], 0.0)

    def test_collection_accepts_but_excludes_skipped_depth_samples(self) -> None:
        from omni.data.collection import _load_depth
        from omni.data.collection_rows import read_manifest

        path = self.root / BASE / "manifest.json"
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
        with self.assertRaises(ValueError):
            read_manifest(self.root, path)
        _, _, depth_rows, skipped = _load_depth(self.root, path)
        self.assertEqual(set(depth_rows), {"k_ok"})
        self.assertEqual(skipped, {"k_sky"})

    def test_merge_aggregates_part_teacher_provenance_and_fingerprint_includes_label_session(self) -> None:
        from omni.core.provenance import code_fingerprint
        from omni.data import label_session as ls_mod
        from omni.data import pseudo_labels as pl_mod
        from omni.data import teacher as t_mod

        config = LabelConfig(root=self.root, manifests=(), label_size=4)
        rows = _rows(self.root, ["k1", "k2"])
        budget = Budget(self.root, 0, 10_000_000_000, 0)
        session = _session(self.root, config, rows, budget)
        for row in rows:
            _write_label(self.root, row["image_key"], budget)
        (self.root / BASE / "manifest.part0.json").write_text(
            json.dumps({"teacher": {"model": "da3", "gpu": "GPU-0"}})
        )
        (self.root / BASE / "manifest.part1.json").write_text(
            json.dumps({"teacher": {"model": "da3", "gpu": "GPU-1"}})
        )
        session.merge(record={"shards": 2})
        self.assertEqual(session.manifest["teacher"]["gpu"], "GPU-0")
        self.assertEqual(len(session.manifest["teacher"]["shard_provenance"]), 2)

        from omni.data.pseudo_labels import _label_recipe

        recipe = _label_recipe(config, rows, "fp32")
        expected_fp = code_fingerprint([Path(pl_mod.__file__), Path(t_mod.__file__), Path(ls_mod.__file__)])
        self.assertEqual(recipe["generator_sha256"], expected_fp)


if __name__ == "__main__":
    unittest.main()
