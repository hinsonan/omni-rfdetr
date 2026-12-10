"""CPU tests for packing an image directory plus cache into shards and restoring it."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(filename: str) -> ModuleType:
    """Import a script by path so its module-level code runs unmodified.

    Args:
        filename: Script file name inside ``scripts/``.

    Returns:
        The imported module.

    Raises:
        AssertionError: If the spec cannot be created.
    """
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(f"_test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Build a tiny image directory with a matching cache tree.

    Args:
        tmp_path: Test root.

    Returns:
        ``(images, cache)``.
    """
    images = tmp_path / "data" / "frames"
    images.mkdir(parents=True)
    for index in range(4):
        (images / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
    cache = Path(f"{images}.cache")
    (cache / "entries" / "aa").mkdir(parents=True)
    (cache / "splits").mkdir()
    (cache / "tmp" / "fill").mkdir(parents=True)
    (cache / "splits" / "train.txt").write_text("0000.jpg\n0001.jpg\n")
    (cache / "splits" / "val.txt").write_text("0002.jpg\n")
    (cache / "index.json").write_text(
        json.dumps(
            {
                "kind": "omni-teacher-cache",
                "schema": 3,
                "key_version": "omni-depth-teacher-v3-root",
                "dtype": "float16",
                "preprocess": "da3-upper-bound-308",
                "image_root": str(images),
                "teacher": {
                    "model": "depth-anything/DA3MONO-LARGE",
                    "revision": "f465978e618db8cc79c83b8bbf24964857db1875",
                    "code_revision": "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4",
                    "precision": "fp32",
                    "sky_threshold": 0.3,
                },
            }
        )
    )
    (cache / "splits" / "manifest.json").write_text(
        json.dumps({"seed": 42, "holdout_fraction": 0.25, "counts": {"train": 3, "valid": 1}})
    )
    np.savez(cache / "entries" / "aa" / "k.npz", depth=np.ones((4, 4), dtype=np.float16))
    (cache / "tmp" / "fill" / "stale.npz").write_bytes(b"leftover")
    return images, cache


def test_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A rehearsal lists the payload and leaves the disk untouched."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert "9 file(s)" in capsys.readouterr().out


def test_cache_built_for_another_root_is_refused(tmp_path: Path) -> None:
    """Shipping a cache keyed to a different absolute root would miss every entry."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    other = tmp_path / "elsewhere"
    other.mkdir()
    (cache / "index.json").write_text(json.dumps({"image_root": str(other)}))
    with pytest.raises(SystemExit, match="built for image root"):
        upload.main(["--images", str(images), "--cache", str(cache), "--out", str(tmp_path / "r")])


def test_pack_then_extract_round_trips(tmp_path: Path) -> None:
    """Shards restore the same tree, and tmp staging is excluded."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out), "--shard-gb", "0.001"]) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["kind"] == "omni-depth-shards"
    assert manifest["dataset_files"] == 9  # 4 images + 2 splits + 2 manifests + 1 entry
    assert all(entry["sha256"] for entry in manifest["shards"])
    assert (out / "extract_dataset.py").is_file()

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert sorted(p.name for p in (restored / "images").iterdir()) == [f"{i:04d}.jpg" for i in range(4)]
    assert (restored / "cache" / "splits" / "train.txt").is_file()
    assert not (restored / "cache" / "tmp").exists()


def test_card_describes_the_cache_and_records_the_command(tmp_path: Path) -> None:
    """The repository card reports what was packed, not what the packer guessed."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out)]) == 0

    card = (out / "README.md").read_text()
    assert "`3`" in card and "omni-depth-teacher-v3-root" in card
    assert "depth-anything/DA3MONO-LARGE" in card
    assert "train `3` / valid `1`" in card
    assert f"--cache {cache}" in card
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["cache_root"] == str(cache)
    assert "--images" in manifest["command"]


def test_tampered_shard_is_rejected(tmp_path: Path) -> None:
    """The manifest digest is checked before anything is extracted."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out)])
    shard = sorted(out.glob("shard-*.tar"))[0]
    shard.write_bytes(shard.read_bytes() + b"tamper")
    with pytest.raises(SystemExit, match="size mismatch|checksum mismatch"):
        extract.main(["--manifest", str(out / "manifest.json"), "--output", str(tmp_path / "restored")])


def test_without_cache_packs_images_and_splits_only(tmp_path: Path) -> None:
    """An images-only pack ships the split lists but no cache entries."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    argv = [
        "--images", str(images), "--cache", str(cache), "--without-cache",
        "--splits", str(cache / "splits"), "--out", str(out),
    ]
    with pytest.raises(SystemExit, match="cannot be used together"):
        upload.main(argv)
    argv.remove("--cache")
    argv.remove(str(cache))
    assert upload.main(argv) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["includes_cache"] is False
    assert manifest["includes_splits"] is True
    card = (out / "README.md").read_text()
    assert "none shipped (images only)" in card
    assert "Train (cold cache)" in card
    assert "--split <extract>/splits" in card

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert (restored / "splits" / "train.txt").is_file()
    assert not (restored / "cache").exists()
    packed = json.loads((restored / "splits" / "manifest.json").read_text())
    assert packed["portable"] is True
    assert packed["counts"] == {"train": 2, "valid": 1}
    assert packed["train_txt_sha256"] == hashlib.sha256(b"0000.jpg\n0001.jpg\n").hexdigest()
    assert packed["val_txt_sha256"] == hashlib.sha256(b"0002.jpg\n").hexdigest()


def test_splits_naming_unpacked_images_are_refused(tmp_path: Path) -> None:
    """A split list that names an image outside the pack fails before any shard is written."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    (cache / "splits" / "train.txt").write_text("0000.jpg\n0001.jpg\n9999.jpg\n")
    out = tmp_path / "repo"
    with pytest.raises(SystemExit, match="does not contain"):
        upload.main([
            "--images", str(images), "--splits", str(cache / "splits"), "--out", str(out),
        ])
    assert not out.exists()


def test_splits_listing_one_image_twice_are_refused(tmp_path: Path) -> None:
    """A path in both lists is a contradiction the pack refuses to ship."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    (cache / "splits" / "val.txt").write_text("0001.jpg\n0002.jpg\n")
    out = tmp_path / "repo"
    with pytest.raises(SystemExit, match="in both train.txt and val.txt"):
        upload.main([
            "--images", str(images), "--splits", str(cache / "splits"), "--out", str(out),
        ])
    assert not out.exists()


def test_packed_images_outside_the_splits_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An image in neither list is a warning, not a refusal: a held-out file is legitimate."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main([
        "--images", str(images), "--splits", str(cache / "splits"), "--out", str(out),
    ]) == 0
    output = capsys.readouterr().out
    assert "1 packed image(s) are in neither split" in output
    assert "0003.jpg" in output


def test_no_upload_stages_the_repo_id_and_skips_the_network(tmp_path: Path) -> None:
    """``--no-upload`` records the target repository but stops before uploading."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    argv = [
        "--images", str(images), "--without-cache",
        "--repo-id", "someone/omni-depth-images", "--no-upload", "--out", str(out),
    ]
    assert upload.main(argv) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["repo_id"] == "someone/omni-depth-images"
    card = (out / "README.md").read_text()
    assert "# someone/omni-depth-images" in card
    assert "hinsonan" not in card


def test_preview_renders_depth_from_a_labels_directory(tmp_path: Path) -> None:
    """The preview parquet carries RGB plus a rendered depth for the train samples."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    labels = tmp_path / "labels"
    labels.mkdir()
    depth = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float16)
    for name in ("0000", "0001"):
        np.savez(labels / f"{name}.npz", depth=depth)
    out = tmp_path / "repo"
    assert upload.main([
        "--images", str(images), "--without-cache", "--splits", str(cache / "splits"),
        "--preview-rows", "2", "--preview-labels", str(labels), "--out", str(out),
    ]) == 0

    table = pq.read_table(out / "preview" / "dataset-preview.parquet")
    assert pa.types.is_struct(table.schema.field("image").type)
    assert table.num_rows == 2
    assert table.column("depth_valid_fraction").to_pylist() == [0.75, 0.75]
    assert table.column("depth").to_pylist()[0]["bytes"]

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["preview"] == {
        "path": "preview/dataset-preview.parquet",
        "rows": 2,
        "bytes": (out / "preview" / "dataset-preview.parquet").stat().st_size,
        "split": "train",
        "with_depth": True,
    }
    card = (out / "README.md").read_text()
    assert card.startswith("---\nconfigs:")
    assert "path: preview/*.parquet" in card


def test_preview_declares_images_to_the_dataset_viewer(tmp_path: Path) -> None:
    """The preview Parquet marks its byte columns as images so the page renders them."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    labels = tmp_path / "labels"
    labels.mkdir()
    depth = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float16)
    for name in ("0000", "0001"):
        np.savez(labels / f"{name}.npz", depth=depth)
    out = tmp_path / "repo"
    assert upload.main([
        "--images", str(images), "--without-cache", "--splits", str(cache / "splits"),
        "--preview-rows", "2", "--preview-labels", str(labels), "--out", str(out),
    ]) == 0

    table = pq.read_table(out / "preview" / "dataset-preview.parquet")
    metadata = table.schema.metadata or {}
    assert b"huggingface" in metadata
    features = json.loads(metadata[b"huggingface"])["info"]["features"]
    assert features["image"] == {"_type": "Image"}
    assert features["depth"] == {"_type": "Image"}
    assert features["key"] == {"dtype": "string", "_type": "Value"}
    assert features["depth_valid_fraction"] == {"dtype": "float32", "_type": "Value"}
    assert pa.types.is_struct(table.schema.field("image").type)
