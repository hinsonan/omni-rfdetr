"""CPU tests for packing an image directory plus cache into shards and restoring it."""

import importlib.util
import json
import tarfile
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
    assert "the image directory is the whole dataset" in card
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


def test_without_cache_packs_images_only(tmp_path: Path) -> None:
    """An images-only pack ships the images and no cache and no split lists."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    argv = ["--images", str(images), "--cache", str(cache), "--without-cache", "--out", str(out)]
    with pytest.raises(SystemExit, match="cannot be used together"):
        upload.main(argv)
    argv.remove("--cache")
    argv.remove(str(cache))
    assert upload.main(argv) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["includes_cache"] is False
    assert "includes_splits" not in manifest
    card = (out / "README.md").read_text()
    assert "none shipped (images only)" in card
    assert "the image directory is the whole dataset" in card
    assert "Train (cold cache)" in card
    assert "The first run scans the image directory" in card
    assert "--split" not in card

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert (restored / "images" / "0000.jpg").is_file()
    assert not (restored / "splits").exists()
    assert not (restored / "cache").exists()


def test_no_split_lists_are_packed_even_when_the_cache_has_them(tmp_path: Path) -> None:
    """The cache's own split lists stay inside the cache; none is packed top-level."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out)]) == 0

    members = []
    with tarfile.open(out / "shard-0001.tar") as archive:
        members = archive.getnames()
    assert any(name.startswith("images/") for name in members)
    assert not any(name.startswith("splits/") for name in members)
    manifest = json.loads((out / "manifest.json").read_text())
    assert "includes_splits" not in manifest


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
    """The preview parquet carries RGB plus a rendered depth for the samples."""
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
        "--images", str(images), "--without-cache",
        "--preview-rows", "2", "--preview-labels", str(labels), "--out", str(out),
    ]) == 0

    table = pq.read_table(out / "preview" / "dataset-preview.parquet")
    assert pa.types.is_struct(table.schema.field("image").type)
    assert table.num_rows == 2
    assert "split" not in table.column_names
    assert table.column("depth_valid_fraction").to_pylist() == [0.75, 0.75]
    assert table.column("depth").to_pylist()[0]["bytes"]

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["preview"] == {
        "path": "preview/dataset-preview.parquet",
        "rows": 2,
        "bytes": (out / "preview" / "dataset-preview.parquet").stat().st_size,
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
        "--images", str(images), "--without-cache",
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


def test_symlinked_images_are_packed_and_non_images_not_counted_as_images(tmp_path: Path) -> None:
    """An image directory built as a symlink farm still packs; stray files are not 'images' on the card."""
    images, _cache = _dataset(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "linked.jpg").write_bytes(b"linked-bytes")
    (images / "linked.jpg").symlink_to(elsewhere / "linked.jpg")
    (images / "notes.txt").write_text("not an image")
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["dataset_files"] == 6  # 4 jpg + linked.jpg + notes.txt
    card = (out / "README.md").read_text()
    assert "| Images | 5 files" in card

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert (restored / "images" / "linked.jpg").read_bytes() == b"linked-bytes"
    assert (restored / "images" / "notes.txt").is_file()


def test_staging_dir_with_unrelated_contents_is_refused(tmp_path: Path) -> None:
    """Clearing a pre-existing --out must not delete a directory that is not an earlier pack."""
    images, _cache = _dataset(tmp_path)
    out = tmp_path / "repo"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("mine")
    upload = _load("upload_depth.py")
    with pytest.raises(SystemExit, match="Refusing to clear"):
        upload.main(["--images", str(images), "--without-cache", "--out", str(out)])
    assert keep.read_text() == "mine"


def _more_images(tmp_path: Path, count: int = 2) -> Path:
    """Build a second image directory that is not an earlier pack's source.

    Args:
        tmp_path: Test root.
        count: Number of images to write.

    Returns:
        The new image directory.
    """
    more = tmp_path / "more"
    more.mkdir()
    for index in range(count):
        (more / f"extra{index}.jpg").write_bytes(b"y" * (20 + index))
    return more


def test_add_to_appends_shards_and_keeps_the_existing_ones(tmp_path: Path) -> None:
    """An addition writes later shards, leaves the earlier ones alone, and merges the counts."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0
    before = json.loads((out / "manifest.json").read_text())
    first_shard = (out / "shard-0001.tar").read_bytes()

    more = _more_images(tmp_path)
    assert upload.main(["--images", str(more), "--add-to", str(out)]) == 0

    after = json.loads((out / "manifest.json").read_text())
    assert after["dataset_files"] == before["dataset_files"] + 2
    assert after["dataset_bytes"] == before["dataset_bytes"] + sum(
        (more / name).stat().st_size for name in ("extra0.jpg", "extra1.jpg")
    )
    assert len(after["shards"]) == len(before["shards"]) + 1
    assert after["shards"][: len(before["shards"])] == before["shards"]
    assert after["shards"][-1]["path"] == "shard-0002.tar"
    assert after["includes_cache"] is False
    assert after["repo_id"] == before["repo_id"]
    assert after["additions"] == [
        {
            "image_root": str(more.resolve()),
            "files": 2,
            "bytes": after["dataset_bytes"] - before["dataset_bytes"],
            "shards": ["shard-0002.tar"],
            "added_utc": after["updated_utc"],
        }
    ]

    assert (out / "shard-0001.tar").read_bytes() == first_shard
    assert (out / "extract_dataset.py").is_file()
    card = (out / "README.md").read_text()
    assert "| Images | 6 files" in card
    assert "| Additions | 2 file(s) from" in card
    assert "the image directory is the whole dataset" in card

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert sorted(p.name for p in (restored / "images").iterdir()) == [
        "0000.jpg", "0001.jpg", "0002.jpg", "0003.jpg", "extra0.jpg", "extra1.jpg",
    ]


def test_add_to_is_idempotent(tmp_path: Path) -> None:
    """Re-running an addition packs nothing twice."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0
    more = _more_images(tmp_path)
    assert upload.main(["--images", str(more), "--add-to", str(out)]) == 0
    packed = json.loads((out / "manifest.json").read_text())

    with pytest.raises(SystemExit, match="already in the pack"):
        upload.main(["--images", str(more), "--add-to", str(out)])
    assert json.loads((out / "manifest.json").read_text()) == packed


def test_add_to_dry_run_writes_nothing(tmp_path: Path) -> None:
    """A rehearsal reports the next shard name and leaves the pack untouched."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0
    before = json.loads((out / "manifest.json").read_text())

    more = _more_images(tmp_path)
    assert upload.main(["--images", str(more), "--add-to", str(out), "--dry-run"]) == 0
    assert json.loads((out / "manifest.json").read_text()) == before
    assert not (out / "shard-0002.tar").exists()


def test_add_to_refuses_a_pack_that_ships_a_cache(tmp_path: Path) -> None:
    """A cache pack cannot be extended in place; only images-only packs can."""
    images, cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--cache", str(cache), "--out", str(out)]) == 0
    more = _more_images(tmp_path)
    with pytest.raises(SystemExit, match="ships a teacher cache"):
        upload.main(["--images", str(more), "--add-to", str(out)])


def test_add_to_refuses_cache_and_preview_flags(tmp_path: Path) -> None:
    """An addition ships neither a cache nor a preview, because it reads only the new files."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0
    more = _more_images(tmp_path)

    with pytest.raises(SystemExit, match="packs images only"):
        upload.main(["--images", str(more), "--add-to", str(out), "--cache", str(more)])
    with pytest.raises(SystemExit, match="samples the whole pack"):
        upload.main(["--images", str(more), "--add-to", str(out), "--preview-rows", "1"])


def test_add_to_refuses_a_directory_that_is_not_a_pack(tmp_path: Path) -> None:
    """Pointing --add-to at a plain directory is an error, not a new pack."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="holds no manifest.json"):
        upload.main(["--images", str(images), "--add-to", str(empty), "--without-cache"])


def _base_provenance(tmp_path: Path) -> Path:
    """Write a base-source provenance file describing images already in a pack.

    Args:
        tmp_path: Test root.

    Returns:
        The JSON file's path.
    """
    path = tmp_path / "base-provenance.json"
    path.write_text(
        json.dumps(
            {
                "sources": {
                    "coco": {
                        "versions": ["2017"],
                        "files": 4,
                        "bytes": 106,
                        "licenses": ["Annotations CC BY 4.0; images retain their own source terms."],
                        "dataset": "someone/omni-depth-coco",
                    }
                }
            }
        )
    )
    return path


def test_description_and_base_provenance_reach_the_card(tmp_path: Path) -> None:
    """The card carries the supplied description and the sources already in the pack."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    argv = [
        "--images", str(images), "--without-cache", "--out", str(out),
        "--description", "Depth adaptation images for the Omni head.",
        "--base-provenance", str(_base_provenance(tmp_path)),
    ]
    assert upload.main(argv) == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["description"] == "Depth adaptation images for the Omni head."
    assert manifest["base_provenance"]["sources"]["coco"]["dataset"] == "someone/omni-depth-coco"
    card = (out / "README.md").read_text()
    assert "Depth adaptation images for the Omni head." in card
    assert "| `coco` | `2017` | 4 | 0.00 GiB |" in card
    assert "repacked from `someone/omni-depth-coco`" in card


def test_refresh_card_rewrites_the_card_without_packing(tmp_path: Path) -> None:
    """Re-rendering the card leaves the shards and counts untouched."""
    images, _cache = _dataset(tmp_path)
    upload = _load("upload_depth.py")
    out = tmp_path / "repo"
    assert upload.main(["--images", str(images), "--without-cache", "--out", str(out)]) == 0
    before = json.loads((out / "manifest.json").read_text())
    shards = sorted(path.name for path in out.glob("shard-*.tar"))

    with pytest.raises(SystemExit, match="requires --add-to"):
        upload.main(["--refresh-card"])
    with pytest.raises(SystemExit, match="drop --images"):
        upload.main(["--refresh-card", "--images", str(images), "--add-to", str(out)])

    argv = [
        "--add-to", str(out), "--refresh-card", "--no-upload",
        "--description", "Depth adaptation images for the Omni head.",
        "--base-provenance", str(_base_provenance(tmp_path)),
    ]
    assert upload.main(argv) == 0

    after = json.loads((out / "manifest.json").read_text())
    assert after["shards"] == before["shards"]
    assert after["dataset_files"] == before["dataset_files"]
    assert sorted(path.name for path in out.glob("shard-*.tar")) == shards
    card = (out / "README.md").read_text()
    assert "Depth adaptation images for the Omni head." in card
    assert "| `coco` | `2017` | 4 |" in card

