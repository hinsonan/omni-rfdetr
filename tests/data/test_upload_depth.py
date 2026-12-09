"""CPU tests for packing an image directory plus cache into shards and restoring it."""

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
    (cache / "index.json").write_text(json.dumps({"image_root": str(images)}))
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
    assert "8 file(s)" in capsys.readouterr().out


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
    assert manifest["dataset_files"] == 8  # 4 images + 2 lists + index + 1 entry
    assert all(entry["sha256"] for entry in manifest["shards"])
    assert (out / "extract_dataset.py").is_file()

    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(out / "manifest.json"), "--output", str(restored)]) == 0
    assert sorted(p.name for p in (restored / "images").iterdir()) == [f"{i:04d}.jpg" for i in range(4)]
    assert (restored / "cache" / "splits" / "train.txt").is_file()
    assert not (restored / "cache" / "tmp").exists()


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
