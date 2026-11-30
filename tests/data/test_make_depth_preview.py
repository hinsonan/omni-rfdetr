"""CPU tests for the browsable Parquet preview of a shard pack."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
DATASET = "fixture"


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


def _label(key: str, depth: np.ndarray, valid: np.ndarray) -> bytes:
    """Encode one synthetic depth label as the dataset's ``.npz`` payload.

    Args:
        key: Sample key, stored for readability only.
        depth: Relative inverse depth, zero where invalid.
        valid: Validity mask.

    Returns:
        The compressed ``.npz`` bytes.
    """
    buffer = io.BytesIO()
    np.savez(
        buffer,
        inverse_depth=depth.astype(np.float32),
        valid_mask=valid,
        original_wh=np.array([4, 4]),
        teacher_hw=np.array(depth.shape),
    )
    return buffer.getvalue()


def _image(key: str) -> bytes:
    """Encode one synthetic RGB image.

    Args:
        key: Sample key, used to vary the pixel value.

    Returns:
        The encoded JPEG bytes.
    """
    buffer = io.BytesIO()
    array = np.full((8, 8, 3), len(key) * 8 % 255, dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(buffer, format="JPEG")
    return buffer.getvalue()


def _write_shard(path: Path, members: list[tuple[str, bytes]]) -> None:
    """Write one tar shard from name to payload pairs.

    Args:
        path: Destination shard.
        members: Member name and bytes, in archive order.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def _pack(parent: Path) -> Path:
    """Build a two-shard pack whose labels sit in a later shard than its images.

    Args:
        parent: Directory that becomes the pack.

    Returns:
        The pack directory.
    """
    keys = ["a" * 64, "b" * 64, "c" * 64]
    depths = {
        keys[0]: (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[True, True], [True, False]])),
        keys[1]: (np.array([[4.0, 3.0], [2.0, 1.0]]), np.ones((2, 2), dtype=bool)),
        keys[2]: (np.array([[2.0, 2.0], [2.0, 2.0]]), np.ones((2, 2), dtype=bool)),
    }
    receipt = {
        "schema": 1,
        "storage": "copy",
        "files": {
            "DATACARD.md": {"bytes": 32, "sha256": "0" * 64},
            **{f"train/{key}.jpg": {"bytes": 64, "sha256": "1" * 64} for key in keys},
            **{f"train/depth/{key}.npz": {"bytes": 512, "sha256": "2" * 64} for key in keys},
            **{f"valid/{key}.jpg": {"bytes": 64, "sha256": "3" * 64} for key in keys},
        },
    }
    datacard = f"# Dataset Card: `{DATASET}`\n\n| Storage | `copy` |\n".encode()
    first = [("DATACARD.md", datacard), ("_omni_assets.json", json.dumps(receipt).encode())]
    first.extend((f"train/{key}.jpg", _image(key)) for key in keys)
    second = [
        (f"train/depth/{key}.npz", _label(key, *depths[key]))
        for key in keys
    ]
    _write_shard(parent / "shards" / "dataset-000.tar", first)
    _write_shard(parent / "shards" / "dataset-001.tar", second)
    manifest = {
        "schema": 1,
        "kind": "omni-depth-shards",
        "name": DATASET,
        "repo_id": "user/repo",
        "dataset_bytes": 4096,
        "dataset_files": 9,
        "shards": [
            {"path": "shards/dataset-000.tar", "bytes": 1, "sha256": "0" * 64, "files": 5},
            {"path": "shards/dataset-001.tar", "bytes": 1, "sha256": "0" * 64, "files": 3},
        ],
    }
    (parent / "manifest.json").write_text(json.dumps(manifest))
    return parent


def test_render_depth_blackens_pixels_without_supervision() -> None:
    """Invalid pixels must be black and the valid fraction must match the mask."""
    preview = _load("make_depth_preview.py")
    depth = np.array([[1.0, 2.0], [0.0, 4.0]], dtype=np.float32)
    valid = np.array([[True, True], [False, True]])

    png, fraction = preview._render_depth(_label("k", depth, valid))  # noqa: SLF001

    assert fraction == pytest.approx(0.75)
    pixels = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    assert pixels.shape == (2, 2, 3)
    assert tuple(pixels[1, 0]) == (0, 0, 0)
    assert tuple(pixels[0, 0]) != (0, 0, 0)


def test_scan_pack_pairs_images_with_labels_from_a_later_shard(tmp_path: Path) -> None:
    """The scan must read images from one shard and their labels from another."""
    preview = _load("make_depth_preview.py")
    pack = _pack(tmp_path)
    manifest = json.loads((pack / "manifest.json").read_text())

    datacard, receipt, receipt_bytes, rows = preview._scan_pack(pack, manifest, "train", 2)  # noqa: SLF001

    assert datacard.startswith(b"# Dataset Card")
    assert receipt is not None and receipt_bytes > 0
    assert [row["key"] for row in rows] == ["a" * 64, "b" * 64]
    assert rows[0]["depth_valid_fraction"] == pytest.approx(0.75)
    assert rows[1]["depth_valid_fraction"] == pytest.approx(1.0)
    assert Image.open(io.BytesIO(rows[0]["depth"])).format == "PNG"


def test_main_writes_a_viewer_configuration_and_both_trees(tmp_path: Path) -> None:
    """The preview plus its README must give the dataset viewer a usable config."""
    pytest.importorskip("datasets")
    pytest.importorskip("pyarrow")
    from datasets import Dataset
    from datasets import Image as ImageFeature

    preview = _load("make_depth_preview.py")
    pack = _pack(tmp_path)

    assert preview.main(["--pack-dir", str(pack), "--rows", "2"]) == 0

    readme = (pack / "README.md").read_text()
    assert readme.startswith("---\nconfigs:\n  - config_name: preview")
    assert "## Preview" in readme
    assert "33.33%" in readme
    assert "| Storage | `copy` |" in readme
    assert "## Repository layout" in readme
    assert "## Extracted dataset layout" in readme
    assert "dataset-preview.parquet" in readme
    assert "depth/" in readme

    dataset = Dataset.from_parquet(str(pack / "preview" / "dataset-preview.parquet"))
    assert len(dataset) == 2
    assert isinstance(dataset.features["image"], ImageFeature)
    assert isinstance(dataset.features["depth"], ImageFeature)
    assert dataset[0]["image"].size == (8, 8)
    assert dataset.features["depth_valid_fraction"].dtype == "float32"
