"""Synthetic COCO and Open Images supervised dataset fixtures."""

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from omni.core.storage import file_record
from omni.data import standard
from omni.data.sources import OPENIMAGES_BOXES, OPENIMAGES_CLASSES


def write_file(root: Path, relative: str, data: bytes) -> dict:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return file_record(root, path)


def image_bytes(color: int) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (12, 10), (color, 0, 0)).save(stream, format="PNG")
    return stream.getvalue()


def coco_selection(root: Path, name: str, ids: list[int]) -> None:
    samples, images, annotations = [], [], []
    for image_id in ids:
        asset = write_file(root, f"raw/coco/{image_id}.png", image_bytes(image_id))
        samples.append({"id": image_id, "image_key": f"coco:{image_id}", "status": "complete", "assets": [asset]})
        images.append({"id": image_id, "width": 12, "height": 10, "file_name": f"{image_id}.png"})
        if image_id % 2:
            annotations.append(
                {
                    "id": image_id,
                    "image_id": image_id,
                    "category_id": 9,
                    "bbox": [1, 2, 4, 5],
                    "area": 20,
                    "iscrowd": 0,
                    "segmentation": [[1, 2, 5, 2, 5, 7, 1, 7]],
                }
            )
    document = {"images": images, "annotations": annotations, "categories": [{"id": 9, "name": "cat"}]}
    annotation = write_file(root, f"selections/coco/{name}/annotations.json", json.dumps(document).encode())
    manifest = {
        "schema": 1,
        "status": "complete",
        "dataset": "coco",
        "version": "2017",
        "split": "train",
        "samples": samples,
        "annotations": [annotation],
    }
    write_file(root, f"selections/coco/{name}/manifest.json", json.dumps(manifest).encode())


def oi_selection(root: Path) -> None:
    samples = []
    for image_id, color in [("pos", 51), ("unknown", 52)]:
        asset = write_file(root, f"raw/oi/{image_id}.png", image_bytes(color))
        samples.append({"id": image_id, "image_key": f"oi:{image_id}", "status": "complete", "assets": [asset]})
    classes = write_file(root, f"raw/oi/{OPENIMAGES_CLASSES.filename}", b"LabelName,DisplayName\n/m/cat,Cat\n")
    boxes = write_file(
        root,
        f"raw/oi/{OPENIMAGES_BOXES.filename}",
        b"ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\npos,/m/cat,0.25,0.75,0.1,0.6,0\n",
    )
    manifest = {
        "schema": 1,
        "status": "complete",
        "dataset": "openimages",
        "version": "v7",
        "split": "train",
        "samples": samples,
        "sources": [classes, boxes],
    }
    write_file(root, "selections/openimages/val/manifest.json", json.dumps(manifest).encode())


def args(root: Path, *extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--name", default="example")
    parser.add_argument("--storage", choices=("copy", "symlink"), default="copy")
    parser.add_argument("--dry-run", action="store_true")
    standard.add_arguments(parser)
    return parser.parse_args(list(extra))


def test_mixed_sources_preserve_masks_negatives_and_coco_loader(tmp_path: Path) -> None:
    coco_selection(tmp_path, "train", [1, 2])
    coco_selection(tmp_path, "test", [3])
    oi_selection(tmp_path)
    options = args(
        tmp_path,
        "--train-selection",
        "coco/train",
        "--val-selection",
        "openimages/val",
        "--test-selection",
        "coco/test",
        "--dry-run",
    )
    assert standard.run_prepare(options) == 0
    assert not (tmp_path / "datasets").exists()
    options.dry_run = False
    assert standard.run_prepare(options) == 0
    dataset = tmp_path / "datasets/standard/example"
    documents = {
        split: json.loads((dataset / split / "_annotations.coco.json").read_text())
        for split in ("train", "valid", "test")
    }
    assert all(doc["categories"] == documents["train"]["categories"] for doc in documents.values())
    assert len(documents["train"]["images"]) == 2
    assert len(documents["train"]["annotations"]) == 1
    assert documents["train"]["annotations"][0]["segmentation"] == [[1, 2, 5, 2, 5, 7, 1, 7]]
    assert len(documents["valid"]["images"]) == 1
    assert documents["valid"]["annotations"][0]["bbox"] == pytest.approx([3, 1, 6, 5])
    metadata = json.loads((dataset / "dataset.json").read_text())
    assert "partial" in metadata["limitations"][0]
    assert not any(row["source_id"] == "unknown" for row in metadata["splits"]["valid"]["assets"])
    coco = pytest.importorskip("pycocotools.coco").COCO
    for split in documents:
        indexed = coco(str(dataset / split / "_annotations.coco.json"))
        assert len(indexed.getImgIds()) == len(documents[split]["images"])
    pytest.importorskip("rfdetr")
    from rfdetr.datasets.coco import CocoDetection, build_roboflow_from_coco

    for split in documents:
        reader = CocoDetection(dataset / split, dataset / split / "_annotations.coco.json", transforms=None)
        assert len(reader) == len(documents[split]["images"])
        reader[0]
    upstream = argparse.Namespace(
        dataset_dir=dataset,
        square_resize_div_64=False,
        segmentation_head=False,
        multi_scale=False,
        expanded_scales=False,
        patch_size=14,
        num_windows=4,
    )
    for upstream_split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        reader = build_roboflow_from_coco(upstream_split, upstream, 56)
        assert len(reader) == len(documents[folder]["images"])
        reader[0]


def test_seeded_splits_are_deterministic_and_leaks_rejected(tmp_path: Path) -> None:
    coco_selection(tmp_path, "all", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    opts = args(tmp_path, "--train-selection", "coco/all", "--val-fraction", "0.2", "--test-fraction", "0.2")
    standard.run_prepare(opts)
    first = tmp_path / "datasets/standard/example"
    opts.name = "second"
    standard.run_prepare(opts)
    second = tmp_path / "datasets/standard/second"
    for split in ("train", "valid", "test"):
        assert (first / split / "_annotations.coco.json").read_bytes() == (
            second / split / "_annotations.coco.json"
        ).read_bytes()
    opts.name = "bad"
    opts.val_selection, opts.val_fraction, opts.test_fraction = "coco/all", None, None
    with pytest.raises(ValueError, match="Duplicate"):
        standard.run_prepare(opts)


def test_standard_import_does_not_import_torch() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import omni.data.standard; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_standard_clamps_boundary_boxes_and_skips_degenerate(tmp_path: Path) -> None:
    coco_selection(tmp_path, "train", [1, 2])
    # Inject a boundary-epsilon box and a degenerate zero-width box into COCO annotations.
    ann_path = tmp_path / "selections/coco/train/annotations.json"
    doc = json.loads(ann_path.read_text())
    doc["annotations"].append(
        {
            "id": 100,
            "image_id": 1,
            "category_id": 9,
            "bbox": [-0.0005, 0.0, 12.001, 10.0005],
            "area": 120.0,
            "iscrowd": 0,
        }
    )
    doc["annotations"].append(
        {"id": 101, "image_id": 1, "category_id": 9, "bbox": [2.0, 2.0, 0.0, 4.0], "area": 1.0, "iscrowd": 0}
    )
    ann_path.write_bytes(json.dumps(doc).encode())
    # Recompute selection manifest receipt for annotations.json.
    manifest_path = tmp_path / "selections/coco/train/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["annotations"] = [file_record(tmp_path, ann_path)]
    manifest_path.write_bytes(json.dumps(manifest).encode())

    # Open Images with a boundary-epsilon box and a degenerate box.
    oi_selection(tmp_path)
    oi_boxes = tmp_path / f"raw/oi/{OPENIMAGES_BOXES.filename}"
    oi_boxes.write_text(
        "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf\n"
        "pos,/m/cat,-0.00005,1.00005,0.1,0.6,0\n"
        "pos,/m/cat,0.5,0.5,0.1,0.6,0\n"
    )
    oi_manifest_path = tmp_path / "selections/openimages/val/manifest.json"
    oi_manifest = json.loads(oi_manifest_path.read_text())
    oi_manifest["sources"][1] = file_record(tmp_path, oi_boxes)
    oi_manifest_path.write_bytes(json.dumps(oi_manifest).encode())

    opts = args(tmp_path, "--train-selection", "coco/train", "--val-selection", "openimages/val")
    assert standard.run_prepare(opts) == 0
    dataset = tmp_path / "datasets/standard/example"
    metadata = json.loads((dataset / "dataset.json").read_text())
    assert metadata["verification"]["skipped_degenerate_boxes"] == 2
    val_coco = json.loads((dataset / "valid/_annotations.coco.json").read_text())
    assert len(val_coco["annotations"]) == 1
    assert val_coco["annotations"][0]["bbox"] == pytest.approx([0.0, 1.0, 12.0, 5.0])
