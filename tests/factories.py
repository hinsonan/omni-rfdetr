"""Shared synthetic fixtures for the test suite.

Only CPU fixtures live here: no downloads, model weights or benchmark data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.depth.training.recipe import DepthRecipe


def pattern(height: int = 16, width: int = 16) -> torch.Tensor:
    """Monotonic inverse-depth ramp; unique values, so any ordering loss has signal."""
    y = torch.linspace(0.25, 1.8, height)
    x = torch.linspace(0.4, 1.4, width)
    return y[:, None] * x[None, :] + 0.2


def sample(index: int, *, offset: float = 0.0, size: int = 16) -> dict[str, Any]:
    """One trainer sample; ``index``/``offset`` keep rows distinguishable."""
    target = pattern(size, size) + index * 0.01 + offset
    image = (target / target.max()).unsqueeze(0).repeat(3, 1, 1)
    return {
        "image": image.float().clamp(0, 1),
        "targets": {
            "depth": {
                "inverse_depth": target.float(),
                "valid_mask": torch.ones_like(target, dtype=torch.bool),
            }
        },
    }


def probe_recipe(**changes: Any) -> DepthRecipe:
    """Tiny CPU recipe: one short epoch, no augmentation, no ranking weight."""
    payload: dict[str, Any] = {
        **DepthRecipe().to_dict(),
        "batch_size": 2,
        "accumulation": 1,
        "workers": 0,
        "photometric": False,
        "horizontal_flip": 0.0,
        "adapt_only_epochs": 0,
        "gradient_scales": 2,
        "ranking_pairs": 32,
        "ranking_weight": 0.0,
        "lr": 1e-2,
        "lr_preserve": 1e-2,
        "val_diagnostics": 2,
        "patience": 5,
    }
    payload.update(changes)
    return DepthRecipe.from_dict(payload)


class NamedHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.neck = nn.Module()
        self.neck.reassemble_stage = nn.Conv2d(1, 1, 1)
        self.neck.convs = nn.Conv2d(1, 1, 1)
        self.neck.fusion_stage = nn.Conv2d(1, 1, 1)
        self.head = nn.Conv2d(1, 1, 1)
        self.norm = nn.BatchNorm2d(1)


class ProbeModel(nn.Module):
    """Stand-in with the attributes the schema-1 checkpoint requires."""

    def __init__(self) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(1, 1)
        self.depth_head = nn.Conv2d(3, 1, 1)
        self.means = (0.485, 0.456, 0.406)
        self.stds = (0.229, 0.224, 0.225)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, images: torch.Tensor, *, tasks: object = ("depth",)) -> dict[str, torch.Tensor]:
        del tasks
        return {"pred_depth": F.softplus(self.depth_head(images))}


#: Repository root, for tests that shell out or read packaged files.
REPO_ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: Any) -> None:
    """Write compact JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def manifest_asset_record(root: Path, path: Path, source: str = "fixture") -> dict[str, Any]:
    """Build the ``{path, bytes, sha256, source}`` record manifests store."""
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": source,
    }


JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


@dataclass(frozen=True)
class CollectionFixture:
    """Synthetic COCO train/dev root joined with pseudo-depth labels."""

    root: Path
    #: Parsed manifest documents keyed by partition ("train"/"val").
    manifests: dict[str, Any]
    #: Manifest file paths keyed by partition, plus "depth".
    paths: dict[str, Path]
    #: The pseudo-depth manifest document.
    depth: dict[str, Any]
    command: list[str]
    output: Path


def make_collection_root(root: Path) -> CollectionFixture:
    """Build the synthetic COCO + pseudo-depth manifests used by collection tests."""
    import numpy as np
    from PIL import Image

    manifests: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    depth: dict[str, Any] = {
        "schema": 1,
        "kind": "depth-pseudo-labels",
        "status": "complete",
        "samples": [],
        "sources": [],
        "annotations": [],
        "recipe": {"teacher": "depth-anything/DA3MONO-LARGE", "label_size": 4},
        "teacher": {"license": "Apache-2.0"},
    }
    for split, ids, role in (("train", [1, 2], "train"), ("val", [3], "dev")):
        manifest_path = root / f"selections/coco/{split}/manifest.json"
        paths[split] = manifest_path
        manifest: dict[str, Any] = {
            "schema": 1,
            "status": "complete",
            "dataset": "coco",
            "version": "2017",
            "split": "train",
            "role": role,
            "samples": [],
            "annotations": [],
            "sources": [],
        }
        images, annotations, poses = [], [], []
        for image_id in ids:
            image_path = root / f"raw/coco/2017/train2017/{image_id:012}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            rgb = np.zeros((6, 8, 3), dtype=np.uint8)
            rgb[..., 0] = np.arange(8)[None] * 20
            rgb[..., 1] = image_id * 20
            rgb[1:5, 1:4, 2] = 255
            Image.fromarray(rgb).save(image_path)
            image = {"id": image_id, "file_name": image_path.name, "width": 8, "height": 6, "license": 4}
            rgb_asset = manifest_asset_record(root, image_path)
            key = f"coco2017:train2017/{image_path.name}"
            images.append(image)
            manifest["samples"].append(
                {"id": image_id, "image_key": key, "status": "complete", "image": image, "assets": [rgb_asset]}
            )
            if image_id != 2:
                annotation = {
                    "id": image_id * 10,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [1, 1, 3, 4],
                    "area": 12,
                    "iscrowd": 0,
                    "segmentation": [[1, 1, 4, 1, 4, 5, 1, 5]],
                }
                annotations.append(annotation)
                points = [0, 0, 0] * 17
                points[3:9] = [2, 2, 2, 3, 2, 1]
                poses.append({**annotation, "keypoints": points, "num_keypoints": 2})
            label_path = root / f"labels/depth/fixture/labels/{image_id}.npz"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            inverse = np.tile(np.arange(1, 5, dtype=np.float32), (4, 1))
            valid = np.ones((4, 4), dtype=bool)
            valid[0, 0] = False
            inverse[~valid] = 0
            np.savez(
                label_path,
                inverse_depth=inverse,
                valid_mask=valid,
                original_wh=np.array([8, 6]),
                teacher_hw=np.array([28, 42]),
            )
            depth["samples"].append(
                {
                    "id": image_id,
                    "image_key": key,
                    "status": "complete",
                    "role": role,
                    "input_manifest": manifest_path.relative_to(root).as_posix(),
                    "image": rgb_asset,
                    "original_wh": [8, 6],
                    "teacher_hw": [28, 42],
                    "label_hw": [4, 4],
                    "valid_fraction": float(valid.mean()),
                    "assets": [
                        {**rgb_asset, "role": "rgb"},
                        {**manifest_asset_record(root, label_path), "role": "pseudo_inverse_depth"},
                    ],
                }
            )
        category = {"id": 1, "name": "person", "supercategory": "person"}
        for filename, anns, categories in (
            ("annotations.json", annotations, [category]),
            ("person_keypoints.json", poses, [{**category, "keypoints": JOINTS, "skeleton": [[2, 3]]}]),
        ):
            path = manifest_path.parent / filename
            write_json(path, {"images": images, "annotations": anns, "categories": categories})
            manifest["annotations"].append(manifest_asset_record(root, path))
        manifests[split] = manifest
        write_json(manifest_path, manifest)
    paths["depth"] = root / "labels/depth/fixture/manifest.json"
    write_json(paths["depth"], depth)
    command = [
        # The synthetic label manifest has no DA3 recipe sidecar. Generate a
        # matching cache before exercising this command, or use the builder API.
        "data", "prepare", "depth", "--root", str(root), "--name", "fixture",
        "--train-selection", "coco/train",
        "--val-selection", "coco/val",
        "--label-set", "fixture",
    ]
    return CollectionFixture(root, manifests, paths, depth, command, root / "datasets/depth/fixture")


def add_duplicate_train_sample(
    root: Path, manifest_path: Path, depth_path: Path, *, source_id: int = 1, new_id: int = 4
) -> None:
    """Add a byte-identical copy of one COCO train sample under a new image id.

    The copy shares its PNG bytes (and so its SHA-256) with ``source_id``, which
    is what preparation's exact-duplicate checks are meant to reject or dedupe.

    Args:
        root: Data root populated by ``make_collection_root``.
        manifest_path: COCO train selection manifest to extend.
        depth_path: Pseudo-depth manifest to extend with a matching label row.
        source_id: Existing train image id whose bytes are reused.
        new_id: New image id for the copy; must not already exist.
    """
    manifest = json.loads(manifest_path.read_text())
    source = next(sample for sample in manifest["samples"] if sample["id"] == source_id)
    image_path = root / source["assets"][0]["path"]
    copy_path = image_path.with_name(f"{new_id:012}.png")
    copy_path.write_bytes(image_path.read_bytes())
    image = {**source["image"], "id": new_id, "file_name": copy_path.name}
    key = f"coco2017:train2017/{copy_path.name}"
    manifest["samples"].append(
        {"id": new_id, "image_key": key, "status": "complete", "image": image,
         "assets": [manifest_asset_record(root, copy_path)]}
    )
    for filename in ("annotations.json", "person_keypoints.json"):
        path = manifest_path.parent / filename
        document = json.loads(path.read_text())
        document["images"].append(image)
        copied = [
            {**annotation, "id": max((a["id"] for a in document["annotations"]), default=0) + 1 + index,
             "image_id": new_id}
            for index, annotation in enumerate(
                annotation for annotation in document["annotations"] if annotation["image_id"] == source_id
            )
        ]
        document["annotations"].extend(copied)
        write_json(path, document)
        manifest["annotations"] = [
            manifest_asset_record(root, path) if Path(asset["path"]).name == filename else asset
            for asset in manifest["annotations"]
        ]
    write_json(manifest_path, manifest)

    depth = json.loads(depth_path.read_text())
    depth_source = next(sample for sample in depth["samples"] if sample["id"] == source_id)
    label_path = root / "labels/depth/fixture/labels" / f"{new_id}.npz"
    label_path.write_bytes((root / depth_source["assets"][1]["path"]).read_bytes())
    depth["samples"].append(
        {
            **depth_source,
            "id": new_id,
            "image_key": key,
            "image": manifest_asset_record(root, copy_path),
            "assets": [
                {**manifest_asset_record(root, copy_path), "role": "rgb"},
                {**manifest_asset_record(root, label_path), "role": "pseudo_inverse_depth"},
            ],
        }
    )
    write_json(depth_path, depth)


def add_openimages(root: Path, depth_path: Path, ids: tuple[str, ...] = ("oi-a", "oi-b")) -> Path:
    """Add a depth-only Open Images selection to an existing collection fixture.

    Writes RGB, pseudo-depth labels and a source manifest, and appends the label
    rows to the shared depth manifest so one collection can join both corpora.

    Args:
        root: Data root already populated by ``make_collection_root``.
        depth_path: Pseudo-depth manifest to extend.
        ids: Open Images ids to fabricate.

    Returns:
        The source manifest path of the new corpus.
    """
    import numpy as np
    from PIL import Image

    manifest_path = root / "selections/openimages/train/manifest.json"
    manifest: dict[str, Any] = {
        "schema": 1,
        "status": "complete",
        "dataset": "openimages",
        "version": "v7",
        "split": "train",
        "role": "train",
        "terms": "https://storage.googleapis.com/openimages/web/factsfigures_v7.html",
        "license_note": "Fixture licences.",
        "licenses": {"https://creativecommons.org/licenses/by/4.0/": len(ids)},
        "samples": [],
        "annotations": [],
        "sources": [],
    }
    depth = json.loads(depth_path.read_text())
    for index, image_id in enumerate(ids):
        image_path = root / f"raw/openimages/v7/train/{image_id}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        rgb[..., 2] = np.arange(8)[None] * 20
        rgb[..., 1] = (index + 7) * 20
        Image.fromarray(rgb).save(image_path)
        rgb_asset = manifest_asset_record(root, image_path)
        key = f"openimages-v7:{image_id}"
        manifest["samples"].append(
            {
                "id": image_id,
                "image_key": key,
                "status": "complete",
                "image": {"id": image_id, "license": "https://creativecommons.org/licenses/by/4.0/"},
                "assets": [rgb_asset],
            }
        )
        label_path = root / f"labels/depth/fixture/labels/{image_id}.npz"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        inverse = np.tile(np.arange(1, 5, dtype=np.float32), (4, 1))
        valid = np.ones((4, 4), dtype=bool)
        valid[3, 3] = False
        inverse[~valid] = 0
        np.savez(
            label_path,
            inverse_depth=inverse,
            valid_mask=valid,
            original_wh=np.array([8, 6]),
            teacher_hw=np.array([28, 42]),
        )
        depth["samples"].append(
            {
                "id": image_id,
                "image_key": key,
                "status": "complete",
                "role": "train",
                "input_manifest": manifest_path.relative_to(root).as_posix(),
                "image": rgb_asset,
                "original_wh": [8, 6],
                "teacher_hw": [28, 42],
                "label_hw": [4, 4],
                "valid_fraction": float(valid.mean()),
                "assets": [
                    {**rgb_asset, "role": "rgb"},
                    {**manifest_asset_record(root, label_path), "role": "pseudo_inverse_depth"},
                ],
            }
        )
    write_json(manifest_path, manifest)
    write_json(depth_path, depth)
    return manifest_path


@dataclass(frozen=True)
class EvalFixture:
    """Synthetic held-out root: one manifest per benchmark plus its predictions."""

    root: Path
    predictions: dict[str, Any]
    manifests: dict[str, Path]
    output: Path
    command: list[str]


def make_eval_root(root: Path) -> EvalFixture:
    """Build the synthetic held-out manifests used by evaluator tests."""
    import numpy as np
    from PIL import Image

    predictions: dict[str, Any] = {}
    manifests: dict[str, Path] = {}
    raw_versions = {
        "da2k": "528f83c",
        "diode": "2019-depth",
        "nyuv2": "test-654",
        "kitti": "eigen-b017a816",
    }
    for dataset, split, shape in (
        ("da2k", "test", (8, 12)),
        ("diode", "val", (8, 12)),
        ("nyuv2", "test", (480, 640)),
        ("kitti", "eigen", (40, 100)),
    ):
        samples = []
        pairs = {}
        for index in range(2):
            image_id = f"images/outdoor/{index}.png" if dataset == "da2k" else str(index)
            key = f"{dataset}:{image_id}"
            image_path = root / f"raw/{dataset}/{raw_versions[dataset]}/{index}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (shape[1], shape[0]), (index * 50, 90, 150)).save(image_path)
            gt = np.linspace(1, 6, shape[0] * shape[1], dtype=np.float32).reshape(shape)
            assets = [{**manifest_asset_record(root, image_path), "role": "rgb"}]
            predictions[key] = 1 / gt
            if dataset == "da2k":
                pairs[image_id] = [{"point1": [0, 1], "point2": [4, 8], "closer_point": "point1"}]
            else:
                depth_path = image_path.with_name(f"{index}-depth.npy")
                mask_path = image_path.with_name(f"{index}-mask.npy")
                np.save(depth_path, gt[..., None] if dataset == "diode" else gt)
                np.save(mask_path, np.ones(shape, dtype=np.float32))
                depth_asset = {**manifest_asset_record(root, depth_path), "role": "depth"}
                mask_asset = {**manifest_asset_record(root, mask_path), "role": "valid_mask"}
                assets.extend([depth_asset, mask_asset])
            samples.append(
                {
                    "id": image_id,
                    "image_key": key,
                    "status": "complete",
                    "assets": assets,
                    "domain": "indoors" if index == 0 else "outdoor",
                    "benchmark_index": index,
                }
            )
        path = root / f"selections/eval/{dataset}/manifest.json"
        annotations = []
        if dataset == "da2k":
            annotation_path = path.with_name("annotations.json")
            write_json(annotation_path, pairs)
            annotations.append(manifest_asset_record(root, annotation_path))
        write_json(
            path,
            {
                "schema": 1,
                "dataset": dataset,
                "split": split,
                "role": "eval",
                "status": "complete",
                "version": "eigen-697-raw-fixture" if dataset == "kitti" else "fixture",
                "samples": samples,
                "sources": [],
                "annotations": annotations,
                "benchmark": {"full_count": 697 if dataset == "kitti" else 654},
            },
        )
        manifests[dataset] = path
    output = root / "results"
    command = [
        "eval", "depth", "--root", str(root), "--model", "da3",
        "--output", str(output), "--previews", "0", "--kitti-split", "eigen",
    ]
    return EvalFixture(root, predictions, manifests, output, command)


def run_stub_fetch(root: Path) -> int:
    """Run ``fetch()`` with a stub DA-2K fetcher that publishes one sample."""
    import omni.data.fetch as fetch_module
    from omni.data.fetch import FetchConfig
    from omni.data.subset import FetchJob

    def fake_fetcher(_job: FetchJob, writer: Any) -> None:
        writer.manifest["samples"] = [{"id": "x", "image_key": "da2k:x", "status": "complete"}]

    original = fetch_module.FETCHERS["da2k"]
    fetch_module.FETCHERS["da2k"] = fake_fetcher  # type: ignore[assignment]
    try:
        return fetch_module.fetch(
            FetchConfig(
                root=root,
                jobs=(FetchJob("da2k", "test", 1, 42, "smoke", frozenset()),),
                transfer_limit=1_000,
                storage_limit=10_000,
                reserve=0,
                accept_terms=True,
            )
        )
    finally:
        fetch_module.FETCHERS["da2k"] = original
