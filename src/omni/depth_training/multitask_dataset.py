"""Task-aware RGB/target loading for immutable Omni collections.

Returns unnormalized RGB tensors in [0,1], absolute xyxy boxes and xyv keypoints.
Resize and deterministic horizontal flip share full-image geometry across tasks.
No random crop, loss, episode sampler or model-specific normalization is implied.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import Dataset

from omni.depth_training.generate_data import download
from omni.depth_training.generate_data.collection import _coco_index, _verified


class OmniDataset(Dataset[dict[str, Any]]):
    """Read only requested tasks; missing targets never become negative examples.

    `image_size` is an integer square size, (height,width), or None for native RGB.
    Variable-size images/instances require `collate_fn`, not default_collate.
    Call set_epoch before constructing each epoch's non-persistent worker iterator
    when using horizontal augmentation; persistent workers retain their own epoch.
    """

    def __init__(
        self,
        collection: str | Path,
        split: str = "train",
        tasks: Sequence[str] = ("depth",),
        *,
        image_size: int | tuple[int, int] | None = None,
        horizontal_flip: float = 0.0,
        seed: int = 42,
    ) -> None:
        path = Path(collection).expanduser().resolve()
        if path.is_dir():
            path = path / "collection.json"
        self.root = path.parent.parent.parent
        self.collection: dict[str, Any] = json.loads(path.read_text())
        if self.collection.get("schema") != 1 or self.collection.get("kind") != "omni-training-collection":
            raise ValueError("Expected an Omni schema-1 training collection.")
        if split not in {"train", "val"}:
            raise ValueError("split must be train or val.")
        self.tasks = frozenset(tasks)
        if not self.tasks or self.tasks - {"boxes", "masks", "pose", "depth"}:
            raise ValueError("Choose one or more tasks from boxes, masks, pose, depth.")
        if not math.isfinite(horizontal_flip) or not 0 <= horizontal_flip <= 1:
            raise ValueError("horizontal_flip must be a probability in [0,1].")
        if split != "train" and horizontal_flip:
            raise ValueError("Validation augmentation is disabled; use horizontal_flip=0.")
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if image_size is not None and (
            len(image_size) != 2 or any(not isinstance(n, int) or n <= 0 for n in image_size)
        ):
            raise ValueError("image_size must be a positive integer or (height,width).")
        self.image_size, self.horizontal_flip = image_size, horizontal_flip
        self.seed, self.epoch = seed, 0
        checked: dict[str, str] = {}
        index = _verified(self.root, self.collection["files"][split], checked)
        with index.open() as stream:
            self.rows = [json.loads(line) for line in stream]
        if len(self.rows) != self.collection["counts"][split] or any(row["partition"] != split for row in self.rows):
            raise ValueError("Collection index count/partition disagrees with metadata.")
        taxonomy_path = _verified(self.root, self.collection["files"]["taxonomy"], checked)
        self.taxonomy: dict[str, Any] = json.loads(taxonomy_path.read_text())
        self.category_map = {int(key): value for key, value in self.taxonomy["category_id_to_contiguous"].items()}
        self.annotations: dict[str, dict[int, list[Any]]] = {}
        kinds = set()
        if self.tasks & {"boxes", "masks"}:
            kinds.add("instances")
        if "pose" in self.tasks:
            kinds.add("pose")
        for kind in sorted(kinds):
            name = f"coco_{split}_{kind}"
            annotation_path = _verified(self.root, self.collection["annotation_sets"][name], checked)
            _, indexed = _coco_index(json.loads(annotation_path.read_text()))
            self.annotations[name] = indexed
        self.pose_flip: list[int] = []
        if "pose" in self.tasks:
            names = self.taxonomy["pose_categories"][0]["keypoints"]
            for name in names:
                counterpart = (
                    "right_" + name[5:]
                    if name.startswith("left_")
                    else ("left_" + name[6:] if name.startswith("right_") else name)
                )
                self.pose_flip.append(names.index(counterpart))
        if "masks" in self.tasks:
            try:
                import pycocotools.mask  # noqa: F401
            except ImportError as error:
                raise ValueError('Mask loading requires pycocotools: python -m pip install -e ".[train]"') from error

    def __len__(self) -> int:
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Change deterministic per-image training flips (independent of worker order)."""
        self.epoch = epoch

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep variable-length instances and optional native-size images as a list."""
        return batch

    def _flip(self, sample_id: str) -> bool:
        digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{sample_id}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.horizontal_flip

    def _objects(
        self,
        reference: dict[str, Any],
        wh: tuple[int, int],
        hw: tuple[int, int],
        flip: bool,
    ) -> dict[str, Any]:
        annotations = self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
        width, height = wh
        out_h, out_w = hw
        boxes = torch.tensor([a["bbox"] for a in annotations], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes *= torch.tensor([out_w / width, out_h / height] * 2)
        if flip:
            boxes[:, [0, 2]] = out_w - boxes[:, [2, 0]]
        return {
            "annotation_ids": torch.tensor([a["id"] for a in annotations], dtype=torch.int64),
            "boxes": boxes,
            "box_format": "xyxy",
            "category_ids": torch.tensor([a["category_id"] for a in annotations], dtype=torch.int64),
            "labels": torch.tensor([self.category_map[a["category_id"]] for a in annotations], dtype=torch.int64),
            "iscrowd": torch.tensor([bool(a.get("iscrowd", 0)) for a in annotations], dtype=torch.bool),
            "area": torch.tensor(
                [a["area"] * (out_w / width) * (out_h / height) for a in annotations], dtype=torch.float32
            ),
            "state": reference["state"],
        }

    def _masks(self, reference: dict[str, Any], wh: tuple[int, int], hw: tuple[int, int], flip: bool) -> torch.Tensor:
        from pycocotools import mask as mask_api

        annotations = self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
        width, height = wh
        decoded = []
        for annotation in annotations:
            segmentation = annotation["segmentation"]
            if not segmentation:
                mask = np.zeros((height, width), dtype=np.uint8)
            else:
                if isinstance(segmentation, list):
                    rle = mask_api.merge(mask_api.frPyObjects(segmentation, height, width))
                elif isinstance(segmentation.get("counts"), list):
                    rle = mask_api.frPyObjects(segmentation, height, width)
                else:
                    rle = segmentation
                mask = mask_api.decode(rle)
                if mask.ndim != 2 or mask.shape != (height, width):
                    raise ValueError("COCO decoded mask dimensions disagree with RGB.")
            resized = Image.fromarray(mask).resize((hw[1], hw[0]), Image.Resampling.NEAREST)
            if flip:
                resized = ImageOps.mirror(resized)
            decoded.append(torch.from_numpy(np.asarray(resized).copy()).bool())
        return torch.stack(decoded) if decoded else torch.empty((0, *hw), dtype=torch.bool)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        width, height = row["image"]["width"], row["image"]["height"]
        hw = self.image_size or (height, width)
        flip = self._flip(row["sample_id"])
        with Image.open(download._path(self.root, row["image"]["path"])) as original:
            if original.size != (width, height):
                raise ValueError("RGB dimensions changed since collection preparation.")
            image = original.convert("RGB").resize((hw[1], hw[0]), Image.Resampling.BILINEAR)
            if flip:
                image = ImageOps.mirror(image)
            rgb = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(255)
        targets: dict[str, Any] = {}
        if self.tasks & {"boxes", "masks"}:
            reference = row["targets"]["instances"]
            targets["instances"] = self._objects(reference, (width, height), hw, flip)
            if "masks" in self.tasks:
                targets["instances"]["masks"] = self._masks(reference, (width, height), hw, flip)
                targets["instances"]["valid_masks"] = torch.tensor(
                    [
                        bool(a["segmentation"])
                        for a in self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
                    ],
                    dtype=torch.bool,
                )
        if "pose" in self.tasks:
            reference = row["targets"]["pose"]
            annotations = self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
            pose = self._objects(reference, (width, height), hw, flip)
            keypoints = torch.tensor([a["keypoints"] for a in annotations], dtype=torch.float32).reshape(-1, 17, 3)
            keypoints[..., 0] *= hw[1] / width
            keypoints[..., 1] *= hw[0] / height
            if flip:
                keypoints = keypoints[:, self.pose_flip]
                keypoints[..., 0] = hw[1] - keypoints[..., 0]
            keypoints[..., :2] = torch.where(keypoints[..., 2:] > 0, keypoints[..., :2], 0)
            pose["keypoints"] = keypoints
            pose["valid_keypoints"] = keypoints[..., 2] > 0
            targets["pose"] = pose
        if "depth" in self.tasks:
            reference = row["targets"]["depth"]
            with np.load(download._path(self.root, reference["asset"]["path"]), allow_pickle=False) as arrays:
                if arrays["valid_mask"].dtype != bool or arrays["inverse_depth"].dtype not in (
                    np.dtype("float16"),
                    np.dtype("float32"),
                ):
                    raise ValueError("Invalid depth/mask dtype.")
                inverse = torch.from_numpy(arrays["inverse_depth"].astype(np.float32))
                valid = torch.from_numpy(arrays["valid_mask"].copy())
                if (
                    arrays["original_wh"].tolist() != [width, height]
                    or list(inverse.shape) != reference["label_hw"]
                    or valid.shape != inverse.shape
                    or not bool(torch.isfinite(inverse).all())
                    or bool((inverse[valid] <= 0).any())
                    or bool((inverse[~valid] != 0).any())
                ):
                    raise ValueError("Depth geometry changed since collection preparation.")
            if inverse.shape != hw:
                weights = F.interpolate(valid[None, None].float(), hw, mode="bilinear", align_corners=False)[0, 0]
                inverse = F.interpolate((inverse * valid)[None, None], hw, mode="bilinear", align_corners=False)[0, 0]
                inverse = inverse / weights.clamp_min(1e-6)
                valid = (weights > 0.999) & torch.isfinite(inverse) & (inverse > 0)
            inverse = torch.where(valid, inverse, 0)
            if flip:
                inverse, valid = inverse.flip(-1), valid.flip(-1)
            targets["depth"] = {
                "inverse_depth": inverse,
                "valid_mask": valid,
                "kind": reference["kind"],
                "supervision": reference["supervision"],
                "source_valid_fraction": reference["valid_fraction"],
            }
        return {
            "sample_id": row["sample_id"],
            "source": row["source"],
            "partition": row["partition"],
            "image": rgb,
            "targets": targets,
            "geometry": {
                "original_wh": (width, height),
                "output_hw": hw,
                "horizontal_flip": flip,
                "scale_xy": (hw[1] / width, hw[0] / height),
            },
        }
