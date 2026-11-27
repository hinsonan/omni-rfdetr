"""Task-aware RGB/target loading for immutable Omni collections.

Returns unnormalized RGB tensors in [0,1], absolute xyxy boxes and xyv keypoints.
Resize and deterministic horizontal flip share full-image geometry across tasks.
No random crop, loss, episode sampler or model-specific normalization is implied.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import Dataset
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.core.coco import index_annotations
from omni.core.storage import verify_record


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
        split: str | Sequence[str] = "train",
        tasks: Sequence[str] = ("depth",),
        *,
        image_size: int | tuple[int, int] | None = None,
        horizontal_flip: float = 0.0,
        crop_prob: float = 0.0,
        crop_scale: tuple[float, float] = (0.5, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 1.33),
        seed: int = 42,
    ) -> None:
        path = _collection_path(collection)
        self.root = path.parent
        self.collection: dict[str, Any] = json.loads(path.read_text())
        if self.collection.get("schema") != 1 or self.collection.get("kind") != "omni-depth-dataset":
            raise ValueError("Expected an Omni schema-1 depth dataset.")
        requested = (split,) if isinstance(split, str) else tuple(split)
        self.splits = tuple("valid" if name == "val" else name for name in requested)
        self.tasks, self.image_size, self.horizontal_flip = _validate_options(
            self.splits, tasks, horizontal_flip, image_size
        )
        self.crop_prob, self.crop_scale, self.crop_ratio = _validate_crop(
            self.splits, self.tasks, crop_prob, crop_scale, crop_ratio
        )
        self.seed, self.epoch = seed, 0
        checked: dict[str, str] = {}
        self.rows = [
            row for name in self.splits for row in _load_index(self.root, self.collection, name, checked)
        ]
        self.taxonomy, self.category_map = _load_taxonomy(self.root, self.collection, checked)
        self.annotations: dict[str, dict[int, list[Any]]] = {}
        for name in self.splits:
            self.annotations.update(_load_annotations(self.root, self.collection, name, self.tasks, checked))
        self.pose_flip = _pose_flip(self.taxonomy) if "pose" in self.tasks else []
        if "masks" in self.tasks:
            _require_masks()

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
        """Decide deterministically whether a sample is mirrored in this epoch.

        Hashing seed, epoch and sample id keeps flips reproducible regardless of
        worker order.

        Args:
            sample_id: Stable sample identifier.

        Returns:
            ``True`` when the image and its targets should be mirrored.
        """
        digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{sample_id}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < self.horizontal_flip

    def _crop(self, sample_id: str, width: int, height: int) -> tuple[float, float, float, float] | None:
        """Sample a deterministic fractional crop box ``(y0, x0, h, w)`` for this epoch.

        Args:
            sample_id: Stable sample identifier.
            width: Original image width in pixels.
            height: Original image height in pixels.

        Returns:
            Fractional ``(y0, x0, h_frac, w_frac)`` in ``[0, 1]``, or ``None`` when
            no crop is applied.
        """
        if self.crop_prob <= 0:
            return None
        digest = hashlib.sha256(f"{self.seed}:{self.epoch}:{sample_id}:crop".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        if rng.random() >= self.crop_prob:
            return None
        return _sample_crop_box(rng, width, height, self.crop_scale, self.crop_ratio)

    def _objects(
        self,
        reference: dict[str, Any],
        wh: tuple[int, int],
        hw: tuple[int, int],
        flip: bool,
    ) -> dict[str, Any]:
        """Convert COCO boxes to output pixels, optionally mirrored.

        Args:
            reference: Instance target record naming the annotation set and image.
            wh: Original ``(width,height)``.
            hw: Output ``(height,width)``.
            flip: Whether to mirror the boxes horizontally.

        Returns:
            Instance fields with absolute xyxy boxes, scaled areas and contiguous labels.
        """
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
        """Decode COCO segmentations at output resolution, optionally mirrored.

        Args:
            reference: Instance target record naming the annotation set and image.
            wh: Original ``(width,height)``.
            hw: Output ``(height,width)``.
            flip: Whether to mirror the masks horizontally.

        Returns:
            Boolean ``[N,H,W]`` masks; an image without annotations yields an empty stack.

        Raises:
            ValueError: If a decoded mask disagrees with the RGB geometry.
        """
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
        crop = self._crop(row["sample_id"], width, height)
        rgb = self._load_rgb(row, width, height, hw, flip, crop)
        targets: dict[str, Any] = {}
        if self.tasks & {"boxes", "masks"}:
            if "instances" not in row["targets"]:
                raise ValueError(f"Detection annotations are unavailable for {row['sample_id']} (depth-only image).")
            targets["instances"] = self._instance_target(row, width, height, hw, flip)
        if "pose" in self.tasks:
            if "pose" not in row["targets"]:
                raise ValueError(f"Pose annotations are unavailable for {row['sample_id']} (depth-only image).")
            targets["pose"] = self._pose_target(row, width, height, hw, flip)
        if "depth" in self.tasks:
            targets["depth"] = self._depth_target(row, width, height, hw, flip, crop)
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
                "crop": crop,
                "scale_xy": (hw[1] / width, hw[0] / height),
            },
        }

    def _load_rgb(
        self,
        row: dict[str, Any],
        width: int,
        height: int,
        hw: tuple[int, int],
        flip: bool,
        crop: tuple[float, float, float, float] | None = None,
    ) -> Any:
        """Load one image as unnormalized RGB in [0,1] at output resolution.

        Matches ``OmniRFDETR._prepare_image`` by converting to a float tensor first
        and resizing with ``tvf.resize(..., antialias=False)``.

        Args:
            row: Index row naming the image path.
            width: Expected original width.
            height: Expected original height.
            hw: Output ``(height,width)``.
            flip: Whether to mirror horizontally.
            crop: Optional fractional ``(y0, x0, h_frac, w_frac)`` crop box.

        Returns:
            Float ``[3,H,W]`` tensor scaled to [0,1].

        Raises:
            ValueError: If the file no longer matches the prepared dimensions.
        """
        with Image.open(dataset_asset_path(self.root, self.collection, row["image"]["path"])) as original:
            if original.size != (width, height):
                raise ValueError("RGB dimensions changed since collection preparation.")
            tensor = tvf.to_tensor(original.convert("RGB"))
        if crop is not None:
            top, left, crop_h, crop_w = _pixel_crop(crop, height, width)
            tensor = tensor[:, top : top + crop_h, left : left + crop_w]
        if tuple(tensor.shape[-2:]) != hw:
            tensor = tvf.resize(tensor, [hw[0], hw[1]], antialias=False)
        if flip:
            tensor = tensor.flip(-1)
        return tensor

    def _instance_target(
        self, row: dict[str, Any], width: int, height: int, hw: tuple[int, int], flip: bool
    ) -> dict[str, Any]:
        """Build the instance target, adding decoded masks when requested.

        Args:
            row: Index row for the sample.
            width: Original width.
            height: Original height.
            hw: Output ``(height,width)``.
            flip: Whether to mirror horizontally.

        Returns:
            Instance fields plus ``masks`` and ``valid_masks`` when masks are among the tasks.
        """
        reference = row["targets"]["instances"]
        target = self._objects(reference, (width, height), hw, flip)
        if "masks" in self.tasks:
            target["masks"] = self._masks(reference, (width, height), hw, flip)
            target["valid_masks"] = torch.tensor(
                [
                    bool(a["segmentation"])
                    for a in self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
                ],
                dtype=torch.bool,
            )
        return target

    def _pose_target(
        self, row: dict[str, Any], width: int, height: int, hw: tuple[int, int], flip: bool
    ) -> dict[str, Any]:
        """Build the pose target with keypoints in output pixels.

        Invisible keypoints have their coordinates zeroed but keep their visibility
        flag in ``valid_keypoints``.

        Args:
            row: Index row for the sample.
            width: Original width.
            height: Original height.
            hw: Output ``(height,width)``.
            flip: Whether to mirror horizontally, which also swaps left/right joints.

        Returns:
            Instance fields extended with ``keypoints`` ``[N,K,3]`` and ``valid_keypoints`` ``[N,K]``.
        """
        reference = row["targets"]["pose"]
        annotations = self.annotations[reference["annotation_set"]].get(reference["image_id"], [])
        pose = self._objects(reference, (width, height), hw, flip)
        joints = len(self.taxonomy["pose_categories"][0]["keypoints"])
        keypoints = torch.tensor([a["keypoints"] for a in annotations], dtype=torch.float32).reshape(-1, joints, 3)
        keypoints[..., 0] *= hw[1] / width
        keypoints[..., 1] *= hw[0] / height
        if flip:
            keypoints = keypoints[:, self.pose_flip]
            keypoints[..., 0] = hw[1] - keypoints[..., 0]
        keypoints[..., :2] = torch.where(keypoints[..., 2:] > 0, keypoints[..., :2], 0)
        pose["keypoints"] = keypoints
        pose["valid_keypoints"] = keypoints[..., 2] > 0
        return pose

    def _depth_target(
        self,
        row: dict[str, Any],
        width: int,
        height: int,
        hw: tuple[int, int],
        flip: bool,
        crop: tuple[float, float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Load stored inverse depth, crop/resize with nearest neighbor and mirror with RGB.

        Args:
            row: Index row naming the depth asset.
            width: Expected original width.
            height: Expected original height.
            hw: Output ``(height,width)``.
            flip: Whether to mirror horizontally.
            crop: Optional fractional ``(y0, x0, h_frac, w_frac)`` crop box.

        Returns:
            Inverse depth and valid mask in output geometry, plus the label kind,
            supervision mode and source valid fraction.

        Raises:
            ValueError: If dtypes or recorded geometry no longer match the collection.
        """
        reference = row["targets"]["depth"]
        path = dataset_asset_path(self.root, self.collection, reference["asset"]["path"])
        with np.load(path, allow_pickle=False) as arrays:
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
        if crop is not None:
            top, left, crop_h, crop_w = _pixel_crop(crop, int(inverse.shape[0]), int(inverse.shape[1]))
            inverse = inverse[top : top + crop_h, left : left + crop_w]
            valid = valid[top : top + crop_h, left : left + crop_w]
        if tuple(inverse.shape) != hw:
            inverse = F.interpolate(inverse[None, None], hw, mode="nearest")[0, 0]
            valid = F.interpolate(valid[None, None].float(), hw, mode="nearest")[0, 0] > 0.5
        valid = valid & torch.isfinite(inverse) & (inverse > 0)
        inverse = torch.where(valid, inverse, 0)
        if flip:
            inverse, valid = inverse.flip(-1), valid.flip(-1)
        return {
            "inverse_depth": inverse,
            "valid_mask": valid,
            "kind": reference["kind"],
            "supervision": reference["supervision"],
            "source_valid_fraction": reference["valid_fraction"],
        }


def _validate_options(
    splits: Sequence[str],
    tasks: Sequence[str],
    horizontal_flip: float,
    image_size: int | tuple[int, int] | None,
) -> tuple[frozenset[str], tuple[int, int] | None, float]:
    """Validate and normalise the dataset options shared by every split.

    Args:
        splits: Partitions to read; ``train`` and ``extra`` may flip, ``val`` may not.
        tasks: Requested tasks, a non-empty subset of boxes, masks, pose and depth.
        horizontal_flip: Probability of mirroring a training image.
        image_size: Square side, ``(height,width)``, or ``None`` for native RGB.

    Returns:
        The selected tasks as a frozenset.
        The output ``(height,width)``, or ``None`` for native RGB.
        The validated flip probability.

    Raises:
        ValueError: If any option is out of range or inconsistent with the splits.
    """
    if not splits or set(splits) - {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test.")
    selected = frozenset(tasks)
    if not selected or selected - {"boxes", "masks", "pose", "depth"}:
        raise ValueError("Choose one or more tasks from boxes, masks, pose, depth.")
    if not math.isfinite(horizontal_flip) or not 0 <= horizontal_flip <= 1:
        raise ValueError("horizontal_flip must be a probability in [0,1].")
    if set(splits) & {"valid", "test"} and horizontal_flip:
        raise ValueError("Validation augmentation is disabled; use horizontal_flip=0.")
    if isinstance(image_size, int):
        image_size = (image_size, image_size)
    if image_size is not None and (
        len(image_size) != 2 or any(not isinstance(n, int) or n <= 0 for n in image_size)
    ):
        raise ValueError("image_size must be a positive integer or (height,width).")
    return selected, image_size, horizontal_flip


def _validate_crop(
    splits: Sequence[str],
    tasks: frozenset[str],
    crop_prob: float,
    crop_scale: tuple[float, float],
    crop_ratio: tuple[float, float],
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """Validate synchronized random resized crop parameters.

    Args:
        splits: Partitions to read; ``valid`` and ``test`` forbid cropping.
        tasks: Selected task set; random crop is restricted to depth-only datasets.
        crop_prob: Probability of applying a random crop.
        crop_scale: ``(min, max)`` area fraction in ``(0, 1]``.
        crop_ratio: ``(min, max)`` aspect ratio bounds, both positive.

    Returns:
        Validated ``(crop_prob, crop_scale, crop_ratio)``.

    Raises:
        ValueError: If any crop option is invalid or disallowed for the split/tasks.
    """
    if not math.isfinite(crop_prob) or not 0 <= crop_prob <= 1:
        raise ValueError("crop_prob must be a probability in [0,1].")
    if set(splits) & {"valid", "test"} and crop_prob:
        raise ValueError("Validation augmentation is disabled; use crop_prob=0.")
    if crop_prob and (tasks - {"depth"}):
        raise ValueError("Random crop is supported for depth-only datasets.")
    if (
        len(crop_scale) != 2
        or not all(math.isfinite(v) for v in crop_scale)
        or not 0 < crop_scale[0] <= crop_scale[1] <= 1
    ):
        raise ValueError("crop_scale must be (min, max) with 0 < min <= max <= 1.")
    if (
        len(crop_ratio) != 2
        or not all(math.isfinite(v) for v in crop_ratio)
        or not 0 < crop_ratio[0] <= crop_ratio[1]
    ):
        raise ValueError("crop_ratio must be (min, max) with 0 < min <= max.")
    return float(crop_prob), (float(crop_scale[0]), float(crop_scale[1])), (float(crop_ratio[0]), float(crop_ratio[1]))


def _sample_crop_box(
    rng: random.Random,
    width: int,
    height: int,
    crop_scale: tuple[float, float],
    crop_ratio: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Sample a fractional ``(y0, x0, h_frac, w_frac)`` crop box in ``[0, 1]``.

    Args:
        rng: Seeded local RNG for this sample and epoch.
        width: Original image width in pixels.
        height: Original image height in pixels.
        crop_scale: ``(min, max)`` target area fraction.
        crop_ratio: ``(min, max)`` target aspect ratio.

    Returns:
        Fractional ``(y0, x0, h_frac, w_frac)`` crop coordinates.
    """
    area = width * height
    log_ratio = (math.log(crop_ratio[0]), math.log(crop_ratio[1]))
    for _ in range(10):
        target_area = area * rng.uniform(crop_scale[0], crop_scale[1])
        aspect = math.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        crop_w = int(round(math.sqrt(target_area * aspect)))
        crop_h = int(round(math.sqrt(target_area / aspect)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = rng.randint(0, height - crop_h)
            left = rng.randint(0, width - crop_w)
            return (top / height, left / width, crop_h / height, crop_w / width)
    in_ratio = width / height
    if in_ratio < crop_ratio[0]:
        crop_w = width
        crop_h = max(1, min(height, int(round(crop_w / crop_ratio[0]))))
    elif in_ratio > crop_ratio[1]:
        crop_h = height
        crop_w = max(1, min(width, int(round(crop_h * crop_ratio[1]))))
    else:
        crop_w, crop_h = width, height
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return (top / height, left / width, crop_h / height, crop_w / width)


def _pixel_crop(crop: tuple[float, float, float, float], height: int, width: int) -> tuple[int, int, int, int]:
    """Map a fractional crop box onto integer pixel bounds for a ``(height, width)`` grid.

    Args:
        crop: Fractional ``(y0, x0, h_frac, w_frac)`` coordinates in ``[0, 1]``.
        height: Target grid height.
        width: Target grid width.

    Returns:
        Integer ``(top, left, crop_h, crop_w)`` slice bounds with at least 1 pixel per side.
    """
    y0, x0, h_frac, w_frac = crop
    top = min(max(int(round(y0 * height)), 0), height - 1)
    left = min(max(int(round(x0 * width)), 0), width - 1)
    crop_h = max(1, min(int(round(h_frac * height)), height - top))
    crop_w = max(1, min(int(round(w_frac * width)), width - left))
    return top, left, crop_h, crop_w


def _load_index(root: Path, collection: dict[str, Any], split: str, checked: dict[str, str]) -> list[dict[str, Any]]:
    """Read the split's JSONL index and check it against the collection counts.

    Args:
        root: Collection data root.
        collection: Parsed ``collection.json``.
        split: Split whose index is loaded.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        One row per sample, in collection order.

    Raises:
        ValueError: If the row count or partition disagrees with the metadata.
    """
    index = verify_record(root, collection["files"][split], checked)
    with index.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != collection["counts"][split] or any(row["partition"] != split for row in rows):
        raise ValueError("Collection index count/partition disagrees with metadata.")
    return rows


def _load_taxonomy(
    root: Path, collection: dict[str, Any], checked: dict[str, str]
) -> tuple[dict[str, Any], dict[int, int]]:
    """Load the taxonomy and its category-id to contiguous-label map.

    Args:
        root: Collection data root.
        collection: Parsed ``collection.json``.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        The taxonomy document.
        Category id to contiguous label map.
    """
    taxonomy_path = verify_record(root, collection["files"]["taxonomy"], checked)
    taxonomy: dict[str, Any] = json.loads(taxonomy_path.read_text())
    if taxonomy is None:
        return {}, {}
    category_map = {int(key): value for key, value in taxonomy["category_id_to_contiguous"].items()}
    return taxonomy, category_map


def _load_annotations(
    root: Path,
    collection: dict[str, Any],
    split: str,
    tasks: frozenset[str],
    checked: dict[str, str],
) -> dict[str, dict[int, list[Any]]]:
    """Load and index the COCO annotation sets needed by the requested tasks.

    Args:
        root: Collection data root.
        collection: Parsed ``collection.json``.
        split: Split whose annotation sets are loaded.
        tasks: Requested tasks; boxes/masks load instances, pose loads pose.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        Annotation set name to image id to annotations.
    """
    annotations: dict[str, dict[int, list[Any]]] = {}
    kinds = set()
    if tasks & {"boxes", "masks"}:
        kinds.add("instances")
    if "pose" in tasks:
        kinds.add("pose")
    for kind in sorted(kinds):
        name = f"coco_{'val' if split == 'valid' else split}_{kind}"
        if name not in collection["annotation_sets"]:
            raise ValueError(f"{split} has no {kind} annotations; it is depth-only.")
        annotation_path = verify_record(root, collection["annotation_sets"][name], checked)
        _, indexed = index_annotations(json.loads(annotation_path.read_text()))
        annotations[name] = indexed
    return annotations


def _data_root(collection_path: Path) -> Path:
    """Return the data root for a layered or legacy collection document.

    Args:
        collection_path: ``collection.json`` to locate.

    Returns:
        ``<root>`` for ``<root>/datasets/depth/<name>/collection.json`` or the
        legacy ``<root>/collections/<name>/collection.json``.

    Raises:
        ValueError: If the document is not in either layout, with a migration hint.
    """
    parent = collection_path.parent
    if parent.parent.name == "depth" and parent.parent.parent.name == "datasets":
        return collection_path.parents[3]
    if parent.parent.name == "collections":
        return collection_path.parents[2]
    raise ValueError(
        f"Expected <root>/datasets/depth/<name>/collection.json (or legacy "
        f"<root>/collections/<name>/collection.json), got {collection_path}."
    )


def _collection_path(collection: str | Path) -> Path:
    """Resolve a collection argument to its ``collection.json``.

    Args:
        collection: Directory holding the collection, or the document itself.

    Returns:
        The resolved ``collection.json`` path.
    """
    path = Path(collection).expanduser().resolve()
    return path / "dataset.json" if path.is_dir() else path


def collection_partitions(collection: str | Path) -> tuple[str, ...]:
    """Partition names a collection records, in reading order.

    Args:
        collection: Directory holding the collection, or the document itself.

    Returns:
        The subset of ``train``, ``val`` and ``extra`` present in the collection.
    """
    files = json.loads(_collection_path(collection).read_text()).get("files", {})
    return tuple(name for name in ("train", "valid", "test") if name in files)


def dataset_asset_path(root: Path, collection: dict[str, Any], relative: str) -> Path:
    """Resolve a split-local asset, restricting symlinks to the enclosing data root."""
    from pathlib import PurePosixPath

    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative or not parts.parts:
        raise ValueError(f"Unsafe dataset asset path: {relative!r}")
    path = root.joinpath(*parts.parts)
    allowed = root
    if collection.get("storage") == "symlink":
        if root.parent.name != "depth" or root.parent.parent.name != "datasets":
            raise ValueError("Symlink datasets must remain under their data root.")
        allowed = root.parents[2]
    if not path.resolve().is_relative_to(allowed.resolve()):
        raise ValueError(f"Dataset asset escapes its permitted root: {relative}")
    if not path.is_file():
        raise ValueError(f"Missing dataset asset: {relative}")
    return path


def verify_dataset_asset(root: Path, collection: dict[str, Any], record: dict[str, Any]) -> Path:
    """Verify a dataset asset receipt, including approved symlink targets."""
    from omni.core.storage import sha256

    path = dataset_asset_path(root, collection, record["path"])
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Dataset asset checksum mismatch: {path}")
    return path


def _pose_flip(taxonomy: dict[str, Any]) -> list[int]:
    """Keypoint permutation that mirrors left/right joint names."""
    names = taxonomy["pose_categories"][0]["keypoints"]
    order = []
    for name in names:
        if name.startswith("left_"):
            counterpart = "right_" + name.removeprefix("left_")
        elif name.startswith("right_"):
            counterpart = "left_" + name.removeprefix("right_")
        else:
            counterpart = name
        order.append(names.index(counterpart))
    return order


def _require_masks() -> None:
    """Fail early when mask loading was requested without pycocotools.

    Raises:
        ValueError: If ``pycocotools`` cannot be imported.
    """
    try:
        import pycocotools.mask  # noqa: F401
    except ImportError as error:
        raise ValueError('Mask loading requires pycocotools: python -m pip install -e ".[train]"') from error
