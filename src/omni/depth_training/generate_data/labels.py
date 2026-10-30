"""Resumable offline DA3MONO-LARGE distillation targets, never benchmark ground truth.

CPU decoding/normalization and serialization run in bounded thread pools. A single
GPU queue batches equal-sized, uncropped images. Teacher backbone/DPT inference
avoids upstream's batch-global sky quantile: sky is excluded with a validity mask.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni import __version__
from omni.depth_training.generate_data import download

TEACHER = "depth-anything/DA3MONO-LARGE"
MODEL_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
INSTALL_SOURCE = f"git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@{CODE_REVISION}"


@dataclass
class Prepared:
    """One source image, complete field of view, and its teacher-normalized tensor."""

    row: dict[str, Any]
    tensor: Tensor
    original_wh: tuple[int, int]


def _inputs(args: argparse.Namespace, root: Path) -> list[dict[str, Any]]:
    """Read immutable source identities; reject evaluation sources and split leakage."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in args.manifest:
        path = path.expanduser().resolve()
        if not path.is_relative_to(root):
            raise ValueError("Input manifests must be inside --root so their relative asset paths stay meaningful.")
        source = json.loads(path.read_text())
        if (
            source.get("schema") != 1
            or source.get("status") != "complete"
            or source.get("dataset") not in {"coco", "lvis"}
            or source.get("split") != "train"
            or source.get("role") not in {"train", "dev"}
        ):
            raise ValueError(f"Use completed COCO/LVIS train/dev manifests, not evaluation/benchmark data: {path}")
        for sample in source["samples"]:
            if sample.get("status") != "complete":
                raise ValueError(f"Incomplete source sample: {sample['image_key']}")
            images = [a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"}]
            if len(images) != 1:
                raise ValueError("Each source sample must identify exactly one RGB asset.")
            asset = images[0]
            if not download._path(root, asset["path"]).is_file() or not asset.get("sha256"):
                raise ValueError(f"Missing source image/checksum: {asset['path']}")
            key = sample["image_key"]
            if key in seen:
                raise ValueError(f"Duplicate/overlapping source image across manifests: {key}")
            seen.add(key)
            rows.append(
                {
                    "id": sample["id"],
                    "image_key": key,
                    "role": source["role"],
                    "input_manifest": path.relative_to(root).as_posix(),
                    "image": asset,
                }
            )
    rows.sort(key=lambda row: row["image_key"])
    if args.max_images is not None:
        if not 0 < args.max_images <= len(rows):
            raise ValueError(f"--max-images must be in [1,{len(rows)}].")
        rows = rows[: args.max_images]
    if not rows:
        raise ValueError("No source images were selected.")
    return rows


def _prepare(row: dict[str, Any], root: Path, resolution: int) -> Prepared:
    """Match DA3 upper-bound resize/patch rounding, without batch-dependent crops."""
    import cv2

    path = download._path(root, row["image"]["path"])
    if download._hash(path) != row["image"]["sha256"]:
        raise ValueError(f"Source image changed: {path}")
    with Image.open(path) as original:
        rgb = np.asarray(original.convert("RGB"))
        width, height = original.size
    scale = resolution / max(width, height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    if (new_w, new_h) != (width, height):
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    snapped_w, snapped_h = ((new_w + 7) // 14) * 14, ((new_h + 7) // 14) * 14
    if min(snapped_w, snapped_h) < 14:
        raise ValueError(f"Image is too thin for a full-field-of-view teacher grid: {path}")
    if (new_w, new_h) != (snapped_w, snapped_h):
        upscale = snapped_w > new_w or snapped_h > new_h
        rgb = cv2.resize(rgb, (snapped_w, snapped_h), interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA)
    normalized = rgb.astype(np.float32) / 255.0
    normalized -= np.array([0.485, 0.456, 0.406], np.float32)
    normalized /= np.array([0.229, 0.224, 0.225], np.float32)
    return Prepared(row, torch.from_numpy(normalized.transpose(2, 0, 1).copy()), (width, height))


class _Teacher:
    """Load only the pinned Apache-2.0 DA3 inference core, not app/export stacks."""

    def __init__(self, device: torch.device, precision: str) -> None:
        # Explicit fp32 is the accuracy/reference path. Keep TF32 convolution
        # acceleration for mixed-precision throughput, but never silently use it
        # when the caller requested full precision.
        torch.backends.cudnn.allow_tf32 = device.type == "cuda" and precision != "fp32"
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            distribution = importlib.metadata.distribution("depth-anything-3")
            direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
            if direct_url.get("vcs_info", {}).get("commit_id") != CODE_REVISION:
                raise ValueError("The DA3 installation is not the tested pinned source revision.")
            from depth_anything_3.cfg import create_object
            from omegaconf import OmegaConf
        except (ImportError, ValueError) as error:
            raise ValueError(
                'Install minimal dependencies with `python -m pip install -e ".[pseudo]"`, then '
                f'`python -m pip install --no-deps "{INSTALL_SOURCE}"`. {error}'
            ) from error
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        files = {
            name: Path(hf_hub_download(TEACHER, name, revision=MODEL_REVISION))
            for name in ("config.json", "model.safetensors", "README.md")
        }
        if "license: apache-2.0" not in files["README.md"].read_text().lower():
            raise ValueError("Pinned teacher card does not declare Apache-2.0; refusing an unreviewed checkpoint.")
        config = json.loads(files["config.json"].read_text())
        if config.get("model_name") != "da3mono-large" or config["config"]["net"]["alt_start"] != -1:
            raise ValueError("Expected the monocular, non-cross-view DA3MONO-LARGE checkpoint.")
        self.model: Any = create_object(OmegaConf.create(config["config"]))
        weights = load_file(str(files["model.safetensors"]), device="cpu")
        if not weights or any(not key.startswith("model.") for key in weights):
            raise ValueError("Unexpected teacher state-dict namespace.")
        self.model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()}, strict=True)
        del weights
        self.model.eval().requires_grad_(False).to(device)
        self.device, self.precision = device, precision
        self.provenance = {
            "model": TEACHER,
            "model_revision": MODEL_REVISION,
            "code_revision": CODE_REVISION,
            "license": "Apache-2.0",
            "license_source": f"https://huggingface.co/{TEACHER}/blob/{MODEL_REVISION}/README.md",
            "files": {
                name: {"sha256": download._hash(path), "bytes": path.stat().st_size} for name, path in files.items()
            },
            "torch": torch.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        }

    @torch.inference_mode()
    def predict(self, batch: list[Prepared], label_size: int, sky_threshold: float) -> tuple[Tensor, Tensor]:
        """Independent images in B, one view each; raw DPT with sky invalidated.

        Do not call the high-level multi-view API: it crops mixed aspect ratios and
        fills sky using a batch-global quantile, both undesirable for cached labels.
        """
        images = torch.stack([item.tensor for item in batch])
        if self.device.type == "cuda":
            images = images.pin_memory()
        images = images.to(self.device, non_blocking=True)
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        with torch.autocast(self.device.type, dtype=dtype, enabled=self.precision != "fp32"):
            features, _ = self.model.backbone(images[:, None], export_feat_layers=[], ref_view_strategy="first")
        # Official DA3 runs its DPT in float32. Bypass only sky postprocessing, not
        # any learned layers. DPT consumes the first feature tensor in each tuple.
        output = self.model.head(
            [(feature[0].float(),) for feature in features], images.shape[-2], images.shape[-1], patch_start_idx=0
        )
        depth, sky = output["depth"][:, 0].float(), output["sky"][:, 0].float()
        valid = torch.isfinite(depth) & (depth > 1e-6) & torch.isfinite(sky) & (sky < sky_threshold)
        inverse = torch.where(valid, depth.reciprocal(), 0)
        weights = F.interpolate(valid[:, None].float(), (label_size, label_size), mode="bilinear", align_corners=False)
        inverse = F.interpolate(inverse[:, None], (label_size, label_size), mode="bilinear", align_corners=False)
        # Weighted interpolation prevents invalid sky/numerical values from bleeding
        # into valid labels. Keep only fully supported interpolation neighborhoods.
        inverse = inverse / weights.clamp_min(1e-6)
        valid_out = (weights > 0.999) & torch.isfinite(inverse) & (inverse > 0)
        return torch.where(valid_out, inverse, 0)[:, 0].cpu(), valid_out[:, 0].cpu()


def _save(
    item: Prepared,
    inverse: Any,
    valid: Any,
    relative: str,
    source: str,
    dtype: str,
    budget: download.Budget,
    lock: threading.Lock,
) -> dict[str, Any]:
    """Encode in background; serialize the short shared budget/receipt critical section."""
    inverse = inverse.astype(dtype)
    valid = valid & np.isfinite(inverse) & (inverse > 0)
    inverse[~valid] = 0
    if not valid.any():
        raise ValueError(f"Teacher produced no valid non-sky supervision: {item.row['image_key']}")
    payload = io.BytesIO()
    np.savez(
        payload,
        inverse_depth=inverse,
        valid_mask=valid,
        original_wh=np.array(item.original_wh),
        teacher_hw=np.array(item.tensor.shape[-2:]),
    )
    payload.seek(0)
    with lock:
        record = download._extract(payload, payload.getbuffer().nbytes, relative, source, budget)
    return _label_record(item.row, record, inverse, valid, list(item.original_wh), list(item.tensor.shape[-2:]))


def _label_record(
    row: dict[str, Any],
    artifact: dict[str, Any],
    inverse: Any,
    valid: Any,
    original_wh: list[int],
    teacher_hw: list[int],
) -> dict[str, Any]:
    """Derive the index from stored arrays, also recovering completed orphan writes."""
    values = inverse[valid].astype(np.float32)
    if not len(values):
        raise ValueError("Cached pseudo-label has no valid pixels.")
    return {
        **row,
        "status": "complete",
        "original_wh": original_wh,
        "teacher_hw": teacher_hw,
        "label_hw": list(inverse.shape),
        "valid_fraction": float(valid.mean()),
        "statistics": {
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std()),
            "near_constant": bool(float(np.ptp(values)) < 1e-6),
        },
        "assets": [{**row["image"], "role": "rgb"}, {**artifact, "role": "pseudo_inverse_depth"}],
    }


def _device_precision(args: argparse.Namespace) -> tuple[torch.device, str]:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type not in {"cuda", "cpu"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use an available CUDA device or CPU.")
    precision = args.precision
    if precision == "auto":
        if device.type == "cuda":
            with torch.cuda.device(device):
                precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU label generation supports fp32 only.")
    if device.type == "cuda" and precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support BF16; use --precision auto or fp16.")
    return device, precision


def _library_versions() -> dict[str, str | None]:
    """Keep partial resumes from mixing preprocessing/runtime dependency versions."""
    versions: dict[str, str | None] = {}
    for name in ("torch", "numpy", "Pillow", "opencv-python-headless", "omegaconf", "einops", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_labels(args: argparse.Namespace) -> int:
    """Generate bounded, resumable labels without modifying original dataset manifests."""
    if any(n <= 0 for n in (args.batch_size, args.workers, args.write_workers, args.prefetch, args.label_size)):
        raise ValueError("Batch size, worker counts, prefetch and label size must be positive.")
    if args.process_res < 28 or args.process_res % 14:
        raise ValueError("--process-res must be a multiple of 14, at least 28.")
    if not math.isfinite(args.sky_threshold) or args.sky_threshold <= 0:
        raise ValueError("--sky-threshold must be positive and finite.")
    if (
        not math.isfinite(args.max_storage_gb)
        or args.max_storage_gb <= 0
        or not math.isfinite(args.reserve_gb)
        or args.reserve_gb < 0
    ):
        raise ValueError("Storage budget must be positive and reserve nonnegative, both finite.")
    root = args.root.expanduser().resolve()
    rows = _inputs(args, root)
    print(f"Selected {len(rows)} images: {dict(Counter(row['role'] for row in rows))}")
    if args.dry_run:
        per_pixel = 5 if args.storage_dtype == "float32" else 3
        print(f"Teacher: {TEACHER}@{MODEL_REVISION}, Apache-2.0; code {CODE_REVISION}")
        print(
            "Uncompressed label arrays approximately "
            f"{len(rows) * args.label_size**2 * per_pixel / download.GB:.3f} GB "
            "plus ZIP headers/receipts/manifests. Teacher weights use the separate Hugging Face cache (~1.4 GB)."
        )
        print("No teacher download, model load, or output writes. Evaluation datasets are never pseudo-labeled.")
        return 0
    device, precision = _device_precision(args)
    recipe = {
        "teacher": TEACHER,
        "model_revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "generator_sha256": download._hash(Path(__file__)),
        "libraries": _library_versions(),
        "process_res": args.process_res,
        "geometry": "upper-bound longest-side resize, nearest 14 (ties up), no crop; full FoV to square label grid",
        "label_size": args.label_size,
        "storage_dtype": args.storage_dtype,
        "precision": precision,
        "target": "relative inverse depth, larger=nearer, not meters; no min/max normalization",
        "validity": "finite positive depth >1e-6; sky below threshold; bilinear support >0.999",
        "sky_threshold": args.sky_threshold,
        "inputs": [
            {"image_key": row["image_key"], "sha256": row["image"]["sha256"], "role": row["role"]} for row in rows
        ],
    }
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    base = f"derived/depth/da3mono-{key[:16]}"
    path = download._path(root, f"{base}/manifest.json")
    manifest: dict[str, Any] = {
        "schema": 1,
        "kind": "depth-pseudo-labels",
        "dataset": "source-RGB",
        "version": __version__,
        "split": "train",
        "role": "train/dev",
        "status": "incomplete",
        "recipe": recipe,
        "samples": [],
        "sources": [],
        "annotations": [],
        "teacher": {
            "model": TEACHER,
            "model_revision": MODEL_REVISION,
            "code_revision": CODE_REVISION,
            "license": "Apache-2.0",
        },
    }
    source = f"omni-depth-labels:{key}"
    with download._lock(root):
        budget = download.Budget(root, 0, int(args.max_storage_gb * download.GB), int(args.reserve_gb * download.GB))
        lock = threading.Lock()
        previous = json.loads(path.read_text()) if path.exists() else None
        if previous is not None and previous.get("recipe") != recipe:
            raise ValueError("Existing label manifest has a different recipe; refusing to overwrite.")
        if previous and "teacher" in previous:
            manifest["teacher"] = previous["teacher"]
        records: dict[str, dict[str, Any]] = {}
        pending = []
        locations = {}
        for row in rows:
            uid = hashlib.sha256(row["image_key"].encode()).hexdigest()
            locations[row["image_key"]] = f"{base}/labels/{uid}.npz"
            cached = download._cached(download._path(root, locations[row["image_key"]]), source, root)
            if cached:
                if download._hash(download._path(root, row["image"]["path"])) != row["image"]["sha256"]:
                    raise ValueError("Source image changed after pseudo-label generation.")
                with np.load(download._path(root, cached["path"]), allow_pickle=False) as arrays:
                    inverse, valid = arrays["inverse_depth"], arrays["valid_mask"]
                    if (
                        inverse.shape != (args.label_size, args.label_size)
                        or inverse.dtype != np.dtype(args.storage_dtype)
                        or valid.dtype != bool
                        or valid.shape != inverse.shape
                        or not np.isfinite(inverse).all()
                        or (inverse[~valid] != 0).any()
                    ):
                        raise ValueError("Cached pseudo-label has unexpected dimensions/types.")
                    records[row["image_key"]] = _label_record(
                        row, cached, inverse, valid, arrays["original_wh"].tolist(), arrays["teacher_hw"].tolist()
                    )
            else:
                pending.append(row)

        def checkpoint() -> None:
            manifest["samples"] = [
                records.get(row["image_key"], {**row, "status": "pending", "assets": []}) for row in rows
            ]
            with lock:
                download._json_write(path, manifest, budget)

        checkpoint()
        initially_cached = len(records)
        start = time.perf_counter()
        try:
            if pending:
                bytes_per_pixel = 5 if args.storage_dtype == "float32" else 3
                budget.check(len(pending) * (args.label_size**2 * bytes_per_pixel + 4096))
                try:
                    import cv2
                except ImportError as error:
                    raise ValueError(
                        'Install preprocessing dependencies: python -m pip install -e ".[pseudo]"'
                    ) from error

                cv2.setNumThreads(1)
                torch.set_num_threads(1)
                teacher = _Teacher(device, precision)
                manifest["teacher"] = teacher.provenance
                checkpoint()
                buckets: dict[tuple[int, ...], list[Prepared]] = defaultdict(list)
                writes: deque[Future[dict[str, Any]]] = deque()
                completed_since_checkpoint = 0

                def collect() -> None:
                    nonlocal completed_since_checkpoint
                    record = writes.popleft().result()
                    records[record["image_key"]] = record
                    completed_since_checkpoint += 1
                    if completed_since_checkpoint >= 50:
                        checkpoint()
                        elapsed = time.perf_counter() - start
                        rate = (len(records) - initially_cached) / max(elapsed, 1e-9)
                        print(
                            f"{len(records)}/{len(rows)} complete; {rate:.2f} new images/s; {elapsed:.1f}s elapsed",
                            flush=True,
                        )
                        completed_since_checkpoint = 0

                with ThreadPoolExecutor(args.workers) as loaders, ThreadPoolExecutor(args.write_workers) as writers:

                    def infer(batch: list[Prepared]) -> None:
                        prediction = None
                        try:
                            prediction = teacher.predict(batch, args.label_size, args.sky_threshold)
                        except torch.cuda.OutOfMemoryError:
                            if len(batch) == 1:
                                raise ValueError(
                                    "One teacher image does not fit GPU memory; free GPU memory or lower "
                                    "--process-res to another multiple of 14 (for example 392)."
                                ) from None
                            print(f"CUDA OOM at batch {len(batch)}; retrying independent half batches.", flush=True)
                        if prediction is None:
                            # Leave the exception scope before retrying, releasing
                            # traceback-held GPU tensors from the failed forward.
                            torch.cuda.empty_cache()
                            middle = len(batch) // 2
                            infer(batch[:middle])
                            infer(batch[middle:])
                            return
                        inverse, valid = prediction
                        for item, prediction, mask in zip(batch, inverse.numpy(), valid.numpy(), strict=True):
                            writes.append(
                                writers.submit(
                                    _save,
                                    item,
                                    prediction,
                                    mask,
                                    locations[item.row["image_key"]],
                                    source,
                                    args.storage_dtype,
                                    budget,
                                    lock,
                                )
                            )
                            if len(writes) >= args.prefetch:
                                collect()

                    iterator = iter(pending)
                    reads: deque[Future[Prepared]] = deque()
                    for row in iterator:
                        reads.append(loaders.submit(_prepare, row, root, args.process_res))
                        if len(reads) >= args.prefetch:
                            break
                    while reads:
                        item = reads.popleft().result()
                        next_row = next(iterator, None)
                        if next_row is not None:
                            reads.append(loaders.submit(_prepare, next_row, root, args.process_res))
                        shape = tuple(item.tensor.shape)
                        buckets[shape].append(item)
                        if len(buckets[shape]) >= args.batch_size:
                            infer(buckets.pop(shape))
                        elif sum(map(len, buckets.values())) >= args.prefetch:
                            largest = max(buckets, key=lambda shape: len(buckets[shape]))
                            infer(buckets.pop(largest))
                    for batch in buckets.values():
                        infer(batch)
                    while writes:
                        collect()
            manifest["status"] = "complete"
        except BaseException as error:
            manifest["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            elapsed = time.perf_counter() - start
            manifest["last_run"] = {
                "elapsed_seconds": elapsed,
                "reused_images": initially_cached,
                "new_images": len(records) - initially_cached,
                "batch_size": args.batch_size,
                "workers": args.workers,
                "write_workers": args.write_workers,
                "prefetch": args.prefetch,
            }
            checkpoint()
        print(f"Complete: {len(records)} pseudo-labels → {path}")
        print(f"Elapsed {time.perf_counter() - start:.1f}s; source data and held-out benchmarks unchanged.")
    return 0
