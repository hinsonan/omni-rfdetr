#!/usr/bin/env python
"""Benchmark Ultralytics YOLO-Worldv2 and YOLOE on the Omni OV-LVIS test split.

The script downloads the requested pretrained weights into ``--weights-dir``,
runs batched inference over ``test.jsonl``, stores compact per-image
detections, and scores them with :func:`omni.zero_shot.eval.lvis.evaluate_lvis_boxes`
so the numbers use the same LVIS federated box AP implementation as
``omni eval detect``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from omni.zero_shot.eval.lvis import evaluate_lvis_boxes  # noqa: E402

CLASS_TEXTS_URL = (
    "https://raw.githubusercontent.com/AILab-CVC/YOLO-World/master/"
    "data/texts/lvis_v1_class_texts.json"
)

MODELS: dict[str, dict[str, str]] = {
    "yoloworldv2-s": {"family": "world", "weight": "yolov8s-worldv2.pt", "label": "YOLO-Worldv2-S"},
    "yoloworldv2-m": {"family": "world", "weight": "yolov8m-worldv2.pt", "label": "YOLO-Worldv2-M"},
    "yoloworldv2-l": {"family": "world", "weight": "yolov8l-worldv2.pt", "label": "YOLO-Worldv2-L"},
    "yoloe-v8s": {"family": "yoloe", "weight": "yoloe-v8s-seg.pt", "label": "YOLOE-v8-S"},
    "yoloe-v8m": {"family": "yoloe", "weight": "yoloe-v8m-seg.pt", "label": "YOLOE-v8-M"},
    "yoloe-v8l": {"family": "yoloe", "weight": "yoloe-v8l-seg.pt", "label": "YOLOE-v8-L"},
    "yoloe-11s": {"family": "yoloe", "weight": "yoloe-11s-seg.pt", "label": "YOLOE-11-S"},
    "yoloe-11m": {"family": "yoloe", "weight": "yoloe-11m-seg.pt", "label": "YOLOE-11-M"},
    "yoloe-11l": {"family": "yoloe", "weight": "yoloe-11l-seg.pt", "label": "YOLOE-11-L"},
}


def parse_args() -> argparse.Namespace:
    """Parse benchmark CLI options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/datasets/detection/lvis-v1-ovd-benchmark")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "checkpoints/yolo")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs/benchmarks/yolo")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--class-texts", type=Path, default=None)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--score-only", action="store_true", help="Reuse saved predictions.npz and only rescore.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions/summary for a model.")
    return parser.parse_args()


def main() -> int:
    """Run inference and LVIS scoring for each requested model."""
    args = parse_args()
    dataset = args.dataset.resolve()
    weights_dir = args.weights_dir.resolve()
    output_root = args.output_root.resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    classes_texts, class_texts_path = load_class_texts(args.class_texts, weights_dir)
    args.class_texts_path = class_texts_path
    if len(classes_texts) != 1203:
        raise ValueError(f"Expected 1203 LVIS class texts, got {len(classes_texts)}.")
    classes = [str(item[0]) for item in classes_texts]
    annotation_path = dataset / "annotations/lvis_v1_test.json"
    with annotation_path.open() as stream:
        annotation_header = json.load(stream)
    category_ids = sorted(int(c["id"]) for c in annotation_header["categories"])
    if category_ids != list(range(1, 1204)):
        raise ValueError("Expected LVIS category IDs 1..1203 in the test annotations.")
    del annotation_header

    rows = read_test_rows(dataset / "test.jsonl", args.limit_samples)
    image_ids = [int(row["source"]["image_id"]) for row in rows]
    image_paths = [str((dataset / row["image"]["path"]).resolve()) for row in rows]
    print(f"Dataset: {dataset} | images: {len(rows)} | classes: {len(classes)}", flush=True)

    # Ultralytics resolves bundled weights, CLIP and MobileCLIP assets relative to cwd.
    os.chdir(weights_dir)
    for key in args.models:
        spec = MODELS[key]
        model_out = output_root / key
        model_out.mkdir(parents=True, exist_ok=True)
        predictions_path = model_out / "predictions.npz"
        summary_path = model_out / "summary.json"
        if summary_path.exists() and not args.overwrite and args.score_only:
            print(f"{spec['label']}: reusing {summary_path}", flush=True)
            continue
        if not args.score_only:
            if predictions_path.exists() and not args.overwrite:
                print(f"{spec['label']}: reusing existing predictions {predictions_path}", flush=True)
            else:
                predict_model(key, spec, classes, image_paths, image_ids, predictions_path, args)
        result = score_predictions(
            key,
            spec,
            predictions_path,
            annotation_path,
            image_ids,
            category_ids,
            args,
        )
        write_json(summary_path, result)
        metrics = result["metrics"]
        print(
            f"{spec['label']}: AP={metrics['AP'] * 100:.2f} AP50={metrics['AP50'] * 100:.2f} "
            f"APr={metrics['APr'] * 100:.2f} APc={metrics['APc'] * 100:.2f} APf={metrics['APf'] * 100:.2f}",
            flush=True,
        )

    write_json(output_root / "benchmark.json", collect_summaries(args.models, output_root))
    return 0


def load_class_texts(path: Path | None, weights_dir: Path) -> tuple[list[list[str]], Path]:
    """Load the official YOLO-World LVIS caption list, downloading it if absent."""
    target = (path or (weights_dir / "lvis_v1_class_texts.json")).resolve()
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CLASS_TEXTS_URL} -> {target}", flush=True)
        urllib.request.urlretrieve(CLASS_TEXTS_URL, target)
    with target.open() as stream:
        data = json.load(stream)
    if not isinstance(data, list) or not all(isinstance(item, list) and item for item in data):
        raise ValueError(f"Unexpected LVIS class text format in {target}.")
    return data, target


def read_test_rows(path: Path, limit: int | None) -> list[dict[str, Any]]:
    """Read the published test index, optionally truncated for smoke runs."""
    rows: list[dict[str, Any]] = []
    with path.open() as stream:
        for line in stream:
            if limit is not None and len(rows) >= limit:
                break
            rows.append(json.loads(line))
    return rows


def build_multilabel_predictor():
    """Build the Ultralytics detection predictor with validation-style multi-label NMS."""
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils import nms

    class MultiLabelDetectionPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            """Apply multi-label NMS and return box-only Results objects."""
            outputs = nms.non_max_suppression(
                preds,
                self.args.conf,
                self.args.iou,
                self.args.classes,
                False,
                multi_label=True,
                max_det=self.args.max_det,
                nc=len(self.model.names),
                end2end=getattr(self.model, "end2end", False),
            )
            return [
                self.construct_result(pred, img, orig_img, img_path)
                for pred, orig_img, img_path in zip(outputs, orig_imgs, self.batch[0], strict=True)
            ]

    return MultiLabelDetectionPredictor


def predict_model(
    key: str,
    spec: Mapping[str, str],
    classes: list[str],
    image_paths: list[str],
    image_ids: list[int],
    predictions_path: Path,
    args: argparse.Namespace,
) -> None:
    """Run batched Ultralytics inference and save compact per-image predictions."""
    from ultralytics import YOLOE, YOLOWorld

    weight_path = args.weights_dir.resolve() / spec["weight"]
    if not weight_path.is_file():
        # Ultralytics downloads known asset names into the current directory.
        weight_path = Path(spec["weight"])
    started = time.perf_counter()
    if spec["family"] == "world":
        model = YOLOWorld(str(weight_path))
        model.set_classes(classes)
    else:
        model = YOLOE(str(weight_path))
        embeddings = model.get_text_pe(classes)
        model.set_classes(classes, embeddings)
    prompt_seconds = time.perf_counter() - started
    resolved_weight = Path(getattr(model, "ckpt_path", weight_path)).resolve()
    weight_sha256 = file_sha256(resolved_weight)
    predictor = build_multilabel_predictor()

    chunks_boxes: list[np.ndarray] = []
    chunks_scores: list[np.ndarray] = []
    chunks_labels: list[np.ndarray] = []
    offsets = [0]
    kept_image_ids: list[int] = []
    started_inference = time.perf_counter()
    total = len(image_paths)
    for start in range(0, total, args.chunk):
        paths = image_paths[start : start + args.chunk]
        ids = image_ids[start : start + args.chunk]
        # Call the base Model.predict so YOLOE does not force agnostic NMS or drop
        # the custom multi-label predictor. Validation-style NMS is class-aware.
        from ultralytics.engine.model import Model as UltralyticsModel

        results = UltralyticsModel.predict(
            model,
            source=paths,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            batch=args.batch,
            device=args.device,
            stream=False,
            verbose=False,
            predictor=predictor,
            agnostic_nms=False,
        )
        if len(results) != len(paths):
            raise RuntimeError(f"Expected {len(paths)} results, got {len(results)}.")
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                boxes_array = np.zeros((0, 4), dtype=np.float32)
                scores_array = np.zeros((0,), dtype=np.float32)
                labels_array = np.zeros((0,), dtype=np.int16)
            else:
                boxes_array = boxes.xyxy.detach().cpu().numpy().astype(np.float32, copy=False)
                scores_array = boxes.conf.detach().cpu().numpy().astype(np.float32, copy=False)
                labels_array = boxes.cls.detach().cpu().numpy().astype(np.int16, copy=False)
            chunks_boxes.append(boxes_array)
            chunks_scores.append(scores_array)
            chunks_labels.append(labels_array)
            offsets.append(offsets[-1] + len(scores_array))
        kept_image_ids.extend(ids)
        done = min(start + len(paths), total)
        elapsed = time.perf_counter() - started_inference
        rate = done / elapsed if elapsed > 0 else 0.0
        print(f"{spec['label']}: {done}/{total} images ({rate:.1f} img/s)", flush=True)

    inference_seconds = time.perf_counter() - started_inference
    boxes = np.concatenate(chunks_boxes, axis=0) if chunks_boxes else np.zeros((0, 4), dtype=np.float32)
    scores = np.concatenate(chunks_scores, axis=0) if chunks_scores else np.zeros((0,), dtype=np.float32)
    labels = np.concatenate(chunks_labels, axis=0) if chunks_labels else np.zeros((0,), dtype=np.int16)
    np.savez(
        predictions_path,
        image_ids=np.asarray(kept_image_ids, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=boxes,
        scores=scores,
        labels=labels,
    )
    run_meta = {
        "model": key,
        "label": spec["label"],
        "weight": spec["weight"],
        "weight_path": str(resolved_weight),
        "weight_sha256": weight_sha256,
        "prompt_seconds": prompt_seconds,
        "inference_seconds": inference_seconds,
        "images_per_second": len(kept_image_ids) / inference_seconds if inference_seconds > 0 else 0.0,
        "num_images": len(kept_image_ids),
        "num_detections": int(len(scores)),
        "config": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "multi_label": True,
            "limit_samples": args.limit_samples,
            "ultralytics": ultralytics_version(),
            "torch": torch_version(),
            "python": platform.python_version(),
            "cuda": cuda_version(),
            "gpu": gpu_name(),
            "class_texts_sha256": file_sha256(args.class_texts_path),
            "class_texts_path": str(args.class_texts_path),
        },
    }
    write_json(predictions_path.with_suffix(".meta.json"), run_meta)


def score_predictions(
    key: str,
    spec: Mapping[str, str],
    predictions_path: Path,
    annotation_path: Path,
    image_ids: list[int],
    category_ids: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Score saved detections with Omni's LVIS federated box evaluator."""
    started = time.perf_counter()
    data = np.load(predictions_path)
    saved_image_ids = data["image_ids"].astype(np.int64).tolist()
    offsets = data["offsets"].astype(np.int64)
    boxes = data["boxes"]
    scores = data["scores"]
    labels = data["labels"]
    if saved_image_ids != image_ids:
        raise ValueError("Saved prediction image IDs do not match the dataset test index.")
    if not np.all((labels >= 0) & (labels < len(category_ids))):
        raise ValueError("Prediction labels are outside the LVIS class range.")

    def iter_results() -> Iterable[dict[str, Any]]:
        for index, image_id in enumerate(saved_image_ids):
            start = int(offsets[index])
            stop = int(offsets[index + 1])
            for box, score, label in zip(boxes[start:stop], scores[start:stop], labels[start:stop], strict=True):
                x0, y0, x1, y1 = (float(v) for v in box)
                width, height = x1 - x0, y1 - y0
                if width <= 0.0 or height <= 0.0:
                    continue
                yield {
                    "image_id": int(image_id),
                    "category_id": int(category_ids[int(label)]),
                    "bbox": [x0, y0, width, height],
                    "score": float(score),
                }

    metrics = evaluate_lvis_boxes(
        annotation_path,
        iter_results(),
        max_dets=args.max_det,
        image_ids=image_ids,
        category_ids=category_ids,
    )
    scoring_seconds = time.perf_counter() - started
    meta_path = predictions_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return {
        "schema": 1,
        "kind": "omni-yolo-lvis-benchmark",
        "model": key,
        "label": spec["label"],
        "weight": spec["weight"],
        "dataset": str(annotation_path.parents[1]),
        "annotation": str(annotation_path),
        "annotation_sha256": file_sha256(annotation_path),
        "metric": "lvis-federated-bbox",
        "max_dets": args.max_det,
        "metrics": metrics,
        "metrics_percent": {name: value * 100.0 for name, value in metrics.items()},
        "num_images": len(image_ids),
        "num_detections": int(len(scores)),
        "scoring_seconds": scoring_seconds,
        "inference": meta,
    }


def collect_summaries(keys: list[str], output_root: Path) -> dict[str, Any]:
    """Collect completed model summaries into one benchmark overview file."""
    models: dict[str, Any] = {}
    for key in keys:
        path = output_root / key / "summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())
            models[key] = {
                "label": summary["label"],
                "metrics": summary["metrics"],
                "metrics_percent": summary["metrics_percent"],
                "num_images": summary["num_images"],
                "num_detections": summary["num_detections"],
                "inference": summary.get("inference", {}),
            }
    return {
        "schema": 1,
        "kind": "omni-yolo-lvis-benchmark-overview",
        "metric": "lvis-federated-bbox",
        "models": models,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write deterministic JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ultralytics_version() -> str:
    """Return the installed Ultralytics version string."""
    import ultralytics

    return str(ultralytics.__version__)


def torch_version() -> str:
    """Return the installed PyTorch version string."""
    import torch

    return str(torch.__version__)


def cuda_version() -> str | None:
    """Return the CUDA runtime version when PyTorch sees CUDA."""
    import torch

    return torch.version.cuda if torch.cuda.is_available() else None


def gpu_name() -> str | None:
    """Return the first visible CUDA device name, if any."""
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


if __name__ == "__main__":
    raise SystemExit(main())
