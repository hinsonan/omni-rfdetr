"""Open-vocabulary detection evaluation through the frozen prompt adapter.

Scoring is shared by the CLI and notebooks: one frozen forward, one cosine
matrix per class bank, optional text/visual blending, then thresholding and
class-aware NMS. Importing this module does not import torch; the dry-run path
reads dataset JSON only, while model code is imported when scoring starts.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from omni.core.paths import resolve_dataset
from omni.core.storage import sha256
from omni.depth.eval.report import write_json
from omni.zero_shot.core.checkpoint import load_zero_shot_head
from omni.zero_shot.core.index import read_published_classes, read_published_partition, validate_published_splits
from omni.zero_shot.eval.common import benchmark_block, classes_path, dataset_name, sample_id, write_preview
from omni.zero_shot.eval.eval_config import ZeroShotEvalConfig

if TYPE_CHECKING:
    from omni.prompts import PromptSupport

#: A text bank and a visual prototype bank must share this label order to blend.
BLEND_BANKS = frozenset({"text", "visual"})
DEFAULT_EVAL_TEMPLATE = "a photo of a {class}"


def encode_image_queries(
    model: Any,
    image: Image.Image | str | Path,
) -> tuple[tuple[int, int], Any, Any, Any]:
    """Run one frozen forward and return image size, boxes, adapted and raw embeddings.

    Args:
        model: Prompt-enabled detector exposing ``prepare_image``, ``prompt_head``
            and ``encode_queries_with_context`` (or ``encode_queries``).
        image: PIL image or local path accepted by ``model.prepare_image``.

    Returns:
        ``(image_size, boxes, adapted_embeddings, raw_embeddings)`` where
        ``boxes`` is ``[Q,4]`` normalized xyxy, ``adapted_embeddings`` is
        ``[Q,768]`` normalized fp32, and ``raw_embeddings`` is ``[Q,384]``
        normalized fp32.

    Raises:
        ValueError: If the encoder does not return a single-image batch.
    """
    from torch.nn import functional as F  # noqa: N812

    pil_image, tensor = model.prepare_image(image)
    context_encoder = getattr(model, "encode_queries_with_context", None)
    if callable(context_encoder):
        boxes, pooled, queries, _ = context_encoder(tensor.unsqueeze(0))
    else:
        boxes, pooled = model.encode_queries(tensor.unsqueeze(0))
        queries = None
    if boxes.shape[0] != 1:
        raise ValueError("detect_open_vocab scores exactly one image per call.")
    boxes = boxes[0].float()
    raw_embeddings = F.normalize(pooled.float(), dim=-1)
    adapted = model.prompt_head(pooled, queries=queries) if queries is not None else model.prompt_head(pooled)
    adapted_embeddings = F.normalize(adapted.float(), dim=-1)
    return pil_image.size, boxes, adapted_embeddings, raw_embeddings


def score_banks(
    adapted_embeddings: Any,
    raw_embeddings: Any,
    banks: dict[str, Any],
    *,
    alpha: float,
    calibrate_blend: bool = False,
) -> tuple[Any, tuple[str, ...]]:
    """Return the score matrix and label order for one bank or a text/visual blend.

    Args:
        adapted_embeddings: Normalized query embeddings ``[Q,768]`` in SigLIP space.
        raw_embeddings: Normalized pooled backbone embeddings ``[Q,384]``.
        banks: One bank, or exactly ``text`` and ``visual`` banks.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        calibrate_blend: Whether to align visual score mean/std to text scores
            before blending.

    Returns:
        A ``[Q,C]`` score matrix and the class names that index its columns.

    Raises:
        ValueError: If ``alpha`` is out of range or ``banks`` is malformed.
    """
    if not banks:
        raise ValueError("Provide at least one prompt bank.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    if set(banks) == BLEND_BANKS:
        text, visual = banks["text"], banks["visual"]
        if tuple(text.labels) != tuple(visual.labels):
            raise ValueError("Text and visual banks must share the same label order to blend.")
        text_scores = _bank_scores(
            raw_embeddings if getattr(text, "space", "siglip2") == "raw" else adapted_embeddings,
            text,
        )
        visual_scores = _bank_scores(
            raw_embeddings if getattr(visual, "space", "siglip2") == "raw" else adapted_embeddings,
            visual,
        )
        if calibrate_blend:
            visual_scores = _align_score_distribution(visual_scores, text_scores)
        return alpha * text_scores + (1 - alpha) * visual_scores, tuple(text.labels)
    if len(banks) != 1:
        raise ValueError("Provide one prompt bank, or both 'text' and 'visual' banks to blend.")
    bank = next(iter(banks.values()))
    source = raw_embeddings if getattr(bank, "space", "siglip2") == "raw" else adapted_embeddings
    return _bank_scores(source, bank), tuple(bank.labels)


def decode_query_scores(
    boxes: Any,
    image_size: tuple[int, int],
    scores: Any,
    labels: Sequence[str],
    *,
    threshold: float,
    nms_iou: float,
    top_k: int,
    logit_scale: float | None = None,
    logit_bias: float | None = None,
    class_bias: Any | None = None,
) -> dict[str, Any]:
    """Calibrate query/class scores and apply multi-label top-K plus batched NMS.

    Args:
        boxes: Normalized ``[Q,4]`` xyxy query boxes.
        image_size: ``(width, height)`` of the original image in pixels.
        scores: ``[Q,C]`` cosine or blended score matrix.
        labels: Class names indexing the columns of ``scores``.
        threshold: Minimum calibrated probability (or raw cosine score when
            both ``logit_scale`` and ``logit_bias`` are ``None``).
        nms_iou: IoU threshold for class-aware ``batched_nms``.
        top_k: Maximum detections returned.
        logit_scale: Optional log-temperature for sigmoid calibration.
        logit_bias: Optional scalar bias for sigmoid calibration.
        class_bias: Optional ``[C]`` per-class additive offset (e.g. GZSD base bias).

    Returns:
        ``boxes`` ``[N,4]`` in original-image xyxy pixels, ``scores`` ``[N]``,
        integer ``labels`` ``[N]`` and string ``label_names`` ``[N]``.
    """
    import torch
    from torchvision.ops import batched_nms  # type: ignore[import-untyped]

    values = scores.float()
    if logit_scale is not None or logit_bias is not None:
        scale_val = math.exp(logit_scale) if logit_scale is not None else 1.0
        bias_val = logit_bias if logit_bias is not None else 0.0
        logits = scale_val * values + bias_val
        if class_bias is not None:
            logits = logits + class_bias.to(device=logits.device, dtype=logits.dtype)
        values = torch.sigmoid(logits)
    elif class_bias is not None:
        values = values + class_bias.to(device=values.device, dtype=values.dtype)
    width, height = image_size
    scale = boxes.new_tensor([width, height, width, height], dtype=torch.float32)
    absolute = boxes.float() * scale
    valid = torch.isfinite(absolute).all(dim=-1) & (absolute[:, 2:] > absolute[:, :2]).all(dim=-1)
    num_classes = len(labels)
    flat_scores = values.reshape(-1)
    flat_valid = valid.unsqueeze(-1).expand_as(values).reshape(-1)
    keep = (flat_scores > threshold) & torch.isfinite(flat_scores) & flat_valid
    kept_scores = flat_scores[keep]
    kept_indices = torch.nonzero(keep, as_tuple=False).squeeze(1)
    pre_nms_k = max(top_k * 10, 1000)
    if len(kept_scores) > pre_nms_k:
        kept_scores, top_pos = torch.topk(kept_scores, pre_nms_k)
        kept_indices = kept_indices[top_pos]
    if len(kept_scores) and top_k > 0:
        query_idx = kept_indices // num_classes
        class_idx = kept_indices % num_classes
        cand_boxes = absolute[query_idx]
        selected = batched_nms(cand_boxes, kept_scores, class_idx, nms_iou)[:top_k]
        out_boxes = cand_boxes[selected].cpu()
        out_scores = kept_scores[selected].cpu()
        out_labels = class_idx[selected].cpu().to(torch.int64)
        out_names = [str(labels[int(value)]) for value in out_labels.tolist()]
    else:
        out_boxes = absolute.new_zeros((0, 4)).cpu()
        out_scores = values.new_zeros((0,)).cpu()
        out_labels = torch.zeros(0, dtype=torch.int64)
        out_names = []
    return {
        "boxes": out_boxes,
        "scores": out_scores,
        "labels": out_labels,
        "label_names": out_names,
    }


def resolve_eval_templates(
    config_template: str | None,
    checkpoint: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    """Prefer checkpoint prompt template(s) unless explicitly overridden on CLI.

    Args:
        config_template: Explicit ``--template`` override, or ``None``.
        checkpoint: Metadata returned by ``load_zero_shot_head``.

    Returns:
        ``(primary_template, templates_tuple)`` for ``build_text_bank``.
    """
    if config_template is not None:
        return config_template, (config_template,)
    metadata = checkpoint.get("metadata")
    recipe = metadata.get("recipe") if isinstance(metadata, dict) else None
    raw_templates = recipe.get("templates") if isinstance(recipe, dict) else None
    templates: tuple[str, ...] = ()
    if isinstance(raw_templates, (list, tuple)):
        valid = tuple(str(item) for item in raw_templates if isinstance(item, str) and "{class}" in item)
        if valid:
            templates = valid
    text = checkpoint.get("text")
    primary = DEFAULT_EVAL_TEMPLATE
    if isinstance(text, dict):
        saved = text.get("template")
        if isinstance(saved, str) and "{class}" in saved:
            primary = saved
    if not templates:
        templates = (primary,)
    return primary, templates


def detect_open_vocab(
    model: Any,
    image: Image.Image | str | Path,
    banks: dict[str, PromptSupport],
    *,
    alpha: float,
    threshold: float,
    nms_iou: float,
    top_k: int,
    logit_scale: float | None = None,
    logit_bias: float | None = None,
    class_bias: Any | None = None,
    calibrate_blend: bool = False,
) -> dict[str, Any]:
    """Score one image against one bank or a blended text/visual pair.

    A single bank ignores ``alpha``. When both ``"text"`` and ``"visual"`` are
    supplied, their cosine matrices are combined as ``alpha * text +
    (1 - alpha) * visual`` (optionally distribution-aligned), calibrated when
    ``logit_scale`` or ``logit_bias`` is supplied, and decoded with multi-label
    top-K over ``[Q, C]`` plus class-aware ``batched_nms``.

    Args:
        model: Prompt-enabled detector exposing ``prepare_image``,
            ``encode_queries`` (or ``encode_queries_with_context``) and ``prompt_head``.
        image: PIL image or local path accepted by ``model.prepare_image``.
        banks: ``{"text": bank}``, ``{"visual": bank}`` or both.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        threshold: Minimum calibrated probability (or cosine score when uncalibrated).
        nms_iou: IoU threshold for class-aware non-maximum suppression.
        top_k: Maximum number of detections returned.
        logit_scale: Optional log-temperature from the checkpoint.
        logit_bias: Optional scalar bias from the checkpoint.
        class_bias: Optional per-class additive offset.
        calibrate_blend: Whether to align visual scores to text scores before blending.

    Returns:
        ``boxes`` ``[N,4]`` in original-image xyxy pixels, ``scores`` ``[N]``,
        integer ``labels`` ``[N]`` indexing the bank, and ``label_names``
        ``[N]`` as class-name strings.

    Raises:
        ValueError: If ``banks`` is empty or malformed, or the blend is invalid.
    """
    if not banks:
        raise ValueError("Provide at least one prompt bank.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    image_size, boxes, adapted_embeddings, raw_embeddings = encode_image_queries(model, image)
    scores, labels = score_banks(
        adapted_embeddings,
        raw_embeddings,
        banks,
        alpha=alpha,
        calibrate_blend=calibrate_blend,
    )
    return decode_query_scores(
        boxes,
        image_size,
        scores,
        labels,
        threshold=threshold,
        nms_iou=nms_iou,
        top_k=top_k,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
        class_bias=class_bias,
    )


def score_rows(
    model: Any,
    rows: Sequence[dict[str, Any]],
    banks: dict[str, PromptSupport],
    *,
    alpha: float,
    threshold: float,
    nms_iou: float,
    top_k: int,
    root: Path,
    logit_scale: float | None = None,
    logit_bias: float | None = None,
    class_bias: Any | None = None,
    calibrate_blend: bool = False,
    keep: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score a partition and return aligned detections, ground truth and records.

    Args:
        model: Prompt-enabled detector accepted by ``detect_open_vocab``.
        rows: Detection partition rows carrying ``image`` and ``targets``.
        banks: Prompt banks passed through to ``detect_open_vocab``.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        threshold: Minimum score to keep.
        nms_iou: IoU threshold for class-aware NMS.
        top_k: Maximum detections per image.
        root: Data root that owns each row's relative image path.
        logit_scale: Optional checkpoint log-temperature for calibration.
        logit_bias: Optional checkpoint logit bias for calibration.
        class_bias: Optional per-class additive offset.
        calibrate_blend: Whether to align visual and text score distributions.
        keep: Optional class bank; ground truth outside it is ignored so a
            novel-only benchmark is not diluted by base-class annotations.

    Returns:
        A tuple of per-image detection mappings with class-name ``labels``,
        per-image ground-truth mappings with absolute xyxy ``boxes``, and
        compact per-image records holding the sample id and top detections.
    """
    import torch

    detections: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for row in rows:
        image_path = Path(root) / str(row["image"]["path"])
        result = detect_open_vocab(
            model,
            image_path,
            banks,
            alpha=alpha,
            threshold=threshold,
            nms_iou=nms_iou,
            top_k=top_k,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            class_bias=class_bias,
            calibrate_blend=calibrate_blend,
        )
        detections.append(
            {
                "boxes": result["boxes"],
                "scores": result["scores"],
                "labels": result["label_names"],
            }
        )
        ground_truth.append(_ground_truth(row, torch, keep=keep))
        records.append(_image_record(row, result))
    return detections, ground_truth, records


def summarize(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    classes: Sequence[str],
) -> dict[str, Any]:
    """Return COCO-style detection metrics for aligned per-image mappings.

    Args:
        detections: Per-image mappings with ``boxes``, ``scores`` and
            class-name string ``labels``.
        ground_truth: Per-image mappings with absolute xyxy ``boxes`` and
            class-name string ``labels``.
        classes: Class names to report; classes without ground truth stay null.

    Returns:
        ``mAP50``, ``mAP50_95``, ``per_class_ap50``, ``num_images``,
        ``num_gt`` and ``num_detections``.
    """
    from omni.zero_shot.core.metrics import detection_metrics

    return detection_metrics(detections, ground_truth, classes)


def evaluate_detection(config: ZeroShotEvalConfig) -> int:
    """Run one zero-shot, generalized or standard detection evaluation.

    The output directory is fresh. A dry run reads dataset metadata only and
    writes nothing. Few-shot mode delegates lazily to ``omni.zero_shot.eval.fsod`` because that
    evaluator arrives in a later phase.

    Args:
        config: ``omni eval detect`` flags, possibly with unresolved paths.

    Returns:
        ``0`` when every requested benchmark completed, otherwise ``1``.
    """
    try:
        config = _validated_config(config)
        if config.dry_run:
            return _dry_run(config)
        _dry_run(config, preflight=True)
        if config.mode == "fsod":
            from omni.zero_shot.eval.fsod import evaluate_fsod

            return int(evaluate_fsod(config))
        return _evaluate(config)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
        print(f"Zero-shot evaluation error: {error}", file=sys.stderr)
        return 1


def _validated_config(config: ZeroShotEvalConfig) -> ZeroShotEvalConfig:
    """Validate flags and return a copy with absolute, existing input paths.

    Args:
        config: Raw ``omni eval detect`` flags.

    Returns:
        A new frozen config whose root, dataset, checkpoint, base weights and
        output are absolute; the output directory must not exist yet.

    Raises:
        ValueError: If a flag is invalid, an input is missing, or the output
            already exists.
    """
    _validate_flags(config)
    root = config.root.expanduser().resolve()
    dataset = resolve_dataset(root, config.dataset, task="detection")
    output = config.output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh --output directory: {output}")
    checkpoint = _existing_file(config.checkpoint, "zero-shot checkpoint")
    base_weights = _existing_file(config.base_weights, "base weights") if config.base_weights else None
    return replace(
        config,
        root=root,
        dataset=dataset,
        output=output,
        checkpoint=checkpoint,
        base_weights=base_weights,
    )


def _validate_flags(config: ZeroShotEvalConfig) -> None:
    """Reject out-of-range or inconsistent flags before any I/O.

    Args:
        config: Raw flags to check.

    Raises:
        ValueError: If a mode, range or flag combination is invalid.
    """
    if config.mode not in {"zsd", "fsod", "standard"}:
        raise ValueError("mode must be 'zsd', 'fsod' or 'standard'.")
    if not 0 <= config.alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    if not -1 <= config.threshold <= 1:
        raise ValueError("threshold must lie in [-1, 1]: cosine scores are bounded and probabilities in [0, 1].")
    if not 0 <= config.nms_iou <= 1:
        raise ValueError("nms_iou must lie in [0, 1].")
    if config.top_k < 0:
        raise ValueError("top_k must be nonnegative.")
    if config.previews < 0:
        raise ValueError("previews must be nonnegative.")
    if config.limit_samples is not None and config.limit_samples < 1:
        raise ValueError("limit_samples must be positive or omitted.")
    if config.shots is not None and (not config.shots or any(value < 1 for value in config.shots)):
        raise ValueError("shots must be a nonempty sequence of positive counts.")
    if config.support_aggregate not in {"per_image", "per_box"}:
        raise ValueError("support_aggregate must be 'per_image' or 'per_box'.")
    if config.visual_space not in {"siglip2", "raw"}:
        raise ValueError("visual_space must be 'siglip2' or 'raw'.")
    if not math.isfinite(config.base_bias):
        raise ValueError("base_bias must be finite.")
    if config.template is not None and "{class}" not in config.template:
        raise ValueError("template must contain a {class} placeholder.")
    if config.generalized and config.mode != "zsd":
        raise ValueError("generalized reporting is available only with --mode zsd.")


def _existing_file(path: Path, label: str) -> Path:
    """Resolve a required input file, rejecting a missing path.

    Args:
        path: Input file as given on the command line.
        label: Human-readable role used in the error message.

    Returns:
        The absolute path.

    Raises:
        ValueError: If the resolved path is not an existing file.
    """
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Missing {label}: {resolved}")
    return resolved


def _dry_run(config: ZeroShotEvalConfig, *, preflight: bool = False) -> int:
    """Verify dataset metadata and image paths without importing torch.

    Args:
        config: Validated config whose dataset and output are absolute.

    Returns:
        ``0`` once every requested partition and image path is verified.

    Raises:
        ValueError: If a required partition, class list, count or image is
            missing.
    """
    document = json.loads(config.dataset.read_text())
    validated_rows = validate_published_splits(config.dataset, document)
    if config.generalized and not document.get("annotation_coverage", {}).get("generalized_test", False):
        raise ValueError("Generalized evaluation requires a COCO test selection that carries base-class annotations.")
    classes = read_published_classes(config.dataset, document)
    partitions = _partition_names(document)
    required = _required_partitions(config.mode)
    missing = [name for name in required if name not in partitions]
    if missing:
        raise ValueError(f"Dataset has no {', '.join(missing)} partition for --mode {config.mode}.")
    class_names = _required_classes(config, classes)
    counts = document.get("counts") if isinstance(document.get("counts"), dict) else {}
    print(f"dataset={dataset_name(config.dataset, document)} mode={config.mode} protocol={document.get('protocol')}")
    print("partitions: " + ", ".join(f"{name}={counts.get(name, '?')}" for name in partitions))
    print("classes: " + ", ".join(f"{name}={len(classes[name])}" for name in class_names))
    for name in partitions:
        rows = validated_rows[name]
        expected = counts.get(name)
        if expected is not None and int(expected) != len(rows):
            raise ValueError(f"{name}.jsonl has {len(rows)} rows; dataset.json declares {expected}.")
        image_rows = [row for row in rows if isinstance(row.get("image"), dict) and "path" in row["image"]]
        missing_images = [
            str(row["image"]["path"])
            for row in image_rows
            if not (config.dataset.parent / str(row["image"]["path"])).is_file()
        ]
        if missing_images:
            raise ValueError(f"{len(missing_images)} image(s) missing from {name}; first: {missing_images[0]}")
        print(f"{name}: {len(rows)} rows, {len(image_rows)} image paths verified")
    if not preflight:
        print("Dry run complete: dataset paths verified; no model import and no output writes.")
    return 0


def _partition_names(document: dict[str, Any]) -> list[str]:
    """Return the JSONL partitions declared by a dataset document.

    Args:
        document: Parsed ``dataset.json``.

    Returns:
        Sorted partition names, preferring the ``files`` receipts and falling
        back to the ``counts`` keys.
    """
    files = document.get("files")
    if isinstance(files, dict) and files:
        return sorted(name for name in ("train", "valid", "test", "support", "query") if f"{name}.jsonl" in files)
    counts = document.get("counts")
    return sorted(str(name) for name in counts) if isinstance(counts, dict) else []


def _required_partitions(mode: str) -> tuple[str, ...]:
    """Return the partitions one evaluation mode cannot run without.

    Args:
        mode: ``zsd``, ``fsod`` or ``standard``.

    Returns:
        Partition names required by that protocol.
    """
    return {"zsd": ("test",), "fsod": ("test", "support", "query"), "standard": ("valid",)}.get(mode, ())


def _required_classes(config: ZeroShotEvalConfig, classes: dict[str, Any]) -> list[str]:
    """Validate and return the class lists the requested mode scores.

    Args:
        config: Validated evaluation config.
        classes: Parsed ``classes.json``.

    Returns:
        Class-list keys used by the mode, in report order.

    Raises:
        ValueError: If a required class list is missing or empty.
    """
    required = ["novel"] if config.mode in {"zsd", "fsod"} else ["base"]
    if config.mode == "zsd" and config.generalized:
        required.append("base")
    for name in required:
        values = classes.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"classes.json has no nonempty {name!r} list.")
    return required


def _evaluate(config: ZeroShotEvalConfig) -> int:
    """Load the adapter, score every requested job and write run artifacts.

    Args:
        config: Validated config with a fresh output directory.

    Returns:
        ``0`` when every benchmark completed, otherwise ``1``.
    """
    from omni.core.runtime import resolve_device_precision
    from omni.model import OmniRFDETR

    device, precision = resolve_device_precision(config.device, config.precision, purpose="detection evaluation")
    model = OmniRFDETR(config.variant, weights=config.base_weights, device=device, prompts=True)
    checkpoint = load_zero_shot_head(model, config.checkpoint)
    document = json.loads(config.dataset.read_text())
    coverage = document.get("annotation_coverage") or {}
    if config.mode == "zsd" and not config.generalized and coverage.get("generalized_test"):
        print(
            "warning: this test pool keeps base-class annotations; a novel-only bank scores "
            "those objects as background. Use --generalized for base+novel metrics.",
            file=sys.stderr,
        )
    classes = read_published_classes(config.dataset, document)
    jobs = _jobs(config, model, classes, checkpoint, device)
    protocol = _protocol(config, checkpoint)
    output = config.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    write_json(output / "run.json", _run_document(config, document, checkpoint, device, precision))
    benchmarks, failures = _score_jobs(config, model, jobs, checkpoint, output)
    status = "complete" if not failures else ("failed" if not benchmarks else "completed_with_failures")
    summary = {
        "schema": 1,
        "kind": "omni-zero-shot-eval",
        "dataset": dataset_name(config.dataset, document),
        "mode": config.mode,
        "status": status,
        "benchmarks": benchmarks,
        "checkpoint": checkpoint,
        "protocol": protocol,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "failures.json", failures)
    primary = next(iter(benchmarks), None)
    if primary is not None:
        print(f"{config.mode}: {benchmarks[primary]['mAP50']:.4f}")
        for name, block in benchmarks.items():
            if name != primary:
                print(f"{config.mode} {name}: {block['mAP50']:.4f}")
    print(f"Summary: {output / 'summary.json'}")
    return 0 if not failures else 1


@dataclass(frozen=True)
class _BenchmarkJob:
    """One scored partition, its prompt banks and the class names it reports."""

    name: str
    rows: list[dict[str, Any]]
    banks: dict[str, Any]
    classes: tuple[str, ...]
    base_classes: tuple[str, ...] = ()
    novel_classes: tuple[str, ...] = ()
    class_bias: Any | None = None


def _jobs(
    config: ZeroShotEvalConfig,
    model: Any,
    classes: dict[str, Any],
    checkpoint: dict[str, Any],
    device: Any,
) -> list[_BenchmarkJob]:
    """Build the text banks and row lists one evaluation mode scores.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector used to wrap each bank as support.
        classes: Parsed ``classes.json``.
        checkpoint: Metadata returned by ``load_zero_shot_head``.
        device: Device the frozen SigLIP text tower should encode on.

    Returns:
        Jobs in report order: novel, then the generalized block when requested.
    """
    import torch

    from omni.zero_shot.core.text import build_text_bank

    template, templates = resolve_eval_templates(config.template, checkpoint)
    if config.mode == "zsd":
        novel = tuple(str(name) for name in classes["novel"])
        rows = _limited_rows(config, "test")
        novel_bank = build_text_bank(novel, template, templates=templates, device=device)
        jobs = [_BenchmarkJob("novel", rows, {"text": novel_bank.support(model)}, novel)]
        if config.generalized:
            base = tuple(str(name) for name in classes["base"])
            combined = tuple(dict.fromkeys((*base, *novel)))
            combined_bank = build_text_bank(combined, template, templates=templates, device=device)
            base_set = set(base)
            bias_vec = (
                torch.tensor([config.base_bias if name in base_set else 0.0 for name in combined], dtype=torch.float32)
                if config.base_bias != 0.0
                else None
            )
            jobs.append(
                _BenchmarkJob(
                    "generalized",
                    rows,
                    {"text": combined_bank.support(model)},
                    combined,
                    base_classes=base,
                    novel_classes=novel,
                    class_bias=bias_vec,
                )
            )
        return jobs
    base = tuple(str(name) for name in classes["base"])
    rows = _limited_rows(config, "valid")
    base_bank = build_text_bank(base, template, templates=templates, device=device)
    return [_BenchmarkJob("base", rows, {"text": base_bank.support(model)}, base)]


def _limited_rows(config: ZeroShotEvalConfig, partition: str) -> list[dict[str, Any]]:
    """Read one partition and apply the optional deterministic row cap.

    Args:
        config: Validated evaluation config.
        partition: Partition name without the ``.jsonl`` suffix.

    Returns:
        The first ``limit_samples`` rows, or every row when no cap is set.
    """
    document = json.loads(config.dataset.read_text())
    rows = read_published_partition(config.dataset, document, partition)
    return rows[: config.limit_samples] if config.limit_samples is not None else rows


def _score_jobs(
    config: ZeroShotEvalConfig,
    model: Any,
    jobs: Sequence[_BenchmarkJob],
    checkpoint: dict[str, Any],
    output: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score every job, streaming per-image records and previews.

    A failing image is recorded in ``failures`` rather than aborting the rest
    of the benchmark, so one unreadable image cannot hide other results. A
    benchmark with no successful image is omitted from the summary.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector accepted by ``score_rows``.
        jobs: Benchmarks to score, in report order.
        checkpoint: Loaded checkpoint metadata supplying calibration scalars.
        output: Fresh run directory receiving ``per_image.jsonl`` and previews.

    Returns:
        Per-benchmark metric blocks keyed by benchmark name, and failure records.
    """
    raw_scale = checkpoint.get("logit_scale")
    raw_bias = checkpoint.get("logit_bias")
    logit_scale = float(raw_scale) if raw_scale is not None else None
    logit_bias = float(raw_bias) if raw_bias is not None else None
    benchmarks: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    previews = config.previews
    with (output / "per_image.jsonl").open("x") as stream:
        for job in jobs:
            detections: list[dict[str, Any]] = []
            ground_truth: list[dict[str, Any]] = []
            for index, row in enumerate(job.rows):
                try:
                    row_detections, row_truth, row_records = score_rows(
                        model,
                        [row],
                        job.banks,
                        alpha=config.alpha,
                        threshold=config.threshold,
                        nms_iou=config.nms_iou,
                        top_k=config.top_k,
                        root=config.dataset.parent,
                        logit_scale=logit_scale,
                        logit_bias=logit_bias,
                        class_bias=job.class_bias,
                        keep=job.classes,
                    )
                except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                    failures.append(
                        {
                            "benchmark": job.name,
                            "sample_id": sample_id(row),
                            "error": str(error),
                        }
                    )
                    continue
                detections.extend(row_detections)
                ground_truth.extend(row_truth)
                for record in row_records:
                    stream.write(json.dumps({"benchmark": job.name, **record}, sort_keys=True, allow_nan=False) + "\n")
                if previews > 0:
                    image_path = config.dataset.parent / str(row["image"]["path"])
                    write_preview(
                        output / "previews" / f"{job.name}-{index:04d}.jpg",
                        image_path,
                        row_truth[0],
                        row_detections[0],
                    )
                    previews -= 1
            stream.flush()
            if job.rows and not detections:
                continue
            block = benchmark_block(summarize(detections, ground_truth, job.classes))
            if job.base_classes and job.novel_classes:
                block.update(_generalized_metrics(block["per_class_ap50"], job.base_classes, job.novel_classes))
            benchmarks[job.name] = block
    return benchmarks, failures


def _generalized_metrics(
    per_class_ap50: dict[str, float | None],
    base_classes: Sequence[str],
    novel_classes: Sequence[str],
) -> dict[str, float]:
    """Compute base, novel and harmonic-mean mAP50 for generalized ZSD.

    Args:
        per_class_ap50: Per-class AP50 mapping from ``detection_metrics``.
        base_classes: Base class names.
        novel_classes: Novel class names.

    Returns:
        Mapping with ``base_mAP50``, ``novel_mAP50`` and ``harmonic_mean_mAP50``.
    """
    base_ap = _subset_macro_mean(per_class_ap50, base_classes)
    novel_ap = _subset_macro_mean(per_class_ap50, novel_classes)
    denom = base_ap + novel_ap
    harmonic = float(2.0 * base_ap * novel_ap / denom) if denom > 0.0 else 0.0
    return {
        "base_mAP50": base_ap,
        "novel_mAP50": novel_ap,
        "harmonic_mean_mAP50": harmonic,
    }


def _subset_macro_mean(per_class_ap50: dict[str, float | None], names: Sequence[str]) -> float:
    """Average non-null AP50 values for one class subset.

    Args:
        per_class_ap50: Per-class AP50 mapping from ``detection_metrics``.
        names: Class names belonging to the subset.

    Returns:
        Macro mean AP50 over scored classes in ``names``, or ``0.0`` if none.
    """
    values = [float(ap) for name in names if (ap := per_class_ap50.get(name)) is not None]
    return float(sum(values) / len(values)) if values else 0.0


def _protocol(config: ZeroShotEvalConfig, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Build the protocol document shared by ``protocol.json`` and the summary.

    Args:
        config: Validated evaluation config.
        checkpoint: Metadata returned by ``load_zero_shot_head``.

    Returns:
        Template, blending, threshold, NMS, IoU, shot, mode and digest fields.
    """
    from omni.zero_shot.core.metrics import DEFAULT_IOU_THRESHOLDS

    template, templates = resolve_eval_templates(config.template, checkpoint)
    return {
        "schema": 1,
        "template": template,
        "templates": list(templates),
        "alpha": config.alpha,
        "base_bias": config.base_bias,
        "threshold": config.threshold,
        "nms_iou": config.nms_iou,
        "top_k": config.top_k,
        "iou_thresholds": list(DEFAULT_IOU_THRESHOLDS),
        "shots": list(config.shots) if config.shots is not None else None,
        "mode": config.mode,
        "generalized": config.generalized,
        "support_aggregate": config.support_aggregate,
        "visual_space": config.visual_space,
        "checkpoint_sha256": checkpoint["sha256"],
    }


def _run_document(
    config: ZeroShotEvalConfig,
    document: dict[str, Any],
    checkpoint: dict[str, Any],
    device: Any,
    precision: str,
) -> dict[str, Any]:
    """Build the provenance document written to ``run.json``.

    Args:
        config: Validated evaluation config.
        document: Parsed ``dataset.json``.
        checkpoint: Metadata returned by ``load_zero_shot_head``.
        device: Resolved evaluation device.
        precision: Resolved precision name.

    Returns:
        Dataset and class digests, the checkpoint record, configuration and
        runtime metadata.
    """
    from omni.core.runtime import runtime_metadata

    classes_file = classes_path(config.dataset, document)
    return {
        "schema": 1,
        "kind": "omni-zero-shot-eval-run",
        "dataset": dataset_name(config.dataset, document),
        "mode": config.mode,
        "dataset_path": str(config.dataset),
        "dataset_sha256": sha256(config.dataset),
        "classes_path": str(classes_file),
        "classes_sha256": sha256(classes_file),
        "checkpoint": checkpoint,
        "configuration": _configuration(config),
        "annotation_coverage": document.get("annotation_coverage"),
        "evaluation_split": "valid (checkpoint-selection set)" if config.mode == "standard" else "test",
        "runtime": runtime_metadata(device, precision, seed=0, cpu_threads=1),
        "base_fingerprint": checkpoint["base_fingerprint"],
    }


def _configuration(config: ZeroShotEvalConfig) -> dict[str, Any]:
    """Return a JSON-safe copy of every config field.

    Args:
        config: Validated evaluation config.

    Returns:
        Field values with ``Path`` objects converted to strings.
    """
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }


def _align_score_distribution(visual_scores: Any, text_scores: Any) -> Any:
    """Align visual score mean and standard deviation to the text score distribution.

    Args:
        visual_scores: ``[Q,C]`` visual similarity matrix.
        text_scores: ``[Q,C]`` text similarity matrix.

    Returns:
        Standardized visual scores matched to ``text_scores`` scale.
    """
    if visual_scores.numel() <= 1 or text_scores.numel() <= 1:
        return visual_scores
    v_std = visual_scores.std(unbiased=False)
    t_std = text_scores.std(unbiased=False)
    if float(v_std) < 1e-6 or float(t_std) < 1e-6:
        return visual_scores - visual_scores.mean() + text_scores.mean()
    return (visual_scores - visual_scores.mean()) / v_std * t_std + text_scores.mean()


def _bank_scores(embeddings: Any, bank: Any) -> Any:
    """Return the cosine score matrix between queries and one bank.

    Args:
        embeddings: Normalized query embeddings ``[Q,768]``.
        bank: Prompt support whose embeddings are ``[C,768]``.

    Returns:
        The ``[Q,C]`` matrix ``embeddings @ bank.embeddings.T``.

    Raises:
        ValueError: If the bank width differs from the query embedding width.
    """
    vectors = bank.embeddings.to(device=embeddings.device, dtype=embeddings.dtype)
    if vectors.ndim != 2 or vectors.shape[1] != embeddings.shape[-1]:
        raise ValueError("Prompt bank embeddings must match the query embedding width.")
    return embeddings @ vectors.T


def _ground_truth(
    row: dict[str, Any],
    torch_module: Any,
    *,
    keep: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert one row's native xywh boxes to absolute xyxy ground truth.

    Crowd regions are skipped because detections never target them, matching the
    training and support handling.

    Args:
        row: Detection partition row.
        torch_module: Imported torch module used to build the box tensor.
        keep: Optional class bank; annotations outside it are omitted.

    Returns:
        A mapping with ``[M,4]`` absolute xyxy ``boxes`` and class-name
        ``labels`` in annotation order.
    """
    allowed = set(keep) if keep is not None else None
    boxes: list[list[float]] = []
    labels: list[str] = []
    for target in row["targets"]["detection"]["boxes"]:
        name = str(target["class"])
        if target.get("iscrowd") or (allowed is not None and name not in allowed):
            continue
        x, y, width, height = (float(value) for value in target["bbox"])
        boxes.append([x, y, x + width, y + height])
        labels.append(name)
    tensor = torch_module.tensor(boxes, dtype=torch_module.float32).reshape(-1, 4)
    return {"boxes": tensor, "labels": labels}


def _image_record(row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Build the compact per-image record streamed to ``per_image.jsonl``.

    Args:
        row: Detection partition row.
        result: Output of ``detect_open_vocab``.

    Returns:
        The sample id, detection count and score-ordered top detections.
    """
    boxes = result["boxes"].tolist()
    scores = result["scores"].tolist()
    detections = [
        {"class": str(name), "score": float(score), "box": [float(value) for value in box]}
        for name, score, box in zip(result["label_names"], scores, boxes, strict=True)
    ]
    return {
        "sample_id": sample_id(row),
        "num_detections": len(detections),
        "detections": detections,
    }
