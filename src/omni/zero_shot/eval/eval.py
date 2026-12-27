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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from omni.core.artifacts import command_state, write_json
from omni.core.paths import resolve_dataset
from omni.core.storage import sha256
from omni.data.detection.readers import read_published_classes, read_published_partition, validate_published_splits
from omni.zero_shot.core.checkpoint import load_zero_shot_head
from omni.zero_shot.eval.common import (
    ZeroShotEvalConfig,
    benchmark_block,
    classes_path,
    configuration_document,
    dataset_name,
    image_record,
    limited_rows,
    row_ground_truth,
    sample_id,
    write_preview,
)
from omni.zero_shot.eval.lvis import LVIS_MAX_DETS, evaluate_lvis_boxes, to_lvis_results

if TYPE_CHECKING:
    from omni.models.prompts import PromptSupport

#: A text bank and a visual prototype bank must share this label order to blend.
BLEND_BANKS = frozenset({"text", "visual"})
DEFAULT_EVAL_TEMPLATE = "a photo of a {class}"
SIGLIP_SOURCE = "google/siglip2-base-patch16-224"


def encode_image_queries(
    model: Any,
    image: Image.Image | str | Path,
    *,
    precision: str = "fp32",
) -> tuple[tuple[int, int], Any, Any, Any]:
    """Run one frozen forward and return image size, boxes, adapted and raw embeddings.

    Args:
        model: Prompt-enabled detector exposing ``prepare_image``, ``prompt_head``
            and ``encode_queries_with_context`` (or ``encode_queries``).
        image: PIL image or local path accepted by ``model.prepare_image``.
        precision: Arithmetic mode (``fp32``, ``fp16`` or ``bf16``); enables CUDA
            autocast for ``fp16``/``bf16`` while returning float32 outputs.

    Returns:
        ``(image_size, boxes, adapted_embeddings, raw_embeddings)`` where
        ``boxes`` is ``[Q,4]`` normalized xyxy, ``adapted_embeddings`` is
        ``[Q,768]`` normalized fp32, and ``raw_embeddings`` is ``[Q,384]``
        normalized fp32.

    Raises:
        ValueError: If the encoder does not return a single-image batch.
    """
    import torch
    from torch.nn import functional as F  # noqa: N812

    pil_image, tensor = model.prepare_image(image)
    use_autocast = tensor.device.type == "cuda" and precision in {"fp16", "bf16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    context_encoder = getattr(model, "encode_queries_with_context", None)
    with torch.autocast(device_type=tensor.device.type, dtype=dtype, enabled=use_autocast):
        if callable(context_encoder):
            boxes, pooled, queries, feature_maps = context_encoder(tensor.unsqueeze(0))
        else:
            boxes, pooled = model.encode_queries(tensor.unsqueeze(0))
            queries = None
            feature_maps = None
        if boxes.shape[0] != 1:
            raise ValueError("detect_open_vocab scores exactly one image per call.")
        adapted = model.prompt_head(pooled, queries=queries) if queries is not None else model.prompt_head(pooled)
        if isinstance(feature_maps, (list, tuple)) and feature_maps:
            raw_pooled = model.prompt_head.pool_regions(feature_maps[-1], list(boxes))
        else:
            raw_pooled = pooled
    boxes = boxes[0].float()
    raw_embeddings = F.normalize(raw_pooled.float(), dim=-1)
    adapted_embeddings = F.normalize(adapted.float(), dim=-1)
    return pil_image.size, boxes, adapted_embeddings, raw_embeddings


def score_banks(
    adapted_embeddings: Any,
    raw_embeddings: Any,
    banks: dict[str, Any],
    *,
    alpha: float,
    calibrate_blend: bool = False,
    prompt_head: Any | None = None,
) -> tuple[Any, tuple[str, ...]]:
    """Return the score matrix and label order for one bank or a text/visual blend.

    Args:
        adapted_embeddings: Normalized query embeddings ``[Q,768]`` in SigLIP space.
        raw_embeddings: Normalized pooled backbone embeddings ``[Q,384]``.
        banks: One bank, or exactly ``text`` and ``visual`` banks.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        calibrate_blend: Whether to align visual score mean/std to text scores
            before blending.
        prompt_head: Optional prompt head used to refine text-bank embeddings with
            query-to-text cross-attention.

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
            prompt_head=prompt_head,
        )
        visual_scores = _bank_scores(
            raw_embeddings if getattr(visual, "space", "siglip2") == "raw" else adapted_embeddings,
            visual,
            prompt_head=prompt_head,
        )
        if calibrate_blend:
            visual_scores = _align_score_distribution(visual_scores, text_scores)
        return alpha * text_scores + (1 - alpha) * visual_scores, tuple(text.labels)
    if len(banks) != 1:
        raise ValueError("Provide one prompt bank, or both 'text' and 'visual' banks to blend.")
    bank = next(iter(banks.values()))
    source = raw_embeddings if getattr(bank, "space", "siglip2") == "raw" else adapted_embeddings
    return _bank_scores(source, bank, prompt_head=prompt_head), tuple(bank.labels)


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
    precision: str = "fp32",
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
    image_size, boxes, adapted_embeddings, raw_embeddings = encode_image_queries(model, image, precision=precision)
    scores, labels = score_banks(
        adapted_embeddings,
        raw_embeddings,
        banks,
        alpha=alpha,
        calibrate_blend=calibrate_blend,
        prompt_head=getattr(model, "prompt_head", None),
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
    precision: str = "fp32",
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
        with torch.no_grad():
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
                precision=precision,
            )
        detections.append(
            {
                "boxes": result["boxes"],
                "scores": result["scores"],
                "labels": result["label_names"],
            }
        )
        ground_truth.append(row_ground_truth(row, torch, keep=keep))
        records.append(image_record(row, result))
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
    if config.resolution is not None and config.resolution < 1:
        raise ValueError("resolution must be a positive integer.")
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
        raise ValueError("Generalized evaluation requires a test split that carries base-class annotations.")
    classes = read_published_classes(config.dataset, document)
    lvis = _lvis_test(config, document, classes)
    if lvis is not None:
        print(f"metrics: LVIS federated box AP (max_dets={LVIS_MAX_DETS})")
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
    document = json.loads(config.dataset.read_text())
    coverage = document.get("annotation_coverage") or {}
    classes = read_published_classes(config.dataset, document)
    lvis = _lvis_test(config, document, classes)
    if lvis is not None:
        config = replace(config, top_k=LVIS_MAX_DETS)
    elif config.mode == "zsd" and not config.generalized and coverage.get("generalized_test"):
        print(
            "warning: this test pool keeps base-class annotations; a novel-only bank scores "
            "those objects as background. Use --generalized for base+novel metrics.",
            file=sys.stderr,
        )
    from omni.core.runtime import resolve_device_precision
    from omni.models.rfdetr import OmniRFDETR

    device, precision = resolve_device_precision(config.device, config.precision, purpose="detection evaluation")
    model = OmniRFDETR(
        config.variant,
        weights=config.base_weights,
        device=device,
        resolution=config.resolution,
        prompts=True,
    )
    checkpoint = load_zero_shot_head(model, config.checkpoint)
    jobs = _jobs(config, model, classes, checkpoint, device)
    protocol = _protocol(config, checkpoint)
    if lvis is not None:
        protocol.update(
            metric="lvis-federated-bbox",
            annotations_sha256=sha256(lvis.annotations),
            limit_samples=config.limit_samples,
        )
    output = config.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    write_json(output / "run.json", _run_document(config, document, checkpoint, device, precision))
    benchmarks, failures = _score_jobs(config, model, jobs, checkpoint, output, precision=precision, lvis=lvis)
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
    for index, (name, block) in enumerate(benchmarks.items()):
        if lvis is not None:
            scores = " ".join(f"{key}={block[key]:.4f}" for key in ("AP", "APr", "APc", "APf") if block[key] >= 0)
            print(f"{config.mode} {name} LVIS Box: {scores or 'no scored categories'}")
        else:
            label = config.mode if index == 0 else f"{config.mode} {name}"
            print(f"{label}: {block['mAP50']:.4f}")
    print(f"Summary: {output / 'summary.json'}")
    return 0 if not failures else 1


@dataclass(frozen=True)
class _LvisTest:
    annotations: Path
    source_category_ids: dict[str, int]


def _lvis_test(config: ZeroShotEvalConfig, document: dict[str, Any], classes: dict[str, Any]) -> _LvisTest | None:
    """Resolve the published official LVIS test annotations and category mapping."""
    coverage = document.get("annotation_coverage") or {}
    if config.mode != "zsd" or coverage.get("scheme") != "lvis-federated":
        return None
    asset = coverage.get("annotation_assets", {}).get("test")
    if not isinstance(asset, str):
        raise ValueError("LVIS evaluation requires the test annotation asset in dataset.json.")
    dataset_root = config.dataset.parent.resolve()
    path = (dataset_root / asset).resolve()
    if not path.is_relative_to(dataset_root) or not path.is_file():
        raise ValueError(f"Missing or unsafe LVIS test annotation asset: {asset}")
    source_ids = classes.get("source_category_ids")
    names = [str(name) for key in _required_classes(config, classes) for name in classes[key]]
    if not isinstance(source_ids, dict) or any(type(source_ids.get(name)) is not int for name in names):
        raise ValueError("LVIS evaluation requires official category IDs for every scored class in classes.json.")
    return _LvisTest(path, {name: source_ids[name] for name in names})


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

    from omni.models.prompts import prepare_text_support
    from omni.zero_shot.core.text import build_text_bank

    prompt_head = getattr(model, "prompt_head", None)
    template, templates = resolve_eval_templates(config.template, checkpoint)
    if config.mode == "zsd":
        novel = tuple(str(name) for name in classes["novel"])
        rows = _partition_rows(config, "test")
        novel_bank = build_text_bank(novel, template, templates=templates, device=device)
        novel_support = prepare_text_support(novel_bank.support(model), prompt_head)
        jobs = [_BenchmarkJob("novel", rows, {"text": novel_support}, novel)]
        if config.generalized:
            base = tuple(str(name) for name in classes["base"])
            combined = tuple(dict.fromkeys((*base, *novel)))
            combined_bank = build_text_bank(combined, template, templates=templates, device=device)
            combined_support = prepare_text_support(combined_bank.support(model), prompt_head)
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
                    {"text": combined_support},
                    combined,
                    base_classes=base,
                    novel_classes=novel,
                    class_bias=bias_vec,
                )
            )
        return jobs
    base = tuple(str(name) for name in classes["base"])
    rows = _partition_rows(config, "valid")
    base_bank = build_text_bank(base, template, templates=templates, device=device)
    base_support = prepare_text_support(base_bank.support(model), prompt_head)
    return [_BenchmarkJob("base", rows, {"text": base_support}, base)]


def _partition_rows(config: ZeroShotEvalConfig, partition: str) -> list[dict[str, Any]]:
    """Read one partition and apply the optional deterministic row cap.

    Args:
        config: Validated evaluation config.
        partition: Partition name without the ``.jsonl`` suffix.

    Returns:
        The first ``limit_samples`` rows, or every row when no cap is set.
    """
    document = json.loads(config.dataset.read_text())
    return limited_rows(read_published_partition(config.dataset, document, partition), config.limit_samples)


def _score_jobs(
    config: ZeroShotEvalConfig,
    model: Any,
    jobs: Sequence[_BenchmarkJob],
    checkpoint: dict[str, Any],
    output: Path,
    *,
    precision: str = "fp32",
    lvis: _LvisTest | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score every job, streaming per-image records and previews.

    Jobs that share the same row list (such as ``novel`` and ``generalized`` in
    ``--mode zsd --generalized``) share one ``encode_image_queries`` forward per
    image. A failing image is recorded in ``failures`` rather than aborting the
    rest of the benchmark, so one unreadable image cannot hide other results. A
    benchmark with no successful image is omitted from the summary.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector accepted by ``encode_image_queries``.
        jobs: Benchmarks to score, in report order.
        checkpoint: Loaded checkpoint metadata supplying calibration scalars.
        output: Fresh run directory receiving ``per_image.jsonl`` and previews.
        precision: Resolved arithmetic precision for ``encode_image_queries``.
        lvis: Official annotations and category IDs for LVIS jobs.

    Returns:
        Per-benchmark metric blocks keyed by benchmark name, and failure records.
    """
    import torch

    logit_scale = float(checkpoint["logit_scale"])
    logit_bias = float(checkpoint["logit_bias"])
    benchmarks: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    previews_left = config.previews
    shared_rows = len(jobs) > 1 and all(job.rows is jobs[0].rows for job in jobs[1:])
    groups: list[Sequence[_BenchmarkJob]] = [jobs] if shared_rows else [[job] for job in jobs]
    with (output / "per_image.jsonl").open("x") as stream:
        for group in groups:
            detections: dict[str, list[dict[str, Any]]] = {job.name: [] for job in group}
            ground_truth: dict[str, list[dict[str, Any]]] = {job.name: [] for job in group}
            image_ids: dict[str, list[int]] = {job.name: [] for job in group}
            for index, row in enumerate(group[0].rows):
                image_path = config.dataset.parent / str(row["image"]["path"])
                try:
                    image_id = int(row["source"]["image_id"]) if lvis is not None else None
                    with torch.no_grad():
                        encoded = encode_image_queries(model, image_path, precision=precision)
                except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                    for job in group:
                        failures.append({"benchmark": job.name, "sample_id": sample_id(row), "error": str(error)})
                    continue
                for job in group:
                    try:
                        det, truth, record = _decode_job_image(
                            row,
                            encoded,
                            job,
                            config,
                            logit_scale=logit_scale,
                            logit_bias=logit_bias,
                            prompt_head=getattr(model, "prompt_head", None),
                        )
                    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                        failures.append({"benchmark": job.name, "sample_id": sample_id(row), "error": str(error)})
                        continue
                    if image_id is not None:
                        image_ids[job.name].append(image_id)
                    detections[job.name].append(det)
                    ground_truth[job.name].append(truth)
                    stream.write(json.dumps({"benchmark": job.name, **record}, sort_keys=True, allow_nan=False) + "\n")
                    if previews_left > 0:
                        write_preview(output / "previews" / f"{job.name}-{index:04d}.jpg", image_path, truth, det)
                        previews_left -= 1
            stream.flush()
            for job in group:
                if detections[job.name] or not job.rows:
                    benchmarks[job.name] = _score_benchmark(
                        job, detections[job.name], ground_truth[job.name], image_ids[job.name], lvis
                    )
    return benchmarks, failures


def _decode_job_image(
    row: dict[str, Any],
    encoded: tuple[tuple[int, int], Any, Any, Any],
    job: _BenchmarkJob,
    config: ZeroShotEvalConfig,
    *,
    logit_scale: float,
    logit_bias: float,
    prompt_head: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Score one encoded image against a single benchmark job's prompt banks.

    Args:
        row: Dataset row carrying ground-truth targets and metadata.
        encoded: ``(image_size, boxes, adapted_embeddings, raw_embeddings)`` from
            ``encode_image_queries``.
        job: Benchmark job defining prompt banks, class filter and optional bias.
        config: Evaluation thresholds and NMS/cap settings.
        logit_scale: Checkpoint log-temperature.
        logit_bias: Checkpoint logit bias.
        prompt_head: Optional prompt head for text cross-attention refinement.

    Returns:
        Detection mapping, ground-truth mapping, and compact per-image record.
    """
    import torch

    image_size, boxes, adapted_embeddings, raw_embeddings = encoded
    with torch.no_grad():
        scores, labels = score_banks(
            adapted_embeddings,
            raw_embeddings,
            job.banks,
            alpha=config.alpha,
            prompt_head=prompt_head,
        )
        result = decode_query_scores(
            boxes,
            image_size,
            scores,
            labels,
            threshold=config.threshold,
            nms_iou=config.nms_iou,
            top_k=config.top_k,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            class_bias=job.class_bias,
        )
    det = {"boxes": result["boxes"], "scores": result["scores"], "labels": result["label_names"]}
    truth = row_ground_truth(row, torch, keep=job.classes)
    return det, truth, image_record(row, result)


def _score_benchmark(
    job: _BenchmarkJob,
    detections: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    image_ids: list[int],
    lvis: _LvisTest | None,
) -> dict[str, Any]:
    """Summarize a benchmark using its dataset's annotation protocol."""
    if lvis is None:
        block = benchmark_block(summarize(detections, ground_truth, job.classes))
        if job.base_classes and job.novel_classes:
            block.update(_generalized_metrics(block["per_class_ap50"], job.base_classes, job.novel_classes))
        return block
    metrics = evaluate_lvis_boxes(
        lvis.annotations,
        _lvis_results(detections, image_ids, job.classes, lvis.source_category_ids),
        image_ids=image_ids,
        category_ids=[lvis.source_category_ids[name] for name in job.classes],
    )
    return {
        **metrics,
        "mAP50": metrics["AP50"],
        "mAP50_95": metrics["AP"],
        "num_images": len(image_ids),
        "num_gt": sum(len(item["labels"]) for item in ground_truth),
        "num_detections": sum(len(item["labels"]) for item in detections),
    }


def _lvis_results(
    detections: list[dict[str, Any]], image_ids: list[int], classes: tuple[str, ...], source_ids: dict[str, int]
) -> Iterator[dict[str, Any]]:
    """Stream detections in image order using official LVIS IDs and pixel xywh boxes."""
    order = {name: index for index, name in enumerate(classes)}
    for image_id, det in zip(image_ids, detections, strict=True):
        prediction = {
            "image_id": image_id,
            "boxes": det["boxes"].tolist(),
            "scores": det["scores"].tolist(),
            "labels": [order[name] for name in det["labels"]],
        }
        yield from to_lvis_results([prediction], class_names=classes, source_category_ids=source_ids)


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
    return {
        **protocol_fields(config, checkpoint),
        "base_bias": config.base_bias,
        "shots": list(config.shots) if config.shots is not None else None,
        "mode": config.mode,
        "generalized": config.generalized,
        "checkpoint_sha256": checkpoint["sha256"],
    }


def protocol_fields(config: ZeroShotEvalConfig, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Return the protocol fields that zero-shot and few-shot runs both record."""
    from omni.zero_shot.core.metrics import DEFAULT_IOU_THRESHOLDS

    template, templates = resolve_eval_templates(config.template, checkpoint)
    return {
        "schema": 1,
        "template": template,
        "templates": list(templates),
        "alpha": config.alpha,
        "threshold": config.threshold,
        "nms_iou": config.nms_iou,
        "top_k": config.top_k,
        "iou_thresholds": list(DEFAULT_IOU_THRESHOLDS),
        "support_aggregate": config.support_aggregate,
        "visual_space": config.visual_space,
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
        Dataset and class digests, the checkpoint record, the launching command,
        configuration and runtime metadata.
    """
    from omni.core.runtime import runtime_metadata

    classes_file = classes_path(config.dataset, document)
    return {
        "schema": 1,
        "kind": "omni-zero-shot-eval-run",
        "command": command_state(),
        "dataset": dataset_name(config.dataset, document),
        "mode": config.mode,
        "dataset_path": str(config.dataset),
        "dataset_sha256": sha256(config.dataset),
        "classes_path": str(classes_file),
        "classes_sha256": sha256(classes_file),
        "checkpoint": checkpoint,
        "configuration": configuration_document(config),
        "annotation_coverage": document.get("annotation_coverage"),
        "evaluation_split": "valid (checkpoint-selection set)" if config.mode == "standard" else "test",
        "runtime": runtime_metadata(device, precision, seed=0, cpu_threads=1),
        "base_fingerprint": checkpoint["base_fingerprint"],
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


def _bank_scores(embeddings: Any, bank: Any, *, prompt_head: Any | None = None) -> Any:
    """Return the cosine score matrix between queries and one bank.

    Args:
        embeddings: Normalized query embeddings ``[Q,768]``.
        bank: Prompt support whose embeddings are ``[C,768]``.
        prompt_head: Optional prompt head whose text cross-attention refines
            query embeddings against text banks.

    Returns:
        The ``[Q,C]`` matrix ``embeddings @ bank.embeddings.T``.

    Raises:
        ValueError: If the bank width differs from the query embedding width.
    """
    vectors = bank.embeddings.to(device=embeddings.device, dtype=embeddings.dtype)
    if vectors.ndim != 2 or vectors.shape[1] != embeddings.shape[-1]:
        raise ValueError("Prompt bank embeddings must match the query embedding width.")
    if (
        prompt_head is not None
        and getattr(bank, "source", None) == SIGLIP_SOURCE
        and getattr(bank, "space", "siglip2") == "siglip2"
    ):
        refine = getattr(prompt_head, "refine", None)
        if callable(refine):
            if getattr(bank, "prepared", False):
                embeddings = refine(embeddings, vectors, prepared=True)
            else:
                embeddings = refine(embeddings, vectors)
    return embeddings @ vectors.T

