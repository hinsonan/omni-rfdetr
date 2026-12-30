"""Collect sanitized training, dataset and evaluation evidence for model bundles."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omni.core.storage import sha256, utc_now
from omni.data.sources import source_reference

#: Absolute path tokens that should not leak into a public model card or manifest.
_ABSOLUTE_TOKEN = re.compile(r"(?<![\w:])/(?:[^\s'\"<>]+)")


def collect_provenance(
    *,
    depth_checkpoint: str | Path | None = None,
    prompt_checkpoint: str | Path | None = None,
    depth_run: str | Path | None = None,
    prompt_run: str | Path | None = None,
    depth_evals: Sequence[str | Path] = (),
    prompt_evals: Sequence[str | Path] = (),
    dataset_links: Mapping[str, str] | None = None,
    dataset_paths: Mapping[str, str | Path] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Collect JSON-safe cards evidence and the snapshot files to publish.

    Args:
        depth_checkpoint: Optional depth-head checkpoint whose metadata is read.
        prompt_checkpoint: Optional prompt-head checkpoint whose metadata is read.
        depth_run: Optional depth run directory or ``run.json`` override.
        prompt_run: Optional prompt run directory or ``run.json`` override.
        depth_evals: Depth evaluation directories or ``summary.json`` paths.
        prompt_evals: Prompt evaluation directories or ``summary.json`` paths.
        dataset_links: Optional label-to-URL links supplied by the caller.
        dataset_paths: Optional label-to-dataset path overrides.

    Returns:
        ``(index, files)`` where ``index`` is stored in the bundle manifest and
        ``files`` maps bundle-relative paths to UTF-8 bytes.
    """
    links = {str(key).lower(): str(value) for key, value in (dataset_links or {}).items()}
    overrides = {str(key).lower(): Path(value) for key, value in (dataset_paths or {}).items()}
    files: dict[str, bytes] = {}
    training: dict[str, Any] = {"depth": None, "prompt": None}
    datasets: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []

    if depth_checkpoint is not None:
        raw_snapshot = _checkpoint_snapshot(Path(depth_checkpoint), depth_run)
        dataset = _depth_dataset(raw_snapshot, links, overrides, files)
        if dataset is not None:
            datasets.append(dataset)
        snapshot = sanitize_public(raw_snapshot)
        training["depth"] = snapshot
        _add_json(files, "provenance/training/depth.json", snapshot)
    if prompt_checkpoint is not None:
        raw_snapshot = _checkpoint_snapshot(Path(prompt_checkpoint), prompt_run)
        dataset = _prompt_dataset(raw_snapshot, links, overrides, files)
        if dataset is not None:
            datasets.append(dataset)
        snapshot = sanitize_public(raw_snapshot)
        training["prompt"] = snapshot
        _add_json(files, "provenance/training/prompt.json", snapshot)

    for path in depth_evals:
        record = _evaluation_record(Path(path), "depth", files)
        if record is not None:
            evaluations.append(record)
    for path in prompt_evals:
        record = _evaluation_record(Path(path), "prompt", files)
        if record is not None:
            evaluations.append(record)

    index = {
        "collected_utc": utc_now(),
        "training": training,
        "datasets": datasets,
        "evaluations": evaluations,
        "snapshot_files": sorted(files),
    }
    return index, files


def sanitize_public(value: Any) -> Any:
    """Remove absolute local paths from a JSON-compatible value.

    Args:
        value: Nested mapping, sequence or scalar from run or checkpoint metadata.

    Returns:
        The same shape with absolute path strings reduced to their final name.
    """
    if isinstance(value, Mapping):
        return {str(key): sanitize_public(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_public(item) for item in value]
    if isinstance(value, Path):
        return value.name
    if isinstance(value, str):
        return _sanitize_string(value)
    return value


def _sanitize_string(value: str) -> str:
    """Replace absolute-looking path tokens inside one string."""
    if value.startswith(("http://", "https://", "git+https://")):
        return value

    def _replace(match: re.Match[str]) -> str:
        """Replace one matched absolute path token with its final name."""
        token = match.group(0).rstrip(".,);:")
        suffix = match.group(0)[len(token) :]
        return Path(token).name + suffix

    if value.startswith("/") and not any(character.isspace() for character in value):
        return str(Path(value).name)
    return _ABSOLUTE_TOKEN.sub(_replace, value)


def _checkpoint_snapshot(path: Path, run_override: str | Path | None) -> dict[str, Any]:
    """Build a compact public snapshot of one checkpoint and its run metadata."""
    from omni.models.loader import read_checkpoint

    resolved = path.expanduser().resolve()
    checkpoint = read_checkpoint(resolved)
    snapshot: dict[str, Any] = {
        "checkpoint": resolved.name,
        "sha256": sha256(resolved),
        "schema": checkpoint.get("schema"),
        "kind": checkpoint.get("kind"),
        "variant": checkpoint.get("variant"),
        "training_status": checkpoint.get("training_status"),
        "base_fingerprint": checkpoint.get("base_fingerprint"),
        "metadata": checkpoint.get("metadata", {}),
    }
    for key in ("target", "head_architecture", "resolution", "logit_scale", "logit_bias", "text"):
        if key in checkpoint:
            snapshot[key] = checkpoint[key]
    run_path, recipe_path = _find_run_files(resolved, run_override)
    if run_path is not None:
        run = _read_json(run_path)
        snapshot["run"] = run
        snapshot["run_file"] = run_path.name
    if recipe_path is not None:
        snapshot["recipe"] = _read_json(recipe_path)
    return snapshot


def _find_run_files(path: Path, override: str | Path | None) -> tuple[Path | None, Path | None]:
    """Locate a run.json and recipe.json for a checkpoint."""
    if override is not None:
        candidate = Path(override).expanduser().resolve()
        if candidate.is_dir():
            run = candidate / "run.json"
            recipe = candidate / "recipe.json"
        else:
            run = candidate
            recipe = candidate.with_name("recipe.json")
        return (run if run.is_file() else None, recipe if recipe.is_file() else None)
    for directory in (path.parent, *path.parents[1:6]):
        run = directory / "run.json"
        if run.is_file():
            recipe = directory / "recipe.json"
            return run, recipe if recipe.is_file() else None
    return None, None


def _read_json(path: Path) -> Any:
    """Read JSON from a snapshot or return an empty mapping on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _add_json(files: dict[str, bytes], relative: str, payload: Any) -> None:
    """Serialize one snapshot JSON file into the pending file map."""
    files[relative] = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _add_text(files: dict[str, bytes], relative: str, path: Path) -> bool:
    """Copy a small text snapshot file into the pending file map."""
    if not path.is_file() or path.stat().st_size > 2_000_000:
        return False
    files[relative] = path.read_bytes()
    return True


def _safe_name(value: str) -> str:
    """Return a filesystem-safe directory or file stem for one label."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-._")
    return cleaned or "dataset"


def _links_for(
    label: str,
    names: Sequence[str],
    links: Mapping[str, str],
    sources: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Resolve explicit and source-catalog links for one dataset."""
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    source_names = [str(source.get("name")) for source in sources if source.get("name")]
    for key in (label, *names, *source_names):
        url = links.get(key.lower())
        if url and url not in seen:
            entries.append({"label": key, "url": url, "kind": "dataset"})
            seen.add(url)
    for source in sources:
        terms = source.get("terms")
        if isinstance(terms, str) and terms and terms not in seen:
            entries.append({"label": f"{source['name']} terms", "url": terms, "kind": "terms"})
            seen.add(terms)
    return entries


def _dataset_summary(document: Mapping[str, Any], classes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract the small, public traceability fields from dataset.json."""
    summary: dict[str, Any] = {
        key: sanitize_public(document.get(key))
        for key in (
            "name",
            "kind",
            "schema",
            "task",
            "protocol",
            "storage",
            "seed",
            "shots",
            "counts",
            "splits",
            "sources",
            "split_recipe",
            "annotation_coverage",
            "conventions",
            "teacher",
            "depth_recipe",
            "evaluation",
        )
        if key in document
    }
    if isinstance(classes, Mapping):
        base = classes.get("base")
        novel = classes.get("novel")
        summary["classes"] = {
            "base": len(base) if isinstance(base, list) else None,
            "novel": len(novel) if isinstance(novel, list) else None,
            "base_preview": [str(item) for item in base[:20]] if isinstance(base, list) else [],
            "novel_preview": [str(item) for item in novel[:20]] if isinstance(novel, list) else [],
        }
    return summary


def _source_records(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect source catalog references named by a dataset document."""
    records: list[dict[str, Any]] = []
    sources = document.get("sources")
    if not isinstance(sources, Mapping):
        return records
    names = sorted(
        {
            str(item.get("dataset"))
            for item in sources.values()
            if isinstance(item, Mapping) and item.get("dataset")
        }
    )
    for name in names:
        reference = source_reference(name)
        records.append(sanitize_public(reference))
    return records


def _prompt_dataset(
    snapshot: dict[str, Any],
    links: Mapping[str, str],
    overrides: Mapping[str, Path],
    files: dict[str, bytes],
) -> dict[str, Any] | None:
    """Build the prompt-training dataset record and snapshots."""
    metadata = snapshot.get("metadata") or {}
    provenance = metadata.get("provenance") if isinstance(metadata, Mapping) else None
    if not isinstance(provenance, Mapping):
        return None
    dataset_meta = provenance.get("dataset") or {}
    name = str(dataset_meta.get("name") or "prompt-dataset")
    dataset_file = _resolve_override(overrides, ("prompt", "prompt_training", name), dataset_meta.get("path"))
    dataset_dir = dataset_file.parent if dataset_file is not None and dataset_file.is_file() else None
    document = _read_json(dataset_file) if dataset_file is not None and dataset_file.is_file() else {}
    classes: dict[str, Any] | None = None
    classes_path = None
    if dataset_dir is not None:
        classes_path = dataset_dir / str(document.get("class_split", "classes.json"))
        if classes_path.is_file():
            loaded = _read_json(classes_path)
            classes = loaded if isinstance(loaded, dict) else None
    summary = _dataset_summary(document, classes)
    summary.setdefault("name", name)
    if dataset_meta.get("protocol"):
        summary.setdefault("protocol", sanitize_public(dataset_meta["protocol"]))
    if "counts" not in summary and "base_images" in dataset_meta:
        summary["counts"] = {"base": sanitize_public(dataset_meta.get("base_images"))}
    sources = _source_records(document)
    dataset_key = _safe_name(name)
    base_rel = f"provenance/datasets/prompt/{dataset_key}"
    _add_json(files, f"{base_rel}/summary.json", summary)
    linked_files = [f"{base_rel}/summary.json"]
    if dataset_dir is not None:
        if _add_text(files, f"{base_rel}/DATACARD.md", dataset_dir / "DATACARD.md"):
            linked_files.append(f"{base_rel}/DATACARD.md")
        if classes is not None and _add_text(files, f"{base_rel}/classes.json", dataset_dir / "classes.json"):
            linked_files.append(f"{base_rel}/classes.json")
    record = {
        "role": "prompt_training",
        "name": name,
        "protocol": document.get("protocol") or dataset_meta.get("protocol"),
        "sha256": dataset_meta.get("sha256"),
        "class_split": sanitize_public(provenance.get("class_split")),
        "text_bank": sanitize_public(provenance.get("text_bank")),
        "summary": summary,
        "sources": sources,
        "links": _links_for("prompt", (name, "prompt_training"), links, sources),
        "snapshot_files": linked_files,
    }
    return record


def _resolve_override(overrides: Mapping[str, Path], keys: Sequence[str], raw_path: Any) -> Path | None:
    """Resolve a dataset metadata path from overrides or a recorded path."""
    lowered = {key.lower(): value for key, value in overrides.items()}
    for key in keys:
        candidate = lowered.get(key.lower())
        if candidate is not None:
            return candidate.expanduser().resolve()
    if isinstance(raw_path, str) and raw_path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute() and candidate.exists():
            return candidate.resolve()
        if candidate.exists():
            return candidate.resolve()
    return None


def _depth_dataset(
    snapshot: dict[str, Any],
    links: Mapping[str, str],
    overrides: Mapping[str, Path],
    files: dict[str, bytes],
) -> dict[str, Any] | None:
    """Build the depth-training dataset record and snapshots."""
    metadata = snapshot.get("metadata") or {}
    provenance = metadata.get("provenance") if isinstance(metadata, Mapping) else None
    if not isinstance(provenance, Mapping):
        return None
    collection = provenance.get("collection")
    collection_path = None
    if isinstance(collection, Mapping):
        collection_path = _resolve_override(overrides, ("depth", "depth_training"), collection.get("path"))
    else:
        collection_path = _resolve_override(overrides, ("depth", "depth_training"), None)
    if collection_path is not None and collection_path.is_file():
        document = _read_json(collection_path)
        if not isinstance(document, dict):
            document = {}
        dataset_dir = collection_path.parent
        name = str(document.get("name") or dataset_dir.name)
        summary = _dataset_summary(document, None)
        summary.setdefault("name", name)
        sources = _source_records(document)
        dataset_key = _safe_name(name)
        base_rel = f"provenance/datasets/depth/{dataset_key}"
        _add_json(files, f"{base_rel}/summary.json", summary)
        snapshots = [f"{base_rel}/summary.json"]
        if _add_text(files, f"{base_rel}/DATACARD.md", dataset_dir / "DATACARD.md"):
            snapshots.append(f"{base_rel}/DATACARD.md")
        for extra in ("report.json",):
            if _add_text(files, f"{base_rel}/{extra}", dataset_dir / extra):
                snapshots.append(f"{base_rel}/{extra}")
        return {
            "role": "depth_training",
            "name": name,
            "protocol": "pseudo-depth",
            "sources": sources,
            "summary": summary,
            "links": _links_for("depth", (name, "depth_training"), links, sources),
            "snapshot_files": snapshots,
        }
    images = provenance.get("images") if isinstance(provenance.get("images"), Mapping) else None
    if not isinstance(images, Mapping):
        return None
    raw_teacher = images.get("teacher")
    teacher: Mapping[str, Any] = raw_teacher if isinstance(raw_teacher, Mapping) else {}
    summary = {
        "name": "depth-training-images",
        "kind": "image-directory",
        "role": "depth_training",
        "counts": sanitize_public(images.get("counts")),
        "teacher": sanitize_public(teacher),
        "split_digests": {
            key: sanitize_public(images.get(key))
            for key in ("train_txt_sha256", "val_txt_sha256", "stat_sha256")
            if images.get(key)
        },
        "variant": sanitize_public(provenance.get("variant")),
        "head": sanitize_public(provenance.get("head")),
        "note": "Training used a local image directory with DA3 pseudo-depth; checkpoint metadata records "
        "counts, split digests and teacher pins but no published dataset name.",
    }
    base_rel = "provenance/datasets/depth/depth-training-images"
    _add_json(files, f"{base_rel}/summary.json", summary)
    teacher_sources: list[dict[str, Any]] = []
    if teacher.get("model") or teacher.get("revision"):
        model = str(teacher.get("model") or "depth-anything/DA3MONO-LARGE")
        revision = str(teacher.get("revision") or "")
        url = f"https://huggingface.co/{model}" + (f"/tree/{revision}" if revision else "")
        teacher_sources.append(
            {
                "name": "depth-teacher",
                "model": model,
                "revision": revision,
                "terms": url,
                "license_note": "Depth Anything 3 teacher; see the pinned model card for license terms.",
                "source_urls": [url],
            }
        )
    return {
        "role": "depth_training",
        "name": "depth-training-images",
        "protocol": "pseudo-depth",
        "sources": teacher_sources,
        "summary": summary,
        "links": _links_for("depth", ("depth-training-images", "depth_training"), links, teacher_sources),
        "snapshot_files": [f"{base_rel}/summary.json"],
    }


def _evaluation_record(path: Path, task: str, files: dict[str, bytes]) -> dict[str, Any] | None:
    """Snapshot one evaluation summary, protocol and run metadata."""
    resolved = path.expanduser().resolve()
    directory = resolved.parent if resolved.is_file() else resolved
    summary_path = resolved if resolved.is_file() else directory / "summary.json"
    if not summary_path.is_file():
        return None
    summary = _read_json(summary_path)
    if not isinstance(summary, dict):
        summary = {}
    name = directory.name
    key = _safe_name(name)
    base_rel = f"provenance/evaluations/{task}/{key}"
    _add_json(files, f"{base_rel}/summary.json", sanitize_public(summary))
    snapshot_files = [f"{base_rel}/summary.json"]
    for filename in ("protocol.json", "run.json"):
        source = directory / filename
        if source.is_file():
            payload = _read_json(source)
            if payload not in ({}, []):
                _add_json(files, f"{base_rel}/{filename}", sanitize_public(payload))
                snapshot_files.append(f"{base_rel}/{filename}")
            elif filename == "protocol.json":
                _add_text(files, f"{base_rel}/{filename}", source)
                snapshot_files.append(f"{base_rel}/{filename}")
    return {
        "task": task,
        "name": name,
        "summary": sanitize_public(summary),
        "snapshot_dir": base_rel,
        "snapshot_files": snapshot_files,
        "summary_sha256": sha256(summary_path),
    }
