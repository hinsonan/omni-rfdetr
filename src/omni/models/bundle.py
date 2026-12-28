"""Build, validate and load packaged Omni model and adapter bundles."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omni.core.storage import sha256, utc_now
from omni.models.card import GITHUB_URL, example_script, render_adapter_card, render_model_card
from omni.models.provenance import collect_provenance, sanitize_public

MODEL_BUNDLE_KIND = "omni-model-bundle"
ADAPTER_BUNDLE_KIND = "omni-adapter-bundle"
MANIFEST_NAME = "model.json"
ADAPTER_MANIFEST_NAME = "adapter.json"


def build_model_bundle(
    out: str | Path,
    *,
    depth_checkpoint: str | Path | None = None,
    prompt_checkpoint: str | Path | None = None,
    variant: str | None = None,
    weights: str | Path | None = None,
    resolution: int | None = None,
    depth_run: str | Path | None = None,
    prompt_run: str | Path | None = None,
    depth_evals: Sequence[str | Path] = (),
    prompt_evals: Sequence[str | Path] = (),
    dataset_links: Mapping[str, str] | None = None,
    dataset_paths: Mapping[str, str | Path] | None = None,
    onnx: bool = True,
    onnx_paths: Sequence[str] = ("all",),
    onnx_batch_sizes: Sequence[int] = (),
    dynamic_batch: bool = True,
    dtype: str = "fp32",
    num_classes: int = 1203,
    opset: int = 17,
    include_base: bool = False,
    name: str | None = None,
    license: str = "apache-2.0",
    hf_repo: str | None = None,
    repo_url: str = GITHUB_URL,
    tags: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a complete model bundle with card, checkpoints, provenance and ONNX.

    Args:
        out: New output directory for the bundle.
        depth_checkpoint: Optional trained depth-head checkpoint.
        prompt_checkpoint: Optional trained prompt-head checkpoint.
        variant: RF-DETR Seg variant; inferred from checkpoints when omitted.
        weights: Optional local base weights checkpoint.
        resolution: Optional square input resolution override.
        depth_run: Optional depth run directory or ``run.json`` override.
        prompt_run: Optional prompt run directory or ``run.json`` override.
        depth_evals: Depth evaluation directories or summary files.
        prompt_evals: Prompt evaluation directories or summary files.
        dataset_links: Optional label-to-URL dataset links.
        dataset_paths: Optional label-to-dataset path overrides.
        onnx: Whether to export a self-contained fp32 ONNX graph.
        onnx_paths: Path groups exported into the ONNX folder.
        onnx_batch_sizes: Static ONNX batch sizes.
        dynamic_batch: Include a dynamic-batch ONNX graph.
        dtype: ONNX export precision name (default fp32).
        num_classes: Placeholder prompt vocabulary size for tracing.
        opset: ONNX opset version.
        include_base: Copy explicit ``weights`` into the bundle as ``base.pt``.
        name: Optional human-readable bundle name.
        license: SPDX-style license label for card frontmatter.
        hf_repo: Optional Hugging Face repo id (``owner/name``) to link in the card.
        repo_url: GitHub repository URL shown in the card.
        tags: Additional card tags.

    Returns:
        The written manifest dictionary.

    Raises:
        ValueError: If arguments are invalid or an output directory exists.
    """
    from omni.models.loader import load_omni_model

    if depth_checkpoint is None and prompt_checkpoint is None:
        raise ValueError("Provide at least one of depth_checkpoint or prompt_checkpoint.")
    depth_path = _existing(depth_checkpoint, "depth_checkpoint")
    prompt_path = _existing(prompt_checkpoint, "prompt_checkpoint")
    base_path = _existing(weights, "base weights")
    if include_base and base_path is None:
        raise ValueError("include_base requires an explicit base weights file.")
    output = _new_output(out)
    loaded = load_omni_model(
        variant,
        weights=base_path,
        device="cpu",
        resolution=resolution,
        depth_checkpoint=depth_path,
        prompt_checkpoint=prompt_path,
    )
    model = loaded.model
    modes = _enabled_modes(model)
    resolved_name = name or f"omni-{model.variant}-all-modes"
    links = _links(repo_url, hf_repo)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        checkpoints = _copy_checkpoints(staging, depth_path, prompt_path, base_path if include_base else None)
        provenance, snapshot_files = collect_provenance(
            depth_checkpoint=depth_path,
            prompt_checkpoint=prompt_path,
            depth_run=depth_run,
            prompt_run=prompt_run,
            depth_evals=depth_evals,
            prompt_evals=prompt_evals,
            dataset_links=dataset_links,
            dataset_paths=dataset_paths,
        )
        _write_snapshots(staging, snapshot_files)
        manifest: dict[str, Any] = {
            "schema": 1,
            "kind": MODEL_BUNDLE_KIND,
            "name": resolved_name,
            "created_utc": utc_now(),
            "links": links,
            "library_name": "omni-rfdetr",
            "license": license,
            "tags": list(dict.fromkeys(tags)),
            "model": {
                "variant": model.variant,
                "resolution": int(model.config.resolution),
                "modes": modes,
                "base_fingerprint": _base_fingerprint(loaded),
                "base_weights_included": include_base,
                "prompt_logit_scale": _plain_float(getattr(model, "prompt_logit_scale", None)),
                "prompt_logit_bias": _plain_float(getattr(model, "prompt_logit_bias", None)),
                "preprocessing": {
                    "mean": _float_list(getattr(model, "means", [])),
                    "std": _float_list(getattr(model, "stds", [])),
                    "resize": "square",
                },
            },
            "checkpoints": checkpoints,
            "onnx": None,
            "provenance": provenance,
        }
        if onnx:
            entries = _export_onnx(
                model,
                staging / "onnx",
                onnx_paths=onnx_paths,
                batch_sizes=onnx_batch_sizes,
                dynamic_batch=dynamic_batch,
                dtype=dtype,
                num_classes=num_classes,
                opset=opset,
            )
            manifest["onnx"] = {
                "dir": "onnx",
                "dtype": dtype,
                "dynamic_batch": dynamic_batch,
                "entries": entries,
                "manifest": "onnx/export_manifest.json",
            }
        _write_examples(staging, manifest)
        manifest["files"] = _file_records(staging)
        _write_json(staging / MANIFEST_NAME, manifest)
        (staging / "README.md").write_text(render_model_card(manifest), encoding="utf-8")
        _publish(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def build_adapter_bundle(
    out: str | Path,
    *,
    checkpoint: str | Path,
    variant: str | None = None,
    weights: str | Path | None = None,
    resolution: int | None = None,
    run: str | Path | None = None,
    evals: Sequence[str | Path] = (),
    dataset_links: Mapping[str, str] | None = None,
    dataset_paths: Mapping[str, str | Path] | None = None,
    name: str | None = None,
    license: str = "apache-2.0",
    hf_repo: str | None = None,
    repo_url: str = GITHUB_URL,
    tags: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a standalone depth or prompt adapter bundle.

    Args:
        out: New output directory for the adapter bundle.
        checkpoint: Depth-head or prompt-head checkpoint.
        variant: RF-DETR Seg variant; inferred from the checkpoint when omitted.
        weights: Optional local base weights checkpoint.
        resolution: Optional square input resolution override.
        run: Optional run directory or ``run.json`` override.
        evals: Evaluation directories or summary files for this adapter task.
        dataset_links: Optional label-to-URL dataset links.
        dataset_paths: Optional label-to-dataset path overrides.
        name: Optional human-readable bundle name.
        license: SPDX-style license label for card frontmatter.
        hf_repo: Optional Hugging Face repo id (``owner/name``) to link in the card.
        repo_url: GitHub repository URL shown in the card.
        tags: Additional card tags.

    Returns:
        The written adapter manifest dictionary.

    Raises:
        ValueError: If the checkpoint is not a recognized Omni head checkpoint.
    """
    from omni.models.loader import load_omni_model, read_checkpoint

    checkpoint_path = _existing(checkpoint, "checkpoint")
    if checkpoint_path is None:
        raise ValueError("checkpoint is required.")
    payload = read_checkpoint(checkpoint_path)
    kind = _adapter_kind(payload)
    base_path = _existing(weights, "base weights")
    output = _new_output(out)
    loaded = load_omni_model(
        variant,
        weights=base_path,
        device="cpu",
        resolution=resolution,
        depth_checkpoint=checkpoint_path if kind == "depth" else None,
        prompt_checkpoint=checkpoint_path if kind == "prompt" else None,
    )
    model = loaded.model
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        filename = "depth_head.pt" if kind == "depth" else "prompt_head.pt"
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint_path, staging / filename)
        provenance, snapshot_files = collect_provenance(
            depth_checkpoint=checkpoint_path if kind == "depth" else None,
            prompt_checkpoint=checkpoint_path if kind == "prompt" else None,
            depth_run=run if kind == "depth" else None,
            prompt_run=run if kind == "prompt" else None,
            depth_evals=evals if kind == "depth" else (),
            prompt_evals=evals if kind == "prompt" else (),
            dataset_links=dataset_links,
            dataset_paths=dataset_paths,
        )
        _write_snapshots(staging, snapshot_files)
        adapter: dict[str, Any] = {
            "kind": kind,
            "checkpoint": filename,
            "sha256": sha256(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "variant": model.variant,
            "resolution": int(model.config.resolution),
            "base_fingerprint": _base_fingerprint(loaded),
        }
        if kind == "depth":
            adapter["head_architecture"] = sanitize_public(payload.get("head_architecture", {}))
        else:
            adapter["logit_scale"] = _plain_float(payload.get("logit_scale"))
            adapter["logit_bias"] = _plain_float(payload.get("logit_bias"))
            adapter["text"] = sanitize_public(payload.get("text", {}))
        manifest: dict[str, Any] = {
            "schema": 1,
            "kind": ADAPTER_BUNDLE_KIND,
            "name": name or f"omni-{kind}-adapter-{model.variant}",
            "created_utc": utc_now(),
            "links": _links(repo_url, hf_repo),
            "library_name": "omni-rfdetr",
            "license": license,
            "tags": list(dict.fromkeys(tags)),
            "adapter": adapter,
            "provenance": provenance,
        }
        _write_examples(staging, manifest)
        manifest["files"] = _file_records(staging)
        _write_json(staging / ADAPTER_MANIFEST_NAME, manifest)
        (staging / "README.md").write_text(render_adapter_card(manifest), encoding="utf-8")
        _publish(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def read_bundle_manifest(path: str | Path) -> dict[str, Any]:
    """Read a model or adapter bundle manifest from its folder or file.

    Args:
        path: Bundle folder, ``model.json`` or ``adapter.json``.

    Returns:
        Parsed manifest mapping.

    Raises:
        FileNotFoundError: If no bundle manifest exists.
        ValueError: If the manifest is malformed or has an unknown kind.
    """
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        model_manifest = source / MANIFEST_NAME
        adapter_manifest = source / ADAPTER_MANIFEST_NAME
        source = model_manifest if model_manifest.is_file() else adapter_manifest
    if not source.is_file():
        raise FileNotFoundError(f"Bundle manifest not found: {path}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Bundle manifest is not valid JSON: {source}") from error
    if not isinstance(payload, dict) or payload.get("schema") != 1:
        raise ValueError(f"Unsupported bundle manifest: {source}")
    if payload.get("kind") not in {MODEL_BUNDLE_KIND, ADAPTER_BUNDLE_KIND}:
        raise ValueError(f"Unknown bundle kind in {source}: {payload.get('kind')!r}")
    return payload


def load_model_bundle(
    path: str | Path,
    *,
    device: str | Any | None = None,
    base_weights: str | Path | None = None,
    verify: bool = True,
) -> Any:
    """Load a combined model bundle into one eval-mode ``OmniRFDETR``.

    Args:
        path: Combined model bundle folder.
        device: Target torch device or ``"cpu"``/``"cuda"``.
        base_weights: Optional override for the frozen RF-DETR base checkpoint.
        verify: Re-hash every listed bundle file before loading.

    Returns:
        A ``LoadedModel`` with the merged model and head metadata.

    Raises:
        ValueError: If the folder is not a valid combined model bundle or hashes fail.
    """
    from omni.models.loader import load_omni_model

    root = Path(path).expanduser().resolve()
    manifest = read_bundle_manifest(root)
    if manifest.get("kind") != MODEL_BUNDLE_KIND:
        raise ValueError(f"Expected a combined model bundle: {root}")
    if root.is_file():
        root = root.parent
    if verify:
        verify_bundle_files(root, manifest)
    checkpoints = manifest.get("checkpoints") or {}
    weights = _bundle_path(root, base_weights) if base_weights is not None else None
    if weights is None and (checkpoints.get("base") or {}).get("path"):
        weights = _resolve_relative(root, checkpoints["base"]["path"])
    depth_path = _bundle_path(root, (checkpoints.get("depth") or {}).get("path"))
    prompt_path = _bundle_path(root, (checkpoints.get("prompt") or {}).get("path"))
    model = manifest.get("model") or {}
    return load_omni_model(
        model.get("variant"),
        weights=weights,
        device=device,
        resolution=model.get("resolution"),
        depth_checkpoint=depth_path,
        prompt_checkpoint=prompt_path,
    )


def _existing(path: str | Path | None, label: str) -> Path | None:
    """Resolve an optional checkpoint path and require it to exist."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def _new_output(out: str | Path) -> Path:
    """Resolve a new bundle output directory and reject non-empty targets."""
    output = Path(out).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output directory already exists and is not empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _links(repo_url: str, hf_repo: str | None) -> dict[str, str | None]:
    """Return manifest link fields from a repository URL and optional HF repo id."""
    huggingface = None
    if hf_repo:
        huggingface = hf_repo if hf_repo.startswith(("http://", "https://")) else f"https://huggingface.co/{hf_repo}"
    return {"github": repo_url, "huggingface": huggingface}


def _enabled_modes(model: Any) -> list[str]:
    """Return canonical modes enabled by the attached heads."""
    modes = ["det", "seg"]
    if getattr(model, "depth_head", None) is not None:
        modes.append("depth")
    if getattr(model, "prompt_head", None) is not None:
        modes.extend(("prompt_det", "prompt_seg"))
    return modes


def _base_fingerprint(loaded: Any) -> str:
    """Return the frozen base fingerprint from loaded model metadata."""
    from omni.core.runtime import fingerprint

    return fingerprint(loaded.model.base)


def _copy_checkpoints(
    staging: Path,
    depth_path: Path | None,
    prompt_path: Path | None,
    base_path: Path | None,
) -> dict[str, dict[str, Any]]:
    """Copy source checkpoints verbatim into the staging folder."""
    directory = staging / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict[str, Any]] = {}
    for role, source, filename in (
        ("depth", depth_path, "depth_head.pt"),
        ("prompt", prompt_path, "prompt_head.pt"),
        ("base", base_path, "base.pt"),
    ):
        if source is None:
            continue
        target = directory / filename
        shutil.copy2(source, target)
        records[role] = {"path": f"checkpoints/{filename}", "bytes": target.stat().st_size, "sha256": sha256(target)}
    return records


def _write_snapshots(root: Path, files: Mapping[str, bytes]) -> None:
    """Write provenance snapshot bytes under their bundle-relative paths."""
    for relative, payload in files.items():
        path = _resolve_relative(root, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def _write_examples(root: Path, manifest: Mapping[str, Any]) -> None:
    """Write generated runnable inference scripts into ``examples/``."""
    directory = root / "examples"
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ("python_inference.py", "onnx_inference.py"):
        (directory / filename).write_text(example_script(manifest, filename), encoding="utf-8")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one UTF-8 JSON manifest inside the staging directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _export_onnx(
    model: Any,
    out_dir: Path,
    *,
    onnx_paths: Sequence[str],
    batch_sizes: Sequence[int],
    dynamic_batch: bool,
    dtype: str,
    num_classes: int,
    opset: int,
) -> list[dict[str, Any]]:
    """Export requested path groups to ONNX and return manifest entries."""
    from omni.inference.export import export_paths
    from omni.inference.wrappers import normalize_groups

    groups = normalize_groups(tuple(onnx_paths) or (("all",),))
    sizes = tuple(batch_sizes) if batch_sizes else (() if dynamic_batch else (1,))
    return export_paths(
        model,
        out_dir,
        groups=groups,
        formats=("onnx",),
        batch_sizes=sizes,
        dynamic_batch=dynamic_batch,
        num_classes=num_classes,
        opset=opset,
        dtype=dtype,
    )


def _float_list(value: Any) -> list[float]:
    """Convert a tensor/list of channel statistics to plain floats."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return []


def _plain_float(value: Any) -> float | None:
    """Convert an optional scalar tensor or number to a plain float."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _adapter_kind(payload: Mapping[str, Any]) -> str:
    """Map a checkpoint kind to a bundle adapter kind."""
    kind = payload.get("kind")
    if kind == "omni-depth-head":
        return "depth"
    if kind == "omni-zero-shot-head":
        return "prompt"
    raise ValueError(f"Unrecognized adapter checkpoint kind: {kind!r}")


def _file_records(root: Path) -> list[dict[str, Any]]:
    """Scan staging files and return sorted path/size/sha256 records."""
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in {MANIFEST_NAME, ADAPTER_MANIFEST_NAME, "README.md"}:
            continue
        records.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return records


def _publish(staging: Path, output: Path) -> None:
    """Move a completed staging directory to the new output path."""
    if output.exists():
        output.rmdir()
    staging.rename(output)


def _resolve_relative(root: Path, relative: str) -> Path:
    """Resolve a bundle-relative path and reject escapes outside the bundle."""
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Bundle path must stay inside the bundle: {relative!r}")
    resolved = (root / candidate).resolve()
    root_resolved = root.resolve()
    if root_resolved not in resolved.parents and resolved != root_resolved:
        raise ValueError(f"Bundle path escapes the bundle: {relative!r}")
    return resolved


def _bundle_path(root: Path, value: Any) -> Path | None:
    """Return a resolved bundle path for an optional relative string."""
    if not value:
        return None
    return _resolve_relative(root, str(value))


def verify_bundle_files(root: Path, manifest: Mapping[str, Any] | None = None) -> None:
    """Verify every listed bundle file exists and still matches its digest.

    Args:
        root: Bundle folder.
        manifest: Optional pre-read manifest; read from ``root`` when omitted.

    Raises:
        ValueError: If a file is missing or its size/digest changed.
    """
    if manifest is None:
        manifest = read_bundle_manifest(root)
    for record in manifest.get("files") or []:
        relative = str(record.get("path", ""))
        path = _resolve_relative(root, relative)
        if not path.is_file():
            raise ValueError(f"Bundle file is missing: {relative}")
        if record.get("sha256") and sha256(path) != record["sha256"]:
            raise ValueError(f"Bundle file failed checksum verification: {relative}")
        if record.get("bytes") is not None and path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"Bundle file size changed: {relative}")
