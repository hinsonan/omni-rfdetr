"""Prepare and upload packaged Omni model or adapter bundles to Hugging Face."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omni.models.bundle import (
    ADAPTER_BUNDLE_KIND,
    ADAPTER_MANIFEST_NAME,
    MANIFEST_NAME,
    read_bundle_manifest,
    verify_bundle_files,
)
from omni.models.card import render_adapter_card, render_model_card


def upload_bundle(
    bundle: str | Path,
    *,
    repo_id: str,
    private: bool = False,
    revision: str | None = None,
    commit_message: str | None = None,
    dry_run: bool = False,
    api: Any | None = None,
) -> dict[str, Any]:
    """Upload one model or adapter bundle folder to a Hugging Face model repo.

    The bundle folder becomes the repository root. Before uploading, the manifest
    and model card are updated with the real Hugging Face URL; ``dry_run`` reports
    the upload plan without writing files or making network calls.

    Args:
        bundle: Bundle folder containing ``model.json`` or ``adapter.json``.
        repo_id: Target Hugging Face model repository id (``owner/name``).
        private: Create the repository as private when it does not exist.
        revision: Optional target revision/branch.
        commit_message: Optional commit message.
        dry_run: Validate and return the plan without writing or uploading.
        api: Optional injected Hugging Face API object for tests.

    Returns:
        Summary mapping with repo id, URL, file count, bytes and manifest.

    Raises:
        FileNotFoundError: If the bundle folder or manifest is missing.
        ValueError: If the manifest is invalid or bundle hashes fail.
    """
    root = Path(bundle).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Bundle directory does not exist: {root}")
    manifest = read_bundle_manifest(root)
    verify_bundle_files(root, manifest)
    manifests = [path for path in (MANIFEST_NAME, ADAPTER_MANIFEST_NAME) if (root / path).is_file()]
    manifest_name = manifests[0]
    updated = copy.deepcopy(manifest)
    url = f"https://huggingface.co/{repo_id}"
    links = dict(updated.get("links") or {})
    links["huggingface"] = url
    updated["links"] = links
    updated["huggingface"] = {"repo_id": repo_id, "url": url, "revision": revision or "main"}
    card = render_adapter_card(updated) if updated.get("kind") == ADAPTER_BUNDLE_KIND else render_model_card(updated)
    files = list(updated.get("files") or [])
    total_bytes = sum(int(item.get("bytes", 0)) for item in files) + len(card.encode("utf-8"))
    summary: dict[str, Any] = {
        "repo_id": repo_id,
        "url": url,
        "bundle": str(root),
        "manifest": manifest_name,
        "files": len(files) + 2,
        "bytes": total_bytes,
        "dry_run": dry_run,
        "uploaded": False,
    }
    if dry_run:
        return summary
    (root / manifest_name).write_text(
        json.dumps(updated, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(card, encoding="utf-8")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True, private=private)
    upload_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "folder_path": str(root),
        "repo_type": "model",
    }
    if revision is not None:
        upload_kwargs["revision"] = revision
    if commit_message is not None:
        upload_kwargs["commit_message"] = commit_message
    api.upload_folder(**upload_kwargs)
    summary["uploaded"] = True
    summary["manifest"] = updated
    return summary


def upload_plan(manifest: Mapping[str, Any], repo_id: str) -> list[str]:
    """Return the key files that an upload would publish.

    Args:
        manifest: Parsed bundle manifest.
        repo_id: Target Hugging Face model repository id.

    Returns:
        Human-readable lines for a dry-run report.
    """
    lines = [f"Would upload bundle to https://huggingface.co/{repo_id}"]
    for item in manifest.get("files") or []:
        lines.append(f"  {item.get('path')} ({int(item.get('bytes', 0)) / 1024:.1f} KiB)")
    lines.append("  README.md (rendered model card with Hugging Face and GitHub links)")
    manifest_name = "adapter.json" if manifest.get("kind") == ADAPTER_BUNDLE_KIND else "model.json"
    lines.append(f"  {manifest_name} (manifest links updated)")
    return lines
