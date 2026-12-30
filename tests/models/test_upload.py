"""Hugging Face bundle upload patching, dry-run and fake API tests."""

from __future__ import annotations

import json
from pathlib import Path

from omni.models.bundle import MODEL_BUNDLE_KIND
from omni.models.upload import upload_bundle


class _FakeApi:
    """Record Hugging Face API calls without network access."""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.uploaded: list[dict] = []

    def create_repo(self, repo_id: str, **kwargs) -> None:
        """Record one repository creation call."""
        self.created.append({"repo_id": repo_id, **kwargs})

    def upload_folder(self, **kwargs) -> None:
        """Record one folder upload call."""
        self.uploaded.append(kwargs)


def _bundle(root: Path) -> Path:
    """Create a tiny valid combined bundle folder with one hashed file."""
    import hashlib

    root.mkdir()
    payload = b"checkpoint"
    (root / "depth_head.pt").write_bytes(payload)
    manifest = {
        "schema": 1,
        "kind": MODEL_BUNDLE_KIND,
        "name": "omni-test",
        "created_utc": "2026-01-01T00:00:00Z",
        "links": {"github": "https://github.com/hinsonan/omni-rfdetr", "huggingface": None},
        "license": "apache-2.0",
        "tags": [],
        "model": {
            "variant": "seg-large",
            "resolution": 504,
            "modes": ["det", "seg", "depth"],
            "base_fingerprint": "abc",
            "base_weights_included": False,
            "prompt_logit_scale": None,
            "prompt_logit_bias": None,
            "preprocessing": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        },
        "checkpoints": {
            "depth": {"path": "depth_head.pt", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        },
        "onnx": None,
        "provenance": {"training": {"depth": None, "prompt": None}, "datasets": [], "evaluations": []},
        "files": [{"path": "depth_head.pt", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}],
    }
    (root / "model.json").write_text(json.dumps(manifest))
    (root / "README.md").write_text("# draft\n")
    return root


def test_upload_dry_run_makes_no_writes_or_network_calls(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    before = (root / "model.json").read_text()
    summary = upload_bundle(root, repo_id="hinsonan/omni-test", dry_run=True, api=_FakeApi())
    assert summary["dry_run"] is True and summary["uploaded"] is False
    assert (root / "model.json").read_text() == before
    assert (root / "README.md").read_text() == "# draft\n"


def test_upload_patches_card_and_manifest_and_uses_model_repo(tmp_path: Path) -> None:
    root = _bundle(tmp_path / "bundle")
    api = _FakeApi()
    summary = upload_bundle(
        root,
        repo_id="hinsonan/omni-test",
        private=True,
        revision="main",
        commit_message="release",
        api=api,
    )
    assert summary["uploaded"] is True
    manifest = json.loads((root / "model.json").read_text())
    assert manifest["links"]["huggingface"] == "https://huggingface.co/hinsonan/omni-test"
    assert manifest["huggingface"]["repo_id"] == "hinsonan/omni-test"
    card = (root / "README.md").read_text()
    assert "https://huggingface.co/hinsonan/omni-test" in card
    assert "https://github.com/hinsonan/omni-rfdetr" in card
    assert "hf download hinsonan/omni-test" in card
    assert api.created == [{"repo_id": "hinsonan/omni-test", "repo_type": "model", "exist_ok": True, "private": True}]
    assert api.uploaded == [
        {
            "repo_id": "hinsonan/omni-test",
            "folder_path": str(root),
            "repo_type": "model",
            "revision": "main",
            "commit_message": "release",
        }
    ]
