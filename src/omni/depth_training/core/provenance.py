"""Code fingerprints recorded in manifests, collections and evaluation runs.

A fingerprint covers every module that can change the artifact, not just the file
that happened to call ``Path(__file__)``. The value stays a single SHA256 hex
string so existing readers are unaffected.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from omni.depth_training.core.storage import sha256


def code_fingerprint(paths: Sequence[Path]) -> str:
    """Hash the contents of ``paths`` in a path-independent, deterministic order."""
    digests = sorted(sha256(Path(path)) for path in paths)
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def module_fingerprints(paths: Sequence[Path]) -> dict[str, str]:
    return {Path(path).name: sha256(Path(path)) for path in sorted(paths, key=lambda item: str(item))}
