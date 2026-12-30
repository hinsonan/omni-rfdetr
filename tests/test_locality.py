"""Locality ratchet: keep one concept in one place.

A reader should be able to open a module and follow it top to bottom: the
public entry point comes first, and the helpers it calls live beside it.
Privacy is module-scoped, so a name that another module needs is public.

These rules replace the old line-count budget. Counting lines pushed cohesive
code apart to satisfy a number, which is what made the package hard to follow.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from factories import REPO_ROOT

PACKAGES = (
    (REPO_ROOT / "src/omni/core", "omni.core"),
    (REPO_ROOT / "src/omni/data", "omni.data"),
    (REPO_ROOT / "src/omni/depth", "omni.depth"),
    (REPO_ROOT / "src/omni/inference", "omni.inference"),
    (REPO_ROOT / "src/omni/metrics", "omni.metrics"),
    (REPO_ROOT / "src/omni/models", "omni.models"),
    (REPO_ROOT / "src/omni/zero_shot", "omni.zero_shot"),
)


def _modules(root: Path) -> list[Path]:
    """Every module in one package, excluding package initializers."""
    return sorted(path for path in root.rglob("*.py") if path.name != "__init__.py")


def _is_private(name: str) -> bool:
    """Whether a name is private to its module, ignoring dunders."""
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _public_names(tree: ast.Module) -> list[str]:
    """Top-level names a sibling module may legitimately import."""
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not _is_private(node.name):
                names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.extend(
                target.id
                for target in targets
                if isinstance(target, ast.Name) and not _is_private(target.id)
            )
    return names


class LocalityTest(unittest.TestCase):
    def test_modules_never_import_private_names(self) -> None:
        """A private helper belongs to the module that defines it."""
        failures: list[str] = []
        for root, package in PACKAGES:
            for path in _modules(root):
                relative = path.relative_to(root)
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node, ast.ImportFrom) or not node.module:
                        continue
                    if not node.module.startswith(package):
                        continue
                    for alias in node.names:
                        if _is_private(alias.name):
                            failures.append(f"{relative}: imports {alias.name} from {node.module}")
        self.assertEqual(failures, [])

    def test_every_module_exposes_a_public_name(self) -> None:
        """A module holding only helpers is a fragment of another module."""
        failures: list[str] = []
        for root, _package in PACKAGES:
            for path in _modules(root):
                tree = ast.parse(path.read_text())
                if not _public_names(tree):
                    failures.append(str(path.relative_to(root)))
        self.assertEqual(failures, [])

    def test_public_entry_point_comes_first(self) -> None:
        """The first thing a reader meets is the entry point they came for."""
        failures: list[str] = []
        for root, _package in PACKAGES:
            for path in _modules(root):
                tree = ast.parse(path.read_text())
                first = next(
                    (
                        node
                        for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ),
                    None,
                )
                if first is not None and _is_private(first.name):
                    failures.append(f"{path.relative_to(root)}: starts with {first.name}")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
