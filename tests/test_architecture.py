"""Documentation ratchet: every private helper explains itself.

The package's style is a one-line imperative summary, then ``Args:`` /
``Returns:`` / ``Raises:`` sections only where they carry information. Modules
and functions are sized by cohesion instead, which ``test_locality.py`` guards.
"""

from __future__ import annotations

import ast
import unittest

from factories import REPO_ROOT

ROOTS = (
    REPO_ROOT / "src/omni/core",
    REPO_ROOT / "src/omni/data",
    REPO_ROOT / "src/omni/depth",
    REPO_ROOT / "src/omni/inference",
    REPO_ROOT / "src/omni/metrics",
    REPO_ROOT / "src/omni/models",
    REPO_ROOT / "src/omni/zero_shot",
)
MAX_SUMMARY_CHARS = 100


class ArchitectureTest(unittest.TestCase):
    def test_private_functions_are_documented(self) -> None:
        """Every private helper explains itself in the package's Google style."""
        failures: list[str] = []
        for root in ROOTS:
            for path in sorted(root.rglob("*.py")):
                relative = path.relative_to(REPO_ROOT / "src")
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if not node.name.startswith("_") or node.name.startswith("__"):
                        continue
                    docstring = ast.get_docstring(node)
                    if docstring is None:
                        failures.append(f"{relative}:{node.name}: missing docstring")
                        continue
                    summary = docstring.splitlines()[0].strip()
                    if not summary.endswith("."):
                        failures.append(f"{relative}:{node.name}: summary must end with a period")
                    if len(summary) > MAX_SUMMARY_CHARS:
                        failures.append(f"{relative}:{node.name}: summary is {len(summary)} chars")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
