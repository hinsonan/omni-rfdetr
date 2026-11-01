"""Size ratchet: keep modules and functions reviewable.

Thresholds: 400 lines per module and 50 lines per function. Raise them only with
an explicit design decision; the package restructure was done to fit them.
"""

from __future__ import annotations

import ast
import unittest

from factories import REPO_ROOT

ROOT = REPO_ROOT / "src/omni/depth_training"
MAX_MODULE_LINES = 400
MAX_FUNCTION_LINES = 50


class ArchitectureTest(unittest.TestCase):
    def test_modules_and_functions_stay_reviewable(self) -> None:
        failures: list[str] = []
        for path in sorted(ROOT.rglob("*.py")):
            source = path.read_text()
            relative = path.relative_to(ROOT)
            line_count = len(source.splitlines())
            if line_count > MAX_MODULE_LINES:
                failures.append(f"{relative}: {line_count} lines")
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                if length > MAX_FUNCTION_LINES:
                    failures.append(f"{relative}:{node.name}: {length} lines")
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
