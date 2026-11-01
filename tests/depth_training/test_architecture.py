"""Size ratchet: keep modules and functions reviewable.

Thresholds: 400 code lines per module and 50 code lines per function. Docstrings
and comments are documentation, not complexity, so docstring lines are excluded
from both counts. Raise a threshold only with an explicit design decision; the
package restructure was done to fit them.
"""

from __future__ import annotations

import ast
import unittest

from factories import REPO_ROOT

ROOT = REPO_ROOT / "src/omni/depth_training"
MAX_MODULE_LINES = 400
MAX_FUNCTION_LINES = 50
MAX_SUMMARY_CHARS = 100


def _docstring_lines(node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> set[int]:
    """Line numbers covered by the node's docstring, empty when it has none."""
    if not node.body:
        return set()
    first = node.body[0]
    is_docstring = (
        isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    )
    if not is_docstring:
        return set()
    return set(range(first.lineno, (first.end_lineno or first.lineno) + 1))


def _all_docstring_lines(tree: ast.Module) -> set[int]:
    """Docstring lines anywhere in the module, so nested helpers are excluded too."""
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lines |= _docstring_lines(node)
    return lines


def _code_line_count(start: int, end: int, docstring: set[int]) -> int:
    """Lines in ``[start, end]`` that are not part of a docstring."""
    return sum(1 for line in range(start, end + 1) if line not in docstring)


class ArchitectureTest(unittest.TestCase):
    def test_modules_and_functions_stay_reviewable(self) -> None:
        failures: list[str] = []
        for path in sorted(ROOT.rglob("*.py")):
            source = path.read_text()
            relative = path.relative_to(ROOT)
            tree = ast.parse(source)
            module_lines = _code_line_count(1, len(source.splitlines()), _all_docstring_lines(tree))
            if module_lines > MAX_MODULE_LINES:
                failures.append(f"{relative}: {module_lines} lines")
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                end = node.end_lineno or node.lineno
                length = _code_line_count(node.lineno, end, _docstring_lines(node))
                if length > MAX_FUNCTION_LINES:
                    failures.append(f"{relative}:{node.name}: {length} lines")
        self.assertEqual(failures, [])

    def test_private_functions_are_documented(self) -> None:
        """Every private helper explains itself in the package's Google style."""
        failures: list[str] = []
        for path in sorted(ROOT.rglob("*.py")):
            relative = path.relative_to(ROOT)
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
