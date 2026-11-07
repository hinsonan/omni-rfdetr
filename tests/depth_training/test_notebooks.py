"""Contract tests for the committed notebooks.

The notebooks are executable documentation. These checks keep them parseable,
portable and small enough to review: valid nbformat-4 JSON, a markdown title,
Python-only code cells after magics are stripped, no machine-specific absolute
paths and no committed outputs.
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIRS = (
    REPO_ROOT / "notebooks",
    REPO_ROOT / "src/omni/depth_training/notebooks",
)
MAGIC_PREFIXES = ("!", "%")
ABSOLUTE_PREFIXES = ("/home/", "/Users/")


def _notebooks() -> list[Path]:
    """Return every committed notebook in the two documentation directories."""
    return sorted(path for directory in NOTEBOOK_DIRS for path in directory.glob("*.ipynb"))


def _source(cell: dict[str, Any]) -> str:
    """Return a cell's source as one string, accepting nbformat's list form."""
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _python_source(source: str) -> str:
    """Strip shell/line magics and ``get_ipython()`` lines from a code cell."""
    lines = [line for line in source.splitlines() if not line.lstrip().startswith(MAGIC_PREFIXES)]
    return re.sub(r"^.*get_ipython\(\).*$", "", "\n".join(lines), flags=re.MULTILINE)


class NotebookContractTest(unittest.TestCase):
    """Enforce the notebook contract shared by all four Phase 9 notebooks."""

    def test_notebooks_exist(self) -> None:
        """Both documentation directories contain at least one notebook."""
        self.assertTrue(_notebooks())
        for directory in NOTEBOOK_DIRS:
            with self.subTest(directory=directory):
                self.assertTrue(list(directory.glob("*.ipynb")))

    def test_every_notebook_is_valid_nbformat_4_json(self) -> None:
        """Each file parses as JSON and declares nbformat 4."""
        for path in _notebooks():
            with self.subTest(path=path):
                document = json.loads(path.read_text())
                self.assertEqual(document.get("nbformat"), 4)
                self.assertIsInstance(document.get("cells"), list)
                self.assertTrue(document["cells"])
                kernelspec = document.get("metadata", {}).get("kernelspec", {})
                self.assertEqual(kernelspec.get("language"), "python")
                self.assertEqual(kernelspec.get("name"), "python3")

    def test_first_cell_is_a_markdown_title(self) -> None:
        """A reader meets a markdown title before any executable cell."""
        for path in _notebooks():
            with self.subTest(path=path):
                document = json.loads(path.read_text())
                first = document["cells"][0]
                self.assertEqual(first.get("cell_type"), "markdown")
                self.assertTrue(_source(first).startswith("#"))

    def test_every_code_cell_parses_as_python(self) -> None:
        """Magics are stripped and the remaining code cell parses with ``ast``."""
        for path in _notebooks():
            document = json.loads(path.read_text())
            for index, cell in enumerate(document["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(path=path, cell=index):
                    ast.parse(_python_source(_source(cell)), filename=f"{path}:{index}")

    def test_no_machine_specific_absolute_paths(self) -> None:
        """No cell embeds a developer home directory."""
        for path in _notebooks():
            document = json.loads(path.read_text())
            for index, cell in enumerate(document["cells"]):
                source = _source(cell)
                for prefix in ABSOLUTE_PREFIXES:
                    with self.subTest(path=path, cell=index, prefix=prefix):
                        self.assertNotIn(prefix, source)

    def test_no_committed_outputs(self) -> None:
        """Code cells stay small and reproducible: no outputs or counts."""
        for path in _notebooks():
            document = json.loads(path.read_text())
            for index, cell in enumerate(document["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                with self.subTest(path=path, cell=index):
                    self.assertEqual(cell.get("outputs", []), [])
                    self.assertIsNone(cell.get("execution_count"))


if __name__ == "__main__":
    unittest.main()
