"""Tests for dataset viewer default root discovery and explicit ``--root``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from omni.data import cli


def _make_dataset(root: Path, kind: str, name: str) -> Path:
    folder = root / "datasets" / kind / name
    folder.mkdir(parents=True)
    return folder


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("OMNI_DATA_HOME", raising=False)


def test_find_view_root_discovers_cwd_data_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _make_dataset(tmp_path / "data", "detection", "lvis-v1-ovd-benchmark")
    assert cli.find_view_root("lvis-v1-ovd-benchmark") == (tmp_path / "data").resolve()


def test_find_view_root_discovers_omni_data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "custom-root"
    _make_dataset(root, "depth", "demo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("OMNI_DATA_HOME", str(root))
    assert cli.find_view_root("demo") == root.resolve()


def test_find_view_root_discovers_default_cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "home" / ".cache" / "omni-rfdetr" / "data"
    _make_dataset(root, "depth", "demo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli.find_view_root("demo") == root.resolve()


def test_omni_data_home_wins_over_cwd_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "custom-root"
    _make_dataset(root, "depth", "demo")
    _make_dataset(tmp_path / "data", "depth", "demo")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMNI_DATA_HOME", str(root))
    assert cli.find_view_root("demo") == root.resolve()


def test_missing_dataset_suggests_nearby_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    _make_dataset(repo / "data", "depth", "pilot")
    nested = repo / "notebooks"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    with pytest.raises(ValueError, match="pass --root") as raised:
        cli.find_view_root("pilot")
    message = str(raised.value)
    assert f"--root {(repo / 'data').resolve()}" in message


def test_view_with_explicit_root_uses_that_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omni.data.viewer import app

    root = tmp_path / "explicit"
    _make_dataset(root, "detection", "custom")
    seen: list[tuple[Path, str, str | None, int]] = []

    def fake_serve(serve_root: Path, name: str, kind: str | None, port: int) -> int:
        seen.append((serve_root, name, kind, port))
        return 0

    monkeypatch.setattr(app, "serve", fake_serve)
    args = argparse.Namespace(data_command="view", root=root, name="custom", kind="detection", port=7861)
    assert cli.run(args) == 0
    assert seen == [(root, "custom", "detection", 7861)]
