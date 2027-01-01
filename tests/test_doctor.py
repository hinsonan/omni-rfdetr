"""Tests for the model-free ``omni doctor`` environment checks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from factories import REPO_ROOT

from omni import doctor, main

SRC = REPO_ROOT / "src"

_HELP_SCRIPT = """
import runpy, sys
sys.argv = ["omni", *sys.argv[1:]]
try:
    runpy.run_module("omni", run_name="__main__")
finally:
    print("torch_imported=" + str("torch" in sys.modules), file=sys.stderr)
"""


def _stub_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    missing: set[str] | None = None,
    cuda: tuple[bool, str] = (True, "1 device(s): Fake GPU; fp16=True bf16=True"),
    free: int = 100 * 1024**3,
) -> None:
    absent = missing or set()
    monkeypatch.setattr(doctor, "_installed", lambda module: module not in absent)
    monkeypatch.setattr(doctor, "_version", lambda distribution: "1.0.0")
    monkeypatch.setattr(doctor, "_probe_cuda", lambda: cuda)
    monkeypatch.setattr(doctor, "_disk_free", lambda path: free)


def _write_bundle(root: Path, content: bytes = b"weights") -> Path:
    root.mkdir(parents=True)
    (root / "weights.bin").write_bytes(content)
    document = {
        "schema": 1,
        "kind": "omni-model-bundle",
        "name": "tiny",
        "files": [
            {
                "path": "weights.bin",
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
    }
    (root / "model.json").write_text(json.dumps(document))
    return root


def test_doctor_help_is_model_free() -> None:
    completed = subprocess.run(
        [sys.executable, "-c", _HELP_SCRIPT, "doctor", "--help"],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--bundle" in completed.stdout
    assert "--data-root" in completed.stdout
    assert "torch_imported=False" in completed.stderr


def test_python_check_accepts_supported_and_rejects_old_versions() -> None:
    assert doctor._python_check((3, 10)).status == "pass"  # noqa: SLF001
    assert doctor._python_check((3, 11, 2)).status == "pass"  # noqa: SLF001
    old = doctor._python_check((3, 9, 18))  # noqa: SLF001
    assert old.status == "fail"
    assert "3.10" in old.detail


def test_probe_cuda_reports_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_installed", lambda module: False)
    available, detail = doctor._probe_cuda()  # noqa: SLF001
    assert available is False
    assert "torch" in detail


def test_doctor_passes_with_complete_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch)
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OMNI_DATA_HOME", str(root))
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "PASS python:" in output
    assert "PASS required imports: torch 1.0.0, torchvision 1.0.0, rfdetr 1.0.0" in output
    assert "PASS cuda:" in output
    assert "PASS data root: OMNI_DATA_HOME:" in output
    assert "PASS disk space:" in output
    assert "Summary: " in output
    assert "0 failed" in output


def test_cuda_unavailable_is_a_warning_not_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch, cuda=(False, "CUDA is not available"))
    monkeypatch.setenv("OMNI_DATA_HOME", str(tmp_path))
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "WARN cuda: CUDA is not available" in output


def test_missing_required_import_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch, missing={"torch"})
    monkeypatch.setenv("OMNI_DATA_HOME", str(tmp_path))
    assert main(["doctor"]) == 1
    output = capsys.readouterr().out
    assert "FAIL required imports: missing torch" in output
    assert "1 failed" in output


def test_missing_optional_extra_warns_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch, missing={"gradio"})
    monkeypatch.setenv("OMNI_DATA_HOME", str(tmp_path))
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "WARN extra 'viewer': missing gradio; install with pip install -e '.[viewer]'" in output


def test_missing_data_root_warns_without_creating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch)
    root = tmp_path / "fresh"
    monkeypatch.setenv("OMNI_DATA_HOME", str(root))
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "WARN data root:" in output
    assert not root.exists()


def test_data_root_flag_overrides_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch)
    env_root = tmp_path / "env"
    env_root.mkdir()
    flag_root = tmp_path / "flag"
    flag_root.mkdir()
    monkeypatch.setenv("OMNI_DATA_HOME", str(env_root))
    assert main(["doctor", "--data-root", str(flag_root)]) == 0
    output = capsys.readouterr().out
    assert f"PASS data root: --data-root: {flag_root.resolve()}" in output


def test_disk_check_thresholds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for free, status in ((100 * 1024**3, "pass"), (5 * 1024**3, "warn"), (512 * 1024**2, "fail")):
        monkeypatch.setattr(doctor, "_disk_free", lambda path, value=free: value)
        assert doctor._disk_check(tmp_path).status == status  # noqa: SLF001


def test_bundle_check_verifies_files_and_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_environment(monkeypatch)
    monkeypatch.setenv("OMNI_DATA_HOME", str(tmp_path))
    bundle = _write_bundle(tmp_path / "bundle")
    assert main(["doctor", "--bundle", str(bundle)]) == 0
    assert "PASS model bundle: tiny: 1 file(s) verified" in capsys.readouterr().out
    (bundle / "weights.bin").write_bytes(b"changed")
    assert main(["doctor", "--bundle", str(bundle)]) == 1
    assert "FAIL model bundle:" in capsys.readouterr().out


def test_bundle_check_fails_for_missing_manifest(tmp_path: Path) -> None:
    result = doctor._bundle_check(tmp_path / "absent")  # noqa: SLF001
    assert result.status == "fail"
    assert "not found" in result.detail.lower()
