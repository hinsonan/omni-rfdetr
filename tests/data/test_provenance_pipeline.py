"""End-to-end CPU tests for staging, QA/dedupe and provenance-tracked HF shard additions."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path
from types import ModuleType

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(filename: str) -> ModuleType:
    """Import a script from ``scripts/`` by file path."""
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(f"_test_prov_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_rgb(path: Path, size: tuple[int, int], color: tuple[int, int, int], *, gradient: bool = False) -> str:
    """Write a deterministic JPEG image and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color)
    if gradient:
        px = image.load()
        assert px is not None
        for y in range(size[1]):
            for x in range(size[0]):
                px[x, y] = ((x * 3 + color[0]) % 256, (y * 5 + color[1]) % 256, ((x + y) * 2 + color[2]) % 256)
    image.save(path, format="JPEG", quality=95)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stage_qa_and_add_to_with_provenance_round_trips(tmp_path: Path) -> None:
    """Selections stage into images/<source>/..., QA drops leaks/dupes, and --add-to records provenance."""
    upload = _load("upload_depth.py")
    extract = _load("extract_dataset.py")
    stage = _load("stage_batch.py")
    qa = _load("qa_batch.py")

    # 1. Existing images-only pack (simulating the published COCO HF pack).
    base_images = tmp_path / "base_images"
    dup_bytes_path = base_images / "train2017" / "000000000001.jpg"
    _write_rgb(dup_bytes_path, (96, 96), (10, 20, 30), gradient=True)
    pack = tmp_path / "hf_pack"
    assert (
        upload.main(
            [
                "--images",
                str(base_images),
                "--without-cache",
                "--repo-id",
                "user/omni-depth-images",
                "--no-upload",
                "--out",
                str(pack),
            ]
        )
        == 0
    )

    # 2. Held-out benchmark manifest (1 image).
    data_root = tmp_path / "omni_root"
    bench_img = data_root / "raw/nyuv2/test/bench0.jpg"
    bench_sha = _write_rgb(bench_img, (128, 96), (200, 100, 50), gradient=True)
    bench_manifest = data_root / "selections/nyuv2/eval-full/manifest.json"
    bench_manifest.parent.mkdir(parents=True, exist_ok=True)
    bench_manifest.write_text(
        json.dumps(
            {
                "dataset": "nyuv2",
                "samples": [
                    {
                        "id": "bench0",
                        "status": "complete",
                        "assets": [
                            {
                                "path": "raw/nyuv2/test/bench0.jpg",
                                "sha256": bench_sha,
                                "bytes": bench_img.stat().st_size,
                            }
                        ],
                    }
                ],
            }
        )
    )

    # 3. Completed selection manifest with: 2 good images, 1 exact pack duplicate, 1 benchmark match, 1 tiny image.
    good1 = data_root / "raw/hypersim/v1/ai_001/frame_0001.jpg"
    good1_sha = _write_rgb(good1, (128, 96), (40, 180, 90), gradient=True)
    good2 = data_root / "raw/hypersim/v1/ai_002/frame_0002.jpg"
    good2_sha = _write_rgb(good2, (96, 128), (180, 40, 210), gradient=True)
    pack_dup = data_root / "raw/hypersim/v1/ai_003/dup.jpg"
    pack_dup.parent.mkdir(parents=True, exist_ok=True)
    pack_dup.write_bytes(dup_bytes_path.read_bytes())
    pack_dup_sha = hashlib.sha256(pack_dup.read_bytes()).hexdigest()
    bench_leak = data_root / "raw/hypersim/v1/ai_004/leak.jpg"
    bench_leak.parent.mkdir(parents=True, exist_ok=True)
    bench_leak.write_bytes(bench_img.read_bytes())
    tiny = data_root / "raw/hypersim/v1/ai_005/tiny.jpg"
    tiny_sha = _write_rgb(tiny, (16, 16), (90, 90, 90))

    def _sample(sid: str, gid: str, rel: str, sha: str, path: Path) -> dict[str, object]:
        return {
            "id": sid,
            "group_id": gid,
            "status": "complete",
            "url": f"https://hypersim.test/{gid}.zip#{path.name}",
            "image": {
                "license": "CC-BY-SA-3.0",
                "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
            },
            "assets": [{"path": rel, "sha256": sha, "bytes": path.stat().st_size}],
        }

    selection = data_root / "selections/hypersim/hs-01/manifest.json"
    selection.parent.mkdir(parents=True, exist_ok=True)
    selection.write_text(
        json.dumps(
            {
                "dataset": "hypersim",
                "version": "v1",
                "samples": [
                    _sample("ai_001/frame_0001", "ai_001", "raw/hypersim/v1/ai_001/frame_0001.jpg", good1_sha, good1),
                    _sample("ai_002/frame_0002", "ai_002", "raw/hypersim/v1/ai_002/frame_0002.jpg", good2_sha, good2),
                    _sample("ai_003/dup", "ai_003", "raw/hypersim/v1/ai_003/dup.jpg", pack_dup_sha, pack_dup),
                    _sample("ai_004/leak", "ai_004", "raw/hypersim/v1/ai_004/leak.jpg", bench_sha, bench_leak),
                    _sample("ai_005/tiny", "ai_005", "raw/hypersim/v1/ai_005/tiny.jpg", tiny_sha, tiny),
                ],
            }
        )
    )

    # 4. Stage batch.
    staged = tmp_path / "staged/20261211-hypersim-01"
    assert (
        stage.main(["--selection", str(selection), "--batch", "20261211-hypersim-01", "--out", str(staged)]) == 0
    )
    assert (staged / "provenance.jsonl").is_file()

    # 5. QA gate removes pack duplicate, benchmark leak and tiny image.
    assert (
        qa.main(
            [
                "--stage",
                str(staged),
                "--pack",
                str(pack),
                "--benchmark",
                str(bench_manifest),
                "--min-side",
                "64",
            ]
        )
        == 0
    )
    qa_report = json.loads((staged / "qa.json").read_text())
    assert qa_report["kept_rows"] == 2
    assert qa_report["drop_counts"]["duplicate_in_pack"] == 1
    assert qa_report["drop_counts"]["benchmark_exact_match"] == 1
    assert qa_report["drop_counts"]["too_small"] == 1

    # 6. Append staged batch to the existing HF pack with provenance tracking.
    assert (
        upload.main(
            [
                "--images",
                str(staged / "images"),
                "--add-to",
                str(pack),
                "--without-cache",
                "--provenance",
                str(staged / "provenance.jsonl"),
                "--no-upload",
            ]
        )
        == 0
    )

    manifest = json.loads((pack / "manifest.json").read_text())
    assert manifest["dataset_files"] == 3
    addition = manifest["additions"][-1]
    assert addition["batch"] == "20261211-hypersim-01"
    assert addition["provenance"] == "provenance/20261211-hypersim-01.jsonl"
    assert addition["sources"]["hypersim"]["files"] == 2

    ledger_rows = [
        json.loads(line)
        for line in (pack / "provenance/20261211-hypersim-01.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(ledger_rows) == 2
    assert all(r["shard"] == "shard-0002.tar" and r["member"].startswith("images/hypersim/") for r in ledger_rows)

    prov_index = json.loads((pack / "provenance/index.json").read_text())
    assert prov_index["sources"]["hypersim"]["files"] == 2
    assert "CC-BY-SA-3.0" in prov_index["sources"]["hypersim"]["licenses"]

    card = (pack / "README.md").read_text()
    assert "## Provenance" in card
    assert "`hypersim`" in card

    # 7. Extract and verify all 3 images (original + 2 new hypersim images under images/hypersim/...).
    restored = tmp_path / "restored"
    assert extract.main(["--manifest", str(pack / "manifest.json"), "--output", str(restored)]) == 0
    with tarfile.open(pack / "shard-0002.tar") as archive:
        names = sorted(archive.getnames())
    assert all(name.startswith("images/hypersim/") for name in names)
    assert (restored / "images/train2017/000000000001.jpg").is_file()
    for name in names:
        assert (restored / name).is_file()
