"""Provenance snapshots, dataset links and public path sanitization."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from omni.models.provenance import collect_provenance, sanitize_public


def test_sanitize_public_removes_absolute_local_paths() -> None:
    value = {
        "path": "/home/user/private/dataset.json",
        "cache": "/workspace/images.cache",
        "command": "omni train detect --dataset /home/user/data/dataset.json --image relative.jpg",
        "line": "/home/user/venv/bin/omni train depth --images /workspace/images --output run-dir",
        "url": "https://huggingface.co/datasets/x/y",
    }
    cleaned = sanitize_public(value)
    text = json.dumps(cleaned)
    assert "/home/user" not in text
    assert "/workspace" not in text
    assert "dataset.json" in text
    assert "https://huggingface.co/datasets/x/y" in cleaned["url"]
    assert cleaned["line"].startswith("omni train depth")
    assert "run-dir" in cleaned["line"]


def test_collect_provenance_snapshots_prompt_dataset_and_eval(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "lvis-v1-ovd-benchmark"
    dataset_dir.mkdir()
    dataset = {
        "name": "lvis-v1-ovd-benchmark",
        "protocol": "zsd",
        "counts": {"train": 97353, "valid": 1987, "test": 19809},
        "sources": {"train": {"dataset": "lvis", "selection": "lvis/v1-train-full"}},
    }
    (dataset_dir / "dataset.json").write_text(json.dumps(dataset))
    (dataset_dir / "classes.json").write_text(json.dumps({"base": ["person", "car"], "novel": ["zebra"]}))
    (dataset_dir / "DATACARD.md").write_text("# Dataset Card: lvis-v1-ovd-benchmark\n")

    checkpoint = tmp_path / "best_model.pt"
    torch.save(
        {
            "schema": 2,
            "kind": "omni-zero-shot-head",
            "variant": "seg-large",
            "training_status": "trained",
            "base_fingerprint": "abc",
            "resolution": 504,
            "logit_scale": 3.2,
            "logit_bias": -4.5,
            "text": {"model": "google/siglip2-base-patch16-224", "template": "a photo of a {class}", "dim": 768},
            "metadata": {
                "epoch": 15,
                "recipe": {"epochs": 20, "lr": 0.001, "templates": ["a photo of a {class}"]},
                "provenance": {
                    "dataset": {
                        "name": "lvis-v1-ovd-benchmark",
                        "path": str(dataset_dir / "dataset.json"),
                        "sha256": "f" * 64,
                        "protocol": "zsd",
                    },
                    "class_split": {"path": str(dataset_dir / "classes.json"), "base_classes": 2},
                    "text_bank": {"model": "google/siglip2-base-patch16-224", "classes": 2},
                },
            },
        },
        checkpoint,
    )
    eval_dir = tmp_path / "eval-zsd"
    eval_dir.mkdir()
    (eval_dir / "summary.json").write_text(
        json.dumps({"benchmarks": {"novel": {"mAP50": 0.25, "mAP50_95": 0.19, "num_images": 10, "num_gt": 20}}})
    )
    (eval_dir / "protocol.json").write_text(json.dumps({"mode": "zsd", "root": str(tmp_path)}))
    index, files = collect_provenance(
        prompt_checkpoint=checkpoint,
        prompt_evals=[eval_dir],
        dataset_links={"lvis": "https://huggingface.co/datasets/hinsonan/lvis"},
    )
    text = json.dumps(index) + "".join(payload.decode() for payload in files.values())
    assert str(tmp_path) not in text
    assert index["training"]["prompt"]["metadata"]["epoch"] == 15
    record = index["datasets"][0]
    assert record["name"] == "lvis-v1-ovd-benchmark"
    assert record["summary"]["counts"]["train"] == 97353
    assert record["summary"]["classes"] == {
        "base": 2,
        "novel": 1,
        "base_preview": ["person", "car"],
        "novel_preview": ["zebra"],
    }
    urls = {link["url"] for link in record["links"]}
    assert "https://huggingface.co/datasets/hinsonan/lvis" in urls
    assert "https://www.lvisdataset.org/?p=dataset" in urls
    assert "provenance/datasets/prompt/lvis-v1-ovd-benchmark/DATACARD.md" in files
    assert "provenance/datasets/prompt/lvis-v1-ovd-benchmark/classes.json" in files
    evaluation = index["evaluations"][0]
    assert evaluation["name"] == "eval-zsd"
    assert evaluation["summary"]["benchmarks"]["novel"]["mAP50"] == 0.25
    assert "provenance/evaluations/prompt/eval-zsd/summary.json" in files
    assert "provenance/evaluations/prompt/eval-zsd/protocol.json" in files


def test_collect_provenance_handles_depth_image_directory(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best_model.pt"
    torch.save(
        {
            "schema": 1,
            "kind": "omni-depth-head",
            "variant": "seg-large",
            "training_status": "trained",
            "base_fingerprint": "abc",
            "head_architecture": {"adapters": True},
            "metadata": {
                "epoch": 10,
                "recipe": {"epochs": 20},
                "provenance": {
                    "images": {
                        "root": "/workspace/extract/images",
                        "cache": "/workspace/images.cache",
                        "counts": {"train": 205455, "valid": 10815},
                        "teacher": {"revision": "rev123", "precision": "bf16"},
                        "train_txt_sha256": "a" * 64,
                    },
                    "variant": "seg-large",
                    "head": {"depth_adapters": True},
                },
            },
        },
        checkpoint,
    )
    index, files = collect_provenance(
        depth_checkpoint=checkpoint,
        dataset_links={"depth": "https://huggingface.co/datasets/hinsonan/omni-depth-coco"},
    )
    record = index["datasets"][0]
    assert record["name"] == "depth-training-images"
    assert record["summary"]["counts"]["train"] == 205455
    assert str(index).find("/workspace") == -1
    urls = {link["url"] for link in record["links"]}
    assert "https://huggingface.co/datasets/hinsonan/omni-depth-coco" in urls
    assert any("huggingface.co/depth-anything/DA3MONO-LARGE" in url for url in urls)
    assert "provenance/datasets/depth/depth-training-images/summary.json" in files
