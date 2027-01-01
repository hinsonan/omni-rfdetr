"""Public model inference API: task validation, batching, labels and exports."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from factories import REPO_ROOT
from PIL import Image
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.models import format_predictions, label_names
from omni.models.prompts import SIGLIP_DIM, SIGLIP_MODEL, PromptSupport, prepare_text_support
from omni.models.rfdetr import OmniRFDETR


class _DetectorStub(OmniRFDETR):
    """Minimal OmniRFDETR exposing deterministic det/seg predictions."""

    def __init__(self, *, prompt_head: object | None = None) -> None:
        nn.Module.__init__(self)
        self.prompt_head = prompt_head
        self.depth_head = None
        self.prompt_logit_scale = None
        self.prompt_logit_bias = None
        self.class_names = ("person", "car")
        self.config = SimpleNamespace(resolution=4, num_classes=2)
        self.dual_resolution = False
        self.depth_resolution = 4
        self.means = (0.0, 0.0, 0.0)
        self.stds = (1.0, 1.0, 1.0)

    def _prepare_image(
        self, image: Image.Image | str | Path, *, resolution: int | None = None
    ) -> tuple[Image.Image, torch.Tensor]:
        """Return a deterministic PIL image and placeholder normalized tensor."""
        del resolution
        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert("RGB")
        else:
            image = image.convert("RGB")
        return image, torch.zeros(3, 4, 4)

    def forward(
        self,
        images: torch.Tensor,
        *,
        tasks: object = ("det", "seg"),
        support: PromptSupport | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return fixed detector outputs regardless of the request."""
        del tasks, support
        batch = images.shape[0]
        return {
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.4, 0.4]]] * batch),
            "pred_logits": torch.zeros(batch, 1, 2),
        }

    def postprocess(
        self,
        outputs: dict[str, torch.Tensor],
        sizes: torch.Tensor,
        score_threshold: float = 0.5,
    ) -> list[dict[str, torch.Tensor]]:
        """Return two fixed detections independent of the input image."""
        del outputs, sizes, score_threshold
        return [
            {
                "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
                "scores": torch.tensor([0.9, 0.2]),
                "labels": torch.tensor([1, 3]),
            }
        ]


def test_predict_rejects_unknown_tasks() -> None:
    model = _DetectorStub()
    image = Image.new("RGB", (8, 6))
    for tasks in ({"bogus"}, {"det", "bogus"}, ()):
        with pytest.raises(ValueError, match="Valid tasks: det, seg, depth, prompt_det, prompt_seg"):
            model.predict(image, tasks=tasks)


def test_predict_prompt_task_without_support_is_actionable() -> None:
    model = _DetectorStub(prompt_head=nn.Identity())
    with pytest.raises(ValueError) as raised:
        model.predict(Image.new("RGB", (8, 6)), tasks={"prompt_det"})
    message = str(raised.value)
    assert "support=prepare_text_support(bank.support(model), model.prompt_head)" in message
    assert "support=model.encode_support(images, boxes, labels)" in message
    assert "prompts=True" not in message


def test_predict_prompt_task_without_prompt_head_is_actionable() -> None:
    model = _DetectorStub(prompt_head=None)
    with pytest.raises(ValueError) as raised:
        model.predict(Image.new("RGB", (8, 6)), tasks={"prompt_seg"}, support=object())
    message = str(raised.value)
    assert "no prompt head" in message
    assert "prompts=True" not in message


def test_predict_batch_matches_single_predict(tmp_path: Path) -> None:
    model = _DetectorStub()
    first = Image.new("RGB", (10, 6), (1, 2, 3))
    second = Image.new("RGB", (20, 12), (4, 5, 6))
    image_path = tmp_path / "image.png"
    second.save(image_path)
    inputs: list[Image.Image | str | Path] = [first, str(image_path), image_path]
    expected = [model.predict(image) for image in inputs]
    actual = model.predict_batch(inputs)
    assert len(actual) == len(expected) == 3
    for single, batch in zip(expected, actual, strict=True):
        assert single.keys() == batch.keys()
        for key in single:
            assert torch.equal(single[key], batch[key]), key


def test_classes_property_and_label_helpers() -> None:
    model = _DetectorStub()
    assert model.classes == {0: "person", 1: "car"}
    assert label_names(torch.tensor([1, 0]), model.classes) == ["car", "person"]
    assert label_names([0, 1], ("cat", "dog")) == ["cat", "dog"]
    formatted = format_predictions(
        {
            "boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([1]),
        },
        model.classes,
    )
    assert formatted["label_names"] == ["car"]
    assert formatted["boxes"] == [[0.0, 0.0, 1.0, 1.0]]
    assert formatted["scores"] == pytest.approx([0.9])


def test_classes_property_maps_coco_category_ids() -> None:
    from rfdetr.assets.coco_classes import COCO_CLASS_NAMES

    model = _DetectorStub()
    model.class_names = tuple(COCO_CLASS_NAMES)
    model.config = SimpleNamespace(resolution=4, num_classes=90)
    mapping = model.classes
    assert len(mapping) == 80
    assert mapping[1] == "person"
    assert mapping[90] == "toothbrush"
    assert 12 not in mapping


def test_missing_bundle_error_includes_download_and_merge_hints(tmp_path: Path) -> None:
    from omni.models.bundle import load_model_bundle

    with pytest.raises(FileNotFoundError) as raised:
        load_model_bundle(tmp_path / "does-not-exist")
    message = str(raised.value)
    assert "hf download hinsonan/omni-rf-detr-nano --local-dir omni-rf-detr-nano" in message
    assert "hf download hinsonan/omni-rf-detr-large --local-dir omni-rf-detr-large" in message
    assert "omni model merge" in message


def test_import_has_no_torch_jit_future_warning() -> None:
    script = (
        "import warnings; "
        "warnings.simplefilter('error', FutureWarning); "
        "import omni.models.rfdetr; "
        "print('import-ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "import-ok" in completed.stdout


def test_public_exports_are_lazy_and_resolve() -> None:
    script = """
import sys
import omni
import omni.models
assert "torch" not in sys.modules, "importing omni or omni.models loaded torch eagerly"
from omni import DEFAULT_TEMPLATES, build_text_bank, format_predictions, label_names, prepare_text_support
from omni.models import (
    DEFAULT_TEMPLATES as models_templates,
    build_text_bank as models_build_text_bank,
    format_predictions as models_format_predictions,
    label_names as models_label_names,
    prepare_text_support as models_prepare_text_support,
)
assert DEFAULT_TEMPLATES == models_templates
assert build_text_bank is models_build_text_bank
assert prepare_text_support is models_prepare_text_support
assert label_names is models_label_names
assert format_predictions is models_format_predictions
print("exports-ok")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "exports-ok" in completed.stdout


def test_prepare_text_support_warns_without_prompt_head() -> None:
    embeddings = F.normalize(torch.ones(1, SIGLIP_DIM), dim=-1)
    support = PromptSupport(
        labels=("cat",),
        embeddings=embeddings,
        space="siglip2",
        feature_key="seg-nano:4:test",
        source=SIGLIP_MODEL,
    )
    with pytest.warns(UserWarning, match="no prompt head"):
        returned = prepare_text_support(support, None)
    assert returned is support
    assert not returned.prepared


def test_prepare_text_support_passes_visual_support_without_warning() -> None:
    support = PromptSupport(
        labels=("cat",),
        embeddings=F.normalize(torch.ones(1, SIGLIP_DIM), dim=-1),
        space="raw",
        feature_key="seg-nano:4:test",
        source="visual",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prepare_text_support(support, None) is support
