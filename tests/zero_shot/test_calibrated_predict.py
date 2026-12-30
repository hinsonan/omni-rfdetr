"""Calibrated prompt inference in ``OmniRFDETR.predict``."""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from torch import nn

from omni.models.prompts import SIGLIP_MODEL, PromptSupport
from omni.models.rfdetr import OmniRFDETR
from omni.zero_shot.eval.eval import decode_query_scores

FEATURE_KEY = "seg-nano:576:test"


class _PredictStub(OmniRFDETR):
    """Minimal OmniRFDETR exposing only the prompt branch of ``predict``."""

    def __init__(self, boxes: torch.Tensor, scores: torch.Tensor) -> None:
        nn.Module.__init__(self)
        self.pred_boxes = boxes
        self.prompt_scores = scores
        self.prompt_logit_scale = None
        self.prompt_logit_bias = None

    def _prepare_image(self, image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
        """Return the PIL image and a placeholder normalized tensor."""
        return image, torch.zeros(3, 4, 4)

    def forward(
        self,
        images: torch.Tensor,
        *,
        tasks: tuple[str, ...] = ("det", "seg"),
        support: PromptSupport | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return fixed prompt outputs regardless of the input batch."""
        del images, tasks, support
        return {"pred_boxes": self.pred_boxes, "prompt_scores": self.prompt_scores}


def _support(space: str = "siglip2") -> PromptSupport:
    """Build a two-class prompt bank for threshold tests."""
    return PromptSupport(
        labels=("cat", "dog"),
        embeddings=torch.eye(2),
        space=space,
        feature_key=FEATURE_KEY,
        source=SIGLIP_MODEL if space == "siglip2" else "visual",
    )


def _outputs() -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized center-size boxes and raw cosine scores for three queries."""
    boxes = torch.tensor(
        [
            [
                [0.1, 0.1, 0.2, 0.2],
                [0.1, 0.1, 0.2, 0.2],
                [0.5, 0.5, 0.2, 0.2],
            ]
        ]
    )
    scores = torch.tensor([[[0.9, 0.1], [0.85, 0.2], [0.1, 0.8]]])
    return boxes, scores


def test_calibrated_predict_matches_evaluator_decode() -> None:
    boxes, scores = _outputs()
    model = _PredictStub(boxes, scores)
    model.set_prompt_calibration(0.5, -0.2)
    support = _support("siglip2")
    both = model.predict(
        Image.new("RGB", (100, 50)),
        tasks=("prompt_det",),
        support=support,
        prompt_threshold=0.5,
        prompt_top_k=5,
        prompt_nms_iou=0.5,
    )
    center, extent = boxes[0].split(2, dim=-1)
    normalized = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
    expected = decode_query_scores(
        normalized,
        (100, 50),
        scores[0],
        support.labels,
        threshold=0.5,
        nms_iou=0.5,
        top_k=5,
        logit_scale=0.5,
        logit_bias=-0.2,
    )
    assert torch.allclose(both["prompt_boxes"], expected["boxes"])
    assert torch.allclose(both["prompt_scores"], expected["scores"])
    assert both["prompt_labels"].tolist() == expected["labels"].tolist()
    assert all(0.0 < float(score) < 1.0 for score in both["prompt_scores"])


def test_predict_threshold_range_follows_calibration_mode() -> None:
    boxes, scores = _outputs()
    model = _PredictStub(boxes, scores)
    model.set_prompt_calibration(0.5, -0.2)
    image = Image.new("RGB", (100, 50))
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        model.predict(image, tasks=("prompt_det",), support=_support(), prompt_threshold=-0.5)

    raw_model = _PredictStub(boxes, scores)
    raw_output = raw_model.predict(
        image,
        tasks=("prompt_det",),
        support=_support("raw"),
        prompt_threshold=-0.5,
        prompt_nms_iou=0.5,
    )
    assert len(raw_output["prompt_scores"]) > 0
    assert float(raw_output["prompt_scores"].max()) <= 1.0

    calibrated_raw = _PredictStub(boxes, scores)
    calibrated_raw.set_prompt_calibration(0.5, -0.2)
    raw_support = calibrated_raw.predict(
        image,
        tasks=("prompt_det",),
        support=_support("raw"),
        prompt_threshold=-0.5,
        prompt_nms_iou=0.5,
    )
    assert torch.allclose(raw_support["prompt_scores"], raw_output["prompt_scores"])
    assert raw_support["prompt_labels"].tolist() == raw_output["prompt_labels"].tolist()


def test_set_prompt_calibration_rejects_non_finite_values() -> None:
    boxes, scores = _outputs()
    model = _PredictStub(boxes, scores)
    with pytest.raises(ValueError, match="finite"):
        model.set_prompt_calibration(float("nan"), 0.0)
