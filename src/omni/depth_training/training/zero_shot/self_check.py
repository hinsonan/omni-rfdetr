"""Synthetic checks for the zero-shot adaptation loop.

No RF-DETR checkpoint, dataset download or benchmark image is used. These probes
verify wiring and invariants: the focal loss prefers aligned logits, matching
finds positives, and one epoch writes every documented artifact.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.depth_training.core.zero_shot_checkpoint import load_zero_shot_head
from omni.depth_training.training.zero_shot.losses import focal_alignment_loss
from omni.depth_training.training.zero_shot.matching import match_queries
from omni.depth_training.training.zero_shot.recipe import ZeroShotRecipe
from omni.depth_training.training.zero_shot.text import TextBank, load_text_bank
from omni.depth_training.training.zero_shot.train import train_zero_shot
from omni.prompts import SIGLIP_DIM, SIGLIP_MODEL, PromptHead

#: Query count returned by the probe detector.
_QUERIES = 4

#: History keys every epoch row must carry.
_HISTORY_KEYS = {"epoch", "train_loss", "val_map50", "lr", "unmatched_gt", "matched_queries", "seconds"}


def self_check() -> int:
    """Return 0 when loss, matching, checkpoint and loop wiring behave."""
    _loss_probe()
    _matching_probe()
    _loop_probe()
    print("self-check passed: focal alignment, greedy matching and one-epoch artifacts.")
    print("This probes optimization wiring. It is not a zero-shot benchmark score.")
    return 0


def _loss_probe() -> None:
    """Require aligned logits to score lower than their reversal.

    Raises:
        RuntimeError: If the loss ordering or the positive/negative counts are wrong.
    """
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    aligned = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [-5.0, -5.0]])
    result = focal_alignment_loss(aligned, target)
    reversed_result = focal_alignment_loss(-aligned, target)
    if not result.loss < reversed_result.loss:
        raise RuntimeError("Focal loss did not prefer aligned logits.")
    if result.positives != 2 or result.negatives != 4:
        raise RuntimeError("Focal loss counted the wrong target entries.")
    ignored = target.clone()
    ignored[2, 0] = -1.0
    first = focal_alignment_loss(aligned, ignored)
    second = focal_alignment_loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0], [50.0, -5.0]]), ignored)
    if not torch.equal(first.loss, second.loss):
        raise RuntimeError("Ignore targets contributed to the loss.")


def _matching_probe() -> None:
    """Require exact query/ground-truth overlap to produce positive targets.

    Raises:
        RuntimeError: If no query is matched or the target layout is wrong.
    """
    boxes = _query_boxes(_QUERIES)
    target, stats = match_queries(boxes, boxes[:2], torch.tensor([0, 1]), 2)
    if stats["matched_queries"] != 2 or stats["unmatched_gt"] != 0:
        raise RuntimeError(f"Greedy matching found {stats['matched_queries']} of 2 queries.")
    if tuple(target.shape) != (_QUERIES, 2) or float(target[:2].sum()) != 2.0:
        raise RuntimeError("Greedy matching produced malformed positive targets.")


def _loop_probe() -> None:
    """Train the probe for one epoch and verify the run artifacts.

    Raises:
        RuntimeError: If an artifact, history key, checkpoint or fingerprint is wrong.
    """
    model = _ProbeModel()
    text = _probe_text(("cat", "dog"))
    boxes = _query_boxes(_QUERIES)
    train_rows = [_sample(index, boxes[:2], torch.tensor([0, 1])) for index in range(4)]
    val_rows = [_sample(index, boxes[:2], torch.tensor([0, 1])) for index in range(2)]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "run"
        result = train_zero_shot(
            model,
            train_rows,
            val_rows,
            text,
            _probe_recipe(),
            output,
            device=torch.device("cpu"),
        )
        _check_artifacts(model, text, output, result)


def _check_artifacts(model: nn.Module, text: TextBank, output: Path, result: dict[str, object]) -> None:
    """Require the one-epoch run to leave every documented artifact.

    Args:
        model: Probe module the checkpoint is loaded back into.
        text: Text bank written with the run.
        output: Run directory holding the artifacts.
        result: Return value of ``train_zero_shot``.

    Raises:
        RuntimeError: If a file, history key, status or fingerprint is wrong.
    """
    expected = ("recipe.json", "history.jsonl", "detection_head.pt", "training_state.pt", "text_bank.pt")
    missing = [name for name in expected if not (output / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing run artifacts: {missing}.")
    rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines() if line.strip()]
    if not rows or not _HISTORY_KEYS <= set(rows[0]):
        raise RuntimeError("history.jsonl is missing documented keys.")
    loaded = load_zero_shot_head(model, output / "detection_head.pt")
    if loaded["training_status"] != "trained":
        raise RuntimeError("Checkpoint roundtrip did not record a trained adapter.")
    if load_text_bank(output / "text_bank.pt").names != text.names:
        raise RuntimeError("Saved text bank does not match the training bank.")
    if not result["base_unchanged"]:
        raise RuntimeError("Probe base fingerprint changed.")


def _probe_recipe() -> ZeroShotRecipe:
    """Return a tiny single-epoch CPU recipe.

    Returns:
        The recipe used by ``_loop_probe``.
    """
    return ZeroShotRecipe.from_dict(
        {
            "epochs": 1,
            "batch_size": 2,
            "accumulation": 1,
            "workers": 0,
            "lr": 1e-2,
            "patience": 1,
            "val_fraction": 0.0,
        }
    )


def _probe_text(names: tuple[str, ...]) -> TextBank:
    """Build a deterministic synthetic bank without loading SigLIP.

    Args:
        names: Ordered class names.

    Returns:
        A float32 bank with one normalized vector per class.
    """
    generator = torch.Generator().manual_seed(0)
    embeddings = F.normalize(torch.randn(len(names), SIGLIP_DIM, generator=generator), dim=-1)
    return TextBank(
        names=names,
        embeddings=embeddings,
        template="a photo of a {class}",
        model=SIGLIP_MODEL,
        sha256="0" * 64,
    )


def _query_boxes(count: int) -> torch.Tensor:
    """Return deterministic normalized xyxy query boxes for the probe detector.

    Args:
        count: Number of query boxes.

    Returns:
        A ``[count, 4]`` float32 tensor clamped to ``[0, 1]``.
    """
    index = torch.arange(count, dtype=torch.float32)
    left = 0.05 + 0.05 * index
    return torch.stack(
        [left, torch.full_like(left, 0.2), left + 0.4, torch.full_like(left, 0.6)],
        dim=-1,
    ).clamp(0.0, 1.0)


def _sample(index: int, boxes: torch.Tensor, labels: torch.Tensor) -> dict[str, object]:
    """Build one synthetic detection sample with prebuilt tensors.

    Args:
        index: Sample number; shifts the constant image value.
        boxes: Normalized xyxy ground-truth boxes.
        labels: Integer class labels aligned with ``boxes``.

    Returns:
        A sample dict accepted by ``collate`` and the epoch loop.
    """
    value = (index + 1) / 8.0
    image = torch.full((3, 32, 32), value, dtype=torch.float32)
    return {"image": image, "boxes": boxes.clone(), "labels": labels.clone(), "image_key": f"probe:{index}"}


class _ProbeModel(nn.Module):
    """Stand-in exposing the attributes the zero-shot loop and checkpoint require."""

    def __init__(self) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(3, 3)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.prompt_head = PromptHead()
        self.means = (0.485, 0.456, 0.406)
        self.stds = (0.229, 0.224, 0.225)

    @torch.no_grad()
    def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic query boxes and pooled regions for the batch.

        Args:
            images: Normalized ``[B,3,H,W]`` probe batch.

        Returns:
            ``[B,Q,4]`` normalized boxes and ``[B*Q,384]`` pooled regions.
        """
        batch = images.shape[0]
        boxes = _query_boxes(_QUERIES).to(images.device).unsqueeze(0).expand(batch, -1, -1)
        summary = images.mean(dim=(2, 3))
        pooled = torch.zeros(batch, _QUERIES, 384, device=images.device, dtype=images.dtype)
        pooled[..., :3] = summary[:, None, :]
        pooled[..., 3] = torch.arange(_QUERIES, device=images.device, dtype=images.dtype)[None, :]
        return boxes, pooled.reshape(batch * _QUERIES, -1)
