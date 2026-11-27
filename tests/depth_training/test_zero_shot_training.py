"""Zero-shot recipe, epoch planning and one-epoch run artifacts on CPU."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from factories import REPO_ROOT
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.core.optim import ModelEMA, WarmupCosine
from omni.prompts import SIGLIP_DIM, SIGLIP_MODEL, PromptHead, fingerprint
from omni.zero_shot.core.checkpoint import load_zero_shot_head
from omni.zero_shot.core.matching import match_queries
from omni.zero_shot.core.text import TextBank, load_text_bank
from omni.zero_shot.training.epoch import plan_epoch, train_epoch, validate_epoch
from omni.zero_shot.training.losses import focal_alignment_loss
from omni.zero_shot.training.recipe import ZeroShotHead, ZeroShotRecipe, load_recipe
from omni.zero_shot.training.train import train_zero_shot

QUERIES = 4
HISTORY_KEYS = {"epoch", "train_loss", "val_map50", "lr", "unmatched_gt", "matched_queries", "seconds"}


def _query_boxes(count: int) -> torch.Tensor:
    """Return deterministic normalized xyxy query boxes."""
    index = torch.arange(count, dtype=torch.float32)
    left = 0.05 + 0.05 * index
    return torch.stack(
        [left, torch.full_like(left, 0.2), left + 0.4, torch.full_like(left, 0.6)],
        dim=-1,
    ).clamp(0.0, 1.0)


def _text_bank(names: tuple[str, ...]) -> TextBank:
    """Build a deterministic synthetic text bank without loading SigLIP."""
    generator = torch.Generator().manual_seed(0)
    embeddings = F.normalize(torch.randn(len(names), SIGLIP_DIM, generator=generator), dim=-1)
    return TextBank(
        names=names,
        embeddings=embeddings,
        template="a photo of a {class}",
        model=SIGLIP_MODEL,
        sha256="0" * 64,
    )


def _sample(index: int) -> dict[str, object]:
    """Build one synthetic detection sample accepted by ``collate``."""
    boxes = _query_boxes(QUERIES)
    return {
        "image": torch.full((3, 32, 32), (index + 1) / 8.0),
        "boxes": boxes[:2].clone(),
        "labels": torch.tensor([0, 1]),
        "image_key": f"probe:{index}",
    }


def _recipe(**changes: object) -> ZeroShotRecipe:
    """Return a tiny single-epoch CPU recipe."""
    payload: dict[str, object] = {
        "epochs": 1,
        "batch_size": 2,
        "accumulation": 1,
        "workers": 0,
        "lr": 1e-2,
        "patience": 1,
        "val_fraction": 0.0,
    }
    payload.update(changes)
    return ZeroShotRecipe.from_dict(payload)


class _ProbeModel(nn.Module):
    """Stand-in with the attributes the zero-shot loop and checkpoint require."""

    def __init__(self, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(3, 3)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.prompt_head = PromptHead(dropout=dropout)
        self.means = (0.485, 0.456, 0.406)
        self.stds = (0.229, 0.224, 0.225)

    @torch.no_grad()
    def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic query boxes and pooled regions for the batch."""
        batch = images.shape[0]
        boxes = _query_boxes(QUERIES).to(images.device).unsqueeze(0).expand(batch, -1, -1)
        summary = images.mean(dim=(2, 3))
        pooled = torch.zeros(batch, QUERIES, 384, device=images.device, dtype=images.dtype)
        pooled[..., :3] = summary[:, None, :]
        pooled[..., 3] = torch.arange(QUERIES, device=images.device, dtype=images.dtype)[None, :]
        return boxes, pooled.reshape(batch * QUERIES, -1)


def _run_step(
    model: _ProbeModel,
    samples: list[dict[str, object]],
    accumulation: int,
    *,
    force_scale: float | None = None,
    device: torch.device | None = None,
    precision: str = "fp32",
) -> tuple[ZeroShotHead, ModelEMA]:
    """Run one SGD step on synthetic microbatches and return raw and EMA heads."""
    recipe = _recipe(batch_size=1, accumulation=accumulation)
    device = device or torch.device("cpu")
    model.to(device)
    head = ZeroShotHead(model.prompt_head)
    head.to(device)
    optimizer = torch.optim.SGD(head.parameters(), lr=recipe.lr)
    if force_scale is not None:
        def set_scale(*_args: object, **_kwargs: object) -> None:
            """Set an extreme log-scale immediately after the optimizer step."""
            with torch.no_grad():
                head.logit_scale.fill_(force_scale)

        optimizer.register_step_post_hook(set_scale)
    scheduler = WarmupCosine(optimizer, 1, recipe)
    ema = ModelEMA(head, 0.0)
    train_epoch(
        model, samples, _text_bank(("cat", "dog")), recipe, optimizer, scheduler,
        ema, torch.amp.GradScaler("cuda", init_scale=128.0, enabled=precision == "fp16"), device, precision,
        scale=head.logit_scale,
        bias=head.logit_bias,
    )
    return head, ema


class RecipeTest(unittest.TestCase):
    def test_defaults_round_trip_and_config_file_matches(self) -> None:
        recipe = ZeroShotRecipe()
        self.assertEqual(recipe.to_dict()["name"], "zsd-adapt")
        self.assertEqual(ZeroShotRecipe.from_dict(recipe.to_dict()), recipe)
        loaded = load_recipe(
            REPO_ROOT / "src/omni/zero_shot/training/configs/zsd-adapt.yaml"
        )
        self.assertEqual(loaded, recipe)

    def test_load_recipe_accepts_json_and_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.json"
            path.write_text(json.dumps({"epochs": 2}))
            self.assertEqual(load_recipe(path).epochs, 2)
        with self.assertRaises(ValueError):
            ZeroShotRecipe.from_dict({"unknown": 1})

    def test_template_only_payload_replaces_the_default_template_set(self) -> None:
        recipe = ZeroShotRecipe.from_dict({"template": "a custom photo of a {class}"})
        self.assertEqual(recipe.templates, ("a custom photo of a {class}",))

    def test_validation_rejects_bad_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _recipe(warmup_fraction=0.0)
        with self.assertRaises(ValueError):
            _recipe(match_iou=0.2, ignore_iou=0.3)
        with self.assertRaises(ValueError):
            _recipe(val_fraction=1.0)
        with self.assertRaises(ValueError):
            _recipe(proto_weight=-1.0)


class PlanTest(unittest.TestCase):
    def test_limits_and_accumulation_shape_the_epoch(self) -> None:
        plan = plan_epoch(list(range(10)), _recipe(limit_samples=6, limit_batches=2, accumulation=2), epochs=3)
        self.assertEqual(plan.samples, 6)
        self.assertEqual(plan.batches, 2)
        self.assertEqual(plan.steps, 3)


class TrainingTest(unittest.TestCase):
    def test_partial_accumulation_matches_average_for_identical_microbatches(self) -> None:
        torch.manual_seed(7)
        model = _ProbeModel()
        baseline, _ = _run_step(copy.deepcopy(model), [_sample(0)], 1)
        partial, _ = _run_step(copy.deepcopy(model), [_sample(0), _sample(0)], 4)
        full, _ = _run_step(copy.deepcopy(model), [_sample(0)] * 4, 4)
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(partial.state_dict()[name], value, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(full.state_dict()[name], value, atol=1e-7, rtol=1e-6)

    def test_full_accumulation_preserves_microbatch_normalization(self) -> None:
        torch.manual_seed(9)
        model = _ProbeModel()
        reference = copy.deepcopy(model)
        first = _sample(0)
        second = _sample(1)
        second["boxes"] = _query_boxes(QUERIES)[:1]
        second["labels"] = torch.tensor([0])
        samples = [first, second]
        actual, _ = _run_step(model, samples, 2)
        head = ZeroShotHead(reference.prompt_head)
        recipe = _recipe(batch_size=1, accumulation=2)
        optimizer = torch.optim.SGD(head.parameters(), lr=recipe.lr)
        WarmupCosine(optimizer, 1, recipe)
        text = _text_bank(("cat", "dog"))
        for sample in samples:
            image = sample["image"]
            boxes, pooled = reference.encode_queries(image.unsqueeze(0))
            scores = F.normalize(head.prompt_head(pooled), dim=-1) @ text.embeddings.T
            target, _ = match_queries(boxes[0], sample["boxes"], sample["labels"], 2)
            loss = focal_alignment_loss(head.logit_scale.exp() * scores, target, logit_bias=head.logit_bias).loss
            (loss / 2).backward()
        torch.nn.utils.clip_grad_norm_(tuple(head.parameters()), 1.0)
        optimizer.step()
        for name, value in head.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[name], value, atol=1e-7, rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for fp16 gradient scaling")
    def test_partial_accumulation_with_cuda_gradient_scaling(self) -> None:
        torch.manual_seed(8)
        model = _ProbeModel()
        original = model.prompt_head.adapter[0].weight.detach().clone()
        device = torch.device("cuda")
        baseline, _ = _run_step(copy.deepcopy(model), [_sample(0)], 1, device=device, precision="fp16")
        partial, _ = _run_step(
            copy.deepcopy(model), [_sample(0), _sample(0)], 4, device=device, precision="fp16"
        )
        self.assertFalse(torch.equal(baseline.prompt_head.adapter[0].weight.detach().cpu(), original))
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(partial.state_dict()[name], value, atol=2e-6, rtol=2e-5)

    def test_log_scale_is_clamped_before_ema(self) -> None:
        head, ema = _run_step(_ProbeModel(), [_sample(0)], 1, force_scale=100.0)
        self.assertAlmostEqual(float(head.logit_scale.detach()), math.log(100.0), places=5)
        torch.testing.assert_close(ema.state_dict()["logit_scale"], head.logit_scale.detach())
        self.assertTrue(torch.isfinite(ema.state_dict()["logit_scale"].exp()))

    def test_validation_scales_loss_without_changing_map(self) -> None:
        model = _ProbeModel()
        text = _text_bank(("cat", "dog"))
        recipe = _recipe(batch_size=1)
        data = [_sample(0)]
        with patch("omni.zero_shot.training.epoch.focal_alignment_loss", wraps=focal_alignment_loss) as loss:
            first = validate_epoch(model, data, text, recipe, torch.device("cpu"), "fp32", scale=torch.tensor(0.0))
            second = validate_epoch(model, data, text, recipe, torch.device("cpu"), "fp32", scale=torch.tensor(1.0))
        torch.testing.assert_close(loss.call_args_list[1].args[0], loss.call_args_list[0].args[0] * math.e)
        self.assertNotEqual(first.loss, second.loss)
        self.assertEqual(first.map50, second.map50)
        self.assertEqual(first.map50_95, second.map50_95)

    def test_training_validation_receives_ema_log_scale(self) -> None:
        scales: list[torch.Tensor] = []

        def capture(*args: object, **kwargs: object) -> object:
            """Record the installed validation log scale."""
            scales.append(kwargs["scale"].detach().clone())
            return validate_epoch(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch("omni.zero_shot.training.train.validate_epoch", side_effect=capture):
                train_zero_shot(
                    _ProbeModel(), [_sample(0)], [_sample(1)], _text_bank(("cat", "dog")),
                    _recipe(batch_size=1), output, device=torch.device("cpu"),
                )
            state = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
        self.assertEqual(len(scales), 1)
        torch.testing.assert_close(scales[0], state["ema"]["logit_scale"])

    def test_resume_uses_same_base_and_text_bank(self) -> None:
        model = _ProbeModel()
        text = _text_bank(("cat", "dog"))
        data = [_sample(0), _sample(1)]
        recipe = _recipe(batch_size=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_zero_shot(model, data, data, text, recipe, output, device=torch.device("cpu"))
            result = train_zero_shot(
                model, data, data, text, replace(recipe, epochs=2), output,
                device=torch.device("cpu"), resume=output,
            )
            self.assertEqual(len(result["history"]), 2)
            self.assertTrue(result["base_unchanged"])
            torch.testing.assert_close(load_text_bank(output / "text_bank.pt").embeddings, text.embeddings)

    def test_one_epoch_writes_auditable_artifacts(self) -> None:
        model = _ProbeModel()
        text = _text_bank(("cat", "dog"))
        before = fingerprint(model.base)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            result = train_zero_shot(
                model,
                [_sample(index) for index in range(4)],
                [_sample(index) for index in range(2)],
                text,
                _recipe(),
                output,
                device=torch.device("cpu"),
            )
            for name in ("recipe.json", "history.jsonl", "detection_head.pt", "training_state.pt", "text_bank.pt"):
                self.assertTrue((output / name).is_file(), name)
            rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["epoch"], 0)
            self.assertTrue(HISTORY_KEYS <= set(rows[0]))
            self.assertTrue(0.0 <= rows[0]["val_map50"] <= 1.0)
            self.assertTrue(result["base_unchanged"])
            self.assertEqual(result["base_fingerprint"], before)
            self.assertEqual(fingerprint(model.base), before)

            payload = torch.load(output / "detection_head.pt", map_location="cpu", weights_only=True)
            self.assertEqual(payload["schema"], 2)
            self.assertEqual(payload["kind"], "omni-zero-shot-head")
            self.assertEqual(payload["variant"], "seg-nano")
            self.assertEqual(payload["training_status"], "trained")
            self.assertEqual(set(payload["text"]), {"model", "template", "dim"})
            self.assertIn("adapter.0.weight", payload["adapter_state_dict"])
            self.assertEqual(
                payload["metadata"]["best_val_map50"],
                result["best_val_map50"],
            )

            state = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertIn("prompt_head.adapter.0.weight", state["head"])
            self.assertIn("logit_scale", state["head"])
            self.assertIn("logit_bias", state["head"])
            self.assertIn("logit_bias", payload)

            loaded = load_zero_shot_head(model, output / "detection_head.pt")
            self.assertEqual(loaded["training_status"], "trained")
            self.assertEqual(loaded["text"]["dim"], SIGLIP_DIM)
            self.assertAlmostEqual(loaded["logit_bias"], payload["logit_bias"], places=6)
            self.assertEqual(load_text_bank(output / "text_bank.pt").names, text.names)

            # Legacy checkpoint without logit_bias loads with 0.0 default.
            legacy_path = output / "legacy_head.pt"
            legacy_payload = {key: value for key, value in payload.items() if key != "logit_bias"}
            torch.save(legacy_payload, legacy_path)
            legacy_loaded = load_zero_shot_head(model, legacy_path)
            self.assertEqual(legacy_loaded["logit_bias"], 0.0)

    def test_resume_restores_ema_updates_and_context_gt_supervision(self) -> None:
        class _ContextProbeModel(_ProbeModel):
            def __init__(self) -> None:
                super().__init__(dropout=0.0)
                self.context_calls = 0

            @torch.no_grad()
            def encode_queries_with_context(
                self, images: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                self.context_calls += 1
                batch = images.shape[0]
                boxes, pooled = self.encode_queries(images)
                queries = torch.ones(batch * QUERIES, 256, device=images.device, dtype=images.dtype)
                feature_map = torch.ones(batch, 384, 8, 8, device=images.device, dtype=images.dtype)
                return boxes, pooled, queries, feature_map

        model = _ContextProbeModel()
        text = _text_bank(("cat", "dog"))
        data = [_sample(0), _sample(1)]
        recipe = _recipe(batch_size=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_zero_shot(model, data, data, text, recipe, output, device=torch.device("cpu"))
            state1 = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state1["ema_updates"], 2)
            self.assertGreater(model.context_calls, 0)
            train_zero_shot(
                model, data, data, text, replace(recipe, epochs=2), output,
                device=torch.device("cpu"), resume=output,
            )
            state2 = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state2["ema_updates"], 4)


if __name__ == "__main__":
    unittest.main()
