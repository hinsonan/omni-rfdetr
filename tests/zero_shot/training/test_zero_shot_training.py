"""Zero-shot recipe, epoch planning and one-epoch run artifacts on CPU."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from factories import (
    QUERIES,
    REPO_ROOT,
    ZeroShotProbeModel,
    query_boxes,
    zero_shot_recipe,
    zero_shot_sample,
    zero_shot_text_bank,
)
from torch.nn import functional as F  # noqa: N812

from omni.core.optim import ModelEMA, WarmupCosine
from omni.core.runtime import fingerprint
from omni.models.prompts import SIGLIP_DIM
from omni.zero_shot.core.checkpoint import load_zero_shot_head
from omni.zero_shot.core.matching import match_queries
from omni.zero_shot.core.text import load_text_bank
from omni.zero_shot.training.epoch import plan_epoch, train_epoch, validate_epoch
from omni.zero_shot.training.losses import focal_alignment_loss
from omni.zero_shot.training.recipe import ZeroShotHead, ZeroShotRecipe, load_recipe
from omni.zero_shot.training.train import train_zero_shot

HISTORY_KEYS = {"epoch", "train_loss", "val_map50", "lr", "unmatched_gt", "matched_queries", "seconds"}
CPU = torch.device("cpu")


class _ContextProbeModel(ZeroShotProbeModel):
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


def _run_step(
    model: ZeroShotProbeModel,
    samples: list[dict[str, object]],
    accumulation: int,
    *,
    force_scale: float | None = None,
    device: torch.device = CPU,
    precision: str = "fp32",
) -> tuple[ZeroShotHead, ModelEMA]:
    """Run one SGD step on synthetic microbatches and return raw and EMA heads."""
    recipe = zero_shot_recipe(batch_size=1, accumulation=accumulation)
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
        model, samples, zero_shot_text_bank(("cat", "dog")), recipe, optimizer, scheduler,
        ema, torch.amp.GradScaler("cuda", init_scale=128.0, enabled=precision == "fp16"), device, precision,
        scale=head.logit_scale,
        bias=head.logit_bias,
    )
    return head, ema


def _fit(
    model: ZeroShotProbeModel,
    output: Path,
    train: list[dict[str, object]],
    valid: list[dict[str, object]],
    recipe: ZeroShotRecipe | None = None,
    resume: Path | None = None,
) -> dict:
    """Train the zero-shot head on CPU against the shared two-class text bank."""
    recipe = recipe if recipe is not None else zero_shot_recipe(batch_size=1)
    return train_zero_shot(
        model, train, valid, zero_shot_text_bank(("cat", "dog")), recipe, output, device=CPU, resume=resume
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for fp16 gradient scaling")
def test_partial_accumulation_with_cuda_gradient_scaling() -> None:
    torch.manual_seed(8)
    model = ZeroShotProbeModel()
    original = model.prompt_head.adapter[0].weight.detach().clone()
    device = torch.device("cuda")
    baseline, _ = _run_step(copy.deepcopy(model), [zero_shot_sample(0)], 1, device=device, precision="fp16")
    partial, _ = _run_step(
        copy.deepcopy(model), [zero_shot_sample(0), zero_shot_sample(0)], 4, device=device, precision="fp16"
    )
    assert not torch.equal(baseline.prompt_head.adapter[0].weight.detach().cpu(), original)
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(partial.state_dict()[name], value, atol=2e-6, rtol=2e-5)


def test_defaults_round_trip_and_config_file_matches() -> None:
    recipe = ZeroShotRecipe()
    assert recipe.to_dict()["name"] == "zsd-adapt"
    assert ZeroShotRecipe.from_dict(recipe.to_dict()) == recipe
    assert load_recipe(REPO_ROOT / "src/omni/zero_shot/training/configs/zsd-adapt.yaml") == recipe


def test_load_recipe_accepts_json_and_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps({"epochs": 2}))
    assert load_recipe(path).epochs == 2
    with pytest.raises(ValueError):
        ZeroShotRecipe.from_dict({"unknown": 1})


def test_template_only_payload_replaces_the_default_template_set() -> None:
    recipe = ZeroShotRecipe.from_dict({"template": "a custom photo of a {class}"})
    assert recipe.templates == ("a custom photo of a {class}",)


@pytest.mark.parametrize(
    "changes",
    [
        {"warmup_fraction": 0.0},
        {"match_iou": 0.2, "ignore_iou": 0.3},
        {"val_fraction": 1.0},
        {"proto_weight": -1.0},
    ],
)
def test_validation_rejects_bad_ranges(changes: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        zero_shot_recipe(**changes)


def test_prompt_head_improvements_start_as_base_path_then_update() -> None:
    from omni.models.prompts import PromptHead

    torch.manual_seed(0)
    head = PromptHead(dropout=0.0)
    features = torch.randn(2, 384)
    queries = torch.randn(2, 256)
    text = F.normalize(torch.randn(3, SIGLIP_DIM), dim=-1)
    base = head(features, queries=queries)
    torch.testing.assert_close(base, head(features))
    refined, scores = head.score(features, text, queries=queries)
    torch.testing.assert_close(refined, base)
    torch.testing.assert_close(scores, base @ text.T)
    with torch.no_grad():
        head.text_cross_attn.out_proj.weight.fill_(0.01)
    refined_context, context_scores = head.score(features, text, queries=queries)
    assert not torch.allclose(refined_context, base)
    context_scores.square().mean().backward()
    for module in (
        head.text_cross_attn.q_proj,
        head.text_cross_attn.k_proj,
        head.text_cross_attn.v_proj,
        head.text_cross_attn.out_proj,
    ):
        assert module.weight.grad is not None
        assert module.weight.grad.abs().sum() > 0


def test_multi_level_pooling_starts_as_deepest_and_trains_fusion() -> None:
    from omni.models.prompts import PromptHead

    torch.manual_seed(1)
    head = PromptHead(dropout=0.0)
    maps = [torch.full((1, 384, 8, 8), float(index)) for index in range(4)]
    boxes = [torch.tensor([[0.0, 0.0, 1.0, 1.0]])]
    fused = head.pool_regions(maps, boxes)
    deepest = head.pool_regions(maps[-1], boxes)
    torch.testing.assert_close(fused, deepest)
    head.configure(multi_level=False)
    torch.testing.assert_close(head.pool_regions(maps, boxes), deepest)
    head.configure(multi_level=True)
    last = head.level_fusions[0][2]
    assert isinstance(last, torch.nn.Linear)
    with torch.no_grad():
        last.weight.fill_(0.01)
        last.bias.fill_(0.1)
    changed = head.pool_regions(maps, boxes)
    assert not torch.allclose(changed, deepest)
    changed.sum().backward()
    assert last.weight.grad is not None and last.weight.grad.abs().sum() > 0


def test_text_adapter_and_template_weights_fold_and_train() -> None:
    from omni.models.prompts import PromptHead

    torch.manual_seed(2)
    head = PromptHead(dropout=0.0)
    classes, templates = 3, 4
    template_embeddings = torch.stack(
        [
            torch.stack(
                [F.normalize(torch.randn(SIGLIP_DIM), dim=-1) for _ in range(templates)],
                dim=0,
            )
            for _ in range(classes)
        ]
    )
    bank = F.normalize(template_embeddings.mean(dim=1), dim=-1)
    prepared = head.prepare_text(bank, template_embeddings)
    torch.testing.assert_close(prepared, bank, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(head.prepare_text(bank), bank, atol=1e-6, rtol=1e-6)
    head.configure(text_adapter=False, template_weighting=False)
    torch.testing.assert_close(head.prepare_text(bank, template_embeddings), bank, atol=1e-6, rtol=1e-6)
    head.configure(text_adapter=True, template_weighting=True)
    with torch.no_grad():
        head.text_adapter.up.weight.fill_(0.01)
        head.template_weighter.up.weight.fill_(0.01)
    adapted = head.prepare_text(bank, template_embeddings)
    assert not torch.allclose(adapted, bank)
    adapted.square().mean().backward()
    assert head.text_adapter.down.weight.grad is not None
    assert head.template_weighter.down.weight.grad is not None
    assert head.text_adapter.down.weight.grad.abs().sum() > 0
    assert head.template_weighter.down.weight.grad.abs().sum() > 0


def test_limits_and_accumulation_shape_the_epoch() -> None:
    plan = plan_epoch(list(range(10)), zero_shot_recipe(limit_samples=6, limit_batches=2, accumulation=2), epochs=3)
    assert (plan.samples, plan.batches, plan.steps) == (6, 2, 3)


def test_partial_accumulation_matches_average_for_identical_microbatches() -> None:
    torch.manual_seed(7)
    model = ZeroShotProbeModel()
    baseline, _ = _run_step(copy.deepcopy(model), [zero_shot_sample(0)], 1)
    partial, _ = _run_step(copy.deepcopy(model), [zero_shot_sample(0), zero_shot_sample(0)], 4)
    full, _ = _run_step(copy.deepcopy(model), [zero_shot_sample(0)] * 4, 4)
    for name, value in baseline.state_dict().items():
        torch.testing.assert_close(partial.state_dict()[name], value, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(full.state_dict()[name], value, atol=1e-7, rtol=1e-6)


def test_full_accumulation_preserves_microbatch_normalization() -> None:
    torch.manual_seed(9)
    model = ZeroShotProbeModel()
    reference = copy.deepcopy(model)
    second = zero_shot_sample(1)
    second["boxes"] = query_boxes(QUERIES)[:1]
    second["labels"] = torch.tensor([0])
    samples = [zero_shot_sample(0), second]
    actual, _ = _run_step(model, samples, 2)
    head = ZeroShotHead(reference.prompt_head)
    recipe = zero_shot_recipe(batch_size=1, accumulation=2)
    optimizer = torch.optim.SGD(head.parameters(), lr=recipe.lr)
    WarmupCosine(optimizer, 1, recipe)
    text = zero_shot_text_bank(("cat", "dog"))
    for sample in samples:
        boxes, pooled = reference.encode_queries(sample["image"].unsqueeze(0))
        scores = head.prompt_head.score(pooled, text.embeddings)[1]
        target, _ = match_queries(boxes[0], sample["boxes"], sample["labels"], 2)
        loss = focal_alignment_loss(head.logit_scale.exp() * scores, target, logit_bias=head.logit_bias).loss
        (loss / 2).backward()
    torch.nn.utils.clip_grad_norm_(tuple(head.parameters()), 1.0)
    optimizer.step()
    for name, value in head.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value, atol=1e-7, rtol=1e-6)


def test_log_scale_is_clamped_before_ema() -> None:
    head, ema = _run_step(ZeroShotProbeModel(), [zero_shot_sample(0)], 1, force_scale=100.0)
    assert float(head.logit_scale.detach()) == pytest.approx(math.log(100.0), abs=5e-6)
    torch.testing.assert_close(ema.state_dict()["logit_scale"], head.logit_scale.detach())
    assert torch.isfinite(ema.state_dict()["logit_scale"].exp())


def test_validation_scales_loss_without_changing_map() -> None:
    model = ZeroShotProbeModel()
    text = zero_shot_text_bank(("cat", "dog"))
    recipe = zero_shot_recipe(batch_size=1)
    data = [zero_shot_sample(0)]
    with patch("omni.zero_shot.training.epoch.focal_alignment_loss", wraps=focal_alignment_loss) as loss:
        first = validate_epoch(model, data, text, recipe, CPU, "fp32", scale=torch.tensor(0.0))
        second = validate_epoch(model, data, text, recipe, CPU, "fp32", scale=torch.tensor(1.0))
    torch.testing.assert_close(loss.call_args_list[1].args[0], loss.call_args_list[0].args[0] * math.e)
    assert first.loss != second.loss
    assert first.map50 == second.map50
    assert first.map50_95 == second.map50_95


def test_training_validation_receives_ema_log_scale(tmp_path: Path) -> None:
    scales: list[torch.Tensor] = []

    def capture(*args: object, **kwargs: object) -> object:
        """Record the installed validation log scale."""
        scales.append(kwargs["scale"].detach().clone())
        return validate_epoch(*args, **kwargs)

    with patch("omni.zero_shot.training.train.validate_epoch", side_effect=capture):
        _fit(ZeroShotProbeModel(), tmp_path / "run", [zero_shot_sample(0)], [zero_shot_sample(1)])
    state = torch.load(tmp_path / "run" / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
    assert len(scales) == 1
    torch.testing.assert_close(scales[0], state["ema"]["logit_scale"])


def test_resume_uses_same_base_and_text_bank(tmp_path: Path) -> None:
    model = ZeroShotProbeModel()
    data = [zero_shot_sample(0), zero_shot_sample(1)]
    recipe = zero_shot_recipe(batch_size=1)
    output = tmp_path / "run"
    _fit(model, output, data, data, recipe)
    result = _fit(model, output, data, data, replace(recipe, epochs=2), resume=output)
    assert len(result["history"]) == 2
    assert result["base_unchanged"]
    torch.testing.assert_close(
        load_text_bank(output / "text_bank.pt").embeddings, zero_shot_text_bank(("cat", "dog")).embeddings
    )


def test_one_epoch_writes_auditable_artifacts(tmp_path: Path) -> None:
    model = ZeroShotProbeModel()
    before = fingerprint(model.base)
    output = tmp_path / "run"
    result = _fit(
        model,
        output,
        [zero_shot_sample(index) for index in range(4)],
        [zero_shot_sample(index) for index in range(2)],
        zero_shot_recipe(),
    )
    for name in (
        "recipe.json",
        "history.jsonl",
        "checkpoints/best_model/best_model.pt",
        "checkpoints/best_model/detection_head.pt",
        "checkpoints/epoch-0000/detection_head.pt",
        "checkpoints/training_state.pt",
        "text_bank.pt",
    ):
        assert (output / name).is_file(), name
    rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["epoch"] == 0
    assert HISTORY_KEYS <= set(rows[0])
    assert 0.0 <= rows[0]["val_map50"] <= 1.0
    assert result["base_unchanged"]
    assert result["base_fingerprint"] == before
    assert fingerprint(model.base) == before

    payload = torch.load(output / "checkpoints" / "best_model" / "best_model.pt", map_location="cpu", weights_only=True)
    assert payload["schema"] == 2
    assert payload["kind"] == "omni-zero-shot-head"
    assert payload["variant"] == "seg-nano"
    assert payload["training_status"] == "trained"
    assert set(payload["text"]) == {"model", "template", "dim"}
    assert "adapter.0.weight" in payload["adapter_state_dict"]
    assert payload["metadata"]["best_val_map50"] == result["best_val_map50"]
    task_payload = torch.load(
        output / "checkpoints" / "best_model" / "detection_head.pt", map_location="cpu", weights_only=True
    )
    assert task_payload["kind"] == payload["kind"]
    assert set(task_payload["adapter_state_dict"]) == set(payload["adapter_state_dict"])
    for key, value in payload["adapter_state_dict"].items():
        assert torch.equal(value, task_payload["adapter_state_dict"][key]), key

    state = torch.load(output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
    assert "prompt_head.adapter.0.weight" in state["head"]
    assert "logit_scale" in state["head"]
    assert "logit_bias" in state["head"]
    assert "logit_bias" in payload

    seen_calibration: list[tuple[float, float]] = []
    model.set_prompt_calibration = lambda scale, bias: seen_calibration.append((scale, bias))
    loaded = load_zero_shot_head(model, output / "checkpoints" / "best_model" / "best_model.pt")
    assert loaded["training_status"] == "trained"
    assert loaded["text"]["dim"] == SIGLIP_DIM
    assert loaded["logit_bias"] == pytest.approx(payload["logit_bias"], abs=5e-7)
    assert len(seen_calibration) == 1
    assert seen_calibration[0][0] == pytest.approx(float(payload["logit_scale"]), abs=5e-7)
    assert seen_calibration[0][1] == pytest.approx(float(payload["logit_bias"]), abs=5e-7)
    assert load_text_bank(output / "text_bank.pt").names == ("cat", "dog")

    # A checkpoint without logit_bias is rejected: there is no legacy fallback.
    missing_bias_path = output / "missing_bias_head.pt"
    torch.save({key: value for key, value in payload.items() if key != "logit_bias"}, missing_bias_path)
    with pytest.raises(ValueError, match="logit_bias"):
        load_zero_shot_head(model, missing_bias_path)


def test_resume_restores_ema_updates_and_context_gt_supervision(tmp_path: Path) -> None:
    model = _ContextProbeModel()
    data = [zero_shot_sample(0), zero_shot_sample(1)]
    recipe = zero_shot_recipe(batch_size=1)
    output = tmp_path / "run"
    _fit(model, output, data, data, recipe)
    state1 = torch.load(output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
    assert state1["ema_updates"] == 2
    assert model.context_calls > 0
    _fit(model, output, data, data, replace(recipe, epochs=2), resume=output)
    state2 = torch.load(output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
    assert state2["ema_updates"] == 4


def test_lvis_validation_scores_and_records_frequency_metrics(tmp_path: Path) -> None:
    lvis_gt = tmp_path / "lvis_valid.json"
    lvis_gt.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 101, "neg_category_ids": [2], "not_exhaustive_category_ids": []},
                    {"id": 102, "neg_category_ids": [1], "not_exhaustive_category_ids": []},
                ],
                "categories": [
                    {"id": 1, "name": "cat", "frequency": "f"},
                    {"id": 2, "name": "dog", "frequency": "c"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 101, "category_id": 1, "bbox": [10.0, 10.0, 30.0, 30.0], "area": 900.0},
                    {"id": 2, "image_id": 102, "category_id": 2, "bbox": [50.0, 50.0, 30.0, 30.0], "area": 900.0},
                ],
            }
        )
    )
    samples = []
    for index, image_id in enumerate((101, 102)):
        sample = zero_shot_sample(index)
        sample["image_id"] = image_id
        sample["image_wh"] = (100, 100)
        samples.append(sample)
    output = tmp_path / "lvis-run"
    train_zero_shot(
        ZeroShotProbeModel(),
        samples,
        samples,
        zero_shot_text_bank(("cat", "dog")),
        zero_shot_recipe(),
        output,
        device=torch.device("cpu"),
        report=False,
        lvis_val_annotations=lvis_gt,
        source_category_ids={"cat": 1, "dog": 2},
    )
    row = json.loads((output / "history.jsonl").read_text().splitlines()[0])
    assert 0.0 <= row["val_map50"] <= 1.0
    assert 0.0 <= row["val_ap75"] <= 1.0
    assert 0.0 <= row["val_apc"] <= 1.0
    assert 0.0 <= row["val_apf"] <= 1.0
    assert row["ema_temperature"] > 0.0
    assert "val_match_rate" in row
