"""Training plots rendered from ``history.jsonl`` by the CPU-only report worker.

Each figure is drawn only when its series exist, so depth and zero-shot runs share
the renderer. Epochs are plotted one-based to match the console output.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from omni.core.artifacts import read_history
from omni.core.storage import unique_temp

Series = list[tuple[float, float]]


def render_plots(output: Path) -> list[Path]:
    """Render every available training figure into ``plots/``.

    Also regenerates missing per-epoch validation metric snapshots under
    ``validation/epoch-NNNN/metrics.png`` using history up to each epoch.

    Args:
        output: Run directory holding ``history.jsonl``.

    Returns:
        Paths of the figures written; empty when there is no history yet.
    """
    rows = read_history(output)
    if not rows:
        return []
    directory = output / "plots"
    directory.mkdir(exist_ok=True)
    written = []
    for name, draw in _FIGURES:
        path = directory / f"{name}.png"
        if _draw_figure(path, rows, draw):
            written.append(path)
    written.extend(_render_validation_snapshots(output, rows))
    return written


def _draw_figure(path: Path, rows: list[dict[str, Any]], draw: Callable[..., bool]) -> bool:
    """Create one figure, save it atomically, and report whether anything was drawn.

    Args:
        path: Destination PNG; its stem names the temporary file.
        rows: History rows.
        draw: Figure builder; returns ``False`` when it had no data to plot.

    Returns:
        Whether the figure was saved.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    if not draw(figure, rows):
        return False
    temporary = unique_temp(path)
    try:
        figure.savefig(temporary, format="png", dpi=110)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return True


def _series(rows: Sequence[dict[str, Any]], key: str) -> Series:
    """Collect finite ``(epoch, value)`` pairs for a top-level history key.

    Args:
        rows: History rows.
        key: Top-level key to read.

    Returns:
        Points in epoch order; rows without a finite numeric value are skipped.
    """
    return [
        (float(row["epoch"]) + 1.0, float(row[key]))
        for row in rows
        if _finite(row.get(key)) and "epoch" in row
    ]


def _part_series(rows: Sequence[dict[str, Any]], field: str) -> dict[str, Series]:
    """Collect one series per named loss part from a nested mapping field.

    Args:
        rows: History rows.
        field: Mapping field such as ``parts`` or ``val_parts``.

    Returns:
        Points keyed by part name.
    """
    names = sorted({name for row in rows for name in (row.get(field) or {})})
    result: dict[str, Series] = {}
    for name in names:
        points = [
            (float(row["epoch"]) + 1.0, float(row[field][name]))
            for row in rows
            if _finite((row.get(field) or {}).get(name))
        ]
        if points:
            result[name] = points
    return result


def _finite(value: Any) -> bool:
    """Whether a value is a finite real number.

    Args:
        value: Any history value.

    Returns:
        ``True`` for finite ints and floats; ``False`` for bools, None and non-finite values.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _as_float(value: Any) -> float | None:
    """Convert a finite numeric history value to float, or return ``None``.

    Args:
        value: Any history value.

    Returns:
        The finite float value, or ``None`` for missing, bool or non-finite values.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _lines(axis: Any, series: dict[str, Series], title: str, ylabel: str) -> bool:
    """Draw named series on one axis; return whether anything was drawn.

    Args:
        axis: Matplotlib axes.
        series: Points keyed by label.
        title: Axis title.
        ylabel: Y-axis label.

    Returns:
        ``True`` when at least one non-empty series was drawn.
    """
    drawn = False
    for label, points in series.items():
        if not points:
            continue
        axis.plot([x for x, _ in points], [y for _, y in points], marker="o", markersize=3, label=label)
        drawn = True
    if drawn:
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize="small")
    return drawn


def _single_axis(figure: Any, series: dict[str, Series], title: str, ylabel: str) -> bool:
    """Draw named series on the figure's only axis."""
    return _lines(figure.add_subplot(1, 1, 1), series, title, ylabel)


def _loss(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Train and validation loss with the best epoch marked.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a loss series was drawn.
    """
    axis = figure.add_subplot(1, 1, 1)
    series = {"train": _series(rows, "train_loss"), "validation": _series(rows, "val_loss")}
    drawn = _lines(axis, series, "loss", "loss")
    best = [row for row in rows if row.get("improved")]
    if drawn and best:
        axis.axvline(float(best[-1]["epoch"]) + 1.0, color="grey", linestyle=":", label="best")
        axis.legend(fontsize="small")
    return drawn


def _loss_parts(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Each loss component for train and validation side by side.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any component series was drawn.
    """
    train = _part_series(rows, "parts")
    validation = _part_series(rows, "val_parts")
    if not train and not validation:
        return False
    left = figure.add_subplot(1, 2, 1)
    right = figure.add_subplot(1, 2, 2)
    drawn_left = _lines(left, train, "train loss parts", "value")
    drawn_right = _lines(right, validation, "validation loss parts", "value")
    return drawn_left or drawn_right


def _learning_rate(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Learning rate per optimizer group.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a learning-rate series was drawn.
    """
    series = {"adapter": _series(rows, "lr"), "preserve": _series(rows, "lr_preserve")}
    return _single_axis(figure, series, "learning rate", "lr")


def _supervision(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Supervised and skipped image counts per epoch.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any count series was drawn.
    """
    return _single_axis(
        figure,
        {
            "train images": _series(rows, "train_images"),
            "train skipped": _series(rows, "train_skipped"),
            "validation images": _series(rows, "val_images"),
            "validation skipped": _series(rows, "val_skipped"),
        },
        "supervised images per epoch",
        "images",
    )


def _timing(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Wall-clock seconds per epoch.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a timing series was drawn.
    """
    series = _series(rows, "elapsed_seconds") or _series(rows, "seconds")
    return _single_axis(figure, {"epoch seconds": series}, "time per epoch", "seconds")


def _memory(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Peak CUDA memory per epoch; drawn only when the run recorded it.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a memory series was drawn.
    """
    return _single_axis(
        figure,
        {
            "peak allocated": _series(rows, "peak_gpu_allocated_mb"),
            "peak reserved": _series(rows, "peak_gpu_reserved_mb"),
        },
        "peak GPU memory",
        "MiB",
    )


_DIAGNOSTIC_ERROR_KEYS = ("abs_rel", "sq_rel", "rmse_log", "log10")
_DIAGNOSTIC_ACCURACY_KEYS = (
    "delta1",
    "delta2",
    "delta3",
    "ordinal_global_pair_accuracy",
    "ordinal_local_pair_accuracy",
    "ordinal_combined_pair_accuracy",
)


def _diagnostics(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Plot compact dense-error and accuracy diagnostics without count series.

    Validation diagnostics contain many raw counts (pair counts, rejected near
    ties, visited images) whose magnitudes would swamp the metric curves in a
    single legend. This legacy diagnostics figure keeps only the interpretable
    error and accuracy metrics; the full breakdown lives in ``validation_metrics``.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any diagnostic series was drawn.
    """
    errors: dict[str, Series] = {}
    for key in _DIAGNOSTIC_ERROR_KEYS:
        points = _diagnostic_series(rows, key)
        if points:
            errors[key] = points
    accuracies: dict[str, Series] = {}
    for key in _DIAGNOSTIC_ACCURACY_KEYS:
        points = _diagnostic_series(rows, key)
        if points:
            accuracies[key] = points
    if not errors and not accuracies:
        return False
    figure.set_size_inches(12.0, 4.8)
    drawn = False
    if errors:
        left = figure.add_subplot(1, 2, 1)
        drawn = _lines(left, errors, "dense error diagnostics", "value") or drawn
    if accuracies:
        right = figure.add_subplot(1, 2, 2)
        drawn = _lines(right, accuracies, "accuracy diagnostics", "accuracy") or drawn
    return drawn


def _metric(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Base-validation AP curves for zero-shot runs.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a metric series was drawn.
    """
    axis = figure.add_subplot(1, 1, 1)
    series = {
        "AP50": _series(rows, "val_map50"),
        "AP (50:95)": _series(rows, "val_map50_95"),
        "AP75": _series(rows, "val_ap75"),
    }
    drawn = _lines(axis, series, "base validation AP", "AP")
    best = [row for row in rows if row.get("improved")]
    if drawn and best:
        axis.axvline(float(best[-1]["epoch"]) + 1.0, color="grey", linestyle=":", label="best")
        axis.legend(fontsize="small")
    return drawn


def _lvis_base_ap(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Frequent and common base-class AP breakdown for LVIS zero-shot runs.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any LVIS frequency-bucket AP series was drawn.
    """
    apf = _series(rows, "val_apf")
    apc = _series(rows, "val_apc")
    if not apf and not apc:
        return False
    axis = figure.add_subplot(1, 1, 1)
    series = {"APf (frequent)": apf, "APc (common)": apc, "AP (all base)": _series(rows, "val_map50_95")}
    drawn = _lines(axis, series, "LVIS base validation AP by frequency", "AP")
    best = [row for row in rows if row.get("improved")]
    if drawn and best:
        axis.axvline(float(best[-1]["epoch"]) + 1.0, color="grey", linestyle=":", label="best")
        axis.legend(fontsize="small")
    return drawn


def _calibration(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """EMA logit temperature and bias dynamics for zero-shot runs.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any calibration series was drawn.
    """
    temperature = _series(rows, "ema_temperature")
    bias = _series(rows, "ema_logit_bias")
    if not temperature and not bias:
        return False
    figure.set_size_inches(11.0, 4.5)
    left = figure.add_subplot(1, 2, 1)
    right = figure.add_subplot(1, 2, 2)
    drawn_left = _lines(left, {"exp(logit_scale)": temperature}, "EMA logit temperature", "temperature")
    drawn_right = _lines(right, {"logit_bias": bias}, "EMA logit bias", "bias")
    return drawn_left or drawn_right


def _matching(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Query-to-GT match rate and unmatched GT counts for zero-shot runs.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any matching diagnostic series was drawn.
    """
    rates = {"train": _series(rows, "train_match_rate"), "validation": _series(rows, "val_match_rate")}
    unmatched = {"train": _series(rows, "unmatched_gt"), "validation": _series(rows, "val_unmatched_gt")}
    if not any(rates.values()) and not any(unmatched.values()):
        return False
    figure.set_size_inches(11.0, 4.5)
    left = figure.add_subplot(1, 2, 1)
    right = figure.add_subplot(1, 2, 2)
    drawn_left = _lines(left, rates, "query-to-GT match rate", "recall")
    if drawn_left:
        left.set_ylim(0.0, 1.0)
    drawn_right = _lines(right, unmatched, "unmatched GT boxes", "boxes")
    return drawn_left or drawn_right


_DENSE_KEYS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "delta1", "delta2", "delta3")


def _validation_metrics(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Multi-panel full-history validation metrics figure.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any validation series was drawn.
    """
    return _draw_validation_panels(figure, rows, "validation metrics")


def _draw_validation_panels(figure: Any, rows: Sequence[dict[str, Any]], title: str) -> bool:
    """Draw dense, ordinal, per-source and coverage panels from history rows.

    Args:
        figure: Figure to draw on.
        rows: History rows up to the snapshot epoch.
        title: Figure title prefix.

    Returns:
        Whether any validation series was drawn.
    """
    if not _has_validation_series(rows):
        return False
    figure.set_size_inches(13.0, 11.0)
    best_epoch, latest_epoch = _validation_marks(rows)
    label = _selection_label(rows, best_epoch)
    figure.suptitle(f"{title} | {label}" if label else title, fontsize=12)
    grid = figure.add_gridspec(4, 1, height_ratios=[1.0, 1.1, 1.1, 0.9])
    top = grid[0].subgridspec(1, 5)
    middle = grid[1].subgridspec(1, 2)
    sources = grid[2].subgridspec(1, 3)
    bottom = grid[3].subgridspec(1, 1)
    drawn = False
    for column, key in enumerate(("abs_rel", "sq_rel", "rmse", "rmse_log", "log10")):
        axis = figure.add_subplot(top[0, column])
        if _plot_panel(axis, {key: _diagnostic_series(rows, key)}, key, "error" if column == 0 else ""):
            drawn = True
            _mark_validation_epochs(axis, best_epoch, latest_epoch, label=column == 0)
    delta_axis = figure.add_subplot(middle[0, 0])
    delta_series = {f"delta{i}": _diagnostic_series(rows, f"delta{i}") for i in (1, 2, 3)}
    if _plot_panel(delta_axis, delta_series, "delta accuracies", "accuracy", ylim=(0.0, 1.0)):
        drawn = True
        _mark_validation_epochs(delta_axis, best_epoch, latest_epoch, label=True)
    ordinal_axis = figure.add_subplot(middle[0, 1])
    ordinal_series = {
        "global": _diagnostic_series(rows, "ordinal_global_pair_accuracy"),
        "local": _diagnostic_series(rows, "ordinal_local_pair_accuracy"),
        "combined": _diagnostic_series(rows, "ordinal_combined_pair_accuracy"),
    }
    if _plot_panel(ordinal_axis, ordinal_series, "ordinal pair accuracy", "accuracy", ylim=(0.0, 1.0)):
        drawn = True
        _mark_validation_epochs(ordinal_axis, best_epoch, latest_epoch, label=True)
    source_panels = (
        ("per-source abs_rel", "dense", "abs_rel"),
        ("per-source delta1", "dense", "delta1"),
        ("per-source pair accuracy", "ordinal", "combined_pair_accuracy"),
    )
    for column, (panel_title, section, key) in enumerate(source_panels):
        axis = figure.add_subplot(sources[0, column])
        if _plot_panel(axis, _source_series(rows, section, key), panel_title, "value"):
            drawn = True
            _mark_validation_epochs(axis, best_epoch, latest_epoch, label=column == 0)
        else:
            axis.text(0.5, 0.5, "no per-source series", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(panel_title)
            axis.set_axis_off()
    counts_axis = figure.add_subplot(bottom[0, 0])
    counts = {
        "evaluated/scored": _count_series(rows, "images", "val_images"),
        "skipped": _count_series(rows, "skipped", "val_skipped"),
        "failures": _diagnostic_series(rows, "failures"),
    }
    count_drawn = _plot_panel(counts_axis, counts, "validation image counts", "images", ylim_bottom=0.0)
    if count_drawn:
        drawn = True
        _mark_validation_epochs(counts_axis, best_epoch, latest_epoch, label=True)
        if not counts["failures"]:
            counts_axis.text(
                0.5,
                0.85,
                "failures: not recorded",
                ha="center",
                va="center",
                transform=counts_axis.transAxes,
            )
    return drawn


def _has_validation_series(rows: Sequence[dict[str, Any]]) -> bool:
    """Whether history rows contain any plottable validation metric series.

    Args:
        rows: History rows.

    Returns:
        ``True`` when at least one dense, macro or ordinal diagnostic value exists.
    """
    for row in rows:
        if not isinstance(row, dict):
            continue
        diagnostics = row.get("diagnostics")
        if isinstance(diagnostics, dict):
            keys = list(_DENSE_KEYS) + [f"{key}_macro" for key in _DENSE_KEYS]
            keys += [
                "ordinal_global_pair_accuracy",
                "ordinal_local_pair_accuracy",
                "ordinal_combined_pair_accuracy",
            ]
            if any(_finite(diagnostics.get(key)) for key in keys):
                return True
        if isinstance(row.get("validation_sources"), dict) and row["validation_sources"]:
            return True
    return False


def _diagnostic_series(rows: Sequence[dict[str, Any]], key: str) -> Series:
    """Collect finite ``(epoch, value)`` pairs from nested ``diagnostics`` rows.

    Args:
        rows: History rows.
        key: Diagnostic key inside the ``diagnostics`` mapping.

    Returns:
        Points in epoch order; rows without a finite value are skipped.
    """
    points: Series = []
    for row in rows:
        diagnostics = row.get("diagnostics")
        if not isinstance(diagnostics, dict):
            continue
        value = _as_float(diagnostics.get(key))
        epoch = _as_float(row.get("epoch"))
        if value is not None and epoch is not None:
            points.append((epoch + 1.0, value))
    return points


def _count_series(rows: Sequence[dict[str, Any]], diagnostic_key: str, fallback_key: str) -> Series:
    """Collect a count series from diagnostics with a top-level fallback key.

    Args:
        rows: History rows.
        diagnostic_key: Count key inside ``diagnostics``.
        fallback_key: Top-level fallback key such as ``val_images``.

    Returns:
        Points in epoch order with zero values preserved.
    """
    points: Series = []
    for row in rows:
        epoch = _as_float(row.get("epoch"))
        if epoch is None:
            continue
        diagnostics = row.get("diagnostics")
        value = _as_float(diagnostics.get(diagnostic_key)) if isinstance(diagnostics, dict) else None
        if value is None:
            value = _as_float(row.get(fallback_key))
        if value is not None:
            points.append((epoch + 1.0, value))
    return points


def _source_series(rows: Sequence[dict[str, Any]], section: str, key: str) -> dict[str, Series]:
    """Collect per-source metric series from ``validation_sources`` history rows.

    Args:
        rows: History rows.
        section: Per-source block name, ``"dense"`` or ``"ordinal"``.
        key: Metric key inside that block.

    Returns:
        Points keyed by source name.
    """
    result: dict[str, Series] = {}
    for row in rows:
        epoch = _as_float(row.get("epoch"))
        if epoch is None:
            continue
        sources = row.get("validation_sources")
        if not isinstance(sources, dict):
            continue
        for source, stats in sources.items():
            if not isinstance(stats, dict):
                continue
            block = stats.get(section)
            if not isinstance(block, dict):
                continue
            value = _as_float(block.get(key))
            if value is not None:
                result.setdefault(str(source), []).append((epoch + 1.0, value))
    return result


def _plot_panel(
    axis: Any,
    series: dict[str, Series],
    title: str,
    ylabel: str,
    *,
    ylim: tuple[float, float] | None = None,
    ylim_bottom: float | None = None,
) -> bool:
    """Plot named series on one axis with a shared legend and optional y-limits.

    Args:
        axis: Matplotlib axes.
        series: Points keyed by label.
        title: Axis title.
        ylabel: Y-axis label.
        ylim: Optional explicit y-axis limits.
        ylim_bottom: Optional lower y-axis bound when no explicit limits are given.

    Returns:
        ``True`` when at least one non-empty series was drawn.
    """
    drawn = False
    for label, points in series.items():
        if not points:
            continue
        axis.plot([x for x, _ in points], [y for _, y in points], marker="o", markersize=3, label=label)
        drawn = True
    if not drawn:
        return False
    axis.set_title(title)
    axis.set_xlabel("epoch")
    if ylabel:
        axis.set_ylabel(ylabel)
    if ylim is not None:
        axis.set_ylim(*ylim)
    elif ylim_bottom is not None:
        axis.set_ylim(bottom=ylim_bottom)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    return True


def _validation_marks(rows: Sequence[dict[str, Any]]) -> tuple[int | None, int | None]:
    """Find the selected best epoch and newest epoch recorded in history rows.

    Args:
        rows: History rows.

    Returns:
        ``(best_epoch, latest_epoch)`` as zero-based indices, either possibly ``None``.
    """
    epochs = [int(row["epoch"]) for row in rows if "epoch" in row]
    if not epochs:
        return None, None
    latest = max(epochs)
    best: int | None = None
    for row in reversed(rows):
        if "epoch" in row and _finite(row.get("best_epoch")):
            best = int(float(row["best_epoch"]))
            break
    if best is None:
        improved = [int(row["epoch"]) for row in rows if row.get("improved") and "epoch" in row]
        best = improved[-1] if improved else None
    return best, latest


def _selection_label(rows: Sequence[dict[str, Any]], best_epoch: int | None) -> str:
    """Format the selection metric name and value at the selected best epoch.

    Args:
        rows: History rows.
        best_epoch: Zero-based selected best epoch, or ``None``.

    Returns:
        A label like ``selection=val_abs_rel_macro=0.123 @ epoch 4``, or ``""``.
    """
    if not rows:
        return ""
    metric = rows[-1].get("selection_metric")
    if not isinstance(metric, str) or not metric:
        return ""
    value: Any = None
    if best_epoch is not None:
        for row in rows:
            if "epoch" in row and int(row["epoch"]) == best_epoch:
                value = row.get(metric)
                if not _finite(value):
                    value = row.get("monitored_loss")
                break
    number = _as_float(value)
    if number is not None and best_epoch is not None:
        return f"selection={metric}={number:.6g} @ epoch {best_epoch + 1}"
    if best_epoch is not None:
        return f"selection={metric} @ epoch {best_epoch + 1}"
    return f"selection={metric}"


def _mark_validation_epochs(
    axis: Any, best_epoch: int | None, latest_epoch: int | None, *, label: bool
) -> None:
    """Mark selected best and latest epochs on one validation axis.

    Args:
        axis: Matplotlib axes.
        best_epoch: Zero-based selected best epoch, or ``None``.
        latest_epoch: Zero-based latest epoch, or ``None``.
        label: Whether to attach legend labels and refresh the legend.
    """
    if best_epoch is not None:
        axis.axvline(
            float(best_epoch) + 1.0,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.0,
            label="best" if label else None,
        )
    if latest_epoch is not None:
        axis.axvline(
            float(latest_epoch) + 1.0,
            color="#7f7f7f",
            linestyle=":",
            linewidth=1.0,
            label="latest" if label else None,
        )
    if label:
        axis.legend(fontsize="small")


def _render_validation_snapshots(output: Path, rows: list[dict[str, Any]]) -> list[Path]:
    """Regenerate missing per-epoch validation metric snapshot figures.

    Args:
        output: Run directory.
        rows: Full history rows.

    Returns:
        Snapshot paths written.
    """
    epochs = sorted({int(row["epoch"]) for row in rows if "epoch" in row})
    written: list[Path] = []
    for epoch in epochs:
        path = output / "validation" / f"epoch-{epoch:04d}" / "metrics.png"
        if path.is_file():
            continue
        subset = [row for row in rows if "epoch" in row and int(row["epoch"]) <= epoch]
        if not _has_validation_series(subset):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if _draw_figure(path, subset, _snapshot_drawer(epoch)):
            written.append(path)
    return written


def _snapshot_drawer(epoch: int) -> Callable[[Any, list[dict[str, Any]]], bool]:
    """Build the draw callable for one epoch's validation snapshot figure.

    Args:
        epoch: Zero-based epoch index used in the title.

    Returns:
        Callable accepted by ``_draw_figure``.
    """

    def draw(figure: Any, rows: list[dict[str, Any]]) -> bool:
        """Draw the snapshot panels for the bound epoch."""
        return _draw_validation_panels(figure, rows, f"validation epoch {epoch + 1} metrics")

    return draw


_FIGURES: tuple[tuple[str, Callable[..., bool]], ...] = (
    ("loss", _loss),
    ("loss_parts", _loss_parts),
    ("learning_rate", _learning_rate),
    ("supervision", _supervision),
    ("timing", _timing),
    ("memory", _memory),
    ("diagnostics", _diagnostics),
    ("metric", _metric),
    ("lvis_base_ap", _lvis_base_ap),
    ("calibration", _calibration),
    ("matching", _matching),
    ("validation_metrics", _validation_metrics),
)
