"""Training plots rendered from ``history.jsonl`` by the CPU-only report worker.

Each figure is drawn only when its series exist, so depth and zero-shot runs share
the renderer. Epochs are plotted one-based to match the console output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

Series = list[tuple[float, float]]


def render_plots(output: Path) -> list[Path]:
    """Render every available training figure into ``plots/``.

    Args:
        output: Run directory holding ``history.jsonl``.

    Returns:
        Paths of the figures written; empty when there is no history yet.
    """
    rows = _history(output)
    if not rows:
        return []
    directory = output / "plots"
    directory.mkdir(exist_ok=True)
    written = []
    for name, draw in _FIGURES:
        path = directory / f"{name}.png"
        if _draw_figure(path, rows, draw):
            written.append(path)
    return written


def _history(output: Path) -> list[dict[str, Any]]:
    """Parse ``history.jsonl`` in file order.

    Args:
        output: Run directory.

    Returns:
        One dict per finished epoch; empty when the file is missing.
    """
    path = output / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    temporary = path.with_name(f".{path.stem}.tmp.png")
    figure.savefig(temporary, format="png", dpi=110)
    temporary.replace(path)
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
    axis = figure.add_subplot(1, 1, 1)
    series = {"adapter": _series(rows, "lr"), "preserve": _series(rows, "lr_preserve")}
    return _lines(axis, series, "learning rate", "lr")


def _supervision(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Supervised and skipped image counts per epoch.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any count series was drawn.
    """
    axis = figure.add_subplot(1, 1, 1)
    return _lines(
        axis,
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
    axis = figure.add_subplot(1, 1, 1)
    series = _series(rows, "elapsed_seconds") or _series(rows, "seconds")
    return _lines(axis, {"epoch seconds": series}, "time per epoch", "seconds")


def _memory(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Peak CUDA memory per epoch; drawn only when the run recorded it.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a memory series was drawn.
    """
    axis = figure.add_subplot(1, 1, 1)
    return _lines(
        axis,
        {
            "peak allocated": _series(rows, "peak_gpu_allocated_mb"),
            "peak reserved": _series(rows, "peak_gpu_reserved_mb"),
        },
        "peak GPU memory",
        "MiB",
    )


def _diagnostics(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Teacher-label diagnostics recorded on the validation split.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether any diagnostic series was drawn.
    """
    names = sorted({name for row in rows for name in (row.get("diagnostics") or {})})
    series = {
        name: [
            (float(row["epoch"]) + 1.0, float(row["diagnostics"][name]))
            for row in rows
            if _finite((row.get("diagnostics") or {}).get(name))
        ]
        for name in names
    }
    axis = figure.add_subplot(1, 1, 1)
    return _lines(axis, series, "validation teacher-label diagnostics", "value")


def _metric(figure: Any, rows: Sequence[dict[str, Any]]) -> bool:
    """Base-validation mAP50 for zero-shot runs.

    Args:
        figure: Figure to draw on.
        rows: History rows.

    Returns:
        Whether a metric series was drawn.
    """
    axis = figure.add_subplot(1, 1, 1)
    return _lines(axis, {"validation mAP50": _series(rows, "val_map50")}, "base validation mAP50", "mAP50")


_FIGURES: tuple[tuple[str, Callable[..., bool]], ...] = (
    ("loss", _loss),
    ("loss_parts", _loss_parts),
    ("learning_rate", _learning_rate),
    ("supervision", _supervision),
    ("timing", _timing),
    ("memory", _memory),
    ("diagnostics", _diagnostics),
    ("metric", _metric),
)
