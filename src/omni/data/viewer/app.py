"""Gradio viewer for one published depth or detection dataset (read-only).

Gradio is imported lazily so ``omni data`` commands work without the ``viewer``
extra installed.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

from PIL import Image

from omni.data.viewer.readers import (
    DatasetView,
    detection_boxes,
    image_path,
    open_dataset,
    read_depth_label,
)
from omni.data.viewer.render import box_table, depth_panel, depth_stats, draw_boxes, validity_overlay

_TABLE_HEADERS = ["class", "novel", "crowd", "x", "y", "w", "h"]


def serve(root: Path, name: str, kind: str | None, port: int) -> int:
    """Open a dataset and serve the viewer on localhost until interrupted.

    Args:
        root: Omni data root holding ``datasets/``.
        name: Dataset name.
        kind: ``"depth"``, ``"detection"``, or ``None`` to infer it.
        port: Local port to bind.

    Returns:
        Process exit status.
    """
    if find_spec("gradio") is None:
        print("The dataset viewer needs Gradio: pip install 'omni-rfdetr[viewer]'")
        return 1
    view = open_dataset(root, name, kind)
    build_app(view).launch(server_name="127.0.0.1", server_port=port)
    return 0


def build_app(view: DatasetView) -> Any:
    """Build the Gradio Blocks for one loaded dataset.

    Args:
        view: Loaded dataset.

    Returns:
        A ``gradio.Blocks`` app; nothing is launched.

    Raises:
        ValueError: If every split is empty.
    """
    import gradio as gr

    splits = [split for split, rows in view.splits.items() if rows]
    if not splits:
        raise ValueError(f"Dataset {view.name!r} has no rows to show.")
    with gr.Blocks(title=f"Omni viewer: {view.name}") as app:
        gr.Markdown(f"## {view.kind.title()} dataset `{view.name}`")
        gr.JSON(value=view.summary, label="Dataset metadata")
        with gr.Row():
            split = gr.Dropdown(choices=splits, value=splits[0], label="Split")
            index = gr.Slider(0, _last(len(view.splits[splits[0]])), step=1, value=0, label="Sample index")
            find = gr.Textbox(label="Find sample_id", placeholder="Type an exact sample_id and press Enter")
        if view.kind == "depth":
            _depth_layout(gr, app, view, split, index, find)
        else:
            _detection_layout(gr, app, view, split, index, find)
    return app


def _depth_layout(gr: Any, app: Any, view: DatasetView, split: Any, index: Any, find: Any) -> None:
    """Wire the depth tab: RGB, colorized inverse depth and validity overlay.

    Args:
        gr: The imported ``gradio`` module.
        app: The Blocks app, used to render the first sample on load.
        view: Loaded depth dataset.
        split: Split dropdown component.
        index: Sample slider component.
        find: sample_id search box.
    """
    meta = gr.JSON(label="Sample")
    with gr.Row():
        rgb = gr.Image(label="RGB", type="pil")
        depth = gr.Image(label="Relative inverse depth (label)", type="pil")
        overlay = gr.Image(label="Valid mask (red = no label)", type="pil")

    def render(split_name: str, position: float) -> tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]:
        return depth_outputs(view, split_name, int(position))

    _wire(gr, app, view, split, index, find, render, [split, index], [meta, rgb, depth, overlay])


def _detection_layout(gr: Any, app: Any, view: DatasetView, split: Any, index: Any, find: Any) -> None:
    """Wire the detection tab: image with ground-truth boxes and a box table.

    Args:
        gr: The imported ``gradio`` module.
        app: The Blocks app, used to render the first sample on load.
        view: Loaded detection dataset.
        split: Split dropdown component.
        index: Sample slider component.
        find: sample_id search box.
    """
    classes = gr.CheckboxGroup(choices=view.classes, value=view.classes, label="Classes shown")
    meta = gr.JSON(label="Sample")
    with gr.Row():
        boxed = gr.Image(label="Ground-truth boxes", type="pil")
        table = gr.Dataframe(headers=_TABLE_HEADERS, label="Boxes", interactive=False)

    def render(split_name: str, position: float, selected: list[str] | None) -> tuple[dict[str, Any], Image.Image, Any]:
        return detection_outputs(view, split_name, int(position), set(selected or []))

    _wire(gr, app, view, split, index, find, render, [split, index, classes], [meta, boxed, table])
    classes.change(render, [split, index, classes], [meta, boxed, table])


def _wire(
    gr: Any,
    app: Any,
    view: DatasetView,
    split: Any,
    index: Any,
    find: Any,
    render: Any,
    inputs: list[Any],
    outputs: list[Any],
) -> None:
    """Connect the shared split, slider and search controls to a tab's render.

    Args:
        gr: The imported ``gradio`` module.
        app: The Blocks app, used to render the first sample on load.
        view: Loaded dataset.
        split: Split dropdown component.
        index: Sample slider component.
        find: sample_id search box.
        render: Function taking the ``inputs`` values and returning ``outputs``.
        inputs: Components passed to ``render``, starting with split and index.
        outputs: Components the render function fills, in order.
    """

    def reset(split_name: str) -> Any:
        return gr.Slider(maximum=_last(len(view.splits[split_name])), value=0)

    def find_sample(split_name: str, sample_id: str) -> Any:
        rows = view.splits[split_name]
        for position, row in enumerate(rows):
            if row.get("sample_id") == sample_id.strip():
                return position
        gr.Warning(f"No sample_id {sample_id!r} in split {split_name!r}.")
        return gr.update()

    app.load(render, inputs, outputs)
    split.change(reset, [split], [index]).then(render, inputs, outputs)
    index.change(render, inputs, outputs)
    find.submit(find_sample, [split, find], [index])


def depth_outputs(
    view: DatasetView, split: str, position: int
) -> tuple[dict[str, Any], Image.Image, Image.Image, Image.Image]:
    """Build the depth tab outputs for one sample.

    Args:
        view: Loaded depth dataset.
        split: Split name.
        position: Row index, clamped to the split.

    Returns:
        Metadata, RGB image, colorized depth and validity overlay.
    """
    row, position = _row(view, split, position)
    image = _rgb(view, row)
    label = read_depth_label(view, row)
    stats = depth_stats(label.inverse, label.valid, label.original_wh, label.teacher_hw)
    meta = {**_row_meta(row, split, position, len(view.splits[split])), "depth": stats}
    return meta, image, depth_panel(label.inverse, label.valid, image.size), validity_overlay(image, label.valid)


def detection_outputs(
    view: DatasetView, split: str, position: int, selected: set[str]
) -> tuple[dict[str, Any], Image.Image, list[list[Any]]]:
    """Build the detection tab outputs for one sample and class filter.

    Args:
        view: Loaded detection dataset.
        split: Split name.
        position: Row index, clamped to the split.
        selected: Class names currently shown.

    Returns:
        Metadata, image with the selected boxes drawn, and the box table.
    """
    row, position = _row(view, split, position)
    image = _rgb(view, row)
    boxes = detection_boxes(row)
    shown = [box for box in boxes if str(box["class"]) in selected]
    class_index = {name: number for number, name in enumerate(view.classes)}
    meta = {**_row_meta(row, split, position, len(view.splits[split])), "boxes": len(boxes), "shown": len(shown)}
    return meta, draw_boxes(image, shown, class_index), box_table(shown, view.novel)


def _row(view: DatasetView, split: str, position: int) -> tuple[dict[str, Any], int]:
    """Return the row at ``position``, clamped into the split.

    Args:
        view: Loaded dataset.
        split: Split name.
        position: Requested row index.

    Returns:
        The clamped row and its index.
    """
    rows = view.splits[split]
    clamped = min(max(position, 0), len(rows) - 1)
    return rows[clamped], clamped


def _last(count: int) -> int:
    """Return the largest slider value for a split, at least 1 so Gradio accepts the range.

    Args:
        count: Number of rows in the split.

    Returns:
        ``count - 1``, or 1 for a single-row split.
    """
    return max(count - 1, 1)


def _rgb(view: DatasetView, row: dict[str, Any]) -> Image.Image:
    """Load one RGB image as an RGB PIL image.

    Args:
        view: Loaded dataset, used to resolve the image path.
        row: Sample row.

    Returns:
        The decoded RGB image.
    """
    with Image.open(image_path(view, row)) as handle:
        return handle.convert("RGB")


def _row_meta(row: dict[str, Any], split: str, position: int, count: int) -> dict[str, Any]:
    """Return the identity fields shown for any sample.

    Args:
        row: Sample row.
        split: Split name.
        position: Row index.
        count: Number of rows in the split.

    Returns:
        Split position, sample id, partition, source and image geometry.
    """
    image = row.get("image", {})
    return {
        "split": split,
        "position": f"{position + 1} of {count}",
        "sample_id": row.get("sample_id"),
        "partition": row.get("partition"),
        "source": row.get("source"),
        "image": {key: image.get(key) for key in ("path", "width", "height")},
    }
