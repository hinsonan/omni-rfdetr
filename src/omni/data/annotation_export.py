"""Write a filtered COCO annotation document without materializing it.

A split's published annotations are the source document restricted to the images
that survived selection, with each ``file_name`` rewritten to the published
asset. Loading the source with :func:`json.load` costs several gigabytes for a
full COCO split, so this module reads it twice instead: once for the small
members and the image list, once streaming the annotation array.

The output is byte-identical to
``json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\\n"``,
which is what :func:`omni.core.storage.json_bytes` produces.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from omni.core.jsonstream import iter_json_array, iter_json_members

_ANNOTATIONS = "annotations"
_IMAGES = "images"
_INDENT = 2


def write_filtered_coco(
    source: Path,
    stream: BinaryIO,
    *,
    map_image: Callable[[dict[str, Any]], dict[str, Any] | None],
    keep_annotation: Callable[[dict[str, Any]], bool],
) -> None:
    """Stream a filtered copy of one COCO annotation document.

    Args:
        source: Completed COCO annotation JSON to read.
        stream: Binary destination; the document is written once, in order.
        map_image: Returns the image record to publish, or ``None`` to drop it.
        keep_annotation: Whether an annotation survives the same selection.

    Raises:
        ValueError: If the source is not a JSON object or ends mid-document.
    """
    members: dict[str, Any] = {}
    streamed_annotations = False
    with source.open("r", encoding="utf-8") as handle:
        for name, value in iter_json_members(handle, skip={_ANNOTATIONS}, stream={_IMAGES}):
            if value is None:
                streamed_annotations = True
                members[name] = []
                continue
            if name == _IMAGES:
                kept: list[dict[str, Any]] = []
                for image in value:
                    replaced = map_image(image)
                    if replaced is not None:
                        kept.append(replaced)
                members[name] = kept
            else:
                members[name] = value
    names = sorted(members)
    stream.write(b"{\n")
    written = 0
    for name in names:
        if written:
            stream.write(b",\n")
        written += 1
        stream.write(f"  {json.dumps(name)}: ".encode())
        if name == _ANNOTATIONS and streamed_annotations:
            _write_annotations(source, stream, keep_annotation)
        else:
            stream.write(_shift(_dumps(members[name]), _INDENT).encode())
    stream.write(b"\n}\n")


def _write_annotations(source: Path, stream: BinaryIO, keep: Callable[[dict[str, Any]], bool]) -> None:
    """Stream the surviving elements of the annotation array.

    Args:
        source: COCO document to read.
        stream: Destination positioned immediately after the member name.
        keep: Whether an annotation is published.
    """
    kept = 0
    with source.open("r", encoding="utf-8") as handle:
        for annotation in iter_json_array(handle, _ANNOTATIONS):
            if not keep(annotation):
                continue
            separator = b"[\n" if kept == 0 else b",\n"
            stream.write(separator + _indent(_dumps(annotation), 2 * _INDENT).encode())
            kept += 1
    stream.write(b"\n  ]" if kept else b"[]")


def _dumps(value: Any) -> str:
    """Serialize one value exactly as the published documents are.

    Args:
        value: JSON-serializable value.

    Returns:
        Indented, key-sorted JSON text without a trailing newline.
    """
    return json.dumps(value, sort_keys=True, indent=_INDENT, ensure_ascii=False, allow_nan=False)


def _shift(text: str, spaces: int) -> str:
    """Indent every line after the first.

    Args:
        text: Serialized value whose first line already follows its member name.
        spaces: Columns to add to continuation lines.

    Returns:
        Text with continuation lines shifted.
    """
    pad = " " * spaces
    return text.replace("\n", "\n" + pad)


def _indent(text: str, spaces: int) -> str:
    """Indent every line, including the first.

    Args:
        text: Serialized array element, which starts on its own line.
        spaces: Columns to add.

    Returns:
        Text with every line shifted.
    """
    pad = " " * spaces
    return pad + _shift(text, spaces)
