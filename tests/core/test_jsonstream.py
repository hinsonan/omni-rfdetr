"""CPU tests for streaming one array out of a large JSON document."""

import io
import json

import pytest

from omni.core.jsonstream import iter_json_array


def _read(text: str, key: str = "items") -> list[object]:
    return list(iter_json_array(io.StringIO(text), key))


def test_matches_json_loads_for_nested_document() -> None:
    document = {
        "info": {"description": 'images: ["]" and "items": [1]', "nested": {"a": [1, 2, {"b": None}]}},
        "items": [{"id": 1, "segmentation": [[1.5, 2.5]]}, {"id": 2, "tags": ["a]b", "c", 'q"d']}],
        "licenses": [],
        "items_after": [1, 2, 3],
    }
    text = json.dumps(document)
    assert _read(text) == document["items"]


def test_key_inside_string_value_is_not_confused() -> None:
    text = '{"note": "the items: [1, 2, 3] field", "items": [4, 5]}'
    assert _read(text) == [4, 5]


def test_empty_array() -> None:
    assert _read('{"items": []}') == []


def test_elements_span_read_chunks() -> None:
    big = {"blob": "x" * 3_000_000}
    text = json.dumps({"items": [big, {"id": 2}], "tail": 1})
    values = _read(text)
    assert values == [big, {"id": 2}]


def test_whitespace_and_unicode() -> None:
    text = '{\n  "items" :\n [\n {"name": "café ☕"},\n 7\n ],\n "x": {"items": []}\n}'
    assert _read(text) == [{"name": "café ☕"}, 7]


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        '{"other": [1]}',
        '{"items": {"a": 1}}',
        '{"items": [1, 2}',
        '{"items": [{"a": 1}',
        '{"items": ["unterminated',
    ],
)
def test_rejects_malformed_documents(text: str) -> None:
    with pytest.raises(ValueError):
        _read(text)


def test_scalar_members_after_array() -> None:
    text = '{"items": [1, 2], "count": 2, "flag": true, "zero": null, "n": -1.5e3}'
    assert _read(text) == [1, 2]
