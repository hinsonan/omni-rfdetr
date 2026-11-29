"""Read one array out of a large JSON document without loading the document.

The pseudo-label manifests, source selections and COCO annotation files in a
full dataset run are hundreds of megabytes to a gigabyte each. ``json.load``
expands them into an object graph tens of times larger, which dominates the
memory of ``omni data prepare``. :func:`iter_json_array` yields the elements of
one top-level array instead, holding at most a single element plus one read
chunk.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from typing import IO, Any

#: Characters read from the handle per refill.
CHUNK = 1 << 20

_WHITESPACE = " \t\r\n"
_OPENERS = "{["
_CLOSERS = "}]"


def iter_json_array(handle: IO[str], key: str) -> Iterator[Any]:
    """Yield the decoded elements of the top-level array ``key`` one at a time.

    The handle is consumed from its current position and must be opened in text
    mode. Keys inside nested objects or string values are not confused with the
    top-level key, and every element is validated by :mod:`json`.

    Args:
        handle: Text handle positioned anywhere in the document.
        key: Name of the top-level object member that holds the array.

    Yields:
        Each decoded element, in document order.

    Raises:
        ValueError: If the document is not a JSON object, the key is absent, its
            value is not an array, or the document ends inside the array.
    """
    reader = _Reader(handle)
    _seek_array(reader, key)
    yield from _array_values(reader, key)


def iter_json_members(
    handle: IO[str], *, skip: Collection[str] = (), stream: Collection[str] = ()
) -> Iterator[tuple[str, Any]]:
    """Yield the top-level members of a JSON object one at a time.

    Members named in ``skip`` are consumed without being decoded and are yielded
    with ``None`` as their value, so a caller can learn that they exist while
    streaming them separately. Members named in ``stream`` are yielded as a lazy
    iterator over their array elements, which the caller must exhaust before
    continuing to iterate: the cursor is shared.

    Args:
        handle: Text handle positioned anywhere in the document.
        skip: Member names whose values should be skipped instead of decoded.
        stream: Member names whose arrays should be yielded element by element.

    Yields:
        ``(name, value)`` pairs in document order, with ``None`` for skipped
        members and an iterator for streamed ones.

    Raises:
        ValueError: If the document is not a JSON object or ends mid-member.
    """
    reader = _Reader(handle)
    reader.skip_whitespace()
    if reader.take() != "{":
        raise ValueError("Expected a JSON object at the top level.")
    decoder = json.JSONDecoder()
    while True:
        reader.skip_whitespace()
        character = reader.take()
        if character == "}":
            return
        if character != '"':
            raise ValueError("Expected a member name in the top-level object.")
        name = json.loads('"' + _read_string_body(reader))
        reader.skip_whitespace()
        if reader.take() != ":":
            raise ValueError(f"Expected ':' after member {name!r}.")
        reader.skip_whitespace()
        if name in skip:
            _skip_value(reader)
            yield name, None
        elif name in stream:
            if reader.take() != "[":
                raise ValueError(f"Top-level member {name!r} is not an array.")
            yield name, _array_values(reader, name)
        else:
            while True:
                try:
                    value, end = decoder.raw_decode(reader.remaining())
                    break
                except ValueError:
                    if not reader.refill():
                        raise ValueError(f"Unterminated value for member {name!r}.") from None
            reader.advance(end)
            yield name, value
        reader.skip_whitespace()
        separator = reader.take()
        if separator == "}":
            return
        if separator != ",":
            raise ValueError(f"Expected ',' between top-level members, found {separator!r}.")


def _array_values(reader: _Reader, key: str) -> Iterator[Any]:
    """Yield the decoded elements of an array the reader is positioned inside.

    Args:
        reader: Cursor positioned just after the opening bracket.
        key: Member name, used in error messages.

    Yields:
        Each decoded element, in document order.

    Raises:
        ValueError: If the input ends before the array does.
    """
    decoder = json.JSONDecoder()
    while True:
        reader.skip_whitespace()
        character = reader.peek()
        if not character:
            raise ValueError(f"Unterminated array {key!r}.")
        if character == "]":
            reader.take()
            return
        while True:
            try:
                value, end = decoder.raw_decode(reader.remaining())
                break
            except ValueError:
                if not reader.refill():
                    raise ValueError(f"Unterminated value in array {key!r}.") from None
        reader.advance(end)
        yield value
        reader.skip_whitespace()
        separator = reader.take()
        if separator == "]":
            return
        if separator != ",":
            raise ValueError(f"Expected ',' or ']' in array {key!r}, found {separator!r}.")


class _Reader:
    """Buffered cursor over a text handle with a bounded, compacting window."""

    def __init__(self, handle: IO[str], chunk: int = CHUNK) -> None:
        """Wrap a text handle.

        Args:
            handle: Text handle to consume.
            chunk: Characters requested per refill.
        """
        self._handle = handle
        self._chunk = chunk
        self._buffer = ""
        self._position = 0
        self._exhausted = False

    def refill(self) -> bool:
        """Drop consumed text and read more.

        Returns:
            ``True`` when more characters were read, ``False`` at end of input.
        """
        if self._exhausted:
            return False
        more = self._handle.read(self._chunk)
        if not more:
            self._exhausted = True
            return False
        self._buffer = self._buffer[self._position :] + more
        self._position = 0
        return True

    def peek(self) -> str:
        """Return the next character without consuming it, or ``""`` at the end."""
        while self._position >= len(self._buffer):
            if not self.refill():
                return ""
        return self._buffer[self._position]

    def take(self) -> str:
        """Consume and return the next character, or ``""`` at the end."""
        character = self.peek()
        if character:
            self._position += 1
        return character

    def remaining(self) -> str:
        """Return the unconsumed window, which stays valid until the next refill."""
        return self._buffer[self._position :]

    def advance(self, count: int) -> None:
        """Consume ``count`` characters of the current window.

        Args:
            count: Number of characters already decoded from :meth:`remaining`.
        """
        self._position += count

    def skip_whitespace(self) -> None:
        """Consume spaces, tabs and newlines."""
        while True:
            character = self.peek()
            if not character or character not in _WHITESPACE:
                return
            self._position += 1


def _seek_array(reader: _Reader, key: str) -> None:
    """Advance ``reader`` to just past the opening bracket of top-level ``key``.

    Args:
        reader: Cursor over the document.
        key: Member whose array should be read.

    Raises:
        ValueError: If the document is not an object, the key is missing, or the
            member is not an array.
    """
    reader.skip_whitespace()
    if reader.take() != "{":
        raise ValueError("Expected a JSON object at the top level.")
    while True:
        reader.skip_whitespace()
        character = reader.peek()
        if character == "}":
            raise ValueError(f"Top-level key {key!r} not found.")
        if reader.take() != '"':
            raise ValueError("Expected a member name in the top-level object.")
        name = json.loads('"' + _read_string_body(reader))
        reader.skip_whitespace()
        if reader.take() != ":":
            raise ValueError(f"Expected ':' after member {name!r}.")
        reader.skip_whitespace()
        if name == key:
            if reader.take() != "[":
                raise ValueError(f"Top-level member {key!r} is not an array.")
            return
        _skip_value(reader)
        reader.skip_whitespace()
        separator = reader.take()
        if separator == "}":
            raise ValueError(f"Top-level key {key!r} not found.")
        if separator != ",":
            raise ValueError(f"Expected ',' between top-level members, found {separator!r}.")


def _skip_value(reader: _Reader) -> None:
    """Consume one JSON value of any shape.

    Args:
        reader: Cursor positioned at the value's first character.

    Raises:
        ValueError: If the input ends before the value does.
    """
    character = reader.peek()
    if not character:
        raise ValueError("Unexpected end of JSON.")
    if character == '"':
        reader.take()
        _read_string_body(reader)
        return
    if character in _OPENERS:
        depth = 0
        while True:
            character = reader.take()
            if not character:
                raise ValueError("Unexpected end of JSON.")
            if character == '"':
                _read_string_body(reader)
            elif character in _OPENERS:
                depth += 1
            elif character in _CLOSERS:
                depth -= 1
                if depth == 0:
                    return
        return
    while True:
        character = reader.peek()
        if not character or character in _WHITESPACE or character in ",}]":
            return
        reader.take()


def _read_string_body(reader: _Reader) -> str:
    """Consume a string body up to and including its closing quote.

    Args:
        reader: Cursor positioned just after the opening quote.

    Returns:
        The raw body including the closing quote, without the opening one.

    Raises:
        ValueError: If the input ends inside the string.
    """
    characters: list[str] = []
    while True:
        character = reader.take()
        if not character:
            raise ValueError("Unterminated string.")
        characters.append(character)
        if character == "\\":
            escaped = reader.take()
            if not escaped:
                raise ValueError("Unterminated escape sequence.")
            characters.append(escaped)
            continue
        if character == '"':
            return "".join(characters)
