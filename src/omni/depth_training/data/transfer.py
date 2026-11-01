"""Resumable HTTP transfer: archives, byte ranges and validator-aware resume."""

from __future__ import annotations

import io
import json
import re
import time
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from omni.depth_training.core.storage import (
    CHUNK,
    Budget,
    atomic_json,
    cached_file,
    hash_file,
    safe_path,
    write_receipt,
)
from omni.depth_training.data.sources import Source


def download(
    source: Source, relative: str, budget: Budget, *, attempts: int = 3, verbose: bool = True
) -> dict[str, Any]:
    """Download with bounded retries, validator-aware resume and atomic completion.

    Args:
        source: URL and published integrity values to fetch.
        relative: Target path relative to the data root.
        budget: Shared transfer and storage budget.
        attempts: Total attempts before a transport failure is re-raised.
        verbose: Whether to print the per-file progress line; workers disable it.

    Returns:
        The stored-file receipt.

    Raises:
        ValueError: If a cached file fails integrity/source checks.
        OSError: If every attempt fails in transport.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least 1.")
    target = safe_path(budget.root, relative)
    cached = cached_file(target, source.url, budget.root)
    if cached is not None:
        return cached
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = safe_path(budget.root, relative + ".part")
    resume = safe_path(budget.root, relative + ".part.json")
    if verbose:
        print(f"Downloading {relative}", flush=True)
    for attempt in range(attempts):
        state = json.loads(resume.read_text()) if resume.exists() else {}
        offset, validator = _resume_state(partial, state, source)
        headers = _request_headers(offset, validator)
        try:
            with urlopen(Request(source.url, headers=headers), timeout=60) as response:
                _consume_response(response, partial, resume, source, offset, validator, budget)
            _verify_partial(partial, source, relative)
            partial.replace(target)
            record = write_receipt(target, source.url, budget)
            if resume.exists():
                budget.spend(stored=-resume.stat().st_size)
                resume.unlink()
            return record
        except (HTTPError, URLError, OSError, IncompleteRead) as error:
            if attempt == attempts - 1:
                raise OSError(f"Download failed after {attempts} attempts: {source.url}: {error}") from error
            time.sleep(2**attempt)
    raise AssertionError("Unreachable download retry state")


def _resume_state(partial: Path, state: dict[str, Any], source: Source) -> tuple[int, str | None]:
    """Decide how much of an earlier partial download may be reused.

    Args:
        partial: ``.part`` file of the target, if one exists.
        state: Sidecar state from the previous attempt; may be empty.
        source: Source being downloaded, whose URL must match the recorded one.

    Returns:
        A tuple of:
            offset: Bytes already present and safe to keep.
            validator: ETag or Last-Modified value the resumed range must match.

    Raises:
        ValueError: If a partial file exists but belongs to another URL.
    """
    if partial.exists() and state.get("url") != source.url:
        raise ValueError(f"Unmanaged partial download: {partial}")
    offset = partial.stat().st_size if partial.exists() else 0
    return offset, state.get("etag") or state.get("last_modified")


def _request_headers(offset: int, validator: str | None) -> dict[str, str]:
    """Build request headers, adding a pinned byte range when resuming.

    Args:
        offset: Bytes already present in the partial file.
        validator: ETag or Last-Modified value the range must still match.

    Returns:
        Headers for the download request; identity encoding keeps ranges byte-exact.
    """
    headers = {"User-Agent": "omni-rfdetr-data/1", "Accept-Encoding": "identity"}
    if offset and validator:
        headers.update({"Range": f"bytes={offset}-", "If-Range": validator})
    return headers


def _consume_response(
    response: Any,
    partial: Path,
    resume: Path,
    source: Source,
    offset: int,
    validator: str | None,
    budget: Budget,
) -> None:
    """Stream one HTTP response into the partial file and record its validators.

    Args:
        response: Open response whose body is read to exhaustion.
        partial: ``.part`` file, appended to or restarted.
        resume: Sidecar state file rewritten with this response's validators.
        source: Source being downloaded, recorded by URL.
        offset: Bytes already present before this response.
        validator: Validator sent with the range request, if any.
        budget: Shared transfer and storage budget, debited as bytes arrive.

    Raises:
        ValueError: If the transfer budget runs out mid-response.
        OSError: If the body ends short or a byte range is still incomplete.
    """
    append = bool(offset and validator and response.status == 206)
    total = _content_range_total(response, offset)
    length = response.headers.get("Content-Length")
    remaining = int(length) if length is not None else None
    if not append:
        budget.spend(stored=-offset)
        if partial.exists():
            partial.write_bytes(b"")
    if remaining is not None:
        budget.check(remaining, network=True)
    atomic_json(
        resume,
        {
            "url": source.url,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
        },
        budget=budget,
    )
    received = 0
    with partial.open("ab" if append else "wb") as stream:
        while remaining is None or received < remaining:
            allowance = budget.transfer_allowance()
            if allowance <= 0:
                raise ValueError("Transfer budget reached before response completion.")
            read_size = min(CHUNK, allowance, remaining - received if remaining is not None else CHUNK)
            chunk = response.read(read_size)
            if not chunk:
                break
            budget.check(len(chunk))
            budget.spend(transferred=len(chunk), stored=len(chunk))
            stream.write(chunk)
            received += len(chunk)
    if remaining is not None and received != remaining:
        raise OSError("Incomplete HTTP response; the partial download can be resumed.")
    if total is not None and partial.stat().st_size != total:
        raise OSError("Partial byte-range response; more bytes are needed before publishing the file.")


def _content_range_total(response: Any, offset: int) -> int | None:
    """Read the full resource size from a ``206`` response's ``Content-Range``.

    Args:
        response: Response that may carry a byte range.
        offset: Offset the range was requested from, which must match.

    Returns:
        The total resource size, or ``None`` when the response is not partial.

    Raises:
        ValueError: If the range is malformed, starts elsewhere, or is already complete.
    """
    if response.status != 206:
        return None
    interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if interval is None or int(interval[1]) != offset or int(interval[2]) >= int(interval[3]):
        raise ValueError("Server returned an unexpected byte range; refusing to combine downloads.")
    return int(interval[3])


def _verify_partial(partial: Path, source: Source, relative: str) -> None:
    """Check a finished download against the source's size and digests.

    Args:
        partial: Completed ``.part`` file about to be published.
        source: Expected size, MD5 and SHA256; unset values are skipped.
        relative: Path used only in error messages.

    Raises:
        ValueError: If the size or a published digest disagrees with the source.
    """
    if source.size is not None and partial.stat().st_size != source.size:
        raise ValueError(f"Unexpected source size: {relative}")
    for algorithm, expected in (("md5", source.md5), ("sha256", source.sha256)):
        if expected is not None and hash_file(partial, algorithm) != expected:
            raise ValueError(f"Published {algorithm} mismatch for {relative}; inspect the partial file.")


class RangeReader(io.RawIOBase):
    """Seekable, validator-pinned HTTP file for ZIP/HDF5 subsets, never a full fallback.

    Byte-range traffic counts toward the command transfer cap. It is held in a
    bounded read cache, not counted as a downloaded archive on disk. ZIP CRC checks
    and SHA256 receipts verify the selected extracted members.
    """

    def __init__(self, url: str, budget: Budget) -> None:
        super().__init__()
        self.url, self.budget, self.position = url, budget, 0
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
            self.validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
        if not self.validator:
            raise ValueError("Remote ZIP has no stable validator; refusing potentially mixed-version ranges.")
        self.cache_start, self.cache = 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek origin.")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError("Cannot seek before the archive.")
        self.position = position
        return position

    def read(self, size: int = -1) -> bytes:
        size = max(0, self.size - self.position) if size < 0 else min(size, max(0, self.size - self.position))
        if not size:
            return b""
        start = self.position
        if self.cache_start <= start and start + size <= self.cache_start + len(self.cache):
            self.position += size
            return self.cache[start - self.cache_start : start - self.cache_start + size]
        # Coalesce tiny ZIP header/name reads, without ever reading a whole drive.
        length = min(max(size, 65536), self.size - start)
        if length > 32 * CHUNK:
            raise ValueError("Remote archive requested an unexpectedly large metadata read.")
        if self.budget.transfer_allowance() < length:
            raise ValueError("Transfer budget exceeded while reading selected ZIP ranges.")
        headers = {
            "Range": f"bytes={start}-{start + length - 1}",
            "If-Range": self.validator,
            "Accept-Encoding": "identity",
            "User-Agent": "omni-rfdetr-data/1",
        }
        for attempt in range(3):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=60) as response:
                    expected = f"bytes {start}-{start + length - 1}/{self.size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Remote ZIP changed or byte ranges are unsupported; no whole-drive fallback.")
                    chunks, received = [], 0
                    while received < length:
                        if self.budget.transfer_allowance() < length - received:
                            raise ValueError("Transfer budget exceeded while retrying ZIP ranges.")
                        chunk = response.read(min(CHUNK, length - received))
                        if not chunk:
                            raise OSError("Truncated remote ZIP range.")
                        self.budget.spend(transferred=len(chunk))
                        received += len(chunk)
                        chunks.append(chunk)
                payload = b"".join(chunks)
                self.cache_start, self.cache = start, payload if len(payload) <= CHUNK else b""
                self.position += size
                return payload[:size]
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("Unreachable range retry state")

    def readinto(self, buffer: Any) -> int:
        payload = self.read(len(buffer))
        buffer[: len(payload)] = payload
        return len(payload)
