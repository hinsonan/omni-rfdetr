"""Resumable HTTP transfer: pooled connections, host throttling, byte ranges and resume."""

from __future__ import annotations

import io
import json
import random
import re
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from urllib3.exceptions import HTTPError as PoolHTTPError

from omni.core.storage import (
    CHUNK,
    Budget,
    atomic_json,
    cached_file,
    hash_file,
    safe_path,
    write_receipt,
)
from omni.data.sources import Source

#: HTTP status codes that honor ``Retry-After`` and warrant a retry.
_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
#: Maximum backoff sleep in seconds so a hostile ``Retry-After`` cannot hang a worker forever.
_MAX_RETRY_DELAY = 120.0
#: Redirect hops followed per request. urllib3 2.x skips redirects when ``Retry(total=False)``,
#: so redirects need a positive total even though transport retries are handled here.
_MAX_REDIRECTS = 5


def download(
    source: Source,
    relative: str,
    budget: Budget,
    *,
    attempts: int = 3,
    verbose: bool = True,
    client: HttpClient | None = None,
    host_limiter: HostLimiter | None = None,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Download with bounded retries, connection pooling, host throttling and resume.

    Args:
        source: URL and published integrity values to fetch.
        relative: Target path relative to the data root.
        budget: Shared transfer and storage budget.
        attempts: Total attempts before a transport failure is re-raised.
        verbose: Whether to print the per-file progress line; workers disable it.
        client: Optional pooled HTTP client shared across worker threads.
        host_limiter: Optional per-host concurrency limiter.
        headers: Optional extra request headers (for example API bearer tokens).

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
        req_headers = _request_headers(offset, validator, headers)
        try:
            gate = host_limiter.acquire(source.url) if host_limiter is not None else nullcontext()
            with gate, _open_stream(source.url, req_headers, client) as response:
                _consume_response(response, partial, resume, source, offset, validator, budget)
            _verify_partial(partial, source, relative)
            partial.replace(target)
            record = write_receipt(target, source.url, budget)
            if resume.exists():
                budget.spend(stored=-resume.stat().st_size)
                resume.unlink()
            return record
        except HTTPError as error:
            if error.code not in _RETRYABLE_STATUSES or attempt == attempts - 1:
                raise OSError(f"Download failed after {attempt + 1} attempts: {source.url}: {error}") from error
            time.sleep(_retry_delay(attempt, error.headers.get("Retry-After") if error.headers else None))
        except (URLError, OSError, IncompleteRead, PoolHTTPError) as error:
            if attempt == attempts - 1:
                raise OSError(f"Download failed after {attempts} attempts: {source.url}: {error}") from error
            time.sleep(_retry_delay(attempt, None))
    raise AssertionError("Unreachable download retry state")


class HostLimiter:
    """Bounded per-host concurrency semaphore shared across all download workers."""

    def __init__(self, max_per_host: int = 32, *, overrides: Mapping[str, int] | None = None) -> None:
        if max_per_host <= 0:
            raise ValueError("max_per_host must be positive.")
        self.max_per_host = max_per_host
        self._overrides = dict(overrides or {})
        self._lock = threading.Lock()
        self._semaphores: dict[str, threading.BoundedSemaphore] = {}

    @contextmanager
    def acquire(self, url: str) -> Iterator[None]:
        """Acquire one concurrency slot for ``url``'s host."""
        host = urlparse(url).netloc.lower()
        semaphore = self._semaphore_for(host)
        semaphore.acquire()
        try:
            yield
        finally:
            semaphore.release()

    def _semaphore_for(self, host: str) -> threading.BoundedSemaphore:
        """Return or create the semaphore for one normalized host name.

        Args:
            host: Lowercase ``netloc`` extracted from a URL.

        Returns:
            The bounded semaphore limiting concurrent requests to ``host``.
        """
        with self._lock:
            semaphore = self._semaphores.get(host)
            if semaphore is None:
                limit = self._overrides.get(host, self.max_per_host)
                semaphore = threading.BoundedSemaphore(max(1, limit))
                self._semaphores[host] = semaphore
            return semaphore


class HttpClient:
    """Thread-safe connection-pooled HTTP client for high-throughput parallel fetches."""

    def __init__(self, *, max_pool_size: int = 32, num_pools: int = 32, timeout: float = 60.0) -> None:
        if max_pool_size <= 0 or num_pools <= 0 or timeout <= 0:
            raise ValueError("Pool sizes and timeout must be positive.")
        self.timeout = timeout
        self._pool: Any = None
        try:
            import urllib3

            retry = urllib3.Retry(
                total=_MAX_REDIRECTS,
                redirect=_MAX_REDIRECTS,
                connect=0,
                read=0,
                status=0,
                raise_on_status=False,
            )
            self._pool = urllib3.PoolManager(
                num_pools=num_pools,
                maxsize=max_pool_size,
                retries=retry,
                timeout=timeout,
            )
        except ImportError:
            self._pool = None

    @contextmanager
    def open(self, url: str, headers: Mapping[str, str]) -> Iterator[Any]:
        """Open a streaming GET response, raising ``HTTPError`` for 4xx/5xx statuses."""
        if self._pool is None:
            with urlopen(Request(url, headers=dict(headers)), timeout=self.timeout) as response:
                yield response
            return
        response = self._pool.request(
            "GET",
            url,
            headers=dict(headers),
            preload_content=False,
            decode_content=False,
        )
        try:
            if response.status >= 400:
                raise HTTPError(url, response.status, response.reason or "HTTP error", response.headers, None)
            yield response
        finally:
            response.release_conn()

    def fetch_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        host_limiter: HostLimiter | None = None,
        attempts: int = 3,
    ) -> Any:
        """Fetch and decode a JSON API response with retries and host throttling."""
        req_headers = {"User-Agent": "omni-rfdetr-data/1", "Accept": "application/json", **dict(headers or {})}
        for attempt in range(attempts):
            try:
                gate = host_limiter.acquire(url) if host_limiter is not None else nullcontext()
                with gate, self.open(url, req_headers) as response:
                    return json.loads(response.read().decode("utf-8"))
            except HTTPError as error:
                if error.code not in _RETRYABLE_STATUSES or attempt == attempts - 1:
                    raise OSError(f"JSON fetch failed: {url}: {error}") from error
                time.sleep(_retry_delay(attempt, error.headers.get("Retry-After") if error.headers else None))
            except (URLError, OSError, IncompleteRead, PoolHTTPError) as error:
                if attempt == attempts - 1:
                    raise OSError(f"JSON fetch failed: {url}: {error}") from error
                time.sleep(_retry_delay(attempt, None))
        raise AssertionError("Unreachable JSON retry state")

    def close(self) -> None:
        """Close all pooled HTTP connections."""
        if self._pool is not None:
            self._pool.clear()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@contextmanager
def _open_stream(url: str, headers: Mapping[str, str], client: HttpClient | None) -> Iterator[Any]:
    """Open one HTTP stream using ``client`` when provided, else ``urlopen``.

    Args:
        url: Resource URL to fetch.
        headers: Request headers.
        client: Optional pooled client.

    Yields:
        An open streaming response object.
    """
    if client is not None:
        with client.open(url, headers) as response:
            yield response
        return
    with urlopen(Request(url, headers=dict(headers)), timeout=60) as response:
        yield response


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    """Compute a jittered backoff delay, honoring ``Retry-After`` when present.

    Args:
        attempt: Zero-based attempt counter.
        retry_after: Optional ``Retry-After`` header value (seconds or HTTP-date).

    Returns:
        Seconds to sleep before the next attempt, capped at ``_MAX_RETRY_DELAY``.
    """
    if retry_after:
        raw = retry_after.strip()
        try:
            return min(_MAX_RETRY_DELAY, max(0.0, float(raw)))
        except ValueError:
            try:
                target = parsedate_to_datetime(raw).timestamp()
                return min(_MAX_RETRY_DELAY, max(0.0, target - time.time()))
            except (TypeError, ValueError):
                pass
    base = float(2**attempt)
    return min(_MAX_RETRY_DELAY, base + random.uniform(0.0, 0.5 * base))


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


def _request_headers(
    offset: int,
    validator: str | None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build request headers, adding a pinned byte range when resuming.

    Args:
        offset: Bytes already present in the partial file.
        validator: ETag or Last-Modified value the range must still match.
        extra: Optional caller-provided headers merged before range headers.

    Returns:
        Headers for the download request; identity encoding keeps ranges byte-exact.
    """
    headers = {"User-Agent": "omni-rfdetr-data/1", "Accept-Encoding": "identity"}
    if extra:
        headers.update(extra)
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
    reserved = remaining or 0
    if reserved:
        budget.reserve_bytes(reserved, network=True)
    received = 0
    try:
        atomic_json(
            resume,
            {
                "url": source.url,
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            },
            budget=budget,
        )
        with partial.open("ab" if append else "wb") as stream:
            while remaining is None or received < remaining:
                if remaining is None:
                    allowance = budget.transfer_allowance()
                    if allowance <= 0:
                        raise ValueError("Transfer budget reached before response completion.")
                    read_size = min(CHUNK, allowance)
                else:
                    read_size = min(CHUNK, remaining - received)
                chunk = response.read(read_size)
                if not chunk:
                    break
                if remaining is None:
                    budget.check(len(chunk), network=True)
                if reserved:
                    step = min(reserved, len(chunk))
                    budget.release_bytes(step, network=True)
                    reserved -= step
                budget.spend(transferred=len(chunk), stored=len(chunk))
                stream.write(chunk)
                received += len(chunk)
    finally:
        if reserved:
            budget.release_bytes(reserved, network=True)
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
