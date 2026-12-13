"""Pooled HTTP client behaviour: redirects, error statuses and JSON decoding."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

import pytest

from omni.data.transfer import HttpClient

_PAYLOAD = b"\xff\xd8\xff\xe0not-really-a-jpeg"


class _Handler(BaseHTTPRequestHandler):
    """Serve a direct payload, a redirect to it, a JSON body and a 404."""

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        """Route one request by path and write the canned response."""
        if self.path == "/image":
            self.send_response(200)
            self.send_header("Content-Length", str(len(_PAYLOAD)))
            self.end_headers()
            self.wfile.write(_PAYLOAD)
        elif self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/image")
            self.end_headers()
            self.wfile.write(b"Found. Redirecting to /image")
        elif self.path == "/json":
            body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *args: object) -> None:
        """Silence the per-request access log."""
        del args


@pytest.fixture
def base() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_redirect_is_followed_to_the_payload(base: str) -> None:
    with HttpClient(timeout=10) as client, client.open(f"{base}/redirect", {}) as response:
        assert response.status == 200
        assert response.read() == _PAYLOAD


def test_error_status_raises(base: str) -> None:
    with HttpClient(timeout=10) as client, pytest.raises(HTTPError):
        with client.open(f"{base}/missing", {}):
            pass


def test_json_body_is_decoded(base: str) -> None:
    with HttpClient(timeout=10) as client:
        assert client.fetch_json(f"{base}/json") == {"ok": True}
