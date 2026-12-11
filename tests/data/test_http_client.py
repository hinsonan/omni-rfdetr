"""Pooled HTTP client behaviour: redirects, error statuses and JSON decoding."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


class HttpClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def test_redirect_is_followed_to_the_payload(self) -> None:
        with HttpClient(timeout=10) as client:
            with client.open(f"{self.base}/redirect", {}) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.read(), _PAYLOAD)

    def test_error_status_raises(self) -> None:
        from urllib.error import HTTPError

        with HttpClient(timeout=10) as client:
            with self.assertRaises(HTTPError):
                with client.open(f"{self.base}/missing", {}):
                    pass

    def test_json_body_is_decoded(self) -> None:
        with HttpClient(timeout=10) as client:
            self.assertEqual(client.fetch_json(f"{self.base}/json"), {"ok": True})


if __name__ == "__main__":
    unittest.main()
