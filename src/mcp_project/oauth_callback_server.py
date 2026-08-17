"""Local HTTP server that catches OAuth redirect callbacks for the
Slack/Teams "connect account" tools (see slack_connector.py,
teams_connector.py).

Both platforms need a redirect_uri to send the browser back to after the
user logs in and approves access. Since this whole server runs on the
user's own machine, that redirect target is just localhost - this module
is the one small piece of plumbing that catches it.

Started lazily, on the first connect_*_account() call, and kept alive for
the rest of the process's life (like the MCP server itself) rather than
spun up per request. Slack and Teams share the one port, routed by path,
so connecting both doesn't need two listeners.
"""

import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

CALLBACK_HOST = "127.0.0.1"
CALLBACK_PORT = int(os.environ.get("MCP_OAUTH_CALLBACK_PORT", "8766"))

_server: HTTPServer | None = None
_server_lock = threading.Lock()
_waiters: dict[str, "callable"] = {}


class _CallbackHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002 - matches BaseHTTPRequestHandler's signature
        pass  # the MCP server talks to its client over stdio - keep stdout clean

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        handler = _waiters.get(parsed.path)

        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        if handler is None:
            self.wfile.write(b"<html><body>Unexpected callback - nothing was waiting on this path.</body></html>")
            return
        handler(query)
        self.wfile.write(b"<html><body>Connected. You can close this tab and return to the chat.</body></html>")


def ensure_server_running(port: int = CALLBACK_PORT) -> None:
    global _server
    with _server_lock:
        if _server is not None:
            return
        _server = HTTPServer((CALLBACK_HOST, port), _CallbackHandler)
        thread = threading.Thread(target=_server.serve_forever, daemon=True)
        thread.start()


def register_callback(path: str, handler, port: int = CALLBACK_PORT) -> str:
    """Registers `handler(query_params: dict)` to run the next time (and
    every time) a GET request hits `path` on the local callback server,
    and returns the full redirect_uri to use in an OAuth authorize URL.
    Starts the server first if it isn't already running."""
    ensure_server_running(port=port)
    _waiters[path] = handler
    return f"http://{CALLBACK_HOST}:{port}{path}"


def reset_for_tests() -> None:
    """Test-only: shuts down the server and clears registered callbacks so
    each test starts from a clean slate instead of sharing state (or a
    bound port) with whatever ran before it."""
    global _server
    with _server_lock:
        if _server is not None:
            _server.shutdown()
            _server.server_close()
            _server = None
        _waiters.clear()
