"""How the processes talk: an HTTP POST whose body is a JSON header followed by raw array bytes.

Body layout: 4-byte big-endian header length, the UTF-8 JSON header, then the payload. The header
names the payload's dtype, so model updates travel as float32 and feature statistics as float64.
Only the standard library is used, so a fog node needs nothing beyond the project's requirements.
"""
from __future__ import annotations

import json
import struct
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import numpy as np

Message = tuple[dict, np.ndarray | None]
Route = Callable[[dict, np.ndarray | None], Message]

_DTYPES = {"float32": np.float32, "float64": np.float64}


class WireError(Exception):
    pass


def process_stats() -> dict:
    """CPU time used by this process and its peak memory, where the platform reports them."""
    stats = {"cpu_seconds": round(time.process_time(), 3), "peak_memory_mb": None}
    try:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["peak_memory_mb"] = round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:  # Windows
        pass
    return stats


def encode(header: dict, payload: np.ndarray | None = None) -> bytes:
    header = dict(header)
    body = b""
    if payload is not None:
        payload = np.ascontiguousarray(payload)
        dtype = "float64" if payload.dtype == np.float64 else "float32"
        header["_dtype"] = dtype
        body = payload.astype(_DTYPES[dtype], copy=False).tobytes()
    head = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">I", len(head)) + head + body


def decode(data: bytes) -> Message:
    if len(data) < 4:
        raise WireError("message too short")
    (length,) = struct.unpack(">I", data[:4])
    header = json.loads(data[4 : 4 + length])
    rest = data[4 + length :]
    dtype = header.pop("_dtype", None)
    if not rest:
        return header, None
    if dtype not in _DTYPES:
        raise WireError("payload without a known dtype")
    return header, np.frombuffer(rest, dtype=_DTYPES[dtype]).copy()


class Endpoint:
    """A small threaded HTTP server. Each route takes and returns (header, payload)."""

    def __init__(self, routes: dict[str, Route], host: str = "127.0.0.1", port: int = 0) -> None:
        self.routes = routes
        self.bytes_in = 0
        self.bytes_out = 0
        self.requests = 0
        self._lock = threading.Lock()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 (name fixed by the base class)
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with endpoint._lock:  # counted on arrival, so a fog node's report includes this update
                    endpoint.bytes_in += len(body)
                    endpoint.requests += 1
                route = endpoint.routes.get(self.path)
                status = 200
                try:
                    if route is None:
                        raise WireError(f"no route {self.path}")
                    reply = encode(*route(*decode(body)))
                except Exception as exc:  # The caller gets the reason instead of a dropped connection.
                    status, reply = 500, encode({"error": f"{type(exc).__name__}: {exc}"})
                with endpoint._lock:
                    endpoint.bytes_out += len(reply)
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args) -> None:
                pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://{host}:{self.httpd.server_address[1]}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "Endpoint":
        self._thread.start()
        return self

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def traffic(self) -> dict:
        with self._lock:
            return {"bytes_in": self.bytes_in, "bytes_out": self.bytes_out, "requests": self.requests}


def post(url: str, path: str, header: dict, payload: np.ndarray | None = None, timeout: float = 120.0, wait_for: float = 30.0) -> Message:
    """Send one message. Retries while the other side is still starting, for up to `wait_for` seconds."""
    data = encode(header, payload)
    deadline = time.monotonic() + wait_for
    while True:
        request = urllib.request.Request(url + path, data=data, method="POST", headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return decode(response.read())
        except urllib.error.HTTPError as exc:
            reply, _ = decode(exc.read())
            raise WireError(f"{url}{path}: {reply.get('error', exc.code)}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            if time.monotonic() >= deadline:
                raise WireError(f"cannot reach {url}{path}: {exc}") from exc
            time.sleep(0.2)
