"""How the processes talk: an HTTP POST whose body is a JSON header followed by raw array bytes.

Body layout: 4-byte big-endian header length, the UTF-8 JSON header, then the payload. The header
names the payload's dtype, so model updates travel as float32, feature statistics as float64 and
masked updates (secure aggregation) as uint64.

Endpoints protect themselves: a body larger than MAX_BODY_BYTES is refused before it is read, a
connection that sends nothing for IDLE_SECONDS is dropped, and at most MAX_CONNECTIONS are served at
once. A sender can also sign a message as a node (`signer`), over the path, header and payload.

With TLS (`use_tls`), endpoints serve HTTPS with a certificate from the federation's own authority,
and every client in the process trusts only that authority (see security.py).
"""
from __future__ import annotations

import hashlib
import json
import ssl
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

_DTYPES = {"float32": np.float32, "float64": np.float64, "uint64": np.uint64}
MAX_BODY_BYTES = 256 * 1024 * 1024  # a fog node's batch of a few hundred updates fits many times over
IDLE_SECONDS = 30.0  # a connection that sends nothing for this long is dropped
MAX_CONNECTIONS = 1024
_client_tls: ssl.SSLContext | None = None
_server_tls: ssl.SSLContext | None = None


def use_tls(ca: str, cert: str | None = None, key: str | None = None) -> None:
    """Turn TLS on for this process: trust only `ca`, and serve with `cert` and `key` if given."""
    global _client_tls, _server_tls
    _client_tls = ssl.create_default_context(cafile=ca)
    _client_tls.minimum_version = ssl.TLSVersion.TLSv1_2
    if cert and key:
        _server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        _server_tls.minimum_version = ssl.TLSVersion.TLSv1_2
        _server_tls.load_cert_chain(cert, key)


def tls_on() -> bool:
    return _server_tls is not None


def tls_state() -> tuple:
    return _client_tls, _server_tls


def restore_tls(state: tuple) -> None:
    global _client_tls, _server_tls
    _client_tls, _server_tls = state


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
        dtype = {np.dtype(np.float64): "float64", np.dtype(np.uint64): "uint64"}.get(payload.dtype, "float32")
        header["_dtype"] = dtype
        body = payload.astype(_DTYPES[dtype], copy=False).tobytes()
    head = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack(">I", len(head)) + head + body


def decode(data: bytes) -> Message:
    if len(data) < 4:
        raise WireError("message too short")
    (length,) = struct.unpack(">I", data[:4])
    if length > len(data) - 4:
        raise WireError("header longer than the message")
    header = json.loads(data[4 : 4 + length])
    if not isinstance(header, dict):
        raise WireError("the header must be a JSON object")
    rest = data[4 + length :]
    dtype = header.pop("_dtype", None)
    if not rest:
        return header, None
    if dtype not in _DTYPES:
        raise WireError("payload without a known dtype")
    if len(rest) % np.dtype(_DTYPES[dtype]).itemsize:
        raise WireError("payload length does not fit its dtype")
    return header, np.frombuffer(rest, dtype=_DTYPES[dtype]).copy()


def _digest(path: str, header: dict, payload: np.ndarray | None) -> bytes:
    body = {k: v for k, v in header.items() if k not in ("_node_sig", "_path")}
    h = hashlib.sha256(path.encode() + b"\0" + json.dumps(body, sort_keys=True, separators=(",", ":")).encode() + b"\0")
    if payload is not None:
        h.update(np.ascontiguousarray(payload).tobytes())
    return h.digest()


def sign_message(signer, path: str, header: dict, payload: np.ndarray | None) -> dict:
    """`signer` is (node name, key with .key.sign). Adds the node's name and signature to the header."""
    name, key = signer
    header = {**header, "_node": name}
    return {**header, "_node_sig": key.key.sign(_digest(path, header, payload)).hex()}


def message_signed_by(public_hex: str, path: str, header: dict, payload: np.ndarray | None) -> bool:
    from .security import verify_raw

    return verify_raw(public_hex, header.get("_node_sig"), _digest(path, header, payload))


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

            timeout = IDLE_SECONDS  # applies to every read and write on the connection

            def do_POST(self) -> None:  # noqa: N802 (name fixed by the base class)
                try:
                    size = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    size = -1
                if not 0 <= size <= MAX_BODY_BYTES:
                    self.send_error(413 if size > 0 else 411, "body too large" if size > 0 else "Content-Length required")
                    self.close_connection = True
                    return
                body = self.rfile.read(size)
                if len(body) < size:
                    self.close_connection = True
                    return  # the client hung up or stalled
                with endpoint._lock:  # counted on arrival, so a fog node's report includes this update
                    endpoint.bytes_in += len(body)
                    endpoint.requests += 1
                route = endpoint.routes.get(self.path)
                status = 200
                try:
                    if route is None:
                        raise WireError(f"no route {self.path}")
                    header, payload = decode(body)
                    header["_path"] = self.path  # routes that check a node's signature need it
                    reply = encode(*route(header, payload))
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

        tls = _server_tls
        slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def process_request(self, request, client_address) -> None:
                if not slots.acquire(blocking=False):  # full: refuse rather than start one more thread
                    self.shutdown_request(request)
                    return
                super().process_request(request, client_address)

            def process_request_thread(self, request, client_address) -> None:
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    slots.release()

            def finish_request(self, request, client_address) -> None:
                request.settimeout(IDLE_SECONDS)
                if tls is not None:  # the handshake runs in the connection's own thread, not the accept loop
                    try:
                        request = tls.wrap_socket(request, server_side=True)
                    except (ssl.SSLError, OSError):
                        return  # not TLS, or a client that does not trust our authority
                super().finish_request(request, client_address)

        self.httpd = Server((host, port), Handler)
        self.url = f"{'https' if tls else 'http'}://{host}:{self.httpd.server_address[1]}"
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


def post(url: str, path: str, header: dict, payload: np.ndarray | None = None, timeout: float = 120.0, wait_for: float = 30.0, signer=None) -> Message:
    """Send one message. Retries while the other side is still starting, for up to `wait_for` seconds.

    With `signer` (node name, key), the message is signed as coming from that node."""
    if signer is not None:
        if payload is not None:  # sign exactly the bytes that travel
            payload = np.ascontiguousarray(payload)
            payload = payload.astype({np.dtype(np.float64): np.float64, np.dtype(np.uint64): np.uint64}.get(payload.dtype, np.float32), copy=False)
        header = sign_message(signer, path, header, payload)
    data = encode(header, payload)
    deadline = time.monotonic() + wait_for
    while True:
        request = urllib.request.Request(url + path, data=data, method="POST", headers={"Content-Type": "application/octet-stream"})
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=_client_tls if url.startswith("https") else None) as response:
                return decode(response.read())
        except urllib.error.HTTPError as exc:
            reply, _ = decode(exc.read())
            raise WireError(f"{url}{path}: {reply.get('error', exc.code)}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            if time.monotonic() >= deadline:
                raise WireError(f"cannot reach {url}{path}: {exc}") from exc
            time.sleep(0.2)
