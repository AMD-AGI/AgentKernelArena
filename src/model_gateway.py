# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Model gateway of a token-budget task: counts every model request and refuses them once a limit is reached.

A CLI's own usage report arrives when a session ends, is in that CLI's format, and need not cover its
sub-agents or context compaction. In a ``budget_mode: tokens`` task the CLI is pointed at this gateway
instead of its provider::

    CLI --http--> 127.0.0.1:<port>/<route>/v1/...  --https-->  the provider

The gateway runs as a thread of the worker, for the duration of one agent launch. For every request it

* forwards the request and the response unchanged, except that it asks the provider for an uncompressed
  response so that it can read it;
* reads the usage the provider reports for a generation request (the Messages, Responses and
  chat-completions APIs; streamed or not) and feeds it to the task's ``TokenMeter``;
* answers a generation request with the provider's own error shape (HTTP 400, which the CLIs do not
  retry) once the meter says a limit is reached.

It holds no credentials: the CLI's own headers are forwarded. It writes no headers, bodies or query
strings anywhere; the request log holds the method, path, status, model name, usage and timing. It
reaches only the upstreams a launcher registered, so it cannot be used to reach other hosts. Its
address carries a random path component that only this task's CLI is given: worker containers share
the host's network, and another task's processes must not be able to spend this task's budget.

It is a meter, not a jail: a process that has the provider's credentials can still call the provider
directly, and that use is not counted. Which CLIs go through the gateway is decided by each launcher
(``agents/<name>/``), which calls ``endpoint`` with its provider's base URL.
"""
from __future__ import annotations

from base64 import b64encode
from contextlib import contextmanager
from contextvars import ContextVar
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import socket
import ssl
import threading
import time
from typing import Any, Iterator, MutableMapping
from urllib.parse import SplitResult, unquote, urlsplit
from urllib.request import getproxies, proxy_bypass

LOG_NAME = "model_gateway.jsonl"
# A provider may think for minutes before the first byte of a response that is not streamed.
UPSTREAM_TIMEOUT_S = 900.0
# Largest response that is not a stream and is still read for its usage.
MAX_JSON_BYTES = 64 * 1024 * 1024
HOP_BY_HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
                        "trailer", "trailers", "transfer-encoding", "upgrade", "proxy-connection"})
# Generation endpoints by the end of their path, and how their usage fields add up
# (``agent_token_budget.CONVENTIONS``).
GENERATION = {"/messages": ("messages", "cache_separate"), "/chat/completions": ("chat", "cache_included"),
              "/responses": ("responses", "cache_included")}
REFUSAL = ("The model budget of this task is used up ({reason}). No further model requests are accepted; "
           "the files at the candidate paths are evaluated as they are.")

_ACTIVE: ContextVar["ModelGateway | None"] = ContextVar("aka_model_gateway", default=None)


class _Usage:
    """Reads the usage a provider reports for one generation response, streamed or not."""

    def __init__(self, kind: str):
        self.kind = kind
        # Decided from the response itself: a CLI may compress its request, and not every provider
        # labels an event stream as one.
        self.streamed: bool | None = None
        self.usage: dict[str, Any] | None = None
        self.model: str | None = None
        # Set by the event that ends a streamed response: its usage is final from then on.
        self.complete = False
        self._buffer = bytearray()
        self._overflow = False

    def feed(self, chunk: bytes) -> None:
        if self._overflow:
            return
        self._buffer += chunk
        if self.streamed is None:
            start = bytes(self._buffer[:64]).lstrip()
            if not start:
                return
            self.streamed = start[:1] not in (b"{", b"[")
        if not self.streamed:
            if len(self._buffer) > MAX_JSON_BYTES:
                self._overflow, self._buffer = True, bytearray()
            return
        *lines, rest = self._buffer.split(b"\n")
        self._buffer = bytearray(rest)
        for line in lines:
            # Most events are text deltas; only the ones that carry usage or end the response are parsed.
            if line.startswith(b"data:") and (b'"usage"' in line or b'"message_stop"' in line):
                self._event(line[5:])

    def finish(self) -> None:
        if self.streamed:
            if self._buffer.startswith(b"data:") and b'"usage"' in self._buffer:
                self._event(bytes(self._buffer[5:]))
        elif not self._overflow:
            body = _json(bytes(self._buffer))
            if isinstance(body, dict):
                self._take(body.get("usage"), body.get("model"))
        self._buffer = bytearray()

    def _event(self, data: bytes) -> None:
        event = _json(data)
        if not isinstance(event, dict):
            return
        if self.kind == "messages":
            if event.get("type") == "message_start" and isinstance(event.get("message"), dict):
                self._take(event["message"].get("usage"), event["message"].get("model"))
            elif event.get("type") == "message_delta":
                # Cumulative: later values replace the ones the response started with.
                self._take(event.get("usage"), None, merge=True)
            elif event.get("type") == "message_stop":
                self.complete = True
        elif self.kind == "responses":
            response = event.get("response")
            if isinstance(response, dict) and isinstance(response.get("usage"), dict):
                self._take(response["usage"], response.get("model"))
                self.complete = True  # response.completed, .incomplete or .failed
            elif isinstance(response, dict):
                self._take(None, response.get("model"))
        else:
            self._take(event.get("usage"), event.get("model"))
            self.complete = isinstance(event.get("usage"), dict)  # the chunk after the last choice

    def _take(self, usage: Any, model: Any, merge: bool = False) -> None:
        if isinstance(model, str) and model:
            self.model = model
        if not isinstance(usage, dict):
            return
        numbers = {name: value for name, value in usage.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)}
        if numbers:
            self.usage = {**(self.usage or {}), **numbers} if merge else numbers


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "aka-model-gateway"
    sys_version = ""

    def log_message(self, *args: Any) -> None:  # request lines can carry query strings: never log them
        pass

    def _serve(self) -> None:
        self.server.gateway._serve(self)  # type: ignore[attr-defined]

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _serve


class ModelGateway:
    """One task launch's gateway. Starts listening when the first upstream is registered."""

    def __init__(self, meter: Any, *, log_path: Path | None = None, upstream_timeout: float = UPSTREAM_TIMEOUT_S):
        self.meter, self.log_path, self.upstream_timeout = meter, log_path, upstream_timeout
        self._lock = threading.Lock()
        self._routes: list[tuple[SplitResult, ssl.SSLContext | None]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        # Sockets of the requests in flight. http.client drops its own reference to the socket of a
        # response that ends with the connection, so the gateway keeps one to be able to end it.
        self._upstreams: set[socket.socket] = set()
        self._closed = False
        self._in_flight = 0
        # Part of every route: known to this task's CLI only, never logged.
        self._key = secrets.token_urlsafe(12)
        self._counts = {"requests": 0, "generation_requests": 0, "metered_responses": 0,
                        "unmetered_responses": 0, "incomplete_responses": 0, "refused_requests": 0,
                        "upstream_errors": 0}
        self._models: dict[str, dict[str, float]] = {}
        self._upstream_seconds = 0.0

    # -- set-up ----------------------------------------------------------------------------------

    def endpoint(self, upstream: str, *, ca_file: str | None = None) -> str:
        """The local base URL that forwards to ``upstream``; use it where the CLI takes a base URL."""
        target = urlsplit(upstream.rstrip("/"))
        if target.scheme not in ("http", "https") or not target.hostname or target.query or target.fragment:
            raise ValueError("A model gateway upstream must be an http(s) base URL without a query")
        context = None
        if target.scheme == "https":
            context = ssl.create_default_context()
            if ca_file:
                context.load_verify_locations(ca_file)
        with self._lock:
            if self._closed:
                raise RuntimeError("The model gateway of this task is closed")
            for index, (known, _) in enumerate(self._routes):
                if known == target:
                    break
            else:
                self._routes.append((target, context))
                index = len(self._routes) - 1
            if self._server is None:
                self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
                self._server.daemon_threads = True
                self._server.gateway = self  # type: ignore[attr-defined]
                self._thread = threading.Thread(target=self._server.serve_forever, args=(0.1,), name="aka-model-gateway",
                                                daemon=True)
                self._thread.start()
            return f"http://127.0.0.1:{self._server.server_address[1]}/{self._key}-{index}"

    def close(self) -> None:
        """Stop listening and end the requests still in flight, so that their usage is counted."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            server, thread, upstreams = self._server, self._thread, list(self._upstreams)
        if server is None:
            return
        server.shutdown()
        server.server_close()
        for upstream in upstreams:
            _end(upstream)
        if thread is not None:
            thread.join(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with self._lock:
                if not self._in_flight:
                    break
            time.sleep(0.05)

    def record(self) -> dict[str, Any] | None:
        """What the gateway saw, for the task's evidence; ``None`` when no CLI was routed through it."""
        with self._lock:
            if self._server is None:
                return None
            return {**self._counts, "upstream_seconds": round(self._upstream_seconds, 1),
                    "upstreams": [target.hostname for target, _ in self._routes],
                    "models": {name: dict(values) for name, values in sorted(self._models.items())}}

    # -- one request -----------------------------------------------------------------------------

    def _serve(self, handler: _Handler) -> None:
        started = time.monotonic()
        route, _, rest = handler.path.lstrip("/").partition("/")
        path, _, query = rest.partition("?")
        path = "/" + path
        entry: dict[str, Any] = {"t": round(time.time(), 3), "method": handler.command, "path": path}
        with self._lock:
            self._in_flight += 1
        try:
            body = _request_body(handler)
            key, _, index = route.rpartition("-")
            with self._lock:
                known = (self._routes[int(index)] if secrets.compare_digest(key, self._key) and index.isdigit()
                         and int(index) < len(self._routes) else None)
                self._counts["requests"] += 1
            if known is None:
                self._reply(handler, 404, _error("chat", "Unknown model gateway route"))
                entry["status"] = 404
                return
            target, context = known
            entry["upstream"] = target.hostname
            if handler.headers.get("Upgrade"):
                # The gateway reads HTTP responses only; 426 sends a CLI that tried WebSocket back to HTTPS.
                entry["status"] = 426
                self._reply(handler, 426, _error("chat", "The model gateway serves HTTP requests only"))
                return
            kind, convention = next((value for suffix, value in GENERATION.items()
                                     if handler.command == "POST" and path.endswith(suffix)), (None, None))
            reader = None
            if kind:
                entry["kind"] = kind
                request = _json(body)
                request = request if isinstance(request, dict) else {}
                if isinstance(request.get("model"), str):
                    entry["model"] = request["model"]
                with self._lock:
                    self._counts["generation_requests"] += 1
                reason = self.meter.stop_reason()
                if reason:
                    self.meter.refused()
                    with self._lock:
                        self._counts["refused_requests"] += 1
                    entry.update(status=400, refused=reason)
                    self._reply(handler, 400, _error(kind, REFUSAL.format(reason=reason)))
                    return
                reader = _Usage(kind)
            self._forward(handler, target, context, path + (f"?{query}" if query else ""), body, reader, entry,
                          convention)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            entry["incomplete"] = True
            handler.close_connection = True
        except Exception as error:  # noqa: BLE001 - one request must not take the gateway down
            entry["error"] = type(error).__name__
            handler.close_connection = True
        finally:
            entry["seconds"] = round(time.monotonic() - started, 3)
            self._log(entry)
            with self._lock:
                self._counts["incomplete_responses"] += bool(entry.get("incomplete") and entry.get("kind"))
                self._in_flight -= 1

    def _forward(self, handler: _Handler, target: SplitResult, context: ssl.SSLContext | None, path: str,
                 body: bytes, reader: _Usage | None, entry: dict[str, Any], convention: str | None) -> None:
        headers = [(name, value) for name, value in handler.headers.items()
                   if name.lower() not in HOP_BY_HOP
                   and name.lower() not in ("host", "content-length", "accept-encoding", "expect")]
        headers.append(("Accept-Encoding", "identity"))
        if body or handler.command in ("POST", "PUT", "PATCH"):
            headers.append(("Content-Length", str(len(body))))
        connection = _connect(target, context, self.upstream_timeout)
        waited = time.monotonic()
        sent_status = False
        upstream = None
        try:
            try:
                connection.connect()
                upstream = connection.sock
                with self._lock:
                    if self._closed:
                        raise ConnectionAbortedError("the model gateway is closed")
                    self._upstreams.add(upstream)
                connection.putrequest(handler.command, (target.path or "") + path, skip_host=True,
                                      skip_accept_encoding=True)
                connection.putheader("Host", target.netloc.rpartition("@")[2])
                for name, value in headers:
                    connection.putheader(name, value)
                connection.endheaders(body or None)
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as error:
                with self._lock:
                    self._counts["upstream_errors"] += 1
                entry.update(status=502, error=type(error).__name__)
                self._reply(handler, 502, _error(reader.kind if reader else "chat",
                                                 "The model gateway could not reach the provider", "api_error"))
                return
            entry.update(status=response.status, first_byte_s=round(time.monotonic() - waited, 3))
            has_body = handler.command != "HEAD" and response.status >= 200 and response.status not in (204, 304)
            length = response.getheader("Content-Length")
            chunked = has_body and length is None and handler.request_version != "HTTP/1.0"
            handler.send_response_only(response.status, response.reason)
            for name, value in response.getheaders():
                if name.lower() not in HOP_BY_HOP and name.lower() != "content-length":
                    handler.send_header(name, value)
            if length is not None:
                handler.send_header("Content-Length", length)
            elif chunked:
                handler.send_header("Transfer-Encoding", "chunked")
            elif has_body:
                handler.close_connection = True
            handler.end_headers()
            sent_status = True
            # The usage is counted before the CLI sees the end of the response (the event that ends a
            # stream, the last byte of a document), so that the request it sends next is checked against
            # everything it has been answered.
            remaining = int(length) if length is not None and length.isdigit() else None
            while has_body:
                try:
                    chunk = response.read1(65536)
                except (OSError, http.client.HTTPException):
                    entry["incomplete"] = True  # the provider, or close(), ended the response early
                    handler.close_connection = True
                    break
                if not chunk:
                    # The end of a response without a length looks the same when close() cut it short.
                    if self._closed or (remaining or 0) > 0:
                        entry["incomplete"] = True
                        handler.close_connection = True
                    break
                if reader is not None:
                    reader.feed(chunk)
                    if reader.complete:  # counted before the CLI is told that the response has ended
                        self._count(reader, convention, entry)
                        reader = None
                if remaining is not None:
                    remaining -= len(chunk)
                    if remaining <= 0 and reader is not None:
                        self._count(reader, convention, entry)
                        reader = None
                handler.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunked else chunk)
            if chunked and not entry.get("incomplete"):
                if reader is not None:
                    self._count(reader, convention, entry)
                    reader = None
                handler.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            entry["incomplete"] = True  # the CLI went away: stop the provider's generation as well
            handler.close_connection = True
        finally:
            _end(upstream)
            connection.close()
            with self._lock:
                self._upstreams.discard(upstream)
                self._upstream_seconds += time.monotonic() - waited
            if reader is not None and sent_status:
                self._count(reader, convention, entry)

    def _count(self, reader: _Usage, convention: str | None, entry: dict[str, Any]) -> None:
        reader.finish()
        model = reader.model or entry.get("model") or "unknown"
        entry["model"] = model
        if reader.usage and entry.get("status") == 200:
            entry["usage"] = reader.usage
            self.meter.observe(reader.usage, convention=convention, source="gateway")
            from src.tools.agent_token_budget import classify
            counted = classify(reader.usage, convention)
            with self._lock:
                self._counts["metered_responses"] += 1
                totals = self._models.setdefault(model, {"responses": 0, "context_tokens": 0, "output_tokens": 0})
                totals["responses"] += 1
                for name, value in counted.items():
                    totals[name] += value
        elif entry.get("status") == 200:
            with self._lock:
                self._counts["unmetered_responses"] += 1

    def _reply(self, handler: _Handler, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        handler.send_response_only(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(body)

    def _log(self, entry: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        try:
            with self._lock, open(self.log_path, "a", encoding="utf-8") as log:
                log.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError:
            pass  # the counts are in memory; a log line must not fail a model request


def _json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except ValueError:
        return None


def _error(kind: str, message: str, error_type: str = "invalid_request_error") -> dict[str, Any]:
    if kind == "messages":
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"error": {"message": message, "type": error_type, "param": None, "code": "aka_model_gateway"}}


def _request_body(handler: BaseHTTPRequestHandler) -> bytes:
    if "chunked" in (handler.headers.get("Transfer-Encoding") or "").lower():
        chunks = []
        while True:
            size = int(handler.rfile.readline(1024).split(b";")[0].strip() or b"0", 16)
            if size == 0:
                while handler.rfile.readline(65536).strip():
                    pass  # trailers
                return b"".join(chunks)
            chunks.append(handler.rfile.read(size))
            handler.rfile.readline(8)
    length = int(handler.headers.get("Content-Length") or 0)
    return handler.rfile.read(length) if length > 0 else b""


def _connect(target: SplitResult, context: ssl.SSLContext | None, timeout: float) -> http.client.HTTPConnection:
    host = target.hostname or ""
    if target.scheme != "https":
        return http.client.HTTPConnection(host, target.port or 80, timeout=timeout)
    proxy = getproxies().get("https")
    if proxy and not proxy_bypass(host):
        through = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
        connection = http.client.HTTPSConnection(through.hostname or "", through.port or 8080, timeout=timeout,
                                                 context=context)
        headers = {}
        if through.username:
            secret = f"{unquote(through.username)}:{unquote(through.password or '')}".encode()
            headers["Proxy-Authorization"] = "Basic " + b64encode(secret).decode()
        connection.set_tunnel(host, target.port or 443, headers=headers)
        return connection
    return http.client.HTTPSConnection(host, target.port or 443, timeout=timeout, context=context)


def _end(upstream: socket.socket | None) -> None:
    """End a request in flight: a read another thread is blocked in returns; ``close()`` would not do that."""
    try:
        if upstream is not None:
            upstream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


# -- what the framework and the launchers call -------------------------------------------------------

@contextmanager
def serving(meter: Any, *, log_path: Path | None = None) -> Iterator["ModelGateway | None"]:
    """Offer a gateway to the launchers inside this block; a no-op when the task has no token meter."""
    if meter is None:
        yield None
        return
    gateway = ModelGateway(meter, log_path=log_path)
    token = _ACTIVE.set(gateway)
    try:
        yield gateway
    finally:
        _ACTIVE.reset(token)
        gateway.close()


def endpoint(upstream: str, *, ca_file: str | None = None) -> str | None:
    """For launchers: the base URL to give the CLI in place of ``upstream``, or ``None`` when this task
    does not meter model requests."""
    gateway = _ACTIVE.get()
    return None if gateway is None else gateway.endpoint(upstream, ca_file=ca_file)


def reach_directly(environment: MutableMapping[str, str]) -> None:
    """Keep the CLI's requests to the gateway away from a configured HTTP proxy."""
    for name in ("NO_PROXY", "no_proxy"):
        hosts = [host for host in environment.get(name, "").split(",") if host.strip()]
        if "127.0.0.1" not in (host.strip() for host in hosts):
            environment[name] = ",".join([*hosts, "127.0.0.1"])


__all__ = ["LOG_NAME", "ModelGateway", "endpoint", "reach_directly", "serving"]
