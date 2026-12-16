# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Model gateway of an agent run: counts every model request and refuses them once a token limit is reached.

A CLI's own usage report arrives when a session ends, is in that CLI's format, and need not cover its
sub-agents or context compaction. In a ``budget_mode: limits`` task the CLI is pointed at this gateway
instead of its provider::

    CLI --http--> 127.0.0.1:<port>/<route>/v1/...  --https-->  the provider

The gateway runs as a thread of the worker, for the duration of one agent launch. For every request it

* forwards the request and the response unchanged, except that it asks the provider for an uncompressed
  response so that it can read it;
* reads the usage the provider reports for a generation request (the Messages, Responses and
  chat-completions APIs; streamed or not) and feeds it to the task's ``TokenMeter``;
* answers a generation request with the provider's own error shape (HTTP 400, which the CLIs do not
  retry) once the meter says a limit is reached;
* measures the time the CLI loses to generation requests that fail with a status CLIs retry (rate
  limits, overload, server errors) or that the provider ends before the response is complete, and
  to the pause before the next request (``wait_seconds``). It is wall time: the length of the
  union of those waits, so two requests that fail side by side count once, and a pause ends with
  the CLI process that was waiting (``session_ended``). That time is reported with the task
  result. It is counted as agent time like any other: only the CLIs routed through this gateway
  have it measured, and a credit that some CLIs get and others cannot would not be the same clock
  for every agent (``src/tools/agent_time_budget.py``).
* tells whether a response is being generated right now (``busy``): time in which the CLI's commands
  queue for a shared GPU is credited to the agent only while no response is being generated for it.

It holds no credentials: the CLI's own headers are forwarded. Where an upstream takes the API key
under another header name than the CLI sends (an API-management front end), the launcher names that
header and the gateway moves the CLI's own key to it. Where a CLI sends a generation request that
its endpoint refuses, the launcher gives the gateway a function that rewrites the request body
(``request_filter``); the log marks such a request. It writes no headers, bodies or query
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
import re
import secrets
import select
import socket
import ssl
import sys
import threading
import time
from typing import Any, Callable, Iterator, MutableMapping
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit
from urllib.request import getproxies, proxy_bypass

LOG_NAME = "model_gateway.jsonl"
# A launcher's rule for one upstream: the JSON body of a generation request in, the body to send in its
# place out, or ``None`` to send the request as it came.
RequestFilter = Callable[[dict[str, Any]], "dict[str, Any] | None"]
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
# Statuses a CLI answers by waiting and sending the request again.
RETRIED_STATUSES = frozenset({408, 429})
# After a failed request, the pause until the CLI's next request is counted up to this long: a CLI
# that gave up does not send one.
MAX_RETRY_PAUSE_S = 600.0
# The last choice of a chat-completions stream names why it ended; the chunks before it carry null.
_CHAT_FINISHED = re.compile(rb'"finish_reason"\s*:\s*"')
# Responses-API events that show a response which is not over yet.
_RESPONSES_OPEN = frozenset({"response.created", "response.queued", "response.in_progress"})
# Headers a CLI sends its API key in.
_KEY_HEADERS = frozenset({"x-api-key", "api-key"})

_ACTIVE: ContextVar["ModelGateway | None"] = ContextVar("aka_model_gateway", default=None)


class _Usage:
    """Reads the usage a provider reports for one generation response, streamed or not."""

    def __init__(self, kind: str):
        self.kind = kind
        # Decided from the response itself: a CLI may compress its request, and not every provider
        # labels an event stream as one.
        self.streamed: bool | None = None
        # The last usage the response reported. A stream may report it more than once, as running
        # totals; what counts is the one that stands when the response ends or is cut off.
        self.usage: dict[str, Any] | None = None
        self.model: str | None = None
        # Set by the event that ends a streamed response: its usage is final from then on.
        self.complete = False
        # Whether the provider brought a streamed response to its end, with or without usage. One that
        # stops before that was cut off: by the provider, by the CLI, or by the end of the task.
        self.ended = False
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
            self._line(line)

    def _line(self, line: bytes | bytearray) -> None:
        # Most events are text deltas; only the ones that carry usage or end the response are parsed.
        if not line.startswith(b"data:"):
            return
        if b'"usage"' in line or b'"message_stop"' in line:
            self._event(bytes(line[5:]))
        if self.kind == "chat":
            if line[5:].strip() == b"[DONE]":
                # The line that ends the stream. A chunk with usage does not: a server that reports
                # running totals (continuous usage statistics) sends one with every chunk.
                self.complete = self.ended = True
            elif _CHAT_FINISHED.search(line):
                self.ended = True

    def finish(self) -> None:
        if self.streamed:
            self._line(self._buffer)  # a last line without a line end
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
                self.complete = self.ended = True
        elif self.kind == "responses":
            response = event.get("response")
            if isinstance(response, dict):
                self._take(response.get("usage"), response.get("model"))
                # response.completed, .incomplete or .failed. A response that is still open is not
                # over, whatever usage a server fills in there.
                if isinstance(response.get("usage"), dict) and event.get("type") not in _RESPONSES_OPEN:
                    self.complete = self.ended = True
        else:
            # Each usage replaces the one before it. The stream is over with ``[DONE]`` or with its
            # body (``_line``, ``finish``), not with the first chunk that carries usage.
            self._take(event.get("usage"), event.get("model"))
            if isinstance(event.get("usage"), dict) and not event.get("choices"):
                self.ended = True  # the chunk after the last choice: the provider finished the response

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


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # A CLI that is stopped drops its open connections: that is not an error of the gateway, and the
        # default handler would print a traceback into the task's log for each of them.
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class ModelGateway:
    """One task launch's gateway. Starts listening when the first upstream is registered."""

    def __init__(self, meter: Any = None, *, log_path: Path | None = None,
                 upstream_timeout: float = UPSTREAM_TIMEOUT_S, clock: Callable[[], float] = time.monotonic):
        # Without a meter the gateway only forwards: nothing is counted or refused.
        self.meter, self.log_path, self.upstream_timeout = meter, log_path, upstream_timeout
        # Every time the waits and the request log are made of is read from this one clock.
        self._clock = clock
        self._lock = threading.Lock()
        self._routes: list[tuple[SplitResult, ssl.SSLContext | None, str | None, RequestFilter | None]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        # Sockets of the requests in flight. http.client drops its own reference to the socket of a
        # response that ends with the connection, so the gateway keeps one to be able to end it.
        self._upstreams: set[socket.socket] = set()
        self._closed = False
        self._in_flight = 0
        # When each generation request that is on its way began.
        self._generating: list[float] = []
        # Part of every route: known to this task's CLI only, never logged.
        self._key = secrets.token_urlsafe(12)
        self._counts = {"requests": 0, "generation_requests": 0, "metered_responses": 0,
                        "unmetered_responses": 0, "incomplete_responses": 0, "refused_requests": 0,
                        "upstream_errors": 0, "retried_generation_requests": 0, "cut_responses": 0}
        self._models: dict[str, dict[str, float]] = {}
        self._upstream_seconds = 0.0
        # When the CLI was waiting because of failed generation requests: intervals of the gateway's
        # clock that do not touch, in ascending order. A failed request adds its own time, the pause
        # after it the time until the next request. Their total length is the wall time lost, however
        # many requests failed at the same moment.
        self._waits: list[tuple[float, float]] = []
        # When the pause after the last failed request began; ``None`` while the CLI is not waiting.
        self._pause_since: float | None = None
        # When each CLI process of the task ended (``session_ended``, ``close``), in order. A request
        # from before such a moment is no longer awaited by anyone after it.
        self._session_ends: list[float] = []
        # The durations of the failed generation requests added up: request time, not wall time.
        self._failed_request_seconds = 0.0

    # -- set-up ----------------------------------------------------------------------------------

    def endpoint(self, upstream: str, *, ca_file: str | None = None, api_key_header: str | None = None,
                 request_filter: RequestFilter | None = None) -> str:
        """The local base URL that forwards to ``upstream``; use it where the CLI takes a base URL.

        ``api_key_header`` names the header this upstream takes the API key in, when that is not the
        one the CLI sends: the CLI's ``Authorization: Bearer``, ``x-api-key`` or ``api-key`` value is
        sent under that name instead.

        ``request_filter`` is a launcher's own function for a CLI that sends a request its endpoint
        refuses. It gets the JSON body of each generation request; a mapping it returns is sent in
        place of that body, ``None`` leaves the request as it is.
        """
        target = _split(upstream.rstrip("/"))
        if target.scheme not in ("http", "https") or not target.hostname or target.query or target.fragment:
            raise ValueError("A model gateway upstream must be an http(s) base URL without a query")
        if target.username is not None or target.password is not None:
            # The CLI's own headers are forwarded; what a URL holds before its host would be dropped.
            raise ValueError("A model gateway upstream must not carry a user name or password")
        if api_key_header is not None and not re.fullmatch(r"[A-Za-z0-9-]+", api_key_header):
            raise ValueError("A model gateway api_key_header must be a header name")
        context = None
        if target.scheme == "https":
            context = ssl.create_default_context()
            if ca_file:
                context.load_verify_locations(ca_file)
        with self._lock:
            if self._closed:
                raise RuntimeError("The model gateway of this task is closed")
            for index, (known, _, header, known_filter) in enumerate(self._routes):
                if known == target and header == api_key_header and known_filter is request_filter:
                    break
            else:
                self._routes.append((target, context, api_key_header, request_filter))
                index = len(self._routes) - 1
            if self._server is None:
                self._server = _Server(("127.0.0.1", 0), _Handler)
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
            # A pause still open when the agent's sessions are over does not go on counting.
            self._end_waiting(self._clock())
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
                    # Wall time, and the request time behind it: the second is larger when requests
                    # failed side by side, and has no pauses in it.
                    "retry_wait_seconds": round(self._waited(self._clock()), 1),
                    "failed_request_seconds": round(self._failed_request_seconds, 1),
                    "upstreams": list(dict.fromkeys(route[0].hostname for route in self._routes)),
                    "models": {name: dict(values) for name, values in sorted(self._models.items())}}

    def wait_seconds(self) -> float:
        """Wall-clock seconds in which the CLI was, so far, waiting because of failed generation
        requests: from the start of a request that failed until the next request, or until the CLI
        process ended. Time in which several requests were failing is counted once."""
        with self._lock:
            return self._waited(self._clock())

    def session_ended(self) -> None:
        """The CLI process of a session is gone: nothing is waiting to ask the provider again.

        For the session loop, after every session. A pause that a failed request left open ends
        here; without this call it would run until the first request of the next session and take
        in the framework's own pause between the two. A request of the ended process that fails
        later adds its time up to this moment only, and opens no pause.
        """
        with self._lock:
            self._end_waiting(self._clock())

    def busy(self) -> bool:
        """Whether a model response is being generated for the CLI. Time in which the CLI's commands
        queue for a shared GPU is credited only while none is (``agent_time_budget.QueueCredit``). The
        pause after a failed request is not generation, as for the CLIs whose launchers read this
        from the CLI itself."""
        with self._lock:
            return self._live() > 0

    def _live(self) -> int:  # caller holds the lock
        """Generation requests on their way for the CLI process that is running: a request that an
        ended process left behind is being generated for nobody."""
        ended = self._session_ends[-1] if self._session_ends else None
        return sum(1 for began in self._generating if ended is None or began > ended)

    def _add_wait(self, start: float, end: float) -> None:  # caller holds the lock
        """Count ``[start, end]`` as waiting; the part of it that is counted already changes nothing."""
        if end <= start:
            return
        later = []
        # Waits arrive nearly in the order of their ends: the ones a new one touches are the last.
        while self._waits and self._waits[-1][1] >= start:
            known = self._waits.pop()
            if known[0] > end:
                later.append(known)
            else:
                start, end = min(start, known[0]), max(end, known[1])
        self._waits.append((start, end))
        self._waits.extend(reversed(later))

    def _count_pause(self, now: float) -> None:  # caller holds the lock
        """Count the open pause up to ``now``; it stays open."""
        if self._pause_since is not None:
            self._add_wait(self._pause_since, min(now, self._pause_since + MAX_RETRY_PAUSE_S))

    def _waited(self, now: float) -> float:  # caller holds the lock
        self._count_pause(now)
        return sum(end - start for start, end in self._waits)

    def _end_waiting(self, now: float) -> None:  # caller holds the lock
        self._count_pause(now)
        self._pause_since = None
        self._session_ends.append(now)

    def _generation_begins(self, started: float) -> None:
        """A generation request is on its way: the pause after a failed one, if any, is over.

        Not for a request that arrived before its CLI process ended and gets here after it: the
        pause is the running process's, which is still waiting to ask again.
        """
        with self._lock:
            self._generating.append(started)
            if not self._session_ends or started > self._session_ends[-1]:
                self._count_pause(self._clock())
                self._pause_since = None

    def _generation_ends(self, started: float, failed: str | None = None) -> None:
        """A generation request is over. ``failed`` names the count of one that ended with a status
        CLIs retry (``retried_generation_requests``) or whose response the provider cut off
        (``cut_responses``): its time, and the pause now beginning, are lost.

        One step: the request stops counting as being generated in the same moment in which it is
        decided whether the pause begins. Of requests that fail side by side, the last one to end
        then finds no other one being generated and opens the pause. Decided before the count went
        down, each of them saw the other, and none opened it.
        """
        with self._lock:
            now = self._clock()
            if started in self._generating:
                self._generating.remove(started)
            if failed is None:
                return
            self._counts[failed] += 1
            self._failed_request_seconds += max(0.0, now - started)
            # The request of a CLI process that has ended meanwhile: nobody waited for it after that
            # process ended, whatever later processes of the task did.
            ended = next((end for end in self._session_ends if end >= started), None)
            self._add_wait(started, now if ended is None else min(now, ended))
            # No pause while another response is being generated: the CLI is not waiting to ask again.
            if ended is None and not self._live() and self._pause_since is None:
                self._pause_since = now

    # -- one request -----------------------------------------------------------------------------

    def _serve(self, handler: _Handler) -> None:
        started = self._clock()
        route, _, rest = handler.path.lstrip("/").partition("/")
        path, _, query = rest.partition("?")
        path = "/" + path
        entry: dict[str, Any] = {"t": round(time.time(), 3), "method": handler.command, "path": path}
        # Whether the request counts as being generated, and the count it ends in if it failed.
        generating, failed = False, None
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
            target, context, key_header, request_filter = known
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
                reason = self.meter.stop_reason() if self.meter is not None else None
                if reason:
                    self.meter.refused()
                    with self._lock:
                        self._counts["refused_requests"] += 1
                    entry.update(status=400, refused=reason)
                    self._reply(handler, 400, _error(kind, REFUSAL.format(reason=reason)))
                    return
                changed = request_filter(request) if request_filter is not None and request else None
                if isinstance(changed, dict):
                    body = json.dumps(changed).encode("utf-8")
                    entry["request_filtered"] = True
                reader = _Usage(kind)
                self._generation_begins(started)
                generating = True
            self._forward(handler, target, context, path + (f"?{query}" if query else ""), body, reader, entry,
                          convention, key_header)
            if kind and (entry.get("status") in RETRIED_STATUSES or (entry.get("status") or 0) >= 500):
                # Rate limits, overload and server errors: the CLI waits and asks again.
                entry["retried"] = True
                failed = "retried_generation_requests"
            elif entry.get("cut"):
                # The provider ended a response before it was complete: the CLI got nothing it can use.
                failed = "cut_responses"
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            entry["incomplete"] = True
            handler.close_connection = True
        except Exception as error:  # noqa: BLE001 - one request must not take the gateway down
            entry["error"] = type(error).__name__
            handler.close_connection = True
        finally:
            if generating:
                self._generation_ends(started, failed)
            entry["seconds"] = round(self._clock() - started, 3)
            self._log(entry)
            with self._lock:
                self._counts["incomplete_responses"] += bool(entry.get("incomplete") and entry.get("kind"))
                self._in_flight -= 1

    def _forward(self, handler: _Handler, target: SplitResult, context: ssl.SSLContext | None, path: str,
                 body: bytes, reader: _Usage | None, entry: dict[str, Any], convention: str | None,
                 key_header: str | None = None) -> None:
        headers = [(name, value) for name, value in handler.headers.items()
                   if name.lower() not in HOP_BY_HOP
                   and name.lower() not in ("host", "content-length", "accept-encoding", "expect")]
        if key_header:
            headers = _rename_key_header(headers, key_header)
        headers.append(("Accept-Encoding", "identity"))
        if body or handler.command in ("POST", "PUT", "PATCH"):
            headers.append(("Content-Length", str(len(body))))
        connection = _connect(target, context, self.upstream_timeout)
        waited = self._clock()
        sent_status = False
        upstream = None
        # Whether the response ended on the provider's side while the CLI was still waiting for it.
        stream, provider_ended = reader, False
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
            entry.update(status=response.status, first_byte_s=round(self._clock() - waited, 3))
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
                    provider_ended = not self._closed and _connected(handler.connection)
                    break
                if not chunk:
                    # The end of a response without a length looks the same when close() cut it short.
                    if self._closed or (remaining or 0) > 0:
                        entry["incomplete"] = True
                        handler.close_connection = True
                    provider_ended = not self._closed and _connected(handler.connection)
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
            provider_ended = False
        finally:
            _end(upstream)
            connection.close()
            with self._lock:
                self._upstreams.discard(upstream)
                self._upstream_seconds += self._clock() - waited
            if reader is not None and sent_status:
                self._count(reader, convention, entry)
            # A response the provider ended before it was complete: a stream without the event that ends
            # it, a document shorter than announced. The CLI was answered with HTTP 200 and has nothing
            # it can use, so the request counts as a failed one (``_serve``).
            if stream is not None and provider_ended and entry.get("status") == 200 and (
                    not stream.ended if stream.streamed else entry.get("incomplete")):
                entry["cut"] = True

    def _count(self, reader: _Usage, convention: str | None, entry: dict[str, Any]) -> None:
        reader.finish()
        model = reader.model or entry.get("model") or "unknown"
        entry["model"] = model
        if reader.usage and entry.get("status") == 200:
            entry["usage"] = reader.usage
            if self.meter is not None:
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


def _split(url: str) -> SplitResult:
    """Read the URL of a model endpoint. What ``urlsplit`` says about one it cannot read may repeat
    it, and with it a key that someone put there; the error raised here does not."""
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - a port that is not a number is refused here, not at the first request
    except ValueError:
        raise ValueError("The URL of a model endpoint (a model gateway upstream) has no readable host "
                         "and port") from None
    return parts


def _error(kind: str, message: str, error_type: str = "invalid_request_error") -> dict[str, Any]:
    if kind == "messages":
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"error": {"message": message, "type": error_type, "param": None, "code": "aka_model_gateway"}}


def _rename_key_header(headers: list[tuple[str, str]], key_header: str) -> list[tuple[str, str]]:
    """Send the CLI's own API key under ``key_header``, the name this upstream takes it in."""
    key, kept = None, []
    for name, value in headers:
        lower = name.lower()
        if lower == "authorization" and value[:7].lower() == "bearer ":
            key = key or value[7:].strip()
        elif lower in _KEY_HEADERS:
            key = key or value.strip()
        else:
            kept.append((name, value))
    if key and not any(name.lower() == key_header.lower() for name, _ in kept):
        kept.append((key_header, key))
    return kept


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


def _connected(connection: socket.socket) -> bool:
    """Whether the CLI still holds its end of a connection on which it is waiting for a response."""
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return not readable or connection.recv(1, socket.MSG_PEEK) != b""
    except (OSError, ValueError):
        return False


def _end(upstream: socket.socket | None) -> None:
    """End a request in flight: a read another thread is blocked in returns; ``close()`` would not do that."""
    try:
        if upstream is not None:
            upstream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


# -- what the framework and the launchers call -------------------------------------------------------

@contextmanager
def serving(meter: Any, *, log_path: Path | None = None, offer: bool = True) -> Iterator["ModelGateway | None"]:
    """Offer a gateway to the launchers inside this block; a no-op when ``offer`` is false.

    ``meter`` may be ``None``: the gateway then forwards without counting.
    """
    if not offer:
        yield None
        return
    gateway = ModelGateway(meter, log_path=log_path)
    token = _ACTIVE.set(gateway)
    try:
        yield gateway
    finally:
        _ACTIVE.reset(token)
        gateway.close()


def endpoint(upstream: str, *, ca_file: str | None = None, api_key_header: str | None = None,
             request_filter: RequestFilter | None = None) -> str | None:
    """For launchers: the base URL to give the CLI in place of ``upstream``, or ``None`` when this task
    has no model gateway."""
    gateway = _ACTIVE.get()
    if gateway is None:
        return None
    return gateway.endpoint(upstream, ca_file=ca_file, api_key_header=api_key_header, request_filter=request_filter)


def active() -> "ModelGateway | None":
    return _ACTIVE.get()


def session_ended() -> None:
    """For the session loop: the CLI process of a session has ended (``ModelGateway.session_ended``).
    Nothing happens when this task has no model gateway."""
    gateway = _ACTIVE.get()
    if gateway is not None:
        gateway.session_ended()


def reach_directly(environment: MutableMapping[str, str]) -> None:
    """Keep the CLI's requests to the gateway away from a configured HTTP proxy."""
    for name in ("NO_PROXY", "no_proxy"):
        hosts = [host for host in environment.get(name, "").split(",") if host.strip()]
        if "127.0.0.1" not in (host.strip() for host in hosts):
            environment[name] = ",".join([*hosts, "127.0.0.1"])


def carries_credentials(url: str) -> bool:
    """For launchers: whether an endpoint's URL names a user or a password before its host
    (``user:password@host``). The gateway refuses such an upstream, and a launcher that checks first
    can say which of its settings is meant."""
    parts = _split(url)
    return parts.username is not None or parts.password is not None


def recordable_url(url: str) -> str:
    """For launchers: what to write down of an endpoint's URL, its scheme, host, port and path.

    A launch's records stay in the task workspace, where the agent and everyone who is given the run
    can read them. Whatever else a URL can hold (a user name and password, a query, a fragment) may be
    a key, so it is left out.
    """
    parts = _split(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"  # an IPv6 address
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


__all__ = ["LOG_NAME", "ModelGateway", "active", "carries_credentials", "endpoint", "reach_directly",
           "recordable_url", "serving", "session_ended"]
