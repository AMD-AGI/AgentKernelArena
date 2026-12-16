"""The model gateway against a local stand-in for a provider. No model is called."""
import http.client
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import socket
import struct
import threading
import time
from urllib.parse import urlsplit

import pytest

from src import model_gateway
from src.tools import agent_token_budget as tokens

SECRET = "sk-test-not-a-real-key"
PROMPT = "a prompt nobody else should read"


def sse(*events):
    return "".join(f"event: {event.get('type', 'message')}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


MESSAGES_STREAM = sse(
    {"type": "message_start", "message": {"model": "claude-test-1", "usage": {
        "input_tokens": 10, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 1,
        "cache_creation": {"ephemeral_5m_input_tokens": 5}}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "the word usage in text"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}},
    {"type": "message_stop"})
RESPONSES_STREAM = sse(
    {"type": "response.output_text.delta", "delta": "hi"},
    {"type": "response.completed", "response": {"model": "gpt-test-1", "usage": {
        "input_tokens": 300, "output_tokens": 70, "total_tokens": 370,
        "input_tokens_details": {"cached_tokens": 250}, "output_tokens_details": {"reasoning_tokens": 60}}}})
CHAT_STREAM = (sse({"model": "ds-test-1", "choices": [{"delta": {"content": "hi"}}], "usage": None},
                   {"model": "ds-test-1", "choices": [], "usage": {
                       "prompt_tokens": 80, "completion_tokens": 9, "total_tokens": 89}})
               + b"data: [DONE]\n\n")
# What a provider that ends a stream early has sent by then: text, and nothing that ends the response.
CHAT_CUT = sse({"model": "ds-test-1", "choices": [{"delta": {"content": "hi"}, "finish_reason": None}], "usage": None})
# Complete streams that report no usage: one names why it ended, the other only says that it is over.
CHAT_FINISHED = CHAT_CUT + sse({"model": "ds-test-1", "choices": [{"delta": {}, "finish_reason": "stop"}]})
CHAT_DONE = CHAT_CUT + b"data: [DONE]"


def _running(completion):
    return {"prompt_tokens": 80, "completion_tokens": completion, "total_tokens": 80 + completion}


# Streams that report usage more than once. Chat completions: a server that sends its running totals
# with every chunk (vLLM and SGLang with continuous usage statistics); the last chunk has the totals.
CHAT_RUNNING = [
    sse({"model": "vl-test-1", "choices": [{"delta": {"content": "a"}, "finish_reason": None}], "usage": _running(1)}),
    sse({"model": "vl-test-1", "choices": [{"delta": {"content": "b"}, "finish_reason": None}], "usage": _running(5)}),
    sse({"model": "vl-test-1", "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": _running(9)}),
    sse({"model": "vl-test-1", "choices": [], "usage": _running(9)}) + b"data: [DONE]\n\n"]
# Responses: a server that fills in usage while the response is still in progress.
RESPONSES_RUNNING = [
    sse({"type": "response.created", "response": {"model": "gpt-test-1", "usage": None}}),
    sse({"type": "response.in_progress", "response": {"model": "gpt-test-1", "usage": {
        "input_tokens": 300, "output_tokens": 0, "total_tokens": 300}}}),
    sse({"type": "response.output_text.delta", "delta": "hi"}),
    sse({"type": "response.completed", "response": {"model": "gpt-test-1", "usage": {
        "input_tokens": 300, "output_tokens": 70, "total_tokens": 370}}})]
# Messages: the output count of message_delta is cumulative, and there may be more than one.
MESSAGES_RUNNING = [
    sse({"type": "message_start", "message": {"model": "claude-test-1", "usage": {
        "input_tokens": 10, "cache_read_input_tokens": 100, "output_tokens": 1}}}),
    sse({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 20}}),
    sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}}),
    sse({"type": "message_stop"})]


class Provider(BaseHTTPRequestHandler):
    """Answers like a model provider and keeps what it was sent."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append({"method": self.command, "path": self.path, "headers": dict(self.headers.items()),
                                 "body": body})
        try:
            request = json.loads(body) if body else {}
        except ValueError:
            request = {}  # a compressed body
        path = self.path.partition("?")[0]
        if request.get("model") in ("rate-limited", "rate-limited-late"):
            time.sleep(0.3 if request["model"] == "rate-limited-late" else 0)
            return self._send(429, "application/json", b'{"type":"error","error":{"type":"rate_limit_error"}}')
        if request.get("model") == "rate-limited-together":  # answered when all of them have arrived
            self.server.together.wait(10)
            return self._send(429, "application/json", b'{"type":"error","error":{"type":"rate_limit_error"}}')
        pieces = self.server.pieces.get(request.get("model"))
        if pieces:  # a stream sent one piece at a time: the test asks for each next piece
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in pieces:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.flush()
                self.server.next_piece.acquire(timeout=10)
            self.wfile.write(b"0\r\n\r\n")
            return
        if request.get("model") == "not-a-model":
            return self._send(400, "application/json", b'{"type":"error","error":{"type":"invalid_request_error"}}')
        if request.get("model") == "cut-off":  # the stream ends as HTTP allows, without its last events
            time.sleep(0.2)
            return self._send(200, "text/event-stream", CHAT_CUT, chunked=True)
        if request.get("model") == "dropped":  # the connection ends in the middle of the response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(b"%x\r\n%s\r\n" % (len(CHAT_CUT), CHAT_CUT))
            return
        if request.get("model") in ("no-usage", "done-only"):
            return self._send(200, "text/event-stream", CHAT_FINISHED if request["model"] == "no-usage" else CHAT_DONE,
                              chunked=True)
        if "/slow/" in path:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()  # no length: the response ends when the connection does
            self.close_connection = True
            self.wfile.write(sse({"type": "message_start", "message": {"model": "claude-test-1", "usage": {
                "input_tokens": 7, "output_tokens": 1}}}))
            self.wfile.flush()
            self.server.release.wait(10)
            return
        if path.endswith("/messages") and request.get("stream"):
            return self._send(200, "text/event-stream", MESSAGES_STREAM, chunked=True)
        if path.endswith("/messages"):
            return self._send(200, "application/json", json.dumps({
                "model": "claude-test-1", "content": [], "usage": {"input_tokens": 3, "output_tokens": 4}}).encode())
        if path.endswith("/responses"):
            return self._send(200, "text/event-stream", RESPONSES_STREAM, chunked=True)
        if path.endswith("/chat/completions"):
            return self._send(200, "text/event-stream", CHAT_STREAM, chunked=True)
        if path.endswith("/count_tokens"):
            return self._send(200, "application/json", b'{"input_tokens": 999}')
        if path.endswith("/overloaded"):
            return self._send(529, "application/json", b'{"type":"error","error":{"type":"overloaded_error"}}')
        return self._send(200, "application/json", b'{"data": [{"id": "claude-test-1"}], "usage": {"output_tokens": 5}}')

    def _send(self, status, content_type, body, chunked=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("request-id", "req_123")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for start in range(0, len(body), 37):  # events split across chunks
                piece = body[start:start + 37]
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    do_GET = do_POST = _answer


@pytest.fixture
def provider():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    server.daemon_threads = True
    server.seen, server.release = [], threading.Event()
    server.pieces, server.next_piece, server.together = {}, threading.Semaphore(0), None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


def meter(**limits):
    policy = {"output_tokens": 1000, "context_tokens": 100000, **limits}
    return tokens.TokenMeter(tokens.resolve_token_budget({"token_budget": policy}))


def call(base, path, body=None, method="POST", headers=None):
    target = urlsplit(base)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
    payload = None if body is None else json.dumps(body).encode()
    connection.request(method, target.path + path, body=payload,
                       headers={"x-api-key": SECRET, "Accept-Encoding": "gzip, br", **(headers or {})})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def upstream(server):
    return f"http://127.0.0.1:{server.server_address[1]}/api"


def idle(gateway):
    """The gateway books the end of a request after the CLI has its response: wait for that."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and gateway.busy():
        time.sleep(0.01)
    return not gateway.busy()


def test_a_streamed_request_passes_through_unchanged_and_its_usage_is_counted(provider, tmp_path):
    counted = meter()
    with model_gateway.serving(counted, log_path=tmp_path / "gateway.jsonl") as gateway:
        base = model_gateway.endpoint(upstream(provider))
        assert base.startswith("http://127.0.0.1:") and model_gateway.endpoint(upstream(provider) + "/") == base
        request = {"model": "claude-test-1", "stream": True, "messages": [{"role": "user", "content": PROMPT}]}
        response, data = call(base, "/v1/messages?beta=true", request, headers={"anthropic-version": "2023-06-01"})
    assert (response.status, data) == (200, MESSAGES_STREAM)
    assert response.getheader("request-id") == "req_123"
    seen = provider.seen[0]
    assert seen["path"] == "/api/v1/messages?beta=true" and json.loads(seen["body"]) == request
    assert seen["headers"]["x-api-key"] == SECRET and seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["headers"]["Accept-Encoding"] == "identity"  # the gateway has to read the answer
    assert seen["headers"]["Host"] == f"127.0.0.1:{provider.server_address[1]}"
    # message_delta carries the final output count; cache reads and writes are context.
    assert counted.used() == {"context_tokens": 115, "output_tokens": 42}
    record = gateway.record()
    assert record["metered_responses"] == 1 and record["generation_requests"] == 1
    assert record["models"] == {"claude-test-1": {"responses": 1, "context_tokens": 115, "output_tokens": 42}}
    assert counted.record()["feed"] == "gateway" and counted.record()["enforcement"] == "request"
    # The log has the path and the numbers, never a credential, a body or a query string.
    log = (tmp_path / "gateway.jsonl").read_text()
    entry = json.loads(log)
    assert entry["path"] == "/v1/messages" and entry["usage"]["output_tokens"] == 42 and entry["status"] == 200
    assert SECRET not in log and PROMPT not in log and "beta" not in log


def test_every_generation_protocol_is_read_and_other_requests_are_not_counted(provider):
    counted = meter()
    with model_gateway.serving(counted) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        assert call(base, "/v1/messages", {"model": "m", "messages": []})[0].status == 200  # not streamed
        assert counted.used() == {"context_tokens": 3, "output_tokens": 4}
        assert call(base, "/v1/responses", {"model": "m", "stream": True})[1] == RESPONSES_STREAM
        assert counted.used() == {"context_tokens": 303, "output_tokens": 74}  # cached input and reasoning included
        assert call(base, "/chat/completions", {"model": "m", "stream": True})[1] == CHAT_STREAM
        assert counted.used() == {"context_tokens": 383, "output_tokens": 83}
        # Token counting, model lists and provider errors are not generation.
        assert call(base, "/v1/messages/count_tokens", {"model": "m"})[1] == b'{"input_tokens": 999}'
        assert call(base, "/v1/models", method="GET")[0].status == 200
        response, data = call(base, "/v1/overloaded", {"model": "m"})
        assert response.status == 529 and b"overloaded_error" in data
        # A WebSocket upgrade is not forwarded: 426 sends the CLI back to plain HTTPS.
        sent = len(provider.seen)
        upgrade = call(base, "/v1/responses", method="GET", headers={"Upgrade": "websocket", "Connection": "Upgrade"})
        assert upgrade[0].status == 426 and len(provider.seen) == sent
        assert counted.used() == {"context_tokens": 383, "output_tokens": 83}
        # A request the gateway cannot read (a CLI may compress it) is forwarded and its answer still counted.
        target = urlsplit(base)
        connection = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
        connection.request("POST", target.path + "/v1/responses", body=b"\x28\xb5\x2f\xfd not json",
                           headers={"Content-Encoding": "zstd"})
        assert connection.getresponse().read() == RESPONSES_STREAM
        connection.close()
        assert provider.seen[-1]["body"] == b"\x28\xb5\x2f\xfd not json"
        assert provider.seen[-1]["headers"]["Content-Encoding"] == "zstd"
        assert counted.used() == {"context_tokens": 683, "output_tokens": 153}
    record = gateway.record()
    assert (record["requests"], record["generation_requests"], record["metered_responses"]) == (8, 4, 4)
    assert record["models"]["gpt-test-1"]["responses"] == 2  # the model name comes from the answer
    assert record["unmetered_responses"] == 0 and record["upstreams"] == ["127.0.0.1"]


def in_steps(provider, base, path, pieces):
    """Request a stream that the provider sends one piece at a time. Yields when a piece has come
    through the gateway, which has read it by then; the provider sends the next piece after that."""
    provider.pieces["in-steps"] = pieces
    target = urlsplit(base)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
    connection.request("POST", target.path + path, body=json.dumps({"model": "in-steps", "stream": True}).encode())
    response = connection.getresponse()
    for piece in pieces:
        received = b""
        while len(received) < len(piece):
            more = response.read1(len(piece) - len(received))
            assert more, "the stream ended before all of its pieces had arrived"
            received += more
        assert received == piece
        yield
        provider.next_piece.release()
    assert response.read() == b""
    connection.close()


@pytest.mark.parametrize("path, pieces, used", [
    # A line with usage is split between two reads as well.
    ("/chat/completions", [CHAT_RUNNING[0], CHAT_RUNNING[1] + CHAT_RUNNING[2][:50], CHAT_RUNNING[2][50:],
                           CHAT_RUNNING[3]], {"context_tokens": 80, "output_tokens": 9}),
    ("/v1/responses", RESPONSES_RUNNING, {"context_tokens": 300, "output_tokens": 70}),
    # message_start and every message_delta are merged, and counted at message_stop.
    ("/v1/messages", MESSAGES_RUNNING, {"context_tokens": 110, "output_tokens": 42}),
], ids=["chat", "responses", "messages"])
def test_usage_a_stream_reports_more_than_once_is_counted_once_as_it_stands_at_the_end(provider, path, pieces, used):
    counted = meter()
    with model_gateway.serving(counted) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        for arrived, _ in enumerate(in_steps(provider, base, path, pieces), 1):
            # Running totals are not the usage of the response: nothing is counted until its last
            # piece, and then all of it, before the CLI has the end of the response.
            assert counted.used() == (used if arrived == len(pieces) else {"context_tokens": 0, "output_tokens": 0})
    assert counted.used() == used and counted.record()["responses"]["gateway"] == 1
    assert gateway.record()["metered_responses"] == 1 and gateway.record()["cut_responses"] == 0


def test_a_stream_that_is_cut_off_counts_the_last_usage_it_reported(provider):
    counted = meter()
    with model_gateway.serving(counted) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        # The provider ends the body after two chunks with running totals: no last choice, no [DONE].
        for _ in in_steps(provider, base, "/chat/completions", CHAT_RUNNING[:2]):
            assert counted.used() == {"context_tokens": 0, "output_tokens": 0}
        # Usage in a chunk does not make the response a complete one.
        assert _counted(gateway, "cut_responses", 1)
    assert counted.used() == {"context_tokens": 80, "output_tokens": 5}
    assert gateway.record()["metered_responses"] == 1


def test_generation_requests_are_refused_in_the_providers_error_shape_once_a_limit_is_reached(provider):
    counted = meter(output_tokens=40)
    with model_gateway.serving(counted) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        call(base, "/v1/messages", {"model": "m", "stream": True})  # 42 output tokens: over the limit of 40
        assert counted.stop_reason() == "output_tokens"
        sent = len(provider.seen)
        response, data = call(base, "/v1/messages", {"model": "m", "stream": True})
        assert response.status == 400
        assert json.loads(data)["type"] == "error" and json.loads(data)["error"]["type"] == "invalid_request_error"
        assert "output_tokens" in json.loads(data)["error"]["message"]
        response, data = call(base, "/chat/completions", {"model": "m"})
        assert response.status == 400 and json.loads(data)["error"]["code"] == "aka_model_gateway"
        assert len(provider.seen) == sent  # nothing reached the provider
        assert call(base, "/v1/models", method="GET")[0].status == 200  # not a generation request
    assert gateway.record()["refused_requests"] == 2 and counted.record()["refused_requests"] == 2
    assert counted.record()["overrun"] == {"output_tokens": 2, "context_tokens": 0}


def test_a_response_cut_short_counts_what_the_provider_had_reported(provider):
    counted = meter()
    with model_gateway.serving(counted) as gateway:
        base = urlsplit(model_gateway.endpoint(upstream(provider)))
        assert call(base.geturl(), "/v1/models", method="GET")[0].status == 200
        assert not gateway.busy()  # no response is being generated
        connection = http.client.HTTPConnection(base.hostname, base.port, timeout=10)
        connection.request("POST", base.path + "/v1/slow/messages", body=b'{"stream": true}')
        response = connection.getresponse()
        assert b"message_start" in response.read1(4096)
        assert gateway.busy()  # one is now: a command queued for the GPU meanwhile takes no time off the clock
        # The task ends while the response is still streaming: closing the gateway ends the request.
    assert not gateway.busy()
    assert counted.used() == {"context_tokens": 7, "output_tokens": 1}
    assert gateway.record()["incomplete_responses"] == 1
    assert gateway.record()["cut_responses"] == 0 and gateway.wait_seconds() == 0.0  # the task ended it
    connection.close()
    with pytest.raises(RuntimeError, match="closed"):
        gateway.endpoint(upstream(provider))


def test_an_unreachable_provider_is_a_retryable_error_and_unknown_routes_are_refused(provider):
    counted = meter()
    with model_gateway.serving(counted) as gateway:
        dead = model_gateway.endpoint("http://127.0.0.1:9")
        response, data = call(dead, "/v1/messages", {"model": "m"})
        assert response.status == 502 and json.loads(data)["error"]["type"] == "api_error"
        # The route carries a key that only this task's CLI is given.
        root, route = dead.rsplit("/", 1)
        key = route.rpartition("-")[0]
        assert len(key) >= 16 and route == f"{key}-0"
        for wrong in ("/0", f"/{key}-7", f"/{key}", "/x-0", f"/{key[:-1]}-0"):
            assert call(root, wrong + "/v1/messages", {"model": "m"})[0].status == 404
    assert gateway.record()["upstream_errors"] == 1 and counted.used()["output_tokens"] == 0
    assert gateway.record()["retried_generation_requests"] == 1  # a CLI asks again after a 502
    # Nor is an upstream with a user name or password in it: the gateway forwards the CLI's own headers.
    for bad in ("ftp://example.com", "https://", "https://example.com/v1?key=1",
                f"https://user:{SECRET}@example.com/v1", f"https://{SECRET}@example.com",
                f"https://example.com:{SECRET}/v1"):
        with pytest.raises(ValueError, match="upstream") as refused:
            model_gateway.ModelGateway(counted).endpoint(bad)
        assert SECRET not in str(refused.value)  # the message does not repeat the URL


def test_a_launcher_writes_down_an_endpoint_without_what_may_be_a_key():
    plain = "https://llm.example.com:8443/serving/v1"
    assert model_gateway.recordable_url(plain) == plain
    assert model_gateway.recordable_url(
        f"https://user:{SECRET}@LLM.example.com/v1?api-key={SECRET}#{SECRET}") == "https://llm.example.com/v1"
    assert model_gateway.recordable_url("http://[::1]:8000/v1") == "http://[::1]:8000/v1"
    for url in (f"https://user:{SECRET}@example.com/v1", "https://user@example.com", "https://@example.com"):
        assert model_gateway.carries_credentials(url)
    assert not model_gateway.carries_credentials(plain)
    assert not model_gateway.carries_credentials("https://example.com/v1/users/me@example.com")
    for unreadable in (f"https://example.com:{SECRET}/v1", f"https://[{SECRET}/v1"):
        for read in (model_gateway.recordable_url, model_gateway.carries_credentials):
            with pytest.raises(ValueError) as refused:
                read(unreadable)
            assert SECRET not in str(refused.value)


def test_there_is_no_gateway_unless_the_task_offers_one():
    assert model_gateway.endpoint("https://example.com") is None and model_gateway.active() is None
    model_gateway.session_ended()  # the session loop tells every launch; without a gateway nobody listens
    with model_gateway.serving(meter(), offer=False) as gateway:
        assert gateway is None and model_gateway.endpoint("https://example.com") is None
    with model_gateway.serving(meter()) as gateway:
        assert model_gateway.active() is gateway
        assert gateway.record() is None  # no launcher asked for it: nothing listens
        assert gateway.wait_seconds() == 0.0
    assert model_gateway.active() is None
    environment = {"NO_PROXY": "localhost,.example.com"}
    model_gateway.reach_directly(environment)
    model_gateway.reach_directly(environment)
    assert environment == {"NO_PROXY": "localhost,.example.com,127.0.0.1", "no_proxy": "127.0.0.1"}


def test_a_gateway_without_a_meter_forwards_and_limits_nothing(provider):
    with model_gateway.serving(None) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        for _ in range(3):
            response, data = call(base, "/v1/messages", {"model": "m", "stream": True})
            assert (response.status, data) == (200, MESSAGES_STREAM)
    record = gateway.record()
    # What it saw is still in the task's evidence.
    assert record["metered_responses"] == 3 and record["refused_requests"] == 0
    assert record["models"]["claude-test-1"]["output_tokens"] == 3 * 42


def test_the_clis_key_is_sent_under_the_header_the_endpoint_takes(provider, tmp_path):
    header = "Ocp-Apim-Subscription-Key"
    with model_gateway.serving(None, log_path=tmp_path / "gateway.jsonl") as gateway:
        plain = model_gateway.endpoint(upstream(provider))
        renamed = model_gateway.endpoint(upstream(provider), api_key_header=header)
        assert renamed != plain and model_gateway.endpoint(upstream(provider), api_key_header=header) == renamed
        request = {"model": "m", "stream": True}
        # The three ways a CLI sends its key.
        call(renamed, "/chat/completions", request, headers={"x-api-key": "", "Authorization": f"Bearer {SECRET}"})
        call(renamed, "/v1/messages", request)
        call(renamed, "/v1/responses", request, headers={"x-api-key": "", "api-key": SECRET})
        call(plain, "/v1/messages", request)
        for bad in ("two words", "Key:", ""):
            with pytest.raises(ValueError, match="header name"):
                gateway.endpoint(upstream(provider), api_key_header=bad)
    for seen in provider.seen[:3]:
        names = {name.lower() for name in seen["headers"]}
        assert seen["headers"][header] == SECRET
        assert not names & {"authorization", "x-api-key", "api-key"}
    assert provider.seen[3]["headers"]["x-api-key"] == SECRET and header not in provider.seen[3]["headers"]
    assert SECRET not in (tmp_path / "gateway.jsonl").read_text()


def test_a_launchers_request_filter_rewrites_generation_requests_only(provider, tmp_path):
    def no_thinking(request):
        if request.get("side"):
            return {**request, "level": "off"}
        return None

    with model_gateway.serving(None, log_path=tmp_path / "gateway.jsonl") as gateway:
        plain = model_gateway.endpoint(upstream(provider))
        filtered = model_gateway.endpoint(upstream(provider), request_filter=no_thinking)
        # A route of its own, and the same one when the launcher asks again.
        assert filtered != plain and model_gateway.endpoint(upstream(provider), request_filter=no_thinking) == filtered
        side = {"model": "m", "stream": True, "side": True, "level": "xhigh"}
        response, data = call(filtered, "/chat/completions", side)
        assert response.status == 200 and data
        call(filtered, "/chat/completions", {"model": "m", "stream": True, "level": "xhigh"})
        call(plain, "/chat/completions", side)
        call(filtered, "/v1/models", side)  # not a generation request: never read, never rewritten
        assert gateway.record()["generation_requests"] == 3
    bodies = [json.loads(seen["body"]) for seen in provider.seen]
    assert bodies[0] == {**side, "level": "off"}
    assert provider.seen[0]["headers"]["Content-Length"] == str(len(provider.seen[0]["body"]))
    assert bodies[1] == {"model": "m", "stream": True, "level": "xhigh"} and bodies[2] == bodies[3] == side
    log = [json.loads(line) for line in (tmp_path / "gateway.jsonl").read_text().splitlines()]
    assert [entry.get("request_filtered") for entry in log] == [True, None, None, None]
    assert "xhigh" not in (tmp_path / "gateway.jsonl").read_text()  # no request body in the log


def test_a_cli_that_drops_its_connection_leaves_no_traceback(provider, capsys):
    with model_gateway.serving(None):
        target = urlsplit(model_gateway.endpoint(upstream(provider)))
        for _ in range(3):
            connection = socket.create_connection((target.hostname, target.port), timeout=5)
            connection.sendall(b"POST /half-a-request")
            # Reset, not close: what a killed CLI process leaves behind.
            connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            connection.close()
        time.sleep(0.5)
        response, _ = call(model_gateway.endpoint(upstream(provider)), "/v1/messages", {"model": "m"})
        assert response.status == 200  # still serving
    assert "Traceback" not in capsys.readouterr().err


def test_time_lost_to_failed_generation_requests_is_reported(provider, monkeypatch):
    with model_gateway.serving(meter()) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        assert call(base, "/v1/messages", {"model": "m", "stream": True})[0].status == 200
        # A request the provider rejects is the agent's own; so is a failure of a request that is not generation.
        assert call(base, "/v1/messages", {"model": "not-a-model"})[0].status == 400
        assert call(base, "/v1/overloaded", {"model": "m"})[0].status == 529
        assert gateway.wait_seconds() == 0.0
        assert idle(gateway)
        assert call(base, "/v1/messages", {"model": "rate-limited"})[0].status == 429
        first = gateway.wait_seconds()
        time.sleep(0.2)
        # The CLI is waiting to ask again: that time is reported as lost as well.
        paused = gateway.wait_seconds()
        assert paused >= first + 0.2
        assert not gateway.busy()  # waiting to ask again is not generation
        assert call(base, "/v1/messages", {"model": "m", "stream": True})[0].status == 200
        assert idle(gateway)
        resumed = gateway.wait_seconds()
        time.sleep(0.1)
        assert gateway.wait_seconds() == resumed >= paused  # generation is running again: nothing more is lost
        # A CLI that gives up does not make the pause go on for ever.
        monkeypatch.setattr(model_gateway, "MAX_RETRY_PAUSE_S", 0.05)
        assert call(base, "/chat/completions", {"model": "rate-limited"})[0].status == 429
        time.sleep(0.2)
        assert gateway.wait_seconds() < resumed + 0.2
        assert not gateway.busy()
    record = gateway.record()
    assert record["retried_generation_requests"] == 2
    assert record["retry_wait_seconds"] == round(gateway.wait_seconds(), 1)
    frozen = gateway.wait_seconds()
    time.sleep(0.05)
    assert gateway.wait_seconds() == frozen  # closed with the agent's sessions


def _entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _counted(gateway, name, count):
    """The gateway books a request after the CLI has its response: wait for that."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and gateway.record()[name] < count:
        time.sleep(0.01)
    return gateway.record()[name] == count


def test_a_response_the_provider_cuts_off_is_a_failed_request(provider, tmp_path):
    counted, log = meter(), tmp_path / "gateway.jsonl"
    with model_gateway.serving(counted, log_path=log) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        # A response that reached its end is the agent's time, whether or not the provider reported usage.
        for model in ("m", "no-usage", "done-only"):
            assert call(base, "/chat/completions", {"model": model, "stream": True})[0].status == 200
        assert gateway.wait_seconds() == 0.0 and idle(gateway)
        assert gateway.record()["unmetered_responses"] == 2
        # HTTP 200 and the start of a stream, then the end of the body without the events that end the
        # response: the CLI has nothing it can use and asks again.
        response, data = call(base, "/chat/completions", {"model": "cut-off", "stream": True})
        assert response.status == 200 and data == CHAT_CUT
        assert _counted(gateway, "cut_responses", 1)
        cut = gateway.wait_seconds()
        assert cut >= 0.2  # the time of the request
        time.sleep(0.1)
        assert gateway.wait_seconds() >= cut + 0.1 and not gateway.busy()  # and the pause until the next one
        assert call(base, "/chat/completions", {"model": "m", "stream": True})[0].status == 200
        resumed = gateway.wait_seconds()
        # The same when the connection ends in the middle of the response.
        with pytest.raises(http.client.IncompleteRead):
            call(base, "/chat/completions", {"model": "dropped", "stream": True})
        assert _counted(gateway, "cut_responses", 2)
        assert gateway.wait_seconds() > resumed
    record = gateway.record()
    assert record["cut_responses"] == 2 and record["retried_generation_requests"] == 0
    assert record["unmetered_responses"] == 4 and counted.used()["output_tokens"] == 18  # the two complete ones
    # The log marks the two, in whatever order the request threads wrote their lines.
    cut_off = [entry for entry in _entries(log) if entry.get("cut")]
    assert len(_entries(log)) == 6 and len(cut_off) == 2 and max(entry["seconds"] for entry in cut_off) >= 0.2


def test_a_response_is_not_cut_off_when_the_cli_has_left(provider, tmp_path):
    log = tmp_path / "gateway.jsonl"
    with model_gateway.serving(meter(), log_path=log) as gateway:
        base = urlsplit(model_gateway.endpoint(upstream(provider)))

        def slow_response():
            connection = http.client.HTTPConnection(base.hostname, base.port, timeout=10)
            connection.request("POST", base.path + "/v1/slow/messages", body=b'{"stream": true}')
            response = connection.getresponse()
            assert b"message_start" in response.read1(4096)
            return connection, response

        def answered(count):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not (log.exists() and len(_entries(log)) >= count):
                time.sleep(0.02)
            return _entries(log)

        # The CLI gives up on a response; when the provider ends it later, that is not time the CLI lost.
        connection, _ = slow_response()
        connection.close()
        provider.release.set()
        assert not answered(1)[0].get("cut")
        assert gateway.wait_seconds() == 0.0 and gateway.record()["cut_responses"] == 0
        # The CLI is still waiting when the provider ends the stream before its last event.
        provider.release.clear()
        connection, response = slow_response()
        provider.release.set()
        assert response.read() == b""
        assert answered(2)[1]["cut"] is True
        assert gateway.wait_seconds() > 0.0 and gateway.record()["cut_responses"] == 1
        connection.close()


def test_time_that_is_counted_already_is_not_counted_again():
    gateway = model_gateway.ModelGateway()
    # Waits as request threads may book them: overlapping, one inside another, out of order.
    for start, end in [(10, 20), (40, 50), (15, 30), (0, 5), (45, 45), (4, 11), (60, 61)]:
        gateway._add_wait(start, end)
    assert gateway._waits == [(0, 30), (40, 50), (60, 61)] and gateway.wait_seconds() == 41


def test_requests_that_fail_side_by_side_are_one_wait(provider):
    with model_gateway.serving(meter()) as gateway:
        base = model_gateway.endpoint(upstream(provider))
        began = time.monotonic()
        threads = [threading.Thread(target=call, args=(base, "/v1/messages", {"model": "rate-limited-late"}))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert _counted(gateway, "retried_generation_requests", 4)
        waited = gateway.wait_seconds()
        # The CLI lost the time that passed, not that time once per request.
        assert 0.3 <= waited <= time.monotonic() - began
    # What the four requests took together is kept apart: request time, without the pause after them.
    assert gateway.record()["failed_request_seconds"] >= 1.2


class InLockstep:
    """The gateway's lock, for requests that run side by side: a request thread gets it for the n-th
    time only when the others ask for it the n-th time as well. All of the requests then go through
    their n-th critical section before any of them reaches its next one, which is the order that
    goes wrong where two sections of a request ought to be one. The test's own thread is not held
    back."""

    def __init__(self, lock, requests):
        self._lock, self._test = lock, threading.current_thread()
        self._together = threading.Barrier(requests)

    def __enter__(self):
        if threading.current_thread() is not self._test:
            try:
                self._together.wait(5)
            except threading.BrokenBarrierError:
                pass  # no longer side by side (``alone``), or the others took the lock less often
        return self._lock.__enter__()

    def __exit__(self, *error):
        return self._lock.__exit__(*error)

    def alone(self):
        """From here on every thread takes the lock when it asks for it."""
        self._together.abort()


def test_requests_that_fail_at_the_same_moment_leave_the_pause_open(provider):
    now = [100.0]
    gateway = model_gateway.ModelGateway(meter(), clock=lambda: now[0])
    gateway._lock = lockstep = InLockstep(gateway._lock, requests=2)
    try:
        base = gateway.endpoint(upstream(provider))
        # The provider answers when both requests have reached it, three seconds after they began.
        provider.together = threading.Barrier(2, action=lambda: now.__setitem__(0, 103.0))
        threads = [threading.Thread(target=call, args=(base, "/v1/messages", {"model": "rate-limited-together"}))
                   for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert _counted(gateway, "retried_generation_requests", 2)
        lockstep.alone()
        assert gateway.wait_seconds() == 3.0 and idle(gateway)
        # Neither request was the only one when it failed, and the CLI is waiting to ask again all
        # the same: the pause is open, and its time is lost like the time of the requests.
        now[0] = 110.0
        assert gateway.wait_seconds() == 10.0
        # It ends with the next request.
        assert call(base, "/v1/messages", {"model": "m", "stream": True})[0].status == 200
        assert idle(gateway)
        now[0] = 150.0
        assert gateway.wait_seconds() == 10.0
    finally:
        gateway.close()
    # Three seconds each: request time, without the pause after them.
    assert gateway.record()["failed_request_seconds"] == 6.0 and gateway.record()["retry_wait_seconds"] == 10.0


def test_a_wait_ends_with_the_cli_process_that_was_waiting(provider):
    with model_gateway.serving(meter()) as gateway:
        base = urlsplit(model_gateway.endpoint(upstream(provider)))
        assert call(base.geturl(), "/v1/messages", {"model": "rate-limited"})[0].status == 429
        assert _counted(gateway, "retried_generation_requests", 1)
        # The session ends in an error: the CLI is no longer waiting to ask again.
        model_gateway.session_ended()
        ended = gateway.wait_seconds()
        assert ended > 0.0
        time.sleep(0.2)  # the framework's own pause before it continues the session
        assert gateway.wait_seconds() == ended
        assert call(base.geturl(), "/v1/messages", {"model": "m", "stream": True})[0].status == 200
        assert idle(gateway) and gateway.wait_seconds() == ended  # the next session's first request adds nothing

        # A request the ended process left behind fails later: nobody waited for it after the process ended.
        began = time.monotonic()
        connection = http.client.HTTPConnection(base.hostname, base.port, timeout=10)
        connection.request("POST", base.path + "/v1/slow/messages", body=b'{"stream": true}')
        response = connection.getresponse()
        assert b"message_start" in response.read1(4096)
        gateway.session_ended()
        until = time.monotonic()
        time.sleep(0.2)
        provider.release.set()  # the provider ends the stream before its last event
        assert response.read() == b"" and _counted(gateway, "cut_responses", 1)
        total = gateway.wait_seconds()
        assert ended < total <= ended + (until - began) + 1e-6
        time.sleep(0.1)
        assert gateway.wait_seconds() == total  # and no pause follows it
        connection.close()


def test_a_request_an_ended_cli_process_left_behind_is_awaited_by_nobody():
    now = [0.0]
    gateway = model_gateway.ModelGateway(clock=lambda: now[0])
    # A request is on its way when its CLI process ends, at 8.
    gateway._generation_begins(0.0)
    assert gateway.busy()
    now[0] = 8.0
    gateway.session_ended()
    assert not gateway.busy()  # generated for nobody: time in a GPU queue is credited again
    # The continued session's process: a request from 20 to 30, the end of the process at 40.
    now[0] = 20.0
    gateway._generation_begins(20.0)
    assert gateway.busy()
    now[0] = 30.0
    gateway._generation_ends(20.0)
    assert not gateway.busy()
    now[0] = 40.0
    gateway.session_ended()
    # The request of the first process fails at 60. Its process waited for it until 8, not until
    # the end of a later one, and no pause follows.
    now[0] = 60.0
    gateway._generation_ends(0.0, failed="cut_responses")
    assert gateway.wait_seconds() == 8.0
    now[0] = 90.0
    assert gateway.wait_seconds() == 8.0 and not gateway.busy()


def test_a_request_left_behind_does_not_hide_the_wait_of_the_process_that_is_running():
    now = [0.0]
    gateway = model_gateway.ModelGateway(clock=lambda: now[0])
    gateway._generation_begins(0.0)
    now[0] = 8.0
    gateway.session_ended()
    # The next process's request fails while the one left behind is still on its way: that process
    # is waiting to ask again, so the pause is open.
    now[0] = 10.0
    gateway._generation_begins(10.0)
    now[0] = 12.0
    gateway._generation_ends(10.0, failed="retried_generation_requests")
    now[0] = 20.0
    assert gateway.wait_seconds() == 10.0 and not gateway.busy()
    # The request left behind fails: its time up to the end of its process, beside the open pause.
    now[0] = 25.0
    gateway._generation_ends(0.0, failed="cut_responses")
    assert gateway.wait_seconds() == 8.0 + 15.0
    now[0] = 30.0
    assert gateway.wait_seconds() == 8.0 + 20.0


def test_a_request_of_an_ended_process_that_gets_on_its_way_late_ends_nobodys_pause():
    now = [0.0]
    gateway = model_gateway.ModelGateway(clock=lambda: now[0])
    # A request arrives at 0, and its CLI process ends at 2, before the request is on its way.
    now[0] = 2.0
    gateway.session_ended()
    # The next process's request fails from 3 to 5, and that process waits to ask again.
    now[0] = 3.0
    gateway._generation_begins(3.0)
    now[0] = 5.0
    gateway._generation_ends(3.0, failed="retried_generation_requests")
    # Only now is the first request on its way. It is nobody's, and the pause goes on.
    now[0] = 6.0
    gateway._generation_begins(0.0)
    assert not gateway.busy()
    now[0] = 15.0
    assert gateway.wait_seconds() == 2.0 + 10.0
    # The running process's next request ends the pause.
    gateway._generation_begins(15.0)
    now[0] = 40.0
    assert gateway.wait_seconds() == 12.0 and gateway.busy()


def test_the_gateway_feed_replaces_session_reports_and_requests_are_served_concurrently(provider):
    counted = meter()
    with model_gateway.serving(counted):
        base = model_gateway.endpoint(upstream(provider))
        threads = [threading.Thread(target=call, args=(base, "/v1/messages", {"model": "m", "stream": True}))
                   for _ in range(8)]
        started = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert time.monotonic() - started < 10
    # The CLI's own report covers less than the gateway saw; it is not added on top.
    counted.observe_report({"usage": {"input_tokens": 1, "output_tokens": 1}, "usage_convention": "cache_separate",
                            "usage_scope": "invocation", "session_id": "s"})
    assert counted.used() == {"context_tokens": 8 * 115, "output_tokens": 8 * 42}
    assert counted.record()["responses"]["gateway"] == 8


# -- the launchers' side: which CLI is pointed at the gateway, and how ---------------------------------

def test_claude_code_is_pointed_at_the_gateway_only_where_the_task_offers_one():
    launcher = importlib.import_module("agents.claude_code.launch_agent")
    untouched = {"ANTHROPIC_BASE_URL": "https://llm.example.com/claude"}
    assert launcher._route_through_gateway(untouched) is None
    assert untouched == {"ANTHROPIC_BASE_URL": "https://llm.example.com/claude"}
    with model_gateway.serving(meter()) as gateway:
        environment = {"HTTPS_PROXY": "http://proxy.example.com:3128"}
        assert launcher._route_through_gateway(environment) == "https://api.anthropic.com"
        assert environment["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
        assert "127.0.0.1" in environment["NO_PROXY"] and "127.0.0.1" in environment["no_proxy"]
        configured = dict(untouched)
        assert launcher._route_through_gateway(configured) == "https://llm.example.com/claude"
        assert configured["ANTHROPIC_BASE_URL"] != environment["ANTHROPIC_BASE_URL"]  # one route per upstream
        # A provider reached with requests signed for its own host cannot go through the gateway.
        signed = {"CLAUDE_CODE_USE_BEDROCK": "1"}
        assert launcher._route_through_gateway(signed) is None and signed == {"CLAUDE_CODE_USE_BEDROCK": "1"}
        assert gateway.record()["upstreams"] == ["api.anthropic.com", "llm.example.com"]


def test_claude_code_feeds_the_meter_from_its_event_stream_one_response_at_a_time():
    launcher = importlib.import_module("agents.claude_code.launch_agent")
    counted = meter()
    with tokens.metering(counted):
        feed = launcher._ResponseUsage(tokens.active())
    unmetered = launcher._ResponseUsage(None)

    def events(parent, output):
        return [({"session_id": "s", "parent_tool_use_id": parent}, event) for event in (
            {"type": "message_start", "message": {"usage": {
                "input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1, "service_tier": "standard"}}},
            {"type": "message_delta", "usage": {"output_tokens": output}},
            {"type": "message_stop"})]

    main, sub = events(None, 30), events("toolu_1", 7)
    for data, event in main:  # without the task's meter nothing is counted
        unmetered.event(data, event)

    def on_the_reader_thread(*pairs):  # the launcher reads the stream on a thread of its own
        reader = threading.Thread(target=lambda: [feed.event(data, event) for data, event in pairs])
        reader.start()
        reader.join()

    # A sub-agent's response overlaps the main conversation's.
    assert not feed.generating()
    on_the_reader_thread(main[0], sub[0], main[1], sub[1], sub[2])
    assert counted.used() == {"context_tokens": 100, "output_tokens": 7}
    assert feed.generating()  # the main conversation's response has not ended
    on_the_reader_thread(main[2], main[2])  # a second stop without a start adds nothing
    assert not feed.generating()
    on_the_reader_thread(sub[0])
    feed.session_ended()  # the CLI was stopped in the middle of a response
    assert not feed.generating()
    assert counted.used() == {"context_tokens": 200, "output_tokens": 37}
    assert counted.record()["feed"] == "stream" and counted.record()["enforcement"] == "response"


def _token_count(total_input, total_output):
    return json.dumps({"timestamp": "2026-12-07T08:00:00.000Z", "type": "event_msg", "payload": {
        "type": "token_count", "rate_limits": {"primary": None},
        "info": {"total_token_usage": {"input_tokens": total_input, "cached_input_tokens": 0,
                                       "output_tokens": total_output, "reasoning_output_tokens": 1,
                                       "total_tokens": total_input + total_output},
                 "last_token_usage": {"input_tokens": 1, "output_tokens": 1}}}}) + "\n"


def _entry(kind, **payload):
    return json.dumps({"timestamp": "2026-12-07T08:00:00.000Z", "type": kind, "payload": payload}) + "\n"


def test_codex_usage_is_counted_per_response_from_its_session_files(tmp_path, monkeypatch):
    launcher = importlib.import_module("agents.codex.launch_agent")
    monkeypatch.setattr(launcher._SessionUsage, "POLL_SECONDS", 0.02)
    logger = logging.getLogger("test")
    thread_id = "019f7a60-1c2d-7e3f-8a4b-5c6d7e8f9a0b"
    day = tmp_path / "sessions" / "2026" / "12" / "07"
    day.mkdir(parents=True)
    session = day / f"rollout-2026-12-07T08-00-00-{thread_id}.jsonl"
    other = day / "rollout-2026-12-07T08-00-01-019f7a60-ffff-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    other.write_text(_token_count(10 ** 6, 10 ** 6))  # an earlier task's thread in the same Codex home

    idle = launcher._SessionUsage(None, tmp_path, logger)  # not a limits task: no reads
    idle.follow(thread_id)
    idle.close()
    assert idle._poller is None and idle._expected is None and not idle._threads and not idle.generating()
    assert launcher._codex_home({"CODEX_HOME": "/c"}) == launcher.Path("/c")
    assert launcher._codex_home({"HOME": "/h"}) == launcher.Path("/h/.codex")

    counted = meter()
    usage = launcher._SessionUsage(counted, tmp_path, logger)
    try:
        usage.follow("../../etc")  # not a thread id: nothing is looked for
        assert usage._expected is None
        usage.follow(thread_id)
        session.write_text(_entry("session_meta", id=thread_id) + _token_count(1000, 40))
        with session.open("a") as stream:
            stream.write(_entry("event_msg", type="token_count", info=None))
            stream.write(_token_count(1000, 40))  # the same total again: not a new response
            stream.write(_token_count(2500, 100)[:60])  # a line Codex is still writing
            stream.flush()
            deadline = time.monotonic() + 5
            while counted.used()["output_tokens"] < 40 and time.monotonic() < deadline:
                time.sleep(0.01)  # the launcher's reader picks the response up while the session runs
            assert counted.used() == {"context_tokens": 1000, "output_tokens": 40}
            stream.write(_token_count(2500, 100)[60:])
        usage.poll()
        assert counted.used() == {"context_tokens": 2500, "output_tokens": 100}
        # An agent the thread starts is a thread with a file of its own: its responses are this task's too.
        helper = day / "rollout-2026-12-07T08-05-00-019f7a61-aaaa-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
        helper.write_text(_entry("session_meta", id="019f7a61-aaaa-7e3f-8a4b-5c6d7e8f9a0b", parent_thread_id=thread_id)
                          + _token_count(700, 30))
        usage.poll()
        assert counted.used() == {"context_tokens": 3200, "output_tokens": 130}
        with other.open("a") as stream:  # an earlier thread that this launch continues: only what it gains
            stream.write(_token_count(10 ** 6 + 50, 10 ** 6 + 5))
        with session.open("a") as stream:  # the next session of the thread goes on where the last ended
            stream.write(_token_count(4500, 130))
    finally:
        usage.close()
    assert counted.used() == {"context_tokens": 5250, "output_tokens": 165}
    assert counted.record()["feed"] == "stream" and counted.record()["enforcement"] == "response"
    assert counted.record()["responses"]["stream"] == 5

    # A later launch resumes the thread: what the files already hold was counted by the earlier launch.
    later = meter()
    resumed = launcher._SessionUsage(later, tmp_path, logger)
    try:
        with session.open("a") as stream:
            stream.write(_token_count(5000, 150))
    finally:
        resumed.close()
    assert later.used() == {"context_tokens": 500, "output_tokens": 20}

    missing = launcher._SessionUsage(meter(), tmp_path / "nowhere", logger)
    monkeypatch.setattr(launcher._SessionUsage, "FIND_ATTEMPTS", 2)
    missing.follow(thread_id)
    for _ in range(3):
        missing.poll()
    missing.close()
    assert not missing._threads and missing._attempts == 2  # gives up; the turn report still counts

    config = {"budget_mode": "limits", "token_budget": {"output_tokens": 5}}
    command = launcher._build_command("codex", "/w", None, config, "thread-1")
    assert "--ephemeral" not in command and command[-4:] == ["resume", "thread-1", "--", "-"]  # the file is kept


def test_codex_session_files_tell_when_a_response_is_being_generated(tmp_path, monkeypatch):
    launcher = importlib.import_module("agents.codex.launch_agent")
    day = tmp_path / "sessions" / "2026" / "12" / "07"
    day.mkdir(parents=True)
    main = day / "rollout-2026-12-07T08-00-00-019f7a60-1c2d-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    helper = day / "rollout-2026-12-07T08-05-00-019f7a61-aaaa-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    usage = launcher._SessionUsage(meter(), tmp_path, logging.getLogger("test"))
    usage.close()  # the background reader is stopped: every read below is this test's

    def after(path, *entries):
        with path.open("a") as stream:
            stream.write("".join(entries))
        usage.poll()
        return usage.generating()

    started, ended = _entry("event_msg", type="task_started"), _entry("event_msg", type="task_complete")
    response_ended = json.dumps({"type": "token_usage_record", "usage": {"output_tokens": 9}}) + "\n"

    def item(kind, **fields):
        return _entry("response_item", type=kind, **fields)

    assert not usage.generating()
    assert after(main, _entry("session_meta", id="main"), started)  # the first request of the turn is out
    assert after(main, item("reasoning"), item("function_call", call_id="c1"))  # the response is not over yet
    # The response has ended and its command runs, or queues for the GPU: nothing is being generated.
    assert not after(main, response_ended)
    assert not after(main, item("message", role="developer"))  # not the model's
    assert after(main, item("function_call_output", call_id="c1"))  # the output is in: the next request is out
    assert after(main, _token_count(100, 9))
    # Two calls in one response: the thread waits until the outputs of both are in.
    assert not after(main, item("custom_tool_call", call_id="c2"), item("function_call", call_id="c3"),
                     item("custom_tool_call_output", call_id="c2"), response_ended)
    assert after(main, item("function_call_output", call_id="c3"))
    # The thread waits for an agent it started, and that agent's model is generating.
    assert not after(main, item("function_call", call_id="c4"), response_ended)
    assert after(helper, _entry("session_meta", id="helper", parent_thread_id="main"), started)
    assert not after(helper, item("message", role="assistant"), response_ended)  # an answer without tool calls
    assert not after(helper, ended)
    assert after(main, item("function_call_output", call_id="c4"))
    assert not after(main, item("message", role="assistant"), response_ended, ended)
    # A command that had ended before its response did: the next request follows at once.
    assert after(main, started, item("function_call", call_id="c5"), item("function_call_output", call_id="c5"),
                 response_ended)
    usage.between_sessions()  # the Codex process is gone, and its turn with it
    assert not usage.generating()
    assert after(main, started)
    monkeypatch.setattr(launcher._SessionUsage, "STALE_SECONDS", 0.0)  # a turn that was dropped without a word
    assert not usage.generating()
    monkeypatch.setattr(launcher._SessionUsage, "STALE_SECONDS", 900.0)
    assert not after(main, _entry("event_msg", type="turn_aborted"))

    # A CLI that writes no usage records: the new token total marks the end of a response.
    older = day / "rollout-2026-12-07T09-00-00-019f7a62-bbbb-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    assert after(older, started, item("function_call", call_id="c1"))
    assert not after(older, _token_count(10, 5))
    assert after(older, item("function_call_output", call_id="c1"))
    assert not after(older, ended)


def _codex_reader(launcher, home, **bounds):
    """A session-file reader whose background thread is stopped: every look is the test's own."""
    counted = meter()
    usage = launcher._SessionUsage(counted, home, logging.getLogger("test"))
    usage.close()
    for name, value in bounds.items():
        setattr(usage, name, value)
    return counted, usage


def test_codex_reads_regular_session_files_only_and_waits_for_none(tmp_path):
    launcher = importlib.import_module("agents.codex.launch_agent")
    day = tmp_path / "sessions" / "2026" / "12" / "07"
    day.mkdir(parents=True)
    session = day / "rollout-2026-12-07T08-00-00-019f7a60-1c2d-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    fifo = day / "rollout-2026-12-07T08-00-01-019f7a60-2222-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    link = day / "rollout-2026-12-07T08-00-02-019f7a60-3333-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    elsewhere = tmp_path / "elsewhere.jsonl"
    elsewhere.write_text("".join(_token_count(n * 10 ** 6, n * 10 ** 6) for n in (1, 2, 3)))
    counted, usage = _codex_reader(launcher, tmp_path)

    def returns(*steps):
        """On a thread of its own: a read that waits for a writer does not come back."""
        thread = threading.Thread(target=lambda: [step() for step in steps], daemon=True)
        thread.start()
        thread.join(5)
        return not thread.is_alive()

    try:
        # The agent can write the Codex home: a FIFO and a link, named like session files.
        os.mkfifo(fifo)
        link.symlink_to(elsewhere)
        session.write_text(_token_count(1000, 40))
        assert returns(usage.poll, usage.between_sessions)
        assert counted.used() == {"context_tokens": 1000, "output_tokens": 40}
        # The same in the place of a file that is being read already.
        session.unlink()
        os.mkfifo(session)
        assert returns(usage.poll, usage.between_sessions)
        session.unlink()
        session.symlink_to(elsewhere)
        assert returns(usage.poll, usage.close)
        assert counted.used() == {"context_tokens": 1000, "output_tokens": 40}
        # Nor does a look that is stuck all the same hold up the end of a session or of the launch.
        usage.DRAIN_SECONDS = 0.05
        with usage._looking:
            assert returns(usage.between_sessions, usage.close)
    finally:
        for path in (fifo, session):  # a reader that did wait for a writer is let go
            try:
                os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass


def test_codex_session_files_are_read_a_bounded_piece_at_a_time_with_the_same_result(tmp_path, caplog):
    launcher = importlib.import_module("agents.codex.launch_agent")
    day = tmp_path / "sessions" / "2026" / "12" / "07"
    day.mkdir(parents=True)
    session = day / "rollout-2026-12-07T08-00-00-019f7a60-1c2d-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    helper = day / "rollout-2026-12-07T08-05-00-019f7a61-aaaa-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    whole, at_once = _codex_reader(launcher, tmp_path, LINE_BYTES=2048)
    pieces, piecewise = _codex_reader(launcher, tmp_path, READ_BYTES=1024, LINE_BYTES=2048)
    ended, at_the_end = _codex_reader(launcher, tmp_path, READ_BYTES=1024, LINE_BYTES=2048)
    hurried, in_a_hurry = _codex_reader(launcher, tmp_path, READ_BYTES=1024, LINE_BYTES=2048, DRAIN_SECONDS=0.0)
    # Forty responses, and among them a line that is longer than a reader keeps.
    responses = [_token_count(100 * count, 10 * count) for count in range(1, 41)]
    long_line = _entry("response_item", type="message", role="assistant", content="x" * 5000)
    written = "".join(responses[:20]) + long_line + "".join(responses[20:])
    session.write_text(written)
    helper.write_text(_token_count(700, 30))  # another thread of the launch, with one response
    total = {"context_tokens": 4700, "output_tokens": 430}

    assert not at_once.poll() and whole.used() == total  # the bound of a real look is far above these files
    assert piecewise.poll()  # stopped at its bound: more is left
    # The bound is each file's: the long file does not keep the look from the other one.
    assert pieces.record()["responses"]["stream"] == written[:1024].count("\n") + 1
    full = 1  # looks that took as much of the long file as a look may
    while piecewise.poll():
        full += 1
    assert full == len(written) // 1024
    # The same responses, and the same line skipped, wherever a look stopped.
    assert pieces.used() == total and pieces.record()["responses"] == whole.record()["responses"]
    assert piecewise.long_lines == at_once.long_lines == 1
    # At the end of a session nothing is left for a later look.
    at_the_end.between_sessions()
    assert ended.used() == total
    # But it does not read without end: what is left is said.
    caplog.set_level(logging.WARNING)
    in_a_hurry.close()
    assert 0 < hurried.used()["output_tokens"] < 430 and "not read to their end" in caplog.text


def test_deepseek_harness_is_routed_where_its_endpoint_is_known():
    launcher = importlib.import_module("agents.deepseek_harness.launch_agent")
    chat = {"protocol": "chat-completions", "base_url": None}
    assert launcher._route_through_gateway(chat, {}) is chat  # no gateway is offered
    with model_gateway.serving(meter()) as gateway:
        environment = {}
        routed = launcher._route_through_gateway(chat, environment)
        assert routed["base_url"].startswith("http://127.0.0.1:") and chat["base_url"] is None
        assert routed["model_gateway_upstream"] == "https://api.deepseek.com" and "127.0.0.1" in environment["NO_PROXY"]
        # The default endpoint of the other protocol is not known here: only an explicit one is routed.
        messages = {"protocol": "messages", "base_url": None}
        assert launcher._route_through_gateway(messages, {}) is messages
        explicit = launcher._route_through_gateway(messages, {"DEEPSEEK_BASE_URL": "https://ds.example.com/anthropic"})
        assert explicit["model_gateway_upstream"] == "https://ds.example.com/anthropic"
        assert gateway.record()["upstreams"] == ["api.deepseek.com", "ds.example.com"]
        # An endpoint that takes the key under another header name gets a route of its own.
        keyed = launcher._route_through_gateway({**chat, "api_key_header": "Subscription-Key"}, {})
        assert keyed["base_url"] not in (routed["base_url"], explicit["base_url"])
        assert keyed["model_gateway_upstream"] == "https://api.deepseek.com"
