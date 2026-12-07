"""The model gateway against a local stand-in for a provider. No model is called."""
import http.client
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()


def meter(**limits):
    policy = {"output_tokens": 1000, "context_tokens": 100000, "uncalibrated": True, **limits}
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
        connection = http.client.HTTPConnection(base.hostname, base.port, timeout=10)
        connection.request("POST", base.path + "/v1/slow/messages", body=b'{"stream": true}')
        response = connection.getresponse()
        assert b"message_start" in response.read1(4096)
        # The task ends while the response is still streaming: closing the gateway ends the request.
    assert counted.used() == {"context_tokens": 7, "output_tokens": 1}
    assert gateway.record()["incomplete_responses"] == 1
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
    for bad in ("ftp://example.com", "https://", "https://example.com/v1?key=1"):
        with pytest.raises(ValueError, match="upstream"):
            model_gateway.ModelGateway(counted).endpoint(bad)


def test_there_is_no_gateway_outside_a_token_budget_task():
    assert model_gateway.endpoint("https://example.com") is None
    with model_gateway.serving(None) as gateway:
        assert gateway is None and model_gateway.endpoint("https://example.com") is None
    with model_gateway.serving(meter()) as gateway:
        assert gateway.record() is None  # no launcher asked for it: nothing listens
    environment = {"NO_PROXY": "localhost,.example.com"}
    model_gateway.reach_directly(environment)
    model_gateway.reach_directly(environment)
    assert environment == {"NO_PROXY": "localhost,.example.com,127.0.0.1", "no_proxy": "127.0.0.1"}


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

def test_claude_code_is_pointed_at_the_gateway_only_in_a_token_budget_task():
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
    for data, event in main:  # outside a token-budget task nothing is counted
        unmetered.event(data, event)

    def on_the_reader_thread(*pairs):  # the launcher reads the stream on a thread of its own
        reader = threading.Thread(target=lambda: [feed.event(data, event) for data, event in pairs])
        reader.start()
        reader.join()

    # A sub-agent's response overlaps the main conversation's.
    on_the_reader_thread(main[0], sub[0], main[1], sub[1], sub[2])
    assert counted.used() == {"context_tokens": 100, "output_tokens": 7}
    on_the_reader_thread(main[2], main[2])  # a second stop without a start adds nothing
    assert counted.used() == {"context_tokens": 200, "output_tokens": 37}
    assert counted.record()["feed"] == "stream" and counted.record()["enforcement"] == "response"


def _token_count(total_input, total_output):
    return json.dumps({"timestamp": "2026-12-07T08:00:00.000Z", "type": "event_msg", "payload": {
        "type": "token_count", "rate_limits": {"primary": None},
        "info": {"total_token_usage": {"input_tokens": total_input, "cached_input_tokens": 0,
                                       "output_tokens": total_output, "reasoning_output_tokens": 1,
                                       "total_tokens": total_input + total_output},
                 "last_token_usage": {"input_tokens": 1, "output_tokens": 1}}}}) + "\n"


def test_codex_usage_is_counted_per_response_from_its_session_file(tmp_path, monkeypatch):
    launcher = importlib.import_module("agents.codex.launch_agent")
    monkeypatch.setattr(launcher._SessionUsage, "POLL_SECONDS", 0.02)
    logger = logging.getLogger("test")
    thread_id = "019f7a60-1c2d-7e3f-8a4b-5c6d7e8f9a0b"
    day = tmp_path / "sessions" / "2026" / "12" / "07"
    day.mkdir(parents=True)
    session = day / f"rollout-2026-12-07T08-00-00-{thread_id}.jsonl"
    other = day / "rollout-2026-12-07T08-00-01-019f7a60-ffff-7e3f-8a4b-5c6d7e8f9a0b.jsonl"
    other.write_text(_token_count(10 ** 6, 10 ** 6))  # another task's thread in the same Codex home

    idle = launcher._SessionUsage(None, tmp_path, logger)  # not a token-budget task: no thread, no reads
    idle.follow(thread_id, resumed=False)
    idle.close()
    assert idle._poller is None and idle._thread_id is None
    assert launcher._codex_home({"CODEX_HOME": "/c"}) == launcher.Path("/c")
    assert launcher._codex_home({"HOME": "/h"}) == launcher.Path("/h/.codex")

    counted = meter()
    usage = launcher._SessionUsage(counted, tmp_path, logger)
    try:
        usage.follow("../../etc", resumed=False)  # not a thread id: nothing is looked up
        assert usage._thread_id is None
        usage.follow(thread_id, resumed=False)
        session.write_text(json.dumps({"type": "session_meta", "payload": {"id": thread_id}}) + "\n"
                           + _token_count(1000, 40))
        with session.open("a") as stream:
            stream.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": None}}) + "\n")
            stream.write(_token_count(1000, 40))  # the same total again: not a new response
            stream.write(_token_count(2500, 100)[:60])  # a line Codex is still writing
            stream.flush()
            deadline = time.monotonic() + 5
            while counted.used()["output_tokens"] < 40 and time.monotonic() < deadline:
                time.sleep(0.01)  # the launcher's poller picks the response up while the session runs
            assert counted.used() == {"context_tokens": 1000, "output_tokens": 40}
            stream.write(_token_count(2500, 100)[60:])
        usage.poll()
        assert counted.used() == {"context_tokens": 2500, "output_tokens": 100}
        usage.follow(thread_id, resumed=True)  # the next session of the same thread goes on where this ended
        with session.open("a") as stream:
            stream.write(_token_count(4500, 130))
    finally:
        usage.close()
    assert counted.used() == {"context_tokens": 4500, "output_tokens": 130}
    assert counted.record()["feed"] == "stream" and counted.record()["enforcement"] == "response"

    # A later launch resumes the thread: what the file already holds was counted by the earlier launch.
    later = meter()
    resumed = launcher._SessionUsage(later, tmp_path, logger)
    try:
        resumed.follow(thread_id, resumed=True)
        with session.open("a") as stream:
            stream.write(_token_count(5000, 150))
    finally:
        resumed.close()
    assert later.used() == {"context_tokens": 500, "output_tokens": 20}

    missing = launcher._SessionUsage(meter(), tmp_path / "nowhere", logger)
    monkeypatch.setattr(launcher._SessionUsage, "FIND_ATTEMPTS", 2)
    missing.follow(thread_id, resumed=False)
    for _ in range(3):
        missing.poll()
    missing.close()
    assert missing._path is None and missing._attempts == 2  # gives up; the turn report still counts

    config = {"budget_mode": "tokens", "token_budget": {"output_tokens": 5, "uncalibrated": True}}
    command = launcher._build_command("codex", "/w", None, config, "thread-1")
    assert "--ephemeral" not in command and command[-4:] == ["resume", "thread-1", "--", "-"]  # the file is kept


def test_deepseek_harness_is_routed_where_its_endpoint_is_known():
    launcher = importlib.import_module("agents.deepseek_harness.launch_agent")
    chat = {"protocol": "chat-completions", "base_url": None}
    assert launcher._route_through_gateway(chat, {}) is chat  # not a token-budget task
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
