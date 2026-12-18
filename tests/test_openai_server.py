"""P3-1 OpenAI-compatible server (CT 109 + Mac, no mlx_lm): real ``ThreadingHTTPServer`` on an
ephemeral port, mock ``InferenceEngine`` with a real ``threading.Lock``."""

from __future__ import annotations

import http.client
import json
import socket
import struct
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mlx_qwen4_edge.cli import build_parser
from mlx_qwen4_edge.server import openai_server as srv
from mlx_qwen4_edge.server.openai_server import (
    ChatCompletionRequest,
    MLXQwen4Engine,
    OpenAIServer,
    StreamChunk,
    apply_stop_sequences,
)

PIECES = ["こんにちは", "、", "世界", "。", " Hello", " STOP", " after"]


class MockEngine:
    model_id = "mock-qwen4"

    def __init__(self) -> None:
        self._gpu_lock = threading.Lock()
        self.n_chunks = len(PIECES)
        self.delay = 0.0
        self.chunks_emitted = 0
        self.closed = threading.Event()  # upstream generator closed before completion
        self.lock_released = threading.Event()
        self.requests: list[ChatCompletionRequest] = []

    def health_info(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "busy": self._gpu_lock.locked()}

    def model_info(self) -> dict[str, Any]:
        return {"id": self.model_id, "object": "model", "created": 0, "owned_by": "test"}

    def stream_chat(self, request: ChatCompletionRequest) -> Iterator[StreamChunk]:
        self.requests.append(request)
        return self._locked(request)

    def _locked(self, request: ChatCompletionRequest) -> Iterator[StreamChunk]:
        self._gpu_lock.acquire()
        self.lock_released.clear()
        try:
            yield from apply_stop_sequences(self._raw(), request.stop_list)
        finally:
            self._gpu_lock.release()
            self.lock_released.set()

    def _raw(self) -> Iterator[StreamChunk]:
        self.chunks_emitted = 0
        self.closed.clear()
        try:
            for i in range(self.n_chunks):
                if self.delay:
                    time.sleep(self.delay)
                self.chunks_emitted += 1
                yield StreamChunk(
                    text=PIECES[i % len(PIECES)], prompt_tokens=7, completion_tokens=i + 1
                )
            yield StreamChunk(
                text="", finish_reason="length", prompt_tokens=7, completion_tokens=self.n_chunks
            )
        except GeneratorExit:
            self.closed.set()
            raise


@pytest.fixture
def server() -> Iterator[tuple[OpenAIServer, MockEngine]]:
    engine = MockEngine()
    s = OpenAIServer(engine, "127.0.0.1", 0, cors_origin="http://localhost:3000")
    t = threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield s, engine
    finally:
        s.shutdown()
        s.server_close()
        t.join(timeout=5)


def _request(
    s: OpenAIServer, method: str, path: str, body: Any = None, raw: bytes | None = None
) -> tuple[int, dict[str, str], bytes]:
    host, port = s.address
    conn = http.client.HTTPConnection(host, port, timeout=10)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    out = resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    conn.close()
    return out


def _chat_body(**kw: Any) -> dict[str, Any]:
    return {"model": "x", "messages": [{"role": "user", "content": "hi"}], **kw}


def _cors_ok(headers: dict[str, str]) -> None:
    assert headers["access-control-allow-origin"] == "http://localhost:3000"
    assert headers["access-control-allow-methods"] == "GET, POST, OPTIONS"
    assert headers["access-control-allow-headers"] == "Content-Type, Authorization"


# --------------------------------------------------------------------------------------
# Schema / stop helper
# --------------------------------------------------------------------------------------
def test_request_schema_extra_body_multipart_and_unknown_fields() -> None:
    req = ChatCompletionRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": None},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "A"},
                        {"type": "image_url", "image_url": {"url": "data:..."}},
                        {"type": "text", "text": "B"},
                    ],
                },
            ],
            "temperature": None,
            "max_tokens": None,
            "max_completion_tokens": 64,
            "user": "u",
            "stream_options": {"include_usage": True},
            "presence_penalty": 0.5,
            "extra_body": {"ja_guard": True, "kv_bits": "auto", "adaptive_kv_threshold": 10},
            "chat_template_kwargs": {"enable_thinking": True},
        }
    )
    assert [m.text() for m in req.messages] == ["", "A\nB"]
    assert (req.temperature, req.top_p, req.max_tokens) == (0.0, 1.0, 64)
    assert (req.ja_guard, req.kv_bits, req.adaptive_kv_threshold) == (True, "auto", 10)
    assert req.enable_thinking is True
    # A top-level field wins over extra_body.
    req = ChatCompletionRequest.model_validate(
        _chat_body(ja_guard=False, kv_bits=8, extra_body={"ja_guard": True, "kv_bits": 4})
    )
    assert (req.ja_guard, req.kv_bits) == (False, 8)
    assert ChatCompletionRequest.model_validate(_chat_body(stop="X")).stop_list == ["X"]
    assert ChatCompletionRequest.model_validate(_chat_body(stop=["", "Y"])).stop_list == ["Y"]


@pytest.mark.parametrize(
    "bad",
    [
        {"messages": []},
        {"messages": [{"content": "no role"}]},
        _chat_body(kv_bits=3),
        _chat_body(kv_bits="fast"),
        _chat_body(temperature=-1),
        _chat_body(max_tokens=0),
        _chat_body(extra_body={"kv_bits": 2}),
    ],
)
def test_request_schema_rejects(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ChatCompletionRequest.model_validate(bad)


def _chunks(texts: list[str], closed: list[bool]) -> Iterator[StreamChunk]:
    try:
        for t in texts:
            yield StreamChunk(text=t)
        yield StreamChunk(text="", finish_reason="length")
    except GeneratorExit:
        closed.append(True)
        raise


def test_stop_sequence_split_across_chunks_closes_upstream() -> None:
    closed: list[bool] = []
    out = list(apply_stop_sequences(_chunks(["Hel", "lo S", "TO", "P tail"], closed), ["STOP"]))
    assert "".join(c.text for c in out) == "Hello "
    assert out[-1].finish_reason == "stop"
    assert all("S" not in c.text for c in out)  # never leaks a stop-string prefix
    assert closed == [True]


def test_stop_sequence_earliest_wins_and_flush() -> None:
    out = list(apply_stop_sequences(_chunks(["abcXYdefZ"], []), ["Z", "XY"]))
    assert ("".join(c.text for c in out), out[-1].finish_reason) == ("abc", "stop")
    out = list(apply_stop_sequences(_chunks(["ab", "cd"], []), ["ZZZ"]))
    assert ("".join(c.text for c in out), out[-1].finish_reason) == ("abcd", "length")
    out = list(apply_stop_sequences(_chunks(["ab"], []), []))
    assert [c.text for c in out] == ["ab", ""]


# --------------------------------------------------------------------------------------
# HTTP endpoints
# --------------------------------------------------------------------------------------
def test_health_models_and_cors_preflight(server: tuple[OpenAIServer, MockEngine]) -> None:
    s, _ = server
    status, headers, body = _request(s, "GET", "/health")
    assert status == 200
    assert json.loads(body) == {"status": "ok", "model_id": "mock-qwen4", "busy": False}
    _cors_ok(headers)
    status, headers, body = _request(s, "GET", "/v1/models")
    assert status == 200 and json.loads(body)["object"] == "list"
    assert json.loads(body)["data"][0]["id"] == "mock-qwen4"
    _cors_ok(headers)
    status, headers, body = _request(s, "OPTIONS", "/v1/chat/completions")
    assert status == 204 and body == b""
    _cors_ok(headers)
    status, headers, body = _request(s, "GET", "/nope")
    assert status == 404 and "error" in json.loads(body)
    _cors_ok(headers)


def test_chat_completion_non_streaming(server: tuple[OpenAIServer, MockEngine]) -> None:
    s, engine = server
    body = _chat_body(
        stop=[" STOP"],
        user="cline",
        stream_options={"include_usage": True},
        extra_body={"ja_guard": True, "kv_bits": "auto"},
        messages=[{"role": "user", "content": [{"type": "text", "text": "日本語で"}]}],
    )
    status, headers, raw = _request(s, "POST", "/v1/chat/completions", body)
    assert status == 200, raw
    _cors_ok(headers)
    out = json.loads(raw)
    assert out["object"] == "chat.completion" and out["model"] == "mock-qwen4"
    choice = out["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "こんにちは、世界。 Hello"}
    assert choice["finish_reason"] == "stop"
    assert out["usage"]["prompt_tokens"] == 7
    assert out["usage"]["total_tokens"] == 7 + out["usage"]["completion_tokens"]
    req = engine.requests[-1]
    assert (req.ja_guard, req.kv_bits) == (True, "auto")
    assert req.messages[0].text() == "日本語で"
    assert engine.lock_released.is_set() and not engine._gpu_lock.locked()

    status, _, raw = _request(s, "POST", "/v1/chat/completions", _chat_body())
    assert json.loads(raw)["choices"][0]["finish_reason"] == "length"


def _sse_events(raw: bytes) -> list[str]:
    text = raw.decode()
    assert text.endswith("data: [DONE]\n\n")
    return [e.removeprefix("data: ") for e in text.split("\n\n") if e]


def test_chat_completion_streaming(server: tuple[OpenAIServer, MockEngine]) -> None:
    s, engine = server
    status, headers, raw = _request(s, "POST", "/v1/chat/completions", _chat_body(stream=True))
    assert status == 200
    assert headers["content-type"] == "text/event-stream; charset=utf-8"
    assert headers["cache-control"] == "no-cache"
    assert headers["connection"] == "keep-alive"
    _cors_ok(headers)
    events = _sse_events(raw)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "".join(PIECES)
    assert [c["choices"][0]["finish_reason"] for c in chunks[1:-1]] == [None] * len(PIECES)
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "length"}
    assert chunks[-1]["usage"]["completion_tokens"] == len(PIECES)
    assert not engine._gpu_lock.locked()


def test_streaming_with_stop(server: tuple[OpenAIServer, MockEngine]) -> None:
    s, _ = server
    _, _, raw = _request(s, "POST", "/v1/chat/completions", _chat_body(stream=True, stop="STOP"))
    chunks = [json.loads(e) for e in _sse_events(raw)[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "こんにちは、世界。 Hello "
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        b"[1, 2]",
        json.dumps({"messages": []}).encode(),
        json.dumps(_chat_body(kv_bits=3)).encode(),
        json.dumps(_chat_body(messages="hi")).encode(),
    ],
)
def test_invalid_payload_400(server: tuple[OpenAIServer, MockEngine], raw: bytes) -> None:
    s, engine = server
    status, headers, body = _request(s, "POST", "/v1/chat/completions", raw=raw)
    assert status == 400
    _cors_ok(headers)
    err = json.loads(body)["error"]
    assert err["type"] == "invalid_request_error" and err["message"]
    assert engine.requests == []


def test_client_disconnect_mid_stream_releases_gpu_lock(
    server: tuple[OpenAIServer, MockEngine],
) -> None:
    s, engine = server
    engine.n_chunks, engine.delay = 100_000, 0.002
    body = json.dumps(_chat_body(stream=True)).encode()
    host, port = s.address
    sock = socket.create_connection((host, port), timeout=10)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )
    received = b""
    while received.count(b"data: ") < 5:
        received += sock.recv(4096)
    assert b"text/event-stream" in received
    assert engine._gpu_lock.locked()
    # Abortive close (RST) so the server's next write fails immediately.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()

    assert engine.lock_released.wait(timeout=5), "GPU lock not released after disconnect"
    assert engine.closed.is_set(), "generation was not aborted via gen.close()"
    assert not engine._gpu_lock.locked()
    emitted = engine.chunks_emitted
    assert emitted < 1_000
    time.sleep(0.05)
    assert engine.chunks_emitted == emitted  # nothing generated after the abort

    engine.n_chunks, engine.delay = 3, 0.0
    status, _, raw = _request(s, "POST", "/v1/chat/completions", _chat_body())
    assert status == 200
    assert json.loads(raw)["choices"][0]["message"]["content"] == "".join(PIECES[:3])


def test_concurrent_requests_are_serialized(server: tuple[OpenAIServer, MockEngine]) -> None:
    s, engine = server
    engine.delay = 0.01
    results: list[int] = []

    def go() -> None:
        results.append(_request(s, "POST", "/v1/chat/completions", _chat_body())[0])

    threads = [threading.Thread(target=go) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.02)
    health = json.loads(_request(s, "GET", "/health")[2])  # never blocks on the GPU lock
    assert health["busy"] is True
    for t in threads:
        t.join(timeout=10)
    assert results == [200, 200, 200] and not engine._gpu_lock.locked()


# --------------------------------------------------------------------------------------
# MLXQwen4Engine wiring (no mlx_lm: loaders and _generate are injected / stubbed)
# --------------------------------------------------------------------------------------
class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        self.calls.append({"messages": messages, **kw})
        return "|".join(m["content"] for m in messages)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]


def _engine(tmp_path: Path, **kw: Any) -> tuple[MLXQwen4Engine, dict[str, Any]]:
    seen: dict[str, Any] = {}
    tok = FakeTokenizer()

    def model_loader(path: Path, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        seen.update(kwargs)
        return SimpleNamespace(layers=[]), {"rotated": False, "quant_module_counts": {"4bit": 1}}

    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"max_position_embeddings": 262144}})
    )
    engine = MLXQwen4Engine(
        tmp_path,
        model_id="e3b",
        model_loader=model_loader,
        tokenizer_loader=lambda _p: tok,
        **kw,
    )
    return engine, seen


def test_engine_wiring_info_and_prompt(tmp_path: Path) -> None:
    engine, seen = _engine(tmp_path, wired_limit_bytes=123)
    assert seen["kv_bits"] == "auto" and seen["kv_group_size"] == 64
    health = engine.health_info()
    assert health["ready"] and not health["busy"] and health["wired_limit_bytes"] == 123
    assert health["kv_bits"] == "auto" and health["adaptive_kv_threshold"] == 4096
    assert health["ja_guard_loaded"] is False
    info = engine.model_info()
    assert info["id"] == "e3b" and info["context_length"] == 262144
    req = ChatCompletionRequest.model_validate(
        _chat_body(enable_thinking=True, messages=[{"role": "user", "content": [{"text": "ab"}]}])
    )
    assert engine.encode_prompt(req) == [ord("a"), ord("b")]
    call = engine.raw_tokenizer.calls[-1]
    assert call["enable_thinking"] is True and call["add_generation_prompt"] is True
    assert call["tokenize"] is False
    # Unpatched model + explicit 4-bit request -> client error, not a silent dense fallback.
    with pytest.raises(ValueError, match="not patched"):
        engine._make_cache(ChatCompletionRequest.model_validate(_chat_body(kv_bits=4)), 10)
    with pytest.raises(ValueError):
        _engine(tmp_path, kv_bits=3)


def test_engine_stream_chat_lock_lifecycle(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    closed: list[bool] = []

    def fake_generate(request: ChatCompletionRequest) -> Iterator[StreamChunk]:
        assert engine._gpu_lock.locked()
        return _chunks(["a", "b", "STOP", "c"], closed)

    engine._generate = fake_generate  # type: ignore[method-assign]
    req = ChatCompletionRequest.model_validate(_chat_body(stop="STOP"))
    gen = engine.stream_chat(req)
    assert not engine._gpu_lock.locked()  # lazily acquired on first next()
    assert "".join(c.text for c in gen) == "ab"
    assert not engine._gpu_lock.locked() and closed == [True]
    assert (engine.requests_served, engine.requests_aborted) == (1, 0)

    gen = engine.stream_chat(ChatCompletionRequest.model_validate(_chat_body()))
    next(gen)
    assert engine._gpu_lock.locked()
    srv.close_iterator(gen)  # client disconnect
    assert not engine._gpu_lock.locked()
    assert (engine.requests_served, engine.requests_aborted) == (1, 1)


# --------------------------------------------------------------------------------------
# CLI / import guards
# --------------------------------------------------------------------------------------
def test_cli_serve_options() -> None:
    args = build_parser().parse_args(["serve", "models/e3b"])
    assert (args.host, args.port, args.kv_bits, args.kv_group_size) == (
        "127.0.0.1",
        8000,
        "auto",
        64,
    )
    assert (args.adaptive_kv_threshold, args.cors_origin) == (4096, "*")
    assert args.fused_metal is True and args.default_ja_guard is False and args.rotated is False
    args = build_parser().parse_args(
        ["serve", "m", "--kv-bits", "none", "--no-fused-metal", "--default-ja-guard"]
    )
    assert args.kv_bits is None and args.fused_metal is False and args.default_ja_guard
    assert build_parser().parse_args(["serve", "m", "--kv-bits", "8"]).kv_bits == 8
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve", "m", "--kv-bits", "3"])


def test_no_top_level_heavy_imports() -> None:
    import ast
    import inspect

    for node in ast.parse(inspect.getsource(srv)).body:
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for n in names:
            assert not n.startswith(
                ("mlx_lm", "transformers", "fastapi", "uvicorn", "starlette")
            ), n
