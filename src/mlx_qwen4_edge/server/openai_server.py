"""OpenAI-compatible local server for E3b (P3-1 / Plan 003): ``mlx-qwen4-edge serve``.

Zero new dependencies: stdlib ``ThreadingHTTPServer`` + ``pydantic`` + ``threading.Lock``.

* ``GET /health``: readiness + MLX active/peak memory, wired limit, last tok/s, KV stats.
* ``GET /v1/models``: the loaded checkpoint (OpenAI model list).
* ``POST /v1/chat/completions``: JSON or SSE (``stream: true``; ``text/event-stream``,
  ``Cache-Control: no-cache``, ``Connection: keep-alive``, HTTP/1.1 chunked framing,
  terminated by ``data: [DONE]``). ``ja_guard`` / ``kv_bits`` / ``adaptive_kv_threshold`` /
  ``enable_thinking`` may be top-level or inside ``extra_body``; unknown OpenAI params are
  ignored (Cline / Open WebUI send many).

GPU safety: one ``threading.Lock`` per engine is held for the whole generator lifetime
(``acquire`` -> ``try: yield ... finally: release``), so concurrent requests queue, and a
client disconnect (``BrokenPipeError`` / ``ConnectionResetError``) -> ``gen.close()`` aborts
generation and frees the lock at once. ``/health`` and ``/v1/models`` never take the lock.

CT 109 has no ``mlx_lm`` / ``transformers``: they are only imported inside
``MLXQwen4Engine`` methods that run on the Mac.
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Protocol

import mlx.core as mx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mlx_qwen4_edge.runtime.ja_guard import JaGuardLogitsProcessor, build_ja_guard_processor
from mlx_qwen4_edge.runtime.kv_quant import (
    ADAPTIVE_KV_MODE,
    DEFAULT_ADAPTIVE_KV_THRESHOLD,
    DEFAULT_KV_GROUP_SIZE,
    SUPPORTED_KV_BITS,
    get_sparse_kv_stats,
    make_adaptive_kv_cache,
    validate_kv_mode,
)
from mlx_qwen4_edge.runtime.qwen4_loader import GIB, load_qwen4_model, load_qwen4_tokenizer

logger = logging.getLogger(__name__)

QWEN4_VOCAB_SIZE = 248_320  # Mac probe: Qwen4-35B-A3B embedding rows (ja_guard mask length)
MAX_BODY_BYTES = 16 * 1024 * 1024
EXTRA_BODY_KEYS = ("ja_guard", "kv_bits", "adaptive_kv_threshold", "enable_thinking")
_NULLABLE_DEFAULTS = ("temperature", "top_p", "max_tokens", "stream", "enable_thinking")

KVMode = int | Literal["auto"] | None


# --------------------------------------------------------------------------------------
# Request schema
# --------------------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        """Plain text; OpenAI multipart lists keep only ``text`` parts (images dropped)."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = [
            p["text"]
            for p in self.content
            if p.get("type", "text") in ("text", "input_text") and isinstance(p.get("text"), str)
        ]
        return "\n".join(parts)


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=1)
    stream: bool = False
    stop: str | list[str] | None = None
    extra_body: dict[str, Any] | None = None
    ja_guard: bool | None = None
    kv_bits: int | Literal["auto"] | None = None
    adaptive_kv_threshold: int | None = Field(default=None, ge=0)
    enable_thinking: bool = False

    @model_validator(mode="before")
    @classmethod
    def _merge_extra_body(cls, data: Any) -> Any:
        """``null`` -> default; ``extra_body`` / ``chat_template_kwargs`` fill unset fields."""
        if not isinstance(data, dict):
            return data
        data = {k: v for k, v in data.items() if not (k in _NULLABLE_DEFAULTS and v is None)}
        if "max_tokens" not in data and data.get("max_completion_tokens") is not None:
            data["max_tokens"] = data["max_completion_tokens"]
        tmpl = data.get("chat_template_kwargs")
        if (
            isinstance(tmpl, dict)
            and "enable_thinking" not in data
            and tmpl.get("enable_thinking") is not None
        ):
            data["enable_thinking"] = tmpl["enable_thinking"]
        extra = data.get("extra_body")
        if isinstance(extra, dict):
            for key in EXTRA_BODY_KEYS:
                if data.get(key) is None and extra.get(key) is not None:
                    data[key] = extra[key]
        return data

    @field_validator("kv_bits")
    @classmethod
    def _check_kv_bits(cls, v: KVMode) -> KVMode:
        if isinstance(v, int) and v not in SUPPORTED_KV_BITS:
            raise ValueError(f"kv_bits must be one of {SUPPORTED_KV_BITS}, 'auto' or null")
        return v

    @property
    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        stops = [self.stop] if isinstance(self.stop, str) else self.stop
        return [s for s in stops if s]


@dataclass(frozen=True)
class StreamChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_tps: float = 0.0
    kv_bits_used: int | None = None


class InferenceEngine(Protocol):
    model_id: str

    def health_info(self) -> dict[str, Any]: ...

    def model_info(self) -> dict[str, Any]: ...

    def stream_chat(self, request: ChatCompletionRequest) -> Iterator[StreamChunk]: ...


# --------------------------------------------------------------------------------------
# Stop sequences (streaming-safe)
# --------------------------------------------------------------------------------------
def _earliest_stop(text: str, stops: Sequence[str]) -> int | None:
    hits = [i for i in (text.find(s) for s in stops) if i >= 0]
    return min(hits) if hits else None


def apply_stop_sequences(
    chunks: Iterator[StreamChunk], stops: Sequence[str]
) -> Iterator[StreamChunk]:
    """Truncate at the earliest stop string (``finish_reason="stop"``) and close ``chunks``.

    Holds back ``max(len(stop)) - 1`` chars so a stop string split across deltas is never
    partially emitted. Closing ``chunks`` aborts the upstream generation immediately.
    """
    stops = [s for s in stops if s]
    try:
        if not stops:
            yield from chunks
            return
        hold = max(len(s) for s in stops) - 1
        buf = ""
        last: StreamChunk | None = None
        for chunk in chunks:
            last = chunk
            buf += chunk.text
            idx = _earliest_stop(buf, stops)
            if idx is not None:
                yield replace(chunk, text=buf[:idx], finish_reason="stop")
                return
            if chunk.finish_reason is not None:
                yield replace(chunk, text=buf)
                return
            cut = max(len(buf) - hold, 0)
            if cut:
                yield replace(chunk, text=buf[:cut])
                buf = buf[cut:]
        if buf and last is not None:
            yield replace(last, text=buf)
    finally:
        close_iterator(chunks)


def close_iterator(it: Iterator[Any]) -> None:
    """``gen.close()`` for generators (raises ``GeneratorExit`` at the paused ``yield``)."""
    close = getattr(it, "close", None)
    if close is not None:
        close()


# --------------------------------------------------------------------------------------
# MLX engine (Mac)
# --------------------------------------------------------------------------------------
def _context_length(model_dir: Path) -> int | None:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text())
    text = cfg.get("text_config", cfg)
    n = text.get("max_position_embeddings", cfg.get("max_position_embeddings"))
    return int(n) if n is not None else None


class MLXQwen4Engine:
    """E3b on ``mlx_lm.generate.stream_generate`` with adaptive KV and opt-in ``ja_guard``."""

    def __init__(
        self,
        model_dir: Path,
        *,
        model_id: str | None = None,
        rotated: bool = False,
        fused_metal: bool = True,
        tokenizer_path: Path | None = None,
        kv_bits: KVMode = ADAPTIVE_KV_MODE,
        kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
        adaptive_kv_threshold: int = DEFAULT_ADAPTIVE_KV_THRESHOLD,
        default_ja_guard: bool = False,
        ja_guard_cache_dir: Path | None = None,
        vocab_size: int = QWEN4_VOCAB_SIZE,
        wired_limit_bytes: int | None = None,
        model_loader: Callable[..., tuple[Any, dict[str, Any]]] = load_qwen4_model,
        tokenizer_loader: Callable[[Path], Any] = load_qwen4_tokenizer,
        adapter_path: Path | None = None,
        merge_adapter: bool = True,
    ) -> None:
        validate_kv_mode(kv_bits, kv_group_size)
        if adaptive_kv_threshold < 0:
            raise ValueError("adaptive_kv_threshold must be >= 0")
        # P3-3 LoRA: forwarded only when set, so custom loaders without these kwargs still work
        adapter_kwargs: dict[str, Any] = {}
        if adapter_path is not None:
            adapter_kwargs = {"adapter_path": Path(adapter_path), "merge_adapter": merge_adapter}
        self.adapter_path = adapter_path
        self.model_dir = Path(model_dir)
        self.model_id = model_id or self.model_dir.name
        self.kv_bits: KVMode = kv_bits
        self.kv_group_size = kv_group_size
        self.adaptive_kv_threshold = adaptive_kv_threshold
        self.default_ja_guard = default_ja_guard
        self.ja_guard_cache_dir = ja_guard_cache_dir
        self.vocab_size = vocab_size
        self.wired_limit_bytes = wired_limit_bytes
        self.model, self.load_meta = model_loader(
            self.model_dir,
            rotated=rotated,
            fused_metal=fused_metal,
            kv_bits=kv_bits,
            kv_group_size=kv_group_size,
            **adapter_kwargs,
        )
        self.raw_tokenizer = tokenizer_loader(tokenizer_path or self.model_dir)
        self.context_length = _context_length(self.model_dir)
        self.created = int(time.time())
        self._gpu_lock = threading.Lock()
        self._wrapper: Any = None
        self._ja_guard: JaGuardLogitsProcessor | None = None
        self.requests_served = 0
        self.requests_aborted = 0
        self.last_generation_tps = 0.0
        self.last_prompt_tps = 0.0
        self.last_kv_bits_used: int | None = None
        if default_ja_guard:
            self._get_ja_guard()

    # ---- info (lock-free) ------------------------------------------------------------
    def health_info(self) -> dict[str, Any]:
        stats = get_sparse_kv_stats(self.model)
        return {
            "model_id": self.model_id,
            "ready": True,
            "busy": self._gpu_lock.locked(),
            "requests_served": self.requests_served,
            "requests_aborted": self.requests_aborted,
            "last_generation_tps": self.last_generation_tps,
            "last_prompt_tps": self.last_prompt_tps,
            "last_kv_bits_used": self.last_kv_bits_used,
            "active_memory_gib": mx.get_active_memory() / GIB,
            "peak_memory_gib": mx.get_peak_memory() / GIB,
            "wired_limit_bytes": self.wired_limit_bytes,
            "kv_bits": self.kv_bits,
            "adaptive_kv_threshold": self.adaptive_kv_threshold,
            "ja_guard_default": self.default_ja_guard,
            "ja_guard_loaded": self._ja_guard is not None,
            "sparse_kv_stats": stats.as_dict() if stats is not None else None,
        }

    def model_info(self) -> dict[str, Any]:
        meta = self.load_meta
        return {
            "id": self.model_id,
            "object": "model",
            "created": self.created,
            "owned_by": "mlx-qwen4-edge",
            "context_length": self.context_length,
            "quantization": {
                "quant_module_counts": meta.get("quant_module_counts"),
                "tiered_module_counts": meta.get("tiered_module_counts"),
                "rotated": meta.get("rotated"),
                "fused_metal": meta.get("fused_metal"),
                "kv_bits": self.kv_bits,
                "kv_group_size": self.kv_group_size,
                "adaptive_kv_threshold": self.adaptive_kv_threshold,
            },
            "adapter": {
                "path": meta.get("adapter_path"),
                "merged": meta.get("adapter_merged", False),
            },
        }

    # ---- generation (GPU lock held for the generator lifetime) -----------------------
    def stream_chat(self, request: ChatCompletionRequest) -> Iterator[StreamChunk]:
        self._gpu_lock.acquire()
        finished = False
        try:
            yield from apply_stop_sequences(self._generate(request), request.stop_list)
            finished = True
        finally:
            if finished:
                self.requests_served += 1
            else:
                self.requests_aborted += 1
            self._gpu_lock.release()

    def _get_ja_guard(self) -> JaGuardLogitsProcessor:
        if self._ja_guard is None:
            self._ja_guard = build_ja_guard_processor(
                self.raw_tokenizer, self.vocab_size, cache_dir=self.ja_guard_cache_dir
            )
        return self._ja_guard

    def _tokenizer_wrapper(self) -> Any:
        if self._wrapper is None:
            from mlx_lm.tokenizer_utils import TokenizerWrapper  # type: ignore[import-not-found]

            self._wrapper = TokenizerWrapper(self.raw_tokenizer)
        return self._wrapper

    def encode_prompt(self, request: ChatCompletionRequest) -> list[int]:
        messages = [{"role": m.role, "content": m.text()} for m in request.messages]
        prompt = self.raw_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=request.enable_thinking,
        )
        return list(self.raw_tokenizer.encode(prompt, add_special_tokens=False))

    def _make_cache(self, request: ChatCompletionRequest, n_prompt: int) -> tuple[Any, int | None]:
        mode = request.kv_bits if request.kv_bits is not None else self.kv_bits
        if mode is None:
            return None, None  # stream_generate builds the model's default (BF16) cache
        threshold = (
            request.adaptive_kv_threshold
            if request.adaptive_kv_threshold is not None
            else self.adaptive_kv_threshold
        )
        try:
            return make_adaptive_kv_cache(
                self.model,
                prompt_tokens=n_prompt,
                max_tokens=request.max_tokens,
                threshold=threshold,
                explicit_kv_bits=None if mode == ADAPTIVE_KV_MODE else int(mode),
                kv_group_size=self.kv_group_size,
            )
        except RuntimeError as exc:  # quantized KV requested on an unpatched model
            raise ValueError(str(exc)) from exc

    def _generate(self, request: ChatCompletionRequest) -> Iterator[StreamChunk]:
        from mlx_lm.generate import stream_generate  # type: ignore[import-not-found]
        from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

        prompt_ids = self.encode_prompt(request)
        cache, kv_used = self._make_cache(request, len(prompt_ids))
        processors: list[Any] = []
        use_guard = request.ja_guard if request.ja_guard is not None else self.default_ja_guard
        if use_guard:
            guard = self._get_ja_guard()
            guard.reset()
            processors.append(guard)
        self.last_kv_bits_used = kv_used
        sampler = make_sampler(temp=request.temperature, top_p=request.top_p)
        for resp in stream_generate(
            self.model,
            self._tokenizer_wrapper(),
            prompt=prompt_ids,
            max_tokens=request.max_tokens,
            sampler=sampler,
            logits_processors=processors or None,
            prompt_cache=cache,
        ):
            self.last_generation_tps = float(resp.generation_tps)
            self.last_prompt_tps = float(resp.prompt_tps)
            yield StreamChunk(
                text=resp.text,
                finish_reason=resp.finish_reason,
                prompt_tokens=int(resp.prompt_tokens),
                completion_tokens=int(resp.generation_tokens),
                generation_tps=float(resp.generation_tps),
                kv_bits_used=kv_used,
            )


# --------------------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------------------
class RequestError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def _error_body(message: str, err_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "param": None, "code": None}}


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'body'}: {e['msg']}" for e in exc.errors()
    )


class _OpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mlx-qwen4-edge"
    engine: InferenceEngine
    cors_origin: str = "*"

    # ---- plumbing ----------------------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib signature)
        logger.debug("%s - %s", self.address_string(), format % args)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", self.cors_origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        super().end_headers()

    def _path(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, status: int, message: str, err_type: str) -> None:
        self._send_json(status, _error_body(message, err_type))

    def _read_request(self) -> ChatCompletionRequest:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from exc
        if length <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "empty request body")
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise RequestError(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
        try:
            return ChatCompletionRequest.model_validate(payload)
        except ValidationError as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, _validation_message(exc)) from exc

    # ---- routes ------------------------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802 (stdlib naming)
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self._path()
        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", **self.engine.health_info()})
        elif path == "/v1/models":
            self._send_json(HTTPStatus.OK, {"object": "list", "data": [self.engine.model_info()]})
        else:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"no route GET {path}", "not_found_error")

    def do_POST(self) -> None:  # noqa: N802
        path = self._path()
        if path != "/v1/chat/completions":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"no route POST {path}", "not_found_error")
            return
        try:
            request = self._read_request()
        except RequestError as exc:
            self._send_error_json(exc.status, str(exc), "invalid_request_error")
            return
        self._chat(request)

    # ---- chat completions --------------------------------------------------------------
    def _chat(self, request: ChatCompletionRequest) -> None:
        gen = self.engine.stream_chat(request)
        try:
            try:
                first = next(gen, None)  # queues on the GPU lock; config errors surface here
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_request_error")
                return
            except Exception as exc:
                logger.exception("generation failed before the first token")
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
                return
            meta = {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "created": int(time.time()),
                "model": self.engine.model_id,
            }
            if request.stream:
                self._stream(gen, first, meta)
            else:
                self._complete(gen, first, meta)
        finally:
            close_iterator(gen)  # abort generation + release the GPU lock (no-op if exhausted)

    def _complete(
        self, gen: Iterator[StreamChunk], first: StreamChunk | None, meta: dict[str, Any]
    ) -> None:
        chunks = [first] if first is not None else []
        try:
            chunks.extend(gen)
        except Exception as exc:
            logger.exception("generation failed")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
            return
        last = chunks[-1] if chunks else StreamChunk(text="", finish_reason="stop")
        finish = next((c.finish_reason for c in reversed(chunks) if c.finish_reason), "stop")
        body = {
            **meta,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(c.text for c in chunks)},
                    "finish_reason": finish,
                }
            ],
            "usage": _usage(last),
            "mlx_qwen4_edge": _telemetry(last),
        }
        try:
            self._send_json(HTTPStatus.OK, body)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            logger.info("client disconnected before the response was written (%s)", exc)
            self.close_connection = True

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _sse(self, payload: dict[str, Any] | str) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self._write_chunk(f"data: {text}\n\n".encode())

    def _stream(
        self, gen: Iterator[StreamChunk], first: StreamChunk | None, meta: dict[str, Any]
    ) -> None:
        base = {**meta, "object": "chat.completion.chunk"}

        def delta(d: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {**base, "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}

        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self._sse(delta({"role": "assistant", "content": ""}))
            last, finish = first, None
            for chunk in itertools.chain([first] if first is not None else [], gen):
                last = chunk
                if chunk.text:
                    self._sse(delta({"content": chunk.text}))
                finish = chunk.finish_reason or finish
            final = delta({}, finish or "stop")
            if last is not None:
                final |= {"usage": _usage(last), "mlx_qwen4_edge": _telemetry(last)}
            self._sse(final)
            self._sse("[DONE]")
            self._write_chunk(b"")  # chunked terminator
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            logger.info("client disconnected mid-stream (%s): aborting generation", exc)
            self.close_connection = True
        except Exception as exc:
            logger.exception("generation failed mid-stream")
            self.close_connection = True
            try:
                self._sse(_error_body(str(exc), "server_error"))
                self._sse("[DONE]")
                self._write_chunk(b"")
            except OSError:
                pass
        finally:
            close_iterator(gen)  # client gone / done: abort generation, free the GPU lock


def _usage(chunk: StreamChunk) -> dict[str, int]:
    return {
        "prompt_tokens": chunk.prompt_tokens,
        "completion_tokens": chunk.completion_tokens,
        "total_tokens": chunk.prompt_tokens + chunk.completion_tokens,
    }


def _telemetry(chunk: StreamChunk) -> dict[str, Any]:
    return {"generation_tps": chunk.generation_tps, "kv_bits_used": chunk.kv_bits_used}


class OpenAIServer:
    """``ThreadingHTTPServer`` bound to one ``InferenceEngine`` (port ``0`` = ephemeral)."""

    def __init__(
        self,
        engine: InferenceEngine,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        cors_origin: str = "*",
    ) -> None:
        handler = type(
            "OpenAIHandler", (_OpenAIHandler,), {"engine": engine, "cors_origin": cors_origin}
        )
        self.engine = engine
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.httpd.server_address[:2]
        return str(host), int(port)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self.httpd.serve_forever(poll_interval=poll_interval)

    def shutdown(self) -> None:
        """Stop ``serve_forever`` (call from another thread)."""
        self.httpd.shutdown()

    def server_close(self) -> None:
        self.httpd.server_close()
