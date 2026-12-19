"""QSA-sparse Gather-before-Dequantize quantized KV cache for ``qwen4_exp`` (P2-2 / Plan 002).

Plugging mlx-lm's ``QuantizedKVCache`` straight into ``qwen4_exp.Attention`` silently
disables QSA sparse selection (``sparse = ... and not quantized``) and regresses to dense SDPA
over the full ``kv_len`` (32K: ``42.09 -> 30.93 tok/s``). ``SparseQuantizedAttention`` keeps
the QSA path alive on a quantized ``cache[0]``:

* ``selection = (tok, valid)`` from ``QSAIndexer`` -> ``mx.take`` ONLY the ``M`` (<= 2,052)
  selected rows of the packed ``(w, scales, biases)`` buffers -> ``mx.dequantize`` ONLY those
  rows -> MLX standard ``mx.fast.scaled_dot_product_attention`` (no custom SDPA kernel).
  Exact, because affine groups run along ``head_dim``: dequantization is row-local, so
  ``take(dequant(W), r) == dequant(take(W, r), take(S, r), take(B, r))`` bit-for-bit.
* Gate 1 Guard 3: only ``cache[0]`` (Attention K/V) is quantized; ``cache[1]`` (Indexer)
  stays a BF16 ``KVCache`` so the top-k block selection itself is unaffected.
* Opt-in: ``kv_bits=None`` never touches the model (zero short-context overhead).
* Adaptive (P3-1, ``kv_bits="auto"``): layers are wrapped once at load time but
  ``model.make_cache`` stays the BF16 factory; ``make_adaptive_kv_cache`` picks BF16 or a
  4-bit ``cache[0]`` per request from ``prompt_tokens + max_tokens`` (no mid-generation
  conversion). A BF16 ``cache[0]`` makes the wrapper a zero-overhead passthrough.

CT 109 has no ``mlx_lm``: nothing here imports it at module level. ``make_qwen4_kv_cache``
imports ``mlx_lm.models.cache`` lazily (class overrides allowed for tests) and the dense
within-budget path falls back to a pure-MLX ``mx.quantized_matmul`` SDPA.

Hot paths are zero-sync: counters are Python ``int``; no ``.item()`` / ``.tolist()`` /
``mx.eval`` / NumPy, only shape metadata is read on the host.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import cache, partial
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn

SUPPORTED_KV_BITS = (4, 8)
SUPPORTED_KV_GROUP_SIZES = (32, 64, 128)
DEFAULT_KV_GROUP_SIZE = 64
QUERY_BLOCK_SIZE = 128  # Prefill query chunk: bounds the (S_blk, n_kv, M, head_dim) gather
FULL_ATTENTION = "full_attention"
DEFAULT_ADAPTIVE_KV_THRESHOLD = 4096  # prompt + max_tokens above this -> quantized cache[0]
ADAPTIVE_KV_MODE = "auto"

KVBits = int | Literal["auto"] | None

QuantTuple = tuple[mx.array, mx.array, mx.array]


# --------------------------------------------------------------------------------------
# Observable counters (no silent regression to dense)
# --------------------------------------------------------------------------------------
@dataclass
class SparseKVStats:
    """Per-call path counters shared by all patched layers (pure Python ints, zero sync)."""

    sparse_decode_calls: int = 0
    sparse_prefill_calls: int = 0
    dense_within_budget_calls: int = 0
    dense_fallback_over_budget_calls: int = 0
    adaptive_bf16_requests: int = 0  # make_adaptive_kv_cache -> BF16 cache
    adaptive_quant_requests: int = 0  # make_adaptive_kv_cache -> quantized cache[0]

    def reset(self) -> None:
        self.sparse_decode_calls = 0
        self.sparse_prefill_calls = 0
        self.dense_within_budget_calls = 0
        self.dense_fallback_over_budget_calls = 0
        self.adaptive_bf16_requests = 0
        self.adaptive_quant_requests = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def validate_kv_quant_config(kv_bits: int, kv_group_size: int) -> None:
    if kv_bits not in SUPPORTED_KV_BITS:
        raise ValueError(f"kv_bits={kv_bits} unsupported; expected one of {SUPPORTED_KV_BITS}")
    _validate_kv_group_size(kv_group_size)


def _validate_kv_group_size(kv_group_size: int) -> None:
    if kv_group_size not in SUPPORTED_KV_GROUP_SIZES:
        raise ValueError(
            f"kv_group_size={kv_group_size} unsupported; expected one of {SUPPORTED_KV_GROUP_SIZES}"
        )


def validate_kv_mode(kv_bits: KVBits, kv_group_size: int) -> None:
    """Accepts ``None``, ``"auto"`` or a supported bit width (with a supported group size)."""
    if kv_bits is None:
        return
    if kv_bits == ADAPTIVE_KV_MODE:
        _validate_kv_group_size(kv_group_size)
        return
    if isinstance(kv_bits, (str, bool)):
        raise ValueError(f"kv_bits={kv_bits!r} unsupported; expected None, 'auto', 4 or 8")
    validate_kv_quant_config(kv_bits, kv_group_size)


def select_adaptive_kv_bits(
    prompt_tokens: int,
    max_tokens: int,
    *,
    threshold: int = DEFAULT_ADAPTIVE_KV_THRESHOLD,
    explicit_kv_bits: int | None = None,
    long_kv_bits: int = 4,
) -> int | None:
    """Request-start KV policy: ``explicit_kv_bits`` wins; else ``long_kv_bits`` iff
    ``prompt_tokens + max_tokens > threshold``, otherwise ``None`` (BF16)."""
    if prompt_tokens < 0 or max_tokens < 0 or threshold < 0:
        raise ValueError(
            f"prompt_tokens={prompt_tokens}, max_tokens={max_tokens}, threshold={threshold} "
            "must all be >= 0"
        )
    if long_kv_bits not in SUPPORTED_KV_BITS:
        raise ValueError(f"long_kv_bits={long_kv_bits} unsupported; expected {SUPPORTED_KV_BITS}")
    if explicit_kv_bits is not None:
        if explicit_kv_bits not in SUPPORTED_KV_BITS:
            raise ValueError(
                f"explicit_kv_bits={explicit_kv_bits} unsupported; expected {SUPPORTED_KV_BITS}"
            )
        return explicit_kv_bits
    return long_kv_bits if prompt_tokens + max_tokens > threshold else None


# --------------------------------------------------------------------------------------
# Pure MLX Gather-before-Dequantize helpers (CT 109 testable)
# --------------------------------------------------------------------------------------
def sanitize_sparse_indices(tok: mx.array, valid: mx.array, cache_len: int) -> mx.array:
    """Clamp valid indices into ``[0, cache_len)`` and send invalid slots to row 0.

    Padding (``valid == False``) may carry ``-1`` / ``>= cache_len``; after this no gather can
    ever read out of bounds. Invalid slots are masked out of the softmax downstream.
    """
    tok = tok.astype(mx.int32)
    return mx.where(valid, mx.clip(tok, 0, cache_len - 1), mx.zeros_like(tok))


def gather_dequantize_kv_1d(
    packed: QuantTuple, rows: mx.array, *, group_size: int, bits: int
) -> mx.array:
    """Decode gather: ``packed`` = ``(w, scales, biases)`` buffers ``(B, n_kv, T, *)``;
    ``rows`` = flat row ids ``b * n_kv * T + h * T + t`` of shape ``(B, n_kv, M)``.

    Returns ``(B, n_kv, M, head_dim)``; only the ``M`` gathered rows are dequantized.
    """
    w, scales, biases = packed
    n_rows = w.shape[0] * w.shape[1] * w.shape[2]
    gw = mx.take(w.reshape(n_rows, w.shape[-1]), rows, axis=0)
    gs = mx.take(scales.reshape(n_rows, scales.shape[-1]), rows, axis=0)
    gb = mx.take(biases.reshape(n_rows, biases.shape[-1]), rows, axis=0)
    return mx.dequantize(gw, gs, gb, group_size=group_size, bits=bits)


def gather_dequantize_kv_prefill_block(
    packed: QuantTuple, idx: mx.array, *, n_kv_heads: int, group_size: int, bits: int
) -> mx.array:
    """Prefill gather for batch 0: ``idx`` = sanitized token ids ``(S_blk, M)``.

    All ``n_kv_heads`` in ONE ``mx.take`` + ONE ``mx.dequantize`` (no per-head loop).
    Returns ``(S_blk, n_kv, M, head_dim)`` (GQA-native layout for SDPA with ``S_blk`` as batch).
    """
    w, scales, biases = packed
    t_alloc = w.shape[2]
    head_offsets = mx.arange(0, n_kv_heads * t_alloc, t_alloc, dtype=mx.int32)
    rows = head_offsets.reshape(n_kv_heads, 1, 1) + idx[None, :, :]  # (n_kv, S_blk, M)
    n_rows = n_kv_heads * t_alloc
    gw = mx.take(w[0].reshape(n_rows, w.shape[-1]), rows, axis=0)
    gs = mx.take(scales[0].reshape(n_rows, scales.shape[-1]), rows, axis=0)
    gb = mx.take(biases[0].reshape(n_rows, biases.shape[-1]), rows, axis=0)
    out = mx.dequantize(gw, gs, gb, group_size=group_size, bits=bits)
    return out.transpose(1, 0, 2, 3)


def selection_key_mask(safe_tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    """``(B, S, M)`` selection -> dense ``(B, S, kv_len)`` bool mask (dup-safe scatter-add)."""
    b, s, _ = safe_tok.shape
    bi = mx.arange(b, dtype=mx.int32).reshape(b, 1, 1)
    si = mx.arange(s, dtype=mx.int32).reshape(1, s, 1)
    hits = mx.zeros((b, s, kv_len), dtype=mx.int32)
    hits = hits.at[bi, si, safe_tok].add(valid.astype(mx.int32))
    return hits > 0


def dense_quantized_sdpa(
    q: mx.array,
    k_q: QuantTuple,
    v_q: QuantTuple,
    *,
    scale: float,
    mask: mx.array | str | None,
    group_size: int,
    bits: int,
) -> mx.array:
    """Pure-MLX dense SDPA on packed K/V via ``mx.quantized_matmul`` (no full dequantize).

    Mirrors mlx-lm ``quantized_scaled_dot_product_attention``. ``mask``: ``None``,
    ``"causal"`` (bottom-right aligned), or a bool / additive array broadcastable to
    ``(B, n_heads, S, kv_len)``.
    """
    b, n_heads, s, d = q.shape
    n_kv = k_q[0].shape[1]
    rep = n_heads // n_kv
    q = q * scale
    if rep > 1:
        q = q.reshape(b, n_kv, rep, s, d)
        k_q = (k_q[0][:, :, None], k_q[1][:, :, None], k_q[2][:, :, None])
        v_q = (v_q[0][:, :, None], v_q[1][:, :, None], v_q[2][:, :, None])
    scores = mx.quantized_matmul(q, *k_q, transpose=True, group_size=group_size, bits=bits)
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"unsupported mask mode {mask!r}")
        q_len, k_len = scores.shape[-2], scores.shape[-1]
        q_pos = mx.arange(k_len - q_len, k_len)
        mask = q_pos[:, None] >= mx.arange(k_len)[None]
    if mask is not None:
        if rep > 1 and mask.ndim == 4:
            mask = mx.expand_dims(mask, 2)  # (B, H|1, S, L) -> (B, H|1, 1, S, L) for GQA
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    scores = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(scores, *v_q, transpose=False, group_size=group_size, bits=bits)
    return out.reshape(b, n_heads, s, -1) if rep > 1 else out


@cache
def _mlx_lm_sdpa() -> Callable[..., mx.array] | None:
    """mlx-lm's cache-aware SDPA (quantized-aware) when installed (Mac), else ``None``."""
    for name in ("mlx_lm.models.base", "mlx_lm.layers.attention"):
        try:
            fn = getattr(importlib.import_module(name), "scaled_dot_product_attention", None)
        except ImportError:
            continue
        if fn is not None:
            return fn
    return None


# --------------------------------------------------------------------------------------
# Attention wrapper
# --------------------------------------------------------------------------------------
class SparseQuantizedAttention(nn.Module):
    """Drop-in for ``qwen4_exp.Attention`` that keeps QSA sparsity on a quantized ``cache[0]``.

    ``base`` provides the projections / norms / RoPE / indexer (same math as upstream);
    when ``cache`` is ``None`` or ``cache[0]`` is not quantized the call is forwarded to
    ``base`` unchanged. Paths (counted in ``stats``):

    * ``selection is None`` (``kv_len <= token_budget``): dense quantized SDPA.
    * ``S == 1``, any ``B``: sparse Decode gather (``(B, n_kv, M)`` rows, one take/dequant).
    * ``S > 1``, ``B == 1``: sparse Prefill in ``QUERY_BLOCK_SIZE`` query chunks.
    * otherwise (``S > 1``, ``B > 1``): dense quantized SDPA restricted to the selection
      via a scattered key mask (still no full dequantize).
    """

    def __init__(self, base: Any, stats: SparseKVStats) -> None:
        super().__init__()
        self.base = base
        self.stats = stats

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        base = self.base
        if (
            cache is None
            or not hasattr(cache[0], "bits")
            or not getattr(base, "sparse_attention", True)
        ):
            return base(x, mask=mask, cache=cache)
        kv_cache, idx_cache = cache[0], cache[1]
        b, s, _ = x.shape
        offset = kv_cache.offset

        q, gate = mx.split(base.q_proj(x).reshape(b, s, base.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(b, s, -1)
        q = base.q_norm(q).transpose(0, 2, 1, 3)
        k = base.k_norm(base.k_proj(x).reshape(b, s, base.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = base.v_proj(x).reshape(b, s, base.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = base.rope(q, offset=offset), base.rope(k, offset=offset)
        k_q, v_q = kv_cache.update_and_fetch(k, v)
        selection = base.indexer(x, idx_cache)

        gs, bits = kv_cache.group_size, kv_cache.bits
        if selection is None:
            self.stats.dense_within_budget_calls += 1
            # Tie the indexer cache update into the graph (upstream does the same).
            kv_cache.keys = (
                mx.depends(kv_cache.keys[0], (idx_cache.keys, idx_cache.values)),
                kv_cache.keys[1],
                kv_cache.keys[2],
            )
            out = self._dense(q, k_q, v_q, kv_cache, mask, gs, bits)
        else:
            tok, valid = selection
            if s == 1:
                self.stats.sparse_decode_calls += 1
                out = self._sparse_decode(q, kv_cache, tok, valid, gs, bits)
            elif b == 1:
                self.stats.sparse_prefill_calls += 1
                out = self._sparse_prefill(q, kv_cache, tok, valid, gs, bits)
            else:
                self.stats.dense_fallback_over_budget_calls += 1
                kv_len = k_q[0].shape[2]
                safe = sanitize_sparse_indices(tok, valid, kv_len)
                sel_mask = selection_key_mask(safe, valid, kv_len)[:, None]
                out = dense_quantized_sdpa(
                    q, k_q, v_q, scale=base.scale, mask=sel_mask, group_size=gs, bits=bits
                )

        out = out.transpose(0, 2, 1, 3).reshape(b, s, -1)
        return base.o_proj(out * mx.sigmoid(gate))

    def _dense(
        self,
        q: mx.array,
        k_q: QuantTuple,
        v_q: QuantTuple,
        kv_cache: Any,
        mask: Any,
        gs: int,
        bits: int,
    ) -> mx.array:
        sdpa = _mlx_lm_sdpa()
        if sdpa is not None:
            return sdpa(q, k_q, v_q, cache=kv_cache, scale=self.base.scale, mask=mask)
        return dense_quantized_sdpa(
            q, k_q, v_q, scale=self.base.scale, mask=mask, group_size=gs, bits=bits
        )

    def _sparse_decode(
        self, q: mx.array, kv_cache: Any, tok: mx.array, valid: mx.array, gs: int, bits: int
    ) -> mx.array:
        keys, values = kv_cache.keys, kv_cache.values
        b, n_kv, t_alloc = keys[0].shape[0], keys[0].shape[1], keys[0].shape[2]
        safe = sanitize_sparse_indices(tok, valid, t_alloc)  # (B, 1, M)
        first = mx.arange(0, b * n_kv * t_alloc, t_alloc, dtype=mx.int32).reshape(b, n_kv, 1)
        rows = first + safe[:, :1, :]  # (B, n_kv, M)
        k_sel = gather_dequantize_kv_1d(keys, rows, group_size=gs, bits=bits)
        v_sel = gather_dequantize_kv_1d(values, rows, group_size=gs, bits=bits)
        return mx.fast.scaled_dot_product_attention(
            q, k_sel, v_sel, scale=self.base.scale, mask=valid[:, None]
        )

    def _sparse_prefill(
        self, q: mx.array, kv_cache: Any, tok: mx.array, valid: mx.array, gs: int, bits: int
    ) -> mx.array:
        keys, values = kv_cache.keys, kv_cache.values
        n_kv, t_alloc = keys[0].shape[1], keys[0].shape[2]
        s = q.shape[2]
        safe = sanitize_sparse_indices(tok, valid, t_alloc)  # (1, S, M)
        outs: list[mx.array] = []
        for s0 in range(0, s, QUERY_BLOCK_SIZE):
            s1 = min(s0 + QUERY_BLOCK_SIZE, s)
            idx = safe[0, s0:s1]
            if outs:  # serialize blocks: bounds peak gather memory to one block
                idx = mx.depends(idx, outs[-1])
            k_sel = gather_dequantize_kv_prefill_block(
                keys, idx, n_kv_heads=n_kv, group_size=gs, bits=bits
            )
            v_sel = gather_dequantize_kv_prefill_block(
                values, idx, n_kv_heads=n_kv, group_size=gs, bits=bits
            )
            q_blk = q[0, :, s0:s1, :].transpose(1, 0, 2)[:, :, None, :]
            m_blk = valid[0, s0:s1, None, None, :]
            blk = mx.fast.scaled_dot_product_attention(
                q_blk, k_sel, v_sel, scale=self.base.scale, mask=m_blk
            )
            outs.append(blk[:, :, 0, :])
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None]


# --------------------------------------------------------------------------------------
# Cache construction & model patching
# --------------------------------------------------------------------------------------
def make_qwen4_kv_cache(
    model: Any,
    *,
    kv_bits: int | None = None,
    kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
    kv_cache_cls: Any = None,
    quant_kv_cache_cls: Any = None,
    cache_list_cls: Any = None,
    arrays_cache_cls: Any = None,
) -> list[Any]:
    """``qwen4_exp`` cache list with a quantized QSA ``cache[0]`` and BF16 Indexer ``cache[1]``.

    ``kv_bits=None`` -> the model's original BF16 ``make_cache()`` (``model._orig_make_cache``
    when patched, so it never returns / recurses into the bound quantized factory).
    Cache classes default to ``mlx_lm.models.cache`` (imported lazily); overrides exist for
    CT 109 tests.
    """
    if kv_bits is None:
        return getattr(model, "_orig_make_cache", model.make_cache)()
    validate_kv_quant_config(kv_bits, kv_group_size)
    if None in (kv_cache_cls, quant_kv_cache_cls, cache_list_cls, arrays_cache_cls):
        from mlx_lm.models import cache as c  # type: ignore[import-not-found]

        kv_cache_cls = kv_cache_cls or c.KVCache
        quant_kv_cache_cls = quant_kv_cache_cls or c.QuantizedKVCache
        cache_list_cls = cache_list_cls or c.CacheList
        arrays_cache_cls = arrays_cache_cls or c.ArraysCache
    caches: list[Any] = []
    for layer in model.layers:
        if layer.layer_type == FULL_ATTENTION:
            caches.append(
                cache_list_cls(
                    quant_kv_cache_cls(group_size=kv_group_size, bits=kv_bits),
                    kv_cache_cls(),  # QSA Indexer: strictly BF16 (Gate 1 Guard 3)
                )
            )
        else:
            caches.append(arrays_cache_cls(2 if layer.ple is None else 4))
    return caches


def patch_sparse_quant_kv(
    model: Any,
    *,
    kv_bits: KVBits = None,
    kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
    cache_classes: Mapping[str, Any] | None = None,
) -> SparseKVStats | None:
    """Wrap every ``full_attention`` ``self_attn`` (opt-in).

    * ``kv_bits=None``: returns ``None`` without touching ``model``.
    * ``kv_bits in (4, 8)``: also binds ``model.make_cache`` to the quantized factory, so
      ``mlx_lm.generate.stream_generate`` picks up the quantized ``CacheList`` (mlx-lm's own
      ``kv_bits`` is a silent no-op on ``CacheList``).
    * ``kv_bits="auto"``: ``model.make_cache`` stays the BF16 factory (default calls keep
      the zero-overhead passthrough); use ``make_adaptive_kv_cache(...)`` per request.

    Both patched modes keep the original factory as ``model._orig_make_cache``.
    ``cache_classes`` forwards ``*_cls`` overrides to ``make_qwen4_kv_cache`` (tests).
    """
    if kv_bits is None:
        return None
    validate_kv_mode(kv_bits, kv_group_size)
    if get_sparse_kv_stats(model) is not None:
        raise RuntimeError("model already patched with SparseQuantizedAttention")
    stats = SparseKVStats()
    patched = 0
    for layer in model.layers:
        if layer.layer_type == FULL_ATTENTION:
            layer.self_attn = SparseQuantizedAttention(layer.self_attn, stats)
            patched += 1
    if patched == 0:
        raise RuntimeError("no full_attention layers found to patch")
    model._orig_make_cache = model.make_cache
    if kv_bits != ADAPTIVE_KV_MODE:
        model.make_cache = partial(
            make_qwen4_kv_cache,
            model,
            kv_bits=kv_bits,
            kv_group_size=kv_group_size,
            **dict(cache_classes or {}),
        )
    model._sparse_kv_stats = stats
    model._sparse_kv_group_size = kv_group_size
    model._sparse_kv_cache_classes = dict(cache_classes or {})
    return stats


def get_sparse_kv_stats(model: Any) -> SparseKVStats | None:
    return getattr(model, "_sparse_kv_stats", None)


def _has_sparse_attention(model: Any) -> bool:
    return any(
        isinstance(getattr(layer, "self_attn", None), SparseQuantizedAttention)
        for layer in model.layers
    )


def make_adaptive_kv_cache(
    model: Any,
    *,
    prompt_tokens: int,
    max_tokens: int,
    threshold: int = DEFAULT_ADAPTIVE_KV_THRESHOLD,
    explicit_kv_bits: int | None = None,
    long_kv_bits: int = 4,
    kv_group_size: int | None = None,
) -> tuple[list[Any], int | None]:
    """Per-request cache: BF16 (``None``) or a quantized ``cache[0]``.

    Returns ``(cache, selected_kv_bits)`` (``select_adaptive_kv_bits``). A quantized cache
    requires a patched model (``SparseQuantizedAttention``); otherwise QSA sparsity would be
    silently lost, so that raises ``RuntimeError``.
    """
    selected = select_adaptive_kv_bits(
        prompt_tokens,
        max_tokens,
        threshold=threshold,
        explicit_kv_bits=explicit_kv_bits,
        long_kv_bits=long_kv_bits,
    )
    stats = get_sparse_kv_stats(model)
    if selected is None:
        if stats is not None:
            stats.adaptive_bf16_requests += 1
        return make_qwen4_kv_cache(model, kv_bits=None), None
    if stats is None or not _has_sparse_attention(model):
        raise RuntimeError(
            f"kv_bits={selected} selected but the model is not patched with "
            "SparseQuantizedAttention; load it with kv_bits='auto' (or 4 / 8)"
        )
    stats.adaptive_quant_requests += 1
    group_size: int = (
        kv_group_size
        if kv_group_size is not None
        else getattr(model, "_sparse_kv_group_size", DEFAULT_KV_GROUP_SIZE)
    )
    cache_classes = dict(getattr(model, "_sparse_kv_cache_classes", None) or {})
    caches = make_qwen4_kv_cache(model, kv_bits=selected, kv_group_size=group_size, **cache_classes)
    return caches, selected
