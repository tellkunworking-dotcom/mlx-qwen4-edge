"""P2-2 QSA-sparse Gather-before-Dequantize quantized KV cache (CT 109 + Mac, no mlx_lm).

Mocks mirror the verified ``mlx-lm @ ba37bdb78`` contract: ``QuantizedKVCache`` keeps
pre-allocated ``(w, scales, biases)`` buffers (``step = 256``) and returns ``[:offset]``
slices; ``qwen4_exp.Attention`` exposes ``q/k/v/o_proj``, ``q/k_norm``, ``rope``, ``indexer``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
from conftest import assert_cpu_strict_and_gpu_nax

from mlx_qwen4_edge.runtime import kv_quant
from mlx_qwen4_edge.runtime.kv_quant import (
    QUERY_BLOCK_SIZE,
    SparseKVStats,
    SparseQuantizedAttention,
    gather_dequantize_kv_1d,
    gather_dequantize_kv_prefill_block,
    get_sparse_kv_stats,
    make_adaptive_kv_cache,
    make_qwen4_kv_cache,
    patch_sparse_quant_kv,
    sanitize_sparse_indices,
    select_adaptive_kv_bits,
)

HIDDEN, N_HEADS, N_KV, HEAD_DIM, GS = 64, 16, 2, 128, 64
BUDGET = 48


# --------------------------------------------------------------------------------------
# Mocks of mlx_lm.models.cache / qwen4_exp.Attention
# --------------------------------------------------------------------------------------
class MockKVCache:
    def __init__(self) -> None:
        self.keys: Any = None
        self.values: Any = None
        self.offset = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        self.keys = k if self.keys is None else mx.concatenate([self.keys, k], axis=2)
        self.values = v if self.values is None else mx.concatenate([self.values, v], axis=2)
        self.offset += k.shape[2]
        return self.keys, self.values


class MockQuantizedKVCache:
    step = 256

    def __init__(self, group_size: int = 64, bits: int = 8) -> None:
        self.keys: Any = None
        self.values: Any = None
        self.offset = 0
        self.group_size, self.bits = group_size, bits

    def _q(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        w, s, b = mx.quantize(x, group_size=self.group_size, bits=self.bits)
        return w, s, b

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[Any, Any]:
        b, n_kv, n, _ = k.shape
        prev = self.offset
        if self.keys is None or prev + n > self.keys[0].shape[2]:
            n_steps = (self.step + n - 1) // self.step
            new_t = n_steps * self.step

            def alloc(x: mx.array) -> tuple[mx.array, ...]:
                return tuple(
                    mx.zeros((b, n_kv, new_t, a.shape[-1]), dtype=a.dtype) for a in self._q(x)
                )

            nk, nv = alloc(k), alloc(v)
            if self.keys is not None:

                def grow(old: Any, new: tuple[mx.array, ...]) -> tuple[mx.array, ...]:
                    pairs = zip(old, new, strict=True)
                    return tuple(mx.concatenate([o[..., :prev, :], z], axis=2) for o, z in pairs)

                nk, nv = grow(self.keys, nk), grow(self.values, nv)
            self.keys, self.values = nk, nv
        self.offset += n
        for buf, x in ((self.keys, k), (self.values, v)):
            for i, a in enumerate(self._q(x)):
                buf[i][..., prev : self.offset, :] = a
        sl = slice(None, self.offset)
        return (
            tuple(a[..., sl, :] for a in self.keys),
            tuple(a[..., sl, :] for a in self.values),
        )


class MockCacheList:
    def __init__(self, *caches: Any) -> None:
        self.caches = caches

    def __getitem__(self, i: int) -> Any:
        return self.caches[i]


class MockArraysCache:
    def __init__(self, size: int) -> None:
        self.size = size


CACHE_CLASSES = {
    "kv_cache_cls": MockKVCache,
    "quant_kv_cache_cls": MockQuantizedKVCache,
    "cache_list_cls": MockCacheList,
    "arrays_cache_cls": MockArraysCache,
}


class MockIndexer(nn.Module):
    """Updates the BF16 indexer cache; returns the preset selection once ``kv_len > budget``."""

    def __init__(self) -> None:
        super().__init__()
        self.selection: tuple[mx.array, mx.array] | None = None

    def __call__(self, x: mx.array, idx_cache: Any) -> Any:
        k = x[:, None, :, :8]
        idx_cache.update_and_fetch(k, k)
        return self.selection if idx_cache.offset > BUDGET else None


class MockAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = N_HEADS, N_KV, HEAD_DIM
        self.scale = HEAD_DIM**-0.5
        self.q_proj = nn.Linear(HIDDEN, N_HEADS * HEAD_DIM * 2, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_HEADS * HEAD_DIM, HIDDEN, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM)
        self.k_norm = nn.RMSNorm(HEAD_DIM)
        self.rope = nn.RoPE(HEAD_DIM)
        self.indexer = MockIndexer()
        self.sparse_attention = True
        self.direct_calls = 0

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        self.direct_calls += 1
        return x * 2.0


def _qkv(attn: MockAttention, x: mx.array, offset: int) -> tuple[mx.array, ...]:
    b, s, _ = x.shape
    q, gate = mx.split(attn.q_proj(x).reshape(b, s, N_HEADS, -1), 2, axis=-1)
    q = attn.q_norm(q).transpose(0, 2, 1, 3)
    k = attn.k_norm(attn.k_proj(x).reshape(b, s, N_KV, -1)).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(b, s, N_KV, -1).transpose(0, 2, 1, 3)
    return attn.rope(q, offset=offset), attn.rope(k, offset=offset), v, gate.reshape(b, s, -1)


def _reference(
    attn: MockAttention,
    x: mx.array,
    kv: MockQuantizedKVCache,
    offset: int,
    selection: tuple[mx.array, mx.array],
) -> mx.array:
    """Full dequantize -> per (b, s) masked gather -> SDPA (the slow, obviously-right way)."""
    b, s, _ = x.shape
    q, _, _, gate = _qkv(attn, x, offset)
    kd = mx.dequantize(*kv.keys, group_size=kv.group_size, bits=kv.bits)
    vd = mx.dequantize(*kv.values, group_size=kv.group_size, bits=kv.bits)
    tok, valid = selection
    rows = []
    for bi in range(b):
        cols = []
        for si in range(s):
            t = mx.where(valid[bi, si], tok[bi, si], 0)
            ks, vs = kd[bi : bi + 1, :, t], vd[bi : bi + 1, :, t]
            qs = q[bi : bi + 1, :, si : si + 1]
            m = valid[bi, si][None, None, None]
            cols.append(mx.fast.scaled_dot_product_attention(qs, ks, vs, scale=attn.scale, mask=m))
        rows.append(mx.concatenate(cols, axis=2))
    out = mx.concatenate(rows, axis=0).transpose(0, 2, 1, 3).reshape(b, s, -1)
    return attn.o_proj(out * mx.sigmoid(gate))


def _random_selection(
    b: int, s: int, m: int, kv_len: int, seed: int, *, poison: bool = False
) -> tuple[mx.array, mx.array]:
    key_t, key_v = mx.random.split(mx.random.key(seed))
    tok = mx.random.randint(0, kv_len, (b, s, m), key=key_t).astype(mx.int32)
    valid = mx.random.uniform(shape=(b, s, m), key=key_v) > 0.25
    valid[..., 0] = True  # at least one valid key per query row
    if poison:  # out-of-range garbage on invalid slots must be harmless
        bad = mx.where(mx.arange(m) % 2 == 0, -7, 999999).astype(mx.int32)
        tok = mx.where(valid, tok, bad)
    return tok, valid


def _setup(
    b: int, prefix: int, bits: int, seed: int = 0
) -> tuple[MockAttention, SparseQuantizedAttention, SparseKVStats, MockCacheList]:
    mx.random.seed(seed)
    attn = MockAttention()
    mx.eval(attn.parameters())
    stats = SparseKVStats()
    wrapper = SparseQuantizedAttention(attn, stats)
    cache = MockCacheList(MockQuantizedKVCache(group_size=GS, bits=bits), MockKVCache())
    xp = mx.random.normal((b, prefix, HIDDEN))
    wrapper(xp, mask="causal", cache=cache)  # fill cache (within budget -> dense path)
    mx.eval(cache[0].keys, cache[0].values)
    stats.reset()
    return attn, wrapper, stats, cache


def _max_err(a: mx.array, b: mx.array) -> float:
    err = mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item()
    assert isinstance(err, float)
    return err


# --------------------------------------------------------------------------------------
# Gather-before-Dequantize helpers: exactness + spy
# --------------------------------------------------------------------------------------
def _packed(b: int, t: int, bits: int, seed: int) -> tuple[mx.array, mx.array, mx.array]:
    x = mx.random.normal((b, N_KV, t, HEAD_DIM), key=mx.random.key(seed))
    w, s, bb = mx.quantize(x, group_size=GS, bits=bits)
    return w, s, bb


@pytest.mark.parametrize("bits", [4, 8])
def test_gather_1d_matches_full_dequant_then_take(bits: int) -> None:
    b, t, m = 3, 512, 32
    packed = _packed(b, t, bits, seed=bits)
    tok = mx.random.randint(0, t, (b, 1, m), key=mx.random.key(7)).astype(mx.int32)
    first = mx.arange(0, b * N_KV * t, t, dtype=mx.int32).reshape(b, N_KV, 1)
    got = gather_dequantize_kv_1d(packed, first + tok, group_size=GS, bits=bits)
    full = mx.dequantize(*packed, group_size=GS, bits=bits)
    ref = mx.take_along_axis(full, mx.broadcast_to(tok, (b, N_KV, m))[..., None], axis=2)
    assert got.shape == (b, N_KV, m, HEAD_DIM)
    assert _max_err(got, ref) == 0.0


@pytest.mark.parametrize("bits", [4, 8])
def test_gather_prefill_block_matches_full_dequant_then_take(bits: int) -> None:
    t, s_blk, m = 512, 5, 32
    packed = _packed(1, t, bits, seed=10 + bits)
    idx = mx.random.randint(0, t, (s_blk, m), key=mx.random.key(3)).astype(mx.int32)
    got = gather_dequantize_kv_prefill_block(packed, idx, n_kv_heads=N_KV, group_size=GS, bits=bits)
    full = mx.dequantize(*packed, group_size=GS, bits=bits)[0]  # (n_kv, T, D)
    ref = full[:, idx].transpose(1, 0, 2, 3)  # (S_blk, n_kv, M, D)
    assert got.shape == (s_blk, N_KV, m, HEAD_DIM)
    assert _max_err(got, ref) == 0.0


@pytest.mark.parametrize("bits", [4, 8])
def test_dequantize_only_sees_selected_rows(bits: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spy: every ``mx.dequantize`` input has sequence length M (32), never T_alloc (512)."""
    _, wrapper, stats, cache = _setup(1, 300, bits)
    t_alloc = cache[0].keys[0].shape[2]
    assert t_alloc == 512
    seen: list[tuple[int, ...]] = []
    real = mx.dequantize

    def spy(w: mx.array, *args: Any, **kw: Any) -> mx.array:
        seen.append(tuple(w.shape))
        return real(w, *args, **kw)

    monkeypatch.setattr(mx, "dequantize", spy)
    m = 32
    wrapper.base.indexer.selection = _random_selection(1, 1, m, 301, seed=1)
    mx.eval(wrapper(mx.random.normal((1, 1, HIDDEN)), cache=cache))
    wrapper.base.indexer.selection = _random_selection(1, 3, m, 304, seed=2)
    mx.eval(wrapper(mx.random.normal((1, 3, HIDDEN)), cache=cache))
    assert stats.sparse_decode_calls == 1 and stats.sparse_prefill_calls == 1
    assert len(seen) == 4
    for shape in seen:
        assert shape[-2] == m and t_alloc not in shape, shape


def test_sanitize_sparse_indices_bounds() -> None:
    tok = mx.array([[[-7, 3, 999999, 10, -1]]], dtype=mx.int32)
    valid = mx.array([[[False, True, False, True, True]]])
    out = sanitize_sparse_indices(tok, valid, 8)
    assert out.tolist() == [[[0, 3, 0, 7, 0]]]


# --------------------------------------------------------------------------------------
# SparseQuantizedAttention paths
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("b", [1, 2, 4])
def test_batch_sparse_decode_matches_reference(b: int, bits: int) -> None:
    attn, wrapper, stats, cache = _setup(b, 100, bits, seed=b)
    kv = cache[0]
    m = 24
    sel = _random_selection(b, 1, m, 101, seed=100 + b, poison=True)
    tok, valid = sel
    assert b == 1 or not mx.array_equal(tok[0], tok[1]).item()  # per-batch selections differ
    attn.indexer.selection = sel
    x = mx.random.normal((b, 1, HIDDEN), key=mx.random.key(5))
    out = wrapper(x, cache=cache)
    mx.eval(out)
    assert stats.sparse_decode_calls == 1
    assert stats.dense_fallback_over_budget_calls == 0
    assert out.shape == (b, 1, HIDDEN)
    assert not (mx.isnan(out).any() | mx.isinf(out).any()).item()

    assert valid.dtype == mx.bool_

    def err() -> float:
        kv.offset = 100  # rewrite the same slot so the call replays on each stream
        stats.reset()
        got = wrapper(x, cache=cache)
        assert stats.sparse_decode_calls == 1
        assert stats.dense_fallback_over_budget_calls == 0
        return _max_err(got, _reference(attn, x, kv, 100, sel))

    assert_cpu_strict_and_gpu_nax(err, f"sparse decode B={b} bits={bits}")


@pytest.mark.parametrize("bits", [4, 8])
def test_vectorized_sparse_prefill_multi_block(bits: int) -> None:
    s, m = 140, 20  # 140 > QUERY_BLOCK_SIZE -> 2 blocks
    assert s > QUERY_BLOCK_SIZE
    attn, wrapper, stats, cache = _setup(1, 40, bits, seed=bits)
    kv = cache[0]
    sel = _random_selection(1, s, m, 40 + s, seed=9, poison=True)
    attn.indexer.selection = sel
    x = mx.random.normal((1, s, HIDDEN), key=mx.random.key(11))

    def err() -> float:
        kv.offset = 40  # re-run the same update deterministically on each stream
        stats.reset()
        out = wrapper(x, mask="causal", cache=cache)
        ref = _reference(attn, x, kv, 40, sel)
        e = _max_err(out, ref)
        assert stats.sparse_prefill_calls == 1
        assert stats.dense_fallback_over_budget_calls == 0
        assert not (mx.isnan(out).any() | mx.isinf(out).any()).item()
        return e

    assert_cpu_strict_and_gpu_nax(err, f"sparse prefill S={s} bits={bits}")


def test_within_budget_uses_dense_quantized_path() -> None:
    attn, wrapper, stats, cache = _setup(1, 20, 8)
    assert attn.indexer.selection is None
    x = mx.random.normal((1, 1, HIDDEN), key=mx.random.key(2))
    out = wrapper(x, cache=cache)
    mx.eval(out)
    assert stats.as_dict() == {
        "sparse_decode_calls": 0,
        "sparse_prefill_calls": 0,
        "dense_within_budget_calls": 1,
        "dense_fallback_over_budget_calls": 0,
        "adaptive_bf16_requests": 0,
        "adaptive_quant_requests": 0,
    }
    assert attn.direct_calls == 0

    def err() -> float:  # dense over all 21 keys == sparse over "select everything"
        kv = cache[0]
        q = _qkv(attn, x, 20)[0]
        got = kv_quant.dense_quantized_sdpa(
            q, *_sliced(kv), scale=attn.scale, mask=None, group_size=GS, bits=8
        )
        tok = mx.arange(21, dtype=mx.int32)[None, None]
        ref = wrapper._sparse_decode(q, kv, tok, mx.ones(tok.shape, mx.bool_), GS, 8)
        return _max_err(got, ref)

    assert_cpu_strict_and_gpu_nax(err, "dense quantized SDPA vs full sparse")


def _sliced(kv: MockQuantizedKVCache) -> tuple[Any, Any]:
    return (
        tuple(a[..., : kv.offset, :] for a in kv.keys),
        tuple(a[..., : kv.offset, :] for a in kv.values),
    )


def test_batched_prefill_over_budget_falls_back_to_masked_dense() -> None:
    attn, wrapper, stats, cache = _setup(2, 60, 8)
    kv = cache[0]
    sel = _random_selection(2, 3, 16, 63, seed=4, poison=True)
    attn.indexer.selection = sel
    x = mx.random.normal((2, 3, HIDDEN), key=mx.random.key(6))

    def err() -> float:
        kv.offset = 60
        stats.reset()
        out = wrapper(x, mask="causal", cache=cache)
        assert stats.dense_fallback_over_budget_calls == 1
        return _max_err(out, _reference_dedup(attn, x, kv, 60, sel))

    assert_cpu_strict_and_gpu_nax(err, "B>1 S>1 masked dense fallback")


def _reference_dedup(
    attn: MockAttention, x: mx.array, kv: MockQuantizedKVCache, offset: int, sel: Any
) -> mx.array:
    """Attention over the SET of selected keys (fallback semantics: duplicates count once)."""
    b, s, _ = x.shape
    q, _, _, gate = _qkv(attn, x, offset)
    kd = mx.dequantize(*kv.keys, group_size=GS, bits=kv.bits)[..., : kv.offset, :]
    vd = mx.dequantize(*kv.values, group_size=GS, bits=kv.bits)[..., : kv.offset, :]
    hits = kv_quant.selection_key_mask(
        sanitize_sparse_indices(sel[0], sel[1], kv.offset), sel[1], kv.offset
    )
    out = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=attn.scale, mask=hits[:, None])
    out = out.transpose(0, 2, 1, 3).reshape(b, s, -1)
    return attn.o_proj(out * mx.sigmoid(gate))


def test_passthrough_without_quantized_cache() -> None:
    attn = MockAttention()
    wrapper = SparseQuantizedAttention(attn, SparseKVStats())
    x = mx.ones((1, 2, HIDDEN))
    assert mx.array_equal(wrapper(x), x * 2.0).item()
    bf16 = MockCacheList(MockKVCache(), MockKVCache())
    assert mx.array_equal(wrapper(x, cache=bf16), x * 2.0).item()
    assert attn.direct_calls == 2
    assert wrapper.stats.as_dict() == SparseKVStats().as_dict()


# --------------------------------------------------------------------------------------
# Cache construction / patching / opt-in
# --------------------------------------------------------------------------------------
class MockModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        types = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
        self.layers = [
            SimpleNamespace(
                layer_type=t,
                ple=object() if i == 1 else None,
                self_attn=MockAttention() if t == "full_attention" else None,
            )
            for i, t in enumerate(types)
        ]
        self.original_make_cache_calls = 0

    def make_cache(self) -> list[Any]:
        self.original_make_cache_calls += 1
        return ["bf16-cache"]


def test_kv_bits_none_leaves_model_untouched() -> None:
    model = MockModel()
    attn = model.layers[2].self_attn
    assert patch_sparse_quant_kv(model, kv_bits=None) is None
    assert get_sparse_kv_stats(model) is None
    assert model.layers[2].self_attn is attn
    assert "make_cache" not in vars(model)
    assert make_qwen4_kv_cache(model, kv_bits=None) == ["bf16-cache"]


@pytest.mark.parametrize(("bits", "ratio"), [(4, 3.56), (8, 1.88)])
def test_indexer_stays_bf16_and_compression_ratio(bits: int, ratio: float) -> None:
    model = MockModel()
    caches = make_qwen4_kv_cache(model, kv_bits=bits, kv_group_size=64, **CACHE_CLASSES)
    assert [type(c).__name__ for c in caches] == [
        "MockArraysCache",
        "MockArraysCache",
        "MockCacheList",
        "MockArraysCache",
    ]
    assert [caches[0].size, caches[1].size, caches[3].size] == [2, 4, 2]
    kv, idx = caches[2][0], caches[2][1]
    assert (kv.bits, kv.group_size) == (bits, 64)
    assert not hasattr(idx, "bits")  # QSA Indexer cache stays BF16 (Gate 1 Guard 3)

    t = 1024
    k = mx.random.normal((1, 2, t, 256)).astype(mx.bfloat16)  # real QSA: n_kv=2, d=256
    kv.update_and_fetch(k, k)
    q_bytes = sum(a.nbytes for a in (*kv.keys, *kv.values))
    assert abs(2 * k.nbytes / q_bytes - ratio) < 0.01


def test_patch_wraps_full_attention_and_binds_make_cache() -> None:
    model = MockModel()
    base = model.layers[2].self_attn
    stats = patch_sparse_quant_kv(model, kv_bits=4, cache_classes=CACHE_CLASSES)
    assert stats is not None and get_sparse_kv_stats(model) is stats
    wrapped = model.layers[2].self_attn
    assert isinstance(wrapped, SparseQuantizedAttention)
    assert wrapped.base is base and wrapped.stats is stats
    assert model.layers[0].self_attn is None
    caches = model.make_cache()
    assert model.original_make_cache_calls == 0
    assert caches[2][0].bits == 4 and caches[2][0].group_size == 64
    with pytest.raises(RuntimeError, match="already patched"):
        patch_sparse_quant_kv(model, kv_bits=4)


@pytest.mark.parametrize(("bits", "gs"), [(3, 64), (2, 64), (4, 48), (8, 256)])
def test_invalid_kv_config_rejected(bits: int, gs: int) -> None:
    with pytest.raises(ValueError):
        patch_sparse_quant_kv(MockModel(), kv_bits=bits, kv_group_size=gs)


def test_stats_reset_and_as_dict() -> None:
    s = SparseKVStats(1, 2, 3, 4, 5, 6)
    assert s.as_dict()["dense_fallback_over_budget_calls"] == 4
    assert s.as_dict()["adaptive_bf16_requests"] == 5
    assert s.as_dict()["adaptive_quant_requests"] == 6
    s.reset()
    assert set(s.as_dict().values()) == {0}


# --------------------------------------------------------------------------------------
# P3-1 adaptive Sparse KV policy (request-start decision, no mid-generation conversion)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("prompt", "max_tokens", "expected"),
    [(0, 0, None), (4000, 96, None), (4000, 97, 4), (4096, 0, None), (4097, 0, 4), (1, 4096, 4)],
)
def test_select_adaptive_kv_bits_boundary(prompt: int, max_tokens: int, expected: Any) -> None:
    assert kv_quant.DEFAULT_ADAPTIVE_KV_THRESHOLD == 4096
    assert select_adaptive_kv_bits(prompt, max_tokens) == expected


def test_select_adaptive_kv_bits_overrides_and_validation() -> None:
    assert select_adaptive_kv_bits(10, 10, explicit_kv_bits=8) == 8  # explicit beats short
    assert select_adaptive_kv_bits(9000, 10, explicit_kv_bits=8) == 8
    assert select_adaptive_kv_bits(9000, 10, long_kv_bits=8) == 8
    assert select_adaptive_kv_bits(100, 1, threshold=100) == 4
    assert select_adaptive_kv_bits(100, 0, threshold=100) is None
    assert select_adaptive_kv_bits(0, 1, threshold=0) == 4
    for kwargs in (
        {"prompt_tokens": -1, "max_tokens": 0},
        {"prompt_tokens": 0, "max_tokens": -1},
        {"prompt_tokens": 0, "max_tokens": 0, "threshold": -1},
        {"prompt_tokens": 0, "max_tokens": 0, "explicit_kv_bits": 3},
        {"prompt_tokens": 0, "max_tokens": 0, "long_kv_bits": 2},
    ):
        with pytest.raises(ValueError):
            select_adaptive_kv_bits(**kwargs)


class BF16MockModel(MockModel):
    """``make_cache`` returns a real (mock) BF16 ``CacheList`` for the QSA layer."""

    def make_cache(self) -> list[Any]:
        self.original_make_cache_calls += 1
        return [
            MockArraysCache(2),
            MockArraysCache(4),
            MockCacheList(MockKVCache(), MockKVCache()),
            MockArraysCache(2),
        ]


def test_patch_auto_wraps_but_keeps_bf16_make_cache() -> None:
    model = BF16MockModel()
    base = model.layers[2].self_attn
    stats = patch_sparse_quant_kv(model, kv_bits="auto", cache_classes=CACHE_CLASSES)
    assert stats is not None and get_sparse_kv_stats(model) is stats
    wrapped = model.layers[2].self_attn
    assert isinstance(wrapped, SparseQuantizedAttention) and wrapped.base is base
    assert "make_cache" not in vars(model)  # default factory untouched (BF16)
    orig: Any = model._orig_make_cache
    assert len(orig()) == 4 and model.original_make_cache_calls == 1
    assert (model._sparse_kv_group_size, model._sparse_kv_cache_classes) == (64, CACHE_CLASSES)
    caches = model.make_cache()
    assert not hasattr(caches[2][0], "bits")
    with pytest.raises(RuntimeError, match="already patched"):
        patch_sparse_quant_kv(model, kv_bits="auto")


@pytest.mark.parametrize("bad", ["fast", "4", True])
def test_patch_rejects_unknown_kv_mode(bad: Any) -> None:
    with pytest.raises(ValueError):
        patch_sparse_quant_kv(MockModel(), kv_bits=bad)
    with pytest.raises(ValueError, match="kv_group_size"):
        patch_sparse_quant_kv(MockModel(), kv_bits="auto", kv_group_size=48)


def test_make_qwen4_kv_cache_none_after_fixed_patch_never_recurses() -> None:
    model = MockModel()
    patch_sparse_quant_kv(model, kv_bits=4, cache_classes=CACHE_CLASSES)
    assert model.make_cache()[2][0].bits == 4  # bound quantized factory (P2-2 unchanged)
    assert model.original_make_cache_calls == 0
    assert make_qwen4_kv_cache(model, kv_bits=None) == ["bf16-cache"]
    assert model.original_make_cache_calls == 1


def test_make_adaptive_kv_cache_short_vs_long_and_counters() -> None:
    model = BF16MockModel()
    stats = patch_sparse_quant_kv(model, kv_bits="auto", cache_classes=CACHE_CLASSES)
    assert stats is not None
    short, sel = make_adaptive_kv_cache(model, prompt_tokens=4000, max_tokens=96)
    assert sel is None and not hasattr(short[2][0], "bits")
    long, sel = make_adaptive_kv_cache(model, prompt_tokens=4000, max_tokens=97)
    assert sel == 4 and (long[2][0].bits, long[2][0].group_size) == (4, 64)
    assert not hasattr(long[2][1], "bits")  # Indexer stays BF16
    forced, sel = make_adaptive_kv_cache(
        model, prompt_tokens=1, max_tokens=1, explicit_kv_bits=8, kv_group_size=32
    )
    assert sel == 8 and (forced[2][0].bits, forced[2][0].group_size) == (8, 32)
    assert (stats.adaptive_bf16_requests, stats.adaptive_quant_requests) == (1, 2)
    assert model.original_make_cache_calls == 1


def test_make_adaptive_kv_cache_requires_patch_for_quant() -> None:
    model = BF16MockModel()
    caches, sel = make_adaptive_kv_cache(model, prompt_tokens=10, max_tokens=10)
    assert sel is None and len(caches) == 4  # unpatched + short: plain BF16, no stats
    with pytest.raises(RuntimeError, match="not patched"):
        make_adaptive_kv_cache(model, prompt_tokens=5000, max_tokens=10)


def test_auto_bf16_passthrough_vs_quantized_sparse_activation() -> None:
    mx.random.seed(3)
    model = BF16MockModel()
    stats = patch_sparse_quant_kv(model, kv_bits="auto", cache_classes=CACHE_CLASSES)
    assert stats is not None
    wrapped = model.layers[2].self_attn
    assert isinstance(wrapped, SparseQuantizedAttention)
    attn = wrapped.base
    mx.eval(attn.parameters())

    # Short request -> BF16 cache[0]: forwarded to the base attention, zero sparse counters.
    short, _ = make_adaptive_kv_cache(model, prompt_tokens=10, max_tokens=10)
    x = mx.random.normal((1, 4, HIDDEN))
    assert mx.array_equal(wrapped(x, mask="causal", cache=short[2]), x * 2.0).item()
    assert attn.direct_calls == 1
    assert stats.sparse_decode_calls == stats.dense_within_budget_calls == 0

    # Long request -> 4-bit cache[0]: QSA wrapper paths, never the base attention.
    long, _ = make_adaptive_kv_cache(model, prompt_tokens=8000, max_tokens=512)
    mx.eval(wrapped(mx.random.normal((1, 60, HIDDEN)), mask="causal", cache=long[2]))
    attn.indexer.selection = _random_selection(1, 1, 16, 61, seed=8)
    out = wrapped(mx.random.normal((1, 1, HIDDEN)), cache=long[2])
    mx.eval(out)
    assert out.shape == (1, 1, HIDDEN)
    assert attn.direct_calls == 1
    assert stats.dense_within_budget_calls == 1 and stats.sparse_decode_calls == 1
    assert stats.dense_fallback_over_budget_calls == 0
    assert (stats.adaptive_bf16_requests, stats.adaptive_quant_requests) == (1, 1)


# --------------------------------------------------------------------------------------
# Zero-sync guard
# --------------------------------------------------------------------------------------
HOT_PATHS: list[Callable[..., Any]] = [
    SparseQuantizedAttention.__call__,
    SparseQuantizedAttention._dense,
    SparseQuantizedAttention._sparse_decode,
    SparseQuantizedAttention._sparse_prefill,
    sanitize_sparse_indices,
    gather_dequantize_kv_1d,
    gather_dequantize_kv_prefill_block,
    kv_quant.selection_key_mask,
    kv_quant.dense_quantized_sdpa,
]


@pytest.mark.parametrize("fn", HOT_PATHS, ids=lambda f: f.__qualname__)
def test_hot_paths_have_no_host_sync(fn: Callable[..., Any]) -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("item", "tolist"), f"{fn.__qualname__}: .{node.attr}"
            if isinstance(node.value, ast.Name):
                assert (node.value.id, node.attr) != ("mx", "eval"), fn.__qualname__
                assert node.value.id not in ("np", "numpy"), fn.__qualname__
        if isinstance(node, ast.Name):
            assert node.id not in ("np", "numpy"), fn.__qualname__


def test_no_top_level_mlx_lm_or_numpy_import() -> None:
    """CT 109 (``--extra cpu``) has no ``mlx_lm``: importing the module must never need it."""
    for node in ast.parse(inspect.getsource(kv_quant)).body:
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for n in names:
            assert not n.startswith(("mlx_lm", "numpy")), n


# --------------------------------------------------------------------------------------
# load_qwen4_model wiring
# --------------------------------------------------------------------------------------
def test_load_qwen4_model_kv_bits_is_opt_in_and_validated_early(tmp_path: Any) -> None:
    from mlx_qwen4_edge import runtime
    from mlx_qwen4_edge.runtime.qwen4_loader import load_qwen4_model

    params = inspect.signature(load_qwen4_model).parameters
    assert params["kv_bits"].default is None
    assert params["kv_group_size"].default == 64
    # Bad configs fail BEFORE the Metal guard / any 35B load (CT 109 and Mac alike).
    with pytest.raises(ValueError, match="kv_bits"):
        load_qwen4_model(tmp_path, kv_bits=3)
    with pytest.raises(ValueError, match="kv_group_size"):
        load_qwen4_model(tmp_path, kv_bits=4, kv_group_size=16)
    # P3-1: "auto" is accepted by the signature and validated just as early.
    assert "Literal['auto']" in str(params["kv_bits"].annotation)
    with pytest.raises(ValueError, match="kv_group_size"):
        load_qwen4_model(tmp_path, kv_bits="auto", kv_group_size=16)
    with pytest.raises(ValueError, match="kv_bits"):
        load_qwen4_model(tmp_path, kv_bits="fast")  # type: ignore[arg-type]
    for name in (
        "SparseKVStats",
        "SparseQuantizedAttention",
        "gather_dequantize_kv_1d",
        "gather_dequantize_kv_prefill_block",
        "get_sparse_kv_stats",
        "make_qwen4_kv_cache",
        "patch_sparse_quant_kv",
        "make_adaptive_kv_cache",
        "select_adaptive_kv_bits",
    ):
        assert name in runtime.__all__ and hasattr(runtime, name)
