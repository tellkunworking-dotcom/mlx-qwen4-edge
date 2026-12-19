"""Chunk-checkpointed Gated DeltaNet VJP: Metal kernels + pure-MLX fallback (P3-2 / Plan 003).

Forward recurrence (``qwen4_exp`` GDN, scalar decay ``g_t in [0, 1]``)::

    s'_t = g_t s_{t-1},  m_t = <s'_t, k_t>,  delta_t = beta_t (v_t - m_t),
    s_t  = s'_t + delta_t k_t,  y_t = <s_t, q_t>

``mlx-lm``'s ``gated_delta_ops`` keeps every FP32 ``[B, Hv, Dv, Dk]`` state alive for
autograd (``+4.13 GiB`` / layer at ``T = 512``). Here only the chunk-boundary states
``S_{mC}`` (``C = 32``) are stored; the backward pass replays each chunk forward from its
checkpoint and runs the adjoint in reverse. The pure O(1) reverse-time inversion
``s_{t-1} = (s_t - delta_t k_t) / g_t`` is forbidden (Plan 003 Non-Goal): it diverges at
``g_t ~ 0`` (memory reset).

* **Metal path** (Mac, GPU default stream): ``gated_delta_metal_ckpt`` is an
  ``mx.custom_function`` whose forward runs ``gdn_fwd_ckpt_c32`` and whose VJP recomputes the
  checkpoints and runs ``gdn_bwd_ckpt_c32``. The MSL sources are the Mac M5 Pro-verified
  contract (pinned by full SHA-256). CT 109 has no Metal compiler, so they must NEVER be
  edited here. Kernels compile lazily on the first Metal call, never at import.
* **Pure-MLX path** (CT 109 / CPU stream / masked input): ``gated_delta_chunked_mlx`` wraps
  every ``C``-step chunk of the reference recurrence in ``mx.checkpoint``. Same API, same
  gradients, same O(T / C) state memory.

Zero ``mlx_lm`` / ``transformers`` imports at module level (CT 109 runs ``mlx[cpu]`` only).
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Generator
from contextlib import contextmanager
from functools import cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn

CHUNK_SIZE = 32
SUPPORTED_DK = (32, 64, 128)
SIMD_WIDTH = 32

FWD_CKPT_SHA256 = "c5533de25a026bbb6b750a7871cae41cb06ff804c84b1361c783cad4579e6871"
BWD_CKPT_SHA256 = "2b759b743a5d3e3b56515cd4b657fffe07255c8302c9bd2dd340ca92e5f2789b"

# fmt: off
FWD_CKPT_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

FWD_CKPT_SOURCE = """
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    int T = T_arr[0];
    int M = (T + C - 1) / C;

    auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
    auto y_ = y + b_idx * T * Hv * Dv + hv_idx * Dv;
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = static_cast<float>(i_state[s_idx]);
    }

    for (int t = 0; t < T; ++t) {
        if ((t % C) == 0) {
            int m = t / C;
            auto ck = ckpts + (((b_idx * M + m) * Hv + hv_idx) * Dv + dv_idx) * Dk;
            for (int i = 0; i < n_per_t; ++i) {
                ck[n_per_t * dk_idx + i] = state[i];
            }
        }
        float g_t = static_cast<float>(g_[hv_idx]);
        float beta_t = static_cast<float>(beta_[hv_idx]);
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_t;
            kv_mem += state[i] * static_cast<float>(k_[s_idx]);
        }
        kv_mem = simd_sum(kv_mem);

        float delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * beta_t;

        float out = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            out += state[i] * static_cast<float>(q_[s_idx]);
        }
        out = simd_sum(out);
        if (thread_index_in_simdgroup == 0) {
            y_[dv_idx] = static_cast<InT>(out);
        }

        q_ += Hk * Dk;
        k_ += Hk * Dk;
        v_ += Hv * Dv;
        y_ += Hv * Dv;
        g_ += Hv;
        beta_ += Hv;
    }

    for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        o_state[s_idx] = state[i];
    }
"""

BWD_CKPT_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

BWD_CKPT_SOURCE = """
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    int T = T_arr[0];
    int M = (T + C - 1) / C;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    // Threadgroup SRAM: C * Dk floats (16 KiB for C=32, Dk=128) + 2 * C scalars (256 B)
    threadgroup float s_hist[C * Dk];
    threadgroup float m_hist[C];
    threadgroup float d_hist[C];

    // Adjoint state ds[n_per_t], initialized from dS_out
    auto dS_out_ptr = dS_out + (n * Dv + dv_idx) * Dk;
    float ds[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        ds[i] = static_cast<float>(dS_out_ptr[n_per_t * dk_idx + i]);
    }

    device atomic_float* dq_atom = reinterpret_cast<device atomic_float*>(dq);
    device atomic_float* dk_atom = reinterpret_cast<device atomic_float*>(dk);
    device atomic_float* dg_atom = reinterpret_cast<device atomic_float*>(dg);
    device atomic_float* dbeta_atom = reinterpret_cast<device atomic_float*>(dbeta);

    for (int m = M - 1; m >= 0; --m) {
        int t0 = m * C;
        int L = min(C, T - t0);

        // Load chunk boundary checkpoint S_{m*C}
        auto ck = ckpts + (((b_idx * M + m) * Hv + hv_idx) * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
            state[i] = ck[n_per_t * dk_idx + i];
        }

        // Sub-pass 1: Local forward replay inside chunk (zero division!)
        for (int j = 0; j < L; ++j) {
            int t = t0 + j;
            auto k_ptr = k + (b_idx * T + t) * Hk * Dk + hk_idx * Dk;
            auto v_ptr = v + (b_idx * T + t) * Hv * Dv + hv_idx * Dv;
            float g_t = static_cast<float>(g[(b_idx * T + t) * Hv + hv_idx]);
            float beta_t = static_cast<float>(beta[(b_idx * T + t) * Hv + hv_idx]);

            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * dk_idx + i;
                s_hist[j * Dk + s_idx] = state[i];  // save s_{t-1}
                state[i] = state[i] * g_t;
                kv_mem += state[i] * static_cast<float>(k_ptr[s_idx]);
            }
            kv_mem = simd_sum(kv_mem);
            float delta = (static_cast<float>(v_ptr[dv_idx]) - kv_mem) * beta_t;
            if (thread_index_in_simdgroup == 0) {
                m_hist[j] = kv_mem;
                d_hist[j] = delta;
            }
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * dk_idx + i;
                state[i] = state[i] + static_cast<float>(k_ptr[s_idx]) * delta;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-pass 2: Reverse adjoint pass inside chunk
        for (int j = L - 1; j >= 0; --j) {
            int t = t0 + j;
            int qk_base = (b_idx * T + t) * Hk * Dk + hk_idx * Dk;
            int v_base = (b_idx * T + t) * Hv * Dv + hv_idx * Dv;
            int gb_idx = (b_idx * T + t) * Hv + hv_idx;

            auto q_ptr = q + qk_base;
            auto k_ptr = k + qk_base;
            float v_t = static_cast<float>(v[v_base + dv_idx]);
            float g_t = static_cast<float>(g[gb_idx]);
            float beta_t = static_cast<float>(beta[gb_idx]);
            float dy_t = static_cast<float>(dy[v_base + dv_idx]);
            float m_t = m_hist[j];
            float delta_t = d_hist[j];

            // Recompute s_prev, s_prime, s_t with ZERO division
            float s_prev[n_per_t];
            float s_prime[n_per_t];
            float k_vec[n_per_t];
            float d_delta_part = 0.0f;

            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * dk_idx + i;
                float spv = s_hist[j * Dk + s_idx];
                float spr = g_t * spv;
                float kv = static_cast<float>(k_ptr[s_idx]);
                float qv = static_cast<float>(q_ptr[s_idx]);
                float st = spr + delta_t * kv;

                s_prev[i] = spv;
                s_prime[i] = spr;
                k_vec[i] = kv;

                // (1) y_t = <s_t, q_t>
                atomic_fetch_add_explicit(&dq_atom[qk_base + s_idx], dy_t * st, memory_order_relaxed);
                ds[i] += dy_t * qv;

                // (2) s_t = s_prime + delta_t * k_t
                d_delta_part += ds[i] * kv;
            }
            float d_delta = simd_sum(d_delta_part);

            // (3) delta_t = beta_t * (v_t - m_t)
            float dm_t = -beta_t * d_delta;
            if (thread_index_in_simdgroup == 0) {
                dv[v_base + dv_idx] = beta_t * d_delta;
                atomic_fetch_add_explicit(&dbeta_atom[gb_idx], (v_t - m_t) * d_delta, memory_order_relaxed);
            }

            // (4) m_t = <s_prime, k_t> and (5) s_prime = g_t * s_prev
            float dg_part = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
                int s_idx = n_per_t * dk_idx + i;
                float dk_val = delta_t * ds[i] + dm_t * s_prime[i];
                atomic_fetch_add_explicit(&dk_atom[qk_base + s_idx], dk_val, memory_order_relaxed);
                float ds_prime = ds[i] + dm_t * k_vec[i];
                dg_part += ds_prime * s_prev[i];
                ds[i] = g_t * ds_prime;
            }
            float dg_val = simd_sum(dg_part);
            if (thread_index_in_simdgroup == 0) {
                atomic_fetch_add_explicit(&dg_atom[gb_idx], dg_val, memory_order_relaxed);
            }
        }
    }

    auto dS_in_ptr = dS_in + (n * Dv + dv_idx) * Dk;
    for (int i = 0; i < n_per_t; ++i) {
        dS_in_ptr[n_per_t * dk_idx + i] = ds[i];
    }
"""  # noqa: E501
# fmt: on

_FWD_INPUTS = ["q", "k", "v", "g", "beta", "state_in", "T_arr"]
_FWD_OUTPUTS = ["y", "state_out", "ckpts"]
_BWD_INPUTS = ["q", "k", "v", "g", "beta", "ckpts", "dy", "dS_out", "T_arr"]
_BWD_OUTPUTS = ["dq", "dk", "dv", "dg", "dbeta", "dS_in"]


def verify_msl_contract() -> None:
    """Raise ``RuntimeError`` if an embedded MSL source drifted from its verified SHA-256."""
    for name, src, want in (
        ("FWD_CKPT_SOURCE", FWD_CKPT_SOURCE, FWD_CKPT_SHA256),
        ("BWD_CKPT_SOURCE", BWD_CKPT_SOURCE, BWD_CKPT_SHA256),
    ):
        got = hashlib.sha256(src.encode()).hexdigest()
        if got != want:
            raise RuntimeError(f"{name} SHA-256 mismatch: {got} != verified {want}")


# --------------------------------------------------------------------------------------
# Pure-MLX reference (exact mirror of mlx_lm gated_delta_ops; zero mlx_lm import)
# --------------------------------------------------------------------------------------
def _step_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """One recurrence step. ``q, k: [B, H, Dk]``, ``v: [B, H, Dv]``, ``state: [B, H, Dv, Dk]``."""
    old_state = state
    decay = g[..., None, None] if g.ndim == 2 else g[..., None, :]  # scalar / per-Dk gate
    state = state * decay
    kv_mem = (state * k[..., None, :]).sum(axis=-1)
    delta = (v - kv_mem) * beta[..., None]
    state = state + k[..., None, :] * delta[..., None]
    y = (state * q[..., None, :]).sum(axis=-1)
    if mask is not None:
        state = mx.where(mx.expand_dims(mask, axis=(1, 2, 3)), state, old_state)
    return y, state


def _expand_heads(q: mx.array, k: mx.array, hv: int) -> tuple[mx.array, mx.array]:
    if (rep := hv // q.shape[-2]) > 1:
        q, k = mx.repeat(q, rep, -2), mx.repeat(k, rep, -2)
    return q, k


def _scan_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Unrolled recurrence on head-expanded ``q, k`` (``[B, T, Hv, Dk]``)."""
    ys = []
    for t in range(q.shape[1]):
        y, state = _step_ref(
            q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], state,
            None if mask is None else mask[:, t],
        )  # fmt: skip
        ys.append(y)
    return mx.stack(ys, axis=1), state


def gated_delta_ops_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Reference GDN scan (``mlx_lm`` ``gated_delta_ops`` semantics).

    ``q, k: [B, T, Hk, Dk]``, ``v: [B, T, Hv, Dv]``, ``g: [B, T, Hv]`` (or ``[B, T, Hv, Dk]``),
    ``beta: [B, T, Hv]``, ``state: [B, Hv, Dv, Dk]`` (default zeros in ``q.dtype``),
    ``mask: [B, T]`` (``False`` keeps the previous state). Returns ``(y [B,T,Hv,Dv], state)``.
    """
    b, _, _, dk = q.shape
    hv, dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((b, hv, dv, dk), dtype=q.dtype)
    q, k = _expand_heads(q, k, hv)
    return _scan_ref(q, k, v, g, beta, state, mask)


def gated_delta_chunked_mlx(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: mx.array | None = None,
    *,
    chunk_size: int = CHUNK_SIZE,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX chunk-checkpointed scan: identical values / grads to ``gated_delta_ops_ref``.

    Each ``chunk_size``-step chunk runs under ``mx.checkpoint``, so autograd keeps only the
    chunk-boundary states and replays one chunk at a time in the backward pass. The boolean
    ``mask`` is closed over per chunk (never a differentiated argument).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    b, t_len, _, dk = q.shape
    hv, dv = v.shape[-2:]
    state = mx.zeros((b, hv, dv, dk), dtype=q.dtype) if state_in is None else state_in
    q, k = _expand_heads(q, k, hv)

    ys = []
    for s0 in range(0, t_len, chunk_size):
        s1 = min(s0 + chunk_size, t_len)
        m_c = None if mask is None else mask[:, s0:s1]

        def _chunk(
            q_c: mx.array,
            k_c: mx.array,
            v_c: mx.array,
            g_c: mx.array,
            b_c: mx.array,
            s: mx.array,
            _m: mx.array | None = m_c,
        ) -> tuple[mx.array, mx.array]:
            return _scan_ref(q_c, k_c, v_c, g_c, b_c, s, _m)

        y_c, state = mx.checkpoint(_chunk)(
            q[:, s0:s1], k[:, s0:s1], v[:, s0:s1], g[:, s0:s1], beta[:, s0:s1], state
        )
        ys.append(y_c)
    return mx.concatenate(ys, axis=1), state


# --------------------------------------------------------------------------------------
# Metal path (lazy compile; never touched on CT 109)
# --------------------------------------------------------------------------------------
def can_use_metal_gdn_vjp(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    *,
    mask: mx.array | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> bool:
    """Static-metadata gate for the verified ``C = 32`` Metal kernels (no array values read)."""
    del beta  # shape is implied by g; kept for a uniform call signature
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and mask is None
        and chunk_size == CHUNK_SIZE
        and g.ndim == 3
        and q.shape[-1] in SUPPORTED_DK
        and q.shape[-1] == k.shape[-1]
        and v.shape[2] % q.shape[2] == 0
    )


@cache
def _fwd_kernel() -> Any:
    """``gdn_fwd_ckpt_c32``: compiled on first Metal use only (never at import)."""
    verify_msl_contract()
    return mx.fast.metal_kernel(
        name="gdn_fwd_ckpt_c32",
        input_names=_FWD_INPUTS,
        output_names=_FWD_OUTPUTS,
        source=FWD_CKPT_SOURCE,
        header=FWD_CKPT_HEADER,
    )


@cache
def _bwd_kernel() -> Any:
    """``gdn_bwd_ckpt_c32``: compiled on first Metal use only (never at import)."""
    verify_msl_contract()
    return mx.fast.metal_kernel(
        name="gdn_bwd_ckpt_c32",
        input_names=_BWD_INPUTS,
        output_names=_BWD_OUTPUTS,
        source=BWD_CKPT_SOURCE,
        header=BWD_CKPT_HEADER,
    )


def _run_fwd_metal(
    q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array, state_in: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """``(y [B,T,Hv,Dv] q.dtype, state_out [B,Hv,Dv,Dk] f32, ckpts [B,M,Hv,Dv,Dk] f32)``."""
    b, t_len, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    m = (t_len + CHUNK_SIZE - 1) // CHUNK_SIZE
    y, state_out, ckpts = _fwd_kernel()(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(g),
            mx.contiguous(beta),
            mx.contiguous(state_in.astype(mx.float32)),
            mx.array([t_len], dtype=mx.int32),
        ],
        template=[
            ("InT", q.dtype),
            ("Hk", hk),
            ("Hv", hv),
            ("Dk", dk),
            ("Dv", dv),
            ("C", CHUNK_SIZE),
        ],
        grid=(SIMD_WIDTH, dv, b * hv),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[(b, t_len, hv, dv), (b, hv, dv, dk), (b, m, hv, dv, dk)],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    return y, state_out, ckpts


def _run_bwd_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    ckpts: mx.array,
    dy: mx.array,
    ds_out: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Grads ``(dq, dk, dv, dg, dbeta, dS_in)`` cast back to the primal dtypes."""
    b, t_len, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    dq, dk_, dv_, dg, dbeta, ds_in = _bwd_kernel()(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(g),
            mx.contiguous(beta),
            mx.contiguous(ckpts),
            mx.contiguous(dy),
            mx.contiguous(ds_out.astype(mx.float32)),
            mx.array([t_len], dtype=mx.int32),
        ],
        template=[("Hk", hk), ("Hv", hv), ("Dk", dk), ("Dv", dv), ("C", CHUNK_SIZE)],
        grid=(SIMD_WIDTH, dv, b * hv),
        threadgroup=(SIMD_WIDTH, 1, 1),
        output_shapes=[
            (b, t_len, hk, dk),
            (b, t_len, hk, dk),
            (b, t_len, hv, dv),
            (b, t_len, hv),
            (b, t_len, hv),
            (b, hv, dv, dk),
        ],
        output_dtypes=[mx.float32] * 6,
        init_value=0.0,
    )
    return (
        dq.astype(q.dtype),
        dk_.astype(k.dtype),
        dv_.astype(v.dtype),
        dg.astype(g.dtype),
        dbeta.astype(beta.dtype),
        ds_in.astype(mx.float32),
    )


@mx.custom_function
def gated_delta_metal_ckpt(
    q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array, state_in: mx.array
) -> tuple[mx.array, mx.array]:
    """Metal forward; the ``C = 32`` checkpoints are dropped and recomputed in the VJP."""
    y, state_out, _ = _run_fwd_metal(q, k, v, g, beta, state_in)
    return y, state_out


@gated_delta_metal_ckpt.vjp
def _gated_delta_metal_ckpt_vjp(
    primals: tuple[mx.array, ...], cotangents: Any, outputs: Any
) -> tuple[mx.array, ...]:
    del outputs
    q, k, v, g, beta, state_in = primals
    dy, ds_out = cotangents
    _, _, ckpts = _run_fwd_metal(q, k, v, g, beta, state_in)
    return _run_bwd_metal(q, k, v, g, beta, ckpts, dy, ds_out)


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def gated_delta_vjp(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: mx.array | None = None,
    *,
    chunk_size: int = CHUNK_SIZE,
    mask: mx.array | None = None,
    force_mlx: bool = False,
) -> tuple[mx.array, mx.array]:
    """Differentiable GDN scan with O(T / C) saved state. Returns ``(y, state_out)``.

    Metal kernels when ``can_use_metal_gdn_vjp`` holds (``state_out`` is then FP32),
    otherwise the pure-MLX chunked fallback (``force_mlx=True`` forces it).
    """
    if not force_mlx and can_use_metal_gdn_vjp(q, k, v, g, beta, mask=mask, chunk_size=chunk_size):
        b, _, _, dk = q.shape
        hv, dv = v.shape[-2:]
        s0 = (
            mx.zeros((b, hv, dv, dk), dtype=mx.float32)
            if state_in is None
            else state_in.astype(mx.float32)
        )
        out: Any = gated_delta_metal_ckpt(q, k, v, g, beta, s0)  # custom_function -> object
        return out[0], out[1]
    return gated_delta_chunked_mlx(q, k, v, g, beta, state_in, chunk_size=chunk_size, mask=mask)


def compute_g_ref(A_log: mx.array, a: mx.array, dt_bias: mx.array) -> mx.array:  # noqa: N803
    """GDN decay ``g = exp(-exp(A_log) * softplus(a + dt_bias))`` in FP32 (``qwen4_exp``)."""
    return mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))


def gated_delta_update_vjp(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,  # noqa: N803
    dt_bias: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    *,
    use_kernel: bool = True,
    lower_bound: float | None = None,
    allow_neg_eigval: bool = False,
    force_mlx: bool = False,
) -> tuple[mx.array, mx.array]:
    """Drop-in for ``qwen4_exp.layers.gated_delta_update`` routed through ``gated_delta_vjp``.

    ``use_kernel`` is accepted for signature compatibility only: ``GatedDeltaNet`` passes
    ``use_kernel=not self.training``, and the chunk-checkpoint forward is bit-exact with the
    stock ``gated_delta_kernel`` (Mac E3b verified), so both modes take the same path.
    ``allow_neg_eigval`` doubles ``beta`` (range ``(0, 2)``). ``lower_bound`` is not part of
    the verified ``qwen4_exp`` contract and is rejected instead of guessed.
    """
    del use_kernel
    if lower_bound is not None:
        raise NotImplementedError("lower_bound gating is outside the verified qwen4_exp contract")
    beta = mx.sigmoid(b)
    if allow_neg_eigval:
        beta = beta * 2.0
    g = compute_g_ref(A_log, a, dt_bias)
    return gated_delta_vjp(q, k, v, g, beta, state, mask=mask, force_mlx=force_mlx)


QWEN4_LAYERS_MODULE = "mlx_lm.models.qwen4_exp.layers"
_PATCH_ATTR = "gated_delta_update"


@contextmanager
def patch_qwen4_gdn_vjp(*, force_mlx: bool = False) -> Generator[Any]:
    """Temporarily route ``qwen4_exp`` ``GatedDeltaNet`` through ``gated_delta_update_vjp``.

    ``mlx_lm`` is imported lazily here (Mac only). The original function is restored in
    ``finally`` even if the training step raises. Yields the patched module.
    """
    layers = importlib.import_module(QWEN4_LAYERS_MODULE)
    original = getattr(layers, _PATCH_ATTR)

    def _patched(*args: Any, **kwargs: Any) -> tuple[mx.array, mx.array]:
        kwargs.setdefault("force_mlx", force_mlx)
        return gated_delta_update_vjp(*args, **kwargs)

    setattr(layers, _PATCH_ATTR, _patched)  # noqa: B010 (dynamic module, attr unknown to pyright)
    try:
        yield layers
    finally:
        setattr(layers, _PATCH_ATTR, original)  # noqa: B010
