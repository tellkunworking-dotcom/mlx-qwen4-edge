"""Fused mixed-bit Metal ``gather_qmv`` for Decode (P2-1 / Plan 002, Gate 1 Guards 1-2).

``TieredBucketSwitchLinear`` runs one ``gather_qmm`` PER bucket on all ``k`` slots and masks
(2x weight reads + ~10 extra graph nodes per projection). During Decode (``T == 1``,
``sorted_indices=False``) a single ``mx.fast.metal_kernel`` dispatch replaces that:

* grid ``(32 * ceil(d_out / (R * S_TG)), S_TG * k, B)``, threadgroup ``(32, S_TG, 1)``;
  one threadgroup = one ``(batch, expert slot)`` x ``R * S_TG`` output rows, so the bucket
  branch on ``bid = bucket_id[e]`` is uniform per threadgroup (no warp divergence).
* each SIMD lane owns 8 consecutive inputs of one 64-wide group (4 groups per SIMD pass) and
  accumulates ``scale * sum(x_i q_i) + bias * sum(x_i)`` (affine dequant folded into the dot
  product), reduced with ``simd_sum``.

The MSL sources are the Mac M5 Pro-verified contract (MLX 0.32.5, E3b ``45.52 -> 56.28
tok/s``) and are pinned by SHA-256 prefix: CT 109 has no Metal compiler, so they must NEVER
be edited here. Kernels are compiled lazily on first Metal use (never at import time).

Everything below is shape / dtype / device metadata only: no ``.item()``, no ``bool()`` /
``int()`` on arrays, no NumPy and no ``mx.eval``, so ``mx.compile`` keeps working.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import mlx.core as mx

if TYPE_CHECKING:
    from mlx_qwen4_edge.runtime.tiered_moe import TieredBucketSwitchLinear

DEFAULT_ROWS_PER_SIMD = 1
DEFAULT_SIMDS_PER_TG = 4
SIMD_WIDTH = 32
FUSED_GROUP_SIZE = 64
FUSED_34B_SHA256_PREFIX = "7515e7048e8b47b5"
FUSED_234B_SHA256_PREFIX = "5f76d82e0634fa99"
FUSED_ACTIVE_BITS = ((3, 4), (2, 3, 4))
FUSED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# fmt: off
FUSED_34B_SOURCE = r"""
    const uint lane   = thread_position_in_threadgroup.x; // 0..31
    const uint simd_i = thread_position_in_threadgroup.y; // 0..S_TG-1
    const uint tg_x   = threadgroup_position_in_grid.x;
    const uint e_slot = threadgroup_position_in_grid.y;
    const uint b_idx  = threadgroup_position_in_grid.z;

    const uint row_base = (tg_x * S_TG + simd_i) * R;
    if (row_base >= D_OUT) return;

    const uint K = indices_shape[1];
    const uint g_expert = indices[b_idx * K + e_slot];
    const uint bid = bucket_id[g_expert];
    const uint lid = local_idx[g_expert];

    const uint x_slot = (X_K == 1) ? 0u : e_slot;
    const size_t x_base = (size_t)(b_idx * X_K + x_slot) * D_IN;

    constexpr uint N_GROUPS = D_IN / 64;
    const uint g_local = lane >> 3; // 0..3
    const uint c_local = lane & 7u; // 0..7

    float acc[R];
    for (uint ri = 0; ri < R; ++ri) acc[ri] = 0.0f;

    if (bid == 0u) {
        // 3-bit affine: 6 uint32 per 64-elem group (3 uint32 per 32 elems, LSB-first)
        constexpr uint ROW_U32 = (D_IN * 3) / 32;
        const size_t w_exp = (size_t)lid * D_OUT * ROW_U32;
        const size_t sb_exp = (size_t)lid * D_OUT * N_GROUPS;
        const uint bit_pos = c_local * 24u;
        const uint w_off   = bit_pos >> 5;
        const uint b_s     = bit_pos & 31u;
        const uint need_hi = (b_s > 8u) ? 1u : 0u;
        const uint hi_mask = need_hi ? 0xFFFFFFFFu : 0u;
        const uint hi_sh   = (32u - b_s) & 31u;

        for (uint g0 = 0; g0 < N_GROUPS; g0 += 4u) {
            const uint g = g0 + g_local;
            if ((N_GROUPS % 4 == 0) || (g < N_GROUPS)) {
                const size_t xo = x_base + (g << 6) + (c_local << 3);
                float xv0 = float(x[xo]);
                float xv1 = float(x[xo + 1]);
                float xv2 = float(x[xo + 2]);
                float xv3 = float(x[xo + 3]);
                float xv4 = float(x[xo + 4]);
                float xv5 = float(x[xo + 5]);
                float xv6 = float(x[xo + 6]);
                float xv7 = float(x[xo + 7]);
                float sum_x = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                const uint u0 = g * 6u + w_off;
                for (uint ri = 0; ri < R; ++ri) {
                    const uint row = row_base + ri;
                    if (row < D_OUT) {
                        const size_t wo = w_exp + (size_t)row * ROW_U32 + u0;
                        uint packed = (w3[wo] >> b_s) | ((w3[wo + need_hi] & hi_mask) << hi_sh);
                        float dot_q =
                            xv0 * float(packed & 7u) +
                            xv1 * float((packed >> 3) & 7u) +
                            xv2 * float((packed >> 6) & 7u) +
                            xv3 * float((packed >> 9) & 7u) +
                            xv4 * float((packed >> 12) & 7u) +
                            xv5 * float((packed >> 15) & 7u) +
                            xv6 * float((packed >> 18) & 7u) +
                            xv7 * float((packed >> 21) & 7u);
                        const size_t sbo = sb_exp + (size_t)row * N_GROUPS + g;
                        acc[ri] += float(s3[sbo]) * dot_q + float(b3[sbo]) * sum_x;
                    }
                }
            }
        }
    } else {
        // 4-bit affine: 8 uint32 per 64-elem group, 1 uint32 per 8 elems (LSB-first)
        constexpr uint ROW_U32 = D_IN / 8;
        const size_t w_exp = (size_t)lid * D_OUT * ROW_U32;
        const size_t sb_exp = (size_t)lid * D_OUT * N_GROUPS;

        for (uint g0 = 0; g0 < N_GROUPS; g0 += 4u) {
            const uint g = g0 + g_local;
            if ((N_GROUPS % 4 == 0) || (g < N_GROUPS)) {
                const size_t xo = x_base + (g << 6) + (c_local << 3);
                float xv0 = float(x[xo]);
                float xv1 = float(x[xo + 1]);
                float xv2 = float(x[xo + 2]);
                float xv3 = float(x[xo + 3]);
                float xv4 = float(x[xo + 4]);
                float xv5 = float(x[xo + 5]);
                float xv6 = float(x[xo + 6]);
                float xv7 = float(x[xo + 7]);
                float sum_x = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                const uint u32_off = (g << 3) + c_local;
                for (uint ri = 0; ri < R; ++ri) {
                    const uint row = row_base + ri;
                    if (row < D_OUT) {
                        uint packed = w4[w_exp + (size_t)row * ROW_U32 + u32_off];
                        float dot_q =
                            xv0 * float(packed & 15u) +
                            xv1 * float((packed >> 4) & 15u) +
                            xv2 * float((packed >> 8) & 15u) +
                            xv3 * float((packed >> 12) & 15u) +
                            xv4 * float((packed >> 16) & 15u) +
                            xv5 * float((packed >> 20) & 15u) +
                            xv6 * float((packed >> 24) & 15u) +
                            xv7 * float((packed >> 28) & 15u);
                        const size_t sbo = sb_exp + (size_t)row * N_GROUPS + g;
                        acc[ri] += float(s4[sbo]) * dot_q + float(b4[sbo]) * sum_x;
                    }
                }
            }
        }
    }

    const size_t out_base = (size_t)(b_idx * K + e_slot) * D_OUT;
    for (uint ri = 0; ri < R; ++ri) {
        float total = simd_sum(acc[ri]);
        const uint row = row_base + ri;
        if (lane == 0u && row < D_OUT) {
            out[out_base + row] = T(total);
        }
    }
"""

FUSED_234B_SOURCE = r"""
    const uint lane   = thread_position_in_threadgroup.x; // 0..31
    const uint simd_i = thread_position_in_threadgroup.y; // 0..S_TG-1
    const uint tg_x   = threadgroup_position_in_grid.x;
    const uint e_slot = threadgroup_position_in_grid.y;
    const uint b_idx  = threadgroup_position_in_grid.z;

    const uint row_base = (tg_x * S_TG + simd_i) * R;
    if (row_base >= D_OUT) return;

    const uint K = indices_shape[1];
    const uint g_expert = indices[b_idx * K + e_slot];
    const uint bid = bucket_id[g_expert];
    const uint lid = local_idx[g_expert];

    const uint x_slot = (X_K == 1) ? 0u : e_slot;
    const size_t x_base = (size_t)(b_idx * X_K + x_slot) * D_IN;

    constexpr uint N_GROUPS = D_IN / 64;
    const uint g_local = lane >> 3; // 0..3
    const uint c_local = lane & 7u; // 0..7

    float acc[R];
    for (uint ri = 0; ri < R; ++ri) acc[ri] = 0.0f;

    if (bid == 0u) {
        // 2-bit affine: 4 uint32 per 64-elem group, 16 bits per 8 elems (LSB-first)
        constexpr uint ROW_U32 = D_IN / 16;
        const size_t w_exp = (size_t)lid * D_OUT * ROW_U32;
        const size_t sb_exp = (size_t)lid * D_OUT * N_GROUPS;
        const uint u_half = c_local >> 1;
        const uint u_shift = (c_local & 1u) << 4;

        for (uint g0 = 0; g0 < N_GROUPS; g0 += 4u) {
            const uint g = g0 + g_local;
            if ((N_GROUPS % 4 == 0) || (g < N_GROUPS)) {
                const size_t xo = x_base + (g << 6) + (c_local << 3);
                float xv0 = float(x[xo]);
                float xv1 = float(x[xo + 1]);
                float xv2 = float(x[xo + 2]);
                float xv3 = float(x[xo + 3]);
                float xv4 = float(x[xo + 4]);
                float xv5 = float(x[xo + 5]);
                float xv6 = float(x[xo + 6]);
                float xv7 = float(x[xo + 7]);
                float sum_x = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                const uint u_off = (g << 2) + u_half;
                for (uint ri = 0; ri < R; ++ri) {
                    const uint row = row_base + ri;
                    if (row < D_OUT) {
                        uint packed = w2[w_exp + (size_t)row * ROW_U32 + u_off] >> u_shift;
                        float dot_q =
                            xv0 * float(packed & 3u) +
                            xv1 * float((packed >> 2) & 3u) +
                            xv2 * float((packed >> 4) & 3u) +
                            xv3 * float((packed >> 6) & 3u) +
                            xv4 * float((packed >> 8) & 3u) +
                            xv5 * float((packed >> 10) & 3u) +
                            xv6 * float((packed >> 12) & 3u) +
                            xv7 * float((packed >> 14) & 3u);
                        const size_t sbo = sb_exp + (size_t)row * N_GROUPS + g;
                        acc[ri] += float(s2[sbo]) * dot_q + float(b2[sbo]) * sum_x;
                    }
                }
            }
        }
    } else if (bid == 1u) {
        // 3-bit affine: 6 uint32 per 64-elem group
        constexpr uint ROW_U32 = (D_IN * 3) / 32;
        const size_t w_exp = (size_t)lid * D_OUT * ROW_U32;
        const size_t sb_exp = (size_t)lid * D_OUT * N_GROUPS;
        const uint bit_pos = c_local * 24u;
        const uint w_off   = bit_pos >> 5;
        const uint b_s     = bit_pos & 31u;
        const uint need_hi = (b_s > 8u) ? 1u : 0u;
        const uint hi_mask = need_hi ? 0xFFFFFFFFu : 0u;
        const uint hi_sh   = (32u - b_s) & 31u;

        for (uint g0 = 0; g0 < N_GROUPS; g0 += 4u) {
            const uint g = g0 + g_local;
            if ((N_GROUPS % 4 == 0) || (g < N_GROUPS)) {
                const size_t xo = x_base + (g << 6) + (c_local << 3);
                float xv0 = float(x[xo]);
                float xv1 = float(x[xo + 1]);
                float xv2 = float(x[xo + 2]);
                float xv3 = float(x[xo + 3]);
                float xv4 = float(x[xo + 4]);
                float xv5 = float(x[xo + 5]);
                float xv6 = float(x[xo + 6]);
                float xv7 = float(x[xo + 7]);
                float sum_x = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                const uint u0 = g * 6u + w_off;
                for (uint ri = 0; ri < R; ++ri) {
                    const uint row = row_base + ri;
                    if (row < D_OUT) {
                        const size_t wo = w_exp + (size_t)row * ROW_U32 + u0;
                        uint packed = (w3[wo] >> b_s) | ((w3[wo + need_hi] & hi_mask) << hi_sh);
                        float dot_q =
                            xv0 * float(packed & 7u) +
                            xv1 * float((packed >> 3) & 7u) +
                            xv2 * float((packed >> 6) & 7u) +
                            xv3 * float((packed >> 9) & 7u) +
                            xv4 * float((packed >> 12) & 7u) +
                            xv5 * float((packed >> 15) & 7u) +
                            xv6 * float((packed >> 18) & 7u) +
                            xv7 * float((packed >> 21) & 7u);
                        const size_t sbo = sb_exp + (size_t)row * N_GROUPS + g;
                        acc[ri] += float(s3[sbo]) * dot_q + float(b3[sbo]) * sum_x;
                    }
                }
            }
        }
    } else {
        // 4-bit affine: 8 uint32 per 64-elem group
        constexpr uint ROW_U32 = D_IN / 8;
        const size_t w_exp = (size_t)lid * D_OUT * ROW_U32;
        const size_t sb_exp = (size_t)lid * D_OUT * N_GROUPS;

        for (uint g0 = 0; g0 < N_GROUPS; g0 += 4u) {
            const uint g = g0 + g_local;
            if ((N_GROUPS % 4 == 0) || (g < N_GROUPS)) {
                const size_t xo = x_base + (g << 6) + (c_local << 3);
                float xv0 = float(x[xo]);
                float xv1 = float(x[xo + 1]);
                float xv2 = float(x[xo + 2]);
                float xv3 = float(x[xo + 3]);
                float xv4 = float(x[xo + 4]);
                float xv5 = float(x[xo + 5]);
                float xv6 = float(x[xo + 6]);
                float xv7 = float(x[xo + 7]);
                float sum_x = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);

                const uint u32_off = (g << 3) + c_local;
                for (uint ri = 0; ri < R; ++ri) {
                    const uint row = row_base + ri;
                    if (row < D_OUT) {
                        uint packed = w4[w_exp + (size_t)row * ROW_U32 + u32_off];
                        float dot_q =
                            xv0 * float(packed & 15u) +
                            xv1 * float((packed >> 4) & 15u) +
                            xv2 * float((packed >> 8) & 15u) +
                            xv3 * float((packed >> 12) & 15u) +
                            xv4 * float((packed >> 16) & 15u) +
                            xv5 * float((packed >> 20) & 15u) +
                            xv6 * float((packed >> 24) & 15u) +
                            xv7 * float((packed >> 28) & 15u);
                        const size_t sbo = sb_exp + (size_t)row * N_GROUPS + g;
                        acc[ri] += float(s4[sbo]) * dot_q + float(b4[sbo]) * sum_x;
                    }
                }
            }
        }
    }

    const size_t out_base = (size_t)(b_idx * K + e_slot) * D_OUT;
    for (uint ri = 0; ri < R; ++ri) {
        float total = simd_sum(acc[ri]);
        const uint row = row_base + ri;
        if (lane == 0u && row < D_OUT) {
            out[out_base + row] = T(total);
        }
    }
"""
# fmt: on

_HEAD_INPUTS = ["x", "indices", "bucket_id", "local_idx"]


def _bucket_inputs(bits: tuple[int, ...]) -> list[str]:
    return [*_HEAD_INPUTS, *(f"{t}{b}" for b in bits for t in ("w", "s", "b"))]


@cache
def _get_kernel_34b() -> Any:
    """``{3,4}``-bit kernel; compiled lazily on first Metal Decode call (never at import)."""
    return mx.fast.metal_kernel(
        name="fused_tiered_gather_qmv_34b",
        input_names=_bucket_inputs((3, 4)),
        output_names=["out"],
        source=FUSED_34B_SOURCE,
    )


@cache
def _get_kernel_234b() -> Any:
    """``{2,3,4}``-bit kernel; compiled lazily on first Metal Decode call (never at import)."""
    return mx.fast.metal_kernel(
        name="fused_tiered_gather_qmv_234b",
        input_names=_bucket_inputs((2, 3, 4)),
        output_names=["out"],
        source=FUSED_234B_SOURCE,
    )


def _decode_dims(x: mx.array, indices: mx.array) -> tuple[int, int, int] | None:
    """``(B, X_K, K)`` for a Decode call shape, else ``None`` (static shapes only).

    * 4D: ``x (B, X_K, 1, D_IN)``, ``indices (B, K)`` (direct / unit-test calls)
    * 5D: ``x (B, 1, X_K, 1, D_IN)``, ``indices (B, 1, K)`` (``RotatedSwitchGLU``, ``S == 1``)
    """
    if x.ndim == 4 and indices.ndim == 2:
        b, x_k, one = x.shape[0], x.shape[1], x.shape[2]
        batch, k = indices.shape
    elif x.ndim == 5 and indices.ndim == 3:
        if x.shape[1] != 1 or indices.shape[1] != 1:  # S > 1 -> Prefill-like, fall back
            return None
        b, x_k, one = x.shape[0], x.shape[2], x.shape[3]
        batch, k = indices.shape[0], indices.shape[2]
    else:
        return None
    if one != 1 or b != batch or b < 1 or k < 1 or x_k not in (1, k):
        return None
    return b, x_k, k


def _metal_gpu_active() -> bool:
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def can_use_fused_metal(
    module: TieredBucketSwitchLinear, x: mx.array, indices: mx.array, sorted_indices: bool
) -> bool:
    """Gate 1 Guard 1: fused kernel ONLY for Metal-GPU Decode on supported buckets.

    Everything else (Prefill / ``sorted_indices=True`` / CPU stream / CT 109 / 1-bucket /
    ``group_size != 64`` / mixed scale dtypes / odd shapes) takes the pure-MLX path.
    Reads static metadata only (shapes, dtypes, device), never array values.
    """
    if sorted_indices or module.active_bits not in FUSED_ACTIVE_BITS:
        return False
    if not _metal_gpu_active():
        return False
    d_in = module.input_dims
    if d_in % FUSED_GROUP_SIZE or x.shape[-1] != d_in or x.dtype not in FUSED_DTYPES:
        return False
    buckets = [module._bucket(b) for b in module.active_bits]
    if any(bk.group_size != FUSED_GROUP_SIZE for bk in buckets):
        return False
    scale_dtypes = {bk.scales.dtype for bk in buckets} | {bk.biases.dtype for bk in buckets}
    if len(scale_dtypes) != 1 or next(iter(scale_dtypes)) not in FUSED_DTYPES:
        return False
    return _decode_dims(x, indices) is not None


def fused_tiered_gather_qmv(
    module: TieredBucketSwitchLinear,
    x: mx.array,
    indices: mx.array,
    *,
    rows_per_simd: int = DEFAULT_ROWS_PER_SIMD,
    simds_per_tg: int = DEFAULT_SIMDS_PER_TG,
) -> mx.array:
    """One Metal dispatch for a Decode projection; same output shape as the MLX path.

    Caller must have checked ``can_use_fused_metal``. Zero host syncs (static shapes only).
    """
    dims = _decode_dims(x, indices)
    if dims is None:
        raise ValueError(f"not a Decode call shape: x {x.shape}, indices {indices.shape}")
    batch, x_k, k = dims
    five_d = x.ndim == 5
    d_in, d_out = module.input_dims, module.output_dims
    x_flat = x.reshape(batch, x_k, 1, d_in)
    idx_flat = indices.reshape(batch, k)
    if idx_flat.dtype != mx.uint32:
        idx_flat = idx_flat.astype(mx.uint32)

    bits = module.active_bits
    kernel = _get_kernel_34b() if bits == (3, 4) else _get_kernel_234b()
    buckets = [module._bucket(b) for b in bits]
    scale_dtype = buckets[0].scales.dtype
    inputs: list[mx.array] = [x_flat, idx_flat, module.bucket_id, module.local_idx]
    for bk in buckets:
        inputs += [bk.weight, bk.scales, bk.biases]

    rows_per_tg = rows_per_simd * simds_per_tg
    n_tg_x = (d_out + rows_per_tg - 1) // rows_per_tg
    (out,) = kernel(
        inputs=inputs,
        template=[
            ("T", x_flat.dtype),
            ("ST", scale_dtype),
            ("D_IN", d_in),
            ("D_OUT", d_out),
            ("X_K", x_k),
            ("R", rows_per_simd),
            ("S_TG", simds_per_tg),
        ],
        grid=(SIMD_WIDTH * n_tg_x, simds_per_tg * k, batch),
        threadgroup=(SIMD_WIDTH, simds_per_tg, 1),
        output_shapes=[(batch, k, 1, d_out)],
        output_dtypes=[x_flat.dtype],
    )
    if five_d:
        out = out.reshape(batch, 1, k, 1, d_out)
    return out
