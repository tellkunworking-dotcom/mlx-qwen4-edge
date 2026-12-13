"""Block Cholesky GPTQ with error-bound guardrail (math-foundations §3, Plan 001 P0-2).

Pure NumPy FP64 on CT 109 + MLX-exact ``uint32`` affine packing.

* **Covariance rotation (§3-1):** Hessians arrive UNROTATED (``calibration.hessian_io``). For
  ``W~ = W R`` and ``X~ = X R`` the rotated covariance is ``C~ = R^T C_0 R``
  (``rotate_covariance``; WHT: ``rotate_covariance_wht`` in O(d^2 log d)), and
  ``H_0 = 2 C~``, ``H = H_0 + lambda I`` with ``lambda = damp * max(tr(H_0) / d_in, 1e-8)``.
* **Upper Cholesky of H^-1 (§3-2):** ``upper_cholesky_inverse`` returns upper-triangular ``U``
  with ``U^T U = H^-1`` from ONE Cholesky of the axis-reversed ``H`` (no transpose ambiguity).
* **Lazy-batch OBQ (§3-2):** columns in blocks of ``block_size``; column ``q`` error
  ``delta_q / U_qq`` is pushed onto the remaining columns through row ``q`` of ``U``.
* **Affine groups (§1-1):** ``scale = (max - min) / (2^b - 1)``, ``bias = min``, both rounded
  to ``scale_dtype`` BEFORE the column error is formed, so GPTQ compensates BF16 rounding too.
* **static_groups actorder:** group params are frozen from the original ``W`` per contiguous
  group, columns run in ``argsort(-diag(H))`` order, integer codes are unpermuted -> standard
  MLX packing, no ``g_idx`` (``mx.gather_qmm`` compatible).
* **Guardrail (§3-3):** ``rel_err = tr(dW H_0 dW^T) / tr(W H_0 W^T)``; above ``error_threshold``
  retry with actorder, never return anything worse than RTN, flag ``bit_promotion_recommended``.
* **Cold experts:** ``n < min_tokens`` -> RTN (``fallback_rtn_cold``); ``n < cold_tokens`` ->
  stronger damping; Cholesky failures -> ``lambda *= 10`` up to ``max_cholesky_retries``, then
  RTN (``fallback_rtn_cholesky``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import mlx.core as mx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from mlx_qwen4_edge.config import ScaleDType, is_power_of_two
from mlx_qwen4_edge.quant.affine import SCALE_DTYPES, QuantizedTensor, quantize_affine

Status = Literal[
    "gptq", "gptq_actorder", "fallback_rtn_cold", "fallback_rtn_cholesky", "fallback_rtn_worse"
]
FactorStatus = Literal["ok", "fallback_rtn_cold", "fallback_rtn_cholesky"]


class GPTQConfig(BaseModel):
    """GPTQ knobs (part of the HF resume fingerprint)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_tokens: int = Field(default=256, ge=0)  # below: RTN fallback (cold expert)
    cold_tokens: int = Field(default=1024, ge=0)  # below: damp_cold instead of damp_base
    damp_base: float = Field(default=0.01, gt=0)
    damp_cold: float = Field(default=0.05, gt=0)
    max_cholesky_retries: int = Field(default=3, ge=0)
    block_size: int = Field(default=128, gt=0)
    actorder: bool = False
    error_threshold: float = Field(default=0.02, gt=0)


# --------------------------------------------------------------------------------------
# Covariance rotation
# --------------------------------------------------------------------------------------
def fwht_last_axis(a: np.ndarray) -> np.ndarray:
    """``a @ H_d`` in FP64 (normalized Sylvester Hadamard, same as ``mx.hadamard_transform``)."""
    d = int(a.shape[-1])
    if not is_power_of_two(d):
        raise ValueError(f"FWHT needs a power-of-two last axis, got {d}")
    out = np.array(a, dtype=np.float64, copy=True)
    lead = out.shape
    h = 1
    while h < d:
        v = out.reshape(-1, d // (2 * h), 2, h)
        x = v[:, :, 0, :].copy()
        v[:, :, 0, :] += v[:, :, 1, :]
        v[:, :, 1, :] = x - v[:, :, 1, :]
        h *= 2
    out = out.reshape(lead)
    out *= 1.0 / math.sqrt(d)
    return out


def rotate_covariance_wht(c0: np.ndarray) -> np.ndarray:
    """``C~ = H_d^T C_0 H_d = H_d C_0 H_d`` (rows then columns; symmetric by construction)."""
    t = fwht_last_axis(c0)  # C_0 H
    out = fwht_last_axis(t.T).T  # H (C_0 H)   (H symmetric)
    return 0.5 * (out + out.T)


def rotate_covariance(c0: np.ndarray, r: np.ndarray) -> np.ndarray:
    """General orthogonal ``R`` (P0-3 SpinQuant): ``C~ = R^T C_0 R``."""
    out = r.T @ c0 @ r
    return 0.5 * (out + out.T)


# --------------------------------------------------------------------------------------
# Cholesky
# --------------------------------------------------------------------------------------
def upper_cholesky_inverse(h: np.ndarray) -> np.ndarray:
    """Upper-triangular ``U`` with ``U^T U = H^-1`` (raises ``LinAlgError`` if H is not PD).

    With ``P`` the reversal permutation: ``P H P = L L^T`` -> ``H^-1 = P L^-T L^-1 P`` and
    ``U = P L^-1 P`` (lower ``L^-1`` flipped on both axes is upper) gives ``U^T U = H^-1``.
    """
    l_rev = np.linalg.cholesky(h[::-1, ::-1])
    l_rev_inv = np.linalg.inv(l_rev)
    u = np.ascontiguousarray(l_rev_inv[::-1, ::-1])
    if not np.all(np.isfinite(u)):
        raise np.linalg.LinAlgError("non-finite inverse Cholesky factor")
    return u


@dataclass(frozen=True)
class HessianFactor:
    u: np.ndarray | None  # upper U (in perm order) or None on fallback
    perm: np.ndarray | None
    damp: float
    lam: float
    retries: int
    status: FactorStatus


def factorize_hessian(
    h0: np.ndarray, n_tokens: int, config: GPTQConfig, *, actorder: bool
) -> HessianFactor:
    """Cold check -> adaptive damping -> Cholesky with up to ``max_cholesky_retries`` x10."""
    d = int(h0.shape[0])
    if n_tokens < config.min_tokens:
        return HessianFactor(None, None, 0.0, 0.0, 0, "fallback_rtn_cold")
    damp = config.damp_cold if n_tokens < config.cold_tokens else config.damp_base
    lam = damp * max(float(np.trace(h0)) / d, 1e-8)
    perm = np.argsort(-np.diag(h0), kind="stable") if actorder else None
    hp = h0 if perm is None else h0[np.ix_(perm, perm)]
    eye = np.eye(d)
    for attempt in range(config.max_cholesky_retries + 1):
        try:
            return HessianFactor(
                upper_cholesky_inverse(hp + lam * eye), perm, damp, lam, attempt, "ok"
            )
        except np.linalg.LinAlgError:
            lam *= 10.0
    return HessianFactor(
        None, perm, damp, lam, config.max_cholesky_retries, "fallback_rtn_cholesky"
    )


@dataclass
class HessianContext:
    """One ``H_0`` (rotated, undamped) with lazily cached plain / actorder factors.

    ``gate_proj`` / ``up_proj`` of all experts share ONE context (one Cholesky per layer).
    """

    h0: np.ndarray
    n_tokens: int
    config: GPTQConfig
    _factors: dict[bool, HessianFactor] = field(default_factory=dict, repr=False)

    def factor(self, actorder: bool) -> HessianFactor:
        if actorder not in self._factors:
            self._factors[actorder] = factorize_hessian(
                self.h0, self.n_tokens, self.config, actorder=actorder
            )
        return self._factors[actorder]


# --------------------------------------------------------------------------------------
# MLX-exact affine codes
# --------------------------------------------------------------------------------------
def pack_affine_uint32(q: np.ndarray, bits: int) -> np.ndarray:
    """Integer codes ``[..., d_in]`` -> MLX affine ``uint32 [..., d_in * bits / 32]``.

    MLX packs codes as a little-endian bitstream: code ``j`` occupies bits
    ``[j * bits, (j + 1) * bits)`` (for 2/4/8 bits this is ``(j % (32 / bits)) * bits`` within
    word ``j // (32 / bits)``; 3/5/6 bits straddle words).
    """
    d_in = int(q.shape[-1])
    if (d_in * bits) % 32:
        raise ValueError(f"d_in * bits = {d_in * bits} is not a multiple of 32")
    qi = q.astype(np.uint32)
    if qi.size and int(qi.max()) >= (1 << bits):
        raise ValueError(f"codes exceed {bits}-bit range")
    shifts = np.arange(bits, dtype=np.uint32)
    stream = ((qi[..., None] >> shifts) & 1).astype(np.uint8).reshape(*q.shape[:-1], d_in * bits)
    packed = np.packbits(stream, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u4").astype(np.uint32)


def unpack_affine_uint32(packed: np.ndarray, bits: int, d_in: int) -> np.ndarray:
    """Inverse of ``pack_affine_uint32`` -> ``uint8`` codes ``[..., d_in]``."""
    raw = np.ascontiguousarray(packed.astype("<u4")).view(np.uint8)
    stream = np.unpackbits(raw, axis=-1, bitorder="little")[..., : d_in * bits]
    stream = stream.reshape(*packed.shape[:-1], d_in, bits).astype(np.uint32)
    return (stream << np.arange(bits, dtype=np.uint32)).sum(axis=-1).astype(np.uint8)


@dataclass(frozen=True)
class AffineCodes:
    """``W_hat = q * scales + biases`` per contiguous group (scales/biases in scale_dtype)."""

    q: np.ndarray  # uint8 [d_out, d_in]
    scales: np.ndarray  # float32 [d_out, d_in / group_size] (exactly scale_dtype-representable)
    biases: np.ndarray
    bits: int
    group_size: int

    def dequantize(self) -> np.ndarray:
        s = np.repeat(self.scales.astype(np.float64), self.group_size, axis=-1)
        b = np.repeat(self.biases.astype(np.float64), self.group_size, axis=-1)
        return self.q.astype(np.float64) * s + b

    def pack(self) -> np.ndarray:
        return pack_affine_uint32(self.q, self.bits)


def round_to_scale_dtype(a: np.ndarray, scale_dtype: ScaleDType) -> np.ndarray:
    """Round FP64 values to ``scale_dtype`` (RNE, via MLX) and return them as FP64."""
    cast = mx.array(np.asarray(a, dtype=np.float32)).astype(SCALE_DTYPES[scale_dtype])
    return np.asarray(cast.astype(mx.float32), dtype=np.float64)


def affine_params(
    w_group: np.ndarray, bits: int, scale_dtype: ScaleDType
) -> tuple[np.ndarray, np.ndarray]:
    """Min/max affine params over the LAST axis (``[..., G] -> [...]``), dtype-rounded."""
    w_min, w_max = w_group.min(axis=-1), w_group.max(axis=-1)
    scale = (w_max - w_min) / ((1 << bits) - 1)
    scale = round_to_scale_dtype(np.where(scale == 0, 1.0, scale), scale_dtype)
    scale = np.where(scale == 0, 1.0, scale)  # sub-normal underflow in BF16/FP16
    return scale, round_to_scale_dtype(w_min, scale_dtype)


def static_group_params(
    w: np.ndarray, bits: int, group_size: int, scale_dtype: ScaleDType
) -> tuple[np.ndarray, np.ndarray]:
    d_out, d_in = w.shape
    return affine_params(w.reshape(d_out, d_in // group_size, group_size), bits, scale_dtype)


def rtn_codes(w: np.ndarray, *, bits: int, group_size: int, scale_dtype: ScaleDType) -> AffineCodes:
    """Plain ``quantize_affine`` (``mx.quantize``) as ``AffineCodes`` (the RTN baseline)."""
    qt = quantize_affine(
        mx.array(np.asarray(w, dtype=np.float32)),
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
    )
    return AffineCodes(
        q=unpack_affine_uint32(np.asarray(qt.weight), bits, int(w.shape[-1])),
        scales=np.asarray(qt.scales.astype(mx.float32)),
        biases=np.asarray(qt.biases.astype(mx.float32)),
        bits=bits,
        group_size=group_size,
    )


def relative_error(w: np.ndarray, w_hat: np.ndarray, h0: np.ndarray) -> float:
    """``tr(dW H_0 dW^T) / max(tr(W H_0 W^T), 1e-12)`` without forming ``[d_out, d_out]``."""
    dw = w - w_hat
    num = float(np.sum((dw @ h0) * dw))
    den = float(np.sum((w @ h0) * w))
    return num / max(den, 1e-12)


# --------------------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------------------
def gptq_core(
    w: np.ndarray,
    factor: HessianFactor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: ScaleDType,
    block_size: int = 128,
    static: tuple[np.ndarray, np.ndarray] | None = None,
) -> AffineCodes:
    """Lazy-batch GPTQ over columns in ``factor.perm`` order (identity if ``None``).

    ``static=None`` -> dynamic groups (params from the error-updated weights when a group
    starts; requires identity order). With ``static`` the frozen per-group params are used
    for every column, so any column order packs into the standard MLX layout.
    """
    if factor.u is None:
        raise ValueError(f"no Cholesky factor ({factor.status})")
    d_out, d_in = w.shape
    if d_in % group_size or block_size % group_size:
        raise ValueError("d_in and block_size must be multiples of group_size")
    perm = factor.perm
    if perm is not None and static is None:
        raise ValueError("actorder requires static_groups (no g_idx in mx.gather_qmm)")
    u = factor.u
    maxq = (1 << bits) - 1
    work = np.array(w if perm is None else w[:, perm], dtype=np.float64, copy=True)
    q_perm = np.zeros((d_out, d_in), dtype=np.uint8)
    n_groups = d_in // group_size
    if static is not None:
        scales, biases = (np.array(a, dtype=np.float64) for a in static)
    else:
        scales, biases = np.ones((d_out, n_groups)), np.zeros((d_out, n_groups))
    col_group = (np.arange(d_in) if perm is None else perm) // group_size

    for i1 in range(0, d_in, block_size):
        i2 = min(i1 + block_size, d_in)
        w1 = work[:, i1:i2].copy()
        err1 = np.zeros_like(w1)
        u1 = u[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            g = int(col_group[col])
            if static is None and col % group_size == 0:
                scales[:, g], biases[:, g] = affine_params(
                    w1[:, i : i + group_size], bits, scale_dtype
                )
            s, b = scales[:, g], biases[:, g]
            wc = w1[:, i]
            qc = np.clip(np.rint((wc - b) / s), 0, maxq)
            q_perm[:, col] = qc
            e = (wc - (qc * s + b)) / u1[i, i]
            w1[:, i:] -= np.outer(e, u1[i, i:])
            err1[:, i] = e
        work[:, i2:] -= err1 @ u[i1:i2, i2:]

    q = q_perm if perm is None else q_perm[:, np.argsort(perm)]
    return AffineCodes(q, scales.astype(np.float32), biases.astype(np.float32), bits, group_size)


@dataclass(frozen=True)
class GPTQStats:
    status: Status
    n_tokens: int
    rtn_err: float
    gptq_err: float  # best GPTQ candidate (nan if GPTQ never ran)
    final_err: float
    actorder_used: bool
    actorder_triggered: bool  # guardrail retry with actorder happened
    damp: float
    lam: float
    cholesky_retries: int
    bit_promotion_recommended: bool

    @property
    def error_reduction_pct(self) -> float:
        return 100.0 * (1.0 - self.final_err / self.rtn_err) if self.rtn_err > 0 else 0.0


@dataclass(frozen=True)
class GPTQResult:
    codes: AffineCodes
    stats: GPTQStats


def gptq_quantize(
    w: np.ndarray,
    ctx: HessianContext,
    *,
    bits: int,
    group_size: int,
    scale_dtype: ScaleDType = "bfloat16",
    rtn: AffineCodes | None = None,
) -> GPTQResult:
    """Guarded GPTQ of one ``[d_out, d_in]`` matrix against ``ctx`` (§3-3 error bound)."""
    cfg = ctx.config
    w = np.asarray(w, dtype=np.float64)
    rtn = rtn or rtn_codes(w, bits=bits, group_size=group_size, scale_dtype=scale_dtype)
    rtn_err = relative_error(w, rtn.dequantize(), ctx.h0)
    first = ctx.factor(cfg.actorder)

    def stats(
        status: Status, gptq_err: float, final: float, f: HessianFactor, **kw: bool
    ) -> GPTQStats:
        return GPTQStats(
            status=status,
            n_tokens=ctx.n_tokens,
            rtn_err=rtn_err,
            gptq_err=gptq_err,
            final_err=final,
            actorder_used=kw.get("actorder_used", False),
            actorder_triggered=kw.get("actorder_triggered", False),
            damp=f.damp,
            lam=f.lam,
            cholesky_retries=f.retries,
            bit_promotion_recommended=status != "fallback_rtn_cold" and final > cfg.error_threshold,
        )

    if first.status != "ok":
        return GPTQResult(rtn, stats(first.status, math.nan, rtn_err, first))

    def run(f: HessianFactor, actorder: bool) -> tuple[float, AffineCodes]:
        static = static_group_params(w, bits, group_size, scale_dtype) if actorder else None
        codes = gptq_core(
            w,
            f,
            bits=bits,
            group_size=group_size,
            scale_dtype=scale_dtype,
            block_size=cfg.block_size,
            static=static,
        )
        return relative_error(w, codes.dequantize(), ctx.h0), codes

    candidates = [(*run(first, cfg.actorder), cfg.actorder, first)]
    triggered = False
    if candidates[0][0] > cfg.error_threshold and not cfg.actorder:
        retry = ctx.factor(True)
        if retry.status == "ok":
            triggered = True
            candidates.append((*run(retry, True), True, retry))
    best_err, best_codes, best_actorder, best_factor = min(candidates, key=lambda c: c[0])
    if best_err > rtn_err:
        worse = stats(
            "fallback_rtn_worse", best_err, rtn_err, best_factor, actorder_triggered=triggered
        )
        return GPTQResult(rtn, worse)
    status: Status = "gptq_actorder" if best_actorder else "gptq"
    return GPTQResult(
        best_codes,
        stats(
            status,
            best_err,
            best_err,
            best_factor,
            actorder_used=best_actorder,
            actorder_triggered=triggered,
        ),
    )


def gptq_expert_codes(
    w: mx.array,
    context_for: Callable[[int], HessianContext],
    *,
    bits: int | Sequence[int],
    group_size: int,
    scale_dtype: ScaleDType = "bfloat16",
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[GPTQStats]]:
    """Expert-by-expert GPTQ of stacked ``[E, d_out, d_in]`` -> packed per-expert codes.

    ``bits`` is one width for all experts or one per expert (P0-4 mixed-bit); the Cholesky
    factor depends only on ``H``, so a shared context serves every bit width. Only one
    expert's FP64 working copy exists at a time; outputs are packed immediately.
    """
    n = int(w.shape[0])
    per_expert = [bits] * n if isinstance(bits, int) else [int(b) for b in bits]
    if len(per_expert) != n:
        raise ValueError(f"{len(per_expert)} bit widths for {n} experts")
    codes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    all_stats: list[GPTQStats] = []
    for e in range(n):
        we = np.asarray(w[e].astype(mx.float32), dtype=np.float64)
        res = gptq_quantize(
            we, context_for(e), bits=per_expert[e], group_size=group_size, scale_dtype=scale_dtype
        )
        codes.append((res.codes.pack(), res.codes.scales, res.codes.biases))
        all_stats.append(res.stats)
        del we, res
    return codes, all_stats


def quantize_experts_gptq(
    w: mx.array,
    context_for: Callable[[int], HessianContext],
    *,
    bits: int,
    group_size: int,
    scale_dtype: ScaleDType = "bfloat16",
) -> tuple[QuantizedTensor, list[GPTQStats]]:
    """Uniform-bit ``gptq_expert_codes`` stacked into one MLX ``QuantizedTensor``."""
    codes, all_stats = gptq_expert_codes(
        w, context_for, bits=bits, group_size=group_size, scale_dtype=scale_dtype
    )
    sd = SCALE_DTYPES[scale_dtype]
    qt = QuantizedTensor(
        mx.array(np.stack([c[0] for c in codes])),
        mx.array(np.stack([c[1] for c in codes])).astype(sd),
        mx.array(np.stack([c[2] for c in codes])).astype(sd),
        bits,
        group_size,
    )
    del codes
    mx.eval(qt.weight, qt.scales, qt.biases)
    return qt, all_stats
