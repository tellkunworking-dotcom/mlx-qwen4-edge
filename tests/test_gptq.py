"""P0-2 GPTQ core: rotation identity, upper Cholesky, MLX packing, RTN superiority, guardrails."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlx_qwen4_edge.quant import gptq as gptq_mod
from mlx_qwen4_edge.quant.gptq import (
    GPTQConfig,
    HessianContext,
    factorize_hessian,
    fwht_last_axis,
    gptq_core,
    gptq_quantize,
    pack_affine_uint32,
    relative_error,
    rotate_covariance,
    rotate_covariance_wht,
    rtn_codes,
    static_group_params,
    unpack_affine_uint32,
    upper_cholesky_inverse,
)
from mlx_qwen4_edge.rotation import hadamard_matrix

PROPERTY = settings(max_examples=15, deadline=None)
NO_GUARD = GPTQConfig(error_threshold=1e9)  # isolate the core from the actorder retry


def _hadamard(d: int) -> np.ndarray:
    with mx.stream(mx.cpu):  # IEEE FP32 reference (mx.hadamard_transform)
        return np.array(hadamard_matrix(d), dtype=np.float64)


def _x_lowrank_outliers(n: int, d: int, seed: int, rank: int = 16) -> np.ndarray:
    """Realistic LLM-like activations: low-rank + small isotropic noise + x10 outlier channels."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, rank)) @ r.normal(size=(rank, d)) + 0.1 * r.normal(size=(n, d))
    x[:, r.choice(d, 4, replace=False)] *= 10.0
    return x


def _ctx(x: np.ndarray, config: GPTQConfig = NO_GUARD) -> HessianContext:
    return HessianContext(2.0 * x.T @ x / len(x), len(x), config)


# --- 1. covariance rotation ---------------------------------------------------------------
@pytest.mark.parametrize("d", [2, 8, 64, 512])
def test_fwht_and_wht_covariance_match_explicit_hadamard(d: int) -> None:
    rng = np.random.default_rng(d)
    h = _hadamard(d)
    a = rng.normal(size=(3, d))
    np.testing.assert_allclose(fwht_last_axis(a), a @ h, atol=1e-6)  # FP32 H reference
    c0 = rng.normal(size=(d, d))
    c0 = c0 @ c0.T / d
    c_rot = rotate_covariance_wht(c0)
    np.testing.assert_array_equal(c_rot, c_rot.T)
    np.testing.assert_allclose(c_rot, h @ c0 @ h, atol=1e-5 * np.abs(c0).max())
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    np.testing.assert_allclose(rotate_covariance(c0, q), q.T @ c0 @ q, atol=1e-10)


@PROPERTY
@given(seed=st.integers(0, 2**31 - 1), log_d=st.integers(3, 7))
def test_rotated_forward_error_equals_unrotated(seed: int, log_d: int) -> None:
    """(W~ - Wq~) (H C0 H) (W~ - Wq~)^T == (W - Wq) C0 (W - Wq)^T for W~ = W H (§3-1)."""
    d = 1 << log_d
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(4 * d, d)) * rng.uniform(0.1, 5, d)
    c0 = x.T @ x / len(x)
    w = rng.normal(size=(16, d))
    wq = w + 0.05 * rng.normal(size=w.shape)
    w_rot, wq_rot = fwht_last_axis(w), fwht_last_axis(wq)
    c_rot = rotate_covariance_wht(c0)
    lhs = (w_rot - wq_rot) @ c_rot @ (w_rot - wq_rot).T
    rhs = (w - wq) @ c0 @ (w - wq).T
    np.testing.assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-9 * np.abs(rhs).max())
    np.testing.assert_allclose(  # the rotated output itself is invariant: x~ W~^T = x W^T
        fwht_last_axis(x) @ w_rot.T, x @ w.T, atol=1e-9 * np.abs(x @ w.T).max()
    )
    assert relative_error(w_rot, wq_rot, 2 * c_rot) == pytest.approx(
        relative_error(w, wq, 2 * c0), rel=1e-9
    )


# --- 2. upper Cholesky of H^-1 ------------------------------------------------------------
@PROPERTY
@given(seed=st.integers(0, 2**31 - 1), d=st.integers(1, 96))
def test_upper_cholesky_inverse_identity(seed: int, d: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d))
    h = a @ a.T / d + 0.5 * np.eye(d)
    u = upper_cholesky_inverse(h)
    assert np.allclose(u, np.triu(u)) and np.array_equal(u, np.triu(u))
    assert np.max(np.abs(u.T @ u - np.linalg.inv(h))) < 1e-10
    assert np.all(np.diag(u) > 0)


def test_upper_cholesky_rejects_indefinite() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        upper_cholesky_inverse(np.diag([1.0, -1.0, 2.0]))


# --- 3. MLX-exact packing -----------------------------------------------------------------
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_pack_affine_uint32_matches_mx_dequantize(bits: int, group_size: int) -> None:
    rng = np.random.default_rng(bits * 1000 + group_size)
    d_out, d_in = 6, 256
    n_groups = d_in // group_size
    q = rng.integers(0, 1 << bits, size=(d_out, d_in)).astype(np.uint8)
    packed = pack_affine_uint32(q, bits)
    assert packed.dtype == np.uint32 and packed.shape == (d_out, d_in * bits // 32)
    np.testing.assert_array_equal(unpack_affine_uint32(packed, bits, d_in), q)

    def dq(s: np.ndarray, b: np.ndarray) -> np.ndarray:
        with mx.stream(mx.cpu):
            out = mx.dequantize(
                mx.array(packed), mx.array(s), mx.array(b),
                group_size=group_size, bits=bits, mode="affine",
            )  # fmt: skip
            return np.array(out, dtype=np.float64)

    def ref(s: np.ndarray, b: np.ndarray) -> np.ndarray:
        return q * np.repeat(s, group_size, 1).astype(np.float64) + np.repeat(b, group_size, 1)

    # Dyadic FP32 scales/biases: every product and sum is exact -> bit-for-bit equality.
    s = (2.0 ** rng.integers(-8, -2, (d_out, n_groups))).astype(np.float32)
    b = (rng.integers(-64, 64, (d_out, n_groups)) / 256).astype(np.float32)
    np.testing.assert_array_equal(dq(s, b), ref(s, b))
    # Arbitrary FP32 scales: only FP32 rounding of q*s+b remains.
    s = rng.uniform(1e-3, 0.1, (d_out, n_groups)).astype(np.float32)
    b = rng.normal(size=(d_out, n_groups)).astype(np.float32)
    assert np.abs(dq(s, b) - ref(s, b)).max() < 1e-5 * max(1.0, np.abs(ref(s, b)).max())

    # Byte-identical to mx.quantize's own packing of the same codes.
    with mx.stream(mx.cpu):
        w = mx.array(rng.normal(size=(d_out, d_in)).astype(np.float32))
        wq, _, _ = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
        wq_np = np.array(wq)
    np.testing.assert_array_equal(
        pack_affine_uint32(unpack_affine_uint32(wq_np, bits, d_in), bits), wq_np
    )


# --- 4. GPTQ vs RTN -----------------------------------------------------------------------
@PROPERTY
@given(seed=st.integers(0, 2**31 - 1), scale_dtype=st.sampled_from(["float32", "bfloat16"]))
def test_gptq_3bit_beats_rtn_on_correlated_activations(seed: int, scale_dtype: str) -> None:
    x = _x_lowrank_outliers(2048, 256, seed)
    w = np.random.default_rng(seed + 1).normal(size=(64, 256)) / 16
    res = gptq_quantize(w, _ctx(x), bits=3, group_size=64, scale_dtype=scale_dtype)  # type: ignore[arg-type]
    rtn = rtn_codes(w, bits=3, group_size=64, scale_dtype=scale_dtype)  # type: ignore[arg-type]
    mse_gptq = np.mean((x @ (w - res.codes.dequantize()).T) ** 2)
    mse_rtn = np.mean((x @ (w - rtn.dequantize()).T) ** 2)
    assert res.stats.status == "gptq"
    assert mse_gptq < 0.5 * mse_rtn, f"GPTQ {mse_gptq:.3e} vs RTN {mse_rtn:.3e}"
    # The analytic §3-3 error equals the empirical output-error ratio.
    want = np.sum((x @ (w - res.codes.dequantize()).T) ** 2) / np.sum((x @ w.T) ** 2)
    assert res.stats.final_err == pytest.approx(want, rel=1e-9)
    assert res.stats.rtn_err == pytest.approx(mse_rtn / np.mean((x @ w.T) ** 2), rel=1e-9)
    assert res.stats.error_reduction_pct > 50


def test_gptq_codes_pack_into_mlx_dequantize() -> None:
    x = _x_lowrank_outliers(1024, 128, 0)
    w = np.random.default_rng(1).normal(size=(32, 128)) / 12
    for cfg in (NO_GUARD, NO_GUARD.model_copy(update={"actorder": True})):
        codes = gptq_quantize(w, _ctx(x, cfg), bits=3, group_size=64, scale_dtype="bfloat16").codes
        with mx.stream(mx.cpu):
            out = mx.dequantize(
                mx.array(codes.pack()),
                mx.array(codes.scales).astype(mx.bfloat16),
                mx.array(codes.biases).astype(mx.bfloat16),
                group_size=64, bits=3, mode="affine",
            )  # fmt: skip
            got = np.array(out.astype(mx.float32), dtype=np.float64)
        # MLX dequantizes in the scales' dtype (BF16): compare at BF16 resolution.
        assert np.abs(got - codes.dequantize()).max() <= 2**-7 * np.abs(codes.dequantize()).max()


# --- 5. static_groups actorder -------------------------------------------------------------
def _disparity_x(n: int = 4096, d: int = 256, seed: int = 3) -> np.ndarray:
    r = np.random.default_rng(seed)
    scale = np.ones(d)
    scale[3 * d // 4 :] = 30.0  # late columns carry most of the activation energy
    return (r.normal(size=(n, 32)) @ r.normal(size=(32, d)) + 0.3 * r.normal(size=(n, d))) * scale


def test_static_groups_actorder_is_mlx_standard_and_beats_plain_order() -> None:
    x = _disparity_x()
    w = np.random.default_rng(4).normal(size=(64, 256)) / 16
    plain = gptq_quantize(w, _ctx(x), bits=3, group_size=64)
    ao_cfg = NO_GUARD.model_copy(update={"actorder": True})
    ordered = gptq_quantize(w, _ctx(x, ao_cfg), bits=3, group_size=64)
    assert ordered.stats.status == "gptq_actorder" and ordered.stats.actorder_used
    assert ordered.stats.final_err < 0.5 * plain.stats.final_err

    # static groups: scales/biases are exactly the contiguous-group params of the ORIGINAL W,
    # codes are in original column order -> plain MLX affine tensor, no g_idx.
    s, b = static_group_params(w, 3, 64, "bfloat16")
    np.testing.assert_array_equal(ordered.codes.scales, s.astype(np.float32))
    np.testing.assert_array_equal(ordered.codes.biases, b.astype(np.float32))
    assert ordered.codes.q.shape == w.shape and ordered.codes.scales.shape == (64, 4)
    with mx.stream(mx.cpu):
        out = mx.dequantize(
            mx.array(ordered.codes.pack()), mx.array(ordered.codes.scales),
            mx.array(ordered.codes.biases), group_size=64, bits=3, mode="affine",
        )  # fmt: skip
        np.testing.assert_allclose(np.array(out), ordered.codes.dequantize(), atol=1e-5)

    factor = factorize_hessian(_ctx(x).h0, len(x), NO_GUARD, actorder=True)
    assert factor.perm is not None and np.array_equal(
        factor.perm, np.argsort(-np.diag(_ctx(x).h0), kind="stable")
    )
    with pytest.raises(ValueError, match="static_groups"):
        gptq_core(w, factor, bits=3, group_size=64, scale_dtype="float32", static=None)


# --- 6. cold-expert defense + guardrail -----------------------------------------------------
def test_cold_expert_falls_back_to_rtn() -> None:
    x = _x_lowrank_outliers(100, 64, 0)
    w = np.random.default_rng(0).normal(size=(16, 64))
    res = gptq_quantize(w, _ctx(x, GPTQConfig()), bits=3, group_size=64)
    rtn = rtn_codes(w, bits=3, group_size=64, scale_dtype="bfloat16")
    assert res.stats.status == "fallback_rtn_cold" and res.stats.n_tokens == 100
    np.testing.assert_array_equal(res.codes.q, rtn.q)
    np.testing.assert_array_equal(res.codes.scales, rtn.scales)
    assert not res.stats.bit_promotion_recommended  # statistics too thin to judge


@pytest.mark.parametrize(("n", "damp"), [(256, 0.05), (1023, 0.05), (1024, 0.01), (5000, 0.01)])
def test_adaptive_damping(n: int, damp: float) -> None:
    h0 = np.diag(np.linspace(1.0, 3.0, 8))
    f = factorize_hessian(h0, n, GPTQConfig(), actorder=False)
    assert f.status == "ok" and f.damp == damp
    assert f.lam == pytest.approx(damp * np.trace(h0) / 8) and f.retries == 0


def test_rank_deficient_and_singular_hessians_are_stabilized() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4)) @ rng.normal(size=(4, 64))  # rank 4 of 64
    x[:, :8] = 0.0  # dead input channels: zero rows/cols in H_0
    w = rng.normal(size=(16, 64))
    res = gptq_quantize(w, _ctx(x, GPTQConfig()), bits=3, group_size=64)
    assert res.stats.status in ("gptq", "gptq_actorder") and res.stats.damp == 0.05
    assert np.all(np.isfinite(res.codes.dequantize()))
    assert res.stats.final_err <= res.stats.rtn_err

    zero = HessianContext(np.zeros((64, 64)), 5000, GPTQConfig())  # all-zero H_0
    out = gptq_quantize(w, zero, bits=3, group_size=64)
    assert out.stats.lam == pytest.approx(0.01 * 1e-8) and np.all(np.isfinite(out.codes.q))


def test_cholesky_retry_then_rtn_fallback() -> None:
    h0 = np.diag([1.0] * 63 + [-0.05])  # indefinite: first lam ~0.0098 fails, x10 passes
    f = factorize_hessian(h0, 5000, GPTQConfig(), actorder=False)
    assert f.status == "ok" and f.retries == 1
    assert f.lam == pytest.approx(10 * 0.01 * np.trace(h0) / 64)

    hopeless = -np.eye(64)  # tr < 0 -> lam floor 1e-10 * 10^3 never fixes it
    w = np.random.default_rng(0).normal(size=(8, 64))
    res = gptq_quantize(w, HessianContext(hopeless, 5000, GPTQConfig()), bits=3, group_size=64)
    assert res.stats.status == "fallback_rtn_cholesky" and res.stats.cholesky_retries == 3
    np.testing.assert_array_equal(
        res.codes.q, rtn_codes(w, bits=3, group_size=64, scale_dtype="bfloat16").q
    )


def test_error_threshold_triggers_actorder_and_bit_promotion() -> None:
    x = _disparity_x()
    w = np.random.default_rng(4).normal(size=(64, 256)) / 16
    strict = gptq_quantize(w, _ctx(x, GPTQConfig(error_threshold=1e-9)), bits=3, group_size=64)
    assert strict.stats.actorder_triggered and strict.stats.bit_promotion_recommended
    assert strict.stats.status == "gptq_actorder"  # actorder wins on this disparity data
    relaxed = gptq_quantize(w, _ctx(x, GPTQConfig(error_threshold=0.5)), bits=3, group_size=64)
    assert not relaxed.stats.actorder_triggered and not relaxed.stats.bit_promotion_recommended
    assert relaxed.stats.status == "gptq"


def test_gptq_worse_than_rtn_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    x = _x_lowrank_outliers(1024, 64, 0)
    w = np.random.default_rng(0).normal(size=(16, 64))
    real = gptq_mod.gptq_core

    def broken(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        codes = real(*args, **kwargs)
        return gptq_mod.AffineCodes(
            np.zeros_like(codes.q), codes.scales, codes.biases, codes.bits, codes.group_size
        )

    monkeypatch.setattr(gptq_mod, "gptq_core", broken)
    res = gptq_quantize(w, _ctx(x, GPTQConfig()), bits=3, group_size=64)
    assert res.stats.status == "fallback_rtn_worse" and res.stats.actorder_triggered
    assert res.stats.gptq_err > res.stats.rtn_err == res.stats.final_err
    np.testing.assert_array_equal(
        res.codes.q, rtn_codes(w, bits=3, group_size=64, scale_dtype="bfloat16").q
    )
