"""wired_memory_limit fallback/restore, standard SDPA delegate and block validation."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen4_edge.quant import quantize_affine
from mlx_qwen4_edge.runtime import RotatedMoEBlock, RotatedSwitchLinear, sdpa, wired_memory_limit
from mlx_qwen4_edge.runtime import memory as memory_mod


def test_wired_limit_is_noop_without_metal() -> None:
    if mx.metal.is_available():
        pytest.skip("Metal present: covered by the mocked test")
    with wired_memory_limit(1 << 30) as applied:
        assert applied is None


def test_wired_limit_sets_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    state = {"limit": 7}

    def fake_set(limit: int) -> int:
        calls.append(limit)
        prev, state["limit"] = state["limit"], limit
        return prev

    monkeypatch.setattr(memory_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(
        memory_mod.mx, "device_info", lambda: {"max_recommended_working_set_size": 1000}
    )
    monkeypatch.setattr(memory_mod.mx, "set_wired_limit", fake_set)

    with wired_memory_limit(fraction=0.5) as applied:
        assert applied == 500 and state["limit"] == 500
    assert calls == [500, 7] and state["limit"] == 7  # restored

    with pytest.raises(RuntimeError), wired_memory_limit(800):
        raise RuntimeError("benchmark crashed")
    assert state["limit"] == 7  # restored even on error

    with pytest.raises(ValueError, match="sysctl"), wired_memory_limit(2000):
        pass


def test_sdpa_matches_naive_attention() -> None:
    k = mx.random.split(mx.random.key(3), 3)
    q, kk, v = (mx.random.normal((1, 2, 5, 16), key=ki) for ki in k)
    scale = 16**-0.5
    out = sdpa(q, kk, v, scale=scale, mask="causal")
    scores = (q @ kk.swapaxes(-1, -2)) * scale
    scores = scores + mx.triu(mx.full((5, 5), -np.inf), k=1)
    ref = mx.softmax(scores, axis=-1) @ v
    assert np.abs(np.array(out) - np.array(ref)).max() < 1e-5


def test_router_runs_in_fp32_for_bf16_inputs() -> None:
    """BF16 x + BF16 router weight must route exactly like an FP32/FP64 reference.

    Regression for Gate 2.5 MINOR 2: a BF16 ``x @ W_r^T`` rounds logits to ~3 significant
    digits before softmax, perturbing Top-K weights by ~1e-2 and flipping near-tied experts.
    """
    n_exp, d, k = 16, 64, 4
    kx, kw = mx.random.split(mx.random.key(7), 2)
    x = (mx.random.normal((3, 7, d), key=kx) * 4.0).astype(mx.bfloat16)
    router = (mx.random.normal((n_exp, d), key=kw) / 4.0).astype(mx.bfloat16)
    qt = quantize_affine(mx.zeros((n_exp, 32, d)), bits=3, group_size=32)
    lin = RotatedSwitchLinear(qt.weight, qt.scales, qt.biases, bits=3, group_size=32)
    block = RotatedMoEBlock(router, lin, lin, lin, top_k=k)

    inds, scores = block.route(x)
    assert scores.dtype == mx.float32

    # Reference on the exact BF16 values, upcast to float64 (what FP32 routing approximates).
    xn = np.array(x.astype(mx.float32), dtype=np.float64)
    wn = np.array(router.astype(mx.float32), dtype=np.float64)
    logits = xn @ wn.T
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    ref_inds = np.argsort(-probs, axis=-1)[..., :k]
    ref_scores = np.take_along_axis(probs, ref_inds, axis=-1)
    ref_scores /= ref_scores.sum(-1, keepdims=True)

    got_inds = np.array(inds)
    order = np.argsort(got_inds, axis=-1)
    np.testing.assert_array_equal(
        np.take_along_axis(got_inds, order, -1), np.sort(ref_inds, axis=-1)
    )
    got = np.take_along_axis(np.array(scores, dtype=np.float64), order, -1)
    want = np.take_along_axis(ref_scores, np.argsort(ref_inds, axis=-1), -1)
    assert np.abs(got - want).max() < 1e-5


def test_block_rejects_per_projection_input_rotation() -> None:
    qt = quantize_affine(mx.zeros((4, 32, 64)), bits=3, group_size=32)
    lin = RotatedSwitchLinear(qt.weight, qt.scales, qt.biases, bits=3, group_size=32)
    rot = RotatedSwitchLinear(
        qt.weight, qt.scales, qt.biases, bits=3, group_size=32, rotate_input=True
    )
    assert lin.num_experts == 4 and lin.input_dims == 64
    with pytest.raises(ValueError, match="once"):
        RotatedMoEBlock(mx.zeros((4, 64)), rot, lin, lin, top_k=2)
    with pytest.raises(ValueError, match="top_k"):
        RotatedMoEBlock(mx.zeros((4, 64)), lin, lin, lin, top_k=5)
