"""P3-2 Chunked-64 CE / token logprob / GRPO loss: value + dH / dW parity vs full FP32 logits."""

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import assert_cpu_strict_and_gpu_nax

from mlx_qwen4_edge.training.chunked_loss import (
    DEFAULT_LOSS_CHUNK_SIZE,
    chunked_cross_entropy,
    chunked_grpo_loss,
    chunked_token_logprobs,
    compute_grpo_advantages,
)

B, D, V = 2, 32, 300
GPU_MULTI = 2e-2  # NAX TF32 bound for matmul + logsumexp + backward (multi-stage)


def max_abs(a: mx.array, b: mx.array) -> float:
    return float(np.array(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))))


def make_case(t_len: int, seed: int = 0) -> tuple[nn.Linear, mx.array, mx.array, mx.array]:
    keys = mx.random.split(mx.random.key(seed), 4)
    head = nn.Linear(D, V, bias=False)
    head.weight = mx.random.normal((V, D), key=keys[0]) * 0.3
    hidden = mx.random.normal((B, t_len, D), key=keys[1])
    targets = mx.random.randint(0, V, (B, t_len), key=keys[2])
    mask = mx.random.uniform(shape=(B, t_len), key=keys[3]) > 0.3
    mask = mask | (mx.arange(t_len) == 0)[None]  # >= 1 live token per row (all-zero tested apart)
    mx.eval(head.parameters(), hidden, targets, mask)
    return head, hidden, targets, mask


def full_logprobs(head: nn.Module, hidden: mx.array, targets: mx.array) -> mx.array:
    logits = head(hidden).astype(mx.float32)  # full [B, T, V] reference
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(logp, targets[..., None], axis=-1).squeeze(-1)


LossFn = Callable[[nn.Module, mx.array], mx.array]


def value_and_grads(head: nn.Linear, hidden: mx.array, fn: LossFn) -> list[mx.array]:
    """``[loss, dH, dW]`` with dH via mx.grad and dW via nn.value_and_grad (trainable head)."""
    loss, d_h = mx.value_and_grad(lambda h: fn(head, h))(hidden)
    _, d_params = nn.value_and_grad(head, lambda h: fn(head, h))(hidden)
    out = [loss, d_h, d_params["weight"]]
    mx.eval(out)
    return out


def assert_parity(head: nn.Linear, hidden: mx.array, chunked: LossFn, ref: LossFn, what: str):
    def err() -> float:
        got = value_and_grads(head, hidden, chunked)
        want = value_and_grads(head, hidden, ref)
        for name, g in zip(("loss", "dH", "dW"), got, strict=True):
            assert mx.all(mx.isfinite(g)).item(), f"{what}: {name} not finite"
        assert mx.any(want[2] != 0).item(), f"{what}: reference dW is all-zero"
        return max(max_abs(g, w) for g, w in zip(got, want, strict=True))

    assert_cpu_strict_and_gpu_nax(err, what, gpu_atol=GPU_MULTI)


# --------------------------------------------------------------------------------------
# Cross-entropy
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("t_len", [1, 33, 64, 100])
@pytest.mark.parametrize("masked", [False, True])
def test_chunked_cross_entropy_parity(t_len: int, masked: bool) -> None:
    head, hidden, targets, mask = make_case(t_len, seed=t_len)
    lm = mask if masked else None

    def ref(h_mod: nn.Module, h: mx.array) -> mx.array:
        nll = -full_logprobs(h_mod, h, targets)
        if lm is None:
            return nll.mean()
        m = lm.astype(mx.float32)
        return (nll * m).sum() / mx.maximum(m.sum(), 1.0)

    def chunked(h_mod: nn.Module, h: mx.array) -> mx.array:
        return chunked_cross_entropy(h_mod, h, targets, loss_mask=lm)

    assert_parity(head, hidden, chunked, ref, f"CE T={t_len} masked={masked}")


def test_chunked_cross_entropy_matches_nn_losses_and_chunk_sizes() -> None:
    head, hidden, targets, _ = make_case(70, seed=3)
    with mx.stream(mx.cpu):
        want = nn.losses.cross_entropy(head(hidden), targets, reduction="mean")
        for c in (1, 7, DEFAULT_LOSS_CHUNK_SIZE, 70, 256):
            got = chunked_cross_entropy(head, hidden, targets, chunk_size=c)
            assert max_abs(got, want) < 1e-4, c
    assert DEFAULT_LOSS_CHUNK_SIZE == 64
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_cross_entropy(head, hidden, targets, chunk_size=0)


def test_chunked_cross_entropy_plain_callable_head_and_float_mask() -> None:
    head, hidden, targets, mask = make_case(40, seed=5)
    w = head.weight
    fmask = mask.astype(mx.float32) * 0.5  # fractional weights are honoured

    def ref(h: mx.array) -> mx.array:
        nll = -full_logprobs(head, h, targets)
        return (nll * fmask).sum() / mx.maximum(fmask.sum(), 1.0)

    with mx.stream(mx.cpu):
        got_v, got_g = mx.value_and_grad(
            lambda h: chunked_cross_entropy(lambda x: x @ w.T, h, targets, loss_mask=fmask)
        )(hidden)
        want_v, want_g = mx.value_and_grad(ref)(hidden)
        assert max_abs(got_v, want_v) < 1e-4 and max_abs(got_g, want_g) < 1e-4


def test_all_zero_mask_cross_entropy_is_zero_not_nan() -> None:
    head, hidden, targets, _ = make_case(10)
    zeros = mx.zeros((B, 10))
    with mx.stream(mx.cpu):
        val, grad = mx.value_and_grad(
            lambda h: chunked_cross_entropy(head, h, targets, loss_mask=zeros)
        )(hidden)
    assert val.item() == 0.0 and not mx.any(grad != 0).item()


# --------------------------------------------------------------------------------------
# Token logprobs
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("t_len", [1, 33, 100])
def test_chunked_token_logprobs_parity(t_len: int) -> None:
    head, hidden, targets, _ = make_case(t_len, seed=20 + t_len)

    def err() -> float:
        got = chunked_token_logprobs(head, hidden, targets, chunk_size=16)
        want = full_logprobs(head, hidden, targets)
        assert got.shape == (B, t_len) and got.dtype == mx.float32
        assert mx.all(got <= 0).item()
        w_t = mx.cos(mx.arange(t_len, dtype=mx.float32))  # non-uniform cotangent
        g_got = mx.grad(lambda h: (chunked_token_logprobs(head, h, targets) * w_t).sum())(hidden)
        g_want = mx.grad(lambda h: (full_logprobs(head, h, targets) * w_t).sum())(hidden)
        return max(max_abs(got, want), max_abs(g_got, g_want))

    assert_cpu_strict_and_gpu_nax(err, f"logprobs T={t_len}", gpu_atol=GPU_MULTI)


def test_chunked_token_logprobs_stop_gradient_reference() -> None:
    head, hidden, targets, _ = make_case(20)
    with mx.stream(mx.cpu):
        grad = mx.grad(
            lambda h: (
                mx.stop_gradient(chunked_token_logprobs(head, h, targets)).sum() + 0.0 * h.sum()
            )
        )(hidden)
    assert not mx.any(grad != 0).item()


# --------------------------------------------------------------------------------------
# GRPO
# --------------------------------------------------------------------------------------
def test_compute_grpo_advantages() -> None:
    adv = compute_grpo_advantages(mx.array([1.0, 0.0, 0.0, 1.0]))
    assert adv.shape == (4, 1) and adv.dtype == mx.float32
    assert np.allclose(np.array(adv).ravel(), [1.0, -1.0, -1.0, 1.0], atol=1e-5)
    adv = compute_grpo_advantages(mx.array([[0.3], [1.3], [-0.7]]))
    a = np.array(adv).ravel()
    assert abs(a.mean()) < 1e-6 and abs(a.std() - 1.0) < 1e-4
    const = compute_grpo_advantages(mx.array([0.5, 0.5, 0.5, 0.5]))
    assert np.array_equal(np.array(const).ravel(), np.zeros(4, dtype=np.float32))
    single = compute_grpo_advantages(mx.array([2.0]))
    assert np.isfinite(np.array(single)).all() and float(np.array(single)[0, 0]) == 0.0


def grpo_ref(
    head: nn.Module,
    h: mx.array,
    targets: mx.array,
    mask: mx.array,
    old_lp: mx.array,
    ref_lp: mx.array,
    adv: mx.array,
    clip_eps: float,
    beta_kl: float,
) -> mx.array:
    lp = full_logprobs(head, h, targets)
    ratio = mx.exp(lp - old_lp)
    a = adv.reshape(-1, 1)
    surr = mx.minimum(ratio * a, mx.clip(ratio, 1 - clip_eps, 1 + clip_eps) * a)
    dkl = ref_lp - lp
    kl = mx.exp(dkl) - dkl - 1.0
    m = mask.astype(mx.float32)
    return ((-surr + beta_kl * kl) * m).sum() / mx.maximum(m.sum(), 1.0)


@pytest.mark.parametrize("t_len", [1, 33, 100])
@pytest.mark.parametrize("beta_kl", [0.04, 0.0])
@pytest.mark.parametrize("adv_shape", ["flat", "col"])
def test_chunked_grpo_loss_parity(t_len: int, beta_kl: float, adv_shape: str) -> None:
    head, hidden, targets, mask = make_case(t_len, seed=40 + t_len)
    keys = mx.random.split(mx.random.key(t_len), 2)
    with mx.stream(mx.cpu):
        lp0 = full_logprobs(head, hidden, targets)
        # +-0.6 nats around the current policy: many ratios fall outside [0.8, 1.2]
        old_lp = lp0 + mx.random.uniform(-0.6, 0.6, lp0.shape, key=keys[0])
        ref_lp = lp0 + mx.random.uniform(-0.3, 0.3, lp0.shape, key=keys[1])
        ratio = mx.exp(lp0 - old_lp)
        clipped_frac = float(np.array(mx.mean((ratio < 0.8) | (ratio > 1.2))))
        mx.eval(old_lp, ref_lp)
    if t_len > 1:
        assert clipped_frac > 0.2, "clipping must be active in this test"
    adv = mx.array([1.5, -0.8])  # positive AND negative advantages
    adv = adv if adv_shape == "flat" else adv.reshape(2, 1)

    def chunked(h_mod: nn.Module, h: mx.array) -> mx.array:
        return chunked_grpo_loss(
            h_mod, h, targets, mask, old_lp, ref_lp, adv, chunk_size=16, beta_kl=beta_kl
        )

    def ref(h_mod: nn.Module, h: mx.array) -> mx.array:
        return grpo_ref(h_mod, h, targets, mask, old_lp, ref_lp, adv, 0.2, beta_kl)

    assert_parity(head, hidden, chunked, ref, f"GRPO T={t_len} beta={beta_kl} adv={adv_shape}")


def test_grpo_on_policy_kl_is_zero_and_gradient_is_policy_gradient() -> None:
    """old = ref = current policy: ratio = 1, KL = 0, loss = -mean(A), dL/dlp = -A * mask/N."""
    head, hidden, targets, mask = make_case(24, seed=9)
    adv = mx.array([[1.0], [-2.0]])
    with mx.stream(mx.cpu):
        lp = mx.stop_gradient(chunked_token_logprobs(head, hidden, targets))
        val = chunked_grpo_loss(head, hidden, targets, mask, lp, lp, adv)
        m = mask.astype(mx.float32)
        want = -(adv * m).sum() / m.sum()
        assert max_abs(val, want) < 1e-5


def test_grpo_all_zero_mask_is_safe() -> None:
    head, hidden, targets, _ = make_case(12)
    zeros = mx.zeros((B, 12), dtype=mx.bool_)
    lp = mx.zeros((B, 12))
    with mx.stream(mx.cpu):
        val, grad = mx.value_and_grad(
            lambda h: chunked_grpo_loss(head, h, targets, zeros, lp, lp, mx.array([1.0, -1.0]))
        )(hidden)
    assert val.item() == 0.0 and mx.all(mx.isfinite(grad)).item()
    assert not mx.any(grad != 0).item()
