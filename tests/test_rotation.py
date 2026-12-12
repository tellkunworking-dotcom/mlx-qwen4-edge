"""WHT orthogonality / involution / pre-quantization forward equivalence (math-foundations §1)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from conftest import assert_cpu_strict_and_gpu_nax
from hypothesis import given, settings
from hypothesis import strategies as st

from mlx_qwen4_edge.rotation import (
    hadamard_matrix,
    rotate_activation,
    rotate_down,
    rotate_gate_up,
    rotate_weight,
    split_gate_up,
    wht,
)

DIMS = st.sampled_from([64, 128, 512, 2048])
SEEDS = st.integers(min_value=0, max_value=2**31 - 1)
PROPERTY = settings(max_examples=12, deadline=None)


def _sylvester(d: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _max_abs(a: mx.array) -> float:
    return float(np.abs(_np(a)).max())


@pytest.mark.parametrize("d", [64, 128, 512, 2048])
def test_orthogonality_and_sylvester_convention(d: int) -> None:
    h = _np(hadamard_matrix(d))
    # ||H^T H - I||_F < 1e-5
    assert np.linalg.norm(h.T @ h - np.eye(d)) < 1e-5
    # Same sign/scale convention as the Sylvester construction => symmetric, so W H == W H^T.
    np.testing.assert_allclose(h, _sylvester(d), atol=1e-7)
    np.testing.assert_array_equal(h, h.T)


@PROPERTY
@given(d=DIMS, seed=SEEDS, batch=st.integers(1, 8))
def test_involution(d: int, seed: int, batch: int) -> None:
    x = mx.random.normal((batch, d), key=mx.random.key(seed))
    assert _max_abs(wht(wht(x)) - x) < 1e-5


@PROPERTY
@given(d=DIMS, seed=SEEDS, batch=st.integers(1, 8), d_out=st.sampled_from([16, 64, 256]))
def test_forward_equivalence_before_quantization(d: int, seed: int, batch: int, d_out: int) -> None:
    """|| x W^T - (x H)(W H)^T ||_inf < 1e-4 on CPU (< 5e-3 on M5 Pro NAX GPU), W ~ N(0, 1/d)."""

    def max_err() -> float:
        kx, kw = mx.random.split(mx.random.key(seed))
        x = mx.random.normal((batch, d), key=kx)
        w = mx.random.normal((d_out, d), key=kw) / np.sqrt(d)
        ref = x @ w.T
        rot = rotate_activation(x) @ rotate_weight(w).T
        return _max_abs(ref - rot)

    assert_cpu_strict_and_gpu_nax(max_err, f"forward equivalence d={d} d_out={d_out}")


def test_two_tier_check_keeps_strict_cpu_bound() -> None:
    """The NAX-aware helper must still fail a 2e-4 error on CPU (no detection-power loss)."""
    assert_cpu_strict_and_gpu_nax(lambda: 5e-5, "ok")
    with pytest.raises(AssertionError, match="CPU FP32"):
        assert_cpu_strict_and_gpu_nax(lambda: 2e-4, "rotation bug")

    seen: list[str] = []

    def record_stream() -> float:
        seen.append(str(mx.default_device()))
        return 0.0

    assert_cpu_strict_and_gpu_nax(record_stream, "stream")
    assert seen[0].startswith("Device(cpu")  # first pass always on the CPU stream


def test_outlier_energy_is_dispersed() -> None:
    d = 2048
    spike = mx.zeros((1, d)).at[0, 17].add(100.0)
    out = wht(spike)
    assert abs(_max_abs(out) - 100.0 / np.sqrt(d)) < 1e-3  # max shrinks by 1/sqrt(d)
    assert abs(float((_np(out) ** 2).sum()) - 100.0**2) < 1.0  # energy preserved


def test_bf16_weight_is_rotated_in_fp32() -> None:
    w = mx.random.normal((4, 128)).astype(mx.bfloat16)
    assert rotate_weight(w).dtype == mx.float32


def test_moe_expert_split_and_rotation_equivalence() -> None:
    """Per-expert y_e = SiLU(x Wg^T) * (x Wu^T) @ Wd^T is unchanged by R_in / R_mid."""
    e, d_in, d_mid, t = 4, 64, 32, 5
    k = mx.random.split(mx.random.key(0), 3)
    gate_up = (mx.random.normal((e, 2 * d_mid, d_in), key=k[0]) / np.sqrt(d_in)).astype(
        mx.bfloat16
    )
    down = (mx.random.normal((e, d_in, d_mid), key=k[1]) / np.sqrt(d_mid)).astype(mx.bfloat16)
    x = mx.random.normal((t, d_in), key=k[2])

    gate, up = split_gate_up(gate_up)
    assert gate.shape == (e, d_mid, d_in) and up.shape == (e, d_mid, d_in)
    assert mx.array_equal(gate_up[:, :d_mid], gate).item()
    rotated = dict(rotate_gate_up(gate_up, hidden_size=d_in, moe_intermediate_size=d_mid))
    assert list(rotated) == ["gate_proj", "up_proj"]
    down_r = rotate_down(down, hidden_size=d_in, moe_intermediate_size=d_mid)

    mx.eval(gate, up, down, down_r, *rotated.values())

    def max_err(i: int) -> float:
        x_rot = rotate_activation(x)  # once, shared by every expert
        g, u, dn = (a[i].astype(mx.float32) for a in (gate, up, down))
        ref = (mx.sigmoid(x @ g.T) * (x @ g.T) * (x @ u.T)) @ dn.T
        hg = x_rot @ rotated["gate_proj"][i].T
        h = mx.sigmoid(hg) * hg * (x_rot @ rotated["up_proj"][i].T)
        out = rotate_activation(h) @ down_r[i].T
        return _max_abs(ref - out)

    for i in range(e):
        assert_cpu_strict_and_gpu_nax(lambda i=i: max_err(i), f"expert {i} R_in/R_mid")


def test_shape_and_dimension_validation() -> None:
    with pytest.raises(ValueError, match="power-of-two"):
        wht(mx.zeros((2, 96)))
    with pytest.raises(ValueError, match="expected"):
        rotate_weight(mx.zeros((2, 64)), expected_in_dim=128)
    with pytest.raises(ValueError):
        next(rotate_gate_up(mx.zeros((2, 64, 64)), hidden_size=64, moe_intermediate_size=16))
    with pytest.raises(ValueError):
        rotate_down(mx.zeros((2, 32, 64)), hidden_size=64, moe_intermediate_size=32)
    with pytest.raises(ValueError):
        split_gate_up(mx.zeros((2, 63, 64)))
