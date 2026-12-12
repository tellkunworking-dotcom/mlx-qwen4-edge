"""Local exact Walsh-Hadamard rotation for the MoE block (math-foundations §1-2, §1-3).

Conventions (all rotations act on the LAST axis, which is the input axis everywhere):

* Weight ``W`` of shape ``[..., d_out, d_in]``:  ``rotate_weight(W) = W H_{d_in}``
* Activation ``x`` of shape ``[..., d_in]``:     ``rotate_activation(x) = x H_{d_in}``
* Hence ``rotate_activation(x) @ rotate_weight(W).T = x H H^T W^T = x W^T``  (H^T H = I).

``H_d`` is the normalized Sylvester-Hadamard matrix (entries ``±1/sqrt(d)``), which is
symmetric and an involution for ``d = 2^k``; ``mx.hadamard_transform`` with its default
``scale = 1/sqrt(d)`` computes exactly ``a @ H_d`` along the last axis in O(d log d).

Qwen4 instantiation: ``R_in = H_2048`` (``gate_proj``/``up_proj`` input axis),
``R_mid = H_512`` (``down_proj`` input axis).
"""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx

from mlx_qwen4_edge.config import MAX_WHT_DIM_FP32, is_power_of_two


def check_wht_dim(d: int) -> None:
    if not is_power_of_two(d) or d > MAX_WHT_DIM_FP32:
        raise ValueError(f"WHT requires a power-of-two dimension <= {MAX_WHT_DIM_FP32}, got {d}")


def wht(a: mx.array) -> mx.array:
    """Orthonormal WHT along the last axis: ``a @ H_d`` (dtype preserved)."""
    check_wht_dim(int(a.shape[-1]))
    return mx.hadamard_transform(a)


def hadamard_matrix(d: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Explicit ``H_d`` (for tests / reference only; never materialize at d=2048 in hot paths)."""
    return wht(mx.eye(d, dtype=dtype))


def rotate_activation(x: mx.array) -> mx.array:
    """Online activation rotation ``x~ = x H`` (``R_in`` before gate/up, ``R_mid`` before down)."""
    return wht(x)


def rotate_weight(w: mx.array, *, expected_in_dim: int | None = None) -> mx.array:
    """Offline weight rotation ``W' = W H_{d_in}`` computed in FP32."""
    d_in = int(w.shape[-1])
    if expected_in_dim is not None and d_in != expected_in_dim:
        raise ValueError(f"input-axis size {d_in} != expected {expected_in_dim}")
    return wht(w.astype(mx.float32))


def split_gate_up(gate_up: mx.array) -> tuple[mx.array, mx.array]:
    """Split HF fused ``gate_up_proj [E, 2*d_mid, d_in]`` into lazy ``gate``/``up`` views.

    Assumes the HF concatenated layout ``[gate; up]`` along axis -2 (``chunk(2, dim=-2)``).
    """
    if gate_up.ndim != 3 or gate_up.shape[1] % 2:
        raise ValueError(f"expected [E, 2*d_mid, d_in], got {tuple(gate_up.shape)}")
    d_mid = gate_up.shape[1] // 2
    return gate_up[:, :d_mid, :], gate_up[:, d_mid:, :]


def rotate_gate_up(
    gate_up: mx.array, *, hidden_size: int, moe_intermediate_size: int
) -> Iterator[tuple[str, mx.array]]:
    """Yield ``("gate_proj", W_gate R_in)`` then ``("up_proj", W_up R_in)`` in FP32.

    One half at a time keeps the FP32 working set at ``E * d_mid * d_in * 4`` bytes
    (1.0 GiB for Qwen4) instead of materializing both halves.
    """
    expected = (2 * moe_intermediate_size, hidden_size)
    if tuple(gate_up.shape[1:]) != expected:
        raise ValueError(f"gate_up_proj shape {tuple(gate_up.shape)} != [E, *{expected}]")
    gate, up = split_gate_up(gate_up)
    for name, half in (("gate_proj", gate), ("up_proj", up)):
        rotated = rotate_weight(half, expected_in_dim=hidden_size)
        mx.eval(rotated)
        yield name, rotated
        del rotated


def rotate_down(down: mx.array, *, hidden_size: int, moe_intermediate_size: int) -> mx.array:
    """``down_proj [E, d_out, d_mid]`` -> ``W_down R_mid`` in FP32."""
    if down.ndim != 3 or tuple(down.shape[1:]) != (hidden_size, moe_intermediate_size):
        raise ValueError(
            f"down_proj shape {tuple(down.shape)} != [E, {hidden_size}, {moe_intermediate_size}]"
        )
    return rotate_weight(down, expected_in_dim=moe_intermediate_size)
