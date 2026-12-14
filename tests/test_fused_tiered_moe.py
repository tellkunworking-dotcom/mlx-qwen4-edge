"""P2-1 fused mixed-bit Metal Decode kernel: contract, dispatch / fallback, zero-sync, parity.

CT 109 (no Metal) runs the contract, dispatch-predicate (with a monkeypatched Metal GPU),
fallback-parity, AST and NumPy-emulation tests; the real-kernel tests need a Metal GPU.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from collections.abc import Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import assert_cpu_strict_and_gpu_nax, gather_sort, scatter_unsort

from mlx_qwen4_edge.alloc import build_bucket_mapping
from mlx_qwen4_edge.runtime import (
    FUSED_34B_SOURCE,
    FUSED_234B_SOURCE,
    RotatedSwitchGLU,
    TieredBucketSwitchLinear,
    can_use_fused_metal,
    fused_tiered_gather_qmv,
    tiered_from_weights,
)
from mlx_qwen4_edge.runtime import fused_tiered_moe as fused_mod
from mlx_qwen4_edge.runtime import tiered_moe as tiered_mod

HAS_METAL = mx.metal.is_available()
requires_metal = pytest.mark.skipif(not HAS_METAL, reason="requires Metal GPU")
G = 64
E = 8
BITS = {
    "34": [3, 4, 4, 3, 3, 4, 3, 3],  # E3b production layout
    "234": [4, 2, 3, 3, 2, 4, 2, 3],
    "3": [3] * E,
    "24": [2, 4, 4, 2, 2, 4, 2, 2],
}


def build(
    bits: list[int],
    d_in: int,
    d_out: int,
    *,
    group_size: int = G,
    scale_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
    use_fused_metal: bool = True,
) -> tuple[TieredBucketSwitchLinear, np.ndarray]:
    """Tiered module from random ``w [E, d_out, d_in]`` + per-expert dequantized FP64 ref."""
    w = mx.random.normal((len(bits), d_out, d_in), key=mx.random.key(seed)) / np.sqrt(d_in)
    m = build_bucket_mapping(bits)
    t: dict[str, mx.array] = {
        "p.bucket_id": mx.array(m.bucket_id, dtype=mx.uint32),
        "p.local_idx": mx.array(m.local_idx, dtype=mx.uint32),
    }
    ref = np.zeros(w.shape, np.float64)
    with mx.stream(mx.cpu):
        for b in m.active_bits:
            idx = m.expert_indices_by_bit[b]
            wq, s, bi = mx.quantize(w[mx.array(idx)], group_size=group_size, bits=b)
            s, bi = s.astype(scale_dtype), bi.astype(scale_dtype)
            t |= {
                f"p.bucket_{b}bit.{n}": v
                for n, v in (("weight", wq), ("scales", s), ("biases", bi))
            }
            deq = mx.dequantize(
                wq, s.astype(mx.float32), bi.astype(mx.float32), group_size=group_size, bits=b
            )
            ref[idx] = np.array(deq.astype(mx.float32), np.float64)
    layer = tiered_from_weights("p", d_in, t, use_fused_metal=use_fused_metal)
    return layer, ref


def decode_inputs(
    b: int,
    k: int,
    x_k: int,
    d_in: int,
    *,
    five_d: bool,
    dtype: mx.Dtype = mx.float32,
    seed: int = 1,
) -> tuple[mx.array, mx.array, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_np = np.stack([rng.choice(E, k, replace=False) for _ in range(b)])  # Top-k distinct
    x = mx.random.normal((b, x_k, 1, d_in), key=mx.random.key(seed)).astype(dtype)
    idx = mx.array(idx_np, dtype=mx.uint32)
    if five_d:
        x, idx = x.reshape(b, 1, x_k, 1, d_in), idx.reshape(b, 1, k)
    return x, idx, idx_np


def reference(ref: np.ndarray, x: mx.array, idx_np: np.ndarray) -> np.ndarray:
    """``y[b, j] = W_deq[idx[b, j]] @ x[b, j or 0]`` in FP64 -> ``(B, K, d_out)``."""
    b, k = idx_np.shape
    xn = np.array(x.astype(mx.float32), np.float64).reshape(b, -1, x.shape[-1])
    xs = xn if xn.shape[1] == k else np.repeat(xn, k, axis=1)
    return np.einsum("bjoi,bji->bjo", ref[idx_np], xs)


@pytest.fixture
def fake_metal_gpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Pretend to be on a Metal GPU (CT 109) for the static dispatch predicate only."""
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    yield


# --------------------------------------------------------------------------------------
# Contract integrity (Gate 1 Guard 2)
# --------------------------------------------------------------------------------------
def test_msl_sources_match_m5_pro_verified_sha256() -> None:
    assert hashlib.sha256(FUSED_34B_SOURCE.encode()).hexdigest().startswith("7515e7048e8b47b5")
    assert hashlib.sha256(FUSED_234B_SOURCE.encode()).hexdigest().startswith("5f76d82e0634fa99")
    for src in (FUSED_34B_SOURCE, FUSED_234B_SOURCE):
        assert src.startswith("\n    const uint lane") and src.endswith("    }\n")
    assert fused_mod.FUSED_34B_SHA256_PREFIX == "7515e7048e8b47b5"
    assert fused_mod.FUSED_234B_SHA256_PREFIX == "5f76d82e0634fa99"
    assert (fused_mod.DEFAULT_ROWS_PER_SIMD, fused_mod.DEFAULT_SIMDS_PER_TG) == (1, 4)


def test_kernel_input_names_and_lazy_compile_contract() -> None:
    assert fused_mod._bucket_inputs((3, 4)) == [
        *("x", "indices", "bucket_id", "local_idx"),
        *("w3", "s3", "b3", "w4", "s4", "b4"),
    ]
    assert fused_mod._bucket_inputs((2, 3, 4))[4:7] == ["w2", "s2", "b2"]
    # No mx.fast.metal_kernel call at module import time (only inside the lazy getters).
    tree = ast.parse(inspect.getsource(fused_mod))
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            continue
        for node in ast.walk(stmt):
            assert not (isinstance(node, ast.Attribute) and node.attr == "metal_kernel")


# --------------------------------------------------------------------------------------
# Dispatch predicate & fallback (Gate 1 Guard 1)
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits", ["34", "234"])
@pytest.mark.parametrize("five_d", [False, True])
@pytest.mark.parametrize("x_k", [1, 2])
def test_predicate_accepts_metal_decode(
    fake_metal_gpu: None, bits: str, five_d: bool, x_k: int
) -> None:
    layer, _ = build(BITS[bits], 128, 17)
    x, idx, _ = decode_inputs(2, 2, x_k, 128, five_d=five_d)
    assert can_use_fused_metal(layer, x, idx, False)
    assert not can_use_fused_metal(layer, x, idx, True)  # sorted_indices -> Prefill path


def test_predicate_rejects_every_unsupported_case(
    fake_metal_gpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer, _ = build(BITS["34"], 128, 17)
    x4, i4, _ = decode_inputs(2, 2, 1, 128, five_d=False)
    x5, i5, _ = decode_inputs(2, 2, 2, 128, five_d=True)
    assert can_use_fused_metal(layer, x4, i4, False)
    assert can_use_fused_metal(layer, x5, i5, False)
    rejects = {
        "prefill S=4 (5D)": (mx.zeros((2, 4, 1, 1, 128)), mx.zeros((2, 4, 2), mx.uint32)),
        "4D T=2": (mx.zeros((2, 1, 2, 128)), i4),
        "sorted 3D prefill": (mx.zeros((8, 1, 128)), mx.zeros((8,), mx.uint32)),
        "X_K not in (1, K)": (mx.zeros((2, 3, 1, 128)), i4),
        "batch mismatch": (mx.zeros((3, 1, 1, 128)), i4),
        "d_in mismatch": (mx.zeros((2, 1, 1, 64)), i4),
        "int x": (x4.astype(mx.int32), i4),
        "5D/2D rank mix": (x5, i4),
    }
    for what, (x, i) in rejects.items():
        assert not can_use_fused_metal(layer, x, i, False), what
    for bits in ("3", "24"):  # 1-bucket and unsupported bucket set
        other, _ = build(BITS[bits], 128, 17)
        assert not can_use_fused_metal(other, x4, i4, False), bits
    g32, _ = build(BITS["34"], 128, 17, group_size=32)
    assert not can_use_fused_metal(g32, x4, i4, False)
    mixed, _ = build(BITS["34"], 128, 17)
    mixed["bucket_3bit"].scales = mixed["bucket_3bit"].scales.astype(mx.float16)
    assert not can_use_fused_metal(mixed, x4, i4, False)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)  # CPU default device
    assert not can_use_fused_metal(layer, x4, i4, False)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)  # CT 109 / Linux CI
    assert not can_use_fused_metal(layer, x4, i4, False)


def test_predicate_false_on_cpu_stream_and_ct109() -> None:
    layer, _ = build(BITS["34"], 128, 17)
    x, idx, _ = decode_inputs(1, 2, 1, 128, five_d=True)
    with mx.stream(mx.cpu):
        assert not can_use_fused_metal(layer, x, idx, False)
    if not HAS_METAL:
        assert not can_use_fused_metal(layer, x, idx, False)


def test_call_dispatches_only_metal_decode(
    fake_metal_gpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[int, ...]] = []

    def spy(module: TieredBucketSwitchLinear, x: mx.array, indices: mx.array) -> mx.array:
        calls.append(tuple(x.shape))
        return mx.zeros((1,))

    monkeypatch.setattr(tiered_mod, "fused_tiered_gather_qmv", spy)
    layer, _ = build(BITS["34"], 128, 17)
    x, idx, _ = decode_inputs(2, 2, 1, 128, five_d=True)
    assert layer(x, idx).shape == (1,) and calls == [(2, 1, 1, 1, 128)]
    layer.use_fused_metal = False
    assert layer(x, idx).shape == (2, 1, 2, 1, 17)
    layer.use_fused_metal = True
    xp = mx.random.normal((8, 1, 128), key=mx.random.key(3))
    ip = mx.sort(mx.random.randint(0, E, (8,), key=mx.random.key(4)).astype(mx.uint32))
    assert layer(xp, ip, sorted_indices=True).shape == (8, 1, 17)  # Prefill: MLX path
    one, _ = build(BITS["3"], 128, 17)
    assert one(x, idx).shape == (2, 1, 2, 1, 17)  # 1-bucket: MLX path
    assert len(calls) == 1


@pytest.mark.parametrize("bits", ["34", "234"])
@pytest.mark.parametrize("five_d", [False, True])
def test_cpu_stream_fallback_is_bitwise_identical(bits: str, five_d: bool) -> None:
    on, ref = build(BITS[bits], 128, 17, use_fused_metal=True)
    off, _ = build(BITS[bits], 128, 17, use_fused_metal=False)
    x, idx, idx_np = decode_inputs(2, 2, 2, 128, five_d=five_d)
    with mx.stream(mx.cpu):
        a, b = on(x, idx), off(x, idx)
        assert np.array_equal(np.array(a), np.array(b))
        got = np.array(a, np.float64).reshape(2, 2, 17)
    # BF16 scales: MLX CPU qmm runs at scale precision -> loose bound vs the FP64 reference.
    assert np.abs(got - reference(ref, x, idx_np)).max() < 5e-2


def test_loader_threads_fused_metal_flag() -> None:
    from mlx_qwen4_edge.runtime import patch_tiered_moe

    class Holder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(128, 17)  # only .weight shape [.., d_out, d_in] is read

    layer, _ = build(BITS["34"], 128, 17)
    weights = {f"proj.{k}": v for k, v in _flat(layer).items()}
    for flag in (True, False):
        h = Holder()
        h.proj.weight = mx.zeros((E, 17, 128))
        assert patch_tiered_moe(h, weights, fused_metal=flag) == {"3+4bit/g64": 1}
        assert isinstance(h.proj, TieredBucketSwitchLinear) and h.proj.use_fused_metal is flag
    sig = inspect.signature(fused_tiered_gather_qmv)
    assert sig.parameters["rows_per_simd"].default == 1
    assert sig.parameters["simds_per_tg"].default == 4


def _flat(module: nn.Module) -> dict[str, mx.array]:
    from mlx.utils import tree_flatten

    return dict(tree_flatten(module.parameters()))


# --------------------------------------------------------------------------------------
# Zero-sync AST guard
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fn", ["can_use_fused_metal", "fused_tiered_gather_qmv", "_decode_dims", "_metal_gpu_active"]
)
def test_fused_dispatch_path_has_no_host_reads(fn: str) -> None:
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(fused_mod, fn))))
    forbidden = {"item", "tolist", "int", "bool", "float", "eval", "async_eval", "asarray", "array"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in forbidden, f"{fn}: host read via {name}()"
        if isinstance(node, ast.Name):
            assert node.id not in ("np", "numpy"), f"{fn}: NumPy in dispatch path"


# --------------------------------------------------------------------------------------
# CT 109: NumPy emulation of the MSL bit decoding vs MLX packing (pins the layout contract)
# --------------------------------------------------------------------------------------
def _msl_unpack(w: np.ndarray, bits: int) -> np.ndarray:
    """Decode packed ``uint32 [E, d_out, d_in*bits/32]`` exactly like the MSL kernels."""
    e, d_out, _ = w.shape
    shifts = np.arange(8)
    if bits == 2:  # 1 ushort per 8 elems
        packed = w.view(np.uint16).astype(np.uint32)
    elif bits == 3:  # 3 bytes per 8 elems, b0 | b1 << 8 | b2 << 16
        by = w.view(np.uint8).reshape(e, d_out, -1, 3).astype(np.uint32)
        packed = by[..., 0] | (by[..., 1] << 8) | (by[..., 2] << 16)
    else:  # 1 uint32 per 8 elems
        packed = w.astype(np.uint32)
    q = (packed[..., None] >> (bits * shifts)) & ((1 << bits) - 1)
    return q.reshape(e, d_out, -1)


@pytest.mark.parametrize("bits", ["34", "234"])
@pytest.mark.parametrize("d_in", [64, 192, 512])  # N_GROUPS 1 / 3 (tail) / 8
def test_msl_unpack_emulation_matches_mlx_dequantize(bits: str, d_in: int) -> None:
    layer, ref = build(BITS[bits], d_in, 5, scale_dtype=mx.float32, seed=7)
    m = build_bucket_mapping(BITS[bits])
    x, idx, idx_np = decode_inputs(2, 3, 3, d_in, five_d=False, seed=8)
    xn = np.array(x, np.float64).reshape(2, 3, d_in)
    want = np.zeros((2, 3, 5))
    for b in m.active_bits:
        bk = layer[f"bucket_{b}bit"]
        q = _msl_unpack(np.array(bk.weight), b).astype(np.float64)
        s = np.repeat(np.array(bk.scales, np.float64), G, axis=-1)
        bi = np.repeat(np.array(bk.biases, np.float64), G, axis=-1)
        np.testing.assert_allclose(q * s + bi, ref[m.expert_indices_by_bit[b]], atol=1e-6)
        for bb, j in np.ndindex(2, 3):
            ex = int(idx_np[bb, j])
            if m.bucket_id[ex] == m.active_bits.index(b):
                lid = int(m.local_idx[ex])
                xg = xn[bb, j].reshape(-1, G)
                dot_q = (q[lid].reshape(5, -1, G) * xg).sum(-1)  # per-group sum(x q)
                sc, bs = s[lid, :, ::G], bi[lid, :, ::G]
                want[bb, j] = (sc * dot_q + bs * xg.sum(-1)).sum(-1)
    with mx.stream(mx.cpu):
        got = np.array(layer(x, idx), np.float64).reshape(2, 3, 5)
    assert np.abs(got - want).max() < 1e-4
    # ``ref`` is mx.dequantize rounded to FP32 -> ~1e-7 vs the FP64 kernel-order emulation.
    assert np.abs(want - reference(ref, x, idx_np)).max() < 1e-6


# --------------------------------------------------------------------------------------
# Real Metal kernel (Mac M5 Pro)
# --------------------------------------------------------------------------------------
_CACHE: dict[tuple[object, ...], tuple[TieredBucketSwitchLinear, np.ndarray]] = {}


def _cached(
    bits: str, d_in: int, d_out: int, scale_dtype: mx.Dtype
) -> tuple[TieredBucketSwitchLinear, np.ndarray]:
    key = (bits, d_in, d_out, str(scale_dtype))
    if key not in _CACHE:
        _CACHE.clear()  # keep at most one large module alive
        _CACHE[key] = build(BITS[bits], d_in, d_out, scale_dtype=scale_dtype, seed=d_in + d_out)
    return _CACHE[key]


@requires_metal
@pytest.mark.parametrize("bits", ["34", "234"])
@pytest.mark.parametrize("dims", [(64, 3), (128, 17), (2048, 512), (512, 2048)])
@pytest.mark.parametrize("scale_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("b", [1, 4])
@pytest.mark.parametrize("layout", ["4d-xk1", "4d-xkK", "5d-xk1", "5d-xkK"])
def test_metal_kernel_matches_fp64_reference(
    bits: str,
    dims: tuple[int, int],
    scale_dtype: mx.Dtype,
    dtype: mx.Dtype,
    b: int,
    layout: str,
) -> None:
    d_in, d_out = dims
    layer, ref = _cached(bits, d_in, d_out, scale_dtype)
    k = 4
    x, idx, idx_np = decode_inputs(
        b, k, k if layout.endswith("xkK") else 1, d_in, five_d=layout.startswith("5d"), dtype=dtype
    )
    with mx.stream(mx.gpu):
        assert can_use_fused_metal(layer, x, idx, False)
        y = layer(x, idx)
        mx.eval(y)
    want_shape = (b, 1, k, 1, d_out) if layout.startswith("5d") else (b, k, 1, d_out)
    assert y.shape == want_shape and y.dtype == dtype
    ref_y = reference(ref, x, idx_np)
    max_mag = float(np.abs(ref_y).max())
    err = np.abs(np.array(y.astype(mx.float32), np.float64).reshape(b, k, d_out) - ref_y)
    tol = (
        1e-4
        if dtype == mx.float32
        else (max(2e-2, 0.01 * max_mag) if dtype == mx.bfloat16 else 1e-2)
    )
    assert err.max() < tol, (err.max(), tol)


@requires_metal
@pytest.mark.parametrize("bits", ["34", "234"])
def test_metal_kernel_compiles_with_exact_parity(bits: str) -> None:
    layer, _ = build(BITS[bits], 512, 256)
    x, idx, _ = decode_inputs(2, 4, 1, 512, five_d=True, dtype=mx.bfloat16)
    with mx.stream(mx.gpu):
        eager = layer(x, idx)
        got = mx.compile(lambda a, i: layer(a, i))(x, idx)
        direct = fused_tiered_gather_qmv(layer, x, idx)
        diff = mx.abs(got.astype(mx.float32) - eager.astype(mx.float32)).max()
        same = mx.abs(direct.astype(mx.float32) - eager.astype(mx.float32)).max()
        mx.eval(diff, same)
    assert diff.item() == 0.0 and same.item() == 0.0


class _SwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return nn.silu(gate) * x


class _Base(nn.Module):
    def __init__(self, gate: nn.Module, up: nn.Module, down: nn.Module) -> None:
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = gate, up, down
        self.activation = _SwiGLU()


@requires_metal
@pytest.mark.parametrize("bits", ["34", "234"])
@pytest.mark.parametrize("tokens", [(2, 1), (1, 8), (4, 20)])  # Decode S=1 / Prefill S=8 / sorted
def test_rotated_switch_glu_fused_matches_mlx_path(
    bits: str, tokens: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    d, m, k = 128, 64, 2
    on = [
        build(BITS[bits], di, do, seed=s)[0] for s, (di, do) in enumerate(((d, m), (d, m), (m, d)))
    ]
    off = [
        build(BITS[bits], di, do, seed=s, use_fused_metal=False)[0]
        for s, (di, do) in enumerate(((d, m), (d, m), (m, d)))
    ]
    x = mx.random.normal((*tokens, d), key=mx.random.key(24))
    inds = mx.array(np.random.default_rng(25).integers(0, E, (*tokens, k)), dtype=mx.uint32)
    calls: list[int] = []
    real = tiered_mod.fused_tiered_gather_qmv

    def counting(module: TieredBucketSwitchLinear, xx: mx.array, ii: mx.array) -> mx.array:
        calls.append(1)
        return real(module, xx, ii)

    monkeypatch.setattr(tiered_mod, "fused_tiered_gather_qmv", counting)

    def max_err() -> float:
        rsg_on = RotatedSwitchGLU(
            _Base(*on), gather_sort=gather_sort, scatter_unsort=scatter_unsort
        )
        rsg_off = RotatedSwitchGLU(
            _Base(*off), gather_sort=gather_sort, scatter_unsort=scatter_unsort
        )
        y_on, y_off = rsg_on(x, inds), rsg_off(x, inds)
        assert y_on.shape == y_off.shape == (*tokens, k, d)
        return float(np.abs(np.array(y_on) - np.array(y_off)).max())

    assert_cpu_strict_and_gpu_nax(max_err, f"fused RotatedSwitchGLU {bits} {tokens}", gpu_atol=2e-2)
    decode = tokens[1] == 1
    assert (len(calls) == 3) if decode else not calls  # gate/up/down fused only on GPU Decode
