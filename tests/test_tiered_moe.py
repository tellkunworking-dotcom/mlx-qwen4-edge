"""P0-4 zero-sync TieredBucketSwitchLinear: equivalence, laziness, RotatedSwitchGLU, loader."""

from __future__ import annotations

import ast
import inspect
import textwrap

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import assert_cpu_strict_and_gpu_nax
from mlx.utils import tree_flatten

from mlx_qwen4_edge.alloc import build_bucket_mapping
from mlx_qwen4_edge.quant.gptq import fwht_last_axis
from mlx_qwen4_edge.rotation import rotate_weight
from mlx_qwen4_edge.runtime import (
    QuantizedBucketLinear,
    RotatedSwitchGLU,
    RotatedSwitchLinear,
    TieredBucketSwitchLinear,
    patch_tiered_moe,
    quantize_like_weights,
    tiered_from_weights,
)
from mlx_qwen4_edge.runtime import tiered_moe as tiered_mod

G = 32
CONFIGS = {
    "1-bucket": [3] * 8,
    "2-bucket": [2, 4, 4, 2, 2, 4, 2, 2],
    "3-bucket": [4, 2, 3, 3, 2, 4, 2, 3],
}


def tiered_weights(
    stem: str,
    w: mx.array,
    bits: list[int],
    group_size: int = G,
    scale_dtype: mx.Dtype = mx.float32,
) -> tuple[dict[str, mx.array], np.ndarray]:
    """Bucketed tensors for stacked ``w [E, d_out, d_in]`` + per-expert dequantized FP64 ref.

    FP32 scales by default: with BF16 scales MLX's quantized matmul runs at BF16 precision
    (x is cast to the scale dtype, ~4e-2 abs error on CPU), which would mask routing bugs.
    """
    m = build_bucket_mapping(bits)
    out: dict[str, mx.array] = {
        f"{stem}.bucket_id": mx.array(m.bucket_id, dtype=mx.uint32),
        f"{stem}.local_idx": mx.array(m.local_idx, dtype=mx.uint32),
    }
    ref = np.zeros(w.shape, dtype=np.float64)
    for b in m.active_bits:
        idx = m.expert_indices_by_bit[b]
        wq, s, bi = mx.quantize(w[mx.array(idx)], group_size=group_size, bits=b)
        s, bi = s.astype(scale_dtype), bi.astype(scale_dtype)
        name = f"{stem}.bucket_{b}bit"
        out |= {f"{name}.weight": wq, f"{name}.scales": s, f"{name}.biases": bi}
        deq = mx.dequantize(wq, s, bi, group_size=group_size, bits=b).astype(mx.float32)
        ref[idx] = np.array(deq, dtype=np.float64)
    return out, ref


def _w(e: int, d_out: int, d_in: int, seed: int) -> mx.array:
    return mx.random.normal((e, d_out, d_in), key=mx.random.key(seed)) / np.sqrt(d_in)


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("dims", [(32, 64), (64, 32)])  # gate/up-like and down-like
@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_tiered_matches_per_expert_dequantized_reference(
    config: str, dims: tuple[int, int], mode: str
) -> None:
    bits = CONFIGS[config]
    e, (d_out, d_in), k = len(bits), dims, 2
    weights, ref = tiered_weights("p", _w(e, d_out, d_in, 1), bits)
    layer = tiered_from_weights("p", d_in, weights)
    assert layer.active_bits == tuple(sorted(set(bits)))
    rng = np.random.default_rng(2)
    if mode == "decode":  # mlx-lm SwitchGLU: x [B, T, 1, 1, d], indices [B, T, k]
        idx_np = rng.integers(0, e, (2, 3, k))
        x = mx.random.normal((2, 3, 1, 1, d_in), key=mx.random.key(3))
    else:  # after _gather_sort: x [N*k, 1, d], indices [N*k] sorted by expert
        idx_np = np.sort(rng.integers(0, e, 96))
        x = mx.random.normal((96, 1, d_in), key=mx.random.key(3))
    idx = mx.array(idx_np, dtype=mx.uint32)
    xn = np.array(x, dtype=np.float64)

    def max_err() -> float:
        y = layer(x, idx, sorted_indices=mode == "prefill")
        yn = np.array(y, dtype=np.float64)
        if mode == "decode":
            assert y.shape == (2, 3, k, 1, d_out)
            want = np.einsum("btjoi,bti->btjo", ref[idx_np], xn[:, :, 0, 0])[:, :, :, None]
        else:
            assert y.shape == (96, 1, d_out)
            want = np.einsum("noi,ni->no", ref[idx_np], xn[:, 0])[:, None]
        return float(np.abs(yn - want).max())

    assert_cpu_strict_and_gpu_nax(max_err, f"tiered {config} {dims} {mode}")


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_tiered_bf16_scales_match_per_bucket_kernels(mode: str) -> None:
    """Production BF16 scales: each slot equals ``gather_qmm`` on its own bucket row."""
    bits = CONFIGS["3-bucket"]
    weights, _ = tiered_weights("p", _w(8, 32, 64, 11), bits, scale_dtype=mx.bfloat16)
    layer = tiered_from_weights("p", 64, weights)
    assert layer["bucket_2bit"].scales.dtype == mx.bfloat16
    m = build_bucket_mapping(bits)
    rng = np.random.default_rng(12)
    idx_np = rng.integers(0, 8, (3, 2)) if mode == "decode" else np.sort(rng.integers(0, 8, 70))
    shape = (3, 1, 1, 64) if mode == "decode" else (70, 1, 64)
    x = mx.random.normal(shape, key=mx.random.key(13)).astype(mx.bfloat16)
    with mx.stream(mx.cpu):
        y = layer(x, mx.array(idx_np, dtype=mx.uint32), mode == "prefill")
        y = np.array(y.astype(mx.float32))
        for pos in np.ndindex(*idx_np.shape):
            ex = int(idx_np[pos])
            b = bits[ex]
            bucket = layer[f"bucket_{b}bit"]
            xi = x[pos[0]] if mode == "decode" else x[pos[0] : pos[0] + 1]
            want = bucket(xi, mx.array([m.local_idx[ex]], dtype=mx.uint32))
            got = y[pos] if mode == "prefill" else y[pos[0], pos[1]]
            want_np = np.array(want.astype(mx.float32)).reshape(got.shape)
            assert np.abs(got - want_np).max() < 1e-2


@pytest.mark.parametrize("sorted_indices", [False, True])
def test_tiered_call_is_zero_sync_and_compiles(sorted_indices: bool) -> None:
    """``mx.compile`` refuses any host read (``.item()``, ``bool()``, NumPy, ``mx.eval``)
    while tracing, so a successful compile proves ``__call__`` builds a purely lazy graph."""
    bits = CONFIGS["3-bucket"]
    weights, _ = tiered_weights("p", _w(8, 32, 64, 5), bits)
    layer = tiered_from_weights("p", 64, weights)
    if sorted_indices:
        x = mx.random.normal((64, 1, 64), key=mx.random.key(6))
        idx = mx.sort(mx.random.randint(0, 8, (64,), key=mx.random.key(7)).astype(mx.uint32))
    else:
        x = mx.random.normal((1, 1, 1, 1, 64), key=mx.random.key(6))
        idx = mx.array([[[1, 4]]], dtype=mx.uint32)
    compiled = mx.compile(lambda a, i: layer(a, i, sorted_indices=sorted_indices))
    # Both on the CPU stream (IEEE FP32): Apple-GPU Metal matmuls may run in TF32 (M5 NAX).
    with mx.stream(mx.cpu):
        eager = layer(x, idx, sorted_indices=sorted_indices)
        got = compiled(x, idx)
        assert np.abs(np.array(got) - np.array(eager)).max() < 1e-5

    # Sanity: the oracle really does reject a host sync inside the traced function.
    with pytest.raises(ValueError):
        mx.compile(lambda a, i: layer(a, i) * float(i.sum().item()))(x, idx)


def test_tiered_call_never_touches_eval_or_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    weights, _ = tiered_weights("p", _w(8, 32, 64, 8), CONFIGS["2-bucket"])
    layer = tiered_from_weights("p", 64, weights)
    x = mx.random.normal((2, 1, 1, 1, 64), key=mx.random.key(9))
    idx = mx.array([[[0, 1]], [[3, 7]]], dtype=mx.uint32)

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("host sync inside TieredBucketSwitchLinear.__call__")

    class _NoSyncMx:
        def __getattr__(self, name: str) -> object:
            if name in ("eval", "async_eval"):
                return boom
            return getattr(mx, name)

    monkeypatch.setattr(tiered_mod, "mx", _NoSyncMx())
    monkeypatch.setattr(np, "asarray", boom)
    monkeypatch.setattr(np, "array", boom)
    y = layer(x, idx)
    assert isinstance(y, mx.array)
    monkeypatch.undo()
    assert y.shape == (2, 1, 2, 1, 32)


def test_tiered_call_source_has_no_host_reads() -> None:
    src = textwrap.dedent(inspect.getsource(TieredBucketSwitchLinear.__call__))
    tree = ast.parse(src)
    forbidden_calls = {"item", "tolist", "int", "bool", "float", "eval", "async_eval", "asarray"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in forbidden_calls, f"host read via {name}()"
        if isinstance(node, ast.Name):
            assert node.id not in ("np", "numpy"), "NumPy inside __call__"
        if isinstance(node, ast.If):  # only static (Python-side) branching is allowed
            # P2-1: ``can_use_fused_metal(...)`` reads shapes / dtypes / device only; its own
            # body is AST-guarded in tests/test_fused_tiered_moe.py, so skip that subtree.
            sub = [
                n
                for part in (node.test.values if isinstance(node.test, ast.BoolOp) else [node.test])
                if not (
                    isinstance(part, ast.Call)
                    and getattr(part.func, "id", "") == "can_use_fused_metal"
                )
                for n in ast.walk(part)
            ]
            names = {n.id for n in sub if isinstance(n, ast.Name)}
            attrs = {n.attr for n in sub if isinstance(n, ast.Attribute)}
            assert names <= {"sorted_indices", "len", "self"}, names
            assert attrs <= {"_active_bits", "use_fused_metal"}, attrs


def test_tiered_module_structure_and_validation() -> None:
    layer = TieredBucketSwitchLinear(64, 32, 8, {2: (3, 32), 3: (0, 64), 4: (5, 64)})
    assert layer.active_bits == (2, 4)
    params = {k for k, _ in tree_flatten(layer.parameters())}
    assert params == {
        "bucket_id",
        "local_idx",
        *(f"bucket_{b}bit.{t}" for b in (2, 4) for t in ("weight", "scales", "biases")),
    }
    assert layer["bucket_2bit"].weight.shape == (3, 32, 4)
    assert layer["bucket_4bit"].scales.shape == (5, 32, 1)
    with pytest.raises(ValueError, match="sum"):
        TieredBucketSwitchLinear(64, 32, 8, {2: (3, 32)})
    with pytest.raises(ValueError, match="non-empty"):
        TieredBucketSwitchLinear(64, 32, 0, {2: (0, 32)})
    with pytest.raises(ValueError, match="incompatible"):
        QuantizedBucketLinear(2, 48, 8, bits=3, group_size=32)


# --------------------------------------------------------------------------------------
# Inside RotatedSwitchGLU (WHT-rotated mixed-bit experts)
# --------------------------------------------------------------------------------------
def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], flat[order], inv_order


def _scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]) -> mx.array:
    return mx.unflatten(x[inv_order], 0, shape)


class _SwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return nn.silu(gate) * x


class _Base(nn.Module):
    def __init__(self, gate: nn.Module, up: nn.Module, down: nn.Module) -> None:
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = gate, up, down
        self.activation = _SwiGLU()


@pytest.mark.parametrize("tokens", [(1, 3), (4, 20)])  # 6 indices: decode; 160: sorted prefill
def test_rotated_switch_glu_with_tiered_mixed_bit_experts(tokens: tuple[int, int]) -> None:
    e, d, m, k = 8, 64, 32, 2
    gate, up, down = _w(e, m, d, 21), _w(e, m, d, 22), _w(e, d, m, 23)
    projs = {}
    refs = {}
    for name, w, bits in (
        ("gate", gate, CONFIGS["3-bucket"]),
        ("up", up, CONFIGS["2-bucket"]),
        ("down", down, [4, 4, 2, 3, 2, 3, 4, 2]),
    ):
        tw, refs[name] = tiered_weights(name, rotate_weight(w), bits)
        projs[name] = tiered_from_weights(name, int(w.shape[-1]), tw)
    base = _Base(projs["gate"], projs["up"], projs["down"])
    x = mx.random.normal((*tokens, d), key=mx.random.key(24))
    inds_np = np.random.default_rng(25).integers(0, e, (*tokens, k))
    inds = mx.array(inds_np, dtype=mx.uint32)
    xr = fwht_last_axis(np.array(x, np.float64))  # x R_in

    def max_err() -> float:
        rsg = RotatedSwitchGLU(base, gather_sort=_gather_sort, scatter_unsort=_scatter_unsort)
        y = rsg(x, inds)
        assert y.shape == (*tokens, k, d)
        yn = np.array(y, np.float64)
        err = 0.0
        for t in np.ndindex(*tokens):
            for j, ex in enumerate(inds_np[t]):
                hg, hu = refs["gate"][ex] @ xr[t], refs["up"][ex] @ xr[t]
                h = fwht_last_axis(hg / (1 + np.exp(-hg)) * hu)  # R_mid
                err = max(err, float(np.abs(yn[t][j] - refs["down"][ex] @ h).max()))
        return err

    assert_cpu_strict_and_gpu_nax(max_err, f"RotatedSwitchGLU tiered {tokens}", gpu_atol=2e-2)


# --------------------------------------------------------------------------------------
# Loader: patch_tiered_moe + quantize_like_weights + load_weights(strict=True)
# --------------------------------------------------------------------------------------
class _ToySwitchLinear(nn.Module):
    """Stand-in for mlx-lm ``SwitchLinear`` (float weight; quantizable to a uniform module)."""

    def __init__(self, e: int, d_in: int, d_out: int) -> None:
        super().__init__()
        self.weight = mx.zeros((e, d_out, d_in))

    def to_quantized(self, group_size: int, bits: int, mode: str = "affine") -> nn.Module:
        e, d_out, d_in = self.weight.shape
        z = mx.zeros((e, d_out, d_in * bits // 32), mx.uint32)
        s = mx.zeros((e, d_out, d_in // group_size), mx.bfloat16)
        return RotatedSwitchLinear(z, s, s, bits=bits, group_size=group_size)


class _Switch(nn.Module):
    def __init__(self, e: int, d: int, m: int) -> None:
        super().__init__()
        self.gate_proj = _ToySwitchLinear(e, d, m)
        self.up_proj = _ToySwitchLinear(e, d, m)
        self.down_proj = _ToySwitchLinear(e, m, d)


class _Mlp(nn.Module):
    def __init__(self, e: int, d: int, m: int) -> None:
        super().__init__()
        self.switch_mlp = _Switch(e, d, m)


class _Layer(nn.Module):
    def __init__(self, e: int, d: int, m: int) -> None:
        super().__init__()
        self.mlp = _Mlp(e, d, m)


class _ToyModel(nn.Module):
    def __init__(self, e: int = 8, d: int = 64, m: int = 32) -> None:
        super().__init__()
        self.layers = [_Layer(e, d, m) for _ in range(2)]
        self.attn = nn.Linear(64, 64, bias=False)


def test_patch_tiered_moe_quantize_and_strict_load_roundtrip() -> None:
    e, d, m = 8, 64, 32
    weights: dict[str, mx.array] = {}
    refs: dict[str, np.ndarray] = {}
    tiered = {
        "layers.0.mlp.switch_mlp.gate_proj": (CONFIGS["3-bucket"], (m, d)),
        "layers.0.mlp.switch_mlp.up_proj": (CONFIGS["2-bucket"], (m, d)),
        "layers.1.mlp.switch_mlp.down_proj": (CONFIGS["2-bucket"], (d, m)),
    }
    for i, (stem, (bits, (d_out, d_in))) in enumerate(tiered.items()):
        tw, refs[stem] = tiered_weights(stem, _w(e, d_out, d_in, 30 + i), bits)
        weights |= tw
    uniform = {  # uniform 3-bit switch projections + 8-bit attention
        "layers.0.mlp.switch_mlp.down_proj": (d, m),
        "layers.1.mlp.switch_mlp.gate_proj": (m, d),
        "layers.1.mlp.switch_mlp.up_proj": (m, d),
    }
    for i, (stem, (d_out, d_in)) in enumerate(uniform.items()):
        wq, s, b = mx.quantize(_w(e, d_out, d_in, 40 + i), group_size=G, bits=3)
        weights |= {f"{stem}.weight": wq, f"{stem}.scales": s, f"{stem}.biases": b}
    wq, s, b = mx.quantize(mx.random.normal((64, 64), key=mx.random.key(50)), bits=8)
    weights |= {"attn.weight": wq, "attn.scales": s, "attn.biases": b}

    model = _ToyModel(e, d, m)
    tiered_counts = patch_tiered_moe(model, weights)
    assert tiered_counts == {"2+3+4bit/g32": 1, "2+4bit/g32": 2}
    quant_counts = quantize_like_weights(model, weights)  # must skip the bucket modules
    assert quant_counts == {"3bit/g32": 3, "8bit/g64": 1}
    model.load_weights(list(weights.items()), strict=True)

    sw0, sw1 = model.layers[0].mlp.switch_mlp, model.layers[1].mlp.switch_mlp
    assert isinstance(sw0.gate_proj, TieredBucketSwitchLinear)
    assert isinstance(sw1.down_proj, TieredBucketSwitchLinear)
    assert isinstance(sw0.down_proj, RotatedSwitchLinear) and sw0.down_proj.bits == 3
    assert isinstance(model.attn, nn.QuantizedLinear)
    x = mx.random.normal((1, 1, 1, 1, d), key=mx.random.key(51))
    idx = mx.array([[[0, 5]]], dtype=mx.uint32)
    with mx.stream(mx.cpu):
        y = np.array(sw0.gate_proj(x, idx), np.float64)
    want = np.einsum(
        "joi,i->jo", refs["layers.0.mlp.switch_mlp.gate_proj"][[0, 5]], np.array(x)[0, 0, 0, 0]
    )
    assert np.abs(y[0, 0, :, 0] - want).max() < 1e-4

    assert patch_tiered_moe(_ToyModel(), {}) == {}  # uniform checkpoints: no-op
    bad = dict(weights)
    bad["layers.0.mlp.nope.bucket_id"] = weights["layers.0.mlp.switch_mlp.gate_proj.bucket_id"]
    with pytest.raises(ValueError, match="no such module"):
        patch_tiered_moe(_ToyModel(), bad)
    bad = {k: v for k, v in weights.items() if "gate_proj.bucket_4bit" not in k}
    with pytest.raises(ValueError, match="sum"):
        patch_tiered_moe(_ToyModel(), bad)
