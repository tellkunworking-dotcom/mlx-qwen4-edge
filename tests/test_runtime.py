"""wired_memory_limit fallback/restore, standard SDPA delegate and block validation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import assert_cpu_strict_and_gpu_nax

from mlx_qwen4_edge.quant import quantize_affine
from mlx_qwen4_edge.rotation import rotate_weight
from mlx_qwen4_edge.runtime import (
    RotatedMoEBlock,
    RotatedSwitchGLU,
    RotatedSwitchLinear,
    build_rotated_switch_glu,
    infer_quant_config,
    list_weight_files,
    load_qwen4_model,
    patch_rotated_moe,
    quantize_like_weights,
    remap_expert_keys,
    resolve_tokenizer_dir,
    sdpa,
    wired_memory_limit,
)
from mlx_qwen4_edge.runtime import memory as memory_mod
from mlx_qwen4_edge.runtime.qwen4_loader import expected_moe_layers, has_local_tokenizer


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


# --------------------------------------------------------------------------------------
# qwen4_loader: pure helpers (mlx_lm-free, CT 109) + RotatedSwitchGLU equivalence
# --------------------------------------------------------------------------------------
def test_remap_expert_keys() -> None:
    a, b, c = mx.zeros((1,)), mx.ones((1,)), mx.full((1,), 2.0)
    w = {
        "language_model.model.layers.3.mlp.experts.gate_proj.weight": a,
        "model.layers.0.mlp.experts.down_proj.scales": b,
        "mtp.layers.0.mlp.experts.gate_proj.weight": c,
        "model.mtp.layers.0.mlp.experts.up_proj.weight": c,
        "model.layers.0.mlp.gate.weight": a,
        "model.layers.0.mlp.shared_expert.up_proj.weight": b,
    }
    out = remap_expert_keys(w)
    assert set(out) == {
        "language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight",
        "model.layers.0.mlp.switch_mlp.down_proj.scales",
        "mtp.layers.0.mlp.experts.gate_proj.weight",  # MTP: not remapped
        "model.mtp.layers.0.mlp.experts.up_proj.weight",
        "model.layers.0.mlp.gate.weight",  # router / shared expert: unchanged
        "model.layers.0.mlp.shared_expert.up_proj.weight",
    }
    assert out["model.layers.0.mlp.switch_mlp.down_proj.scales"] is b  # values untouched
    assert len(out) == len(w)
    with pytest.raises(ValueError, match="collision"):
        remap_expert_keys({"l.mlp.experts.w": a, "l.mlp.switch_mlp.w": b})


def test_resolve_tokenizer_dir_and_local_detection(tmp_path: Path) -> None:
    assert resolve_tokenizer_dir(tmp_path) == tmp_path
    assert not has_local_tokenizer(tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}")
    assert has_local_tokenizer(tmp_path) and resolve_tokenizer_dir(tmp_path) == tmp_path
    (tmp_path / "tokenizer-compat").mkdir()
    assert resolve_tokenizer_dir(tmp_path) == tmp_path / "tokenizer-compat"
    (tmp_path / "tokenizer.json").unlink()
    assert has_local_tokenizer(tmp_path)  # compat dir alone suffices


def test_list_weight_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_weight_files(tmp_path)
    for n in ("model-00002-of-00002", "model-00001-of-00002", "model-mtp", "other"):
        (tmp_path / f"{n}.safetensors").write_bytes(b"")
    assert [p.name for p in list_weight_files(tmp_path)] == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    index = {"weight_map": {"a": "model-00002-of-00002.safetensors", "b": "other.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert [p.name for p in list_weight_files(tmp_path)] == [
        "model-00002-of-00002.safetensors",
        "other.safetensors",
    ]


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(128, 64, bias=False)
        self.expert = nn.Linear(64, 32, bias=False)
        self.embed = nn.Embedding(16, 64)
        self.norm = nn.RMSNorm(64)


def test_infer_quant_config_and_mixed_precision_quantize() -> None:
    src = _Tiny()
    weights: dict[str, mx.array] = {}
    for path, bits, gs in (("attn", 8, 64), ("expert", 3, 32), ("embed", 4, 32)):
        w, s, b = mx.quantize(src[path].weight, group_size=gs, bits=bits)
        weights |= {f"{path}.weight": w, f"{path}.scales": s, f"{path}.biases": b}
        in_dims = int(src[path].weight.shape[-1])
        assert infer_quant_config(path, in_dims, weights) == {"bits": bits, "group_size": gs}
    weights["norm.weight"] = mx.ones((64,))
    assert infer_quant_config("norm", 64, weights) is None
    with pytest.raises(ValueError, match="inconsistent"):
        infer_quant_config("expert", 50, weights)  # not an integer ratio of packed tensors
    with pytest.raises(ValueError, match="unsupported"):
        infer_quant_config("expert", 48, weights)  # ratios fit but imply 4bit/g24

    model = _Tiny()
    counts = quantize_like_weights(model, weights)
    assert counts == {"3bit/g32": 1, "4bit/g32": 1, "8bit/g64": 1}
    assert isinstance(model.attn, nn.QuantizedLinear) and model.attn.bits == 8
    assert isinstance(model.embed, nn.QuantizedEmbedding) and model.embed.group_size == 32
    assert isinstance(model.norm, nn.RMSNorm)
    model.load_weights(list(weights.items()), strict=True)


# Local copies of mlx-lm switch_layers helpers (the real ones are injected on Mac).
def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], flat[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: tuple[int, ...] | None = None
) -> mx.array:
    x = x[inv_order]
    return mx.unflatten(x, 0, shape) if shape is not None else x


class _SwitchLinear(nn.Module):
    def __init__(self, weight: mx.array) -> None:
        super().__init__()
        self.weight = weight

    def __call__(self, x: mx.array, idx: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_mm(
            x, self.weight.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices
        )


class _SwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return nn.silu(gate) * x


class _SwitchGLU(nn.Module):
    def __init__(self, gate: mx.array, up: mx.array, down: mx.array) -> None:
        super().__init__()
        self.gate_proj, self.up_proj = _SwitchLinear(gate), _SwitchLinear(up)
        self.down_proj, self.activation = _SwitchLinear(down), _SwiGLU()


@pytest.mark.parametrize("tokens", [(1, 3), (4, 20)])  # 6 indices: direct; 160: sorted path
def test_rotated_switch_glu_matches_unrotated_experts(tokens: tuple[int, int]) -> None:
    """RotatedSwitchGLU on W' = W H equals the unrotated SwiGLU experts (pre-quantization)."""
    e, d, m, k = 8, 64, 32, 2
    ks = mx.random.split(mx.random.key(11), 4)
    gate = mx.random.normal((e, m, d), key=ks[0]) / np.sqrt(d)
    up = mx.random.normal((e, m, d), key=ks[1]) / np.sqrt(d)
    down = mx.random.normal((e, d, m), key=ks[2]) / np.sqrt(m)
    x = mx.random.normal((*tokens, d), key=ks[3])
    inds_np = np.random.default_rng(0).integers(0, e, (*tokens, k))
    inds = mx.array(inds_np, dtype=mx.uint32)
    base = _SwitchGLU(rotate_weight(gate), rotate_weight(up), rotate_weight(down))
    mx.eval(base.parameters())
    xn = np.array(x, np.float64)
    g_n, u_n, d_n = (np.array(a, np.float64) for a in (gate, up, down))

    def max_err() -> float:
        rsg = RotatedSwitchGLU(base, gather_sort=_gather_sort, scatter_unsort=_scatter_unsort)
        y = rsg(x, inds)
        assert y.shape == (*tokens, k, d)
        yn = np.array(y, np.float64)
        err = 0.0
        for t in np.ndindex(*tokens):
            for j, ex in enumerate(inds_np[t]):
                hg, hu = g_n[ex] @ xn[t], u_n[ex] @ xn[t]
                ref = d_n[ex] @ (hg / (1 + np.exp(-hg)) * hu)
                err = max(err, float(np.abs(yn[t][j] - ref).max()))
        return err

    # 2-layer SwiGLU via sorted gather_mm compounds NAX TF32 error (M5 Pro measured 1.052e-02).
    assert_cpu_strict_and_gpu_nax(max_err, f"RotatedSwitchGLU tokens={tokens}", gpu_atol=2e-2)


def test_patch_rotated_moe_swaps_every_switch_mlp() -> None:
    class Mlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.switch_mlp = nn.Linear(2, 2)
            self.gate = nn.Linear(2, 2)

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = Mlp()

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = [Layer() for _ in range(3)]

    model = Model()
    marker = nn.Identity()
    assert patch_rotated_moe(model, lambda _m: marker) == 3
    assert all(layer.mlp.switch_mlp is marker for layer in model.layers)
    assert expected_moe_layers({"text_config": {"num_hidden_layers": 40}}) == 40
    assert expected_moe_layers({"num_hidden_layers": 2}) == 2
    assert expected_moe_layers({}) is None


def test_mac_entry_points_are_guarded_on_ct109(tmp_path: Path) -> None:
    if mx.metal.is_available():
        pytest.skip("Metal present: guard not applicable")
    with pytest.raises(RuntimeError, match="Mac-only"):
        load_qwen4_model(tmp_path)
    if importlib.util.find_spec("mlx_lm") is None:
        with pytest.raises(ImportError):
            build_rotated_switch_glu(nn.Identity())
