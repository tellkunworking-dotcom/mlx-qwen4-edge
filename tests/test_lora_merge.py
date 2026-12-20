"""P3-3 FP32-direct 8-bit LoRA merge + loader / server / CLI adapter wiring (CT 109 safe)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_lora_training import MockQwen4, mock_model

import mlx_qwen4_edge.training.lora as lora_mod
from mlx_qwen4_edge.cli import build_parser
from mlx_qwen4_edge.runtime.qwen4_loader import apply_lora_adapter, load_qwen4_model
from mlx_qwen4_edge.server.openai_server import MLXQwen4Engine
from mlx_qwen4_edge.training import (
    FrozenLoRALinear,
    LoRAConfig,
    attach_qwen4_lora,
    forward_hidden_checkpointed,
    save_lora_adapters,
)
from mlx_qwen4_edge.training.lora import merge_lora_into_quantized, read_adapter_config

GROUP, BITS = 64, 8  # E3b LoRA targets: QuantizedLinear(bits=8, group_size=64), BF16 s / b
F32 = mx.float32


def q8(d_in: int, d_out: int) -> nn.QuantizedLinear:
    """E3b-layout target: 8-bit / g64 with BF16 scales and biases (Ground Truth §1)."""
    q = nn.QuantizedLinear.from_linear(nn.Linear(d_in, d_out, bias=False), GROUP, BITS)
    q.scales = q["scales"].astype(mx.bfloat16)
    q.biases = q["biases"].astype(mx.bfloat16)
    mx.eval(q.parameters())
    return q


def q8_mixed(d_in: int, d_out: int) -> nn.QuantizedLinear:
    """``q8`` with row 0 forced to an exact zero scale (MLX itself writes ``-1e-7``).

    Real MLX 8-bit groups already mix negative (``bias = w_max``) and positive scales.
    """
    q = q8(d_in, d_out)
    row0 = (mx.arange(d_out) == 0)[:, None]
    q.scales = mx.where(row0, mx.array(0.0, dtype=mx.bfloat16), q["scales"])
    q.biases = mx.where(row0, mx.array(0.03125, dtype=mx.bfloat16), q["biases"])
    mx.eval(q.parameters())
    s = q["scales"]
    assert bool(mx.any(s < 0).item()) and bool(mx.any(s > 0).item())
    assert bool(mx.all(s[0] == 0).item())
    return q


class Holder(nn.Module):
    def __init__(self, proj: nn.Module) -> None:
        super().__init__()
        self.proj = proj


def qbytes(q: nn.Module) -> int:
    return sum(int(q[k].nbytes) for k in ("weight", "scales", "biases"))


def deq_f32(q: nn.Module) -> mx.array:
    return mx.dequantize(
        q["weight"], q["scales"].astype(F32), q["biases"].astype(F32), group_size=GROUP, bits=BITS
    )


def rel_max(a: mx.array, ref: mx.array) -> float:
    a32, r32 = a.astype(F32), ref.astype(F32)
    return float(np.array(mx.max(mx.abs(a32 - r32)) / mx.max(mx.abs(r32))))


def wrap(base: nn.Module, b_std: float, seed: int = 0) -> Holder:
    mx.random.seed(seed)
    return Holder(FrozenLoRALinear(base, rank=8, alpha=16.0, init_b_std=b_std))


# --------------------------------------------------------------------------------------
# Single-module merges
# --------------------------------------------------------------------------------------
def test_zero_lora_merge_keeps_bf16_layout_and_bytes() -> None:
    """Gate 2.5 R1 BLOCKER-1: a zero-update merge is bit-exact (E3b KL 0.087 -> 0.0)."""
    mx.random.seed(0)
    base = q8_mixed(256, 192)  # negative, positive AND zero scales
    before_bytes = qbytes(base)
    orig_w, orig_s, orig_b = base["weight"], base["scales"], base["biases"]
    holder = wrap(base, 0.0)
    x = mx.random.normal((4, 256))
    with mx.stream(mx.cpu):
        y_unmerged = holder.proj(x)
        stats = merge_lora_into_quantized(holder)
        y_merged = holder.proj(x)
    merged = holder.proj
    assert isinstance(merged, nn.QuantizedLinear) and merged is base  # wrapper removed
    assert stats == {
        "merged_modules": 1,
        "quantized_merged": 1,
        "linear_merged": 0,
        "remaining_lora_wrappers": 0,
    }
    assert merged["scales"].dtype == mx.bfloat16 and merged["biases"].dtype == mx.bfloat16
    assert merged["weight"].dtype == mx.uint32 and (merged.bits, merged.group_size) == (8, 64)
    assert qbytes(merged) == before_bytes  # zero FP32 scale / bias bloat
    assert mx.array_equal(merged["weight"], orig_w)
    assert mx.array_equal(merged["scales"], orig_s)
    assert mx.array_equal(merged["biases"], orig_b)
    assert float(np.array(mx.max(mx.abs(y_merged - y_unmerged)))) == 0.0


def test_overflow_fallback_and_zero_scale_row_with_nonzero_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large deltas overflow [0, 255] -> per-group BF16-aligned re-quantization fallback."""
    mx.random.seed(3)
    base = q8_mixed(256, 192)
    before_bytes = qbytes(base)
    orig_s = base["scales"]
    w_before = deq_f32(base)
    holder = wrap(base, 0.2, seed=3)
    wrapper: Any = holder.proj
    target = w_before + wrapper.scale * (
        wrapper.lora_b.astype(F32).T @ wrapper.lora_a.astype(F32).T
    )
    calls: list[int] = []
    real_fb = lora_mod._quantize_8bit_aligned_sb

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real_fb(*args, **kwargs)

    monkeypatch.setattr(lora_mod, "_quantize_8bit_aligned_sb", spy)
    x = mx.random.normal((4, 256))
    with mx.stream(mx.cpu):
        y_unmerged = holder.proj(x)
        merge_lora_into_quantized(holder)
        y_merged = holder.proj(x)
    merged = holder.proj
    assert calls == [1]  # overflow really took the fallback path
    assert merged["scales"].dtype == mx.bfloat16 and merged["biases"].dtype == mx.bfloat16
    assert qbytes(merged) == before_bytes
    assert bool(mx.all(merged["scales"][0] != 0).item())  # zero-scale row re-gridded
    assert not bool(mx.array_equal(merged["scales"], orig_s))
    w_merged = deq_f32(merged)
    assert bool(mx.all(mx.isfinite(w_merged)).item())
    assert bool(mx.all(mx.isfinite(y_merged)).item())
    rel_l2 = float(np.array(mx.linalg.norm(w_merged - target) / mx.linalg.norm(target)))
    assert rel_l2 < 1e-2
    assert rel_max(y_merged, y_unmerged) < 1e-2


def test_nonzero_lora_merge_matches_unmerged_output() -> None:
    mx.random.seed(1)
    base = q8(256, 192)
    w_before = deq_f32(base)
    holder = wrap(base, 2e-4, seed=1)  # |dW| / |W| ~ 1e-3: a realistic short-RL adapter
    wrapper: Any = holder.proj
    target = w_before + wrapper.scale * (
        wrapper.lora_b.astype(F32).T @ wrapper.lora_a.astype(F32).T
    )
    x = mx.random.normal((4, 256))
    with mx.stream(mx.cpu):
        y_unmerged = holder.proj(x)
        merge_lora_into_quantized(holder)
        y_merged = holder.proj(x)
    w_merged = deq_f32(holder.proj)
    shift = float(np.array(mx.linalg.norm(target - w_before) / mx.linalg.norm(w_before)))
    rel_l2 = float(np.array(mx.linalg.norm(w_merged - target) / mx.linalg.norm(target)))
    assert 5e-4 < shift < 5e-3  # the adapter really moves the weights
    assert rel_l2 < 3e-3
    assert rel_max(y_merged, y_unmerged) < 5e-3


def test_merge_quantizes_fp32_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 1 Guard 1 (non-8-bit fallback) + grid-preserving 8-bit path (Gate 2.5 R1)."""
    seen: list[Any] = []
    real_quantize = mx.quantize

    def spy(w: mx.array, *args: Any, **kwargs: Any) -> Any:
        seen.append((w.dtype, kwargs.get("group_size"), kwargs.get("bits")))
        return real_quantize(w, *args, **kwargs)

    # bits=4: FP32 sum goes straight into mx.quantize (no BF16 intermediate cast).
    q4 = nn.QuantizedLinear.from_linear(nn.Linear(128, 64, bias=False), GROUP, 4)
    q4.scales = q4["scales"].astype(mx.bfloat16)
    q4.biases = q4["biases"].astype(mx.bfloat16)
    holder4 = wrap(q4, 1e-3)
    monkeypatch.setattr(lora_mod.mx, "quantize", spy)
    merge_lora_into_quantized(holder4)
    assert seen == [(mx.float32, 64, 4)]
    assert holder4.proj["scales"].dtype == mx.bfloat16

    # bits=8, delta fits the grid: integer merge, mx.quantize never called.
    mx.random.seed(4)
    base = q8(256, 128)
    w_before = deq_f32(base)
    holder8 = wrap(base, 1e-5, seed=4)
    wrapper: Any = holder8.proj
    target = w_before + wrapper.scale * (
        wrapper.lora_b.astype(F32).T @ wrapper.lora_a.astype(F32).T
    )
    seen.clear()  # fixture construction (from_linear) also quantizes
    merge_lora_into_quantized(holder8)
    assert seen == []
    err_grid = float(np.array(mx.linalg.norm(deq_f32(holder8.proj) - target)))

    # Naive reference: FP32 re-quantization then post-hoc BF16 scale / bias cast.
    nw, ns, nb = real_quantize(target, group_size=GROUP, bits=BITS)
    naive = mx.dequantize(
        nw,
        ns.astype(mx.bfloat16).astype(F32),
        nb.astype(mx.bfloat16).astype(F32),
        group_size=GROUP,
        bits=BITS,
    )
    err_naive = float(np.array(mx.linalg.norm(naive - target)))
    assert err_grid < 0.1 * err_naive


def test_linear_router_merge_is_exact_and_dtype_preserving() -> None:
    mx.random.seed(2)
    fp32 = Holder(FrozenLoRALinear(nn.Linear(64, 8, bias=False), rank=4, alpha=8.0, init_b_std=0.1))
    x = mx.random.normal((3, 64))
    with mx.stream(mx.cpu):
        y_ref = fp32.proj(x)
        stats = merge_lora_into_quantized(fp32)
        assert float(np.array(mx.max(mx.abs(fp32.proj(x) - y_ref)))) < 1e-5
    assert stats["linear_merged"] == 1 and stats["remaining_lora_wrappers"] == 0

    router = nn.Linear(64, 8, bias=False)
    router.weight = router.weight.astype(mx.bfloat16)  # E3b mlp.gate is BF16 nn.Linear
    bf16 = Holder(FrozenLoRALinear(router, rank=4, alpha=8.0, init_b_std=0.1))
    merge_lora_into_quantized(bf16)
    assert isinstance(bf16.proj, nn.Linear) and bf16.proj.weight.dtype == mx.bfloat16


def test_merge_rejects_unsupported_bases() -> None:
    holder = wrap(q8(128, 64), 0.0)
    holder.proj.base.mode = "mxfp4"  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="affine"):
        merge_lora_into_quantized(holder)


# --------------------------------------------------------------------------------------
# Full mock Qwen4 (E3b target layout): attach -> save -> load -> merge
# --------------------------------------------------------------------------------------
def e3b_layout_model(seed: int = 0) -> MockQwen4:
    """PR-H mock with every LoRA target in the exact E3b layout (8b/g64 BF16 s/b, BF16 router)."""
    model = mock_model(seed)
    mx.random.seed(seed + 100)
    for layer in model.model.layers:
        la: Any = getattr(layer, "linear_attn", None)
        if la is not None:
            la.in_proj_qkv = q8(*_dims(la.in_proj_qkv))
            la.out_proj = q8(*_dims(la.out_proj))
        se: Any = layer.mlp.shared_expert
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(se, name, q8(*_dims(getattr(se, name))))
        layer.mlp.gate.weight = layer.mlp.gate.weight.astype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _dims(m: nn.Module) -> tuple[int, int]:
    w = m["weight"]
    bits = getattr(m, "bits", None)
    return (w.shape[1] * 32 // bits if bits else w.shape[1]), w.shape[0]


def logits(model: MockQwen4, ids: mx.array) -> mx.array:
    return model.lm_head(forward_hidden_checkpointed(model, ids, use_checkpoint=False))


def test_mock_qwen4_attach_save_load_merge_roundtrip(tmp_path: Path) -> None:
    ids = mx.random.randint(0, 96, (2, 9), key=mx.random.key(5))
    trained = e3b_layout_model()
    cfg = LoRAConfig(init_b_std=1e-3)
    attach_qwen4_lora(trained, cfg)
    path = save_lora_adapters(trained, tmp_path / "adapters_final.safetensors", config=cfg)
    assert read_adapter_config(path) == cfg
    with mx.stream(mx.cpu):
        ref = logits(trained, ids)

        fresh = e3b_layout_model()  # same frozen base, adapters from disk
        before = {k: int(v.nbytes) for k, v in _flat(fresh).items()}
        info = apply_lora_adapter(fresh, path, merge=True)
        out = logits(fresh, ids)
    merge = info["merge"]
    assert merge == {
        "merged_modules": 20,
        "quantized_merged": 16,  # 2 GDN x 2 + 4 shared experts x 3
        "linear_merged": 4,  # routers
        "remaining_lora_wrappers": 0,
    }
    assert info["adapter_tensors"] == 40 and info["adapter_merged"] is True
    after = {k: int(v.nbytes) for k, v in _flat(fresh).items()}
    assert after == before  # identical parameter tree and byte footprint after merge
    assert not any(isinstance(m, FrozenLoRALinear) for _, m in fresh.named_modules())
    assert ref.shape == out.shape == (2, 9, 96)
    assert rel_max(out, ref) < 2e-2  # multi-layer 8-bit requantization tolerance


def _flat(model: nn.Module) -> dict[str, mx.array]:
    from mlx.utils import tree_flatten

    items: list[tuple[str, mx.array]] = tree_flatten(model.parameters())  # type: ignore[assignment]
    return dict(items)


def test_apply_lora_adapter_unmerged_and_layer_subset(tmp_path: Path) -> None:
    trained = e3b_layout_model()
    cfg = LoRAConfig(rank=4, alpha=8.0, layer_indices=[0, 3], target_router=False)
    attach_qwen4_lora(trained, cfg)
    path = save_lora_adapters(trained, tmp_path / "a.safetensors", config=cfg)
    fresh = e3b_layout_model()
    info = apply_lora_adapter(fresh, path, merge=False)
    wrappers = [n for n, m in fresh.named_modules() if isinstance(m, FrozenLoRALinear)]
    assert len(wrappers) == 2 + 3 + 3 and "merge" not in info  # config honoured from file
    assert info["adapter_merged"] is False
    assert all(n.startswith(("model.layers.0.", "model.layers.3.")) for n in wrappers)


def test_load_qwen4_model_adapter_guard_runs_before_load(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="adapter"):
        load_qwen4_model(tmp_path, adapter_path=tmp_path / "missing.safetensors")


# --------------------------------------------------------------------------------------
# Server / CLI wiring (100% backward compatible)
# --------------------------------------------------------------------------------------
class _Tok:
    def apply_chat_template(self, messages: Any, **_: Any) -> str:
        return ""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return []


def test_engine_forwards_adapter_only_when_set(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def loader(path: Path, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        calls.append(kwargs)
        meta = {"adapter_path": str(kwargs.get("adapter_path")), "adapter_merged": True}
        return SimpleNamespace(layers=[]), meta if "adapter_path" in kwargs else {}

    MLXQwen4Engine(tmp_path, model_loader=loader, tokenizer_loader=lambda _p: _Tok())
    assert "adapter_path" not in calls[-1] and "merge_adapter" not in calls[-1]
    eng = MLXQwen4Engine(
        tmp_path,
        model_loader=loader,
        tokenizer_loader=lambda _p: _Tok(),
        adapter_path=tmp_path / "a.safetensors",
        merge_adapter=False,
    )
    assert calls[-1]["adapter_path"] == tmp_path / "a.safetensors"
    assert calls[-1]["merge_adapter"] is False
    assert eng.model_info()["adapter"]["merged"] is True  # reported from loader meta


def test_cli_serve_adapter_flags() -> None:
    args = build_parser().parse_args(["serve", "m"])
    assert args.adapter is None and args.merge_adapter is True
    args = build_parser().parse_args(
        ["serve", "m", "--adapter", "a.safetensors", "--no-merge-adapter"]
    )
    assert args.adapter == Path("a.safetensors") and args.merge_adapter is False
