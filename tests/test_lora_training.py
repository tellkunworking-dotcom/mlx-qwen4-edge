"""P3-2 Qwen4 LoRA + checkpointed forward on a mock 4-layer Qwen4-shaped model (no mlx_lm)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.nn.utils import checkpoint as module_checkpoint
from mlx.utils import tree_flatten

from mlx_qwen4_edge.training import (
    FrozenLoRALinear,
    LoRAConfig,
    attach_qwen4_lora,
    chunked_cross_entropy,
    chunked_grpo_loss,
    chunked_token_logprobs,
    compute_grpo_advantages,
    forward_hidden_checkpointed,
    gated_delta_update_vjp,
    load_lora_adapters,
    lora_disabled,
    save_lora_adapters,
    set_lora_enabled,
)

D, HC, V, D_MID, E = 64, 4, 96, 64, 8
HK, HV, DK, DV = 2, 4, 32, 32
LAYER_TYPES = ("linear_attention", "full_attention", "linear_attention", "full_attention")
CPU_GRAD_TOL, GPU_GRAD_TOL = 1e-4, 1e-3


# --------------------------------------------------------------------------------------
# Mock Qwen4-shaped model (attribute hierarchy of qwen4_exp per the Ground Truth Contract)
# --------------------------------------------------------------------------------------
def quantized(d_in: int, d_out: int, bits: int) -> nn.QuantizedLinear:
    return nn.QuantizedLinear.from_linear(nn.Linear(d_in, d_out, bias=False), 64, bits)


class MockGatedDeltaNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = quantized(D, 2 * HK * DK + HV * DV, 4)  # 4-bit
        self.in_proj_ab = nn.Linear(D, 2 * HV, bias=False)
        self.A_log = mx.zeros((HV,))
        self.dt_bias = mx.ones((HV,))
        self.out_proj = nn.Linear(HV * DV, D, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, _ = x.shape
        qkv = self.in_proj_qkv(x)
        q, k, v = mx.split(qkv, [HK * DK, 2 * HK * DK], axis=-1)
        q = q.reshape(b, t, HK, DK)
        k = k.reshape(b, t, HK, DK)
        q = q / mx.linalg.norm(q, axis=-1, keepdims=True) * DK**-0.5
        k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
        a, bb = mx.split(self.in_proj_ab(x), 2, axis=-1)
        y, _ = gated_delta_update_vjp(
            q, k, v.reshape(b, t, HV, DV), a, bb, self.A_log, self.dt_bias,
            state=None, mask=None, use_kernel=not self.training,
        )  # fmt: skip
        return self.out_proj(y.reshape(b, t, HV * DV))


class MockAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

    def __call__(self, x: mx.array, mask: Any) -> mx.array:
        b, t, _ = x.shape

        def heads(z: mx.array) -> mx.array:
            return z.reshape(b, t, 4, D // 4).transpose(0, 2, 1, 3)

        o = mx.fast.scaled_dot_product_attention(
            heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)),
            scale=(D // 4) ** -0.5, mask=mask,
        )  # fmt: skip
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, t, D))


class MockPLE(nn.Module):
    """Layer 1 per-layer embedding: integer gather on ``ids`` (Probe 1 constraint B)."""

    def __init__(self) -> None:
        super().__init__()
        self.ple_table = 0.1 * mx.random.normal((V, D))

    def __call__(self, x: mx.array, ids: mx.array) -> mx.array:
        return x + mx.take(self.ple_table, ids, axis=0)


class MockSharedExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = quantized(D, D_MID, 3)  # 3-bit
        self.up_proj = quantized(D, D_MID, 3)
        self.down_proj = quantized(D_MID, D, 4)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MockMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(D, E, bias=False)  # router
        self.shared_expert = MockSharedExpert()

    def __call__(self, x: mx.array) -> mx.array:
        r = mx.softmax(self.gate(x), axis=-1)
        return self.shared_expert(x) * (0.5 + r[..., :1])


class MockLayer(nn.Module):
    def __init__(self, idx: int) -> None:
        super().__init__()
        self.layer_type = LAYER_TYPES[idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = MockGatedDeltaNet()
        else:
            self.self_attn = MockAttention()
        self.ple = MockPLE() if idx == 1 else None
        self.mlp = MockMoE()

    def __call__(
        self,
        h: mx.array,
        mask: Any = None,
        conv_mask: Any = None,
        cache: Any = None,
        ids: Any = None,
    ) -> mx.array:
        del conv_mask, cache
        b, t, _ = h.shape
        x = h.reshape(b, t, HC, D).mean(axis=2)  # hyper-connection read
        if self.layer_type == "linear_attention":
            a = self.linear_attn(x)
        else:
            a = self.self_attn(x, mask)
        if self.ple is not None:
            a = self.ple(a, ids)
        x = x + a
        x = x + self.mlp(x)
        return h + 0.5 * mx.tile(x, (1, 1, HC))


class MockInner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(V, D)
        self.hc = HC
        self.layers = [MockLayer(i) for i in range(len(LAYER_TYPES))]
        self.hyper_connection_mixer = nn.Linear(HC * D, D, bias=False)


class MockQwen4(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = MockInner()
        self.lm_head = nn.Linear(D, V, bias=False)


def mock_model(seed: int = 0) -> MockQwen4:
    mx.random.seed(seed)
    model = MockQwen4()
    mx.eval(model.parameters())
    return model


def make_ids(t_len: int = 12, seed: int = 1) -> tuple[mx.array, mx.array]:
    key = mx.random.key(seed)
    toks = mx.random.randint(0, V, (2, t_len + 1), key=key)
    return toks[:, :-1], toks[:, 1:]


def flat(tree: Any) -> dict[str, mx.array]:
    items: list[tuple[str, mx.array]] = tree_flatten(tree)  # type: ignore[assignment]
    return dict(items)


def lora_items(model: nn.Module) -> dict[str, mx.array]:
    return flat(model.trainable_parameters())


def base_items(model: nn.Module) -> dict[str, mx.array]:
    return {k: mx.array(v) for k, v in flat(model.parameters()).items() if "lora_" not in k}


def max_abs(a: mx.array, b: mx.array) -> float:
    return float(np.array(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))))


N_WRAPPED = 2 * 2 + 4 * 3 + 4  # 2 GDN layers x 2 + 4 shared experts x 3 + 4 routers


# --------------------------------------------------------------------------------------
# attach / config
# --------------------------------------------------------------------------------------
def test_attach_wraps_targets_and_freezes_base() -> None:
    model = mock_model()
    summary = attach_qwen4_lora(model)
    assert summary["wrapped_modules"] == N_WRAPPED
    assert summary["trainable_tensors"] == 2 * N_WRAPPED
    assert summary["rank"] == 8 and summary["alpha"] == 16.0
    trainable = lora_items(model)
    assert all(k.endswith((".lora_a", ".lora_b")) for k in trainable)
    assert all(a.dtype == mx.bfloat16 for a in trainable.values())
    assert summary["trainable_params"] == sum(a.size for a in trainable.values())
    assert summary["trainable_mib"] == pytest.approx(summary["trainable_params"] * 2 / 2**20)

    layer0: Any = model.model.layers[0]
    qkv = layer0.linear_attn.in_proj_qkv
    assert isinstance(qkv, FrozenLoRALinear) and isinstance(qkv.base, nn.QuantizedLinear)
    assert qkv.lora_a.shape == (D, 8)  # in_dims recovered from 4-bit packing
    assert qkv.lora_b.shape == (8, 2 * HK * DK + HV * DV)
    down = layer0.mlp.shared_expert.down_proj
    assert down.lora_a.shape == (D_MID, 8) and down.base.bits == 4
    assert layer0.mlp.shared_expert.gate_proj.base.bits == 3
    assert isinstance(layer0.mlp.gate, FrozenLoRALinear)
    assert qkv.scale == 2.0 and not mx.any(qkv.lora_b != 0).item()  # zero-init B
    # full-attention layers: GDN targets skipped, attention untouched
    assert not isinstance(model.model.layers[1].self_attn.q_proj, FrozenLoRALinear)

    with pytest.raises(ValueError, match="already attached"):
        attach_qwen4_lora(model)


def test_attach_layer_filter_and_target_flags() -> None:
    model = mock_model()
    cfg = LoRAConfig(rank=4, alpha=8.0, layer_indices=[0, 1], target_router=False)
    summary = attach_qwen4_lora(model, cfg)
    assert summary["wrapped_modules"] == 2 + 3 + 3
    assert not isinstance(model.model.layers[2].mlp.shared_expert.up_proj, FrozenLoRALinear)
    with pytest.raises(ValueError, match="out of range"):
        attach_qwen4_lora(mock_model(), LoRAConfig(layer_indices=[4]))
    with pytest.raises(ValueError):
        LoRAConfig(rank=0)
    with pytest.raises(ValueError):
        LoRAConfig(unknown_field=1)  # type: ignore[call-arg]


def test_frozen_lora_linear_rejects_non_linear() -> None:
    with pytest.raises(TypeError, match="nn.Linear"):
        FrozenLoRALinear(nn.Embedding(4, 4), rank=2, alpha=4.0)


# --------------------------------------------------------------------------------------
# Checkpointed forward: gradients on 100% of LoRA tensors, parity with no-checkpoint
# --------------------------------------------------------------------------------------
def ce_grads(model: MockQwen4, ids: mx.array, tgt: mx.array, use_ckpt: bool) -> dict[str, Any]:
    def loss_fn(_ids: mx.array) -> mx.array:
        hid = forward_hidden_checkpointed(model, ids, use_checkpoint=use_ckpt)
        return chunked_cross_entropy(model.lm_head, hid, tgt, chunk_size=5)

    loss, grads = nn.value_and_grad(model, loss_fn)(ids)
    flat = dict(tree_flatten(grads))
    mx.eval(loss, flat)
    return {"loss": loss, **flat}


def test_checkpointed_forward_grads_reach_all_lora_and_match_plain() -> None:
    model = mock_model()
    attach_qwen4_lora(model, LoRAConfig(init_b_std=1e-3))
    ids, tgt = make_ids()

    def err() -> float:
        g_ck = ce_grads(model, ids, tgt, use_ckpt=True)
        g_pl = ce_grads(model, ids, tgt, use_ckpt=False)
        keys = set(lora_items(model))
        assert set(g_ck) - {"loss"} == keys == set(g_pl) - {"loss"}  # grads ONLY for LoRA
        for k in keys:
            g = g_ck[k]
            assert mx.all(mx.isfinite(g.astype(mx.float32))).item(), k
            assert mx.any(g != 0).item(), f"zero gradient for {k}"
        return max(max_abs(g_ck[k], g_pl[k]) for k in g_ck)

    with mx.stream(mx.cpu):
        assert err() < CPU_GRAD_TOL
    if mx.default_device() == mx.gpu:
        assert err() < GPU_GRAD_TOL


def test_probe1_constraints_are_real() -> None:
    """Why the wrapper is shaped this way: A (bare mx.checkpoint drops LoRA grads) and
    B (passing ``ids`` through the checkpoint breaks the PLE gather VJP)."""
    model = mock_model()
    attach_qwen4_lora(model, LoRAConfig(init_b_std=1e-3))
    ids, tgt = make_ids(t_len=6)
    layer = model.model.layers[1]  # full attention + PLE gather
    h0 = mx.tile(model.model.embed_tokens(ids), (1, 1, HC))

    def bare(_x: Any) -> mx.array:
        h = mx.checkpoint(lambda x: layer(x, mask=None, ids=ids))(h0)
        return h.sum()

    with mx.stream(mx.cpu):
        grads = dict(tree_flatten(nn.value_and_grad(model, bare)(ids)[1]))
        mx.eval(grads)
        assert grads and all(not mx.any(g != 0).item() for g in grads.values())  # A

        def ids_as_arg(_x: Any) -> mx.array:
            fn = module_checkpoint(layer, lambda x, i: layer(x, mask=None, ids=i))
            return fn(h0, ids).sum()

        with pytest.raises(ValueError, match="(?i)gather|indices"):  # B
            mx.eval(nn.value_and_grad(model, ids_as_arg)(ids))


def test_forward_hidden_shapes_and_explicit_mask() -> None:
    model = mock_model()
    ids, _ = make_ids(t_len=7)
    with mx.stream(mx.cpu):
        h = forward_hidden_checkpointed(model, ids)
        causal = nn.MultiHeadAttention.create_additive_causal_mask(7).astype(h.dtype)
        h2 = forward_hidden_checkpointed(model, ids, mask=causal, use_checkpoint=False)
        one = forward_hidden_checkpointed(model, ids[:, :1])  # T == 1: no mask built
    assert h.shape == (2, 7, D) and one.shape == (2, 1, D)
    assert max_abs(h, h2) < 1e-5
    assert max_abs(one, h[:, :1]) < 1e-5  # causal: token 0 sees only itself


def test_causal_mask_resolves_layers_attention_then_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 2.5 BLOCKER-1: ``mlx-lm @ ba37bdb78`` has no ``models.base.create_attention_mask``."""
    from mlx_qwen4_edge.training.lora import _causal_mask

    h = mx.zeros((2, 5, D), dtype=mx.bfloat16)
    calls: list[tuple[tuple[int, ...], Any]] = []

    def fake_create(x: mx.array, cache: Any) -> str:
        calls.append((tuple(x.shape), cache))
        return "causal"

    layers_attn = types.ModuleType("mlx_lm.layers.attention")
    layers_attn.create_attention_mask = fake_create  # type: ignore[attr-defined]
    base_without = types.ModuleType("mlx_lm.models.base")  # exists, but lacks the helper
    monkeypatch.setitem(sys.modules, "mlx_lm.layers.attention", layers_attn)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", base_without)
    assert _causal_mask(h) == "causal"
    assert calls == [((2, 5, D), None)]

    # Neither module importable (CT 109) -> additive causal array in h.dtype.
    monkeypatch.setitem(sys.modules, "mlx_lm.layers.attention", None)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.base", None)
    mask = _causal_mask(h)
    expected = nn.MultiHeadAttention.create_additive_causal_mask(5).astype(mx.bfloat16)
    assert isinstance(mask, mx.array) and mask.dtype == mx.bfloat16 and mask.shape == (5, 5)
    assert mx.array_equal(mask, expected).item()


# --------------------------------------------------------------------------------------
# lora_disabled = exact frozen base
# --------------------------------------------------------------------------------------
def test_lora_disabled_is_bit_exact_base() -> None:
    model = mock_model()
    ids, _ = make_ids()
    with mx.stream(mx.cpu):
        base_out = forward_hidden_checkpointed(model, ids)
        attach_qwen4_lora(model, LoRAConfig(init_b_std=1e-2))
        on = forward_hidden_checkpointed(model, ids)
        model.model.layers[3].mlp.gate.enabled = False  # pre-existing per-module state
        with lora_disabled(model):
            off = forward_hidden_checkpointed(model, ids)
        restored = model.model.layers[3].mlp.gate.enabled
        all_on = [m.enabled for _, m in model.named_modules() if isinstance(m, FrozenLoRALinear)]
    assert max_abs(off, base_out) == 0.0
    assert max_abs(on, base_out) > 1e-6
    assert restored is False and sum(all_on) == N_WRAPPED - 1
    assert set_lora_enabled(model, False) == N_WRAPPED
    with mx.stream(mx.cpu):
        assert max_abs(forward_hidden_checkpointed(model, ids), base_out) == 0.0


# --------------------------------------------------------------------------------------
# Adapter save / load
# --------------------------------------------------------------------------------------
def test_save_load_roundtrip_bit_exact_and_strict(tmp_path: Path) -> None:
    ids, _ = make_ids()
    src = mock_model(seed=0)
    attach_qwen4_lora(src, LoRAConfig(init_b_std=1e-2))
    path = save_lora_adapters(src, tmp_path / "ad" / "adapters.safetensors", metadata={"step": "2"})
    assert path.exists() and not list(path.parent.glob("*.tmp.safetensors"))
    stored = mx.load(str(path))
    assert isinstance(stored, dict) and set(stored) == set(lora_items(src))  # LoRA only

    dst = mock_model(seed=0)  # same frozen base, fresh (zero-B) LoRA
    attach_qwen4_lora(dst)
    with mx.stream(mx.cpu):
        want = forward_hidden_checkpointed(src, ids)
        assert max_abs(forward_hidden_checkpointed(dst, ids), want) > 0
        info = load_lora_adapters(dst, path)
        got = forward_hidden_checkpointed(dst, ids)
    assert max_abs(got, want) == 0.0
    assert info["loaded_tensors"] == 2 * N_WRAPPED
    assert info["config"]["rank"] == 8 and info["metadata"] == {"step": "2"}

    partial = mock_model(seed=0)
    attach_qwen4_lora(partial, LoRAConfig(layer_indices=[0, 1]))
    with pytest.raises(ValueError, match="key mismatch"):
        load_lora_adapters(partial, path)
    other_rank = mock_model(seed=0)
    attach_qwen4_lora(other_rank, LoRAConfig(rank=4))
    with pytest.raises(ValueError, match="shape mismatch"):
        load_lora_adapters(other_rank, path)


def test_save_guards(tmp_path: Path) -> None:
    model = mock_model()
    with pytest.raises(ValueError, match="no LoRA"):
        save_lora_adapters(model, tmp_path / "a.safetensors")
    attach_qwen4_lora(model)
    with pytest.raises(ValueError, match=".safetensors"):
        save_lora_adapters(model, tmp_path / "a.npz")
    with pytest.raises(ValueError, match="reserved"):
        save_lora_adapters(model, tmp_path / "a.safetensors", metadata={"format": "x"})
    foreign = tmp_path / "foreign.safetensors"
    mx.save_safetensors(str(foreign), {"x": mx.zeros((1,))})
    with pytest.raises(ValueError, match="not a"):
        load_lora_adapters(model, foreign)


# --------------------------------------------------------------------------------------
# End-to-end: 2 GRPO steps with AdamW (ref policy = lora_disabled, zero extra model)
# --------------------------------------------------------------------------------------
def test_two_step_grpo_adamw_end_to_end() -> None:
    model = mock_model()
    attach_qwen4_lora(model, LoRAConfig(init_b_std=1e-3))
    base_before = base_items(model)
    lora_before = {k: mx.array(v) for k, v in lora_items(model).items()}
    opt = optim.AdamW(learning_rate=1e-2)
    ids, tgt = make_ids(t_len=10, seed=3)
    mask = mx.ones(tgt.shape).at[:, :3].multiply(0.0)  # prompt tokens masked out
    rewards = mx.array([1.0, 0.0])

    with mx.stream(mx.cpu):
        losses, kls = [], []
        for _ in range(2):
            hid = forward_hidden_checkpointed(model, ids, use_checkpoint=False)
            old_lp = mx.stop_gradient(chunked_token_logprobs(model.lm_head, hid, tgt))
            with lora_disabled(model):
                ref_hid = forward_hidden_checkpointed(model, ids, use_checkpoint=False)
                ref_lp = mx.stop_gradient(chunked_token_logprobs(model.lm_head, ref_hid, tgt))
            adv = compute_grpo_advantages(rewards)

            def loss_fn(
                _ids: mx.array,
                _old: mx.array = old_lp,
                _ref: mx.array = ref_lp,
                _adv: mx.array = adv,
            ) -> mx.array:
                h = forward_hidden_checkpointed(model, ids)
                return chunked_grpo_loss(
                    model.lm_head, h, tgt, mask, _old, _ref, _adv, chunk_size=4
                )

            loss, grads = nn.value_and_grad(model, loss_fn)(ids)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(float(np.array(loss)))
            kls.append(max_abs(old_lp, ref_lp))

    assert all(np.isfinite(losses))
    assert kls[1] > kls[0] > 0  # policy drifts from the frozen reference after a step
    after = lora_items(model)
    moved = [k for k in lora_before if max_abs(after[k], lora_before[k]) > 0]
    assert len(moved) == len(lora_before)  # every LoRA tensor updated
    base_after = base_items(model)
    assert base_after.keys() == base_before.keys()
    assert all(mx.array_equal(base_after[k], base_before[k]).item() for k in base_before)
