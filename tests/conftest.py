"""Small dummy Qwen4-35B-A3B-shaped checkpoint (hidden=64, moe_intermediate=32, 8 experts)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

LM = "model.language_model"

# Two-tier FP32 tolerances. M5 Pro (applegpu_g17s) Metal 4 Neural Accelerators (NAX) run FP32
# matmul / gather_qmm at TF32-like precision (max err ~2e-3 measured), while the CPU stream and
# mx.hadamard_transform stay IEEE FP32. Invariants are therefore ALWAYS checked strictly on
# mx.cpu; the GPU path (only when it is the default device) gets the NAX-aware bound on top.
FP32_ATOL_CPU = 1e-4
FP32_ATOL_GPU_NAX = 5e-3


def gpu_is_default() -> bool:
    return mx.default_device() == mx.gpu


def assert_cpu_strict_and_gpu_nax(
    max_err: Callable[[], float], what: str, *, gpu_atol: float = FP32_ATOL_GPU_NAX
) -> None:
    """Run ``max_err`` on CPU (``< 1e-4``) and, if GPU is default, on GPU (``< gpu_atol``).

    ``max_err`` must build AND evaluate its graph inside the call so the active stream applies.
    """
    with mx.stream(mx.cpu):
        cpu_err = max_err()
    assert cpu_err < FP32_ATOL_CPU, f"{what}: CPU FP32 error {cpu_err:.3e} >= {FP32_ATOL_CPU}"
    if gpu_is_default():
        gpu_err = max_err()
        assert gpu_err < gpu_atol, f"{what}: GPU error {gpu_err:.3e} >= {gpu_atol} (NAX TF32 bound)"


@dataclass(frozen=True)
class DummyQwen4:
    path: Path
    tensors: dict[str, mx.array]
    hidden: int = 64
    moe_intermediate: int = 32
    experts: int = 8
    top_k: int = 2
    layers: int = 2
    ple_shards: int = 4


def _build(path: Path) -> DummyQwen4:
    cfg = DummyQwen4(path=path, tensors={})
    d, m, e = cfg.hidden, cfg.moe_intermediate, cfg.experts
    keys = iter(mx.random.split(mx.random.key(1234), 64))

    def w(*shape: int, std: float | None = None) -> mx.array:
        s = std if std is not None else 1.0 / np.sqrt(shape[-1])
        return (mx.random.normal(shape, key=next(keys)) * s).astype(mx.bfloat16)

    t: dict[str, mx.array] = {
        f"{LM}.embed_tokens.weight": w(256, d, std=0.02),
        "lm_head.weight": w(256, d),
        f"{LM}.norm.weight": mx.ones((d,), dtype=mx.bfloat16),
        "mtp.fc.weight": w(d, 2 * d),
        "model.visual.blocks.0.attn.qkv.weight": w(96, 64),
    }
    for i in range(cfg.layers):
        p = f"{LM}.layers.{i}"
        t |= {
            f"{p}.input_layernorm.weight": mx.ones((d,), dtype=mx.bfloat16),
            f"{p}.attn_hyper_connection.input_mix_weight_down": w(16, 4 * d),
            f"{p}.attn_hyper_connection.hc_norm.weight": mx.ones((4 * d,), dtype=mx.bfloat16),
            f"{p}.mlp.gate.weight": w(e, d),  # router (BF16, kept)
            f"{p}.mlp.experts.gate_up_proj": w(e, 2 * m, d),
            f"{p}.mlp.experts.down_proj": w(e, d, m),
            f"{p}.mlp.shared_expert.gate_proj.weight": w(m, d),
            f"{p}.mlp.shared_expert.up_proj.weight": w(m, d),
            f"{p}.mlp.shared_expert.down_proj.weight": w(d, m),
            f"{p}.mlp.shared_expert_gate.weight": w(1, d),
        }
    # Layer 0: Gated DeltaNet; Layer 1: QSA + N-gram PLE (0-indexed Layer 1, audit §3-3).
    t |= {
        f"{LM}.layers.0.linear_attn.in_proj_qkv.weight": w(3 * d, d),
        f"{LM}.layers.0.linear_attn.out_proj.weight": w(d, 2 * d),
        f"{LM}.layers.0.linear_attn.conv1d.weight": w(3 * d, 1, 4),
        f"{LM}.layers.0.linear_attn.A_log": mx.zeros((4,), dtype=mx.float32),
        f"{LM}.layers.1.self_attn.q_proj.weight": w(2 * d, d),
        f"{LM}.layers.1.self_attn.k_proj.weight": w(d // 2, d),
        f"{LM}.layers.1.self_attn.o_proj.weight": w(d, d),
        f"{LM}.layers.1.ple.key_proj.weight": w(d, d),
    }
    ple = f"{LM}.layers.1.ple.ple_embedding"
    for s in range(cfg.ple_shards):
        t[f"{ple}.ngram_embedding.shard_{s}.weight"] = w(100, 128)
    t[f"{ple}.layer_multipliers"] = mx.array([1, 2, 3], dtype=mx.int64)
    t[f"{ple}.ngram_heads_offsets"] = mx.arange(16, dtype=mx.int64)

    names = sorted(t)
    half = len(names) // 2
    path.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for idx, chunk in enumerate((names[:half], names[half:]), start=1):
        fname = f"model-{idx:05d}-of-00002.safetensors"
        mx.save_safetensors(str(path / fname), {k: t[k] for k in chunk})
        weight_map |= dict.fromkeys(chunk, fname)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return DummyQwen4(path=path, tensors=t)


@pytest.fixture
def dummy_qwen4(tmp_path: Path) -> DummyQwen4:
    return _build(tmp_path / "dummy-qwen4")


# --------------------------------------------------------------------------------------
# Toy MoE LM mirroring mlx-lm SwitchGLU / SparseMoeBlock (calibration tests, no mlx_lm)
# --------------------------------------------------------------------------------------
SORT_THRESHOLD = 64  # mlx-lm SwitchGLU sorts tokens by expert when indices.size >= 64


def gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    flat = indices.flatten()
    order = mx.argsort(flat)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], flat[order], inv_order


def scatter_unsort(x: mx.array, inv_order: mx.array, shape: tuple[int, ...]) -> mx.array:
    return mx.unflatten(x[inv_order], 0, shape)


class ToySwitchLinear(nn.Module):
    def __init__(self, weight: mx.array) -> None:
        super().__init__()
        self.weight = weight  # [E, d_out, d_in]

    def __call__(self, x: mx.array, idx: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_mm(
            x, self.weight.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices
        )


class ToySwiGLU(nn.Module):
    def __call__(self, x_up: mx.array, x_gate: mx.array) -> mx.array:
        return nn.silu(x_gate) * x_up


class ToySwitchGLU(nn.Module):
    def __init__(self, gate: mx.array, up: mx.array, down: mx.array) -> None:
        super().__init__()
        self.gate_proj, self.up_proj = ToySwitchLinear(gate), ToySwitchLinear(up)
        self.down_proj = ToySwitchLinear(down)
        self.activation = ToySwiGLU()

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= SORT_THRESHOLD
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = gather_sort(x, indices)
        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        y = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)
        if inv_order is not None:
            y = scatter_unsort(y, inv_order, tuple(indices.shape))
        return y.squeeze(-2)


class ToyMoEBlock(nn.Module):
    def __init__(self, router: mx.array, switch: ToySwitchGLU, top_k: int) -> None:
        super().__init__()
        self.gate = nn.Linear(router.shape[1], router.shape[0], bias=False)
        self.gate.weight = router
        self.switch_mlp: Any = switch  # swapped for RotatedSwitchGLU / hooks in tests
        self.top_k = top_k
        self.norm_topk_prob = True

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        k = self.top_k
        inds = mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(probs, inds, axis=-1)
        return inds, scores / scores.sum(axis=-1, keepdims=True)

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.route(x)
        y = self.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2)


class ToyLayer(nn.Module):
    def __init__(self, mlp: ToyMoEBlock) -> None:
        super().__init__()
        self.mlp = mlp

    def __call__(self, h: mx.array) -> mx.array:
        return h + self.mlp(h)


class ToyInner(nn.Module):
    def __init__(self, layers: list[ToyLayer]) -> None:
        super().__init__()
        self.layers = layers


class ToyMoELM(nn.Module):
    """``embed -> ill-conditioned mix -> [h + MoE(h)] * L``; ``layers`` alias like qwen4_exp."""

    def __init__(self, embed: mx.array, mix: mx.array, layers: list[ToyLayer]) -> None:
        super().__init__()
        self.embed = embed
        self.mix = mix
        self.model = ToyInner(layers)

    @property
    def layers(self) -> list[ToyLayer]:
        return self.model.layers

    def inputs(self, toks: mx.array) -> mx.array:
        return self.embed[toks] @ self.mix

    def __call__(self, toks: mx.array) -> mx.array:
        h = self.inputs(toks)
        for layer in self.model.layers:
            h = layer(h)
        return h @ self.embed.T


class ToyTokenizer:
    vocab = 256
    eos_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [1 + ord(c) % (self.vocab - 1) for c in text]


def ill_conditioned_mix(d: int, seed: int) -> np.ndarray:
    """Low-rank-dominated spectrum (1e1 .. 1e-2) plus a few x8 outlier channels."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mix = q * np.logspace(1, -2, d)[None, :] @ q.T
    mix[:, rng.choice(d, 3, replace=False)] *= 8.0
    return mix / np.sqrt(d)


def toy_moe_lm(
    *,
    hidden: int = 64,
    d_mid: int = 32,
    experts: int = 8,
    top_k: int = 2,
    layers: int = 2,
    vocab: int = 256,
    seed: int = 0,
    weights: dict[str, mx.array] | None = None,
) -> ToyMoELM:
    """Random toy, or (``weights`` = ``DummyQwen4.tensors``) the dummy checkpoint's MoE."""
    rng = np.random.default_rng(seed)

    def f32(a: np.ndarray) -> mx.array:
        return mx.array(a.astype(np.float32))

    blocks: list[ToyLayer] = []
    for i in range(layers):
        if weights is not None:
            p = f"{LM}.layers.{i}.mlp"
            gu = weights[f"{p}.experts.gate_up_proj"].astype(mx.float32)
            gate, up = gu[:, :d_mid], gu[:, d_mid:]
            down = weights[f"{p}.experts.down_proj"].astype(mx.float32)
            router = weights[f"{p}.gate.weight"].astype(mx.float32)
        else:
            gate = f32(rng.normal(size=(experts, d_mid, hidden)) / np.sqrt(hidden))
            up = f32(rng.normal(size=(experts, d_mid, hidden)) / np.sqrt(hidden))
            down = f32(rng.normal(size=(experts, hidden, d_mid)) / np.sqrt(d_mid))
            router = f32(rng.normal(size=(experts, hidden)))
        blocks.append(ToyLayer(ToyMoEBlock(router, ToySwitchGLU(gate, up, down), top_k)))
    embed = f32(rng.normal(size=(vocab, hidden)))
    model = ToyMoELM(embed, f32(ill_conditioned_mix(hidden, seed + 1)), blocks)
    mx.eval(model.parameters())
    return model


def toy_loader(model: nn.Module) -> Callable[..., tuple[nn.Module, dict[str, float]]]:
    def load(_path: Path, *, rotated: bool = False) -> tuple[nn.Module, dict[str, float]]:
        assert not rotated, "calibration must load the UNROTATED model"
        return model, {"active_mem_gib": 0.0, "load_sec": 0.0}

    return load


def calib_lines(n_docs: int = 60, seed: int = 0) -> list[str]:
    """Synthetic JSONL calibration docs (JA / EN / code), disjoint from EVAL_PASSAGES."""
    rng = np.random.default_rng(seed)
    ja = list("春夏秋冬山川海空雨雪風花鳥月星光森林道町駅本学校電車時間言葉文化歴史研究")
    en = ["alpha", "bravo", "river", "stone", "cloud", "signal", "vector", "harbor", "copper"]
    code = ["x = y + 1", "for i in range(n):", "    total += i", "return total", "if a > b:"]
    lines: list[str] = []
    for i in range(n_docs):
        kind = ("ja", "en", "code")[i % 3]
        if kind == "ja":
            text = "".join(rng.choice(ja, 400)) + "。"
        elif kind == "en":
            text = " ".join(rng.choice(en, 80)) + "."
        else:
            text = "\n".join(rng.choice(code, 40))
        lines.append(json.dumps({"text": text, "domain": kind}, ensure_ascii=False))
    return lines
