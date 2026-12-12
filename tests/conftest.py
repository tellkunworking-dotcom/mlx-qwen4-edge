"""Small dummy Qwen4-35B-A3B-shaped checkpoint (hidden=64, moe_intermediate=32, 8 experts)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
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


def assert_cpu_strict_and_gpu_nax(max_err: Callable[[], float], what: str) -> None:
    """Run ``max_err`` on the CPU stream (``< 1e-4``) and, if GPU is default, on GPU (``< 5e-3``).

    ``max_err`` must build AND evaluate its graph inside the call so the active stream applies.
    """
    with mx.stream(mx.cpu):
        cpu_err = max_err()
    assert cpu_err < FP32_ATOL_CPU, f"{what}: CPU FP32 error {cpu_err:.3e} >= {FP32_ATOL_CPU}"
    if gpu_is_default():
        gpu_err = max_err()
        assert gpu_err < FP32_ATOL_GPU_NAX, (
            f"{what}: GPU error {gpu_err:.3e} >= {FP32_ATOL_GPU_NAX} (NAX TF32 bound)"
        )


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
