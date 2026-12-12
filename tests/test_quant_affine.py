"""Affine quantizer bounds, mixed-precision decisions, streaming pipeline and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen4_edge.cli import main
from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, RotationConfig, TensorCategory
from mlx_qwen4_edge.inspect_model import TensorInfo, classify_tensor
from mlx_qwen4_edge.quant import (
    MANIFEST_FILE,
    convert_model,
    decide,
    dequantize_affine,
    quantize_affine,
    verify_output,
)
from mlx_qwen4_edge.rotation import rotate_activation, rotate_weight

LM = "model.language_model"
C = TensorCategory


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _info(name: str, shape: tuple[int, ...], dtype: str = "BF16") -> TensorInfo:
    numel = int(np.prod(shape))
    return TensorInfo(
        name=name,
        dtype=dtype,
        shape=shape,
        data_offsets=(0, numel * 2),
        category=classify_tensor(name),
    )


@pytest.mark.parametrize("bits", [3, 8])
def test_affine_error_within_one_step(bits: int) -> None:
    """Per group, |w - deq(q(w))| <= s_G = (max - min) / (2^b - 1)  (math-foundations §1-1).

    MLX snaps its grid (stored scale < s_G, bias = group min), so the bound is one full step
    rather than the textbook half step; measured worst case 0.875 (3-bit) / 0.996 (8-bit).
    """
    w = mx.random.normal((16, 256), key=mx.random.key(bits))
    qt = quantize_affine(w, bits=bits, group_size=64, scale_dtype="float32")
    assert qt.weight.dtype == mx.uint32 and qt.weight.shape == (16, 256 * bits // 32)
    assert qt.scales.shape == (16, 256 // 64)
    groups = _np(w).reshape(16, 4, 64)
    err = np.abs(_np(dequantize_affine(qt)).reshape(16, 4, 64) - groups).max(-1)
    step = (groups.max(-1) - groups.min(-1)) / (2**bits - 1)
    assert np.all(err <= step * 1.001)


def test_scale_dtype_and_divisibility() -> None:
    qt = quantize_affine(mx.zeros((4, 64)), bits=3, group_size=64)
    assert qt.scales.dtype == mx.bfloat16 and qt.biases.dtype == mx.bfloat16
    with pytest.raises(ValueError, match="divisible|last dim"):
        quantize_affine(mx.zeros((4, 96)), bits=3, group_size=64)


def test_wht_reduces_3bit_error_on_outlier_weights() -> None:
    """math-foundations §1-1: spikes stretch s_G; WHT spreads them and shrinks the error."""
    d, d_out, t = 512, 128, 32
    kw, ko, kx = mx.random.split(mx.random.key(7), 3)
    w = mx.random.normal((d_out, d), key=kw) / np.sqrt(d)
    spikes = (mx.random.uniform(shape=(d_out, d), key=ko) < 0.004).astype(mx.float32) * 0.8
    w = w + spikes
    x = mx.random.normal((t, d), key=kx)
    ref = _np(x @ w.T)

    plain = dequantize_affine(quantize_affine(w, bits=3, group_size=64))
    rotated = dequantize_affine(quantize_affine(rotate_weight(w), bits=3, group_size=64))
    err_plain = np.linalg.norm(_np(x @ plain.T) - ref)
    err_wht = np.linalg.norm(_np(rotate_activation(x) @ rotated.T) - ref)
    assert err_wht < 0.7 * err_plain, (err_wht, err_plain)


def test_mixed_precision_decisions() -> None:
    p = QuantPolicy()
    experts = decide(_info(f"{LM}.layers.0.mlp.experts.down_proj", (8, 2048, 512)), p)
    assert (experts.action, experts.bits, experts.rotate) == ("quantize", 3, True)
    ple_name = f"{LM}.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight"
    ple = decide(_info(ple_name, (100, 128)), p)
    assert (ple.action, ple.bits, ple.rotate) == ("quantize", 3, False)
    assert decide(_info(f"{LM}.layers.0.mlp.gate.weight", (256, 2048)), p).action == "keep"
    assert decide(_info(f"{LM}.layers.4.linear_attn.out_proj.weight", (2048, 4096)), p).bits == 8
    assert decide(_info("model.visual.blocks.0.attn.qkv.weight", (96, 64)), p).action == "skip"
    meta = decide(_info(f"{LM}.layers.1.ple.ple_embedding.ngram_heads_offsets", (16,), "I64"), p)
    assert meta.action == "keep" and meta.note and "non-float" in meta.note
    norm = decide(_info(f"{LM}.layers.3.self_attn.q_norm.weight", (256, 64)), p)
    assert norm.action == "keep"
    conv = decide(_info(f"{LM}.layers.0.linear_attn.conv1d.weight", (8192, 1, 4)), p)
    assert conv.action == "keep" and conv.note and "divisible" in conv.note
    with pytest.raises(ValueError, match="cannot be quantized"):
        decide(_info(f"{LM}.layers.0.mlp.experts.down_proj", (8, 64, 48)), p)


def _write_tiny_model(model_dir: Path) -> None:
    k = mx.random.split(mx.random.key(0), 5)

    def rnd(shape: tuple[int, ...], i: int) -> mx.array:
        return mx.random.normal(shape, key=k[i]).astype(mx.bfloat16)

    tensors = {
        f"{LM}.layers.0.mlp.experts.gate_up_proj": rnd((4, 64, 64), 0),
        f"{LM}.layers.0.mlp.experts.down_proj": rnd((4, 64, 32), 1),
        f"{LM}.layers.0.mlp.gate.weight": rnd((4, 64), 2),
        f"{LM}.layers.0.input_layernorm.weight": mx.ones((64,), dtype=mx.bfloat16),
        f"{LM}.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": rnd((10, 128), 3),
        f"{LM}.layers.1.ple.ple_embedding.layer_multipliers": mx.array([1, 2, 3], dtype=mx.int64),
        f"{LM}.layers.0.linear_attn.out_proj.weight": rnd((64, 64), 4),
        "model.visual.blocks.0.attn.qkv.weight": mx.zeros((96, 64), dtype=mx.bfloat16),
    }
    model_dir.mkdir()
    mx.save_safetensors(str(model_dir / "model.safetensors"), tensors)


def test_convert_model_manifest_and_verify(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    _write_tiny_model(src)
    rot = RotationConfig(hidden_size=64, moe_intermediate_size=32)
    m = convert_model(src, out, policy=QuantPolicy.p0_1_default(group_size=32), rotation=rot)

    by_name = {r.source_name: r for r in m.records}
    gu = by_name[f"{LM}.layers.0.mlp.experts.gate_up_proj"]
    assert gu.rotation == "wht_in" and gu.bits == 3
    assert f"{LM}.layers.0.mlp.experts.gate_proj.weight" in gu.outputs
    assert f"{LM}.layers.0.mlp.experts.up_proj.scales" in gu.outputs
    assert by_name[f"{LM}.layers.0.mlp.experts.down_proj"].rotation == "wht_mid"
    assert by_name[f"{LM}.layers.0.mlp.gate.weight"].action == "keep"
    assert by_name["model.visual.blocks.0.attn.qkv.weight"].outputs == {}
    assert m.records_for(C.PLE_TABLE)[0].rotation == "none"
    assert m.peak_rss_bytes and m.peak_rss_bytes > 0

    assert verify_output(out) == []
    again = QuantManifest.model_validate_json((out / MANIFEST_FILE).read_text())
    assert again.records == m.records

    # Tampering is detected: drop the router from the manifest -> orphan output.
    again.records = [r for r in again.records if r.category != C.MOE_ROUTER]
    (out / MANIFEST_FILE).write_text(again.model_dump_json())
    assert any("orphan" in p for p in verify_output(out))


def test_cli_inspect_quantize_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    _write_tiny_model(src)
    assert main(["inspect", str(src)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ple_shards"] == 1 and "moe_routed_experts" in report["categories"]
    args = ["quantize", str(src), str(out), "--group-size", "32"]
    args += ["--hidden-size", "64", "--moe-intermediate-size", "32"]
    assert main(args) == 0
    assert "peak RSS" in capsys.readouterr().out
    assert main(["verify", str(out)]) == 0
    assert "verify: OK" in capsys.readouterr().out
