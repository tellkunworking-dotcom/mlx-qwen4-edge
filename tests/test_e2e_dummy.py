"""Dummy Qwen4 E2E: streaming quantization -> manifest verification -> RotatedMoEBlock inference."""

from __future__ import annotations

import logging
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from conftest import FP32_ATOL_CPU, FP32_ATOL_GPU_NAX, LM, DummyQwen4, gpu_is_default

from mlx_qwen4_edge.config import QuantPolicy, RotationConfig, ScaleDType, TensorCategory
from mlx_qwen4_edge.quant import convert_model, verify_output
from mlx_qwen4_edge.rotation import wht
from mlx_qwen4_edge.runtime import RotatedMoEBlock, load_quantized_weights
from mlx_qwen4_edge.streaming import GIB, RSSGuard

C = TensorCategory
logger = logging.getLogger(__name__)


def _np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _dense_moe(
    x: np.ndarray, router: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 reference: softmax router -> Top-K -> SwiGLU experts (unrotated)."""
    logits = x @ router.T
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    inds = np.argsort(-probs, axis=-1)[..., :k]
    out = np.zeros_like(x)
    for t in np.ndindex(x.shape[:-1]):
        sel = inds[t]
        w = probs[t][sel] / probs[t][sel].sum()
        for e, we in zip(sel, w, strict=True):
            g, u = x[t] @ gate[e].T, x[t] @ up[e].T
            out[t] += we * ((g / (1 + np.exp(-g)) * u) @ down[e].T)
    return out, np.sort(inds, axis=-1)


def _dequant(weights: dict[str, mx.array], stem: str, bits: int, group_size: int) -> mx.array:
    return mx.dequantize(
        weights[f"{stem}.weight"],
        weights[f"{stem}.scales"],
        weights[f"{stem}.biases"],
        group_size=group_size,
        bits=bits,
    )


@pytest.mark.parametrize("scale_dtype", ["float32", "bfloat16"])
def test_dummy_qwen4_end_to_end(
    dummy_qwen4: DummyQwen4,
    tmp_path: Path,
    scale_dtype: ScaleDType,
) -> None:
    m = dummy_qwen4
    out = tmp_path / "quantized"
    guard = RSSGuard()
    policy = QuantPolicy.p0_1_default(group_size=32)  # d_mid = 32 in the dummy
    policy = policy.model_copy(update={"scale_dtype": scale_dtype})
    manifest = convert_model(
        m.path,
        out,
        policy=policy,
        rotation=RotationConfig(hidden_size=m.hidden, moe_intermediate_size=m.moe_intermediate),
        guard=guard,
        max_shard_bytes=64 * 1024,
    )

    # --- manifest / output verification -------------------------------------------------
    assert verify_output(out) == []
    experts = manifest.records_for(C.MOE_ROUTED_EXPERTS)
    assert len(experts) == 2 * m.layers
    assert all(r.bits == 3 and r.rotation in ("wht_in", "wht_mid") for r in experts)
    ple = manifest.records_for(C.PLE_TABLE)
    assert len(ple) == m.ple_shards and all(r.bits == 3 and r.rotation == "none" for r in ple)
    assert all(r.action == "keep" for r in manifest.records_for(C.MOE_ROUTER))
    for cat in (C.LINEAR_ATTN_GDN, C.SPARSE_ATTN_QSA, C.MOE_SHARED_EXPERT, C.EMBED_AND_LM_HEAD):
        assert {r.bits for r in manifest.records_for(cat) if r.action == "quantize"} == {8}
    conv = next(r for r in manifest.records if r.source_name.endswith("conv1d.weight"))
    assert conv.action == "keep"  # [192, 1, 4]: not group-divisible -> original kept
    assert all(not r.outputs for r in manifest.records_for(C.VISION))
    meta = [r for r in manifest.records if r.source_dtype == "I64"]
    assert len(meta) == 2 and all(r.action == "keep" for r in meta)

    weights = load_quantized_weights(out)
    assert weights[f"{LM}.layers.0.mlp.gate.weight"].dtype == mx.bfloat16
    assert mx.array_equal(
        weights[f"{LM}.layers.0.mlp.gate.weight"], m.tensors[f"{LM}.layers.0.mlp.gate.weight"]
    ).item()
    assert not any(k.startswith("model.visual") for k in weights)

    # --- RotatedMoEBlock inference --------------------------------------------------------
    x = mx.random.normal((2, 3, m.hidden), key=mx.random.key(99))
    xn = _np(x)
    for layer in range(m.layers):
        prefix = f"{LM}.layers.{layer}"
        block = RotatedMoEBlock.from_quantized(weights, manifest, prefix, top_k=m.top_k)
        y = block(x)
        mx.eval(y)
        assert y.shape == x.shape and y.dtype == x.dtype
        router = _np(m.tensors[f"{prefix}.mlp.gate.weight"])

        # (a) Rotation plumbing is exact: un-rotate the dequantized weights (W = W' H, since
        #     H is a symmetric involution) and run an unrotated float64 reference.
        #     gather_qmm computes in the scales' dtype, so BF16 scales add BF16 rounding of x.
        stem = f"{prefix}.mlp.experts"
        gate_dq = _np(wht(_dequant(weights, f"{stem}.gate_proj", 3, 32)))
        up_dq = _np(wht(_dequant(weights, f"{stem}.up_proj", 3, 32)))
        down_dq = _np(wht(_dequant(weights, f"{stem}.down_proj", 3, 32)))
        ref_dq, ref_inds = _dense_moe(xn, router, gate_dq, up_dq, down_dq, m.top_k)
        if scale_dtype == "float32":
            # CPU default: strict IEEE FP32. GPU default (M5 Pro NAX runs gather_qmm at ~TF32):
            # bounded at 5e-3 AND the very same block re-run on the CPU stream must stay < 1e-4,
            # so rotation-plumbing bugs are still caught at full precision on every host.
            err = np.abs(_np(y) - ref_dq).max()
            if gpu_is_default():
                assert err < FP32_ATOL_GPU_NAX, f"GPU NAX error {err:.3e}"
                with mx.stream(mx.cpu):
                    y_cpu = block(x)
                    mx.eval(y_cpu)
                assert np.abs(_np(y_cpu) - ref_dq).max() < FP32_ATOL_CPU
            else:
                assert err < FP32_ATOL_CPU
        else:
            assert np.linalg.norm(_np(y) - ref_dq) / np.linalg.norm(ref_dq) < 3e-2

        # Router is untouched -> identical expert selection.
        inds, _ = block.route(x)
        np.testing.assert_array_equal(np.sort(np.array(inds), axis=-1), ref_inds)

        # (b) 3-bit quality vs the original BF16 weights.
        gu = _np(m.tensors[f"{stem}.gate_up_proj"])
        gate, up = gu[:, : m.moe_intermediate], gu[:, m.moe_intermediate :]
        down = _np(m.tensors[f"{stem}.down_proj"])
        ref, _ = _dense_moe(xn, router, gate, up, down, m.top_k)
        rel = np.linalg.norm(_np(y) - ref) / np.linalg.norm(ref)
        print(f"[{scale_dtype}] layer {layer}: 3-bit WHT relative output error {rel:.4f}")
        assert rel < 0.35

    peak = manifest.peak_rss_bytes or 0
    logger.info("dummy E2E peak RSS: %.3f GiB", peak / GIB)
    print(f"dummy E2E peak RSS: {peak / GIB:.3f} GiB")
    assert 0 < peak < 14 * GIB and peak == guard.peak_bytes
