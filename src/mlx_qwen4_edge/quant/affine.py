"""``mx.quantize(mode="affine")`` wrapper and per-tensor mixed-precision decisions.

Affine group quantization (math-foundations §1-1): for each group ``G`` of ``group_size``
consecutive input-axis elements, ``s_G = (max - min) / (2^b - 1)`` and
``w ~= s_G * q + bias_G`` with ``q in [0, 2^b - 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from mlx_qwen4_edge.config import Action, QuantPolicy, ScaleDType, TensorCategory
from mlx_qwen4_edge.inspect_model import TensorInfo

SCALE_DTYPES: dict[ScaleDType, mx.Dtype] = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
}
_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
# Categories whose compression is the point of P0-1: never silently fall back to BF16.
STRICT_CATEGORIES = frozenset({TensorCategory.MOE_ROUTED_EXPERTS, TensorCategory.PLE_TABLE})


@dataclass(frozen=True)
class QuantizedTensor:
    weight: mx.array  # packed uint32
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int

    def outputs(self, packed_key: str) -> dict[str, mx.array]:
        """mlx-lm style keys: ``<stem>.weight`` (packed), ``<stem>.scales``, ``<stem>.biases``."""
        stem = packed_key.removesuffix(".weight")
        return {
            packed_key: self.weight,
            f"{stem}.scales": self.scales,
            f"{stem}.biases": self.biases,
        }


def quantize_affine(
    w: mx.array, *, bits: int, group_size: int, scale_dtype: ScaleDType = "bfloat16"
) -> QuantizedTensor:
    if w.ndim < 2 or w.shape[-1] % group_size:
        raise ValueError(
            f"affine quantization needs ndim >= 2 and last dim % {group_size} == 0, "
            f"got shape {tuple(w.shape)}"
        )
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    sd = SCALE_DTYPES[scale_dtype]
    qt = QuantizedTensor(wq, scales.astype(sd), biases.astype(sd), bits, group_size)
    mx.eval(qt.weight, qt.scales, qt.biases)
    return qt


def dequantize_affine(qt: QuantizedTensor, dtype: mx.Dtype = mx.float32) -> mx.array:
    return mx.dequantize(
        qt.weight,
        qt.scales,
        qt.biases,
        group_size=qt.group_size,
        bits=qt.bits,
        mode="affine",
    ).astype(dtype)


@dataclass(frozen=True)
class TensorDecision:
    action: Action
    bits: int | None = None
    group_size: int | None = None
    rotate: bool = False
    note: str | None = None


def decide(info: TensorInfo, policy: QuantPolicy) -> TensorDecision:
    """Apply the category rule, keeping norms / integer meta / non-divisible tensors verbatim."""
    rule = policy.rule_for(info.category)
    if rule.action != "quantize":
        return TensorDecision(action=rule.action)
    assert rule.bits is not None and rule.group_size is not None

    reason: str | None = None
    if info.dtype not in _FLOAT_DTYPES:
        reason = f"non-float dtype {info.dtype}"
    elif len(info.shape) < 2:
        reason = "1-D tensor (norm/bias/scalar)"
    elif any("norm" in part for part in info.name.split(".")[-2:]):  # e.g. q_norm.weight
        reason = "normalization weight"
    elif info.shape[-1] % rule.group_size:
        reason = f"last dim {info.shape[-1]} not divisible by group_size {rule.group_size}"

    if reason is None:
        return TensorDecision("quantize", rule.bits, rule.group_size, rule.rotate)
    if info.category in STRICT_CATEGORIES:
        raise ValueError(f"{info.name} ({info.category}) cannot be quantized: {reason}")
    return TensorDecision(action="keep", note=f"kept original: {reason}")
