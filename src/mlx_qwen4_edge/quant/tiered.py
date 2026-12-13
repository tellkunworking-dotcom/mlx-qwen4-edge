"""Tiered bucket packing for per-expert mixed 2/3/4-bit routed experts (ADR-002 §3).

Output keys for a stacked projection ``<stem>`` with >= 2 distinct bit widths::

    <stem>.bucket_id                     uint32 [E]
    <stem>.local_idx                     uint32 [E]
    <stem>.bucket_{b}bit.weight          uint32 [E_b, d_out, d_in * b / 32]
    <stem>.bucket_{b}bit.{scales,biases} scale_dtype [E_b, d_out, d_in / g]

Experts inside a bucket keep ascending original order (``alloc.build_bucket_mapping``), so
``runtime.tiered_moe.TieredBucketSwitchLinear`` loads them with ``strict=True``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_qwen4_edge.alloc.mckp import build_bucket_mapping
from mlx_qwen4_edge.config import ScaleDType
from mlx_qwen4_edge.quant.affine import SCALE_DTYPES, QuantizedTensor, quantize_affine

ExpertCodes = tuple[np.ndarray, np.ndarray, np.ndarray]  # (packed uint32, scales, biases)


def bucket_stem(stem: str, bits: int) -> str:
    return f"{stem}.bucket_{bits}bit"


@dataclass(frozen=True)
class TieredQuantizedTensor:
    bits_per_expert: tuple[int, ...]
    bucket_id: mx.array
    local_idx: mx.array
    buckets: dict[int, QuantizedTensor]

    @property
    def active_bits(self) -> list[int]:
        return sorted(self.buckets)

    def outputs(self, packed_key: str) -> dict[str, mx.array]:
        stem = packed_key.removesuffix(".weight")
        out = {f"{stem}.bucket_id": self.bucket_id, f"{stem}.local_idx": self.local_idx}
        for b in self.active_bits:
            out |= self.buckets[b].outputs(f"{bucket_stem(stem, b)}.weight")
        return out


def _index_arrays(
    bits_per_expert: Sequence[int],
) -> tuple[mx.array, mx.array, dict[int, list[int]]]:
    m = build_bucket_mapping(bits_per_expert)
    return (
        mx.array(m.bucket_id, dtype=mx.uint32),
        mx.array(m.local_idx, dtype=mx.uint32),
        m.expert_indices_by_bit,
    )


def quantize_tiered_rtn(
    w: mx.array,
    bits_per_expert: Sequence[int],
    *,
    group_size: int,
    scale_dtype: ScaleDType = "bfloat16",
) -> TieredQuantizedTensor:
    """RTN (``mx.quantize``) of stacked ``w [E, d_out, d_in]`` with a bit width per expert."""
    if int(w.shape[0]) != len(bits_per_expert):
        raise ValueError(f"{len(bits_per_expert)} bit widths for {w.shape[0]} experts")
    bucket_id, local_idx, by_bit = _index_arrays(bits_per_expert)
    buckets = {
        b: quantize_affine(
            w[mx.array(idx, dtype=mx.uint32)],
            bits=b,
            group_size=group_size,
            scale_dtype=scale_dtype,
        )
        for b, idx in by_bit.items()
    }
    mx.eval(bucket_id, local_idx)
    return TieredQuantizedTensor(tuple(bits_per_expert), bucket_id, local_idx, buckets)


def tiered_from_codes(
    codes: Sequence[ExpertCodes],
    bits_per_expert: Sequence[int],
    *,
    group_size: int,
    scale_dtype: ScaleDType = "bfloat16",
) -> TieredQuantizedTensor:
    """Group already packed per-expert codes (e.g. from GPTQ) into bit-width buckets."""
    if len(codes) != len(bits_per_expert):
        raise ValueError(f"{len(codes)} experts vs {len(bits_per_expert)} bit widths")
    bucket_id, local_idx, by_bit = _index_arrays(bits_per_expert)
    sd = SCALE_DTYPES[scale_dtype]
    buckets: dict[int, QuantizedTensor] = {}
    for b, idx in by_bit.items():
        qt = QuantizedTensor(
            mx.array(np.stack([codes[e][0] for e in idx])),
            mx.array(np.stack([codes[e][1] for e in idx])).astype(sd),
            mx.array(np.stack([codes[e][2] for e in idx])).astype(sd),
            b,
            group_size,
        )
        mx.eval(qt.weight, qt.scales, qt.biases)
        buckets[b] = qt
    mx.eval(bucket_id, local_idx)
    return TieredQuantizedTensor(tuple(bits_per_expert), bucket_id, local_idx, buckets)
