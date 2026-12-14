"""Zero-sync Tiered Bucket ``SwitchLinear`` for mixed 2/3/4-bit routed experts (ADR-002 §3).

``mx.gather_qmm`` accepts ONE ``bits`` per weight tensor, so the experts of a projection are
regrouped into at most 3 buckets (``bucket_{b}bit``, ascending original expert order) plus
``bucket_id[E]`` / ``local_idx[E]`` (``alloc.build_bucket_mapping``). Per call, every
statically non-empty bucket runs one ``gather_qmm`` on ``local_idx[indices]`` (out-of-bucket
slots read local row 0) and is masked with ``bucket_id[indices] == slot``; the masked outputs
are summed. Nothing in ``__call__`` reads array values on the host: no ``.item()``, no
``bool()`` / ``int()``, no NumPy, no ``mx.eval`` and no data-dependent Python branching, so
decode/prefill graphs stay fully lazy (GPU-CPU sync free; verified with ``mx.compile``).

Both mlx-lm ``SwitchGLU`` call shapes are supported:
* decode  ``sorted_indices=False``: ``x [..., 1, 1, d_in]``, ``indices [..., k]``
* prefill ``sorted_indices=True``:  ``x [N*k, 1, d_in]``, ``indices [N*k]`` (sorted by
  global expert id). Masking breaks the order of local ids, so each bucket re-sorts with
  ``argsort`` on device and un-permutes its output.

P2-1: on a Metal GPU, Decode calls (``sorted_indices=False``, ``T == 1``) of ``{3,4}`` /
``{2,3,4}``-bit / g64 modules dispatch ONE fused ``mx.fast.metal_kernel`` instead
(``fused_tiered_moe``); every other case (Prefill, CPU stream, CT 109) runs the path below.
"""

from __future__ import annotations

from collections.abc import Mapping

import mlx.core as mx
import mlx.nn as nn

from mlx_qwen4_edge.runtime.fused_tiered_moe import can_use_fused_metal, fused_tiered_gather_qmv


def bucket_name(bits: int) -> str:
    return f"bucket_{bits}bit"


class QuantizedBucketLinear(nn.Module):
    """``E_b`` stacked affine-quantized experts of ONE bit width (pure MLX)."""

    def __init__(
        self,
        num_experts: int,
        input_dims: int,
        output_dims: int,
        *,
        bits: int,
        group_size: int,
        scale_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        if (input_dims * bits) % 32 or input_dims % group_size:
            raise ValueError(f"input_dims={input_dims} incompatible with {bits}bit/g{group_size}")
        self.weight = mx.zeros((num_experts, output_dims, input_dims * bits // 32), mx.uint32)
        self.scales = mx.zeros((num_experts, output_dims, input_dims // group_size), scale_dtype)
        self.biases = mx.zeros((num_experts, output_dims, input_dims // group_size), scale_dtype)
        self.bits = bits
        self.group_size = group_size

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            sorted_indices=sorted_indices,
        )


class TieredBucketSwitchLinear(nn.Module):
    """Drop-in for ``QuantizedSwitchLinear`` with per-expert 2/3/4-bit buckets."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        bucket_specs: Mapping[int, tuple[int, int]],
        scale_dtype: mx.Dtype = mx.bfloat16,
        *,
        use_fused_metal: bool = True,
    ) -> None:
        """``bucket_specs``: ``bits -> (count_e, group_size)``; empty buckets are dropped.

        ``use_fused_metal=False`` pins the pure-MLX path even for Metal Decode (A/B parity).
        """
        super().__init__()
        active = tuple(sorted(b for b, (count, _) in bucket_specs.items() if count > 0))
        if not active:
            raise ValueError("at least one non-empty bucket is required")
        total = sum(bucket_specs[b][0] for b in active)
        if total != num_experts:
            raise ValueError(f"bucket sizes sum to {total} != num_experts {num_experts}")
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.num_experts = num_experts
        self._active_bits = active
        self.use_fused_metal = use_fused_metal
        for b in active:
            count, group_size = bucket_specs[b]
            setattr(
                self,
                bucket_name(b),
                QuantizedBucketLinear(
                    count,
                    input_dims,
                    output_dims,
                    bits=b,
                    group_size=group_size,
                    scale_dtype=scale_dtype,
                ),
            )
        self.bucket_id = mx.zeros((num_experts,), mx.uint32)
        self.local_idx = mx.zeros((num_experts,), mx.uint32)

    @property
    def active_bits(self) -> tuple[int, ...]:
        return self._active_bits

    def _bucket(self, bits: int) -> QuantizedBucketLinear:
        module: QuantizedBucketLinear = self[bucket_name(bits)]
        return module

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        # HARD GUARDRAIL: no host reads of array values in here (see module docstring).
        # The fused predicate reads static shapes / dtypes / device only (Gate 1 Guard 1).
        if self.use_fused_metal and can_use_fused_metal(self, x, indices, sorted_indices):
            return fused_tiered_gather_qmv(self, x, indices)
        if len(self._active_bits) == 1:
            bucket = self._bucket(self._active_bits[0])
            return bucket(x, self.local_idx[indices], sorted_indices=sorted_indices)
        b_ids = self.bucket_id[indices]
        l_ids = self.local_idx[indices]
        zeros = mx.zeros_like(l_ids)
        out: mx.array | None = None
        for slot, bits in enumerate(self._active_bits):
            mask = b_ids == slot
            li = mx.where(mask, l_ids, zeros)
            bucket = self._bucket(bits)
            if sorted_indices:
                order = mx.argsort(li)
                inv = mx.argsort(order)
                y = bucket(x[order], li[order], sorted_indices=True)[inv]
            else:
                y = bucket(x, li, sorted_indices=False)
            y = mx.where(mask[..., None, None], y, mx.zeros_like(y))
            out = y if out is None else out + y
        assert out is not None
        return out


def tiered_specs_from_weights(
    stem: str, input_dims: int, weights: Mapping[str, mx.array]
) -> tuple[dict[int, tuple[int, int]], int, int, mx.Dtype]:
    """``(bucket_specs, num_experts, output_dims, scale_dtype)`` for tiered tensors at ``stem``.

    ``weight [E_b, d_out, d_in * b / 32]`` and ``scales [E_b, d_out, d_in / g]`` give exact
    ``b`` and ``g`` once ``d_in`` is known.
    """
    bucket_id = weights[f"{stem}.bucket_id"]
    num_experts = int(bucket_id.shape[0])
    specs: dict[int, tuple[int, int]] = {}
    out_dims: set[int] = set()
    dtypes: set[mx.Dtype] = set()
    for bits in range(1, 9):
        w = weights.get(f"{stem}.{bucket_name(bits)}.weight")
        if w is None:
            continue
        s = weights[f"{stem}.{bucket_name(bits)}.scales"]
        packed_cols, n_groups = int(w.shape[-1]), int(s.shape[-1])
        if packed_cols * 32 != input_dims * bits or input_dims % n_groups:
            raise ValueError(f"{stem}.{bucket_name(bits)}: shapes inconsistent with d_in")
        if w.shape[:-1] != s.shape[:-1]:
            raise ValueError(f"{stem}.{bucket_name(bits)}: weight/scales batch mismatch")
        specs[bits] = (int(w.shape[0]), input_dims // n_groups)
        out_dims.add(int(w.shape[-2]))
        dtypes.add(s.dtype)
    if not specs or len(out_dims) != 1 or len(dtypes) != 1:
        raise ValueError(f"{stem}: no / inconsistent bucket tensors")
    if sum(c for c, _ in specs.values()) != num_experts:
        raise ValueError(f"{stem}: bucket sizes do not sum to {num_experts}")
    return specs, num_experts, out_dims.pop(), dtypes.pop()


def tiered_from_weights(
    stem: str,
    input_dims: int,
    weights: Mapping[str, mx.array],
    *,
    use_fused_metal: bool = True,
) -> TieredBucketSwitchLinear:
    """Build AND fill a ``TieredBucketSwitchLinear`` from converted tensors (CT 109 / tests)."""
    specs, n, d_out, sd = tiered_specs_from_weights(stem, input_dims, weights)
    module = TieredBucketSwitchLinear(
        input_dims, d_out, n, specs, sd, use_fused_metal=use_fused_metal
    )
    prefix = f"{stem}."
    items = [(k[len(prefix) :], v) for k, v in weights.items() if k.startswith(prefix)]
    module.load_weights(items, strict=True)
    return module
