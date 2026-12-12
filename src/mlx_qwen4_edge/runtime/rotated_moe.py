"""Mac inference wrapper for WHT-rotated, affine-quantized routed experts (math-foundations §1-3).

Forward of one MoE block (routed experts only; the shared expert is a separate 8-bit MLP):

1. Router on the UNROTATED input (BF16 router weights are stored verbatim), computed in
   FP32 as in mlx-lm: ``p = softmax(fp32(x) W_r^T)``, Top-K indices / weights.
2. ``x~ = x R_in`` computed ONCE and shared by every selected expert.
3. ``h_e = SiLU(x~ W'_gate,e^T) * (x~ W'_up,e^T)``           (``mx.gather_qmm``)
4. ``y_e = (h_e R_mid) W'_down,e^T``                          (``mx.gather_qmm``)
5. ``y = sum_k p_k y_k``.

Because ``W' = W R`` and ``R^T R = I``, steps 2-4 equal the unrotated expert MLP before
quantization. Attention is NOT implemented here: model code must use
``mx.fast.scaled_dot_product_attention`` (see ``runtime.attention``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_qwen4_edge.config import QuantManifest, TensorQuantRecord
from mlx_qwen4_edge.inspect_model import list_shards
from mlx_qwen4_edge.rotation.hadamard import rotate_activation


class RotatedSwitchLinear(nn.Module):
    """Stacked quantized expert linear; optionally applies the WHT to its own input."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int,
        rotate_input: bool = False,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size
        self.rotate_input = rotate_input

    @property
    def num_experts(self) -> int:
        return int(self.weight.shape[0])

    @property
    def input_dims(self) -> int:
        return int(self.scales.shape[-1]) * self.group_size

    @classmethod
    def from_weights(
        cls,
        weights: Mapping[str, mx.array],
        stem: str,
        *,
        bits: int,
        group_size: int,
        rotate_input: bool = False,
    ) -> RotatedSwitchLinear:
        return cls(
            weights[f"{stem}.weight"],
            weights[f"{stem}.scales"],
            weights[f"{stem}.biases"],
            bits=bits,
            group_size=group_size,
            rotate_input=rotate_input,
        )

    def __call__(self, x: mx.array, indices: mx.array, *, sorted_indices: bool = False) -> mx.array:
        if self.rotate_input:
            x = rotate_activation(x)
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


class RotatedMoEBlock(nn.Module):
    def __init__(
        self,
        router_weight: mx.array,
        gate_proj: RotatedSwitchLinear,
        up_proj: RotatedSwitchLinear,
        down_proj: RotatedSwitchLinear,
        *,
        top_k: int,
        rotate_in: bool = True,
        norm_topk_prob: bool = True,
    ) -> None:
        super().__init__()
        if gate_proj.rotate_input or up_proj.rotate_input:
            raise ValueError("R_in is applied once by the block, not per gate/up projection")
        if not 0 < top_k <= gate_proj.num_experts:
            raise ValueError(f"top_k={top_k} out of range for {gate_proj.num_experts} experts")
        self.router_weight = router_weight
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.top_k = top_k
        self.rotate_in = rotate_in
        self.norm_topk_prob = norm_topk_prob

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Top-K expert indices and weights from the unrotated input.

        Mirrors mlx-lm ``SparseMoeBlock``: the router matmul itself runs in FP32
        (``x.astype(float32) @ W_r^T``; BF16 ``W_r`` is promoted), so BF16 activations do
        not round the logits before softmax / Top-K / renormalisation.
        """
        logits = x.astype(mx.float32) @ self.router_weight.T
        probs = mx.softmax(logits, axis=-1)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        return inds, scores

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.route(x)
        x_in = rotate_activation(x) if self.rotate_in else x  # once, shared by Top-K
        xe = mx.expand_dims(x_in, (-2, -3))  # [..., 1, 1, d]
        h = nn.silu(self.gate_proj(xe, inds)) * self.up_proj(xe, inds)  # [..., k, 1, d_mid]
        y = self.down_proj(h, inds).squeeze(-2)  # R_mid inside down_proj -> [..., k, d]
        return mx.sum(y * scores[..., None].astype(y.dtype), axis=-2).astype(x.dtype)

    @classmethod
    def from_quantized(
        cls,
        weights: Mapping[str, mx.array],
        manifest: QuantManifest,
        layer_prefix: str,
        *,
        top_k: int,
    ) -> RotatedMoEBlock:
        """Build a block for ``<layer_prefix>.mlp`` from converted weights + manifest."""
        experts = f"{layer_prefix}.mlp.experts"
        records = {r.source_name: r for r in manifest.records}
        gate_up = _quantized(records, f"{experts}.gate_up_proj")
        down = _quantized(records, f"{experts}.down_proj")

        def linear(proj: str, rec: TensorQuantRecord, rotate: bool) -> RotatedSwitchLinear:
            assert rec.bits is not None and rec.group_size is not None
            return RotatedSwitchLinear.from_weights(
                weights,
                f"{experts}.{proj}",
                bits=rec.bits,
                group_size=rec.group_size,
                rotate_input=rotate,
            )

        return cls(
            weights[f"{layer_prefix}.mlp.gate.weight"],
            linear("gate_proj", gate_up, False),
            linear("up_proj", gate_up, False),
            linear("down_proj", down, down.rotation == "wht_mid"),
            top_k=top_k,
            rotate_in=gate_up.rotation == "wht_in",
        )


def _quantized(records: Mapping[str, TensorQuantRecord], name: str) -> TensorQuantRecord:
    rec = records.get(name)
    if rec is None or rec.action != "quantize":
        raise KeyError(f"{name} is not a quantized tensor in the manifest")
    return rec


def load_quantized_weights(out_dir: Path) -> dict[str, mx.array]:
    """Load every converted shard (Mac runtime / small dummy models only, never on CT 109)."""
    weights: dict[str, mx.array] = {}
    for shard in list_shards(out_dir):
        loaded = mx.load(str(shard))
        assert isinstance(loaded, dict)
        weights.update(loaded)
    return weights
