"""On-device LoRA / RLVR training primitives (Plan 003, Sub-phase P3-2)."""

from mlx_qwen4_edge.training.gated_delta_vjp import (
    CHUNK_SIZE,
    can_use_metal_gdn_vjp,
    compute_g_ref,
    gated_delta_ops_ref,
    gated_delta_update_vjp,
    gated_delta_vjp,
    patch_qwen4_gdn_vjp,
)

__all__ = [
    "CHUNK_SIZE",
    "can_use_metal_gdn_vjp",
    "compute_g_ref",
    "gated_delta_ops_ref",
    "gated_delta_update_vjp",
    "gated_delta_vjp",
    "patch_qwen4_gdn_vjp",
]
