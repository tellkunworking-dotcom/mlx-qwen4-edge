"""On-device LoRA / RLVR training primitives (Plan 003, Sub-phase P3-2)."""

from mlx_qwen4_edge.training.chunked_loss import (
    DEFAULT_LOSS_CHUNK_SIZE,
    chunked_cross_entropy,
    chunked_grpo_loss,
    chunked_token_logprobs,
    compute_grpo_advantages,
)
from mlx_qwen4_edge.training.gated_delta_vjp import (
    CHUNK_SIZE,
    can_use_metal_gdn_vjp,
    compute_g_ref,
    gated_delta_ops_ref,
    gated_delta_update_vjp,
    gated_delta_vjp,
    patch_qwen4_gdn_vjp,
)
from mlx_qwen4_edge.training.lora import (
    FrozenLoRALinear,
    LoRAConfig,
    attach_qwen4_lora,
    forward_hidden_checkpointed,
    load_lora_adapters,
    lora_disabled,
    save_lora_adapters,
    set_lora_enabled,
)

__all__ = [
    "CHUNK_SIZE",
    "DEFAULT_LOSS_CHUNK_SIZE",
    "FrozenLoRALinear",
    "LoRAConfig",
    "attach_qwen4_lora",
    "can_use_metal_gdn_vjp",
    "chunked_cross_entropy",
    "chunked_grpo_loss",
    "chunked_token_logprobs",
    "compute_g_ref",
    "compute_grpo_advantages",
    "forward_hidden_checkpointed",
    "gated_delta_ops_ref",
    "gated_delta_update_vjp",
    "gated_delta_vjp",
    "load_lora_adapters",
    "lora_disabled",
    "patch_qwen4_gdn_vjp",
    "save_lora_adapters",
    "set_lora_enabled",
]
