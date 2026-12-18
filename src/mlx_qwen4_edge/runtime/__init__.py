"""Mac inference runtime: rotated MoE wrapper (P0-1), zero-sync tiered mixed-bit experts
(P0-4), fused mixed-bit Metal Decode kernel (P2-1), QSA-sparse quantized KV cache (P2-2),
non-JIS Simplified-Chinese guard (P3-1), standard SDPA, wired-memory helper."""

from mlx_qwen4_edge.runtime.attention import sdpa
from mlx_qwen4_edge.runtime.fused_tiered_moe import (
    FUSED_34B_SOURCE,
    FUSED_234B_SOURCE,
    can_use_fused_metal,
    fused_tiered_gather_qmv,
)
from mlx_qwen4_edge.runtime.ja_guard import (
    JaGuardLogitsProcessor,
    JaGuardTables,
    build_ja_guard_processor,
    build_ja_guard_tables,
    load_or_build_ja_guard_tables,
)
from mlx_qwen4_edge.runtime.kv_quant import (
    SparseKVStats,
    SparseQuantizedAttention,
    gather_dequantize_kv_1d,
    gather_dequantize_kv_prefill_block,
    get_sparse_kv_stats,
    make_adaptive_kv_cache,
    make_qwen4_kv_cache,
    patch_sparse_quant_kv,
    select_adaptive_kv_bits,
)
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.runtime.qwen4_loader import (
    RotatedSwitchGLU,
    build_rotated_switch_glu,
    infer_quant_config,
    list_weight_files,
    load_qwen4_model,
    load_qwen4_tokenizer,
    patch_rotated_moe,
    patch_tiered_moe,
    quantize_like_weights,
    remap_expert_keys,
    resolve_tokenizer_dir,
)
from mlx_qwen4_edge.runtime.rotated_moe import (
    RotatedMoEBlock,
    RotatedSwitchLinear,
    load_quantized_weights,
)
from mlx_qwen4_edge.runtime.tiered_moe import (
    QuantizedBucketLinear,
    TieredBucketSwitchLinear,
    tiered_from_weights,
)

__all__ = [
    "FUSED_234B_SOURCE",
    "FUSED_34B_SOURCE",
    "can_use_fused_metal",
    "fused_tiered_gather_qmv",
    "QuantizedBucketLinear",
    "RotatedMoEBlock",
    "RotatedSwitchGLU",
    "RotatedSwitchLinear",
    "TieredBucketSwitchLinear",
    "tiered_from_weights",
    "patch_tiered_moe",
    "build_rotated_switch_glu",
    "infer_quant_config",
    "list_weight_files",
    "load_quantized_weights",
    "load_qwen4_model",
    "load_qwen4_tokenizer",
    "patch_rotated_moe",
    "quantize_like_weights",
    "remap_expert_keys",
    "resolve_tokenizer_dir",
    "sdpa",
    "wired_memory_limit",
    "SparseKVStats",
    "SparseQuantizedAttention",
    "gather_dequantize_kv_1d",
    "gather_dequantize_kv_prefill_block",
    "get_sparse_kv_stats",
    "make_qwen4_kv_cache",
    "patch_sparse_quant_kv",
    "make_adaptive_kv_cache",
    "select_adaptive_kv_bits",
    "JaGuardLogitsProcessor",
    "JaGuardTables",
    "build_ja_guard_processor",
    "build_ja_guard_tables",
    "load_or_build_ja_guard_tables",
]
