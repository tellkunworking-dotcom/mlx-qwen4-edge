"""Quantization: affine mixed precision (P0-1), GPTQ (P0-2); auto mixed-bit comes in P0-4."""

from mlx_qwen4_edge.quant.affine import (
    QuantizedTensor,
    TensorDecision,
    decide,
    dequantize_affine,
    quantize_affine,
)
from mlx_qwen4_edge.quant.gptq import (
    GPTQConfig,
    GPTQResult,
    GPTQStats,
    HessianContext,
    gptq_quantize,
    pack_affine_uint32,
    rotate_covariance,
    rotate_covariance_wht,
    unpack_affine_uint32,
    upper_cholesky_inverse,
)
from mlx_qwen4_edge.quant.gptq_pipeline import REPORT_FILE
from mlx_qwen4_edge.quant.pipeline import (
    MANIFEST_FILE,
    convert_hf_model,
    convert_model,
    verify_output,
)

__all__ = [
    "GPTQConfig",
    "GPTQResult",
    "GPTQStats",
    "HessianContext",
    "MANIFEST_FILE",
    "REPORT_FILE",
    "QuantizedTensor",
    "TensorDecision",
    "gptq_quantize",
    "pack_affine_uint32",
    "rotate_covariance",
    "rotate_covariance_wht",
    "unpack_affine_uint32",
    "upper_cholesky_inverse",
    "convert_hf_model",
    "convert_model",
    "decide",
    "dequantize_affine",
    "quantize_affine",
    "verify_output",
]
