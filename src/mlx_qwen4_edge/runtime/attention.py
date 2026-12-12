"""Single attention entry point: MLX standard SDPA only (Plan 001 §1, ADR-002 §5-1).

Phase 1 forbids custom attention kernels; Mac model code calls this thin delegate so the
policy is enforced in one place.
"""

from __future__ import annotations

import mlx.core as mx


def sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    mask: mx.array | str | None = None,
) -> mx.array:
    """``softmax(q k^T * scale + mask) v`` via ``mx.fast.scaled_dot_product_attention``."""
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
