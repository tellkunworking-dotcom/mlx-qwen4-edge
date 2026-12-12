"""Wired-memory pinning for Mac benchmarks (Plan 001 §4-2, ADR-002 §5-1).

``mx.set_wired_limit`` keeps MLX allocations resident so IDE / Antigravity memory pressure
cannot compress or swap the model mid-benchmark. Limits above the system wired limit
(``max_recommended_working_set_size``) require ``sudo sysctl iogpu.wired_limit_mb=<MB>``
beforehand; record that value in the experiment log. On CT 109 (no Metal) this is a no-op.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager

import mlx.core as mx

logger = logging.getLogger(__name__)


@contextmanager
def wired_memory_limit(
    limit_bytes: int | None = None, *, fraction: float = 1.0
) -> Generator[int | None]:
    """Pin up to ``limit_bytes`` (default: ``fraction`` x system wired limit); restore on exit.

    Yields the applied limit, or ``None`` when Metal is unavailable (CPU fallback).
    """
    if not mx.metal.is_available():
        logger.info("Metal unavailable: wired_memory_limit is a no-op")
        yield None
        return
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    system_limit = int(mx.device_info()["max_recommended_working_set_size"])
    target = limit_bytes if limit_bytes is not None else int(system_limit * fraction)
    if not 0 < target <= system_limit:
        raise ValueError(
            f"wired limit {target} B outside (0, {system_limit}] B; raise the system limit with "
            "`sudo sysctl iogpu.wired_limit_mb=<MB>` first"
        )
    previous = mx.set_wired_limit(target)
    logger.info("wired limit set to %.2f GiB (previous %d B)", target / 1024**3, previous)
    try:
        yield target
    finally:
        mx.set_wired_limit(previous)
