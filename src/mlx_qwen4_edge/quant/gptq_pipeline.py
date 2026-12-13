"""Streaming layer-wise GPTQ for routed experts inside ``convert_model`` / ``convert_hf_model``.

Memory discipline on CT 109 (Plan 001 §4-1): for ``layers.<L>.mlp.experts.*`` only
``layer_{L:02d}.safetensors`` is opened and only the keys that tensor needs are read
(``h_in_0_tri`` 8 MiB for ``gate_up_proj``, ``h_mid_0_tri`` 128 MiB for ``down_proj``).

* ``gate_proj`` / ``up_proj``: ONE rotated ``H_0 = 2 R^T C_in R`` and ONE cached Cholesky
  factor shared by all experts of both projections.
* ``down_proj``: ``H_0^(e) = 2 R^T C_e R`` unpacked + factorized one expert at a time.

The layer Hessian is dropped (``del`` + ``gc.collect()``) as soon as its tensor is packed.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_qwen4_edge.calibration.hessian_io import (
    H_IN,
    H_MID,
    N_IN,
    N_MID,
    layer_file,
    load_layer_arrays,
    tri_dim,
    unpack_upper_tri,
)
from mlx_qwen4_edge.config import RotationKind, ScaleDType
from mlx_qwen4_edge.quant.affine import QuantizedTensor
from mlx_qwen4_edge.quant.gptq import (
    GPTQConfig,
    GPTQStats,
    HessianContext,
    gptq_expert_codes,
    quantize_experts_gptq,
    rotate_covariance_wht,
)
from mlx_qwen4_edge.quant.tiered import TieredQuantizedTensor, tiered_from_codes
from mlx_qwen4_edge.streaming import atomic_write_text

logger = logging.getLogger(__name__)

REPORT_FILE = "gptq_report.json"
SUMMARY_FILE = "summary.json"  # written by calibration.collect_stats
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.")
_IN_PROJ = ("gate_proj", "up_proj")
_STATUSES = (
    "gptq",
    "gptq_actorder",
    "fallback_rtn_cold",
    "fallback_rtn_cholesky",
    "fallback_rtn_worse",
)


def expert_layer_index(source_name: str) -> int:
    """Layer ``L`` of a ``layers.<L>.mlp.experts.*`` routed-expert tensor name."""
    m = _LAYER_RE.search(source_name)
    if m is None:
        raise ValueError(f"cannot infer layer index from {source_name}")
    return int(m.group(1))


def hessian_calib_sha256(hessian_dir: Path) -> str:
    """``calib_sha256`` from the calibration ``summary.json`` (``"unknown"`` if absent)."""
    try:
        return str(json.loads((hessian_dir / SUMMARY_FILE).read_text())["calib_sha256"])
    except (OSError, ValueError, KeyError):
        return "unknown"


def _rotate(c0: np.ndarray, rotation: RotationKind) -> np.ndarray:
    return c0 if rotation == "none" else rotate_covariance_wht(c0)


def _round(x: float) -> float | None:
    return None if math.isnan(x) else round(x, 8)


class GPTQRunner:
    """Quantizes stacked routed-expert projections with GPTQ and collects report entries."""

    def __init__(self, hessian_dir: Path, config: GPTQConfig | None = None) -> None:
        if not hessian_dir.is_dir():
            raise FileNotFoundError(f"hessian dir {hessian_dir} does not exist")
        self.hessian_dir = hessian_dir
        self.config = config or GPTQConfig()
        self.calib_sha256 = hessian_calib_sha256(hessian_dir)
        self.entries: list[dict[str, Any]] = []
        self._in_cache: tuple[tuple[int, RotationKind], HessianContext] | None = None

    def quantize(
        self,
        source_name: str,
        packed_key: str,
        w: mx.array,
        rotation: RotationKind,
        *,
        bits: int | Sequence[int],
        group_size: int,
        scale_dtype: ScaleDType,
    ) -> QuantizedTensor | TieredQuantizedTensor:
        """``bits`` int -> stacked ``QuantizedTensor``; per-expert list (P0-4) -> tiered."""
        layer = expert_layer_index(source_name)
        proj = packed_key.removesuffix(".weight").rpartition(".")[2]
        path = layer_file(self.hessian_dir, layer)
        if not path.is_file():
            raise FileNotFoundError(f"missing Hessian {path} for {source_name}")
        num_experts, _, d_in = (int(s) for s in w.shape)

        context_for: Callable[[int], HessianContext]
        if proj in _IN_PROJ:
            ctx = self._input_context(path, layer, rotation, d_in)
            n_tokens = np.full(num_experts, ctx.n_tokens, dtype=np.int64)
            context_for = _shared(ctx)
        elif proj == "down_proj":
            arrays = load_layer_arrays(path, (H_MID, N_MID))
            h_mid, n_tokens = arrays[H_MID], arrays[N_MID].astype(np.int64)
            del arrays
            if h_mid.shape[0] != num_experts or tri_dim(int(h_mid.shape[-1])) != d_in:
                raise ValueError(f"{path.name}: h_mid {h_mid.shape} vs down_proj {w.shape}")
            context_for = _per_expert(h_mid, n_tokens, rotation, self.config)
        else:
            raise ValueError(f"unsupported routed-expert projection {packed_key}")

        qt: QuantizedTensor | TieredQuantizedTensor
        if isinstance(bits, int):
            qt, stats = quantize_experts_gptq(
                w, context_for, bits=bits, group_size=group_size, scale_dtype=scale_dtype
            )
        else:
            codes, stats = gptq_expert_codes(
                w, context_for, bits=bits, group_size=group_size, scale_dtype=scale_dtype
            )
            qt = tiered_from_codes(codes, bits, group_size=group_size, scale_dtype=scale_dtype)
            del codes
        entry = _entry(source_name, packed_key, layer, proj, rotation, stats, n_tokens)
        if not isinstance(bits, int):
            entry["allocated_bits"] = [int(b) for b in bits]  # never reused as an E_3 source
        self.entries.append(entry)
        if proj != "gate_proj":  # gate -> up share the input factor; drop after up / down
            self._in_cache = None
        del context_for
        gc.collect()
        logger.info(
            "gptq %s: rtn %.4f -> %.4f (%s)",
            packed_key,
            self.entries[-1]["rtn_err_mean"] or 0.0,
            self.entries[-1]["final_err_mean"] or 0.0,
            self.entries[-1]["status_counts"],
        )
        return qt

    def _input_context(
        self, path: Path, layer: int, rotation: RotationKind, d_in: int
    ) -> HessianContext:
        key = (layer, rotation)
        if self._in_cache is not None and self._in_cache[0] == key:
            return self._in_cache[1]
        self._in_cache = None
        arrays = load_layer_arrays(path, (H_IN, N_IN))
        if tri_dim(int(arrays[H_IN].shape[-1])) != d_in:
            raise ValueError(f"{path.name}: h_in dim != weight input dim {d_in}")
        c0 = unpack_upper_tri(arrays[H_IN], d_in)
        ctx = HessianContext(2.0 * _rotate(c0, rotation), int(arrays[N_IN]), self.config)
        del arrays, c0
        self._in_cache = (key, ctx)
        return ctx


def _shared(ctx: HessianContext) -> Callable[[int], HessianContext]:
    return lambda _e: ctx


def _per_expert(
    h_mid: np.ndarray, n_tokens: np.ndarray, rotation: RotationKind, config: GPTQConfig
) -> Callable[[int], HessianContext]:
    """Unpack + rotate ONE expert's ``C_e`` on demand (never all 256 dense at once)."""
    d = tri_dim(int(h_mid.shape[-1]))

    def context_for(e: int) -> HessianContext:
        c0 = unpack_upper_tri(h_mid[e], d)
        return HessianContext(2.0 * _rotate(c0, rotation), int(n_tokens[e]), config)

    return context_for


def _entry(
    source_name: str,
    packed_key: str,
    layer: int,
    proj: str,
    rotation: RotationKind,
    stats: list[GPTQStats],
    n_tokens: np.ndarray,
) -> dict[str, Any]:
    rtn = np.array([s.rtn_err for s in stats])
    final = np.array([s.final_err for s in stats])
    active = n_tokens > 0
    counts = {k: sum(s.status == k for s in stats) for k in _STATUSES}
    return {
        "source": source_name,
        "tensor": packed_key,
        "layer": layer,
        "proj": proj,
        "rotation": rotation,
        "experts": len(stats),
        "n_tokens_min": int(n_tokens.min()),
        "n_tokens_max": int(n_tokens.max()),
        "rtn_err_mean": _round(float(rtn[active].mean())) if active.any() else None,
        "rtn_err_max": _round(float(rtn[active].max())) if active.any() else None,
        "final_err_mean": _round(float(final[active].mean())) if active.any() else None,
        "final_err_max": _round(float(final[active].max())) if active.any() else None,
        "status_counts": counts,
        "actorder_triggered": sum(s.actorder_triggered for s in stats),
        "bit_promotion_recommended": sum(s.bit_promotion_recommended for s in stats),
        "bit_promotion_experts": [e for e, s in enumerate(stats) if s.bit_promotion_recommended],
        "cholesky_retries": sum(s.cholesky_retries for s in stats),
        "per_expert": {
            "n_tokens": [int(n) for n in n_tokens],
            "rtn_err": [_round(float(x)) for x in rtn],
            "final_err": [_round(float(x)) for x in final],
            "status": [s.status for s in stats],
        },
    }


def build_report(
    entries: list[dict[str, Any]], config: GPTQConfig, hessian_dir: Path, calib_sha256: str
) -> dict[str, Any]:
    """Per-layer mean/max RTN vs GPTQ error, reduction %, fallback / actorder / promotion."""

    def agg(group: list[dict[str, Any]]) -> dict[str, Any]:
        rtn = [
            r
            for e in group
            for r, n in zip(e["per_expert"]["rtn_err"], e["per_expert"]["n_tokens"], strict=True)
            if n > 0 and r is not None
        ]
        fin = [
            f
            for e in group
            for f, n in zip(e["per_expert"]["final_err"], e["per_expert"]["n_tokens"], strict=True)
            if n > 0 and f is not None
        ]
        rtn_mean = float(np.mean(rtn)) if rtn else 0.0
        fin_mean = float(np.mean(fin)) if fin else 0.0
        out: dict[str, Any] = {
            "tensors": len(group),
            "experts_quantized": sum(e["experts"] for e in group),
            "rtn_err_mean": round(rtn_mean, 8),
            "rtn_err_max": round(float(np.max(rtn)), 8) if rtn else 0.0,
            "gptq_err_mean": round(fin_mean, 8),
            "gptq_err_max": round(float(np.max(fin)), 8) if fin else 0.0,
            "error_reduction_pct": round(100 * (1 - fin_mean / rtn_mean), 4) if rtn_mean else 0.0,
            "actorder_triggered": sum(e["actorder_triggered"] for e in group),
            "bit_promotion_recommended": sum(e["bit_promotion_recommended"] for e in group),
        }
        for k in _STATUSES:
            out[k] = sum(e["status_counts"][k] for e in group)
        return out

    layers = sorted({e["layer"] for e in entries})
    return {
        "schema": 1,
        "hessian_dir": str(hessian_dir),
        "calib_sha256": calib_sha256,
        "config": config.model_dump(),
        "totals": agg(entries),
        "layers": {str(n): agg([e for e in entries if e["layer"] == n]) for n in layers},
        "tensors": entries,
    }


def write_report(
    out_dir: Path,
    entries: list[dict[str, Any]],
    config: GPTQConfig,
    hessian_dir: Path,
    calib_sha256: str,
) -> dict[str, Any]:
    report = build_report(entries, config, hessian_dir, calib_sha256)
    atomic_write_text(out_dir / REPORT_FILE, json.dumps(report, indent=1) + "\n")
    return report
