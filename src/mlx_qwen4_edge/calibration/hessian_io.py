"""Unrotated upper-triangular FP32 Hessian storage (Plan 001 P0-2, ADR-002 §1).

Per MoE layer ``L`` one file ``layer_{L:02d}.safetensors`` holds the calibration statistics
needed by GPTQ on CT 109 (math-foundations §3-1):

* ``h_in_0_tri``  FP32 ``[d_in (d_in + 1) / 2]`` — ``C_in = X^T X / N_in`` of the MoE input,
  shared by every expert's ``gate_proj`` / ``up_proj`` (8.0 MiB at ``d_in = 2048``).
* ``n_in``        int64 scalar — ``N_in``.
* ``h_mid_0_tri`` FP32 ``[E, d_mid (d_mid + 1) / 2]`` — per-expert ``C_e = H_e^T H_e / N_e`` of
  the post-SwiGLU ``down_proj`` input (128.25 MiB at ``E = 256, d_mid = 512``; zeros if
  ``N_e = 0``).
* ``n_mid``       int64 ``[E]`` — ``N_e`` (= routing count of expert ``e``).
* ``gate_weight_sum`` / ``gate_weight_sq_sum`` FP64 ``[E]`` — P0-4 router activity, kept per
  layer so a resumed run can rebuild ``moe_activity.safetensors`` without re-running passes.

DESIGN INVARIANT: covariances are stored in the **unrotated** space. The rotation
``C~ = R^T C_0 R`` (WHT in P0-2, SpinQuant ``R`` in P0-3) is applied on CT 109 at
quantization time, so a new rotation never requires re-calibration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from mlx_qwen4_edge.streaming import tmp_path_for

HESSIAN_FORMAT = "mlx-qwen4-edge/hessian-v1"
H_IN = "h_in_0_tri"
N_IN = "n_in"
H_MID = "h_mid_0_tri"
N_MID = "n_mid"
GATE_SUM = "gate_weight_sum"
GATE_SQ_SUM = "gate_weight_sq_sum"
LAYER_KEYS = frozenset({H_IN, N_IN, H_MID, N_MID, GATE_SUM, GATE_SQ_SUM})


def tri_size(d: int) -> int:
    return d * (d + 1) // 2


def tri_dim(n: int) -> int:
    """Inverse of ``tri_size``; raises if ``n`` is not a triangular number."""
    d = int((np.sqrt(8 * n + 1) - 1) // 2)
    if tri_size(d) != n:
        raise ValueError(f"{n} is not a triangular number d(d+1)/2")
    return d


def pack_upper_tri(mat: np.ndarray) -> np.ndarray:
    """Symmetric ``[..., d, d]`` -> FP32 ``[..., d (d + 1) / 2]`` (row-major ``triu_indices``)."""
    d = int(mat.shape[-1])
    if mat.ndim < 2 or mat.shape[-2] != d:
        raise ValueError(f"expected [..., d, d], got {mat.shape}")
    iu = np.triu_indices(d)
    return np.ascontiguousarray(mat[..., iu[0], iu[1]], dtype=np.float32)


def unpack_upper_tri(packed: np.ndarray, d: int) -> np.ndarray:
    """FP32/FP64 ``[..., d (d + 1) / 2]`` -> exactly symmetric FP64 ``[..., d, d]``."""
    if packed.shape[-1] != tri_size(d):
        raise ValueError(f"packed size {packed.shape[-1]} != d(d+1)/2 for d={d}")
    out = np.zeros((*packed.shape[:-1], d, d), dtype=np.float64)
    iu = np.triu_indices(d)
    out[..., iu[0], iu[1]] = packed
    out[..., iu[1], iu[0]] = packed
    return out


def triu_flat_index(d: int) -> np.ndarray:
    """Flat indices of ``triu_indices(d)`` into a raveled ``[d, d]`` (fast FP64 accumulation)."""
    iu = np.triu_indices(d)
    return iu[0] * d + iu[1]


def layer_file(out_dir: Path, layer: int) -> Path:
    return out_dir / f"layer_{layer:02d}.safetensors"


@dataclass(frozen=True)
class LayerStats:
    """Finalized per-layer statistics (covariances already divided by their token counts)."""

    h_in_tri: np.ndarray  # FP32 [tri(d_in)]
    n_in: int
    h_mid_tri: np.ndarray  # FP32 [E, tri(d_mid)]
    n_mid: np.ndarray  # int64 [E]
    gate_weight_sum: np.ndarray  # FP64 [E]
    gate_weight_sq_sum: np.ndarray  # FP64 [E]


def save_layer_stats(
    out_dir: Path, layer: int, stats: LayerStats, metadata: dict[str, str] | None = None
) -> Path:
    """Atomically write ``layer_{layer:02d}.safetensors`` (``.tmp`` + ``os.replace``)."""
    num_experts = int(stats.n_mid.shape[0])
    if stats.h_mid_tri.shape[0] != num_experts:
        raise ValueError("h_mid_tri rows must match n_mid")
    meta = {
        "format": HESSIAN_FORMAT,
        "space": "unrotated",
        "layer": str(layer),
        "d_in": str(tri_dim(int(stats.h_in_tri.shape[-1]))),
        "d_mid": str(tri_dim(int(stats.h_mid_tri.shape[-1]))),
        "num_experts": str(num_experts),
    } | (metadata or {})
    arrays = {
        H_IN: stats.h_in_tri.astype(np.float32),
        N_IN: np.asarray(stats.n_in, dtype=np.int64),
        H_MID: stats.h_mid_tri.astype(np.float32),
        N_MID: stats.n_mid.astype(np.int64),
        GATE_SUM: stats.gate_weight_sum.astype(np.float64),
        GATE_SQ_SUM: stats.gate_weight_sq_sum.astype(np.float64),
    }
    path = layer_file(out_dir, layer)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_numpy(path, arrays, meta)
    return path


def atomic_save_numpy(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    """NumPy safetensors write (FP64 / int64 scalars supported) via ``.tmp`` + ``os.replace``."""
    tmp = tmp_path_for(path)
    # np.require keeps 0-d scalars 0-d (np.ascontiguousarray would promote them to 1-d).
    save_file({k: np.require(v, requirements="C") for k, v in arrays.items()}, str(tmp), metadata)
    os.replace(tmp, path)


def read_layer_metadata(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="numpy") as f:
        return dict(f.metadata() or {})


def load_layer_arrays(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Load ONLY ``keys`` from one layer file (NumPy, no MLX graph)."""
    with safe_open(str(path), framework="numpy") as f:
        available = set(f.keys())
        missing = set(keys) - available
        if missing:
            raise KeyError(f"{path.name} lacks {sorted(missing)}")
        return {k: f.get_tensor(k) for k in keys}


def validate_layer_file(path: Path, calib_sha256: str | None = None) -> bool:
    """Header-level check: format, keys, triangular sizes, expert count, calib hash."""
    try:
        with safe_open(str(path), framework="numpy") as f:
            meta = dict(f.metadata() or {})
            if meta.get("format") != HESSIAN_FORMAT or not set(f.keys()) >= LAYER_KEYS:
                return False
            if calib_sha256 is not None and meta.get("calib_sha256") != calib_sha256:
                return False
            h_in = f.get_slice(H_IN).get_shape()
            h_mid = f.get_slice(H_MID).get_shape()
            n_mid = f.get_slice(N_MID).get_shape()
            e = int(meta["num_experts"])
            return (
                len(h_in) == 1
                and h_in[0] == tri_size(int(meta["d_in"]))
                and list(h_mid) == [e, tri_size(int(meta["d_mid"]))]
                and list(n_mid) == [e]
            )
    except Exception:  # corrupt / truncated header (SafetensorError, OSError, KeyError, ...)
        return False
