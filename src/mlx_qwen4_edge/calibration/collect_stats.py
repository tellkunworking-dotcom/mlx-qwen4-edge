"""Mac calibration forward: per-layer GPTQ covariances + P0-4 MoE routing activity.

One loaded (UNROTATED, e.g. B0 4-bit) model, ``ceil(L / layers_per_pass)`` passes over the
calibration corpus. In each pass only ``layers_per_pass`` MoE layers are hooked:

* ``mlp.switch_mlp``           -> ``(x, indices)``: MoE input ``x`` for ``C_in`` + routing counts
* ``mlp.switch_mlp.down_proj`` -> ``(h, idx)``: exact post-SwiGLU input of ``down_proj`` for the
  per-expert ``C_e``. Works for both mlx-lm ``SwitchGLU`` paths: unsorted
  (``h [..., k, 1, d_mid]``, ``idx [..., k]``) and sorted (``h [N k, 1, d_mid]``,
  ``idx [N k]``); either way ``h.reshape(-1, d_mid)`` row ``r`` belongs to ``idx.ravel()[r]``.
* ``mlp.gate``                 -> router logits -> Top-K gate weights (P0-4 activity).

M5 Pro NAX avoidance (MANDATORY): ``X^T X`` is NEVER accumulated on the Metal GPU (TF32-like
matmul). Each captured chunk is converted with
``np.asarray(x.astype(mx.float32), dtype=np.float64)`` and accumulated on CPU in FP64.
Accumulators per layer: dense ``S_in`` (32 MiB at ``d_in = 2048``) + packed upper-triangular
``S_mid`` (``E x d_mid (d_mid + 1) / 2`` FP64, 257 MiB at ``E = 256, d_mid = 512``), i.e.
~2.8 GiB for a 10-layer pass, released (``del`` + ``gc.collect()`` + ``mx.clear_cache()``)
after every pass. Only the hooked layers' graph is evaluated; the logits are never
materialized.

Model / tokenizer loaders are injectable (same pattern as ``eval.two_pass``) so the whole
flow is unit-tested on CT 109 with a toy MoE; defaults are the Mac ``runtime.qwen4_loader``.
"""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_qwen4_edge.calibration.corpus import (
    DEFAULT_SEQ_LEN,
    DEFAULT_TARGET_TOKENS,
    CalibCorpus,
    build_calib_corpus,
    load_calib_file,
)
from mlx_qwen4_edge.calibration.hessian_io import (
    GATE_SQ_SUM,
    GATE_SUM,
    HESSIAN_FORMAT,
    N_IN,
    N_MID,
    LayerStats,
    atomic_save_numpy,
    layer_file,
    load_layer_arrays,
    pack_upper_tri,
    read_layer_metadata,
    save_layer_stats,
    tri_size,
    triu_flat_index,
    validate_layer_file,
)
from mlx_qwen4_edge.eval.corpus import CORPUS_SHA256
from mlx_qwen4_edge.eval.two_pass import _find_layers_and_mixer
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.runtime.qwen4_loader import (
    GIB,
    RotatedSwitchGLU,
    load_qwen4_model,
    load_qwen4_tokenizer,
)
from mlx_qwen4_edge.streaming import atomic_write_text

logger = logging.getLogger(__name__)

ACTIVITY_FILE = "moe_activity.safetensors"
SUMMARY_FILE = "summary.json"
DEFAULT_LAYERS_PER_PASS = 10
DEFAULT_MIN_TOKENS = 256

ModelLoader = Callable[..., tuple[Any, dict[str, Any]]]
TokenizerLoader = Callable[[Path], Any]


def to_f64(a: mx.array) -> np.ndarray:
    """MLX -> NumPy FP64 on the CPU (the only path allowed into the ``X^T X`` accumulators)."""
    return np.asarray(a.astype(mx.float32), dtype=np.float64)


# --------------------------------------------------------------------------------------
# Hooks
# --------------------------------------------------------------------------------------
class _Hook(nn.Module):
    """Transparent proxy: forwards the call and hands ``(args, out)`` to a capture list."""

    def __init__(self, inner: Any, sink: list[tuple[tuple[Any, ...], Any]]) -> None:
        super().__init__()
        self.inner = inner
        self._sink = sink

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self.get("inner")
            if inner is None:
                raise
            return getattr(inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        self._sink.append((args, out))
        return out


class _LayerHooks:
    """Install / remove the three hooks of one MoE layer (restores originals exactly)."""

    def __init__(self, mlp: Any) -> None:
        self.mlp = mlp
        self.switch = mlp.switch_mlp
        self.down = self.switch.down_proj  # SwitchLinear / QuantizedSwitchLinear [E, d_out, *]
        self.gate = getattr(mlp, "gate", None)
        self.switch_calls: list[tuple[tuple[Any, ...], Any]] = []
        self.down_calls: list[tuple[tuple[Any, ...], Any]] = []
        self.gate_calls: list[tuple[tuple[Any, ...], Any]] = []

    def install(self) -> None:
        self.switch.down_proj = _Hook(self.down, self.down_calls)
        self.mlp.switch_mlp = _Hook(self.switch, self.switch_calls)
        if self.gate is not None:
            self.mlp.gate = _Hook(self.gate, self.gate_calls)

    def remove(self) -> None:
        self.mlp.switch_mlp = self.switch
        self.switch.down_proj = self.down
        if self.gate is not None:
            self.mlp.gate = self.gate

    def clear(self) -> None:
        self.switch_calls.clear()
        self.down_calls.clear()
        self.gate_calls.clear()

    def pending(self) -> list[mx.array]:
        arrays: list[mx.array] = []
        for args, _ in (*self.switch_calls, *self.down_calls):
            arrays += [args[0], args[1]]
        arrays += [out for _, out in self.gate_calls]
        return arrays


# --------------------------------------------------------------------------------------
# FP64 CPU accumulator
# --------------------------------------------------------------------------------------
class LayerAccumulator:
    """FP64 sums for one layer: ``S_in``, packed ``S_mid[e]``, counts and gate weights."""

    def __init__(self, d_in: int, d_mid: int, num_experts: int, norm_topk_prob: bool) -> None:
        self.d_in, self.d_mid, self.num_experts = d_in, d_mid, num_experts
        self.norm_topk_prob = norm_topk_prob
        self.s_in = np.zeros((d_in, d_in), dtype=np.float64)
        self.n_in = 0
        self.s_mid = np.zeros((num_experts, tri_size(d_mid)), dtype=np.float64)
        self.n_mid = np.zeros(num_experts, dtype=np.int64)
        self.routing_counts = np.zeros(num_experts, dtype=np.int64)
        self.gate_sum = np.zeros(num_experts, dtype=np.float64)
        self.gate_sq_sum = np.zeros(num_experts, dtype=np.float64)
        self._flat = triu_flat_index(d_mid)

    def add_input(self, x: mx.array, indices: mx.array, logits: mx.array | None) -> None:
        x64 = to_f64(x).reshape(-1, self.d_in)
        self.s_in += x64.T @ x64
        self.n_in += x64.shape[0]
        idx = np.asarray(indices, dtype=np.int64).reshape(x64.shape[0], -1)
        self.routing_counts += np.bincount(idx.ravel(), minlength=self.num_experts)
        if logits is None:
            return
        lg = to_f64(logits).reshape(x64.shape[0], self.num_experts)
        p = np.exp(lg - lg.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        w = np.take_along_axis(p, idx, axis=-1)
        if self.norm_topk_prob:
            w = w / w.sum(axis=-1, keepdims=True)
        self.gate_sum += np.bincount(idx.ravel(), w.ravel(), minlength=self.num_experts)
        self.gate_sq_sum += np.bincount(idx.ravel(), w.ravel() ** 2, minlength=self.num_experts)

    def add_mid(self, h: mx.array, indices: mx.array) -> None:
        h64 = to_f64(h).reshape(-1, self.d_mid)
        idx = np.asarray(indices, dtype=np.int64).ravel()
        if idx.shape[0] != h64.shape[0]:
            raise ValueError(f"down_proj rows {h64.shape[0]} != expert indices {idx.shape[0]}")
        order = np.argsort(idx, kind="stable")
        idx_sorted = idx[order]
        starts = np.flatnonzero(np.diff(idx_sorted, prepend=-1))
        ends = np.append(starts[1:], idx_sorted.shape[0])
        for s, t in zip(starts, ends, strict=True):
            e = int(idx_sorted[s])
            he = h64[order[s:t]]
            self.s_mid[e] += (he.T @ he).ravel()[self._flat]
            self.n_mid[e] += t - s

    def finalize(self) -> LayerStats:
        if not np.array_equal(self.n_mid, self.routing_counts):
            raise RuntimeError("down_proj token counts disagree with router counts")
        if self.n_in == 0:
            raise RuntimeError("no tokens reached this MoE layer")
        denom = np.maximum(self.n_mid, 1).astype(np.float64)[:, None]
        h_mid = np.where(self.n_mid[:, None] > 0, self.s_mid / denom, 0.0)
        return LayerStats(
            h_in_tri=pack_upper_tri(self.s_in / self.n_in),
            n_in=self.n_in,
            h_mid_tri=h_mid.astype(np.float32),
            n_mid=self.n_mid.copy(),
            gate_weight_sum=self.gate_sum.copy(),
            gate_weight_sq_sum=self.gate_sq_sum.copy(),
        )


# --------------------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------------------
def moe_layer_indices(model: Any) -> tuple[list[Any], list[int]]:
    """Decoder layers (nested container first, ``_find_layers_and_mixer``) and MoE indices."""
    layers, _ = _find_layers_and_mixer(model)
    moe: list[int] = []
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        switch = getattr(mlp, "switch_mlp", None) if mlp is not None else None
        if switch is None:
            continue
        if isinstance(switch, RotatedSwitchGLU):
            raise ValueError(
                "calibration needs an UNROTATED model (Hessians are stored in unrotated space)"
            )
        moe.append(i)
    if not moe:
        raise ValueError("model has no MoE layers with mlp.switch_mlp")
    return layers, moe


def _run_pass(
    model: Any, layers: list[Any], pass_layers: Sequence[int], corpus: CalibCorpus
) -> dict[int, LayerAccumulator]:
    hooks = {i: _LayerHooks(layers[i].mlp) for i in pass_layers}
    accs: dict[int, LayerAccumulator] = {}
    for h in hooks.values():
        h.install()
    try:
        for row in corpus.chunks:
            for h in hooks.values():
                h.clear()
            model(mx.array(row)[None])  # lazy: only the hooked layers' graph is evaluated
            mx.eval([a for h in hooks.values() for a in h.pending()])
            for i, h in hooks.items():
                if not h.switch_calls or len(h.down_calls) != len(h.switch_calls):
                    raise RuntimeError(f"layer {i}: MoE hooks did not fire exactly once per call")
                for n, (args, _) in enumerate(h.switch_calls):
                    x, indices = args[0], args[1]
                    if i not in accs:
                        num_experts = int(h.down.weight.shape[0])
                        d_mid = int(h.down_calls[0][0][0].shape[-1])
                        norm = bool(getattr(layers[i].mlp, "norm_topk_prob", True))
                        accs[i] = LayerAccumulator(int(x.shape[-1]), d_mid, num_experts, norm)
                    logits = h.gate_calls[n][1] if n < len(h.gate_calls) else None
                    accs[i].add_input(x, indices, logits)
                for args, _ in h.down_calls:
                    accs[i].add_mid(args[0], args[1])
    finally:
        for h in hooks.values():
            h.clear()
            h.remove()
    return accs


def collect_calibration_stats(
    model: Any,
    corpus: CalibCorpus,
    out_dir: Path,
    *,
    layers_per_pass: int = DEFAULT_LAYERS_PER_PASS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    resume: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``layer_XX.safetensors`` per MoE layer, ``moe_activity.safetensors``, summary."""
    if layers_per_pass <= 0:
        raise ValueError("layers_per_pass must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    layers, moe = moe_layer_indices(model)
    done = [i for i in moe if resume and validate_layer_file(layer_file(out_dir, i), corpus.sha256)]
    todo = [i for i in moe if i not in done]
    if done:
        logger.info("resume: %d/%d layers already collected", len(done), len(moe))
    passes = [todo[k : k + layers_per_pass] for k in range(0, len(todo), layers_per_pass)]
    meta = {
        "calib_sha256": corpus.sha256,
        "total_tokens": str(corpus.total_tokens),
        "seq_len": str(corpus.seq_len),
    }
    for p, pass_layers in enumerate(passes, start=1):
        logger.info("pass %d/%d: layers %s", p, len(passes), pass_layers)
        accs = _run_pass(model, layers, pass_layers, corpus)
        for i in pass_layers:
            save_layer_stats(out_dir, i, accs[i].finalize(), meta | {"pass": str(p)})
        del accs
        gc.collect()
        mx.clear_cache()
    return write_activity_and_summary(
        out_dir,
        moe,
        corpus,
        min_tokens=min_tokens,
        extra={
            "layers_per_pass": layers_per_pass,
            "passes_run": len(passes),
            "layers_resumed": done,
        }
        | (extra_meta or {}),
    )


def write_activity_and_summary(
    out_dir: Path,
    moe_layers: Sequence[int],
    corpus: CalibCorpus,
    *,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild P0-4 ``moe_activity.safetensors`` + ``summary.json`` from the layer files."""
    rows = [
        load_layer_arrays(layer_file(out_dir, i), (N_IN, N_MID, GATE_SUM, GATE_SQ_SUM))
        for i in moe_layers
    ]
    counts = np.stack([r[N_MID].astype(np.int64) for r in rows])
    n_in = {int(r[N_IN]) for r in rows}
    if len(n_in) != 1:
        raise RuntimeError(f"layers saw different token counts: {sorted(n_in)}")
    total = n_in.pop()
    activity = {
        "routing_counts": counts,
        "gate_weight_sum": np.stack([r[GATE_SUM] for r in rows]).astype(np.float64),
        "gate_weight_sq_sum": np.stack([r[GATE_SQ_SUM] for r in rows]).astype(np.float64),
        "total_tokens": np.asarray(total, dtype=np.int64),
        "layer_indices": np.asarray(moe_layers, dtype=np.int64),
    }
    atomic_save_numpy(
        out_dir / ACTIVITY_FILE, activity, {"calib_sha256": corpus.sha256, "format": "moe-v1"}
    )
    first = read_layer_metadata(layer_file(out_dir, moe_layers[0]))
    per_layer = {
        str(i): {
            "n_e_min": int(c.min()),
            "n_e_median": float(np.median(c)),
            "n_e_max": int(c.max()),
            "experts_ge_min_tokens": int((c >= min_tokens).sum()),
        }
        for i, c in zip(moe_layers, counts, strict=True)
    }
    summary: dict[str, Any] = {
        "schema": 1,
        "format": HESSIAN_FORMAT,
        "space": "unrotated",
        "calib_sha256": corpus.sha256,
        "eval_corpus_sha256": CORPUS_SHA256,
        "seq_len": corpus.seq_len,
        "n_chunks": int(corpus.chunks.shape[0]),
        "total_tokens": total,
        "domain_tokens": corpus.domain_tokens,
        "min_tokens_threshold": min_tokens,
        "moe_layers": list(moe_layers),
        "num_experts": int(counts.shape[1]),
        "d_in": int(first["d_in"]),
        "d_mid": int(first["d_mid"]),
        "experts_ge_min_tokens_ratio": float((counts >= min_tokens).mean()),
        "per_layer": per_layer,
    } | (extra or {})
    atomic_write_text(out_dir / SUMMARY_FILE, json.dumps(summary, indent=2) + "\n")
    logger.info(
        "calibration: %d tokens, %.1f%% experts with N_e >= %d",
        total,
        100 * summary["experts_ge_min_tokens_ratio"],
        min_tokens,
    )
    return summary


def run_calibration(
    model_dir: Path,
    out_dir: Path,
    *,
    calib_file: Path,
    tokenizer_path: Path | None = None,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    seq_len: int = DEFAULT_SEQ_LEN,
    layers_per_pass: int = DEFAULT_LAYERS_PER_PASS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    wired_limit_gib: float | None = None,
    resume: bool = True,
    model_loader: ModelLoader = load_qwen4_model,
    tokenizer_loader: TokenizerLoader = load_qwen4_tokenizer,
) -> dict[str, Any]:
    """Mac entry point: tokenizer -> disjoint corpus -> unrotated model -> layer passes."""
    tokenizer = tokenizer_loader(tokenizer_path or model_dir)
    corpus = build_calib_corpus(
        load_calib_file(calib_file), tokenizer, seq_len=seq_len, target_tokens=target_tokens
    )
    logger.info("calib corpus %s: %d tokens", corpus.sha256[:12], corpus.total_tokens)
    limit = int(wired_limit_gib * GIB) if wired_limit_gib is not None else None
    with wired_memory_limit(limit) as applied:
        model, meta = model_loader(model_dir, rotated=False)
        try:
            summary = collect_calibration_stats(
                model,
                corpus,
                out_dir,
                layers_per_pass=layers_per_pass,
                min_tokens=min_tokens,
                resume=resume,
                extra_meta={
                    "model_dir": str(model_dir),
                    "calib_file": str(calib_file),
                    "load": dict(meta) | {"wired_limit_bytes": applied},
                },
            )
        finally:
            del model
            gc.collect()
            mx.clear_cache()
    return summary
