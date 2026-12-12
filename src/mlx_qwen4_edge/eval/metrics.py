"""ADR-001 §3-2 fidelity metrics and §5 RL gates (pure MLX / NumPy, model-independent).

* KL: ``D_KL(P_ref || P_cand) = sum_v p_ref (log p_ref - log p_cand)`` per token, with exact
  FP32 ``log_softmax = x - logsumexp(x)`` at temperature ``T = 1``.
* Top-1: ``argmax(ref) == argmax(cand)``; Top-5: ``argmax(ref) in top5(cand)``.
* Cosine: mean over tokens of row-wise cosine similarity (FP64).
* Linear CKA: ``<K, L>_F / (||K||_F ||L||_F)`` with centred Gram matrices
  ``K = X_c X_c^T``, ``L = Y_c Y_c^T`` (FP64); invariant to orthogonal maps and isotropic scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_qwen4_edge.eval.corpus import DOMAINS, EVAL_PASSAGES, corpus_sha256

# ADR-001 §5 thresholds.
G_RL1_MAX_KL = 0.05
G_RL2_MAX_DELTA_PPL_PCT = 3.0
G_RL3_MIN_COSINE = 0.985
G_RL3_MIN_CKA = 0.98
G_RL4_MAX_RESIDENT_GIB = 24.0
DEFAULT_HOOK_LAYERS = (10, 20, 30, 39)


def _log_softmax_fp32(logits: mx.array) -> mx.array:
    x = logits.astype(mx.float32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def kl_and_topk(ref_logits: mx.array, cand_logits: mx.array) -> tuple[float, int, int, int]:
    """Return ``(total KL nats, top1 matches, top5 matches, tokens)`` over all positions."""
    if ref_logits.shape != cand_logits.shape:
        raise ValueError(f"logit shapes differ: {ref_logits.shape} vs {cand_logits.shape}")
    vocab = int(ref_logits.shape[-1])
    lr = _log_softmax_fp32(ref_logits.reshape(-1, vocab))
    lc = _log_softmax_fp32(cand_logits.reshape(-1, vocab))
    kl = mx.sum(mx.exp(lr) * (lr - lc), axis=-1)
    ref_top1 = mx.argmax(lr, axis=-1)
    k = min(5, vocab)
    cand_topk = mx.argpartition(-lc, kth=k - 1, axis=-1)[:, :k]
    top1 = mx.sum(ref_top1 == mx.argmax(lc, axis=-1))
    top5 = mx.sum(mx.any(cand_topk == ref_top1[:, None], axis=-1))
    total = mx.sum(kl)
    mx.eval(total, top1, top5)
    return _f(total), int(np.asarray(top1)), int(np.asarray(top5)), int(lr.shape[0])


def _f(a: mx.array) -> float:
    return float(np.asarray(a, dtype=np.float64))


def nll_sum(logits: mx.array, tokens: Sequence[int] | mx.array) -> tuple[float, int]:
    """Next-token NLL sum (nats) and count: ``logits[t]`` predicts ``tokens[t + 1]``."""
    toks = (tokens if isinstance(tokens, mx.array) else mx.array(list(tokens))).reshape(-1)
    vocab = int(logits.shape[-1])
    lp = _log_softmax_fp32(logits.reshape(-1, vocab))
    n = int(toks.shape[0]) - 1
    if n <= 0:
        return 0.0, 0
    picked = mx.take_along_axis(lp[:n], toks[1:, None].astype(mx.int32), axis=-1)
    return -_f(mx.sum(picked)), n


def as_token_matrix(a: np.ndarray | mx.array, n_tokens: int) -> np.ndarray:
    """``[T, D]`` FP64 view of ``[T, D]`` / ``[1, T, D]`` / ``[T, hc, D]`` hidden states."""
    arr = np.asarray(a.astype(mx.float32) if isinstance(a, mx.array) else a, dtype=np.float64)
    if arr.size % n_tokens:
        raise ValueError(f"hidden state of shape {arr.shape} is not divisible into {n_tokens} rows")
    return arr.reshape(n_tokens, -1)


def mean_cosine(ref: np.ndarray, cand: np.ndarray) -> float:
    x, y = np.asarray(ref, np.float64), np.asarray(cand, np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"expected equal [N, D] matrices, got {x.shape} vs {y.shape}")
    den = np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), np.finfo(float).tiny)
    return float(np.mean(np.sum(x * y, axis=1) / den))


def linear_cka(ref: np.ndarray, cand: np.ndarray) -> float:
    x, y = np.asarray(ref, np.float64), np.asarray(cand, np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"expected [N, D1] / [N, D2] matrices, got {x.shape} vs {y.shape}")
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    k, l_ = xc @ xc.T, yc @ yc.T
    den = math.sqrt(float(np.sum(k * k)) * float(np.sum(l_ * l_)))
    return float(np.sum(k * l_)) / den if den > 0 else 0.0


def evaluate_rl_gates(
    *,
    overall_kl: float,
    ja_delta_ppl_pct: float,
    en_delta_ppl_pct: float,
    repr_metrics: Mapping[str, Mapping[str, float]],
    active_mem_gib: float,
) -> dict[str, bool]:
    """ADR-001 §5 G-RL-1..4 (inclusive thresholds; G-RL-3 needs >= 1 layer, all passing)."""
    return {
        "G-RL-1": overall_kl <= G_RL1_MAX_KL,
        "G-RL-2": max(ja_delta_ppl_pct, en_delta_ppl_pct) <= G_RL2_MAX_DELTA_PPL_PCT,
        "G-RL-3": bool(repr_metrics)
        and all(
            m["cosine"] >= G_RL3_MIN_COSINE and m["cka"] >= G_RL3_MIN_CKA
            for m in repr_metrics.values()
        ),
        "G-RL-4": active_mem_gib <= G_RL4_MAX_RESIDENT_GIB,
    }


def _delta_pct(b0: float, cand: float) -> float:
    return (cand / b0 - 1.0) * 100.0


def _kl_block(kl: float, top1: int, top5: int, n: int) -> dict[str, float | int]:
    return {
        "tokens": n,
        "kl_mean": kl / n,
        "top1_pct": 100.0 * top1 / n,
        "top5_pct": 100.0 * top5 / n,
    }


def compare_tensors_against_ref(
    ref_tensors: Mapping[str, mx.array],
    cand_tensors: Mapping[str, mx.array],
    b0_ppl: Mapping[str, float],
    cand_ppl: Mapping[str, float],
    *,
    candidate_name: str,
    baseline_name: str,
    active_mem_gib: float,
    hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS,
) -> dict[str, Any]:
    """Pass-2 report: per-passage / domain / overall KL & Top-k, ΔPPL, Cosine / CKA, RL gates.

    Tensor keys: ``logits.<pid>`` ([T, V] or [1, T, V]), optional ``tokens.<pid>`` (must match
    if both sides have it) and ``hidden.L<layer>`` (all passages concatenated in corpus order).
    ``*_ppl`` map ``overall`` / ``ja`` / ``en`` / ``code`` to perplexities.
    """
    acc: dict[str, tuple[float, int, int, int]] = {
        d: (0.0, 0, 0, 0) for d in (*DOMAINS, "overall")
    }
    passages: dict[str, Any] = {}
    for pid, domain, _ in EVAL_PASSAGES:
        tk = f"tokens.{pid}"
        if (
            tk in ref_tensors
            and tk in cand_tensors
            and not mx.array_equal(ref_tensors[tk], cand_tensors[tk]).item()
        ):
            raise ValueError(f"token ids differ for passage {pid!r} (tokenizer mismatch)")
        kl, t1, t5, n = kl_and_topk(ref_tensors[f"logits.{pid}"], cand_tensors[f"logits.{pid}"])
        passages[pid] = {"domain": domain, **_kl_block(kl, t1, t5, n)}
        for key in (domain, "overall"):
            a_kl, a_t1, a_t5, a_n = acc[key]
            acc[key] = (a_kl + kl, a_t1 + t1, a_t5 + t5, a_n + n)

    def block(key: str) -> dict[str, Any]:
        kl_ppl: dict[str, Any] = _kl_block(*acc[key])
        b0, cand = float(b0_ppl[key]), float(cand_ppl[key])
        return kl_ppl | {"b0_ppl": b0, "cand_ppl": cand, "delta_ppl_pct": _delta_pct(b0, cand)}

    overall, domains = block("overall"), {d: block(d) for d in DOMAINS}
    n_tokens = int(overall["tokens"])
    representation: dict[str, dict[str, float]] = {}
    for layer in hook_layers:
        key = f"hidden.L{layer}"
        x = as_token_matrix(ref_tensors[key], n_tokens)
        y = as_token_matrix(cand_tensors[key], n_tokens)
        if x.shape != y.shape:
            raise ValueError(f"{key}: reference {x.shape} vs candidate {y.shape}")
        representation[f"L{layer}"] = {
            "dims": float(x.shape[1]),
            "cosine": mean_cosine(x, y),
            "cka": linear_cka(x, y),
        }

    gates = evaluate_rl_gates(
        overall_kl=float(overall["kl_mean"]),
        ja_delta_ppl_pct=float(domains["ja"]["delta_ppl_pct"]),
        en_delta_ppl_pct=float(domains["en"]["delta_ppl_pct"]),
        repr_metrics=representation,
        active_mem_gib=active_mem_gib,
    )
    return {
        "candidate": candidate_name,
        "baseline": baseline_name,
        "corpus_sha256": corpus_sha256(),
        "overall": overall,
        "domains": domains,
        "passages": passages,
        "representation": representation,
        "active_mem_gib": active_mem_gib,
        "rl_gates": gates,
        "rl_gates_passed": sum(gates.values()),
    }
