"""ADR-001 two-pass evaluation: fixed corpus, fidelity metrics, RL gates, Pass 1 / Pass 2."""

from mlx_qwen4_edge.eval.corpus import CORPUS_SHA256, EVAL_PASSAGES, corpus_sha256
from mlx_qwen4_edge.eval.metrics import (
    compare_tensors_against_ref,
    evaluate_rl_gates,
    kl_and_topk,
    linear_cka,
    mean_cosine,
)
from mlx_qwen4_edge.eval.two_pass import run_pass1_reference, run_pass2_compare

__all__ = [
    "CORPUS_SHA256",
    "EVAL_PASSAGES",
    "compare_tensors_against_ref",
    "corpus_sha256",
    "evaluate_rl_gates",
    "kl_and_topk",
    "linear_cka",
    "mean_cosine",
    "run_pass1_reference",
    "run_pass2_compare",
]
