"""248K-vocab Chunked-64 cross-entropy / GRPO logprob losses (P3-2 / Plan 003).

``lm_head(h)`` for ``V = 248,320`` materialises ``B * T * V`` FP32 logits (``2.83 GiB`` at
``B=2, T=512``). Every function here walks the sequence in ``chunk_size`` slices
``[s0:s1]`` under a checkpoint, so only one ``[B, chunk, V]`` logits block is alive at a
time in the forward pass and it is recomputed (not stored) in the backward pass.

Checkpointing rule (Probe 1, constraints A / B): integer ``targets`` and all
non-differentiated per-token arrays (masks, old / reference logprobs, advantages) are
**closed over** per chunk; only the hidden slice (and, for an ``nn.Module`` head, its
trainable parameters via ``nn.utils.checkpoint``) are differentiated arguments.
"""

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as module_checkpoint

DEFAULT_LOSS_CHUNK_SIZE = 64

LMHead = Callable[[mx.array], mx.array]
ChunkFn = Callable[[mx.array], mx.array]


def _checkpointed(lm_head: LMHead, fn: ChunkFn) -> ChunkFn:
    """``mx.checkpoint`` for plain callables; ``nn.utils.checkpoint`` for modules.

    Bare ``mx.checkpoint`` treats closed-over module weights as constants (no ``dW``), so a
    module head is routed through ``nn.utils.checkpoint`` which passes its
    ``trainable_parameters()`` explicitly (a frozen head adds nothing to the trace).
    """
    if isinstance(lm_head, nn.Module):
        return module_checkpoint(lm_head, fn)  # == nn.utils.checkpoint
    return mx.checkpoint(fn)


def _chunks(t_len: int, chunk_size: int) -> range:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    return range(0, t_len, chunk_size)


def _token_logprobs(lm_head: LMHead, h: mx.array, tgt: mx.array) -> mx.array:
    """FP32 ``log p(tgt)`` = ``picked - logsumexp`` for one ``[B, c, D]`` hidden chunk."""
    logits = lm_head(h).astype(mx.float32)
    picked = mx.take_along_axis(logits, tgt[..., None], axis=-1).squeeze(-1)
    return picked - mx.logsumexp(logits, axis=-1)


def _mask_denominator(loss_mask: mx.array) -> mx.array:
    return mx.maximum(loss_mask.astype(mx.float32).sum(), 1.0)


def chunked_cross_entropy(
    lm_head: LMHead,
    hidden: mx.array,
    targets: mx.array,
    *,
    loss_mask: mx.array | None = None,
    chunk_size: int = DEFAULT_LOSS_CHUNK_SIZE,
) -> mx.array:
    """Mean token NLL (FP32 scalar) without materialising ``[B, T, V]`` logits.

    ``hidden: [B, T, D]``, ``targets: [B, T]`` (int). ``loss_mask: [B, T]`` (bool / float)
    weights tokens and divides by ``max(sum(mask), 1)``; without it the mean is over
    ``B * T`` tokens.
    """
    b, t_len = targets.shape
    total = mx.array(0.0, dtype=mx.float32)
    for s0 in _chunks(t_len, chunk_size):
        s1 = min(s0 + chunk_size, t_len)
        tgt = targets[:, s0:s1]
        msk = None if loss_mask is None else loss_mask[:, s0:s1].astype(mx.float32)

        def _chunk(h: mx.array, _t: mx.array = tgt, _m: mx.array | None = msk) -> mx.array:
            nll = -_token_logprobs(lm_head, h, _t)
            return (nll if _m is None else nll * _m).sum()

        total = total + _checkpointed(lm_head, _chunk)(hidden[:, s0:s1])
    denom = mx.array(float(b * t_len)) if loss_mask is None else _mask_denominator(loss_mask)
    return total / denom


def chunked_token_logprobs(
    lm_head: LMHead,
    hidden: mx.array,
    targets: mx.array,
    *,
    chunk_size: int = DEFAULT_LOSS_CHUNK_SIZE,
) -> mx.array:
    """Per-token FP32 ``log p(targets)`` ``[B, T]``, chunk by chunk.

    Used for the P3-3 reference / old-policy logprob phase (wrap the result in
    ``mx.stop_gradient``); remains differentiable for policy-side use.
    """
    _, t_len = targets.shape
    parts = []
    for s0 in _chunks(t_len, chunk_size):
        s1 = min(s0 + chunk_size, t_len)
        tgt = targets[:, s0:s1]

        def _chunk(h: mx.array, _t: mx.array = tgt) -> mx.array:
            return _token_logprobs(lm_head, h, _t)

        parts.append(_checkpointed(lm_head, _chunk)(hidden[:, s0:s1]))
    return mx.concatenate(parts, axis=1)


def compute_grpo_advantages(
    rewards: mx.array, *, eps: float = 1e-6, std_floor: float = 0.0
) -> mx.array:
    """Group-normalised advantages ``(r - mean) / (std + eps)`` as FP32 ``[G, 1]``.

    Population std (``ddof = 0``); a constant-reward group yields exact zeros (no NaN).
    ``std_floor > 0`` (P3-3 Gate 1 Guard 2) divides by ``max(std, std_floor) + eps`` so
    near-tied groups (e.g. 4/4 correct differing only by a length bonus, ``std ~ 0.008``)
    are not amplified to ``|A| ~ 1``; ``0.0`` (default) is the original formula.
    """
    if std_floor < 0.0:
        raise ValueError(f"std_floor must be >= 0, got {std_floor}")
    r = rewards.astype(mx.float32).reshape(-1)
    centred = r - r.mean()
    std = mx.sqrt(mx.mean(centred * centred))
    if std_floor > 0.0:
        denom = mx.maximum(std, mx.array(std_floor, dtype=mx.float32)) + eps
    else:
        denom = std + eps
    return (centred / denom).reshape(-1, 1)


def chunked_grpo_loss(
    lm_head: LMHead,
    hidden: mx.array,
    targets: mx.array,
    loss_mask: mx.array,
    old_logprobs: mx.array,
    ref_logprobs: mx.array,
    advantages: mx.array,
    *,
    chunk_size: int = DEFAULT_LOSS_CHUNK_SIZE,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> mx.array:
    """Clipped GRPO objective + Schulman k3 KL to the reference policy (FP32 scalar).

    Per token: ``ratio = exp(lp - old_lp)``,
    ``surr = min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)``,
    ``kl = exp(ref_lp - lp) - (ref_lp - lp) - 1`` (>= 0, unbiased),
    ``loss = sum((-surr + beta_kl * kl) * mask) / max(sum(mask), 1)``.
    ``advantages``: ``[B]`` or ``[B, 1]`` (broadcast over tokens).
    """
    b, t_len = targets.shape
    adv = advantages.astype(mx.float32).reshape(b, 1)
    mask = loss_mask.astype(mx.float32)
    total = mx.array(0.0, dtype=mx.float32)
    for s0 in _chunks(t_len, chunk_size):
        s1 = min(s0 + chunk_size, t_len)
        closed = (
            targets[:, s0:s1],
            mask[:, s0:s1],
            old_logprobs[:, s0:s1].astype(mx.float32),
            ref_logprobs[:, s0:s1].astype(mx.float32),
        )

        def _chunk(h: mx.array, _c: tuple[mx.array, ...] = closed) -> mx.array:
            tgt, m, old_lp, ref_lp = _c
            lp = _token_logprobs(lm_head, h, tgt)
            ratio = mx.exp(lp - old_lp)
            clipped = mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr = mx.minimum(ratio * adv, clipped * adv)
            dkl = ref_lp - lp
            kl = mx.exp(dkl) - dkl - 1.0
            return ((-surr + beta_kl * kl) * m).sum()

        total = total + _checkpointed(lm_head, _chunk)(hidden[:, s0:s1])
    return total / _mask_denominator(mask)
