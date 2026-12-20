"""48GB single-Mac GRPO trainer for frozen-E3b LoRA (P3-3 / Plan 003 §P3-3-3).

One iteration per prompt (all on one M5 Pro, ``wired_limit = 37.44 GiB``):

1. **Rollout** (``model.eval()``): ``G`` trajectories on the tiled prompt ``[G, P]``
   (identical prompts -> zero padding) with ``mx.async_eval`` pipelined batched decode
   and a 4-bit QSA KV cache. Each trajectory stops at its OWN first EOS (incl.
   ``<|im_end|>``): the EOS is kept as its last token (it is what teaches the policy to
   stop), later tokens are never appended, so nothing post-EOS reaches rewards / loss / KL.
2. **Rewards** (``rewards.score_trajectory``) -> Dynamic Skip when the population
   ``std(r) < min_reward_std`` (no backward pass, weights untouched).
3. **Unified on-policy update** (``model.train()``, optional ``patch_qwen4_gdn_vjp``):
   ``ref_lp`` (``lora_disabled``), ``old_lp`` and the loss forward ALL go through
   ``forward_hidden_checkpointed`` + Chunked-64 logprobs, so there is no train / eval MoE
   router drift: with ``init_b_std = 0`` step 0 gives exactly ``mean_kl == 0`` and
   ``mean_ratio == 1``. Advantages use ``std_floor`` (Gate 1 Guard 2); ``B = 1`` x ``G``
   gradient accumulation (mean over the group), global-norm clipping, AdamW.

``mlx_lm`` is only imported lazily (``make_sampler`` when no sampler is injected; the
GDN patch), so CT 109 tests run the whole loop on a mock Qwen4 with a pure-MLX sampler.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from pydantic import BaseModel, ConfigDict, Field

from mlx_qwen4_edge.runtime.kv_quant import make_adaptive_kv_cache, make_qwen4_kv_cache
from mlx_qwen4_edge.training.chunked_loss import (
    DEFAULT_LOSS_CHUNK_SIZE,
    chunked_grpo_loss,
    chunked_token_logprobs,
    compute_grpo_advantages,
)
from mlx_qwen4_edge.training.gated_delta_vjp import patch_qwen4_gdn_vjp
from mlx_qwen4_edge.training.lora import (
    LoRAConfig,
    attach_qwen4_lora,
    forward_hidden_checkpointed,
    lora_disabled,
    lora_summary,
    save_lora_adapters,
)
from mlx_qwen4_edge.training.rewards import score_trajectory
from mlx_qwen4_edge.training.rlvr_data import RLVRItem, assert_zero_leak

GIB = 1024**3
IM_END = "<|im_end|>"
METRICS_FILE = "grpo_metrics.jsonl"
SUMMARY_FILE = "grpo_summary.json"
FINAL_ADAPTER = "adapters_final.safetensors"
TASKS = ("gsm8k", "ja_mc")

Sampler = Callable[[mx.array], mx.array]
CacheFactory = Callable[[], Any]


class GRPOConfig(BaseModel):
    """Production defaults: Gate 1 Guards 2 & 3 (``std_floor``, Dynamic Skip, low lr)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_size: int = Field(default=4, ge=2)
    lr: float = Field(default=5e-6, gt=0.0)
    beta_kl: float = Field(default=0.04, ge=0.0)
    clip_eps: float = Field(default=0.2, gt=0.0)
    std_floor: float = Field(default=0.25, ge=0.0)
    min_reward_std: float = Field(default=0.05, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    target_updates: int = Field(default=64, ge=1)
    max_prompts: int | None = Field(default=None, ge=1)
    save_every: int = Field(default=16, ge=1)
    rollout_temp: float = Field(default=0.7, ge=0.0)
    rollout_top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    rollout_kv_bits: int | None = 4
    loss_chunk_size: int = Field(default=DEFAULT_LOSS_CHUNK_SIZE, ge=1)
    seed: int = 42


@dataclass
class RolloutTrajectory:
    gen_ids: list[int]  # generated tokens up to and including this trajectory's own EOS
    text: str  # decoded reply without the EOS
    gen_len: int
    finish_reason: Literal["stop", "length"]


# --------------------------------------------------------------------------------------
# Tokenizer helpers
# --------------------------------------------------------------------------------------
def eos_token_ids(tokenizer: Any) -> set[int]:
    """``eos_token_id`` (int or list) + ``eos_token_ids`` + ``<|im_end|>`` when known."""
    ids: set[int] = set()
    for attr in ("eos_token_id", "eos_token_ids"):
        value = getattr(tokenizer, attr, None)
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple, set)):
            ids.update(int(v) for v in value)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        tid = convert(IM_END)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
            ids.add(tid)
    if not ids:
        raise ValueError("tokenizer exposes no EOS token id")
    return ids


def encode_chat_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """Single user turn through the chat template (thinking off), as in P3-1 ``serve``."""
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(tokenizer.encode(text, add_special_tokens=False))
    return list(tokenizer.encode(prompt))


# --------------------------------------------------------------------------------------
# Rollout
# --------------------------------------------------------------------------------------
def _default_rollout_cache(
    model: Any, kv_bits: int | None, prompt_tokens: int, max_tokens: int
) -> Any:
    """``None`` (recompute) for models without ``make_cache``; else BF16 / QSA-quantized."""
    if not hasattr(model, "make_cache"):
        return None
    if kv_bits is None:
        return make_qwen4_kv_cache(model, kv_bits=None)
    cache, _ = make_adaptive_kv_cache(
        model, prompt_tokens=prompt_tokens, max_tokens=max_tokens, explicit_kv_bits=kv_bits
    )
    return cache


def batched_rollout(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    *,
    group_size: int = 4,
    max_tokens: int = 512,
    temp: float = 0.7,
    top_p: float = 0.95,
    kv_bits: int | None = 4,
    sampler: Sampler | None = None,
    cache_factory: CacheFactory | None = None,
) -> list[RolloutTrajectory]:
    """``G`` sampled continuations of one prompt with strict per-trajectory EOS stops.

    ``sampler(logprobs [G, V]) -> tokens [G]`` (default ``mlx_lm`` ``make_sampler``).
    ``cache_factory() -> cache`` overrides the KV cache (``None`` result = no cache: the
    full ``[G, P + n]`` sequence is re-run each step, for cache-less test models).
    """
    if not prompt_ids:
        raise ValueError("empty prompt")
    if group_size < 1 or max_tokens < 1:
        raise ValueError(f"group_size={group_size} and max_tokens={max_tokens} must be >= 1")
    sample: Sampler
    if sampler is None:
        from mlx_lm.sample_utils import make_sampler  # type: ignore[import-not-found]

        sample = make_sampler(temp=temp, top_p=top_p)
    else:
        sample = sampler
    eos = eos_token_ids(tokenizer)
    if cache_factory is not None:
        cache = cache_factory()
    else:
        cache = _default_rollout_cache(model, kv_bits, len(prompt_ids), max_tokens)

    def next_tokens(inputs: mx.array) -> mx.array:
        logits = model(inputs, cache=cache)[:, -1, :].astype(mx.float32)
        return sample(logits - mx.logsumexp(logits, axis=-1, keepdims=True))

    history = mx.array([list(prompt_ids)] * group_size)  # [G, P]: identical, no padding
    gen: list[list[int]] = [[] for _ in range(group_size)]
    finish: list[Literal["stop", "length"] | None] = [None] * group_size
    y = next_tokens(history)
    mx.async_eval(y)
    for n in range(max_tokens):
        nxt: mx.array | None = None
        if n + 1 < max_tokens:  # dispatch step n+1 before reading step n (pipelining)
            if cache is None:
                history = mx.concatenate([history, y[:, None].astype(history.dtype)], axis=1)
                nxt = next_tokens(history)
            else:
                nxt = next_tokens(y[:, None])
            mx.async_eval(nxt)
        for i, tok in enumerate(y.tolist()):  # type: ignore[union-attr]
            if finish[i] is not None:
                continue  # post-EOS tokens are never appended
            gen[i].append(int(tok))
            if int(tok) in eos:
                finish[i] = "stop"
        if all(f is not None for f in finish) or nxt is None:
            break
        y = nxt
    out: list[RolloutTrajectory] = []
    for ids, fin in zip(gen, finish, strict=True):
        body = ids[:-1] if fin == "stop" else ids
        out.append(RolloutTrajectory(ids, tokenizer.decode(body), len(ids), fin or "length"))
    return out


def build_trajectory_tensors(
    prompt_ids: Sequence[int], gen_ids: Sequence[int]
) -> tuple[mx.array, mx.array, mx.array]:
    """``(inp [1, L], tgt [1, L], response_mask [1, L])`` with ``L = P + len(gen) - 1``.

    ``response_mask`` is ``1`` exactly on the ``len(gen_ids)`` positions whose target is a
    generated token and ``0`` on every prompt-token target.
    """
    if not prompt_ids or not gen_ids:
        raise ValueError("prompt_ids and gen_ids must both be non-empty")
    seq = [int(t) for t in prompt_ids] + [int(t) for t in gen_ids]
    n_prompt_tgt = len(prompt_ids) - 1
    mask = [0.0] * n_prompt_tgt + [1.0] * len(gen_ids)
    return mx.array([seq[:-1]]), mx.array([seq[1:]]), mx.array([mask], dtype=mx.float32)


def clip_grad_norm(grads: Any, max_norm: float) -> tuple[Any, float]:
    """Global-L2 clip: returns ``(grads * min(1, max_norm / norm), norm)``; no-op below."""
    flat: list[tuple[str, mx.array]] = tree_flatten(grads)  # type: ignore[assignment]
    if not flat:
        return grads, 0.0
    sq = mx.sum(mx.stack([mx.sum(g.astype(mx.float32) ** 2) for _, g in flat]))
    norm = float(np.array(mx.sqrt(sq)))
    if not np.isfinite(norm):
        raise FloatingPointError(f"non-finite gradient norm: {norm}")
    if norm <= max_norm:
        return grads, norm
    scale = max_norm / (norm + 1e-6)
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads), norm


# --------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------
@dataclass
class PerTaskStats:
    attempted: int = 0
    skipped: int = 0
    updated: int = 0
    trajectories: int = 0
    reward_sum: float = 0.0
    correct_total: int = 0
    trunc_total: int = 0

    def as_dict(self) -> dict[str, Any]:
        n = self.trajectories
        return {
            "attempted": self.attempted,
            "skipped": self.skipped,
            "updated": self.updated,
            "trajectories": n,
            "reward_sum": self.reward_sum,
            "correct_total": self.correct_total,
            "trunc_total": self.trunc_total,
            "skip_rate": self.skipped / self.attempted if self.attempted else 0.0,
            "mean_reward": self.reward_sum / n if n else 0.0,
            "accuracy": self.correct_total / n if n else 0.0,
            "trunc_rate": self.trunc_total / n if n else 0.0,
        }


@dataclass
class TaskTracker:
    tasks: dict[str, PerTaskStats] = field(
        default_factory=lambda: {t: PerTaskStats() for t in TASKS}
    )

    def update(
        self,
        task: str,
        *,
        rewards: Sequence[float],
        correct: Sequence[bool],
        truncated: Sequence[bool],
        skipped: bool,
    ) -> None:
        s = self.tasks.setdefault(task, PerTaskStats())
        s.attempted += 1
        s.skipped += int(skipped)
        s.updated += int(not skipped)
        s.trajectories += len(rewards)
        s.reward_sum += float(sum(rewards))
        s.correct_total += sum(bool(c) for c in correct)
        s.trunc_total += sum(bool(t) for t in truncated)

    def update_from_record(self, record: dict[str, Any]) -> None:
        self.update(
            record["task"],
            rewards=record["rewards"],
            correct=record["correct"],
            truncated=record["truncated"],
            skipped=record["skipped"],
        )

    def as_dict(self) -> dict[str, dict[str, Any]]:
        total = PerTaskStats()
        for s in self.tasks.values():
            for k in ("attempted", "skipped", "updated", "trajectories"):
                setattr(total, k, getattr(total, k) + getattr(s, k))
            total.reward_sum += s.reward_sum
            total.correct_total += s.correct_total
            total.trunc_total += s.trunc_total
        return {**{t: s.as_dict() for t, s in self.tasks.items()}, "total": total.as_dict()}


# --------------------------------------------------------------------------------------
# One GRPO step
# --------------------------------------------------------------------------------------
def _lm_head(model: Any) -> Any:
    head = getattr(model, "lm_head", None)
    return head if head is not None else model.model.embed_tokens.as_linear


def _peak_gib() -> float:
    return mx.get_peak_memory() / GIB


def run_grpo_step(
    model: nn.Module,
    tokenizer: Any,
    optimizer: optim.Optimizer,
    item: RLVRItem,
    *,
    config: GRPOConfig,
    sampler: Sampler | None = None,
    cache_factory: CacheFactory | None = None,
    use_gdn_vjp_patch: bool = True,
) -> dict[str, Any]:
    """Rollout -> rewards -> (Dynamic Skip | unified on-policy GRPO update). Telemetry dict."""
    t0 = time.perf_counter()
    prompt_ids = encode_chat_prompt(tokenizer, item.prompt)
    model.eval()
    trajs = batched_rollout(
        model,
        tokenizer,
        prompt_ids,
        group_size=config.group_size,
        max_tokens=item.max_tokens,
        temp=config.rollout_temp,
        top_p=config.rollout_top_p,
        kv_bits=config.rollout_kv_bits,
        sampler=sampler,
        cache_factory=cache_factory,
    )
    gc.collect()
    mx.clear_cache()  # drop the rollout KV cache before the training graph
    scores = [
        score_trajectory(item, t.text, finish_reason=t.finish_reason, gen_len=t.gen_len)
        for t in trajs
    ]
    rewards = np.array([s.reward for s in scores], dtype=np.float64)
    reward_std = float(rewards.std())  # population std, as in the advantages
    record: dict[str, Any] = {
        "id": item.id,
        "task": item.task,
        "prompt_tokens": len(prompt_ids),
        "rewards": rewards.tolist(),
        "correct": [s.correct for s in scores],
        "truncated": [s.truncated for s in scores],
        "extracted": [s.extracted for s in scores],
        "gen_lens": [t.gen_len for t in trajs],
        "finish_reasons": [t.finish_reason for t in trajs],
        "reward_mean": float(rewards.mean()),
        "reward_std": reward_std,
        "rollout_sec": round(time.perf_counter() - t0, 4),
    }
    if reward_std < config.min_reward_std:
        record.update(skipped=True, skip_reason="reward_std_below_min", peak_mem_gib=_peak_gib())
        return record

    t1 = time.perf_counter()
    adv = compute_grpo_advantages(mx.array(rewards.astype(np.float32)), std_floor=config.std_floor)
    head = _lm_head(model)
    cs = config.loss_chunk_size
    g = len(trajs)
    acc: Any = None
    losses: list[float] = []
    kl_sum = ratio_sum = n_tok = 0.0
    ref_old_diff = drift = 0.0
    patch = patch_qwen4_gdn_vjp() if use_gdn_vjp_patch else contextlib.nullcontext()
    with patch:
        model.train()
        try:
            for i, traj in enumerate(trajs):
                inp, tgt, mask = build_trajectory_tensors(prompt_ids, traj.gen_ids)
                with lora_disabled(model):  # frozen reference policy, zero extra RAM
                    h_ref = forward_hidden_checkpointed(model, inp, use_checkpoint=False)
                    ref_lp = mx.stop_gradient(
                        chunked_token_logprobs(head, h_ref, tgt, chunk_size=cs)
                    )
                h_old = forward_hidden_checkpointed(model, inp, use_checkpoint=False)
                old_lp = mx.stop_gradient(chunked_token_logprobs(head, h_old, tgt, chunk_size=cs))
                mx.eval(ref_lp, old_lp)
                del h_ref, h_old
                adv_i = adv[i : i + 1]

                def loss_fn(
                    _inp: mx.array,
                    _tgt: mx.array = tgt,
                    _mask: mx.array = mask,
                    _old: mx.array = old_lp,
                    _ref: mx.array = ref_lp,
                    _adv: mx.array = adv_i,
                ) -> tuple[mx.array, mx.array]:
                    h = forward_hidden_checkpointed(model, _inp, use_checkpoint=True)
                    loss = chunked_grpo_loss(
                        head, h, _tgt, _mask, _old, _ref, _adv,
                        chunk_size=cs, clip_eps=config.clip_eps, beta_kl=config.beta_kl,
                    )  # fmt: skip
                    return loss, mx.stop_gradient(h)

                (loss, h_new), grads = nn.value_and_grad(model, loss_fn)(inp)
                new_lp = chunked_token_logprobs(head, h_new, tgt, chunk_size=cs)
                ratio = mx.exp(new_lp - old_lp)
                dkl = ref_lp - new_lp
                # Schulman k3 on the response tokens. expm1(d) - d == exp(d) - d - 1, but
                # the naive FP32 form rounds to exactly 0 for |d| < ~3e-4 (early-RL regime)
                kl = mx.expm1(dkl) - dkl
                scaled = tree_map(lambda x: x.astype(mx.float32) / g, grads)
                acc = scaled if acc is None else tree_map(mx.add, acc, scaled)
                stats = mx.stack(
                    [
                        (kl * mask).sum(),
                        (ratio * mask).sum(),
                        mask.sum(),
                        mx.max(mx.abs(ref_lp - old_lp) * mask),
                        mx.max(mx.abs(new_lp - old_lp) * mask),
                    ]
                )
                mx.eval(loss, acc, stats)
                kl_i, ratio_i, tok_i, diff_i, drift_i = (float(v) for v in stats.tolist())  # type: ignore[union-attr]
                kl_sum += kl_i
                ratio_sum += ratio_i
                n_tok += tok_i
                ref_old_diff = max(ref_old_diff, diff_i)
                drift = max(drift, drift_i)
                losses.append(float(np.array(loss)))
                del grads, scaled, h_new, new_lp, ratio, kl, ref_lp, old_lp
        finally:
            model.eval()

    # FP32 group-mean grads -> clip -> cast to each (BF16) LoRA param dtype for AdamW
    clipped, grad_norm = clip_grad_norm(acc, config.max_grad_norm)
    clipped = tree_map(lambda a, p: a.astype(p.dtype), clipped, model.trainable_parameters())
    optimizer.update(model, clipped)
    mx.eval(model.trainable_parameters(), optimizer.state)
    del acc, clipped
    gc.collect()
    mx.clear_cache()
    record.update(
        skipped=False,
        advantages=[float(a) for a in np.array(adv).reshape(-1)],
        loss=float(np.mean(losses)),
        mean_kl=kl_sum / max(n_tok, 1.0),
        mean_ratio=ratio_sum / max(n_tok, 1.0),
        ref_old_max_abs_diff=ref_old_diff,
        policy_drift_max_abs=drift,
        response_tokens=int(n_tok),
        grad_norm=grad_norm,
        grad_clipped=grad_norm > config.max_grad_norm,
        update_sec=round(time.perf_counter() - t1, 4),
        peak_mem_gib=_peak_gib(),
    )
    return record


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------
def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_grpo_training(
    model: nn.Module,
    tokenizer: Any,
    pool: Sequence[RLVRItem],
    out_dir: Path,
    *,
    config: GRPOConfig,
    lora_config: LoRAConfig | None = None,
    holdout_path: Path | None = None,
    calib_path: Path | None = None,
    sampler: Sampler | None = None,
    cache_factory: CacheFactory | None = None,
    use_gdn_vjp_patch: bool = True,
) -> dict[str, Any]:
    """Iterate ``pool`` until ``target_updates`` real updates (or ``max_prompts`` / pool end).

    The leak gate (``assert_zero_leak``) runs BEFORE any rollout when both corpus paths
    are given. LoRA is attached with ``lora_config`` if the model has none yet. Writes
    ``grpo_metrics.jsonl`` (one record per prompt with a ``per_task_stats`` snapshot),
    ``adapters_step_XXXX.safetensors`` every ``save_every`` updates, then
    ``adapters_final.safetensors`` and ``grpo_summary.json``.
    """
    if (holdout_path is None) != (calib_path is None):
        raise ValueError("holdout_path and calib_path must be given together")
    if not pool:
        raise ValueError("empty RLVR pool")
    leak_check: dict[str, Any] | None = None
    if holdout_path is not None and calib_path is not None:
        leak_check = assert_zero_leak(pool, holdout_path=holdout_path, calib_path=calib_path)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if lora_summary(model)["wrapped_modules"] == 0:
        attach_qwen4_lora(model, lora_config or LoRAConfig())
    lora_info = lora_summary(model)
    mx.random.seed(config.seed)
    optimizer = optim.AdamW(learning_rate=config.lr, weight_decay=0.0)
    tracker = TaskTracker()
    metrics_path = out_dir / METRICS_FILE
    metrics_path.write_text("", encoding="utf-8")
    t0 = time.perf_counter()
    updates = prompts = 0
    checkpoints: list[str] = []
    stop_reason = "pool_exhausted"
    meta = {"grpo_config": config.model_dump_json()}

    for item in pool:
        if updates >= config.target_updates:
            stop_reason = "target_updates"
            break
        if config.max_prompts is not None and prompts >= config.max_prompts:
            stop_reason = "max_prompts"
            break
        record = run_grpo_step(
            model,
            tokenizer,
            optimizer,
            item,
            config=config,
            sampler=sampler,
            cache_factory=cache_factory,
            use_gdn_vjp_patch=use_gdn_vjp_patch,
        )
        prompts += 1
        updates += int(not record["skipped"])
        tracker.update_from_record(record)
        record.update(step=prompts, updates_done=updates, per_task_stats=tracker.as_dict())
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if not record["skipped"] and updates % config.save_every == 0:
            ckpt = out_dir / f"adapters_step_{updates:04d}.safetensors"
            save_lora_adapters(
                model, ckpt, config=lora_config, metadata={**meta, "updates": str(updates)}
            )
            checkpoints.append(str(ckpt))
    if updates >= config.target_updates:
        stop_reason = "target_updates"

    final = save_lora_adapters(
        model,
        out_dir / FINAL_ADAPTER,
        config=lora_config,
        metadata={**meta, "updates": str(updates)},
    )
    summary: dict[str, Any] = {
        "config": config.model_dump(),
        "lora": lora_info,
        "leak_check": leak_check,
        "pool_size": len(pool),
        "prompts_seen": prompts,
        "updates_done": updates,
        "stop_reason": stop_reason,
        "per_task_stats": tracker.as_dict(),
        "checkpoints": checkpoints,
        "final_adapter": str(final),
        "metrics_file": str(metrics_path),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "peak_mem_gib": _peak_gib(),
    }
    _atomic_write_json(out_dir / SUMMARY_FILE, summary)
    return summary
