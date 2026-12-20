"""P3-3 single-Mac GRPO trainer on the mock 4-layer Qwen4 (CPU, pure-MLX sampler, no mlx_lm)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from test_lora_training import MockQwen4, base_items, lora_items, max_abs

import mlx_qwen4_edge.training.grpo as grpo_mod
from mlx_qwen4_edge.cli import build_parser, main
from mlx_qwen4_edge.training import (
    GRPOConfig,
    LoRAConfig,
    RLVRItem,
    TaskTracker,
    attach_qwen4_lora,
    batched_rollout,
    build_trajectory_tensors,
    chunked_grpo_loss,
    chunked_token_logprobs,
    clip_grad_norm,
    compute_grpo_advantages,
    forward_hidden_checkpointed,
    load_lora_adapters,
    lora_disabled,
    run_grpo_step,
    run_grpo_training,
)

EOS, IM_END, POST = 95, 94, 66  # POST: token a trajectory "emits" after its own EOS
A, B, MARU = 0, 1, 22
DECODE = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 20: " ", 21: "#", MARU: "。"}
DECODE |= {10 + d: str(d) for d in range(10)}


class ToyTokenizer:
    eos_token_id = EOS
    unk_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int:
        return IM_END if token == "<|im_end|>" else -1

    def encode(self, text: str) -> list[int]:
        return [30 + ord(c) % 30 for c in text]  # 30..59: never EOS / POST

    def decode(self, ids: list[int]) -> str:
        return "".join(DECODE.get(i, "x") for i in ids)


class RolloutMock(MockQwen4):
    """Mock Qwen4 with an ``mlx_lm``-style ``__call__``; records each call's input length."""

    def __init__(self) -> None:
        super().__init__()
        self.spy = SimpleNamespace(lens=[])

    def __call__(self, inputs: mx.array, cache: Any = None) -> mx.array:
        self.spy.lens.append(int(inputs.shape[1]))
        return self.lm_head(forward_hidden_checkpointed(self, inputs, use_checkpoint=False))


def rollout_model(seed: int = 0, lora: LoRAConfig | None = None) -> RolloutMock:
    mx.random.seed(seed)
    model = RolloutMock()
    mx.eval(model.parameters())
    if lora is not None:
        attach_qwen4_lora(model, lora)
    return model


class ScriptedSampler:
    """Pure-MLX sampler: rollout ``r`` trajectory ``i`` emits ``rollouts[r][i][n]`` at step n.

    A new rollout starts on each prefill call (model input length > 1 in cache mode).
    Past the script it keeps emitting ``POST`` so post-EOS leakage would be visible.
    """

    def __init__(self, model: RolloutMock, rollouts: list[list[list[int]]], cacheless=False):
        self.model, self.rollouts, self.cacheless = model, rollouts, cacheless
        self.r, self.n, self.calls = -1, 0, 0

    def __call__(self, logprobs: mx.array) -> mx.array:
        assert logprobs.ndim == 2 and logprobs.dtype == mx.float32
        if self.r < 0 or (not self.cacheless and self.model.spy.lens[-1] > 1):
            self.r, self.n = self.r + 1, 0
        script = self.rollouts[self.r % len(self.rollouts)]
        toks = [s[self.n] if self.n < len(s) else POST for s in script]
        self.n += 1
        self.calls += 1
        return mx.array(toks, dtype=mx.uint32)


def ja_item(id_: str = "j", gold: str = "A", question: str = "Q?") -> RLVRItem:
    return RLVRItem(
        id=id_, task="ja_mc", question=question, prompt=question, gold_answer=gold, max_tokens=6
    )


def gsm_item(id_: str = "g", gold: str = "7") -> RLVRItem:
    return RLVRItem(id=id_, task="gsm8k", question=id_, prompt="P?", gold_answer=gold, max_tokens=6)


VARIED = [[A, EOS], [B, EOS], [A, MARU, EOS], [10] * 6]  # rewards 1.1, 0, 1.1, -0.5
TIED = [[A, EOS]] * 4  # 4/4 identical -> std 0 -> Dynamic Skip
TOK = ToyTokenizer()


# --------------------------------------------------------------------------------------
# Rollout: strict per-trajectory EOS
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("cacheless", [False, True])
def test_batched_rollout_strict_per_trajectory_eos(cacheless: bool) -> None:
    model = rollout_model()
    scripts = [
        [A, EOS, POST, POST, POST],  # stop at step 1 -> len 2
        [B, 2, 3, 4, EOS, POST],  # len 5
        [MARU, MARU, IM_END, POST],  # <|im_end|> counts as EOS -> len 3
        [10] * 8,  # never stops -> length
    ]
    sampler = ScriptedSampler(model, [scripts], cacheless=cacheless)
    prompt = TOK.encode("Hi!")
    with mx.stream(mx.cpu):
        trajs = batched_rollout(
            model, TOK, prompt, group_size=4, max_tokens=8, sampler=sampler,
            cache_factory=(lambda: None) if cacheless else (lambda: []),
        )  # fmt: skip
    assert [t.gen_len for t in trajs] == [2, 5, 3, 8]
    assert [t.finish_reason for t in trajs] == ["stop", "stop", "stop", "length"]
    assert trajs[0].gen_ids == [A, EOS] and trajs[2].gen_ids == [MARU, MARU, IM_END]
    assert all(POST not in t.gen_ids for t in trajs)  # zero post-EOS tokens
    assert [t.text for t in trajs] == ["A", "BCDE", "。。", "0" * 8]  # EOS not decoded
    lens = model.spy.lens
    if cacheless:  # full [G, P + n] recompute
        assert lens == list(range(len(prompt), len(prompt) + len(lens)))
    else:  # [G, P] prefill, then pipelined [G, 1] decode steps
        assert lens[0] == len(prompt) and set(lens[1:]) == {1} and len(lens) == 8


def test_batched_rollout_stops_early_and_validates() -> None:
    model = rollout_model()
    sampler = ScriptedSampler(model, [[[EOS], [A, EOS], [EOS], [EOS]]])
    with mx.stream(mx.cpu):
        trajs = batched_rollout(
            model, TOK, [31, 32], max_tokens=50, sampler=sampler, cache_factory=lambda: []
        )
    assert [t.gen_len for t in trajs] == [1, 2, 1, 1] and trajs[0].text == ""
    assert sampler.calls <= 3  # all stopped at step 1: no 50-step decode
    with pytest.raises(ValueError, match="empty prompt"):
        batched_rollout(model, TOK, [], sampler=sampler)
    with pytest.raises(ValueError, match="EOS"):
        batched_rollout(model, SimpleNamespace(), [1], sampler=sampler, cache_factory=lambda: [])


def test_trajectory_tensors_and_masked_tokens_have_zero_effect() -> None:
    prompt, gen = [30, 31, 32, 33], [A, B, EOS]
    inp, tgt, mask = build_trajectory_tensors(prompt, gen)
    assert inp.shape == tgt.shape == mask.shape == (1, 6)
    assert inp.tolist() == [[30, 31, 32, 33, A, B]] and tgt.tolist() == [[31, 32, 33, A, B, EOS]]
    assert mask.tolist() == [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]
    assert float(mask.sum()) == len(gen)
    with pytest.raises(ValueError):
        build_trajectory_tensors(prompt, [])

    model = rollout_model(lora=LoRAConfig(init_b_std=1e-2))
    pad = mx.full((1, 3), POST)
    inp2 = mx.concatenate([inp, pad], axis=1)  # post-EOS garbage, masked out
    tgt2 = mx.concatenate([tgt, pad], axis=1)
    mask2 = mx.concatenate([mask, mx.zeros((1, 3))], axis=1)

    def loss_and_kl(i: mx.array, t: mx.array, m: mx.array) -> tuple[float, float]:
        with lora_disabled(model):
            ref = chunked_token_logprobs(model.lm_head, forward_hidden_checkpointed(model, i), t)
        lp = chunked_token_logprobs(model.lm_head, forward_hidden_checkpointed(model, i), t)
        old = lp + 0.05  # off-policy so the ratio / clip terms are exercised
        loss = chunked_grpo_loss(model.lm_head, forward_hidden_checkpointed(model, i), t, m,
                                 old, ref, mx.array([[1.0]]), chunk_size=4)  # fmt: skip
        d = ref - lp
        kl = ((mx.exp(d) - d - 1.0) * m).sum() / m.sum()
        return float(np.array(loss)), float(np.array(kl))

    with mx.stream(mx.cpu):
        l1, k1 = loss_and_kl(inp, tgt, mask)
        l2, k2 = loss_and_kl(inp2, tgt2, mask2)
    assert k1 > 0 and l1 == pytest.approx(l2, abs=1e-6) and k1 == pytest.approx(k2, abs=1e-7)


# --------------------------------------------------------------------------------------
# On-policy identity, Dynamic Skip, std_floor, clipping
# --------------------------------------------------------------------------------------
def test_step0_unified_on_policy_identity() -> None:
    model = rollout_model(lora=LoRAConfig())  # production init_b_std = 0
    lora0 = {k: mx.array(v) for k, v in lora_items(model).items()}
    base0 = base_items(model)
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.0)
    with mx.stream(mx.cpu):
        rec = run_grpo_step(
            model, TOK, opt, ja_item(), config=GRPOConfig(),
            sampler=ScriptedSampler(model, [VARIED]), cache_factory=lambda: [],
            use_gdn_vjp_patch=False,
        )  # fmt: skip
    assert rec["rewards"] == pytest.approx([1.1, 0.0, 1.1, -0.5])
    assert rec["skipped"] is False and rec["response_tokens"] == 2 + 2 + 3 + 6
    assert rec["ref_old_max_abs_diff"] == 0.0  # LoRA(B=0) == frozen reference, bit-exact
    assert rec["policy_drift_max_abs"] == 0.0  # checkpointed update fwd == old_lp fwd
    assert rec["mean_kl"] == 0.0 and rec["mean_ratio"] == 1.0
    assert np.isfinite(rec["loss"]) and rec["grad_norm"] > 0
    after = lora_items(model)
    assert all(max_abs(after[k], lora0[k]) > 0 for k in lora0 if k.endswith("lora_b"))
    assert all(max_abs(after[k], lora0[k]) == 0 for k in lora0 if k.endswith("lora_a"))
    base1 = base_items(model)
    assert all(mx.array_equal(base1[k], base0[k]).item() for k in base0)
    assert not model.training  # restored to eval after the update


def test_dynamic_skip_leaves_weights_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    model = rollout_model(lora=LoRAConfig(init_b_std=1e-3))
    before = {k: mx.array(v) for k, v in lora_items(model).items()}

    def no_backward(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("skipped step must not run the training forward")

    monkeypatch.setattr(grpo_mod, "forward_hidden_checkpointed", no_backward)
    with mx.stream(mx.cpu):
        rec = run_grpo_step(
            model, TOK, optim.AdamW(learning_rate=1.0), ja_item(), config=GRPOConfig(),
            sampler=ScriptedSampler(model, [TIED]), cache_factory=lambda: [],
            use_gdn_vjp_patch=False,
        )  # fmt: skip
    assert rec["skipped"] is True and rec["reward_std"] == 0.0
    assert "loss" not in rec
    after = lora_items(model)
    assert all(mx.array_equal(after[k], before[k]).item() for k in before)


def test_std_floor_suppresses_near_tie_amplification() -> None:
    near_tie = mx.array([1.1, 1.09, 1.1, 1.095])  # 4/4 correct, length-bonus jitter only
    raw = np.array(compute_grpo_advantages(near_tie)).reshape(-1)
    floored = np.array(compute_grpo_advantages(near_tie, std_floor=0.25)).reshape(-1)
    assert np.abs(raw).max() > 1.0  # the Gate 1 Guard 2 blow-up
    assert np.abs(floored).max() < 0.05
    assert np.sign(floored).tolist() == np.sign(raw).tolist()  # ordering preserved
    spread = mx.array([1.0, 0.0, 1.0, -0.5])  # std 0.6 > floor: floor is inactive
    a0 = np.array(compute_grpo_advantages(spread))
    assert np.allclose(np.array(compute_grpo_advantages(spread, std_floor=0.25)), a0)
    r = np.array([1.0, 0.0, 1.0, -0.5], dtype=np.float32)  # default == PR-H formula
    assert np.allclose(a0.reshape(-1), (r - r.mean()) / (r.std() + 1e-6), atol=1e-6)
    with pytest.raises(ValueError):
        compute_grpo_advantages(spread, std_floor=-0.1)


def test_clip_grad_norm_scales_exactly_and_noops_below() -> None:
    grads = {"a": mx.array([3.0, 0.0]), "b": {"c": mx.array([[4.0]], dtype=mx.bfloat16)}}
    clipped, norm = clip_grad_norm(grads, 1.0)
    assert norm == pytest.approx(5.0)
    assert np.allclose(np.array(clipped["a"]), [0.6, 0.0], atol=1e-6)
    assert clipped["b"]["c"].dtype == mx.bfloat16
    assert float(np.array(clipped["b"]["c"].astype(mx.float32))[0, 0]) == pytest.approx(0.8, 1e-2)
    same, norm2 = clip_grad_norm(grads, 10.0)
    assert same is grads and norm2 == pytest.approx(5.0)  # untouched below threshold
    with pytest.raises(FloatingPointError):
        clip_grad_norm({"x": mx.array([float("nan")])}, 1.0)


def test_grpo_config_production_defaults() -> None:
    c = GRPOConfig()
    assert (c.group_size, c.lr, c.beta_kl, c.clip_eps) == (4, 5e-6, 0.04, 0.2)
    assert (c.std_floor, c.min_reward_std, c.max_grad_norm) == (0.25, 0.05, 1.0)
    assert (c.target_updates, c.save_every, c.rollout_kv_bits, c.loss_chunk_size) == (
        64, 16, 4, 64,
    )  # fmt: skip
    assert (c.rollout_temp, c.rollout_top_p, c.max_prompts, c.seed) == (0.7, 0.95, None, 42)
    assert LoRAConfig().init_b_std == 0.0
    with pytest.raises(ValueError):
        GRPOConfig(group_size=1)


def test_task_tracker_per_task_stats() -> None:
    t = TaskTracker()
    yes, no = True, False
    t.update("gsm8k", rewards=[1.05, 0.0, -0.5, 1.0], correct=[yes, no, no, yes],
             truncated=[no, no, yes, no], skipped=False)  # fmt: skip
    t.update("ja_mc", rewards=[1.1] * 4, correct=[yes] * 4, truncated=[no] * 4, skipped=True)
    d = t.as_dict()
    assert d["gsm8k"]["updated"] == 1 and d["gsm8k"]["trunc_total"] == 1
    assert d["gsm8k"]["mean_reward"] == pytest.approx(1.55 / 4)
    assert d["ja_mc"]["skip_rate"] == 1.0 and d["ja_mc"]["accuracy"] == 1.0
    assert d["total"]["attempted"] == 2 and d["total"]["skip_rate"] == 0.5


# --------------------------------------------------------------------------------------
# End-to-end training loop
# --------------------------------------------------------------------------------------
def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def test_end_to_end_two_update_grpo_training(tmp_path: Path) -> None:
    model = rollout_model()
    lora_cfg = LoRAConfig(init_b_std=0.0)
    pool = [gsm_item("g1"), ja_item("j1"), ja_item("j2", gold="B"), gsm_item("g2")]
    rollouts = [
        [[17, EOS], [18, EOS], [17, EOS], [10] * 6],  # g1: "7" right / "8" wrong / trunc
        TIED,  # j1 -> skipped
        [[B, EOS], [A, EOS], [B, MARU, EOS], [A, A, EOS]],  # j2: varied
    ]
    sampler = ScriptedSampler(model, rollouts)
    holdout = write_jsonl(tmp_path / "holdout.jsonl", [{"question": "unrelated holdout"}])
    calib = write_jsonl(tmp_path / "calib.jsonl", [{"text": "unrelated calib text"}])
    out = tmp_path / "run"
    cfg = GRPOConfig(lr=1e-3, target_updates=2, save_every=1)
    with mx.stream(mx.cpu):
        attach_qwen4_lora(model, lora_cfg)
        lora0 = {k: mx.array(v) for k, v in lora_items(model).items()}
        base0 = base_items(model)
        summary = run_grpo_training(
            model, TOK, pool, out, config=cfg, lora_config=lora_cfg,
            holdout_path=holdout, calib_path=calib, sampler=sampler,
            cache_factory=lambda: [], use_gdn_vjp_patch=False,
        )  # fmt: skip

    assert summary["updates_done"] == 2 and summary["prompts_seen"] == 3
    assert summary["stop_reason"] == "target_updates" and summary["leak_check"]["leaks"] == 0
    records = [json.loads(x) for x in (out / "grpo_metrics.jsonl").read_text().splitlines()]
    assert [r["skipped"] for r in records] == [False, True, False]
    assert [r["task"] for r in records] == ["gsm8k", "ja_mc", "ja_mc"]
    assert records[0]["rewards"] == pytest.approx([1 + 0.1 * (1 - 2 / 6), 0.0, 1.0667, -0.5], 1e-3)
    assert all(np.isfinite(r["loss"]) for r in records if not r["skipped"])
    assert records[0]["mean_kl"] == 0.0 and records[2]["mean_kl"] > 0.0  # drifts after step 1
    stats = records[-1]["per_task_stats"]
    g = stats["gsm8k"]
    assert (g["attempted"], g["updated"], g["trunc_total"], g["correct_total"]) == (1, 1, 1, 2)
    assert (stats["ja_mc"]["attempted"], stats["ja_mc"]["skipped"]) == (2, 1)
    assert stats["ja_mc"]["skip_rate"] == 0.5 and stats["total"]["updated"] == 2
    assert records[1]["per_task_stats"]["ja_mc"]["attempted"] == 1  # per-step snapshot

    after = lora_items(model)
    assert all(max_abs(after[k], lora0[k]) > 0 for k in lora0)  # every LoRA tensor moved
    base1 = base_items(model)
    assert all(mx.array_equal(base1[k], base0[k]).item() for k in base0)  # frozen base
    assert sorted(p.name for p in out.glob("adapters_*.safetensors")) == [
        "adapters_final.safetensors",
        "adapters_step_0001.safetensors",
        "adapters_step_0002.safetensors",
    ]
    assert json.loads((out / "grpo_summary.json").read_text())["updates_done"] == 2
    fresh = rollout_model(lora=lora_cfg)
    info = load_lora_adapters(fresh, out / "adapters_final.safetensors")
    assert info["metadata"]["updates"] == "2"
    reloaded = lora_items(fresh)
    assert all(mx.array_equal(reloaded[k], after[k]).item() for k in after)


def test_training_enforces_leak_gate_before_any_rollout(tmp_path: Path) -> None:
    model = rollout_model(lora=LoRAConfig())
    leaked = "この質問はホールドアウトに含まれています"
    pool = [ja_item("ok"), ja_item("leak", question=leaked)]
    holdout = write_jsonl(tmp_path / "h.jsonl", [{"question": leaked, "prompt": leaked}])
    calib = write_jsonl(tmp_path / "c.jsonl", [{"text": "calib"}])
    sampler = ScriptedSampler(model, [VARIED])
    with pytest.raises(ValueError, match="leak"):
        run_grpo_training(model, TOK, pool, tmp_path / "o", config=GRPOConfig(),
                          holdout_path=holdout, calib_path=calib, sampler=sampler)  # fmt: skip
    assert sampler.calls == 0 and not (tmp_path / "o").exists()
    with pytest.raises(ValueError, match="together"):
        run_grpo_training(model, TOK, pool, tmp_path / "o", config=GRPOConfig(),
                          holdout_path=holdout)  # fmt: skip


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def test_cli_rlvr_train_options() -> None:
    a = build_parser().parse_args(["rlvr-train", "models/e3b", "pool.jsonl", "out"])
    assert (a.target_updates, a.group_size, a.lr, a.beta_kl) == (64, 4, 5e-6, 0.04)
    assert (a.std_floor, a.min_reward_std, a.max_grad_norm, a.save_every) == (0.25, 0.05, 1.0, 16)
    assert (a.lora_rank, a.lora_alpha, a.rollout_kv_bits) == (8, 16.0, 4)
    assert a.holdout_file == Path("models/eval_downstream/prompts_600.jsonl")
    assert a.calib_file == Path("models/calib/p0-2-calib-128k.jsonl")
    assert a.max_prompts is None and a.resume_adapter is None and not a.rotated
    a = build_parser().parse_args(
        ["rlvr-train", "m", "p", "o", "--rollout-kv-bits", "none", "--max-prompts", "9"]
    )
    assert a.rollout_kv_bits is None and a.max_prompts == 9
    with pytest.raises(SystemExit):
        build_parser().parse_args(["rlvr-train", "m", "p", "o", "--rollout-kv-bits", "auto"])


def test_cli_build_rlvr_pool_offline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gsm = write_jsonl(
        tmp_path / "g.jsonl",
        [{"question": f"Problem {i} about apples?", "answer": "a <<1+1=2>> " * 6 + "\n#### 2"}
         for i in range(7)],
    )  # fmt: skip
    jcqa = write_jsonl(
        tmp_path / "j.json",
        [{"q_id": i, "question": f"質問{i}？", **{f"choice{k}": "x" for k in range(5)}, "label": 0}
         for i in range(3)],
    )  # fmt: skip
    holdout = write_jsonl(tmp_path / "h.jsonl", [{"question": "unrelated", "prompt": "p"}])
    calib = write_jsonl(tmp_path / "c.jsonl", [{"text": "unrelated calib"}])
    out = tmp_path / "pool" / "rlvr_pool.jsonl"
    rc = main([
        "build-rlvr-pool", str(out), "--gsm8k-train", str(gsm), "--jcqa-train", str(jcqa),
        "--holdout-file", str(holdout), "--calib-file", str(calib), "--max-items", "10",
    ])  # fmt: skip
    assert rc == 0 and len(out.read_text().splitlines()) == 10
    summary = json.loads((out.parent / "rlvr_pool.summary.json").read_text())
    assert summary["gsm8k"]["selected"] == 7 and summary["leak_check"]["leaks"] == 0
    assert json.loads(capsys.readouterr().out)["pool"] == str(out)
