"""P3-3 leak-zero RLVR pool + anti-hack verifiable rewards (pure Python, CT 109)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mlx_qwen4_edge.training.rewards import (
    MAX_BONUS,
    TRUNCATION_REWARD,
    extract_gsm8k_answer,
    extract_mc_answer,
    score_gsm8k,
    score_ja_mc,
    score_trajectory,
)
from mlx_qwen4_edge.training.rlvr_data import (
    GSM8K_PROMPT_TEMPLATE,
    JA_MC_PROMPT_TEMPLATE,
    LeakIndex,
    RLVRItem,
    assert_zero_leak,
    build_rlvr_pool,
    load_rlvr_pool,
    normalize_text,
    parse_gsm8k_train_jsonl,
    parse_jcqa_train_jsonl,
    save_rlvr_pool,
)

# A >= 45-char holdout question and a calib document; training items embed slices of them.
HOLDOUT_Q = (
    "A baker sells 24 loaves every morning and twice as many in the afternoon. "
    "How many loaves does she sell in a week?"
)
CALIB_DOC = (
    "Calibration prose. Tom collects stamps from seven countries and keeps them in "
    "a blue album that his grandmother gave him for his birthday last spring. More prose."
)
HOLDOUT_JA_Q = "電子機器で使用される最も主要な電子回路基板の事をなんと言う？"  # < 45 chars


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return path


def gsm_row(question: str, steps: int, pad: int = 0, gold: str = "42") -> dict[str, str]:
    body = " ".join(f"step {k} <<{k}+1={k + 1}>>{k + 1}." for k in range(steps))
    return {"question": question, "answer": f"{body}{' x' * pad}\n#### {gold}"}


def jcqa_row(q_id: int, question: str, label: int = 2) -> dict[str, Any]:
    return {
        "q_id": q_id,
        "question": question,
        **{f"choice{k}": f"選択肢{k}" for k in range(5)},
        "label": label,
    }


@pytest.fixture
def corpora(tmp_path: Path) -> dict[str, Path]:
    holdout = write_jsonl(
        tmp_path / "prompts_600.jsonl",
        [
            {
                "id": "gsm8k-0", "dataset": "gsm8k", "question": HOLDOUT_Q,
                "prompt": GSM8K_PROMPT_TEMPLATE.format(question=HOLDOUT_Q),
                "answer": "504", "max_tokens": 512,
            },
            {
                "id": "jcqa-0", "dataset": "jcommonsenseqa", "question": HOLDOUT_JA_Q,
                "prompt": f"質問: {HOLDOUT_JA_Q}", "answer": "B", "max_tokens": 96,
            },
        ],
    )  # fmt: skip
    calib = write_jsonl(tmp_path / "calib.jsonl", [{"text": CALIB_DOC, "domain": "en"}])

    gsm_rows = [
        gsm_row(HOLDOUT_Q, 6),  # exact holdout leak
        gsm_row("Prefix words. " + HOLDOUT_Q[10:70] + " different tail?", 6),  # 45+ window
        gsm_row("Tom collects stamps from seven countries and keeps them in a blue album.", 6),
    ]  # ^ 45-char window shared with the calib document
    gsm_rows += [gsm_row(f"Hard clean problem number {i} about apples?", 5 + i) for i in range(8)]
    gsm_rows += [gsm_row(f"Easy clean problem number {i} about pears?", 1) for i in range(6)]
    gsm_rows.append(gsm_row("Long-solution problem about plums?", 1, pad=300))  # >= 450 chars
    jcqa_rows = [jcqa_row(0, HOLDOUT_JA_Q)]  # short exact holdout leak
    jcqa_rows += [jcqa_row(i, f"常識問題その{i}は何ですか？", label=i % 5) for i in range(1, 9)]
    return {
        "holdout": holdout,
        "calib": calib,
        "gsm8k": write_jsonl(tmp_path / "gsm8k_train.jsonl", gsm_rows),
        "jcqa": write_jsonl(tmp_path / "jcqa_train.json", jcqa_rows),
    }


# --------------------------------------------------------------------------------------
# Templates / parsers
# --------------------------------------------------------------------------------------
def test_templates_are_exp008_verbatim() -> None:
    assert GSM8K_PROMPT_TEMPLATE == (
        "Solve the following math word problem step by step, and give the final numeric "
        "answer on the last line in the exact format `#### <number>`.\n\nProblem: {question}"
    )
    rendered = JA_MC_PROMPT_TEMPLATE.format(
        question="Q", choice0="a", choice1="b", choice2="c", choice3="d", choice4="e"
    )
    assert rendered == (
        "以下の質問に対して最も適切な選択肢をA〜Eのアルファベット1文字のみで答えてください。"
        "\n\n質問: Q\nA. a\nB. b\nC. c\nD. d\nE. e\n\n回答:"
    )
    assert "hint" not in GSM8K_PROMPT_TEMPLATE.lower()


def test_parsers_extract_gold_steps_and_labels(corpora: dict[str, Path]) -> None:
    gsm = parse_gsm8k_train_jsonl(corpora["gsm8k"])
    assert gsm[0].gold_answer == "42" and gsm[0].ref_steps == 6 and gsm[0].max_tokens == 512
    assert gsm[0].prompt == GSM8K_PROMPT_TEMPLATE.format(question=HOLDOUT_Q)
    assert gsm[-1].ref_solution_len >= 450 and gsm[-1].ref_steps == 1
    jcqa = parse_jcqa_train_jsonl(corpora["jcqa"])
    assert [it.gold_answer for it in jcqa[1:6]] == ["B", "C", "D", "E", "A"]
    assert jcqa[1].id == "jcqa-train-1" and jcqa[1].task == "ja_mc" and jcqa[1].max_tokens == 96
    assert jcqa[1].prompt.endswith("E. 選択肢4\n\n回答:")


def test_parsers_reject_malformed(tmp_path: Path) -> None:
    bad = write_jsonl(tmp_path / "g.jsonl", [{"question": "q", "answer": "no marker"}])
    with pytest.raises(ValueError, match="####"):
        parse_gsm8k_train_jsonl(bad)
    bad_label = write_jsonl(tmp_path / "j.jsonl", [jcqa_row(1, "q", label=5)])
    with pytest.raises(ValueError, match="label"):
        parse_jcqa_train_jsonl(bad_label)


# --------------------------------------------------------------------------------------
# Leak gate
# --------------------------------------------------------------------------------------
def test_normalize_text() -> None:
    assert normalize_text("  Ｈｅｌｌｏ\n\tWORLD  ") == "hello world"


def item(id_: str, question: str, task: str = "gsm8k") -> RLVRItem:
    return RLVRItem.model_validate(
        {"id": id_, "task": task, "question": question, "prompt": question,
         "gold_answer": "1", "max_tokens": 8}
    )  # fmt: skip


def leak_check(c: dict[str, Path], items: list[RLVRItem]) -> dict[str, Any]:
    return assert_zero_leak(items, holdout_path=c["holdout"], calib_path=c["calib"])


def pool(c: dict[str, Path], **kw: Any) -> tuple[list[RLVRItem], dict[str, Any]]:
    return build_rlvr_pool(
        c["gsm8k"], c["jcqa"], holdout_path=c["holdout"], calib_path=c["calib"], **kw
    )


def test_assert_zero_leak_rejects_exact_and_window_overlaps(corpora: dict[str, Path]) -> None:
    cases = {
        "exact-holdout": HOLDOUT_Q.upper().replace(" ", "  "),  # normalized exact match
        "window-holdout": "zz " + HOLDOUT_Q[5:51] + " zz",  # 46-char shared slice
        "window-calib": "qq " + CALIB_DOC[20:66] + " qq",
        "short-holdout": HOLDOUT_JA_Q,  # < 45 chars: exact / containment
        "short-substring": HOLDOUT_JA_Q[2:20],
    }
    for name, q in cases.items():
        with pytest.raises(ValueError, match=name):
            leak_check(corpora, [item("ok", "unrelated question"), item(name, q)])
    # 44 shared chars (< window) inside a longer text are NOT a leak
    near = "zz" + HOLDOUT_Q[5:49] + "zz"
    assert leak_check(corpora, [item("near", near)])["leaks"] == 0
    index = LeakIndex.from_files(corpora["holdout"], corpora["calib"])
    assert index.match_sources("qq " + CALIB_DOC[20:66]) == ["calib"]
    assert set(index.stats()) == {"holdout", "calib"}
    with pytest.raises(ValueError, match="window"):
        LeakIndex.from_files(corpora["holdout"], corpora["calib"], window=0)


def test_build_pool_filters_leaks_mix_and_hard_first(corpora: dict[str, Path]) -> None:
    items, summary = pool(corpora, max_items=10)
    leak_check(corpora, items)  # independent re-verification
    assert summary["gsm8k"]["overlap"] == {"holdout": 2, "calib": 1}
    assert summary["ja_mc"]["overlap"] == {"holdout": 1, "calib": 0}
    assert summary["gsm8k"]["clean"] == 15 and summary["ja_mc"]["clean"] == 8
    assert summary["gsm8k"]["hard"] == 9  # 8 by steps + 1 by solution length
    assert len(summary["holdout_sha256"]) == 64 and summary["leak_check"]["leaks"] == 0

    counts = Counter(it.task for it in items)
    assert counts == {"gsm8k": 7, "ja_mc": 3}  # 70 / 30
    # Bresenham spread: the first half already carries the 70 / 30 mix
    tasks = [it.task for it in items]
    assert tasks[:5].count("gsm8k") >= 3
    gsm = [it for it in items if it.task == "gsm8k"]
    assert all(it.ref_steps >= 5 or it.ref_solution_len >= 450 for it in gsm)

    again, _ = pool(corpora, max_items=10)
    assert [it.id for it in again] == [it.id for it in items]  # deterministic
    other, _ = pool(corpora, max_items=10, seed=7)
    assert [it.id for it in other] != [it.id for it in items]  # seed controls the order


def test_build_pool_falls_back_to_longest_when_hard_is_tiny(corpora: dict[str, Path]) -> None:
    items, summary = pool(corpora, max_items=14, gsm8k_ratio=0.8)
    gsm = [it for it in items if it.task == "gsm8k"]
    assert len(gsm) == 11 and summary["gsm8k"]["selected_hard"] == 9
    easy = sorted(it.id for it in gsm if it.ref_steps < 5 and it.ref_solution_len < 450)
    assert len(easy) == 2  # fallback: longest remaining easy items
    # default (no max_items): every hard item + JCQA sized to the 70/30 ratio
    full, s2 = pool(corpora)
    assert s2["gsm8k"]["selected"] == 9 and s2["ja_mc"]["selected"] == 4
    assert len(full) == 13
    with pytest.raises(ValueError, match="gsm8k_ratio"):
        pool(corpora, gsm8k_ratio=1.0)


def test_pool_jsonl_roundtrip(corpora: dict[str, Path], tmp_path: Path) -> None:
    items, _ = build_rlvr_pool(
        corpora["gsm8k"],
        corpora["jcqa"],
        holdout_path=corpora["holdout"],
        calib_path=corpora["calib"],
        max_items=6,
    )
    path = save_rlvr_pool(items, tmp_path / "sub" / "pool.jsonl")
    assert load_rlvr_pool(path) == items
    assert not list(path.parent.glob("*.tmp"))


# --------------------------------------------------------------------------------------
# Rewards
# --------------------------------------------------------------------------------------
def test_extractors() -> None:
    assert extract_gsm8k_answer("work\n#### 1,234") == "1234"
    assert extract_gsm8k_answer("#### 3\nthen\n#### $18.") == "18"  # last marker wins
    assert extract_gsm8k_answer(r"so \boxed{-7.5} done") == "-7.5"
    assert extract_gsm8k_answer("I think 3 then 41") == "41"
    assert extract_gsm8k_answer("no digits") is None
    assert extract_mc_answer("B") == "B"
    assert extract_mc_answer("Ｃです") == "C"  # full-width + Japanese suffix
    assert extract_mc_answer("（D）理由は…") == "D"
    assert extract_mc_answer("答えは E だと思う") == "E"
    assert extract_mc_answer("答えは A か B のどちらか") is None  # fallback hedging: no answer
    assert extract_mc_answer("Because the answer") is None


def test_reward_invariants_anti_hack() -> None:
    short_wrong = score_gsm8k("#### 41", "42", finish_reason="stop", gen_len=5)
    long_right = score_gsm8k("... #### 42", "42", finish_reason="stop", gen_len=500)
    short_right = score_gsm8k("#### 42", "42", finish_reason="stop", gen_len=5)
    trunc = score_gsm8k("... #### 42", "42", finish_reason="length", gen_len=512)
    unparsable = score_gsm8k("no idea", "42", finish_reason="stop", gen_len=3)

    assert short_wrong.reward == 0.0 and short_wrong.format_bonus == 0.0
    assert unparsable.reward == 0.0 and unparsable.extracted is None
    assert trunc.reward == TRUNCATION_REWARD and trunc.truncated and trunc.format_bonus == 0.0
    assert not trunc.correct  # a correct-looking prefix never rescues truncation
    assert trunc.reward < short_wrong.reward < 1.0 <= long_right.reward
    assert long_right.reward <= short_right.reward <= 1.0 + MAX_BONUS
    assert short_right.format_bonus == pytest.approx(0.1 * (1 - 5 / 512))
    assert score_gsm8k("#### 42.000001", "42", finish_reason="stop", gen_len=1).correct
    assert score_gsm8k("#### 42", "42", finish_reason="stop", gen_len=900).reward == 1.0

    mc_short = score_ja_mc("B", "B", finish_reason="stop", gen_len=1)
    mc_long = score_ja_mc("B です。理由は明白です。", "B", finish_reason="stop", gen_len=12)
    mc_wrong = score_ja_mc("A", "B", finish_reason="stop", gen_len=1)
    mc_trunc = score_ja_mc("B " + "説明" * 50, "B", finish_reason="length", gen_len=96)
    assert mc_short.reward == pytest.approx(1.1) and mc_long.reward == 1.0
    assert mc_wrong.reward == 0.0 and mc_wrong.format_bonus == 0.0
    assert mc_trunc.reward == TRUNCATION_REWARD < mc_wrong.reward


def test_score_trajectory_dispatches_by_task() -> None:
    g = RLVRItem(id="g", task="gsm8k", question="q", prompt="p", gold_answer="7", max_tokens=100)
    j = RLVRItem(id="j", task="ja_mc", question="q", prompt="p", gold_answer="C", max_tokens=96)
    rg = score_trajectory(g, "#### 7", finish_reason="stop", gen_len=50)
    assert rg.reward == pytest.approx(1.05) and rg.extracted == "7"
    assert score_trajectory(j, "C", finish_reason="stop", gen_len=1).reward == pytest.approx(1.1)
    assert score_trajectory(j, "C", finish_reason="length", gen_len=96).truncated
