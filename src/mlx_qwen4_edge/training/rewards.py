"""Anti-hack verifiable rewards for on-device RLVR (P3-3 / Plan 003 §P3-3-2).

Reward table (both tasks):

=========================  ===============================================
``finish_reason=="length"``  ``-0.5`` (never reward truncation, even if a
                             correct-looking answer appears in the prefix)
correct & stopped           ``1.0 + bonus`` with ``bonus in [0, 0.1]``
wrong / unparsable & stop   ``0.0`` (a short wrong answer earns nothing)
=========================  ===============================================

Bonus: GSM8K ``0.1 * max(0, 1 - gen_len / max_tokens)`` (concise *correct* solutions);
JA MC ``0.1`` iff the stripped reply is ``<= 3`` chars (Exp 008 JMMLU 96-tok truncations).
Hence ``truncated < wrong < long-correct <= short-correct <= 1.1``: the only way up is
being right, and brevity only refines correct answers.

Simplified-Chinese suppression is delegated to the P3-1 ``--ja-guard`` (not a reward).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from mlx_qwen4_edge.training.rlvr_data import RLVRItem, normalize_number

TRUNCATION_REWARD = -0.5
CORRECT_REWARD = 1.0
MAX_BONUS = 0.1
MC_SHORT_CHARS = 3

_NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"
_NUM_RE = re.compile(_NUM)
_HASH_RE = re.compile(r"####\s*\$?\s*(" + _NUM + ")")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_MC_LEAD_RE = re.compile(r"^[\s\"'(\[（「【*]*([A-E])(?![A-Za-z])")
_MC_ANY_RE = re.compile(r"(?<![A-Za-z])([A-E])(?![A-Za-z])")


@dataclass(frozen=True)
class RewardBreakdown:
    reward: float
    correct: bool
    truncated: bool
    format_bonus: float
    extracted: str | None


def extract_gsm8k_answer(text: str) -> str | None:
    """Last ``#### <num>``; else last ``\\boxed{...}``; else the last number; else ``None``."""
    if hits := _HASH_RE.findall(text):
        return normalize_number(hits[-1])
    if boxed := _BOXED_RE.findall(text):
        inner = boxed[-1]
        nums = _NUM_RE.findall(inner)
        return normalize_number(nums[-1]) if nums else inner.strip() or None
    if nums := _NUM_RE.findall(text):
        return normalize_number(nums[-1])
    return None


def extract_mc_answer(text: str) -> str | None:
    """Leading ``A-E``; else the unique isolated ``A-E`` (hedging "A or B" -> ``None``)."""
    norm = unicodedata.normalize("NFKC", text)  # full-width Ａ -> A
    if m := _MC_LEAD_RE.match(norm):
        return m.group(1)
    found = set(_MC_ANY_RE.findall(norm))
    return found.pop() if len(found) == 1 else None


def answers_match(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p, g = normalize_number(pred), normalize_number(gold)
    try:
        return abs(float(p) - float(g)) < 1e-5
    except ValueError:
        return p.casefold() == g.casefold()


def _truncated(extracted: str | None) -> RewardBreakdown:
    return RewardBreakdown(TRUNCATION_REWARD, False, True, 0.0, extracted)


def score_gsm8k(
    text: str,
    gold_answer: str,
    *,
    finish_reason: str,
    gen_len: int,
    max_tokens: int = 512,
) -> RewardBreakdown:
    extracted = extract_gsm8k_answer(text)
    if finish_reason == "length":
        return _truncated(extracted)
    if not answers_match(extracted, gold_answer):
        return RewardBreakdown(0.0, False, False, 0.0, extracted)
    bonus = MAX_BONUS * max(0.0, 1.0 - gen_len / max(max_tokens, 1))
    return RewardBreakdown(CORRECT_REWARD + bonus, True, False, bonus, extracted)


def score_ja_mc(
    text: str,
    gold_answer: str,
    *,
    finish_reason: str,
    gen_len: int,
    max_tokens: int = 96,
) -> RewardBreakdown:
    del gen_len, max_tokens  # brevity is judged on characters (1-letter instruction)
    extracted = extract_mc_answer(text)
    if finish_reason == "length":
        return _truncated(extracted)
    if extracted is None or extracted != gold_answer.strip().upper():
        return RewardBreakdown(0.0, False, False, 0.0, extracted)
    bonus = MAX_BONUS if len(text.strip()) <= MC_SHORT_CHARS else 0.0
    return RewardBreakdown(CORRECT_REWARD + bonus, True, False, bonus, extracted)


def score_trajectory(
    item: RLVRItem, text: str, *, finish_reason: str, gen_len: int
) -> RewardBreakdown:
    if item.task == "gsm8k":
        return score_gsm8k(
            text,
            item.gold_answer,
            finish_reason=finish_reason,
            gen_len=gen_len,
            max_tokens=item.max_tokens,
        )
    return score_ja_mc(
        text,
        item.gold_answer,
        finish_reason=finish_reason,
        gen_len=gen_len,
        max_tokens=item.max_tokens,
    )
