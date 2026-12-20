"""Leak-zero RLVR training pool: GSM8K ``train`` + JCommonsenseQA ``train`` (P3-3 / Plan 003).

Prompts use the **verbatim** Experiment 008 templates (no extra hints), so the policy is
trained on exactly the prompt distribution it is later evaluated on.

Leak gate (Plan 003 §P3-3-1): every training ``question`` is scanned against

1. the Experiment 008 fixed 600-prompt holdout (``models/eval_downstream/prompts_600.jsonl``,
   keys ``question`` / ``prompt``), and
2. the P0-2 128K calibration corpus (``models/calib/p0-2-calib-128k.jsonl``, key ``text``),

with ``normalize_text`` (NFKC + casefold + whitespace collapse). A question leaks when its
normalized form equals an indexed text, shares ANY 45-char sliding window with one, or
(questions shorter than the window, e.g. many JCQA items) is a substring of one.
``assert_zero_leak`` raises on a single hit. Only the ``question`` is scanned: holdout
prompts share the template text, so scanning prompts would flag every item.

Stdlib + pydantic only; ``fetch_rlvr_raw_datasets`` (urllib) is never called in tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LEAK_WINDOW = 45
GSM8K_MAX_TOKENS = 512
JA_MC_MAX_TOKENS = 96
MC_LETTERS = ("A", "B", "C", "D", "E")

# Experiment 008 verbatim templates (Ground Truth Contract §2). Do NOT add hints.
GSM8K_PROMPT_TEMPLATE = (
    "Solve the following math word problem step by step, and give the final numeric answer "
    "on the last line in the exact format `#### <number>`.\n"
    "\n"
    "Problem: {question}"
)
JA_MC_PROMPT_TEMPLATE = (
    "以下の質問に対して最も適切な選択肢をA〜Eのアルファベット1文字のみで答えてください。\n"
    "\n"
    "質問: {question}\n"
    "A. {choice0}\n"
    "B. {choice1}\n"
    "C. {choice2}\n"
    "D. {choice3}\n"
    "E. {choice4}\n"
    "\n"
    "回答:"
)

GSM8K_TRAIN_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/train.jsonl"
)
JCQA_TRAIN_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/"
    "jcommonsenseqa-v1.3/train-v1.3.json"
)
GSM8K_RAW_NAME = "gsm8k_train.jsonl"
JCQA_RAW_NAME = "jcommonsenseqa_train_v1.3.json"

_STEP_RE = re.compile(r"<<[^<>]*>>")
_WS_RE = re.compile(r"\s+")


class RLVRItem(BaseModel):
    """One verifiable-reward training prompt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    task: Literal["gsm8k", "ja_mc"]
    question: str
    prompt: str
    gold_answer: str
    max_tokens: int = Field(ge=1)
    ref_steps: int = Field(default=0, ge=0)
    ref_solution_len: int = Field(default=0, ge=0)


# --------------------------------------------------------------------------------------
# Leak index
# --------------------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """NFKC + casefold + collapse all whitespace runs to one space (stripped)."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _windows(norm: str, window: int) -> Iterator[str]:
    for i in range(len(norm) - window + 1):
        yield norm[i : i + window]


@dataclass
class _SourceIndex:
    exact: set[str] = field(default_factory=set)
    windows: set[int] = field(default_factory=set)  # hash(window): collisions only over-flag
    docs: list[str] = field(default_factory=list)
    _joined: str | None = None

    def add(self, text: str, window: int) -> None:
        norm = normalize_text(text)
        if not norm:
            return
        self.exact.add(norm)
        self.docs.append(norm)
        self.windows.update(hash(w) for w in _windows(norm, window))
        self._joined = None

    @property
    def joined(self) -> str:
        if self._joined is None:
            self._joined = "\x00".join(self.docs)  # NUL never survives normalize_text input
        return self._joined

    def matches(self, norm: str, window: int) -> bool:
        if not norm:
            return False
        if norm in self.exact:
            return True
        if len(norm) < window:
            return norm in self.joined
        return any(hash(w) in self.windows for w in _windows(norm, window))


def _iter_jsonl_texts(path: Path, keys: Sequence[str]) -> Iterator[str]:
    """Texts under ``keys`` of each JSONL row (non-JSON lines are taken verbatim)."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield line
                continue
            if not isinstance(row, dict):
                yield line
                continue
            for key in keys:
                value = row.get(key)
                if isinstance(value, str) and value:
                    yield value


@dataclass
class LeakIndex:
    """Normalized exact + ``window``-char sliding-window index per source."""

    window: int = LEAK_WINDOW
    sources: dict[str, _SourceIndex] = field(default_factory=dict)

    def add_texts(self, source: str, texts: Iterable[str]) -> None:
        idx = self.sources.setdefault(source, _SourceIndex())
        for text in texts:
            idx.add(text, self.window)

    @classmethod
    def from_files(
        cls, holdout_path: Path, calib_path: Path, *, window: int = LEAK_WINDOW
    ) -> LeakIndex:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        index = cls(window=window)
        index.add_texts("holdout", _iter_jsonl_texts(holdout_path, ("question", "prompt")))
        index.add_texts("calib", _iter_jsonl_texts(calib_path, ("text",)))
        return index

    def match_sources(self, text: str) -> list[str]:
        norm = normalize_text(text)
        return [name for name, idx in self.sources.items() if idx.matches(norm, self.window)]

    def stats(self) -> dict[str, dict[str, int]]:
        return {
            name: {"docs": len(idx.docs), "windows": len(idx.windows)}
            for name, idx in self.sources.items()
        }


def find_leaks(items: Iterable[RLVRItem], index: LeakIndex) -> dict[str, list[str]]:
    """``{item_id: [matched sources]}`` for every leaking item (empty dict == clean)."""
    return {it.id: hits for it in items if (hits := index.match_sources(it.question))}


def assert_zero_leak(
    items: Sequence[RLVRItem],
    *,
    holdout_path: Path,
    calib_path: Path,
    window: int = LEAK_WINDOW,
) -> dict[str, Any]:
    """Raise ``ValueError`` (with offending ids) on ANY holdout / calib overlap."""
    index = LeakIndex.from_files(holdout_path, calib_path, window=window)
    leaks = find_leaks(items, index)
    if leaks:
        shown = sorted(leaks.items())[:20]
        raise ValueError(
            f"RLVR leak gate: {len(leaks)} item(s) overlap the holdout / calib corpora "
            f"(window={window}): {shown}"
        )
    return {"checked": len(items), "leaks": 0, "window": window, "index": index.stats()}


# --------------------------------------------------------------------------------------
# Raw parsers
# --------------------------------------------------------------------------------------
def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    """JSONL (one object per line) or a single JSON array."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path}: expected JSON objects")
    return rows


def normalize_number(text: str) -> str:
    """``"1,234."`` -> ``"1234"``; strips ``$`` / commas / surrounding punctuation."""
    return text.replace(",", "").replace("$", "").strip().rstrip(".").strip()


def parse_gsm8k_train_jsonl(path: Path) -> list[RLVRItem]:
    """GSM8K ``{question, answer}`` rows; gold = number after ``####``."""
    items: list[RLVRItem] = []
    for i, row in enumerate(_read_json_rows(path)):
        question = str(row["question"]).strip()
        answer = str(row["answer"])
        solution, sep, gold = answer.rpartition("####")
        if not sep:
            raise ValueError(f"{path} row {i}: answer has no '#### <number>' line")
        items.append(
            RLVRItem(
                id=f"gsm8k-train-{i:05d}",
                task="gsm8k",
                question=question,
                prompt=GSM8K_PROMPT_TEMPLATE.format(question=question),
                gold_answer=normalize_number(gold),
                max_tokens=GSM8K_MAX_TOKENS,
                ref_steps=len(_STEP_RE.findall(solution)),
                ref_solution_len=len(solution.strip()),
            )
        )
    return items


def parse_jcqa_train_jsonl(path: Path) -> list[RLVRItem]:
    """JCommonsenseQA ``{q_id, question, choice0..4, label}``; ``label 0..4 -> "A".."E"``."""
    items: list[RLVRItem] = []
    for i, row in enumerate(_read_json_rows(path)):
        label = int(row["label"])
        if not 0 <= label < len(MC_LETTERS):
            raise ValueError(f"{path} row {i}: label {label} outside 0..4")
        question = str(row["question"]).strip()
        choices = {f"choice{k}": str(row[f"choice{k}"]).strip() for k in range(5)}
        items.append(
            RLVRItem(
                id=f"jcqa-train-{row.get('q_id', i)}",
                task="ja_mc",
                question=question,
                prompt=JA_MC_PROMPT_TEMPLATE.format(question=question, **choices),
                gold_answer=MC_LETTERS[label],
                max_tokens=JA_MC_MAX_TOKENS,
            )
        )
    return items


# --------------------------------------------------------------------------------------
# Pool builder
# --------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _split_leaks(items: list[RLVRItem], index: LeakIndex) -> tuple[list[RLVRItem], dict[str, int]]:
    clean: list[RLVRItem] = []
    counts = {name: 0 for name in index.sources}
    for it in items:
        hits = index.match_sources(it.question)
        for name in hits:
            counts[name] += 1
        if not hits:
            clean.append(it)
    return clean, counts


def _interleave(major: list[RLVRItem], minor: list[RLVRItem]) -> list[RLVRItem]:
    """Bresenham spread: every prefix keeps ~``len(major) / total`` major items."""
    total = len(major) + len(minor)
    out: list[RLVRItem] = []
    it_major, it_minor = iter(major), iter(minor)
    for k in range(total):
        take_major = (k + 1) * len(major) // total > k * len(major) // total
        out.append(next(it_major) if take_major else next(it_minor))
    return out


def build_rlvr_pool(
    gsm8k_path: Path,
    jcqa_path: Path,
    *,
    holdout_path: Path,
    calib_path: Path,
    gsm8k_ratio: float = 0.70,
    min_gsm8k_steps: int = 5,
    min_gsm8k_chars: int = 450,
    seed: int = 42,
    max_items: int | None = None,
    window: int = LEAK_WINDOW,
) -> tuple[list[RLVRItem], dict[str, Any]]:
    """Leak-filtered, hard-GSM8K-first, ~70/30 interleaved GSM8K / JCQA pool.

    GSM8K candidates: hard items (``ref_steps >= min_gsm8k_steps`` or
    ``ref_solution_len >= min_gsm8k_chars``) in seeded-shuffle order, then (only if more are
    needed) the remaining items longest-first. JCQA is seeded-shuffled. Without
    ``max_items`` all hard GSM8K items are used and JCQA is sized to ``gsm8k_ratio``.
    The result is re-verified by ``assert_zero_leak`` before returning.
    """
    if not 0.0 < gsm8k_ratio < 1.0:
        raise ValueError(f"gsm8k_ratio must be in (0, 1), got {gsm8k_ratio}")
    if max_items is not None and max_items < 2:
        raise ValueError(f"max_items must be >= 2, got {max_items}")
    rng = random.Random(seed)
    index = LeakIndex.from_files(holdout_path, calib_path, window=window)

    gsm_raw = parse_gsm8k_train_jsonl(gsm8k_path)
    jcqa_raw = parse_jcqa_train_jsonl(jcqa_path)
    gsm_clean, gsm_overlap = _split_leaks(gsm_raw, index)
    jcqa_clean, jcqa_overlap = _split_leaks(jcqa_raw, index)

    def is_hard(it: RLVRItem) -> bool:
        return it.ref_steps >= min_gsm8k_steps or it.ref_solution_len >= min_gsm8k_chars

    hard = [it for it in gsm_clean if is_hard(it)]
    rng.shuffle(hard)
    rest = sorted(
        (it for it in gsm_clean if not is_hard(it)),
        key=lambda it: (-it.ref_steps, -it.ref_solution_len, it.id),
    )
    gsm_candidates = hard + rest
    jcqa_candidates = list(jcqa_clean)
    rng.shuffle(jcqa_candidates)

    if max_items is None:
        n_g = len(hard) if hard else len(gsm_candidates)
        n_j = round(n_g * (1.0 - gsm8k_ratio) / gsm8k_ratio)
    else:
        n_g = round(max_items * gsm8k_ratio)
        n_j = max_items - n_g
    n_g = min(n_g, len(gsm_candidates))
    n_j = min(n_j, len(jcqa_candidates))
    if n_g == 0 or n_j == 0:
        raise ValueError(f"empty RLVR pool component: gsm8k={n_g}, ja_mc={n_j}")
    gsm_sel, jcqa_sel = gsm_candidates[:n_g], jcqa_candidates[:n_j]
    items = _interleave(gsm_sel, jcqa_sel)

    verified = assert_zero_leak(
        items, holdout_path=holdout_path, calib_path=calib_path, window=window
    )
    summary: dict[str, Any] = {
        "seed": seed,
        "window": window,
        "gsm8k_ratio_target": gsm8k_ratio,
        "gsm8k_ratio_actual": n_g / len(items),
        "min_gsm8k_steps": min_gsm8k_steps,
        "min_gsm8k_chars": min_gsm8k_chars,
        "gsm8k": {
            "raw": len(gsm_raw),
            "overlap": gsm_overlap,
            "clean": len(gsm_clean),
            "hard": len(hard),
            "selected": n_g,
            "selected_hard": sum(is_hard(it) for it in gsm_sel),
        },
        "ja_mc": {
            "raw": len(jcqa_raw),
            "overlap": jcqa_overlap,
            "clean": len(jcqa_clean),
            "selected": n_j,
        },
        "total": len(items),
        "holdout_sha256": _sha256(holdout_path),
        "calib_sha256": _sha256(calib_path),
        "leak_check": verified,
    }
    return items, summary


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def save_rlvr_pool(items: Sequence[RLVRItem], path: Path) -> Path:
    """Atomic JSONL write (``.tmp`` + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(it.model_dump_json() + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_rlvr_pool(path: Path) -> list[RLVRItem]:
    with Path(path).open(encoding="utf-8") as fh:
        return [RLVRItem.model_validate_json(line) for line in fh if line.strip()]


def fetch_rlvr_raw_datasets(dest_dir: Path, *, timeout: float = 60.0) -> dict[str, Path]:
    """Download (once; cached) the raw GSM8K / JCQA ``train`` files. Mac / online only."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for key, url, name in (
        ("gsm8k", GSM8K_TRAIN_URL, GSM8K_RAW_NAME),
        ("jcqa", JCQA_TRAIN_URL, JCQA_RAW_NAME),
    ):
        target = dest_dir / name
        if not target.is_file() or target.stat().st_size == 0:
            tmp = target.with_name(name + ".tmp")
            try:
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    tmp.write_bytes(resp.read())
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        out[key] = target
    return out
