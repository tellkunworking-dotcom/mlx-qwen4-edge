"""Calibration corpus: external text / JSONL -> fixed-length token chunks (Plan 001 P0-2).

* Input (``--calib-file``): one document per line, either JSON ``{"text": ..., "domain": ...}``
  (``domain`` in ``ja`` / ``en`` / ``code`` / ``math``) or plain text (domain inferred).
* Domain mix target: JA 40 % / EN 35 % / Code+Math 25 % of ``target_tokens`` (default 65 536,
  any multiple of ``seq_len`` works, e.g. 131 072). A domain that runs short is topped up
  from the others and the shortfall is recorded in ``CalibCorpus.domain_tokens``.
* Disjointness guard: calibration MUST NOT contain the ADR-001 evaluation corpus. Every
  document is rejected if it contains (or is contained in) any ``EVAL_PASSAGES`` text or any
  distinctive (>= ``MIN_OVERLAP_CHARS``) sentence / line of it, and the resulting
  ``calib_sha256`` must differ from ``CORPUS_SHA256``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mlx_qwen4_edge.eval.corpus import CORPUS_SHA256, EVAL_PASSAGES

logger = logging.getLogger(__name__)

CALIB_DOMAINS = ("ja", "en", "code")
DOMAIN_MIX: dict[str, float] = {"ja": 0.40, "en": 0.35, "code": 0.25}
DOMAIN_ALIASES = {"ja": "ja", "en": "en", "code": "code", "math": "code"}
DEFAULT_SEQ_LEN = 512
DEFAULT_TARGET_TOKENS = 65_536
MIN_OVERLAP_CHARS = 24
_JA_RE = re.compile(r"[぀-ヿ一-鿿]")
_CODE_RE = re.compile(
    r"(\bdef \w+\(|\bclass \w+[:(]|^\s*(?:import|from) [\w.]+|[{};]\s*$|=>|#include)", re.M
)
_SEGMENT_RE = re.compile(r"(?<=[。．！？.!?])\s*|\n")


class CalibrationOverlapError(ValueError):
    """A calibration document leaks (part of) the fixed evaluation corpus."""


@dataclass(frozen=True)
class CalibDoc:
    text: str
    domain: str  # one of CALIB_DOMAINS


@dataclass(frozen=True)
class CalibCorpus:
    chunks: np.ndarray  # int32 [n_chunks, seq_len]
    domains: tuple[str, ...]  # per chunk
    seq_len: int
    sha256: str
    domain_tokens: dict[str, int]

    @property
    def total_tokens(self) -> int:
        return int(self.chunks.size)


def infer_domain(text: str) -> str:
    if len(_JA_RE.findall(text)) >= max(4, len(text) // 20):
        return "ja"
    if _CODE_RE.search(text):
        return "code"
    return "en"


def parse_calib_lines(lines: Iterable[str]) -> list[CalibDoc]:
    docs: list[CalibDoc] = []
    for lineno, raw in enumerate(lines, start=1):
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        text, domain = line, None
        if line.lstrip().startswith("{"):
            try:
                obj: Any = json.loads(line)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                text, domain = obj["text"], obj.get("domain")
        if domain is not None and domain not in DOMAIN_ALIASES:
            raise ValueError(f"line {lineno}: unknown domain {domain!r}")
        docs.append(CalibDoc(text, DOMAIN_ALIASES[domain] if domain else infer_domain(text)))
    return docs


def load_calib_file(path: Path) -> list[CalibDoc]:
    with path.open(encoding="utf-8") as f:
        return parse_calib_lines(f)


def _eval_segments(min_chars: int = MIN_OVERLAP_CHARS) -> list[tuple[str, str]]:
    """``(passage_id, segment)``: whole passages plus their distinctive sentences / lines."""
    out: list[tuple[str, str]] = []
    for pid, _, text in EVAL_PASSAGES:
        out.append((pid, text))
        for seg in _SEGMENT_RE.split(text):
            seg = seg.strip()
            if len(seg) >= min_chars:
                out.append((pid, seg))
    return out


def assert_disjoint_from_eval(docs: Sequence[CalibDoc]) -> None:
    """Raise ``CalibrationOverlapError`` on any exact / substring overlap with ``EVAL_PASSAGES``."""
    segments = _eval_segments()
    passages = [(pid, text) for pid, _, text in EVAL_PASSAGES]
    for i, doc in enumerate(docs):
        text = doc.text
        for pid, seg in segments:
            if seg in text:
                raise CalibrationOverlapError(f"calib doc {i} contains eval passage {pid!r} text")
        stripped = text.strip()
        for pid, passage in passages:
            if stripped and (stripped == passage or stripped in passage):
                raise CalibrationOverlapError(f"calib doc {i} is a substring of eval {pid!r}")


def _tokenize(tokenizer: Any, text: str) -> list[int]:
    ids = [int(t) for t in tokenizer.encode(text)]
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)  # document separator inside packed chunks
    return ids


def _domain_chunks(
    tokenizer: Any, docs: Sequence[CalibDoc], seq_len: int, cap: int
) -> list[list[int]]:
    """Pack one domain's documents back to back into at most ``cap`` full chunks."""
    chunks: list[list[int]] = []
    buf: list[int] = []
    for doc in docs:
        buf.extend(_tokenize(tokenizer, doc.text))
        while len(buf) >= seq_len and len(chunks) < cap:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= cap:
            break
    return chunks


def build_calib_corpus(
    docs: Sequence[CalibDoc],
    tokenizer: Any,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    mix: dict[str, float] | None = None,
) -> CalibCorpus:
    """Disjointness check -> per-domain packing to the mix target -> top-up -> SHA-256."""
    if seq_len <= 0 or target_tokens < seq_len:
        raise ValueError(f"need 0 < seq_len <= target_tokens, got {seq_len}, {target_tokens}")
    mix = mix or DOMAIN_MIX
    assert_disjoint_from_eval(docs)
    n_total = target_tokens // seq_len
    want = {d: int(round(n_total * mix.get(d, 0.0))) for d in CALIB_DOMAINS}
    want[CALIB_DOMAINS[0]] += n_total - sum(want.values())  # rounding remainder -> JA

    by_domain = {d: [doc for doc in docs if doc.domain == d] for d in CALIB_DOMAINS}
    # Pack every domain up to n_total so leftovers can top up a short domain.
    pool = {d: _domain_chunks(tokenizer, by_domain[d], seq_len, n_total) for d in CALIB_DOMAINS}
    picked = {d: pool[d][: want[d]] for d in CALIB_DOMAINS}
    short = n_total - sum(len(v) for v in picked.values())
    for d in CALIB_DOMAINS:
        if short <= 0:
            break
        extra = pool[d][len(picked[d]) : len(picked[d]) + short]
        picked[d] = picked[d] + extra
        short -= len(extra)
    for d in CALIB_DOMAINS:
        if len(picked[d]) < want[d]:
            logger.warning("calib domain %s: %d/%d chunks available", d, len(picked[d]), want[d])
    if short > 0:
        logger.warning("calib corpus short by %d chunks of %d tokens", short, seq_len)

    rows = [c for d in CALIB_DOMAINS for c in picked[d]]
    if not rows:
        raise ValueError("calibration corpus produced no full chunk; provide more text")
    domains = tuple(d for d in CALIB_DOMAINS for _ in picked[d])
    chunks = np.asarray(rows, dtype=np.int32)
    h = hashlib.sha256()
    h.update(f"seq_len={seq_len};".encode())
    h.update(json.dumps(domains).encode())
    h.update(chunks.tobytes())
    sha = h.hexdigest()
    if sha == CORPUS_SHA256:  # astronomically unlikely; asserts the two corpora never alias
        raise CalibrationOverlapError("calibration corpus hash equals the eval CORPUS_SHA256")
    return CalibCorpus(
        chunks=chunks,
        domains=domains,
        seq_len=seq_len,
        sha256=sha,
        domain_tokens={d: len(picked[d]) * seq_len for d in CALIB_DOMAINS},
    )
