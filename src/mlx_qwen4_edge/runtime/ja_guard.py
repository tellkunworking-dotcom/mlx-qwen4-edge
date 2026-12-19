"""Zero-sync 2-layer non-JIS Simplified-Chinese guard for Japanese generation (P3-1 / Plan 003).

Opt-in ``mlx_lm`` logits processor that keeps Qwen4 from emitting characters outside
JIS X 0208 (Simplified-Chinese leakage, e.g. ``关键`` / ``永远`` / ``大袈裥``):

* **Layer 1 (static ``[V]`` mask):** every token whose own complete UTF-8 characters contain
  a non-JIS X 0208 CJK ideograph, or a Chinese-only compound written with JIS-overlapping
  kanji (``ZH_COMPOUNDS``, e.g. ``没有`` / ``并未``), gets ``-1e9``.
* **Layer 2 (2-state UTF-8 prefix automaton):** Byte-Level BPE can split one CJK character
  across tokens (``裥 = b'\\xe8\\xa3' + b'\\xa5'``). After a token that ends on an incomplete
  3-byte sequence with lead ``0xE4..0xE9``, the automaton is in one of ``391`` states
  (``0`` clean, ``1..6`` lead byte only, ``7..390`` lead + 1 continuation byte). Only the
  ``C_tok`` tokens starting with a continuation byte (``cont_tids``) can complete such a
  character, so the per-step penalty is a ``(391, C_tok)`` table row added to those columns.

The tables are pure Python + NumPy (identical on CT 109 and the Mac, no ``transformers``):
raw token bytes come from the inverse GPT-2 byte-to-unicode map over ``get_vocab()``. They
are cached as a bool-packed ``.npz`` keyed by a vocab SHA-256 fingerprint.

``JaGuardLogitsProcessor.__call__`` is zero-sync: pure MLX ops on device arrays (no
``.item()`` / ``.tolist()`` / ``mx.eval``); only shape metadata is read on the host.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)

GUARD_VERSION = "ja_guard/v1"
BAN_PENALTY = -1e9
LEAD_MIN, LEAD_MAX = 0xE4, 0xE9  # UTF-8 lead bytes of U+4000..U+9FFF (CJK Unified block)
N_LEADS = LEAD_MAX - LEAD_MIN + 1  # 6
CONT_MIN, CONT_MAX = 0x80, 0xBF
N_CONT = CONT_MAX - CONT_MIN + 1  # 64
FIRST_2B_STATE = 1 + N_LEADS  # 7
N_STATES = FIRST_2B_STATE + N_LEADS * N_CONT  # 391

ZH_COMPOUNDS = re.compile(
    "没有|并未|永远|身边|怎么|什么|因为|所以|可以|应该|但是|如果|这个|那个|我们|他们|它们|已经"
)
_CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))


# --------------------------------------------------------------------------------------
# Byte / character helpers (pure Python)
# --------------------------------------------------------------------------------------
@cache
def _gpt2_byte_to_unicode() -> dict[int, str]:
    """GPT-2 ``bytes_to_unicode``: printable ASCII + Latin-1 map to themselves, rest -> 256+n."""
    bs = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


@cache
def _gpt2_unicode_to_byte() -> dict[int, int]:
    """Inverse map as a ``str.translate`` table (codepoint -> byte value)."""
    return {ord(u): b for b, u in _gpt2_byte_to_unicode().items()}


def token_str_to_bytes(token: str) -> bytes:
    """Raw bytes of a Byte-Level BPE vocab entry (added tokens fall back to UTF-8)."""
    try:
        return token.translate(_gpt2_unicode_to_byte()).encode("latin-1")
    except UnicodeEncodeError:
        return token.encode("utf-8", errors="surrogatepass")


def is_cont_byte(b: int) -> bool:
    return CONT_MIN <= b <= CONT_MAX


def leading_cont_bytes(raw: bytes) -> int:
    """Number of leading UTF-8 continuation bytes (``0x80..0xBF``)."""
    n = 0
    while n < len(raw) and is_cont_byte(raw[n]):
        n += 1
    return n


def trailing_cjk_prefix_state(raw: bytes) -> int:
    """Automaton state left by ``raw``'s trailing incomplete ``0xE4..0xE9`` 3-byte prefix."""
    if raw and LEAD_MIN <= raw[-1] <= LEAD_MAX:
        return 1 + raw[-1] - LEAD_MIN
    if len(raw) >= 2 and LEAD_MIN <= raw[-2] <= LEAD_MAX and is_cont_byte(raw[-1]):
        return FIRST_2B_STATE + (raw[-2] - LEAD_MIN) * N_CONT + (raw[-1] - CONT_MIN)
    return 0


def state_prefix(state: int) -> bytes:
    """Inverse of ``trailing_cjk_prefix_state`` (``b''`` for the clean state)."""
    if not 0 <= state < N_STATES:
        raise ValueError(f"state {state} outside [0, {N_STATES})")
    if state == 0:
        return b""
    if state < FIRST_2B_STATE:
        return bytes([LEAD_MIN + state - 1])
    lead, cont = divmod(state - FIRST_2B_STATE, N_CONT)
    return bytes([LEAD_MIN + lead, CONT_MIN + cont])


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


@cache
def is_jis_x0208(ch: str) -> bool:
    """``shift_jis`` (not ``cp932``) encodes exactly JIS X 0201 + JIS X 0208 (1st/2nd level)."""
    try:
        ch.encode("shift_jis")
    except UnicodeEncodeError:
        return False
    return True


def is_banned_char(ch: str) -> bool:
    return is_cjk(ch) and not is_jis_x0208(ch)


def is_banned_text(text: str) -> bool:
    return any(is_banned_char(ch) for ch in text) or ZH_COMPOUNDS.search(text) is not None


def is_banned_token_bytes(raw: bytes) -> bool:
    """Layer 1: judge only the token's own complete characters (split edges -> Layer 2)."""
    return is_banned_text(raw.decode("utf-8", errors="ignore"))


# --------------------------------------------------------------------------------------
# Tables (pure NumPy)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class JaGuardTables:
    """Host-side guard tables (see module docstring for the state layout)."""

    vocab_size: int
    static_ban: np.ndarray  # bool [V]
    trail_state: np.ndarray  # int32 [V]   state left by each token (from the clean state)
    cont_1b: np.ndarray  # int32 [V]       continuation byte offset of 1-byte cont tokens, else -1
    trans_1b_to_2b: np.ndarray  # int32 [7, 64]  1-byte state + cont byte -> 2-byte state
    cont_tids: np.ndarray  # int32 [C]     tokens starting with a continuation byte
    state_cont_penalty: np.ndarray  # bool [391, C]  completes a banned character
    fingerprint: str = ""

    @property
    def n_banned(self) -> int:
        return int(self.static_ban.sum())


def _transition_table() -> np.ndarray:
    trans = np.zeros((FIRST_2B_STATE, N_CONT), dtype=np.int32)
    for lead in range(N_LEADS):
        trans[1 + lead] = FIRST_2B_STATE + lead * N_CONT + np.arange(N_CONT, dtype=np.int32)
    return trans


def _completes_banned_char(prefix: bytes, raw: bytes) -> bool:
    """Does ``prefix`` (1-2 byte CJK lead) + ``raw``'s leading cont bytes form a banned char?"""
    need = 3 - len(prefix)
    if leading_cont_bytes(raw) < need:
        return False
    ch = (prefix + raw[:need]).decode("utf-8", errors="ignore")
    return len(ch) == 1 and is_banned_char(ch)


def build_ja_guard_tables(vocab: Mapping[str, int], vocab_size: int) -> JaGuardTables:
    """Build Layer 1 + Layer 2 tables from ``tokenizer.get_vocab()`` (ids ``>= vocab_size``
    are ignored; ids without a vocab entry stay allowed)."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    static_ban = np.zeros(vocab_size, dtype=np.bool_)
    trail_state = np.zeros(vocab_size, dtype=np.int32)
    cont_1b = np.full(vocab_size, -1, dtype=np.int32)
    cont: list[tuple[int, bytes]] = []
    for token, tid in vocab.items():
        if not 0 <= tid < vocab_size:
            continue
        raw = token_str_to_bytes(token)
        static_ban[tid] = is_banned_token_bytes(raw)
        trail_state[tid] = trailing_cjk_prefix_state(raw)
        if raw and is_cont_byte(raw[0]):
            cont.append((tid, raw))
            if len(raw) == 1:
                cont_1b[tid] = raw[0] - CONT_MIN
    cont.sort()
    cont_tids = np.array([tid for tid, _ in cont], dtype=np.int32)
    penalty = np.zeros((N_STATES, len(cont)), dtype=np.bool_)
    for s in range(1, N_STATES):
        prefix = state_prefix(s)
        for j, (_, raw) in enumerate(cont):
            penalty[s, j] = _completes_banned_char(prefix, raw)
    return JaGuardTables(
        vocab_size=vocab_size,
        static_ban=static_ban,
        trail_state=trail_state,
        cont_1b=cont_1b,
        trans_1b_to_2b=_transition_table(),
        cont_tids=cont_tids,
        state_cont_penalty=penalty,
    )


# --------------------------------------------------------------------------------------
# Disk cache (bool-packed .npz, atomic replace)
# --------------------------------------------------------------------------------------
def vocab_fingerprint(vocab: Mapping[str, int], vocab_size: int) -> str:
    """SHA-256 over sorted ``(token_str, tid)`` + ``vocab_size`` + ``GUARD_VERSION``."""
    h = hashlib.sha256(f"{GUARD_VERSION}\0{vocab_size}\0".encode())
    for token, tid in sorted(vocab.items()):
        tb = token.encode("utf-8", errors="surrogatepass")
        h.update(len(tb).to_bytes(4, "little"))
        h.update(tb)
        h.update(int(tid).to_bytes(8, "little", signed=True))
    return h.hexdigest()


def ja_guard_cache_path(cache_dir: Path, fingerprint: str) -> Path:
    return Path(cache_dir) / f"ja_guard_{fingerprint[:16]}.npz"


def save_ja_guard_tables(tables: JaGuardTables, path: Path) -> None:
    """Atomic: write ``<name>.tmp.npz`` then ``os.replace`` (readers never see partial files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    pen = tables.state_cont_penalty
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            version=np.array(GUARD_VERSION),
            fingerprint=np.array(tables.fingerprint),
            vocab_size=np.array(tables.vocab_size, dtype=np.int64),
            static_ban=np.packbits(tables.static_ban),
            trail_state=tables.trail_state.astype(np.int16),
            cont_1b=tables.cont_1b.astype(np.int8),
            trans_1b_to_2b=tables.trans_1b_to_2b.astype(np.int16),
            cont_tids=tables.cont_tids.astype(np.int32),
            penalty=np.packbits(pen, axis=None),
            penalty_shape=np.array(pen.shape, dtype=np.int64),
        )
    os.replace(tmp, path)


def load_ja_guard_tables(path: Path) -> JaGuardTables:
    with np.load(Path(path), allow_pickle=False) as z:
        if str(z["version"]) != GUARD_VERSION:
            raise ValueError(f"{path}: guard version {z['version']} != {GUARD_VERSION}")
        vocab_size = int(z["vocab_size"])
        shape = tuple(int(d) for d in z["penalty_shape"])
        n_pen = shape[0] * shape[1]
        return JaGuardTables(
            vocab_size=vocab_size,
            static_ban=np.unpackbits(z["static_ban"], count=vocab_size).astype(np.bool_),
            trail_state=z["trail_state"].astype(np.int32),
            cont_1b=z["cont_1b"].astype(np.int32),
            trans_1b_to_2b=z["trans_1b_to_2b"].astype(np.int32),
            cont_tids=z["cont_tids"].astype(np.int32),
            state_cont_penalty=np.unpackbits(z["penalty"], count=n_pen)
            .astype(np.bool_)
            .reshape(shape),
            fingerprint=str(z["fingerprint"]),
        )


def load_or_build_ja_guard_tables(
    vocab: Mapping[str, int], vocab_size: int, *, cache_dir: Path | None = None
) -> JaGuardTables:
    """Cache hit -> ``load_ja_guard_tables``; miss -> build (+ atomic save when ``cache_dir``)."""
    fp = vocab_fingerprint(vocab, vocab_size)
    path = ja_guard_cache_path(cache_dir, fp) if cache_dir is not None else None
    if path is not None and path.is_file():
        try:
            tables = load_ja_guard_tables(path)
            if tables.fingerprint == fp and tables.vocab_size == vocab_size:
                return tables
            logger.warning("ja_guard cache %s fingerprint mismatch; rebuilding", path)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("ja_guard cache %s unreadable (%s); rebuilding", path, exc)
    tables = replace(build_ja_guard_tables(vocab, vocab_size), fingerprint=fp)
    if path is not None:
        save_ja_guard_tables(tables, path)
    return tables


# --------------------------------------------------------------------------------------
# MLX logits processor (zero-sync hot path)
# --------------------------------------------------------------------------------------
class JaGuardLogitsProcessor:
    """``mlx_lm`` logits processor ``(tokens, logits) -> logits`` (single-sequence state).

    State is reset when ``tokens`` did not grow by exactly one since the previous call
    (a new prompt; covers ``cur_len <= last_len``) or via ``reset()``.
    """

    def __init__(self, tables: JaGuardTables) -> None:
        self.tables = tables
        self.vocab_size = tables.vocab_size
        mask = np.where(tables.static_ban, np.float32(BAN_PENALTY), np.float32(0.0))
        pen = np.where(tables.state_cont_penalty, np.float32(BAN_PENALTY), np.float32(0.0))
        self.mask_f32 = mx.array(mask)
        self.mask_bf16 = self.mask_f32.astype(mx.bfloat16)
        self.trail_state = mx.array(tables.trail_state.astype(np.int32))
        self.cont_1b = mx.array(tables.cont_1b.astype(np.int32))
        self.trans_1b_to_2b = mx.array(tables.trans_1b_to_2b.astype(np.int32).reshape(-1))
        self.cont_tids = mx.array(tables.cont_tids.astype(np.int32))
        self.pen_f32 = mx.array(pen)
        self.pen_bf16 = self.pen_f32.astype(mx.bfloat16)
        self._n_cont = int(tables.cont_tids.shape[0])
        self._state = mx.array(0, dtype=mx.int32)
        self._last_len = 0

    def reset(self) -> None:
        self._state = mx.array(0, dtype=mx.int32)
        self._last_len = 0

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        if tokens.ndim > 1:
            tokens = tokens[0]
        cur_len = int(tokens.shape[0])
        if cur_len != self._last_len + 1:
            self._state = mx.array(0, dtype=mx.int32)
        self._last_len = cur_len
        if cur_len > 0:
            last = tokens[-1].astype(mx.int32)
            prev = self._state
            c = mx.take(self.cont_1b, last)
            in_1b = (prev >= 1) & (prev < FIRST_2B_STATE) & (c >= 0)
            flat = mx.clip(prev, 0, FIRST_2B_STATE - 1) * N_CONT + mx.maximum(c, 0)
            nxt = mx.take(self.trans_1b_to_2b, flat)
            self._state = mx.where(in_1b, nxt, mx.take(self.trail_state, last)).astype(mx.int32)

        if logits.dtype == mx.bfloat16:
            mask, pen = self.mask_bf16, self.pen_bf16
        elif logits.dtype == mx.float32:
            mask, pen = self.mask_f32, self.pen_f32
        else:
            mask, pen = self.mask_f32.astype(logits.dtype), self.pen_f32.astype(logits.dtype)
        out = logits + mask
        if self._n_cont:
            row = mx.take(pen, self._state, axis=0)
            out = out.at[..., self.cont_tids].add(row)
        return out


def _raw_tokenizer(tokenizer: Any) -> Any:
    """Unwrap ``mlx_lm`` ``TokenizerWrapper`` (``_tokenizer``) to the HF tokenizer."""
    return getattr(tokenizer, "_tokenizer", tokenizer)


def build_ja_guard_processor(
    tokenizer: Any, vocab_size: int, *, cache_dir: Path | None = None
) -> JaGuardLogitsProcessor:
    vocab = _raw_tokenizer(tokenizer).get_vocab()
    tables = load_or_build_ja_guard_tables(vocab, vocab_size, cache_dir=cache_dir)
    logger.info(
        "ja_guard: %d static bans / %d cont tokens / %d states (vocab %d)",
        tables.n_banned,
        int(tables.cont_tids.shape[0]),
        N_STATES,
        vocab_size,
    )
    return JaGuardLogitsProcessor(tables)
