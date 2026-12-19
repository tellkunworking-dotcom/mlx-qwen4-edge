"""P3-1 non-JIS Simplified-Chinese guard (CT 109 + Mac, no mlx_lm / transformers).

The synthetic vocab mirrors the real Qwen4 Byte-Level BPE layout: ids ``0..255`` are the
single-byte tokens in GPT-2 ``bytes_to_unicode`` order, so ``98 == b'\\xa5'``,
``253 == b'\\x9f'``, ``230 == b'\\x88'`` exactly as in the Mac probe
(``大袈裥 = [95779, 96057, 230, 96000, 98]``, ``96000 == b'\\xe8\\xa3'``).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen4_edge.runtime import ja_guard
from mlx_qwen4_edge.runtime.ja_guard import (
    BAN_PENALTY,
    N_STATES,
    JaGuardLogitsProcessor,
    _gpt2_byte_to_unicode,
    build_ja_guard_processor,
    build_ja_guard_tables,
    is_banned_text,
    ja_guard_cache_path,
    load_or_build_ja_guard_tables,
    state_prefix,
    token_str_to_bytes,
    trailing_cjk_prefix_state,
    vocab_fingerprint,
)

V = 100_000
TID_DA, TID_E8A2, TID_E8A3 = 95779, 96057, 96000
TID_A5, TID_9F, TID_88 = 98, 253, 230


def _s(raw: bytes) -> str:
    b2u = _gpt2_byte_to_unicode()
    return "".join(b2u[b] for b in raw)


def _byte_id(b: int) -> int:
    return list(_gpt2_byte_to_unicode()).index(b)


BANNED_WORDS = ["为", "这", "关", "键", "关键", "没有", "并未", "永远", "我们", "已经"]
ALLOWED_WORDS = [
    "永遠",
    "重要",
    "袈",
    "裟",
    "大袈裟",
    "です",
    "カタカナ",
    " hello",
    "😀",
    "、。",
    "日本語",
    "々",
    "并",  # JIS X 0208 level 2 on its own; only the compound 并未 is Chinese-only
    "没",
]


def _vocab() -> dict[str, int]:
    vocab = {u: i for i, u in enumerate(_gpt2_byte_to_unicode().values())}
    extra: dict[int, bytes] = {
        TID_DA: "大".encode(),
        TID_E8A2: b"\xe8\xa2",
        TID_E8A3: b"\xe8\xa3",
        97000: b"\xa3\xa5",  # completes 裥 after a 1-byte 0xE8 prefix
        97001: b"\xa3\x9f",  # completes 裟 after a 1-byte 0xE8 prefix
        97002: b"\xa5abc",  # leading cont byte + ASCII tail
    }
    for i, w in enumerate(BANNED_WORDS + ALLOWED_WORDS):
        extra[50_000 + i] = w.encode()
    for tid, raw in extra.items():
        vocab[_s(raw)] = tid
    vocab["<|im_end|>"] = 99_999
    return vocab


VOCAB = _vocab()
WORD_ID = {w: 50_000 + i for i, w in enumerate(BANNED_WORDS + ALLOWED_WORDS)}


@pytest.fixture(scope="module")
def tables() -> ja_guard.JaGuardTables:
    return build_ja_guard_tables(VOCAB, V)


def _state(proc: JaGuardLogitsProcessor) -> int:
    return int(np.array(proc._state))


def _np(x: mx.array) -> np.ndarray:
    return np.array(x.astype(mx.float32))


# --------------------------------------------------------------------------------------
# Byte helpers
# --------------------------------------------------------------------------------------
def test_gpt2_mapping_roundtrip_and_real_ids() -> None:
    assert len(_gpt2_byte_to_unicode()) == 256
    for b in range(256):
        assert token_str_to_bytes(_s(bytes([b]))) == bytes([b])
    assert (_byte_id(0xA5), _byte_id(0x9F), _byte_id(0x88)) == (TID_A5, TID_9F, TID_88)
    assert token_str_to_bytes(_s("大袈裟".encode())) == "大袈裟".encode()
    assert token_str_to_bytes("<|im_end|>") == b"<|im_end|>"
    assert token_str_to_bytes("漢") == "漢".encode()  # non-mapped added token -> UTF-8


def test_state_layout_matches_probe() -> None:
    assert N_STATES == 391
    assert trailing_cjk_prefix_state(b"\xe8\xa3") == 298  # Mac probe: tid 96000 -> state 298
    assert trailing_cjk_prefix_state(b"\xe8") == 5
    assert trailing_cjk_prefix_state(b"\xe4") == 1 and trailing_cjk_prefix_state(b"\xe9") == 6
    assert trailing_cjk_prefix_state(b"\xe4\x80") == 7
    assert trailing_cjk_prefix_state(b"\xe9\xbf") == 390
    assert trailing_cjk_prefix_state("大".encode()) == 0
    assert trailing_cjk_prefix_state(b"\xe3\x81") == 0  # kana lead 0xE3 is out of scope
    for s in range(N_STATES):
        assert trailing_cjk_prefix_state(state_prefix(s)) == s


def test_text_predicate() -> None:
    for w in BANNED_WORDS:
        assert is_banned_text(w), w
    for w in ALLOWED_WORDS:
        assert not is_banned_text(w), w


# --------------------------------------------------------------------------------------
# Layer 1: static mask
# --------------------------------------------------------------------------------------
def test_static_mask_bans_and_zero_false_blocks(tables: ja_guard.JaGuardTables) -> None:
    for w in BANNED_WORDS:
        assert tables.static_ban[WORD_ID[w]], w
    for w in ALLOWED_WORDS:
        assert not tables.static_ban[WORD_ID[w]], w
    assert not tables.static_ban[:256].any()  # single bytes are never statically banned
    assert not tables.static_ban[[TID_DA, TID_E8A2, TID_E8A3, 97000, 97001, 97002]].any()
    assert tables.n_banned == len(BANNED_WORDS)


def test_layer2_tables(tables: ja_guard.JaGuardTables) -> None:
    cont = set(tables.cont_tids.tolist())
    assert cont == {_byte_id(b) for b in range(0x80, 0xC0)} | {97000, 97001, 97002}
    assert tables.state_cont_penalty.shape == (N_STATES, len(cont))
    assert not tables.state_cont_penalty[0].any()  # clean state: zero cost
    assert tables.trail_state[TID_E8A3] == 298 and tables.trail_state[TID_E8A2] == 297
    assert tables.cont_1b[TID_A5] == 0xA5 - 0x80 and tables.cont_1b[97000] == -1
    assert tables.trans_1b_to_2b[5, 0x23] == 298


# --------------------------------------------------------------------------------------
# Processor: split UTF-8
# --------------------------------------------------------------------------------------
def _run(proc: JaGuardLogitsProcessor, ids: list[int], logits: mx.array) -> np.ndarray:
    return _np(proc(mx.array(ids, dtype=mx.int32), logits))


def test_two_token_split_daikesa(tables: ja_guard.JaGuardTables) -> None:
    proc = JaGuardLogitsProcessor(tables)
    prompt = [1, 2, 3]
    _run(proc, prompt, mx.zeros((V,)))
    seq = [*prompt, TID_DA, TID_E8A2, TID_88]  # 大袈 (袈 = [96057, 230])
    for n, want in zip(range(len(prompt) + 1, len(seq) + 1), (0, 297, 0), strict=True):
        out = _run(proc, seq[:n], mx.zeros((V,)))
        assert _state(proc) == want
        if want == 297:  # after b'\xe8\xa2': 0x88 completes 袈 (JIS), 0xA5 completes 袥 (non-JIS)
            assert out[TID_88] == 0.0 and out[TID_A5] == BAN_PENALTY
        else:
            assert out[TID_A5] == 0.0  # clean state: no Layer 2 penalty
    out = _run(proc, [*seq, TID_E8A3], mx.zeros((V,)))
    assert _state(proc) == 298
    assert out[TID_A5] == BAN_PENALTY  # b'\xa5' -> 裥 (non-JIS)
    assert out[TID_9F] == 0.0  # b'\x9f' -> 裟 (JIS X 0208)
    assert out[97002] == BAN_PENALTY  # b'\xa5abc' also completes 裥
    # Generating 裟 returns to the clean state.
    out = _run(proc, [*seq, TID_E8A3, TID_9F], mx.zeros((V,)))
    assert _state(proc) == 0 and out[TID_A5] == 0.0


def test_three_token_split(tables: ja_guard.JaGuardTables) -> None:
    proc = JaGuardLogitsProcessor(tables)
    e8, a3 = _byte_id(0xE8), _byte_id(0xA3)
    out = _run(proc, [7, e8], mx.zeros((V,)))
    assert _state(proc) == 5
    assert out[97000] == BAN_PENALTY  # b'\xa3\xa5' completes 裥 from 1-byte state
    assert out[97001] == 0.0  # b'\xa3\x9f' completes 裟
    assert out[TID_A5] == 0.0  # single byte cannot complete from a 1-byte state
    out = _run(proc, [7, e8, a3], mx.zeros((V,)))
    assert _state(proc) == 298  # 1-byte -> 2-byte transition
    assert out[TID_A5] == BAN_PENALTY
    assert out[TID_9F] == 0.0


# --------------------------------------------------------------------------------------
# Processor: reset, shapes, dtypes
# --------------------------------------------------------------------------------------
def test_sequence_reset(tables: ja_guard.JaGuardTables) -> None:
    proc = JaGuardLogitsProcessor(tables)
    _run(proc, [1, 2, TID_E8A3], mx.zeros((V,)))
    assert _state(proc) == 298
    # New, shorter sequence (cur_len <= last_len): state comes from its own last token only.
    out = _run(proc, [1, 2, 3], mx.zeros((V,)))
    assert _state(proc) == 0 and out[TID_A5] == 0.0
    # A lone cont byte after a reset must not be treated as a 1-byte -> 2-byte transition.
    _run(proc, [1, _byte_id(0xE8)], mx.zeros((V,)))
    assert _state(proc) == 5
    proc.reset()
    assert proc._last_len == 0
    _run(proc, [1, _byte_id(0xA3)], mx.zeros((V,)))
    assert _state(proc) == 0
    # A longer new prompt (did not grow by exactly one) also resets.
    _run(proc, [1, 2, _byte_id(0xE8)], mx.zeros((V,)))
    _run(proc, [1, 2, 3, 4, 5, _byte_id(0xA3)], mx.zeros((V,)))
    assert _state(proc) == 0


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(V,), (1, V), (2, V)])
def test_shapes_and_dtypes(
    tables: ja_guard.JaGuardTables, dtype: mx.Dtype, shape: tuple[int, ...]
) -> None:
    proc = JaGuardLogitsProcessor(tables)
    logits = mx.random.normal(shape, key=mx.random.key(0)).astype(dtype)
    raw = proc(mx.array([1, TID_E8A3], dtype=mx.int32), logits)
    assert raw.shape == logits.shape and raw.dtype == dtype
    flat, ref = _np(raw).reshape(-1, V), _np(logits).reshape(-1, V)
    for row in range(flat.shape[0]):
        assert flat[row, TID_A5] < -1e4
        assert flat[row, WORD_ID["关键"]] < -1e4
        for tid in (TID_9F, WORD_ID["永遠"], WORD_ID["です"], 99_999):
            assert flat[row, tid] == ref[row, tid]
    # Exactly the static bans + the state-298 penalty row are pushed down, nothing else.
    expect = tables.static_ban.copy()
    expect[tables.cont_tids[tables.state_cont_penalty[298]]] = True
    for row in range(flat.shape[0]):
        assert np.array_equal(flat[row] < -1e4, expect)


def test_empty_cont_tids_tiny_vocab() -> None:
    vocab = {_s("为".encode()): 0, _s(b"a"): 1, _s("大".encode()): 2}
    t = build_ja_guard_tables(vocab, 4)
    assert t.cont_tids.shape == (0,) and t.state_cont_penalty.shape == (N_STATES, 0)
    proc = JaGuardLogitsProcessor(t)
    out = _run(proc, [1, 2], mx.zeros((1, 4), dtype=mx.bfloat16))
    assert out[0, 1:].tolist() == [0.0, 0.0, 0.0]
    assert out[0, 0] < -1e8


# --------------------------------------------------------------------------------------
# Disk cache
# --------------------------------------------------------------------------------------
def test_cache_roundtrip_and_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = load_or_build_ja_guard_tables(VOCAB, V, cache_dir=tmp_path)
    fp = vocab_fingerprint(VOCAB, V)
    path = ja_guard_cache_path(tmp_path, fp)
    assert built.fingerprint == fp and path.is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]  # no .tmp.npz leftover

    def boom(*_: object) -> None:
        raise AssertionError("cache miss: tables rebuilt")

    monkeypatch.setattr(ja_guard, "build_ja_guard_tables", boom)
    loaded = load_or_build_ja_guard_tables(VOCAB, V, cache_dir=tmp_path)
    assert loaded.fingerprint == fp and loaded.vocab_size == V
    for name in (
        "static_ban",
        "trail_state",
        "cont_1b",
        "trans_1b_to_2b",
        "cont_tids",
        "state_cont_penalty",
    ):
        a, b = getattr(built, name), getattr(loaded, name)
        assert a.dtype == b.dtype and np.array_equal(a, b), name


def test_cache_rebuilds_on_corruption_and_vocab_change(tmp_path: Path) -> None:
    fp = vocab_fingerprint(VOCAB, V)
    path = ja_guard_cache_path(tmp_path, fp)
    path.write_bytes(b"not an npz")
    t = load_or_build_ja_guard_tables(VOCAB, V, cache_dir=tmp_path)
    assert t.fingerprint == fp and t.n_banned == len(BANNED_WORDS)
    changed = dict(VOCAB) | {_s("这个".encode()): 60_000}
    assert vocab_fingerprint(changed, V) != fp
    assert vocab_fingerprint(VOCAB, V + 1) != fp


def test_build_processor_unwraps_tokenizer_wrapper(tmp_path: Path) -> None:
    class Raw:
        def get_vocab(self) -> dict[str, int]:
            return VOCAB

    class Wrapper:
        _tokenizer = Raw()

    proc = build_ja_guard_processor(Wrapper(), V, cache_dir=tmp_path)
    assert isinstance(proc, JaGuardLogitsProcessor) and proc.vocab_size == V
    assert len(list(tmp_path.glob("ja_guard_*.npz"))) == 1


# --------------------------------------------------------------------------------------
# Zero-sync / import guards
# --------------------------------------------------------------------------------------
def test_call_has_no_host_sync() -> None:
    src = textwrap.dedent(inspect.getsource(JaGuardLogitsProcessor.__call__))
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("item", "tolist"), node.attr
            if isinstance(node.value, ast.Name):
                assert (node.value.id, node.attr) != ("mx", "eval")
                assert node.value.id not in ("np", "numpy")


def test_no_top_level_mlx_lm_or_transformers_import() -> None:
    for node in ast.parse(inspect.getsource(ja_guard)).body:
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for n in names:
            assert not n.startswith(("mlx_lm", "transformers")), n
