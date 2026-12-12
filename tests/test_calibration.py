"""P0-2 calibration: upper-tri storage, eval-disjoint corpus, layer-batched FP64 collector."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from conftest import (
    ToySwitchGLU,
    ToySwitchLinear,
    ToyTokenizer,
    calib_lines,
    gather_sort,
    gpu_is_default,
    scatter_unsort,
    toy_loader,
    toy_moe_lm,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors import safe_open

from mlx_qwen4_edge.calibration import (
    ACTIVITY_FILE,
    SUMMARY_FILE,
    CalibDoc,
    CalibrationOverlapError,
    assert_disjoint_from_eval,
    build_calib_corpus,
    collect_calibration_stats,
    layer_file,
    load_layer_arrays,
    pack_upper_tri,
    parse_calib_lines,
    run_calibration,
    unpack_upper_tri,
    validate_layer_file,
)
from mlx_qwen4_edge.calibration.hessian_io import H_IN, H_MID, N_IN, N_MID, tri_dim
from mlx_qwen4_edge.eval.corpus import CORPUS_SHA256, EVAL_PASSAGES
from mlx_qwen4_edge.runtime.qwen4_loader import RotatedSwitchGLU

PROPERTY = settings(max_examples=20, deadline=None)


# --- upper-triangular storage -------------------------------------------------------------
@PROPERTY
@given(d=st.integers(1, 48), batch=st.integers(0, 3), seed=st.integers(0, 2**31 - 1))
def test_pack_unpack_upper_tri_exact_symmetry(d: int, batch: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(*([batch] if batch else []), d, d))
    sym = (a + np.swapaxes(a, -1, -2)).astype(np.float32).astype(np.float64)  # FP32-exact
    packed = pack_upper_tri(sym)
    assert packed.dtype == np.float32 and packed.shape[-1] == d * (d + 1) // 2
    out = unpack_upper_tri(packed, d)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, np.swapaxes(out, -1, -2))  # bit-exact symmetry
    np.testing.assert_array_equal(out, sym)
    assert tri_dim(packed.shape[-1]) == d


def test_unpack_rejects_wrong_size_and_tri_dim_rejects_non_triangular() -> None:
    with pytest.raises(ValueError):
        unpack_upper_tri(np.zeros(7, np.float32), 3)
    with pytest.raises(ValueError):
        tri_dim(7)


# --- corpus & disjointness ----------------------------------------------------------------
def test_eval_passages_and_fragments_are_rejected() -> None:
    clean = [CalibDoc("完全に独立した校正用の文章です。" * 3, "ja")]
    assert_disjoint_from_eval(clean)
    pid, _, text = EVAL_PASSAGES[1]
    sentence = next(s for s in text.split("。") if len(s) > 30)
    leaks = [
        CalibDoc(text, "ja"),  # exact
        CalibDoc("前置き。" + text + "後書き。", "ja"),  # passage embedded
        CalibDoc("無関係な前文。" + sentence + "。続き", "ja"),  # one distinctive sentence
        CalibDoc(text[10:60], "ja"),  # doc is a substring of a passage
        CalibDoc(
            "pre\n    lo, hi = 0, len(nums)\ndef binary_search_left(nums: list[int], "
            "target: int) -> int:\n",
            "code",
        ),
    ]
    for doc in leaks:
        with pytest.raises(CalibrationOverlapError):
            assert_disjoint_from_eval([*clean, doc])


def test_corpus_domain_mix_topup_sha_and_parsing() -> None:
    docs = parse_calib_lines(calib_lines(90))
    assert {d.domain for d in docs} == {"ja", "en", "code"}
    corpus = build_calib_corpus(docs, ToyTokenizer(), seq_len=64, target_tokens=6400)
    assert corpus.chunks.shape == (100, 64) and corpus.chunks.dtype == np.int32
    assert corpus.domain_tokens == {"ja": 40 * 64, "en": 35 * 64, "code": 25 * 64}
    assert corpus.sha256 != CORPUS_SHA256 and len(corpus.sha256) == 64
    again = build_calib_corpus(docs, ToyTokenizer(), seq_len=64, target_tokens=6400)
    assert again.sha256 == corpus.sha256  # deterministic
    unused_tail = build_calib_corpus(docs[:-3], ToyTokenizer(), seq_len=64, target_tokens=6400)
    assert unused_tail.sha256 == corpus.sha256  # hash covers the packed tokens, not the file
    other = build_calib_corpus(docs[1:], ToyTokenizer(), seq_len=64, target_tokens=6400)
    assert other.sha256 != corpus.sha256

    # JA-only text: the other domains are topped up from JA chunks, total preserved.
    ja_only = [d for d in docs if d.domain == "ja"]
    topped = build_calib_corpus(ja_only, ToyTokenizer(), seq_len=64, target_tokens=1280)
    assert topped.chunks.shape[0] == 20 and topped.domain_tokens["ja"] == 1280

    plain = parse_calib_lines(["def f(x):\n", "これは日本語の文章です。今日は晴れ。", "plain text"])
    assert [d.domain for d in plain] == ["code", "ja", "en"]
    assert parse_calib_lines(['{"text": "1 + 1 = 2", "domain": "math"}'])[0].domain == "code"
    with pytest.raises(ValueError, match="unknown domain"):
        parse_calib_lines(['{"text": "x", "domain": "fr"}'])
    with pytest.raises(CalibrationOverlapError):
        build_calib_corpus([*docs, CalibDoc(EVAL_PASSAGES[3][2], "en")], ToyTokenizer())


# --- collector ----------------------------------------------------------------------------
def _reference_stats(model, corpus) -> dict[int, dict[str, np.ndarray]]:  # noqa: ANN001
    """Independent FP64 reference: router + SwiGLU recomputed per token in NumPy."""
    ref: dict[int, dict[str, np.ndarray]] = {}
    for row in corpus.chunks:
        h = model.inputs(mx.array(row)[None])
        for li, layer in enumerate(model.layers):
            sw = layer.mlp.switch_mlp
            inds, scores = layer.mlp.route(h)
            x = np.array(h, np.float64).reshape(-1, h.shape[-1])
            idx = np.array(inds).reshape(x.shape[0], -1)
            sc = np.array(scores, np.float64).reshape(idx.shape)
            g, u = (np.array(p.weight, np.float64) for p in (sw.gate_proj, sw.up_proj))
            e_count, d_mid = g.shape[0], g.shape[1]
            r = ref.setdefault(
                li,
                {
                    "s_in": np.zeros((x.shape[1],) * 2),
                    "s_mid": np.zeros((e_count, d_mid, d_mid)),
                    "n": np.zeros(e_count, np.int64),
                    "g": np.zeros(e_count),
                },
            )
            r["s_in"] += x.T @ x
            for t in range(x.shape[0]):
                for j, e in enumerate(idx[t]):
                    a, b = g[e] @ x[t], u[e] @ x[t]
                    hm = a / (1 + np.exp(-a)) * b
                    r["s_mid"][e] += np.outer(hm, hm)
                    r["n"][e] += 1
                    r["g"][e] += sc[t, j]
            h = layer(h)
    return ref


@pytest.mark.parametrize("seq_len", [16, 64])  # 16*2 = 32 < 64: unsorted; 128 >= 64: sorted
def test_collector_matches_fp64_reference_sorted_and_unsorted(tmp_path: Path, seq_len: int) -> None:
    model = toy_moe_lm(hidden=32, d_mid=16, experts=8, layers=2, seed=3)
    docs = parse_calib_lines(calib_lines(30))
    corpus = build_calib_corpus(docs, ToyTokenizer(), seq_len=seq_len, target_tokens=1024)
    out = tmp_path / "stats"
    summary = collect_calibration_stats(model, corpus, out, layers_per_pass=1, min_tokens=200)

    # hooks are fully removed
    for layer in model.layers:
        assert type(layer.mlp.switch_mlp) is ToySwitchGLU
        assert type(layer.mlp.switch_mlp.down_proj) is ToySwitchLinear
        assert type(layer.mlp.gate).__name__ == "Linear"
    assert not list(out.glob(".*tmp*"))
    assert summary["passes_run"] == 2 and summary["total_tokens"] == corpus.total_tokens

    ref = _reference_stats(model, corpus)
    # Activations come from MLX (FP32 on CPU; NAX TF32-like on an M5 Pro GPU).
    tol = 5e-3 if gpu_is_default() else 1e-5
    for li, r in ref.items():
        path = layer_file(out, li)
        assert validate_layer_file(path, corpus.sha256)
        arr = load_layer_arrays(path, (H_IN, N_IN, H_MID, N_MID))
        n = int(arr[N_IN])
        assert n == corpus.total_tokens
        c_in = unpack_upper_tri(arr[H_IN], 32)
        np.testing.assert_allclose(c_in, r["s_in"] / n, rtol=0, atol=tol * np.abs(c_in).max())
        np.testing.assert_array_equal(arr[N_MID], r["n"])
        c_mid = unpack_upper_tri(arr[H_MID], 16)
        for e in range(8):
            want = r["s_mid"][e] / max(r["n"][e], 1)
            scale = max(np.abs(want).max(), 1e-12)
            assert np.abs(c_mid[e] - want).max() <= tol * scale, f"layer {li} expert {e}"

    with safe_open(str(out / ACTIVITY_FILE), framework="numpy") as f:
        counts, gsum = f.get_tensor("routing_counts"), f.get_tensor("gate_weight_sum")
        assert counts.dtype == np.int64 and counts.shape == (2, 8)
        assert gsum.dtype == np.float64 and f.get_tensor("gate_weight_sq_sum").shape == (2, 8)
        assert int(f.get_tensor("total_tokens")) == corpus.total_tokens
    for li in range(2):
        np.testing.assert_array_equal(counts[li], ref[li]["n"])
        np.testing.assert_allclose(gsum[li], ref[li]["g"], rtol=1e-4)
    assert counts.sum() == 2 * 2 * corpus.total_tokens  # top-2, two layers

    saved = json.loads((out / SUMMARY_FILE).read_text())
    assert saved["experts_ge_min_tokens_ratio"] == pytest.approx((counts >= 200).mean())
    assert saved["min_tokens_threshold"] == 200 and saved["space"] == "unrotated"
    assert saved["calib_sha256"] == corpus.sha256 != CORPUS_SHA256
    assert set(saved["per_layer"]["0"]) == {
        "n_e_min",
        "n_e_median",
        "n_e_max",
        "experts_ge_min_tokens",
    }


def test_collector_resume_skips_valid_layers_and_redoes_corrupt(tmp_path: Path) -> None:
    model = toy_moe_lm(hidden=32, d_mid=16, layers=3, seed=5)
    corpus = build_calib_corpus(
        parse_calib_lines(calib_lines(30)), ToyTokenizer(), seq_len=32, target_tokens=512
    )
    out = tmp_path / "stats"
    first = collect_calibration_stats(model, corpus, out, layers_per_pass=2)
    assert first["passes_run"] == 2  # ceil(3 / 2)
    mtimes = {i: layer_file(out, i).stat().st_mtime_ns for i in range(3)}

    again = collect_calibration_stats(model, corpus, out, layers_per_pass=2)
    assert again["passes_run"] == 0 and again["layers_resumed"] == [0, 1, 2]
    assert {i: layer_file(out, i).stat().st_mtime_ns for i in range(3)} == mtimes

    layer_file(out, 1).write_bytes(layer_file(out, 1).read_bytes()[:100])  # truncated
    fixed = collect_calibration_stats(model, corpus, out, layers_per_pass=2)
    assert fixed["passes_run"] == 1 and fixed["layers_resumed"] == [0, 2]
    assert validate_layer_file(layer_file(out, 1), corpus.sha256)

    other = build_calib_corpus(
        parse_calib_lines(calib_lines(30, seed=1)), ToyTokenizer(), seq_len=32, target_tokens=512
    )
    assert not validate_layer_file(layer_file(out, 0), other.sha256)  # different corpus
    no_resume = collect_calibration_stats(model, corpus, out, layers_per_pass=3, resume=False)
    assert no_resume["passes_run"] == 1 and no_resume["layers_resumed"] == []


def test_run_calibration_entry_point_and_rotated_model_refusal(tmp_path: Path) -> None:
    calib = tmp_path / "calib.jsonl"
    calib.write_text("\n".join(calib_lines(30)) + "\n", encoding="utf-8")
    model = toy_moe_lm(hidden=32, d_mid=16, layers=2, seed=7)
    summary = run_calibration(
        tmp_path / "model",
        tmp_path / "stats",
        calib_file=calib,
        target_tokens=512,
        seq_len=32,
        model_loader=toy_loader(model),
        tokenizer_loader=lambda _p: ToyTokenizer(),
    )
    wired = summary["load"]["wired_limit_bytes"]
    assert (isinstance(wired, int) and wired > 0) if mx.metal.is_available() else wired is None
    assert (tmp_path / "stats" / ACTIVITY_FILE).is_file()

    leak = tmp_path / "leak.jsonl"
    leak.write_text(json.dumps({"text": EVAL_PASSAGES[0][2], "domain": "ja"}) + "\n")
    with pytest.raises(CalibrationOverlapError):
        run_calibration(
            tmp_path / "model",
            tmp_path / "x",
            calib_file=leak,
            model_loader=toy_loader(model),
            tokenizer_loader=lambda _p: ToyTokenizer(),
        )

    mlp = model.layers[0].mlp
    mlp.switch_mlp = RotatedSwitchGLU(
        mlp.switch_mlp, gather_sort=gather_sort, scatter_unsort=scatter_unsort
    )
    corpus = build_calib_corpus(
        parse_calib_lines(calib_lines(30)), ToyTokenizer(), seq_len=32, target_tokens=512
    )
    with pytest.raises(ValueError, match="UNROTATED"):
        collect_calibration_stats(model, corpus, tmp_path / "rot")
