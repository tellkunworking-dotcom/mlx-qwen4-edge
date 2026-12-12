"""ADR-001 two-pass evaluation: corpus pin, KL / Top-k, Cosine / CKA, RL gates, Pass 1 -> 2."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlx_qwen4_edge.cli import build_parser
from mlx_qwen4_edge.eval import (
    CORPUS_SHA256,
    EVAL_PASSAGES,
    compare_tensors_against_ref,
    corpus_sha256,
    evaluate_rl_gates,
    kl_and_topk,
    linear_cka,
    mean_cosine,
    run_pass1_reference,
    run_pass2_compare,
)
from mlx_qwen4_edge.eval.metrics import nll_sum
from mlx_qwen4_edge.eval.two_pass import (
    BENCH_FILE,
    REF_FILE,
    find_decoder_layers,
    verify_reference,
)

PROPERTY = settings(max_examples=15, deadline=None)


# --- corpus ---------------------------------------------------------------------------
def test_corpus_sha256_is_pinned_to_saved_b0_reference() -> None:
    expected = "70f5c24860ab7649e547baa54e25e5ffce01ea4f888a810a90a61ab171210a4a"
    assert corpus_sha256() == expected == CORPUS_SHA256
    assert len(EVAL_PASSAGES) == 8 and len({p[0] for p in EVAL_PASSAGES}) == 8
    assert Counter(p[1] for p in EVAL_PASSAGES) == {"ja": 3, "en": 3, "code": 2}


# --- KL / Top-k -----------------------------------------------------------------------
def _np_kl(ref: np.ndarray, cand: np.ndarray) -> float:
    def log_softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    lr, lc = log_softmax(ref), log_softmax(cand)
    return float((np.exp(lr) * (lr - lc)).sum())


def test_kl_identical_distribution_is_zero_with_full_topk() -> None:
    ref = mx.random.normal((37, 50), key=mx.random.key(0)) * 3
    kl, t1, t5, n = kl_and_topk(ref, ref)
    assert n == 37 and t1 == 37 and t5 == 37
    assert abs(kl) < 1e-5


@PROPERTY
@given(seed=st.integers(0, 2**31 - 1), shift=st.floats(-50, 50), scale=st.floats(0.1, 4.0))
def test_kl_shift_invariance_gibbs_and_fp64(seed: int, shift: float, scale: float) -> None:
    k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
    ref = mx.random.normal((2, 6, 40), key=k1) * scale
    cand = ref + 0.5 * mx.random.normal((2, 6, 40), key=k2)
    row_shift = shift + mx.random.normal((2, 6, 1), key=k3)  # per-token constant
    kl, *_ = kl_and_topk(ref, cand)
    kl_shifted, *_ = kl_and_topk(ref + row_shift, cand - row_shift)
    assert kl > 0  # Gibbs: D_KL > 0 for P != Q
    assert abs(kl - kl_shifted) < 1e-4 * max(1.0, kl)  # softmax is shift invariant
    ref_np, cand_np = (np.array(a, np.float64).reshape(-1, 40) for a in (ref, cand))
    assert abs(kl - _np_kl(ref_np, cand_np)) < 1e-4 * max(1.0, kl)


def test_topk_semantics_and_shape_check() -> None:
    ref = mx.array([[5.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0]])
    # row 0: cand argmax is 1 but ref argmax 0 is still in cand top-5 -> top1 miss, top5 hit
    # row 1: ref argmax 6 is cand's lowest logit -> miss both
    cand = mx.array([[4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -9.0]])
    _, t1, t5, n = kl_and_topk(ref, cand)
    assert (t1, t5, n) == (0, 1, 2)
    with pytest.raises(ValueError, match="shapes"):
        kl_and_topk(ref, cand[:, :5])


def test_nll_sum_matches_cross_entropy() -> None:
    logits = mx.random.normal((5, 11), key=mx.random.key(4))
    toks = [3, 1, 4, 1, 5]
    s, n = nll_sum(logits, toks)
    lp = np.array(logits, np.float64)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    assert n == 4 and abs(s + sum(lp[t, toks[t + 1]] for t in range(4))) < 1e-5


# --- Cosine / CKA ---------------------------------------------------------------------
def test_cosine_and_cka_identity_orthogonal_invariance_and_noise_monotonicity() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 32)) + rng.normal(size=(1, 32)) * 3  # non-zero mean
    assert mean_cosine(x, x) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-12)

    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    assert linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-10)  # orthogonal invariance
    assert linear_cka(x, 7.5 * x) == pytest.approx(1.0, abs=1e-10)  # isotropic scale
    assert mean_cosine(x, x @ q) < 0.9  # cosine is NOT rotation invariant (by design)

    noise = rng.normal(size=x.shape)
    cos = [mean_cosine(x, x + s * noise) for s in (0.01, 0.1, 0.5, 2.0)]
    cka = [linear_cka(x, x + s * noise) for s in (0.01, 0.1, 0.5, 2.0)]
    assert all(a > b for a, b in zip(cos, cos[1:], strict=False))
    assert all(a > b for a, b in zip(cka, cka[1:], strict=False))
    assert linear_cka(x, rng.normal(size=(64, 8))) < 0.5  # independent: low CKA
    with pytest.raises(ValueError):
        mean_cosine(x, x[:, :5])


# --- RL gates -------------------------------------------------------------------------
_PASS = {"L10": {"cosine": 0.985, "cka": 0.98}, "L39": {"cosine": 0.99, "cka": 0.999}}
_BOUNDARY: dict[str, Any] = {
    "overall_kl": 0.05,
    "ja_delta_ppl_pct": 3.0,
    "en_delta_ppl_pct": 3.0,
    "repr_metrics": _PASS,
    "active_mem_gib": 24.0,
}


def test_rl_gates_inclusive_boundaries_all_pass() -> None:
    assert evaluate_rl_gates(**_BOUNDARY) == dict.fromkeys(
        ("G-RL-1", "G-RL-2", "G-RL-3", "G-RL-4"), True
    )


@pytest.mark.parametrize(
    ("override", "failing"),
    [
        ({"overall_kl": 0.0501}, "G-RL-1"),
        ({"ja_delta_ppl_pct": 3.01}, "G-RL-2"),
        ({"en_delta_ppl_pct": 3.01}, "G-RL-2"),
        ({"repr_metrics": {**_PASS, "L20": {"cosine": 0.9849, "cka": 0.99}}}, "G-RL-3"),
        ({"repr_metrics": {**_PASS, "L30": {"cosine": 0.99, "cka": 0.9799}}}, "G-RL-3"),
        ({"repr_metrics": {}}, "G-RL-3"),
        ({"active_mem_gib": 24.292}, "G-RL-4"),  # E1 measured value (experiment 003)
    ],
)
def test_rl_gates_single_failure(override: dict[str, Any], failing: str) -> None:
    gates = evaluate_rl_gates(**(_BOUNDARY | override))
    assert {k for k, ok in gates.items() if not ok} == {failing}


# --- compare_tensors_against_ref ------------------------------------------------------
V, HOOKS = 48, (1, 3)


def _fake_tensors(seed: int, noise: float = 0.0, base: dict | None = None) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    out: dict[str, mx.array] = {}
    total = 0
    for i, (pid, _, _) in enumerate(EVAL_PASSAGES):
        t = 5 + i
        total += t
        out[f"tokens.{pid}"] = mx.array(np.arange(t) % V, dtype=mx.int32)
        out[f"logits.{pid}"] = mx.array(rng.normal(size=(t, V)) * 2, dtype=mx.float16)
    for layer in HOOKS:
        out[f"hidden.L{layer}"] = mx.array(rng.normal(size=(total, 4, 16)), dtype=mx.float32)
    if base is not None:  # candidate = base + noise
        out = {
            k: v if k.startswith("tokens.") else (base[k] + noise * out[k]).astype(base[k].dtype)
            for k, v in base.items()
        }
    return out


_PPL_B0 = {"overall": 6.0, "ja": 9.0, "en": 12.0, "code": 1.5}


def test_compare_identical_candidate_and_safetensors_roundtrip(tmp_path: Path) -> None:
    ref = _fake_tensors(0)
    path = tmp_path / "ref.safetensors"
    mx.save_safetensors(str(path), ref)
    loaded = mx.load(str(path))
    assert isinstance(loaded, dict)
    rep = compare_tensors_against_ref(
        loaded, ref, _PPL_B0, _PPL_B0,
        candidate_name="B0-self", baseline_name="B0", active_mem_gib=20.0, hook_layers=HOOKS,
    )  # fmt: skip
    assert rep["corpus_sha256"] == CORPUS_SHA256
    assert rep["overall"]["tokens"] == sum(5 + i for i in range(8))
    assert abs(rep["overall"]["kl_mean"]) < 1e-6
    assert rep["overall"]["top1_pct"] == rep["overall"]["top5_pct"] == 100.0
    assert all(rep["domains"][d]["delta_ppl_pct"] == 0.0 for d in ("ja", "en", "code"))
    for m in rep["representation"].values():
        assert m["dims"] == 64
        assert m["cosine"] == pytest.approx(1.0) and m["cka"] == pytest.approx(1.0)
    assert rep["rl_gates_passed"] == 4


def test_compare_noisy_candidate_aggregates_consistently() -> None:
    ref = _fake_tensors(0)
    cand = _fake_tensors(1, noise=0.8, base=ref)
    cand_ppl = {"overall": 6.3, "ja": 9.9, "en": 12.24, "code": 1.53}
    rep = compare_tensors_against_ref(
        ref, cand, _PPL_B0, cand_ppl,
        candidate_name="E1", baseline_name="B0", active_mem_gib=24.29, hook_layers=HOOKS,
    )  # fmt: skip
    ps = rep["passages"]
    # overall / domain means are token-weighted means of the passages
    weighted = sum(p["kl_mean"] * p["tokens"] for p in ps.values()) / rep["overall"]["tokens"]
    assert rep["overall"]["kl_mean"] == pytest.approx(weighted, rel=1e-9)
    domain_tokens = sum(rep["domains"][d]["tokens"] for d in ("ja", "en", "code"))
    assert domain_tokens == rep["overall"]["tokens"]
    assert rep["overall"]["kl_mean"] > 0.05 and rep["overall"]["top1_pct"] < 100
    assert rep["domains"]["ja"]["delta_ppl_pct"] == pytest.approx(10.0)
    assert rep["domains"]["en"]["delta_ppl_pct"] == pytest.approx(2.0)
    assert rep["rl_gates"] == {"G-RL-1": False, "G-RL-2": False, "G-RL-3": False, "G-RL-4": False}
    json.dumps(rep)  # report is JSON-serialisable

    bad = dict(cand) | {f"tokens.{EVAL_PASSAGES[0][0]}": mx.zeros((5,), dtype=mx.int32)}
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        compare_tensors_against_ref(
            ref, bad, _PPL_B0, cand_ppl,
            candidate_name="E1", baseline_name="B0", active_mem_gib=1.0, hook_layers=HOOKS,
        )  # fmt: skip


# --- Pass 1 -> Pass 2 E2E on a toy 40-layer model -----------------------------------------
class _Tok:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 97 for c in text]


class _Layer(nn.Module):
    def __init__(self, d: int, eps: float) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.eps = eps

    def __call__(self, h: mx.array) -> mx.array:
        return h + self.eps * mx.tanh(self.lin(h))


class _Inner(nn.Module):
    def __init__(self, d: int, n: int, eps: float) -> None:
        super().__init__()
        self.layers = [_Layer(d, eps) for _ in range(n)]


class _ToyLM(nn.Module):
    def __init__(self, seed: int = 0, perturb: float = 0.0) -> None:
        super().__init__()
        mx.random.seed(seed)
        self.embed = nn.Embedding(97, 16)
        self.model = _Inner(16, 40, 0.3)
        if perturb:
            mx.random.seed(seed + 1)
            noise = _Inner(16, 40, 0.3)
            for a, b in zip(self.model.layers, noise.layers, strict=True):
                a.lin.weight = a.lin.weight + perturb * b.lin.weight

    def __call__(self, toks: mx.array) -> mx.array:
        h = self.embed(toks)
        for layer in self.model.layers:
            h = layer(h)
        return self.embed.as_linear(h)


def _loader(model: nn.Module, mem: float = 3.0):
    def load(_path: Path, *, rotated: bool = False) -> tuple[Any, dict[str, Any]]:
        return model, {"active_mem_gib": mem, "rotated": rotated, "load_sec": 0.0}

    return load


def test_two_pass_end_to_end_and_integrity_checks(tmp_path: Path) -> None:
    ref_dir, out = tmp_path / "ref", tmp_path / "out" / "e1.json"
    b0 = _ToyLM(0)
    original_layers = list(find_decoder_layers(b0))
    bench = run_pass1_reference(
        tmp_path / "b0", ref_dir, model_loader=_loader(b0), tokenizer_loader=lambda _p: _Tok()
    )
    assert find_decoder_layers(b0) == original_layers  # capture hooks removed
    assert (ref_dir / REF_FILE).is_file() and (ref_dir / BENCH_FILE).is_file()
    assert not list(ref_dir.glob(".*tmp*"))  # atomic writes leave no temp files
    assert bench["corpus_sha256"] == CORPUS_SHA256 and bench["hook_layers"] == [10, 20, 30, 39]
    saved = mx.load(str(ref_dir / REF_FILE))
    assert isinstance(saved, dict)
    assert saved["logits.ja_news"].dtype == mx.float16
    assert saved["hidden.L39"].shape == (bench["total_tokens"], 16)
    # Only the n - 1 next-token prediction positions scored by nll_sum are stored.
    tok = _Tok()
    assert bench["total_tokens"] == sum(len(tok.encode(t)) - 1 for _, _, t in EVAL_PASSAGES)
    for pid, _, text in EVAL_PASSAGES:
        n = len(tok.encode(text))
        assert saved[f"logits.{pid}"].shape[0] == n - 1 and bench["tokens"][pid] == n - 1
        assert saved[f"tokens.{pid}"].shape == (n,)  # full ids kept for tokenizer parity

    # B0 vs itself: zero divergence, all representation metrics 1.
    same = run_pass2_compare(
        "B0-self", tmp_path / "b0", ref_dir, out,
        model_loader=_loader(b0), tokenizer_loader=lambda _p: _Tok(),
    )  # fmt: skip
    assert abs(same["overall"]["kl_mean"]) < 1e-6 and same["overall"]["top1_pct"] == 100.0
    assert same["domains"]["ja"]["delta_ppl_pct"] == pytest.approx(0.0, abs=1e-9)
    assert all(m["cka"] == pytest.approx(1.0) for m in same["representation"].values())
    assert same["reference"]["ref_sha256_checked"] and same["rl_gates_passed"] == 4
    assert json.loads(out.read_text())["candidate"] == "B0-self"

    # Perturbed candidate: strictly worse, gates evaluated against injected memory.
    e1 = run_pass2_compare(
        "E1", tmp_path / "e1", ref_dir, out,
        model_loader=_loader(_ToyLM(0, perturb=0.5), mem=24.29),
        tokenizer_loader=lambda _p: _Tok(),
    )  # fmt: skip
    assert e1["overall"]["kl_mean"] > 1e-3 and not e1["rl_gates"]["G-RL-4"]
    assert e1["representation"]["L39"]["cosine"] < e1["representation"]["L10"]["cosine"] + 1e-9

    # Integrity: tampered reference file / corpus hash must abort before loading a model.
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("model must not be loaded after a failed integrity check")

    meta = json.loads((ref_dir / BENCH_FILE).read_text())
    (ref_dir / BENCH_FILE).write_text(json.dumps(meta | {"ref_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="b0_ref.safetensors SHA-256"):
        run_pass2_compare("x", tmp_path, ref_dir, out, model_loader=boom)
    (ref_dir / BENCH_FILE).write_text(json.dumps(meta | {"corpus_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="corpus SHA-256"):
        run_pass2_compare("x", tmp_path, ref_dir, out, model_loader=boom)


class _Mixer(nn.Module):
    """Stateless stand-in for Qwen4 ``hyper_connection_mixer``: 4 streams x 16 -> 16."""

    def __call__(self, h: mx.array) -> mx.array:
        return h.reshape(*h.shape[:-1], 4, 16).mean(axis=-2)


class _HCInner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Layer(64, 0.3) for _ in range(40)]
        self.hyper_connection_mixer = _Mixer()


class _HCToyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        mx.random.seed(0)
        self.embed = nn.Embedding(97, 16)
        self.model = _HCInner()

    @property
    def layers(self) -> list[_Layer]:  # mirrors qwen4_exp.Model's top-level alias
        return self.model.layers

    def __call__(self, toks: mx.array) -> mx.array:
        h = mx.concatenate([self.embed(toks)] * 4, axis=-1)
        for layer in self.model.layers:
            h = layer(h)
        return self.embed.as_linear(self.model.hyper_connection_mixer(h))


def test_final_hook_layer_is_captured_after_hyper_connection_mixer(tmp_path: Path) -> None:
    ref_dir = tmp_path / "ref"
    bench = run_pass1_reference(
        tmp_path / "b0", ref_dir, model_loader=_loader(_HCToyLM()),
        tokenizer_loader=lambda _p: _Tok(),
    )  # fmt: skip
    saved = mx.load(str(ref_dir / REF_FILE))
    assert isinstance(saved, dict)
    assert saved["hidden.L39"].shape == (bench["total_tokens"], 16)  # post-mixer
    for layer in (10, 20, 30):
        assert saved[f"hidden.L{layer}"].shape == (bench["total_tokens"], 64)  # 4 HC streams


def test_legacy_ppl_eval_bench_is_accepted(tmp_path: Path) -> None:
    ref_dir, out = tmp_path / "ref", tmp_path / "e1.json"
    b0 = _ToyLM(0)
    run_pass1_reference(
        tmp_path / "b0", ref_dir, model_loader=_loader(b0), tokenizer_loader=lambda _p: _Tok()
    )
    # Rewrite to the Experiment 003 layout: no tokens.<pid>, no ref_sha256, ppl under ppl_eval.
    saved = mx.load(str(ref_dir / REF_FILE))
    assert isinstance(saved, dict)
    mx.save_safetensors(
        str(ref_dir / REF_FILE), {k: v for k, v in saved.items() if not k.startswith("tokens.")}
    )
    ppl = json.loads((ref_dir / BENCH_FILE).read_text())["ppl"]
    legacy = {
        "ppl_eval": {
            "overall_ppl": ppl["overall"],
            "by_lang": {d: {"ppl": ppl[d]} for d in ("ja", "en", "code")},
        }
    }
    (ref_dir / BENCH_FILE).write_text(json.dumps(legacy))

    bench = verify_reference(ref_dir)
    assert bench["ppl"] == pytest.approx(ppl)
    assert not bench["verification"]["ref_sha256_checked"]
    report = run_pass2_compare(
        "B0-self", tmp_path / "b0", ref_dir, out,
        model_loader=_loader(b0), tokenizer_loader=lambda _p: _Tok(),
    )  # fmt: skip
    assert report["overall"]["b0_ppl"] == pytest.approx(ppl["overall"])
    assert report["domains"]["code"]["delta_ppl_pct"] == pytest.approx(0.0, abs=1e-6)

    (ref_dir / BENCH_FILE).write_text(json.dumps({"ppl_eval": {"overall_ppl": 1.0}}))
    with pytest.raises(KeyError, match="ppl_eval"):
        verify_reference(ref_dir)


# --- CLI ------------------------------------------------------------------------------
def test_cli_parser_eval_subcommands_and_backward_compat() -> None:
    p = build_parser()
    a = p.parse_args(["eval-ref", "models/b0", "models/eval_ref/b0"])
    assert a.command == "eval-ref" and a.model_dir == Path("models/b0") and not a.rotated
    a = p.parse_args(
        ["eval-compare", "E1", "models/e1", "ref", "out.json", "--rotated", "--wired-limit-gib",
         "37.44", "--tokenizer", "tok"]
    )  # fmt: skip
    assert (a.name, a.out_json, a.rotated, a.wired_limit_gib) == (
        "E1", Path("out.json"), True, 37.44,
    )  # fmt: skip
    assert a.tokenizer == Path("tok") and a.baseline_name == "B0"
    for argv in (
        ["inspect", "m"],
        ["quantize", "m", "o"],
        ["quantize-hf", "Qwen/Qwen4-35B-A3B", "o"],
        ["verify", "o"],
    ):
        assert p.parse_args(argv).command == argv[0]
