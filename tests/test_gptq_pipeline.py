"""P0-2 streaming GPTQ integration: Hessian-driven conversion, report, resume, RSS, CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from conftest import LM, DummyQwen4, ToyTokenizer, calib_lines, toy_moe_lm
from safetensors import safe_open

from mlx_qwen4_edge.calibration import (
    build_calib_corpus,
    collect_calibration_stats,
    parse_calib_lines,
)
from mlx_qwen4_edge.calibration.hessian_io import H_IN, H_MID, N_IN, N_MID
from mlx_qwen4_edge.cli import build_parser
from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, RotationConfig
from mlx_qwen4_edge.quant import gptq as gptq_mod
from mlx_qwen4_edge.quant import gptq_pipeline, pipeline
from mlx_qwen4_edge.quant.gptq import GPTQConfig
from mlx_qwen4_edge.quant.gptq_pipeline import REPORT_FILE
from mlx_qwen4_edge.quant.pipeline import convert_model, verify_output
from mlx_qwen4_edge.runtime import RotatedMoEBlock, load_quantized_weights
from mlx_qwen4_edge.streaming import GIB, MemoryGuardError, RSSGuard


def _calibrate(m: DummyQwen4, out: Path) -> Path:
    """Toy MoE built from the dummy checkpoint's own router / experts -> real Hessians."""
    model = toy_moe_lm(weights=m.tensors, hidden=m.hidden, d_mid=m.moe_intermediate, seed=0)
    corpus = build_calib_corpus(
        parse_calib_lines(calib_lines(90)), ToyTokenizer(), seq_len=128, target_tokens=4096
    )
    collect_calibration_stats(model, corpus, out, layers_per_pass=1)
    return out


def _rotation(m: DummyQwen4) -> RotationConfig:
    return RotationConfig(hidden_size=m.hidden, moe_intermediate_size=m.moe_intermediate)


def _moe_rel_err(m: DummyQwen4, out: Path, x: mx.array, layer: int = 0) -> float:
    """Relative output error of a quantized layer's RotatedMoEBlock vs the BF16 toy MoE."""
    manifest = QuantManifest.model_validate_json((out / "manifest.json").read_text())
    with mx.stream(mx.cpu):
        weights = load_quantized_weights(out)
        block = RotatedMoEBlock.from_quantized(
            weights, manifest, f"{LM}.layers.{layer}", top_k=m.top_k
        )
        y = np.array(block(x), np.float64)
        ref_model = toy_moe_lm(weights=m.tensors, hidden=m.hidden, d_mid=m.moe_intermediate)
        ref = np.array(ref_model.layers[layer].mlp(x), np.float64)
    return float(np.sum((y - ref) ** 2) / np.sum(ref**2))


def test_e2e_dummy_qwen4_hessian_gptq_conversion(
    dummy_qwen4: DummyQwen4, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = dummy_qwen4
    hess = _calibrate(m, tmp_path / "hessians")
    policy = QuantPolicy.p0_1_default(group_size=32)  # d_mid = 32 in the dummy

    loads: list[tuple[str, tuple[str, ...]]] = []
    real_load = gptq_pipeline.load_layer_arrays

    def spy_load(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
        loads.append((path.name, keys))
        return real_load(path, keys)

    factorizations: list[int] = []
    real_factorize = gptq_mod.factorize_hessian

    def spy_factorize(h0: np.ndarray, *a, **k):  # noqa: ANN002, ANN003, ANN202
        factorizations.append(int(h0.shape[0]))
        return real_factorize(h0, *a, **k)

    monkeypatch.setattr(gptq_pipeline, "load_layer_arrays", spy_load)
    monkeypatch.setattr(gptq_mod, "factorize_hessian", spy_factorize)

    guard = RSSGuard()
    out_gptq = tmp_path / "gptq"
    manifest = convert_model(
        m.path, out_gptq, policy=policy, rotation=_rotation(m), guard=guard,
        max_shard_bytes=64 * 1024, hessian_dir=hess, gptq_config=GPTQConfig(),
    )  # fmt: skip
    assert verify_output(out_gptq) == []

    # Only the tensor's own layer file and only the keys it needs; ONE input-side factor per
    # layer (+1 if the actorder retry fires) shared by all 8 experts of gate_proj AND up_proj.
    assert sorted(loads) == sorted(
        [(f"layer_{i:02d}.safetensors", (H_IN, N_IN)) for i in range(m.layers)]
        + [(f"layer_{i:02d}.safetensors", (H_MID, N_MID)) for i in range(m.layers)]
    )
    assert factorizations.count(m.hidden) <= 2 * m.layers
    assert factorizations.count(m.moe_intermediate) >= m.experts * m.layers

    report = json.loads((out_gptq / REPORT_FILE).read_text())
    assert set(report["layers"]) == {"0", "1"} and len(report["tensors"]) == 3 * m.layers
    totals = report["totals"]
    assert totals["experts_quantized"] == 3 * m.layers * m.experts
    assert totals["gptq_err_mean"] < totals["rtn_err_mean"]
    assert totals["error_reduction_pct"] > 20, totals
    # Cold fallbacks are exactly the down_proj experts with N_e < 256 in the calibration
    # (gate/up share N_in = all tokens and are never cold).
    with safe_open(str(hess / "moe_activity.safetensors"), framework="numpy") as f:
        cold = int((f.get_tensor("routing_counts") < 256).sum())
    assert totals["fallback_rtn_cold"] == cold < m.experts * m.layers // 2
    assert totals["fallback_rtn_cholesky"] == 0
    for entry in report["tensors"]:
        assert entry["rotation"] in ("wht_in", "wht_mid")
        pe = entry["per_expert"]
        assert len(pe["final_err"]) == m.experts
        assert all(f <= r + 1e-12 for f, r in zip(pe["final_err"], pe["rtn_err"], strict=True))

    # RTN baseline (no Hessians): identical non-expert outputs, worse MoE output error.
    out_rtn = tmp_path / "rtn"
    convert_model(m.path, out_rtn, policy=policy, rotation=_rotation(m), max_shard_bytes=64 * 1024)
    assert not (out_rtn / REPORT_FILE).exists()
    w_g, w_r = load_quantized_weights(out_gptq), load_quantized_weights(out_rtn)
    assert set(w_g) == set(w_r)
    for k in w_g:
        if ".mlp.experts." not in k:
            assert mx.array_equal(w_g[k], w_r[k]).item(), k
    held_out = parse_calib_lines(calib_lines(9, seed=9))[0].text  # same distribution, new text
    toks = mx.array(ToyTokenizer().encode(held_out)[:96])[None]
    calib_model = toy_moe_lm(weights=m.tensors, hidden=m.hidden, d_mid=m.moe_intermediate)
    x = calib_model.inputs(toks)  # layer-0 MoE inputs
    err_gptq, err_rtn = _moe_rel_err(m, out_gptq, x), _moe_rel_err(m, out_rtn, x)
    print(f"layer-0 MoE rel. output error: GPTQ {err_gptq:.4f} vs RTN {err_rtn:.4f}")
    assert err_gptq < err_rtn

    peak = manifest.peak_rss_bytes or 0
    print(f"GPTQ E2E peak RSS: {peak / GIB:.3f} GiB")
    assert 0 < peak < 14 * GIB and peak == guard.peak_bytes


def test_gptq_conversion_is_rss_guarded(dummy_qwen4: DummyQwen4, tmp_path: Path) -> None:
    """The GPTQ path still runs under the per-tensor RSS guard (13.5 GiB hard stop)."""
    m = dummy_qwen4
    hess = _calibrate(m, tmp_path / "hessians")
    readings = iter([1 * GIB] * 6 + [int(13.6 * GIB)] * 1000)
    guard = RSSGuard(rss_reader=lambda: next(readings), hwm_reader=lambda: None)
    with pytest.raises(MemoryGuardError, match="Gate 2"):
        convert_model(
            m.path, tmp_path / "out", policy=QuantPolicy.p0_1_default(group_size=32),
            rotation=_rotation(m), guard=guard, hessian_dir=hess,
        )  # fmt: skip
    assert guard.peak_bytes >= int(13.6 * GIB)


def test_missing_hessian_layer_is_an_error(dummy_qwen4: DummyQwen4, tmp_path: Path) -> None:
    m = dummy_qwen4
    hess = _calibrate(m, tmp_path / "hessians")
    (hess / "layer_01.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="layer_01"):  # never silently RTN
        convert_model(
            m.path, tmp_path / "out", policy=QuantPolicy.p0_1_default(group_size=32),
            rotation=_rotation(m), hessian_dir=hess,
        )  # fmt: skip


def test_without_hessians_output_and_fingerprint_are_p0_1_identical(
    dummy_qwen4: DummyQwen4, tmp_path: Path
) -> None:
    m = dummy_qwen4
    policy = QuantPolicy.p0_1_default(group_size=32)
    a, b = tmp_path / "a", tmp_path / "b"
    convert_model(m.path, a, policy=policy, rotation=_rotation(m), max_shard_bytes=64 * 1024)
    convert_model(  # gptq_config alone is ignored (warned), never silently half-enabled
        m.path, b, policy=policy, rotation=_rotation(m), max_shard_bytes=64 * 1024,
        gptq_config=GPTQConfig(actorder=True),
    )  # fmt: skip
    for f in sorted(p.name for p in a.glob("*.safetensors")):
        assert (a / f).read_bytes() == (b / f).read_bytes()
    assert not (b / REPORT_FILE).exists()

    blob = f"{policy.model_dump_json()}|{_rotation(m).model_dump_json()}|{1024}"
    legacy = hashlib.sha256(blob.encode()).hexdigest()
    assert pipeline._fingerprint(policy, _rotation(m), 1024) == legacy
    assert pipeline._fingerprint(policy, _rotation(m), 1024, None) == legacy


def test_hf_streaming_with_hessians_reports_and_resumes(
    dummy_qwen4: DummyQwen4, tmp_path: Path
) -> None:
    from test_hf_streaming import REPO, FakeHub

    m = dummy_qwen4
    hess = _calibrate(m, tmp_path / "hessians")
    policy = QuantPolicy.p0_1_default(group_size=32)
    out = tmp_path / "hf"

    def run(hub: FakeHub, cfg: GPTQConfig) -> None:
        pipeline.convert_hf_model(
            REPO, out, revision="abc123", policy=policy, rotation=_rotation(m),
            max_shard_bytes=64 * 1024, download=hub, hessian_dir=hess, gptq_config=cfg,
        )  # fmt: skip

    run(FakeHub(m.path), GPTQConfig())
    assert verify_output(out) == []
    first = json.loads((out / REPORT_FILE).read_text())
    assert len(first["tensors"]) == 3 * m.layers

    hub2 = FakeHub(m.path)
    run(hub2, GPTQConfig())  # everything completed: resume skips all shards...
    assert not [c for c in hub2.calls if c.startswith("model-")]
    again = json.loads((out / REPORT_FILE).read_text())  # ...yet the report is complete
    assert again["totals"] == first["totals"]

    with pytest.raises(ValueError, match="different repo/revision/policy"):
        run(FakeHub(m.path), GPTQConfig(damp_base=0.1))  # GPTQ config is fingerprinted


def test_cli_calibrate_and_gptq_options() -> None:
    p = build_parser()
    a = p.parse_args(["calibrate", "models/b0", "stats", "--calib-file", "c.jsonl"])
    assert (a.target_tokens, a.seq_len, a.layers_per_pass, a.min_tokens) == (65536, 512, 10, 256)
    assert a.resume and a.calib_file == Path("c.jsonl") and a.tokenizer is None
    a = p.parse_args(
        ["calibrate", "m", "o", "--calib-file", "c", "--no-resume", "--target-tokens", "131072",
         "--layers-per-pass", "5", "--wired-limit-gib", "36"]
    )  # fmt: skip
    assert not a.resume and a.target_tokens == 131072 and a.layers_per_pass == 5
    for cmd in (["quantize", "m", "o"], ["quantize-hf", "Qwen/Qwen4-35B-A3B", "o"]):
        a = p.parse_args(cmd)
        assert a.hessian_dir is None and not a.gptq_actorder
        a = p.parse_args(
            [*cmd, "--hessian-dir", "h", "--gptq-damp", "0.02", "--gptq-min-tokens", "128",
             "--gptq-error-threshold", "0.05", "--gptq-actorder"]
        )  # fmt: skip
        assert a.hessian_dir == Path("h") and a.gptq_damp == 0.02 and a.gptq_actorder
        assert a.gptq_min_tokens == 128 and a.gptq_error_threshold == 0.05
