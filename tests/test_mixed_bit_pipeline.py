"""P0-4 end-to-end: Hessians -> uniform 3-bit GPTQ report -> allocate -> tiered mixed-bit
GPTQ/RTN export -> verify_output -> strict load into TieredBucketSwitchLinear -> MoE MSE."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from conftest import (
    LM,
    DummyQwen4,
    ToyTokenizer,
    calib_lines,
    gather_sort,
    scatter_unsort,
    toy_moe_lm,
)
from test_gptq_pipeline import _calibrate, _rotation
from test_tiered_moe import _Layer

from mlx_qwen4_edge.alloc import ALLOCATION_FILE, PROJS, AllocationPlan, matrix_bytes
from mlx_qwen4_edge.calibration import parse_calib_lines
from mlx_qwen4_edge.cli import build_parser, main
from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, TensorCategory
from mlx_qwen4_edge.inspect_model import plan_model
from mlx_qwen4_edge.quant import pipeline
from mlx_qwen4_edge.quant.gptq_pipeline import REPORT_FILE
from mlx_qwen4_edge.quant.pipeline import convert_model, verify_output
from mlx_qwen4_edge.runtime import (
    RotatedSwitchGLU,
    TieredBucketSwitchLinear,
    load_quantized_weights,
    patch_tiered_moe,
    quantize_like_weights,
    remap_expert_keys,
)
from mlx_qwen4_edge.streaming import GIB

G = 32  # dummy d_mid = 32


def _policy(**kw: Any) -> QuantPolicy:
    return QuantPolicy.p0_1_default(group_size=G, **kw)


class _Lm(nn.Module):
    """``layers.<i>.mlp.switch_mlp.{gate,up,down}_proj`` like qwen4_exp after sanitize."""

    def __init__(self, m: DummyQwen4) -> None:
        super().__init__()
        self.layers = [_Layer(m.experts, m.hidden, m.moe_intermediate) for _ in range(m.layers)]


class _SwiGLU(nn.Module):
    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return nn.silu(gate) * x


def load_switch_model(m: DummyQwen4, out: Path) -> tuple[_Lm, dict[str, int], dict[str, int]]:
    """Loader path on the converted dir: remap -> patch_tiered_moe -> quantize -> strict load."""
    weights = remap_expert_keys(load_quantized_weights(out))
    prefix = f"{LM}."
    moe = {k[len(prefix) :]: v for k, v in weights.items() if ".mlp.switch_mlp." in k}
    model = _Lm(m)
    tiered = patch_tiered_moe(model, moe)
    quant = quantize_like_weights(model, moe)
    model.load_weights(list(moe.items()), strict=True)
    return model, tiered, quant


def moe_rel_err(m: DummyQwen4, model: _Lm, x: mx.array) -> float:
    """Summed relative MoE output error over all layers vs the BF16 toy MoE (same routing)."""
    ref_model = toy_moe_lm(weights=m.tensors, hidden=m.hidden, d_mid=m.moe_intermediate)
    num = den = 0.0
    with mx.stream(mx.cpu):
        for i, layer in enumerate(model.layers):
            ref_block = ref_model.layers[i].mlp
            inds, scores = ref_block.route(x)
            sw = layer.mlp.switch_mlp
            sw.activation = _SwiGLU()
            rsg = RotatedSwitchGLU(sw, gather_sort=gather_sort, scatter_unsort=scatter_unsort)
            y = (rsg(x.astype(mx.bfloat16), inds).astype(mx.float32) * scores[..., None]).sum(-2)
            ref = np.array(ref_block(x), np.float64)
            num += float(np.sum((np.array(y, np.float64) - ref) ** 2))
            den += float(np.sum(ref**2))
    return num / den


def expert_bytes(out: Path) -> int:
    return sum(
        t.nbytes for s in plan_model(out).shards for t in s.tensors if ".mlp.experts." in t.name
    )


def held_out_inputs(m: DummyQwen4) -> mx.array:
    text = parse_calib_lines(calib_lines(9, seed=9))[0].text
    toks = mx.array(ToyTokenizer().encode(text)[:96])[None]
    model = toy_moe_lm(weights=m.tensors, hidden=m.hidden, d_mid=m.moe_intermediate)
    return model.inputs(toks)


def test_e2e_allocate_and_tiered_gptq_beats_uniform_3bit(
    dummy_qwen4: DummyQwen4, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m = dummy_qwen4
    hess = _calibrate(m, tmp_path / "hessians")
    common: dict[str, Any] = {
        "policy": _policy(),
        "rotation": _rotation(m),
        "max_shard_bytes": 64 * 1024,
        "hessian_dir": hess,
    }
    out_u3 = tmp_path / "u3"
    convert_model(m.path, out_u3, **common)

    # allocate at EXACTLY the uniform 3-bit routed-expert bytes
    u3_moe = sum(
        m.layers * m.experts * matrix_bytes(*d, 3, G, "bfloat16")
        for d in ((m.moe_intermediate, m.hidden),) * 2 + ((m.hidden, m.moe_intermediate),)
    )
    alloc_path = tmp_path / "allocation.json"
    rc = main(
        ["allocate", str(hess / "moe_activity.safetensors"), str(out_u3 / REPORT_FILE),
         str(alloc_path), "--moe-budget-gib", f"{u3_moe / GIB:.12f}", "--group-size", str(G),
         "--hidden-size", str(m.hidden), "--moe-intermediate-size", str(m.moe_intermediate)]
    )  # fmt: skip
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    plan = AllocationPlan.load(alloc_path)
    assert plan.moe_allocated_bytes <= u3_moe
    assert summary["loss_delta_vs_uniform3"] < 0
    mixed_projs = [
        (layer, p) for layer, ps in plan.layers.items() for p in PROJS if len(set(ps[p])) > 1
    ]
    assert mixed_projs, "allocation should produce at least one tiered projection"

    out_mix = tmp_path / "mix"
    manifest = convert_model(m.path, out_mix, allocation_path=alloc_path, **common)
    assert verify_output(out_mix) == []
    assert (out_mix / ALLOCATION_FILE).read_bytes() == alloc_path.read_bytes()
    assert expert_bytes(out_mix) <= expert_bytes(out_u3)

    experts = manifest.records_for(TensorCategory.MOE_ROUTED_EXPERTS)
    assert all(r.bucket_bits for r in experts)
    keys = {k for r in experts for k in r.outputs}
    for layer, p in mixed_projs:
        stem = f"{LM}.layers.{layer}.mlp.experts.{p}"
        assert {f"{stem}.bucket_id", f"{stem}.local_idx"} <= keys
        assert f"{stem}.weight" not in keys
        for b in sorted(set(plan.layers[layer][p])):
            assert f"{stem}.bucket_{b}bit.weight" in keys
    report = json.loads((out_mix / REPORT_FILE).read_text())
    tiered_entries = [t for t in report["tensors"] if "allocated_bits" in t]
    assert len(tiered_entries) == len(mixed_projs)

    model_mix, tiered_counts, _ = load_switch_model(m, out_mix)
    assert sum(tiered_counts.values()) == len(mixed_projs)
    assert any(
        isinstance(getattr(layer.mlp.switch_mlp, p), TieredBucketSwitchLinear)
        for layer in model_mix.layers
        for p in PROJS
    )
    model_u3, tiered_u3, quant_u3 = load_switch_model(m, out_u3)
    assert tiered_u3 == {} and quant_u3 == {"3bit/g32": 3 * m.layers}

    x = held_out_inputs(m)
    err_mix, err_u3 = moe_rel_err(m, model_mix, x), moe_rel_err(m, model_u3, x)
    print(f"MoE rel. output error: mixed {err_mix:.5f} vs uniform-3 {err_u3:.5f}")
    assert err_mix < err_u3

    peak = manifest.peak_rss_bytes or 0
    print(f"P0-4 tiered GPTQ E2E peak RSS: {peak / GIB:.3f} GiB")
    assert 0 < peak < 5 * GIB


def _manual_plan(m: DummyQwen4, layers: dict[str, dict[str, list[int]]]) -> AllocationPlan:
    """Hand-written allocation (summary left as a stub; not used by the converter)."""
    raw = {
        "schema": 1,
        "calib_sha256": "manual",
        "group_size": G,
        "scale_dtype": "bfloat16",
        "num_experts": m.experts,
        "dims": {
            "gate_proj": [m.moe_intermediate, m.hidden],
            "up_proj": [m.moe_intermediate, m.hidden],
            "down_proj": [m.hidden, m.moe_intermediate],
        },
        "moe_budget_bytes": 1 << 30,
        "moe_allocated_bytes": 0,
        "bit2_penalty": 1.0,
        "summary": {
            "per_proj": {},
            "total": {"bits_2": 0, "bits_3": 0, "bits_4": 0, "avg_bits": 0.0},
            "expected_loss": 0.0,
            "uniform3_loss": 0.0,
            "loss_delta_vs_uniform3": 0.0,
            "loss_ratio_vs_uniform3": None,
            "uniform3_bytes": 0,
            "top1pct_hot_count": 1,
            "top1pct_hot_min_bits": 2,
        },
        "layers": layers,
    }
    return AllocationPlan.model_validate(raw)


def test_rtn_allocation_uniform_and_tiered_outputs_and_tamper_detection(
    dummy_qwen4: DummyQwen4, tmp_path: Path
) -> None:
    m = dummy_qwen4
    layers = {
        "0": {"gate_proj": [2] * 8, "up_proj": [2, 3, 4, 2, 3, 4, 2, 3], "down_proj": [3] * 8},
        "1": {"gate_proj": [4, 4, 2, 2, 4, 4, 2, 2], "up_proj": [4] * 8, "down_proj": [2, 3] * 4},
    }
    alloc_path = tmp_path / "manual.json"
    alloc_path.write_text(_manual_plan(m, layers).to_json())
    out = tmp_path / "rtn"
    manifest = convert_model(
        m.path, out, policy=_policy(), rotation=_rotation(m), max_shard_bytes=64 * 1024,
        allocation_path=alloc_path,
    )  # fmt: skip
    assert verify_output(out) == []
    assert not (out / REPORT_FILE).exists()  # RTN path
    recs = {r.source_name: r for r in manifest.records}
    gu0 = recs[f"{LM}.layers.0.mlp.experts.gate_up_proj"]
    assert gu0.bucket_bits == [2, 3, 4] and gu0.bits == 3
    s0 = f"{LM}.layers.0.mlp.experts"
    assert f"{s0}.gate_proj.weight" in gu0.outputs  # all-2-bit: plain uniform keys
    assert f"{s0}.up_proj.bucket_3bit.weight" in gu0.outputs
    assert recs[f"{s0}.down_proj"].bucket_bits == [3]

    model, tiered, quant = load_switch_model(m, out)
    assert tiered == {"2+3+4bit/g32": 1, "2+3bit/g32": 1, "2+4bit/g32": 1}
    assert quant == {"2bit/g32": 1, "3bit/g32": 1, "4bit/g32": 1}

    # Tamper: swap two local_idx entries of a bucket -> still U32 [E], but not order-preserving.
    shard_of = {k: f for r in manifest.records for k, f in r.outputs.items()}
    key = f"{s0}.up_proj.local_idx"
    tensors = mx.load(str(out / shard_of[key]))
    assert isinstance(tensors, dict)
    lid = np.array(tensors[key])
    lid[[0, 3]] = lid[[3, 0]]  # experts 0 (2-bit) and 3 (2-bit) swapped
    tensors[key] = mx.array(lid)
    mx.save_safetensors(str(out / shard_of[key]), tensors)
    problems = verify_output(out)
    assert any("local_idx" in p for p in problems), problems


def test_allocation_mismatch_is_rejected(dummy_qwen4: DummyQwen4, tmp_path: Path) -> None:
    m = dummy_qwen4
    layers = {str(i): {p: [3] * 8 for p in PROJS} for i in range(m.layers)}
    plan = _manual_plan(m, layers)
    for bad, match in (
        (plan.model_copy(update={"group_size": 64}), "policy"),
        (plan.model_copy(update={"layers": {"0": layers["0"]}}), "no entry for layer 1"),
    ):
        path = tmp_path / "bad.json"
        path.write_text(bad.to_json())
        with pytest.raises(ValueError, match=match):
            convert_model(
                m.path, tmp_path / "o", policy=_policy(), rotation=_rotation(m),
                allocation_path=path,
            )  # fmt: skip


def test_ple_2bit_g64_option(dummy_qwen4: DummyQwen4, tmp_path: Path) -> None:
    m = dummy_qwen4
    out = tmp_path / "ple2"
    manifest = convert_model(
        m.path, out, policy=_policy(ple_bits=2, ple_group_size=64), rotation=_rotation(m),
        max_shard_bytes=64 * 1024,
    )  # fmt: skip
    assert verify_output(out) == []
    ple = manifest.records_for(TensorCategory.PLE_TABLE)
    assert len(ple) == m.ple_shards
    headers = {t.name: t for s in plan_model(out).shards for t in s.tensors}
    for r in ple:
        assert (r.bits, r.group_size, r.rotation) == (2, 64, "none")
        assert headers[r.source_name].shape == (100, 128 * 2 // 32)
        assert headers[r.source_name.removesuffix(".weight") + ".scales"].shape == (100, 2)
    # Default stays P0-1 (3-bit / --group-size) and only the PLE rule changes.
    base = _policy()
    assert _policy(ple_bits=3, ple_group_size=None) == base
    changed = {c for c in TensorCategory if _policy(ple_bits=2).rule_for(c) != base.rule_for(c)}
    assert changed == {TensorCategory.PLE_TABLE}


def test_fingerprint_and_hf_resume_with_allocation(dummy_qwen4: DummyQwen4, tmp_path: Path) -> None:
    from test_hf_streaming import REPO, FakeHub

    m = dummy_qwen4
    policy, rot = _policy(), _rotation(m)
    legacy = hashlib.sha256(
        f"{policy.model_dump_json()}|{rot.model_dump_json()}|1024".encode()
    ).hexdigest()
    assert pipeline._fingerprint(policy, rot, 1024, None, None) == legacy
    assert pipeline._fingerprint(policy, rot, 1024, None, "ab") != legacy

    layers = {str(i): {p: [2, 3, 4, 3, 2, 3, 4, 3] for p in PROJS} for i in range(m.layers)}
    alloc_path = tmp_path / "a.json"
    alloc_path.write_text(_manual_plan(m, layers).to_json())
    out = tmp_path / "hf"

    def run(path: Path) -> QuantManifest:
        return pipeline.convert_hf_model(
            REPO, out, revision="abc123", policy=policy, rotation=rot, max_shard_bytes=64 * 1024,
            download=FakeHub(m.path), allocation_path=path,
        )  # fmt: skip

    manifest = run(alloc_path)
    assert verify_output(out) == []
    assert any(r.bucket_bits == [2, 3, 4] for r in manifest.records)
    assert (out / ALLOCATION_FILE).exists()
    run(alloc_path)  # resume with the same plan is fine
    layers["0"]["gate_proj"] = [4] * 8
    other = tmp_path / "b.json"
    other.write_text(_manual_plan(m, layers).to_json())
    with pytest.raises(ValueError, match="different repo/revision/policy"):
        run(other)


def test_cli_ple_and_allocation_options() -> None:
    p = build_parser()
    for cmd in (["quantize", "m", "o"], ["quantize-hf", "Qwen/Qwen4-35B-A3B", "o"]):
        a = p.parse_args(cmd)
        assert (a.ple_bits, a.ple_group_size, a.allocation) == (3, None, None)
        a = p.parse_args([*cmd, "--ple-bits", "2", "--ple-group-size", "128", "--allocation", "x"])
        assert (a.ple_bits, a.ple_group_size, a.allocation) == (2, 128, Path("x"))
        with pytest.raises(SystemExit):
            p.parse_args([*cmd, "--ple-bits", "5"])
