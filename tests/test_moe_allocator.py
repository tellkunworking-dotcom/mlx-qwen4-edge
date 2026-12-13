"""P0-4 MCKP mixed-bit solver: budget, exact optimality, monotonicity, penalty, cold, mapping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.numpy import save_file

from mlx_qwen4_edge.alloc import (
    PROJS,
    ActivityStats,
    AllocationPlan,
    bit_scale,
    build_bucket_mapping,
    load_activity,
    load_gptq_errors,
    loss_weights,
    matrix_bytes,
    moe_budget_from_total,
    qwen4_dims,
    solve_allocation,
    table_bytes,
)
from mlx_qwen4_edge.alloc.mckp import GIB, QWEN4_PLE_PARAMS, tiered_index_bytes
from mlx_qwen4_edge.cli import main

TOY_DIMS = {"gate_proj": (32, 64), "up_proj": (32, 64), "down_proj": (64, 32)}
TOY_G = 32


def synthetic(
    n_layers: int = 2, n_exp: int = 16, seed: int = 0, cold: int = 2
) -> tuple[ActivityStats, dict[tuple[int, str], list[float | None]]]:
    rng = np.random.default_rng(seed)
    counts = rng.integers(1, 5000, (n_layers, n_exp)).astype(np.int64)
    counts[:, :cold] = 0  # never-routed experts
    sq = counts * rng.uniform(0.01, 0.3, (n_layers, n_exp))
    act = ActivityStats(list(range(n_layers)), counts, sq, int(counts.sum() // 8), "abc")
    errors: dict[tuple[int, str], list[float | None]] = {
        (layer, p): [float(x) for x in rng.uniform(0.002, 0.05, n_exp)]
        for layer in range(n_layers)
        for p in PROJS
    }
    errors[(0, "down_proj")][0] = None  # GPTQ nan -> None in the report
    return act, errors


def _solve(
    act: ActivityStats,
    errors: dict[tuple[int, str], list[float | None]],
    budget: int,
    *,
    bit2_penalty: float = 1.0,
    min_hot_bits: int | None = None,
    min_bits: int = 2,
) -> AllocationPlan:
    return solve_allocation(
        act,
        errors,
        moe_budget_bytes=budget,
        dims=TOY_DIMS,
        group_size=TOY_G,
        bit2_penalty=bit2_penalty,
        min_hot_bits=min_hot_bits,
        min_bits=min_bits,
    ).plan


def _bits(plan: AllocationPlan) -> np.ndarray:
    return np.array([[plan.layers[k][p] for p in PROJS] for k in sorted(plan.layers, key=int)])


def _step() -> int:
    return matrix_bytes(32, 64, 3, TOY_G, "bfloat16") - matrix_bytes(32, 64, 2, TOY_G, "bfloat16")


def _min_bytes(n_layers: int, n_exp: int) -> int:
    return sum(n_layers * n_exp * matrix_bytes(*TOY_DIMS[p], 2, TOY_G, "bfloat16") for p in PROJS)


# --------------------------------------------------------------------------------------
# Cost model / scaling
# --------------------------------------------------------------------------------------
def test_exact_qwen4_byte_costs_and_scales() -> None:
    dims = qwen4_dims()
    for p in PROJS:
        got = [matrix_bytes(*dims[p], b, 64, "bfloat16") for b in (2, 3, 4)]
        assert got == [327_680, 458_752, 589_824]  # +131,072 B per bit for every projection
    assert matrix_bytes(512, 2048, 3, 64, "float32") == 458_752 + 2 * 512 * 32 * 2
    # PLE: 20.48B params, E2 measured 8.345 / 5.961 / 5.365 GiB (docs/experiments/004).
    for bits, g, gib in ((3, 64, 8.345), (2, 64, 5.961), (2, 128, 5.365)):
        assert abs(table_bytes(QWEN4_PLE_PARAMS, 128, bits, g, "bfloat16") / GIB - gib) < 1e-3
    assert bit_scale(3) == 1.0
    assert bit_scale(4) == pytest.approx(49 / 225)
    assert bit_scale(2) == pytest.approx(49 / 9)
    assert bit_scale(2, 2.0) == pytest.approx(98 / 9)
    with pytest.raises(ValueError):
        bit_scale(5)
    with pytest.raises(ValueError):
        matrix_bytes(32, 48, 3, 32, "bfloat16")  # 48 % 32 != 0


def test_loss_weights_use_activity_times_squared_error_without_resquaring() -> None:
    act, errors = synthetic()
    w = loss_weights(act, errors)
    a = act.gate_weight_sq_sum / act.total_tokens
    e3 = errors[(1, "up_proj")][5]
    assert e3 is not None
    assert w[1, 1, 5] == pytest.approx(a[1, 5] * e3)  # E_3 used linearly (already 2nd order)
    assert w[0, 2, 0] == 0.0  # None error
    assert np.all(w[:, :, :2] == 0.0)  # cold experts
    errors[(0, "gate_proj")] = errors[(0, "gate_proj")][:-1]
    with pytest.raises(ValueError, match="errors"):
        loss_weights(act, errors)


def test_total_budget_subtracts_ple_and_fixed() -> None:
    budget, ple = moe_budget_from_total(int(23.5 * GIB), ple_bits=3, ple_group_size=64)
    assert abs(ple / GIB - 8.345) < 1e-3
    assert abs(budget / GIB - (23.5 - 8.345 - 2.835)) < 1e-3
    budget2, ple2 = moe_budget_from_total(int(23.5 * GIB), ple_bits=2, ple_group_size=64)
    assert budget2 - budget == ple - ple2 > 0
    with pytest.raises(ValueError, match="no room"):
        moe_budget_from_total(int(5 * GIB))


# --------------------------------------------------------------------------------------
# Solver properties
# --------------------------------------------------------------------------------------
def _dp_optimum(w: np.ndarray, units: int, penalty: float) -> float:
    """Independent exact MCKP by DP over upgrade units (uniform per-bit byte step)."""
    s = {b: bit_scale(b, penalty) for b in (2, 3, 4)}
    best = np.full(units + 1, np.inf)
    best[0] = 0.0
    for wi in w.ravel():
        new = np.full_like(best, np.inf)
        for k, b in enumerate((2, 3, 4)):
            cand = np.full_like(best, np.inf)
            cand[k:] = best[: units + 1 - k] + wi * s[b]
            new = np.minimum(new, cand)
        best = new
    return float(best.min())


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    frac=st.floats(0.0, 1.0),
    penalty=st.sampled_from([1.0, 1.5, 3.0]),
)
def test_greedy_is_exact_optimum_and_obeys_budget(seed: int, frac: float, penalty: float) -> None:
    act, errors = synthetic(n_layers=1, n_exp=6, seed=seed, cold=1)
    lo = _min_bytes(1, 6)
    units_max = 2 * 3 * 6
    units = int(round(frac * units_max))
    budget = lo + units * _step() + int(frac * (_step() - 1))  # include non-step slack
    plan = _solve(act, errors, budget, bit2_penalty=penalty)
    assert plan.moe_allocated_bytes <= plan.moe_budget_bytes == budget
    bits = _bits(plan)
    used_units = int((bits - 2).sum())
    n_tiered = int((bits.min(-1) != bits.max(-1)).sum())
    assert plan.moe_allocated_bytes == lo + used_units * _step() + n_tiered * tiered_index_bytes(6)
    # Upgrades spend the budget minus the worst-case tiered index reserve (3 projections).
    units_avail = max(0, (budget - 3 * tiered_index_bytes(6) - lo) // _step())
    w = loss_weights(act, errors)
    want = _dp_optimum(w, units_avail, penalty)
    assert plan.summary.expected_loss == pytest.approx(want, rel=1e-9, abs=1e-15)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10_000), frac=st.floats(0.0, 1.2))
def test_budget_and_monotonicity_property(seed: int, frac: float) -> None:
    act, errors = synthetic(n_layers=2, n_exp=12, seed=seed)
    lo = _min_bytes(2, 12)
    budget = lo + int(frac * 2 * 3 * 2 * 12 * _step())
    plan = _solve(act, errors, budget)
    assert plan.moe_allocated_bytes <= budget
    bits = _bits(plan)
    w = loss_weights(act, errors)
    # Higher importance (activity x error) never gets fewer bits within a projection.
    for p in range(3):
        wf, bf = w[:, p].ravel(), bits[:, p].ravel()
        order = np.lexsort((bf, wf))  # by weight, ties by bits -> bits must be non-decreasing
        assert np.all(np.diff(bf[order]) >= 0)
    if frac >= 1.1:  # generous (> index reserve): useful items 4-bit, zero-weight stay 2-bit
        assert np.all(bits[w > 0] == 4) and np.all(bits[w == 0] == 2)


def test_generous_budget_monotone_in_activity_and_error() -> None:
    act, errors = synthetic(n_layers=1, n_exp=32, seed=3)
    budget = _min_bytes(1, 32) + 40 * _step()
    bits = _bits(_solve(act, errors, budget))
    w = loss_weights(act, errors)
    for p in range(3):
        for i in range(32):
            for j in range(32):
                if w[0, p, i] > w[0, p, j]:
                    assert bits[0, p, i] >= bits[0, p, j]


def test_bit2_penalty_shifts_away_from_2bit() -> None:
    act, errors = synthetic(n_layers=2, n_exp=32, seed=7)
    budget = _min_bytes(2, 32) + 150 * _step()
    lo = _bits(_solve(act, errors, budget, bit2_penalty=1.0))
    hi = _bits(_solve(act, errors, budget, bit2_penalty=4.0))
    assert (hi == 2).sum() < (lo == 2).sum()
    assert (hi == 4).sum() < (lo == 4).sum()
    with pytest.raises(ValueError, match="non-convex"):
        _solve(act, errors, budget, bit2_penalty=0.2)
    with pytest.raises(ValueError, match="> 0"):
        _solve(act, errors, budget, bit2_penalty=0.0)


def test_cold_experts_get_2bit_and_infeasible_budget_rejected() -> None:
    act, errors = synthetic(n_layers=2, n_exp=16, seed=1, cold=3)
    lo = _min_bytes(2, 16)
    bits = _bits(_solve(act, errors, lo + 60 * _step()))
    assert np.all(bits[:, :, :3] == 2)
    assert bits.max() == 4
    plan = _solve(act, errors, lo)  # exactly the all-2-bit floor
    assert np.all(_bits(plan) == 2) and plan.moe_allocated_bytes == lo
    with pytest.raises(ValueError, match="infeasible"):
        _solve(act, errors, lo - 1)


def test_min_hot_bits_floor_and_summary() -> None:
    act, errors = synthetic(n_layers=2, n_exp=64, seed=5)
    lo = _min_bytes(2, 64)
    plan = _solve(act, errors, lo + 2 * _step())
    hot = int(np.argmax(act.activity()))
    assert plan.summary.top1pct_hot_count == 2  # ceil(1% of 128)
    floored = _solve(act, errors, lo + 40 * _step(), min_hot_bits=4)
    hl, he = divmod(hot, 64)
    assert all(floored.layers[str(hl)][p][he] == 4 for p in PROJS)
    assert floored.summary.top1pct_hot_min_bits == 4
    with pytest.raises(ValueError, match="infeasible"):
        _solve(act, errors, lo + 2 * _step(), min_hot_bits=4)
    s = plan.summary
    total = s.total.bits_2 + s.total.bits_3 + s.total.bits_4
    assert total == 2 * 3 * 64
    assert s.loss_delta_vs_uniform3 == pytest.approx(s.expected_loss - s.uniform3_loss)


def test_min_bits_3_excludes_2bit_and_obeys_budget() -> None:
    act, errors = synthetic(n_layers=2, n_exp=16, seed=3)
    floor3 = sum(2 * 16 * matrix_bytes(*TOY_DIMS[p], 3, TOY_G, "bfloat16") for p in PROJS)
    budget = floor3 + 30 * _step()
    plan = _solve(act, errors, budget, min_bits=3)
    bits = _bits(plan)
    assert plan.candidates == [3, 4] and plan.summary.total.bits_2 == 0
    assert bits.min() == 3 and bits.max() == 4
    assert plan.moe_allocated_bytes <= budget
    assert AllocationPlan.model_validate_json(plan.to_json()).candidates == [3, 4]
    with pytest.raises(ValueError, match="infeasible"):
        _solve(act, errors, floor3 - 1, min_bits=3)
    with pytest.raises(ValueError, match="min_bits must be"):
        _solve(act, errors, budget, min_bits=4)
    with pytest.raises(ValueError, match="min_hot_bits=2"):
        _solve(act, errors, budget, min_bits=3, min_hot_bits=2)


def test_qwen4_scale_solve_is_fast() -> None:
    """Real Qwen4 granularity: 40 x 3 x 256 = 30,720 variables in well under a second."""
    rng = np.random.default_rng(0)
    counts = rng.zipf(1.6, (40, 256)).astype(np.int64) * 10
    counts[rng.random((40, 256)) < 0.02] = 0
    act = ActivityStats(list(range(40)), counts, counts * 0.05, int(counts.sum() // 8), "x")
    errors = {
        (layer, p): [float(x) for x in rng.uniform(0.005, 0.03, 256)]
        for layer in range(40)
        for p in PROJS
    }
    budget, _ = moe_budget_from_total(int(23.5 * GIB))
    res = solve_allocation(act, errors, moe_budget_bytes=budget)
    assert res.solve_sec < 1.0, res.solve_sec
    s = res.plan.summary
    assert s.total.bits_2 + s.total.bits_3 + s.total.bits_4 == 30_720
    assert res.plan.moe_allocated_bytes <= budget
    # uniform step: filled up to one step + the (partly unused) 120 x 2 KiB tiered index reserve
    assert budget - res.plan.moe_allocated_bytes < 131_072 + 120 * tiered_index_bytes(256)
    assert s.loss_delta_vs_uniform3 < 0  # 12.32 GiB < 13.125 GiB uniform-3 yet lower loss


# --------------------------------------------------------------------------------------
# Bucket mapping
# --------------------------------------------------------------------------------------
@settings(max_examples=60, deadline=None)
@given(st.lists(st.sampled_from([2, 3, 4]), min_size=1, max_size=300))
def test_bucket_mapping_is_a_bijection(bits: list[int]) -> None:
    m = build_bucket_mapping(bits)
    assert m.active_bits == tuple(sorted(set(bits)))
    pairs = set(zip(m.bucket_id, m.local_idx, strict=True))
    assert len(pairs) == len(bits)  # injective
    for slot, b in enumerate(m.active_bits):
        members = [e for e in range(len(bits)) if m.bucket_id[e] == slot]
        assert members == m.expert_indices_by_bit[b]  # ascending expert order
        assert [m.local_idx[e] for e in members] == list(range(len(members)))  # onto 0..E_b-1
        assert all(bits[e] == b for e in members)
    assert sorted(e for v in m.expert_indices_by_bit.values() for e in v) == list(range(len(bits)))


def test_bucket_mapping_example() -> None:
    m = build_bucket_mapping([4, 2, 2, 3, 4, 2])
    assert m.active_bits == (2, 3, 4)
    assert m.bucket_id == [2, 0, 0, 1, 2, 0]
    assert m.local_idx == [0, 0, 1, 0, 1, 2]
    with pytest.raises(ValueError):
        build_bucket_mapping([])


# --------------------------------------------------------------------------------------
# File I/O + CLI
# --------------------------------------------------------------------------------------
def write_inputs(
    tmp: Path, act: ActivityStats, errors: dict[tuple[int, str], list[float | None]]
) -> tuple[Path, Path]:
    act_path, rep_path = tmp / "moe_activity.safetensors", tmp / "gptq_report.json"
    save_file(
        {
            "routing_counts": act.routing_counts,
            "gate_weight_sq_sum": act.gate_weight_sq_sum,
            "gate_weight_sum": act.gate_weight_sq_sum * 2.0,
            "layer_indices": np.array(act.layer_indices, dtype=np.int64),
            "total_tokens": np.asarray(act.total_tokens, dtype=np.int64),
        },
        str(act_path),
        metadata={"format": "moe-v1", "calib_sha256": act.calib_sha256},
    )
    tensors = [
        {"layer": layer, "proj": p, "tensor": f"l{layer}.{p}", "per_expert": {"final_err": e}}
        for (layer, p), e in errors.items()
    ]
    rep_path.write_text(json.dumps({"schema": 1, "tensors": tensors}))
    return act_path, rep_path


def test_load_inputs_roundtrip_and_mixed_report_rejected(tmp_path: Path) -> None:
    act, errors = synthetic()
    a_path, r_path = write_inputs(tmp_path, act, errors)
    loaded = load_activity(a_path)
    assert loaded.total_tokens == act.total_tokens and loaded.calib_sha256 == "abc"
    np.testing.assert_array_equal(loaded.routing_counts, act.routing_counts)
    assert load_gptq_errors(r_path) == errors
    rep = json.loads(r_path.read_text())
    rep["tensors"][0]["allocated_bits"] = [2] * 16
    r_path.write_text(json.dumps(rep))
    with pytest.raises(ValueError, match="mixed-bit"):
        load_gptq_errors(r_path)


def test_cli_allocate_moe_and_total_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    act, errors = synthetic(n_layers=2, n_exp=16)
    a_path, r_path = write_inputs(tmp_path, act, errors)
    out = tmp_path / "alloc" / "allocation.json"
    budget_gib = (_min_bytes(2, 16) + 30 * _step()) / GIB
    toy = ["--hidden-size", "64", "--moe-intermediate-size", "32", "--group-size", "32"]
    args = [str(a_path), str(r_path), str(out), "--moe-budget-gib", f"{budget_gib:.9f}"]
    assert main(["allocate", *args, *toy]) == 0
    report = json.loads(capsys.readouterr().out)
    plan = AllocationPlan.load(out)
    assert json.loads(out.read_text())["schema"] == 1
    assert plan.num_experts == 16 and plan.group_size == 32 and plan.calib_sha256 == "abc"
    assert report["variables"] == 96 and "top1pct_hot_min_bits" in report
    assert report["per_proj"]["gate_proj"]["bits_2"] == plan.summary.per_proj["gate_proj"].bits_2
    assert plan.moe_allocated_bytes <= plan.moe_budget_bytes

    # --total-budget-gib on the toy: shrink the fixed/PLE parts via --fixed-gib (negative
    # offset of the real Qwen4 PLE) so the remaining MoE budget equals the one above.
    ple = table_bytes(QWEN4_PLE_PARAMS, 128, 2, 64, "bfloat16")
    total = [str(a_path), str(r_path), str(out), "--total-budget-gib", f"{(ple / GIB) + 1:.9f}"]
    fixed = ["--fixed-gib", f"{1 - budget_gib:.9f}", "--ple-bits", "2"]
    assert main(["allocate", *total, *fixed, *toy]) == 0
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["ple_gib"] == pytest.approx(ple / GIB, abs=1e-4)
    assert abs(AllocationPlan.load(out).moe_budget_bytes - budget_gib * GIB) <= 2
    with pytest.raises(SystemExit):  # budgets are mutually exclusive
        main(["allocate", *args, "--total-budget-gib", "23.5"])
