"""Per-projection MCKP auto mixed-bit allocation (math-foundations §4, Plan 001 P0-4).

Variables: one bit width ``b in {2, 3, 4}`` per ``(layer, proj, expert)`` (Qwen4: 40 x 3 x
256 = 30,720). Inputs are the P0-2 artifacts:

* ``moe_activity.safetensors`` -> activity ``a_{l,e} = p_{l,e} * E[g^2_{l,e}]
  = gate_weight_sq_sum[l, e] / total_tokens`` (0 for never-routed experts; §4-1).
* ``gptq_report.json`` -> ``E_3 = final_err[l, p, e]``: the uniform 3-bit GPTQ relative error
  ``tr(dW H_0 dW^T) / tr(W H_0 W^T)`` (``quant.gptq.relative_error``). It is ALREADY a
  squared (2nd-order / MSE) ratio, so it scales with the affine step variance directly:
  ``E(b) ~ E_3 * ((2^3 - 1) / (2^b - 1))^2`` -- it is never squared again here.

Loss ``L_{l,p,e}(b) = a_{l,e} * E_3 * scale(b)`` with ``scale(4) = (7/15)^2``,
``scale(3) = 1``, ``scale(2) = bit2_penalty * (7/3)^2``.

Solver (§4-2): start every variable at 2-bit, then greedily apply upgrades ``2->3`` /
``3->4`` in descending ``dLoss / dBytes`` (max-heap) while they fit the budget. Per item the
marginal gains are decreasing (``(scale(2) - 1) / c_23 >= (1 - scale(4)) / c_34``, checked),
so a ``3->4`` step is never popped before its ``2->3`` step. When every upgrade step costs
the same number of bytes (Qwen4: +131,072 B per bit for gate/up/down alike) this greedy is
the EXACT optimum of the multiple-choice knapsack (it takes the k largest marginal gains
among a set closed under prerequisites); with heterogeneous costs it is the classic greedy.
Upgrades spend ``budget - L * 3 * 8E`` (worst-case ``bucket_id`` / ``local_idx`` bytes of
tiered projections), so the exported routed-expert bytes never exceed the budget; the
optimum is exact w.r.t. that reserved budget.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors import safe_open

PROJS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
CANDIDATE_BITS: tuple[int, ...] = (2, 3, 4)
BASE_BITS = 3  # E_3 comes from the uniform 3-bit GPTQ report
ALLOCATION_FILE = "allocation.json"
SCALE_BYTES: dict[str, int] = {"bfloat16": 2, "float16": 2, "float32": 4}
GIB = 1024**3
HOT_FRACTION = 0.01  # summary: min bits among the top-1% hottest (layer, expert) pairs

# Qwen4-35B-A3B fixed parts for --total-budget-gib (docs/experiments/004, E2 loaded bytes):
# 128 PLE shards x [1250028, 128] = 20.48B params (8.345 GiB at 3b/g64), and everything that
# is not a routed expert or PLE table: 24.305 GiB total - 8.345 (PLE) - 3 x 4.375 (routed
# experts at 3b/g64) = 2.835 GiB (2.819 "other" + 0.016 non-routed bytes under moe_down_proj).
QWEN4_PLE_PARAMS = 128 * 1_250_028 * 128
QWEN4_FIXED_GIB = 2.835

_Step = tuple[float, int, int, int]  # heap entry: (-gain/byte, layer, proj, expert)
ScaleDTypeName = Literal["bfloat16", "float16", "float32"]


# --------------------------------------------------------------------------------------
# Byte cost + loss scaling
# --------------------------------------------------------------------------------------
def matrix_bytes(d_out: int, d_in: int, bits: int, group_size: int, scale_dtype: str) -> int:
    """Exact MLX affine bytes of ONE ``[d_out, d_in]`` matrix: packed uint32 + scales + biases."""
    if (d_in * bits) % 32 or d_in % group_size:
        raise ValueError(f"d_in={d_in} incompatible with bits={bits} / group_size={group_size}")
    packed = d_out * (d_in * bits // 32) * 4
    return packed + 2 * d_out * (d_in // group_size) * SCALE_BYTES[scale_dtype]


def table_bytes(params: int, d_in: int, bits: int, group_size: int, scale_dtype: str) -> int:
    """Bytes of an affine-quantized table with ``params`` elements and row length ``d_in``."""
    if params % d_in:
        raise ValueError(f"params={params} not a multiple of d_in={d_in}")
    return matrix_bytes(params // d_in, d_in, bits, group_size, scale_dtype)


def tiered_index_bytes(num_experts: int) -> int:
    """``bucket_id`` + ``local_idx`` (uint32 ``[E]`` each) of ONE tiered projection."""
    return 2 * 4 * num_experts


def _index_bytes(bits: np.ndarray) -> int:
    """Index bytes for every ``(layer, proj)`` row of ``bits [L, P, E]`` with >= 2 widths."""
    mixed = bits.min(axis=-1) != bits.max(axis=-1)
    return int(mixed.sum()) * tiered_index_bytes(int(bits.shape[-1]))


def bit_scale(bits: int, bit2_penalty: float = 1.0) -> float:
    """Relative 2nd-order error vs 3-bit: ``((2^3 - 1) / (2^b - 1))^2`` (x penalty at 2-bit)."""
    if bits not in CANDIDATE_BITS:
        raise ValueError(f"bits must be one of {CANDIDATE_BITS}, got {bits}")
    s = ((2**BASE_BITS - 1) / (2**bits - 1)) ** 2
    return s * bit2_penalty if bits == 2 else s


def qwen4_dims(
    hidden_size: int = 2048, moe_intermediate_size: int = 512
) -> dict[str, tuple[int, int]]:
    """``proj -> (d_out, d_in)`` of the routed experts."""
    return {
        "gate_proj": (moe_intermediate_size, hidden_size),
        "up_proj": (moe_intermediate_size, hidden_size),
        "down_proj": (hidden_size, moe_intermediate_size),
    }


# --------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ActivityStats:
    layer_indices: list[int]
    routing_counts: np.ndarray  # int64 [L, E]
    gate_weight_sq_sum: np.ndarray  # float64 [L, E]
    total_tokens: int
    calib_sha256: str

    def activity(self) -> np.ndarray:
        """``a_{l,e} = p * E[g^2] = gate_weight_sq_sum / total_tokens`` (0 if never routed)."""
        a = self.gate_weight_sq_sum / max(self.total_tokens, 1)
        return np.where(self.routing_counts > 0, a, 0.0)


def load_activity(path: Path) -> ActivityStats:
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "moe-v1":
            raise ValueError(f"{path}: expected format 'moe-v1', got {meta.get('format')!r}")
        counts = np.asarray(f.get_tensor("routing_counts"), dtype=np.int64)
        sq = np.asarray(f.get_tensor("gate_weight_sq_sum"), dtype=np.float64)
        layers = [int(x) for x in f.get_tensor("layer_indices")]
        total = int(f.get_tensor("total_tokens"))
    if counts.shape != sq.shape or counts.ndim != 2 or counts.shape[0] != len(layers):
        raise ValueError(f"{path}: inconsistent shapes {counts.shape} / {sq.shape} / {len(layers)}")
    return ActivityStats(layers, counts, sq, total, str(meta.get("calib_sha256", "unknown")))


def load_gptq_errors(path: Path) -> dict[tuple[int, str], list[float | None]]:
    """``(layer, proj) -> per-expert 3-bit final_err`` from a UNIFORM P0-2 ``gptq_report.json``."""
    report: dict[str, Any] = json.loads(path.read_text())
    out: dict[tuple[int, str], list[float | None]] = {}
    for t in report["tensors"]:
        if "allocated_bits" in t:
            raise ValueError(
                f"{path}: {t['tensor']} comes from a mixed-bit run; E_3 needs uniform 3-bit"
            )
        key = (int(t["layer"]), str(t["proj"]))
        if key in out:
            raise ValueError(f"{path}: duplicate entry for layer {key[0]} {key[1]}")
        out[key] = list(t["per_expert"]["final_err"])
    return out


# --------------------------------------------------------------------------------------
# Plan schema
# --------------------------------------------------------------------------------------
class ProjSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bits_2: int
    bits_3: int
    bits_4: int
    avg_bits: float


class AllocationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    per_proj: dict[str, ProjSummary]
    total: ProjSummary
    expected_loss: float
    uniform3_loss: float
    loss_delta_vs_uniform3: float  # expected_loss - uniform3_loss (negative = better)
    loss_ratio_vs_uniform3: float | None
    uniform3_bytes: int
    top1pct_hot_count: int
    top1pct_hot_min_bits: int


class AllocationPlan(BaseModel):
    """``allocation.json``: per ``(layer, proj)`` list of ``num_experts`` bit widths."""

    model_config = ConfigDict(extra="forbid")

    schema_: Literal[1] = Field(default=1, alias="schema")
    calib_sha256: str
    group_size: int
    scale_dtype: ScaleDTypeName
    num_experts: int
    dims: dict[str, tuple[int, int]]  # proj -> (d_out, d_in)
    moe_budget_bytes: int
    moe_allocated_bytes: int
    bit2_penalty: float
    min_hot_bits: int | None = None
    candidates: list[int] = Field(default_factory=lambda: list(CANDIDATE_BITS))
    summary: AllocationSummary
    layers: dict[str, dict[str, list[int]]]

    @model_validator(mode="after")
    def _check(self) -> AllocationPlan:
        if set(self.dims) != set(PROJS):
            raise ValueError(f"dims must cover {PROJS}")
        for layer, projs in self.layers.items():
            if set(projs) != set(PROJS):
                raise ValueError(f"layer {layer}: projections {sorted(projs)} != {sorted(PROJS)}")
            for proj, bits in projs.items():
                if len(bits) != self.num_experts or any(b not in self.candidates for b in bits):
                    raise ValueError(f"layer {layer} {proj}: invalid bit list")
        if self.moe_allocated_bytes > self.moe_budget_bytes:
            raise ValueError("moe_allocated_bytes exceeds moe_budget_bytes")
        return self

    def bits_for(self, layer: int, proj: str) -> list[int] | None:
        entry = self.layers.get(str(layer))
        return None if entry is None else entry[proj]

    def to_json(self) -> str:
        return self.model_dump_json(indent=1, by_alias=True) + "\n"

    @classmethod
    def load(cls, path: Path) -> AllocationPlan:
        return cls.model_validate_json(path.read_text())


# --------------------------------------------------------------------------------------
# Tiered bucket mapping (ADR-002 §3)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BucketMapping:
    active_bits: tuple[int, ...]  # ascending, non-empty buckets only
    bucket_id: list[int]  # [E] slot in active_bits
    local_idx: list[int]  # [E] row inside its bucket (ascending expert order)
    expert_indices_by_bit: dict[int, list[int]]


def build_bucket_mapping(bits_per_expert: Sequence[int]) -> BucketMapping:
    """Bijection ``e <-> (bucket_id[e], local_idx[e])``; expert order preserved per bucket."""
    if not bits_per_expert:
        raise ValueError("empty bit list")
    active = tuple(sorted(set(int(b) for b in bits_per_expert)))
    by_bit: dict[int, list[int]] = {b: [] for b in active}
    bucket_id: list[int] = []
    local_idx: list[int] = []
    slot = {b: i for i, b in enumerate(active)}
    for e, b in enumerate(bits_per_expert):
        bucket_id.append(slot[int(b)])
        local_idx.append(len(by_bit[int(b)]))
        by_bit[int(b)].append(e)
    return BucketMapping(active, bucket_id, local_idx, by_bit)


# --------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SolveResult:
    plan: AllocationPlan
    solve_sec: float


def loss_weights(
    activity: ActivityStats, errors: Mapping[tuple[int, str], Sequence[float | None]]
) -> np.ndarray:
    """``w[l, p, e] = a_{l,e} * E_3[l, p, e]`` (0 for cold experts or missing errors)."""
    a = activity.activity()
    n_layers, n_exp = a.shape
    w = np.zeros((n_layers, len(PROJS), n_exp), dtype=np.float64)
    for li, layer in enumerate(activity.layer_indices):
        for pi, proj in enumerate(PROJS):
            errs = errors.get((layer, proj))
            if errs is None:
                raise ValueError(f"gptq report has no entry for layer {layer} {proj}")
            if len(errs) != n_exp:
                raise ValueError(f"layer {layer} {proj}: {len(errs)} errors != {n_exp} experts")
            e3 = np.array([0.0 if x is None else float(x) for x in errs], dtype=np.float64)
            if np.any(e3 < 0) or not np.all(np.isfinite(e3)):
                raise ValueError(f"layer {layer} {proj}: invalid final_err")
            w[li, pi] = a[li] * e3
    return w


def _summary(
    bits: np.ndarray,
    w: np.ndarray,
    activity: np.ndarray,
    scales: dict[int, float],
    uniform3_bytes: int,
) -> AllocationSummary:
    def proj_summary(b: np.ndarray) -> ProjSummary:
        return ProjSummary(
            bits_2=int((b == 2).sum()),
            bits_3=int((b == 3).sum()),
            bits_4=int((b == 4).sum()),
            avg_bits=round(float(b.mean()), 6),
        )

    scale_arr = np.vectorize(scales.__getitem__)(bits) if bits.size else bits
    loss = float((w * scale_arr).sum())
    base = float(w.sum())
    flat = activity.ravel()
    n_hot = max(1, math.ceil(HOT_FRACTION * flat.size))
    hot = np.argsort(-flat, kind="stable")[:n_hot]
    hot_l, hot_e = np.unravel_index(hot, activity.shape)
    return AllocationSummary(
        per_proj={p: proj_summary(bits[:, i]) for i, p in enumerate(PROJS)},
        total=proj_summary(bits),
        expected_loss=loss,
        uniform3_loss=base,
        loss_delta_vs_uniform3=loss - base,
        loss_ratio_vs_uniform3=(loss / base) if base > 0 else None,
        uniform3_bytes=uniform3_bytes,
        top1pct_hot_count=n_hot,
        top1pct_hot_min_bits=int(bits[hot_l, :, hot_e].min()),
    )


def solve_allocation(
    activity: ActivityStats,
    errors: Mapping[tuple[int, str], Sequence[float | None]],
    *,
    moe_budget_bytes: int,
    dims: Mapping[str, tuple[int, int]] | None = None,
    group_size: int = 64,
    scale_dtype: ScaleDTypeName = "bfloat16",
    bit2_penalty: float = 1.0,
    min_hot_bits: int | None = None,
    hot_fraction: float = HOT_FRACTION,
    min_bits: int = 2,
) -> SolveResult:
    """Greedy MCKP (exact for uniform upgrade costs); see module docstring.

    ``min_bits=3`` restricts every expert to {3, 4} bits (<= 2 buckets, no 2-bit).
    """
    t0 = time.perf_counter()
    if bit2_penalty <= 0:
        raise ValueError("bit2_penalty must be > 0")
    if min_hot_bits is not None and min_hot_bits not in CANDIDATE_BITS:
        raise ValueError(f"min_hot_bits must be one of {CANDIDATE_BITS}")
    if min_bits not in (2, 3):
        raise ValueError("min_bits must be 2 or 3")
    if min_hot_bits is not None and min_hot_bits < min_bits:
        raise ValueError(f"min_hot_bits={min_hot_bits} < min_bits={min_bits}")
    candidates = [b for b in CANDIDATE_BITS if b >= min_bits]
    dims = dict(dims or qwen4_dims())
    w = loss_weights(activity, errors)
    n_layers, n_proj, n_exp = w.shape
    scales = {b: bit_scale(b, bit2_penalty) for b in CANDIDATE_BITS}
    cost = {
        p: {b: matrix_bytes(*dims[p], b, group_size, scale_dtype) for b in CANDIDATE_BITS}
        for p in PROJS
    }
    # convexity: per-item marginal gain per byte must decrease 2->3 -> 3->4 (moot if no 2-bit)
    for p in PROJS if min_bits == 2 else ():
        g23 = (scales[2] - scales[3]) / (cost[p][3] - cost[p][2])
        g34 = (scales[3] - scales[4]) / (cost[p][4] - cost[p][3])
        if g23 < g34:
            raise ValueError(
                f"bit2_penalty={bit2_penalty} makes {p} non-convex (2->3 gain/byte < 3->4)"
            )

    bits = np.full((n_layers, n_proj, n_exp), min_bits, dtype=np.int64)
    act = activity.activity()
    if min_hot_bits is not None and min_hot_bits > min_bits:
        n_hot = max(1, math.ceil(hot_fraction * act.size))
        hot = np.argsort(-act.ravel(), kind="stable")[:n_hot]
        hl, he = np.unravel_index(hot, act.shape)
        bits[hl, :, he] = min_hot_bits
    used = 0
    for pi, p in enumerate(PROJS):
        for b in CANDIDATE_BITS:
            used += int((bits[:, pi, :] == b).sum()) * cost[p][b]
    start_total = used + _index_bytes(bits)
    if start_total > moe_budget_bytes:
        raise ValueError(
            f"infeasible budget: minimum {start_total} B ({start_total / GIB:.3f} GiB) "
            f"> {moe_budget_bytes} B"
        )
    # Upgrades may turn any projection tiered (+ bucket_id/local_idx), so they only spend the
    # budget left after reserving the worst-case index bytes: the final on-disk routed-expert
    # bytes then never exceed moe_budget_bytes (Qwen4: 120 x 2 KiB = 240 KiB reserve).
    upgrade_budget = moe_budget_bytes - n_layers * n_proj * tiered_index_bytes(n_exp)

    # Max-heap of next upgrade per item: key (-gain/byte, layer, proj, expert) -> deterministic.
    def next_step(li: int, pi: int, e: int) -> _Step | None:
        b = int(bits[li, pi, e])
        if b >= CANDIDATE_BITS[-1]:
            return None
        gain = (scales[b] - scales[b + 1]) * float(w[li, pi, e])
        if gain <= 0.0:
            return None  # cold / zero-error expert: never worth bytes
        return (-gain / (cost[PROJS[pi]][b + 1] - cost[PROJS[pi]][b]), li, pi, e)

    heap = [
        s
        for li in range(n_layers)
        for pi in range(n_proj)
        for e in range(n_exp)
        if (s := next_step(li, pi, e)) is not None
    ]
    heapq.heapify(heap)
    while heap:
        _, li, pi, e = heapq.heappop(heap)
        b = int(bits[li, pi, e])
        delta = cost[PROJS[pi]][b + 1] - cost[PROJS[pi]][b]
        if used + delta > upgrade_budget:
            continue  # heterogeneous costs: a cheaper later step may still fit
        bits[li, pi, e] = b + 1
        used += delta
        if (s := next_step(li, pi, e)) is not None:
            heapq.heappush(heap, s)
    used += _index_bytes(bits)  # actual tiered index tensors of mixed projections

    uniform3 = sum(n_layers * n_exp * cost[p][3] for p in PROJS)
    summary = _summary(bits, w, act, scales, uniform3)
    plan = AllocationPlan(
        calib_sha256=activity.calib_sha256,
        group_size=group_size,
        scale_dtype=scale_dtype,
        num_experts=n_exp,
        dims={p: (int(dims[p][0]), int(dims[p][1])) for p in PROJS},
        moe_budget_bytes=int(moe_budget_bytes),
        moe_allocated_bytes=int(used),
        bit2_penalty=bit2_penalty,
        min_hot_bits=min_hot_bits,
        candidates=candidates,
        summary=summary,
        layers={
            str(layer): {p: [int(x) for x in bits[li, pi]] for pi, p in enumerate(PROJS)}
            for li, layer in enumerate(activity.layer_indices)
        },
    )
    return SolveResult(plan, time.perf_counter() - t0)


def moe_budget_from_total(
    total_budget_bytes: int,
    *,
    ple_bits: int = 3,
    ple_group_size: int = 64,
    scale_dtype: ScaleDTypeName = "bfloat16",
    ple_params: int = QWEN4_PLE_PARAMS,
    ple_dim: int = 128,
    fixed_bytes: int = round(QWEN4_FIXED_GIB * GIB),
) -> tuple[int, int]:
    """``(moe_budget_bytes, ple_bytes)``: total minus PLE tables and fixed sensitive bytes."""
    ple = table_bytes(ple_params, ple_dim, ple_bits, ple_group_size, scale_dtype)
    budget = total_budget_bytes - ple - fixed_bytes
    if budget <= 0:
        raise ValueError(f"total budget leaves no room for MoE experts ({budget} B)")
    return budget, ple
