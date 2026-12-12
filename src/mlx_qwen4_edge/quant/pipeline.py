"""Streaming conversion: 1 shard / 1 tensor -> quantized safetensors + ``manifest.json``.

Peak working set per step (Qwen4 worst case ``gate_up_proj [256, 1024, 2048]``):
BF16 source (1.0 GiB) + one FP32 rotated half (1.0 GiB) + packed outputs, while the writer
holds at most ``max_shard_bytes`` of already-quantized tensors (Plan 001 §4-1).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx

from mlx_qwen4_edge.config import (
    QuantManifest,
    QuantPolicy,
    RotationConfig,
    RotationKind,
    TensorCategory,
    TensorQuantRecord,
)
from mlx_qwen4_edge.inspect_model import TensorInfo, plan_model
from mlx_qwen4_edge.quant.affine import TensorDecision, decide, quantize_affine
from mlx_qwen4_edge.rotation.hadamard import rotate_down, rotate_gate_up, split_gate_up
from mlx_qwen4_edge.streaming import GIB, RSSGuard, ShardedSafetensorsWriter, iter_tensors

logger = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"
GATE_UP = "gate_up_proj"
DOWN = "down_proj"


def _expert_weights(
    info: TensorInfo, arr: mx.array, rotate: bool, rot: RotationConfig
) -> Iterator[tuple[str, mx.array, RotationKind]]:
    """Yield ``(packed_key, weight, rotation)`` for a stacked routed-expert tensor."""
    stem, _, leaf = info.name.rpartition(".")
    dims = {"hidden_size": rot.hidden_size, "moe_intermediate_size": rot.moe_intermediate_size}
    if leaf == GATE_UP:
        if rotate:
            for proj, w in rotate_gate_up(arr, **dims):
                yield f"{stem}.{proj}.weight", w, "wht_in"
        else:
            gate, up = split_gate_up(arr)
            yield f"{stem}.gate_proj.weight", gate, "none"
            yield f"{stem}.up_proj.weight", up, "none"
    elif leaf == DOWN:
        w = rotate_down(arr, **dims) if rotate else arr
        yield f"{stem}.down_proj.weight", w, "wht_mid" if rotate else "none"
    else:
        raise ValueError(f"unsupported routed-expert tensor layout: {info.name}")


def _convert_tensor(
    info: TensorInfo,
    arr: mx.array,
    record: TensorQuantRecord,
    decision: TensorDecision,
    policy: QuantPolicy,
    rot: RotationConfig,
    writer: ShardedSafetensorsWriter,
) -> None:
    if decision.action == "skip":
        return
    if decision.action == "keep":
        record.outputs[info.name] = writer.add(info.name, arr)
        return
    assert decision.bits is not None and decision.group_size is not None

    if info.category == TensorCategory.MOE_ROUTED_EXPERTS:
        weights = _expert_weights(info, arr, decision.rotate, rot)
    else:
        plain: list[tuple[str, mx.array, RotationKind]] = [(info.name, arr, "none")]
        weights = iter(plain)
    for packed_key, w, rotation in weights:
        qt = quantize_affine(
            w, bits=decision.bits, group_size=decision.group_size, scale_dtype=policy.scale_dtype
        )
        del w
        record.rotation = rotation
        for key, out in qt.outputs(packed_key).items():
            record.outputs[key] = writer.add(key, out)
        del qt


def convert_model(
    model_dir: Path,
    out_dir: Path,
    *,
    policy: QuantPolicy | None = None,
    rotation: RotationConfig | None = None,
    guard: RSSGuard | None = None,
    model_id: str | None = None,
    max_shard_bytes: int = 2 * GIB,
) -> QuantManifest:
    """Quantize every tensor of ``model_dir`` one at a time and write ``out_dir``."""
    policy = policy or QuantPolicy()
    rotation = rotation or RotationConfig()
    rss_guard = guard if guard is not None else RSSGuard()
    plan = plan_model(model_dir)
    records: list[TensorQuantRecord] = []

    with ShardedSafetensorsWriter(out_dir, max_shard_bytes=max_shard_bytes) as writer:
        for shard in plan.shards:
            logger.info("shard %s (%d tensors)", shard.path.name, len(shard.tensors))
            for info, arr in iter_tensors(shard, rss_guard):
                decision = decide(info, policy)
                record = TensorQuantRecord(
                    source_name=info.name,
                    source_shard=shard.path.name,
                    category=info.category,
                    action=decision.action,
                    source_shape=list(info.shape),
                    source_dtype=info.dtype,
                    bits=decision.bits,
                    group_size=decision.group_size,
                    note=decision.note,
                )
                _convert_tensor(info, arr, record, decision, policy, rotation, writer)
                del arr
                rss_guard.check(f"converted {info.name}")
                records.append(record)

    manifest = QuantManifest(
        model_id=model_id or model_dir.name,
        policy=policy,
        rotation=rotation,
        records=records,
        peak_rss_bytes=rss_guard.peak_bytes,
    )
    (out_dir / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2))
    logger.info("done: %d records, peak RSS %.2f GiB", len(records), rss_guard.peak_bytes / GIB)
    return manifest


def verify_output(out_dir: Path) -> list[str]:
    """Header-only consistency check of a converted directory; returns a list of problems."""
    manifest = QuantManifest.model_validate_json((out_dir / MANIFEST_FILE).read_text())
    headers = {t.name: (s.path.name, t) for s in plan_model(out_dir).shards for t in s.tensors}
    problems: list[str] = []
    referenced: set[str] = set()

    for r in manifest.records:
        rule = manifest.policy.rule_for(r.category)
        if r.category == TensorCategory.MOE_ROUTER and r.action != "keep":
            problems.append(f"{r.source_name}: router must stay BF16")
        if r.category == TensorCategory.PLE_TABLE and r.rotation != "none":
            problems.append(f"{r.source_name}: PLE must be unrotated in P0-1")
        if r.action == "quantize" and r.category == TensorCategory.MOE_ROUTED_EXPERTS:
            want = ("wht_in", "wht_mid") if rule.rotate else ("none",)
            if r.rotation not in want:
                problems.append(f"{r.source_name}: rotation {r.rotation} not in {want}")
        if r.action == "skip" and r.outputs:
            problems.append(f"{r.source_name}: skipped tensor has outputs")
        for key, fname in r.outputs.items():
            referenced.add(key)
            if key not in headers or headers[key][0] != fname:
                problems.append(f"{r.source_name}: output {key} missing from {fname}")
                continue
            t = headers[key][1]
            changed = list(t.shape) != r.source_shape or t.dtype != r.source_dtype
            if r.action == "keep" and changed:
                problems.append(f"{key}: kept tensor changed shape/dtype")
        if r.action == "quantize":
            problems.extend(_check_quantized(r, headers))

    orphans = set(headers) - referenced
    problems.extend(f"orphan output tensor {k}" for k in sorted(orphans))
    return problems


def _check_quantized(r: TensorQuantRecord, headers: dict[str, tuple[str, TensorInfo]]) -> list[str]:
    assert r.bits is not None and r.group_size is not None
    out: list[str] = []
    for key in (k for k in r.outputs if k.endswith(".weight") or k == r.source_name):
        stem = key.removesuffix(".weight")
        parts = [headers.get(k) for k in (key, f"{stem}.scales", f"{stem}.biases")]
        if any(p is None for p in parts):
            continue  # already reported as missing
        packed, scales, _ = (p[1] for p in parts if p is not None)
        if packed.dtype != "U32":
            out.append(f"{key}: packed dtype {packed.dtype} != U32")
        d_in = scales.shape[-1] * r.group_size
        if packed.shape[-1] * 32 != d_in * r.bits or packed.shape[:-1] != scales.shape[:-1]:
            out.append(f"{key}: packed {packed.shape} inconsistent with scales {scales.shape}")
        if d_in != r.source_shape[-1]:
            out.append(f"{key}: input dim {d_in} != source {r.source_shape[-1]}")
    return out
