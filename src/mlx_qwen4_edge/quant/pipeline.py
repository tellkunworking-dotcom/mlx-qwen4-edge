"""Streaming conversion: 1 shard / 1 tensor -> quantized safetensors + ``manifest.json``.

Peak working set per step (Qwen4 worst case ``gate_up_proj [256, 1024, 2048]``):
BF16 source (1.0 GiB) + one FP32 rotated half (1.0 GiB) + packed outputs, while the writer
holds at most ``max_shard_bytes`` of already-quantized tensors (Plan 001 §4-1).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from huggingface_hub.errors import EntryNotFoundError
from pydantic import BaseModel, ConfigDict, Field
from safetensors import safe_open

from mlx_qwen4_edge.alloc.mckp import ALLOCATION_FILE, AllocationPlan
from mlx_qwen4_edge.config import (
    QuantManifest,
    QuantPolicy,
    RotationConfig,
    RotationKind,
    TensorCategory,
    TensorQuantRecord,
)
from mlx_qwen4_edge.inspect_model import (
    INDEX_FILE,
    ShardInfo,
    TensorInfo,
    inspect_shard,
    plan_model,
)
from mlx_qwen4_edge.quant.affine import QuantizedTensor, TensorDecision, decide, quantize_affine
from mlx_qwen4_edge.quant.gptq import GPTQConfig
from mlx_qwen4_edge.quant.gptq_pipeline import GPTQRunner, expert_layer_index, write_report
from mlx_qwen4_edge.quant.tiered import TieredQuantizedTensor, quantize_tiered_rtn
from mlx_qwen4_edge.rotation.hadamard import rotate_down, rotate_gate_up, split_gate_up
from mlx_qwen4_edge.streaming import (
    GIB,
    DiskGuard,
    RSSGuard,
    ShardedSafetensorsWriter,
    atomic_copy,
    atomic_write_text,
    cleanup_tmp_files,
    iter_tensors,
    purge_download,
)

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
    gptq: GPTQRunner | None = None,
    alloc: AllocationPlan | None = None,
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
    is_expert = info.category == TensorCategory.MOE_ROUTED_EXPERTS
    use_gptq = gptq is not None and is_expert
    emitted: set[int] = set()
    for packed_key, w, rotation in weights:
        # P0-4: per-expert widths from allocation.json; uniform widths stay plain keys.
        bits: int | list[int] = decision.bits
        if alloc is not None and is_expert:
            bits = _allocated_bits(alloc, info.name, packed_key, w, decision, policy)
            emitted.update([bits] if isinstance(bits, int) else bits)
        qt: QuantizedTensor | TieredQuantizedTensor
        if use_gptq:
            assert gptq is not None
            qt = gptq.quantize(
                info.name,
                packed_key,
                w,
                rotation,
                bits=bits,
                group_size=decision.group_size,
                scale_dtype=policy.scale_dtype,
            )
        elif isinstance(bits, int):
            qt = quantize_affine(
                w, bits=bits, group_size=decision.group_size, scale_dtype=policy.scale_dtype
            )
        else:
            qt = quantize_tiered_rtn(
                w, bits, group_size=decision.group_size, scale_dtype=policy.scale_dtype
            )
        del w
        record.rotation = rotation
        for key, out in qt.outputs(packed_key).items():
            record.outputs[key] = writer.add(key, out)
        del qt
    if emitted:
        record.bucket_bits = sorted(emitted)


def _allocated_bits(
    alloc: AllocationPlan,
    source_name: str,
    packed_key: str,
    w: mx.array,
    decision: TensorDecision,
    policy: QuantPolicy,
) -> int | list[int]:
    """Allocated widths for one projection: an ``int`` if all experts agree, else a list."""
    layer = expert_layer_index(source_name)
    proj = packed_key.removesuffix(".weight").rpartition(".")[2]
    bits = alloc.bits_for(layer, proj)
    if bits is None:
        raise ValueError(f"allocation has no entry for layer {layer} ({source_name})")
    if len(bits) != int(w.shape[0]):
        raise ValueError(f"allocation: {len(bits)} experts vs {w.shape[0]} in {packed_key}")
    if alloc.group_size != decision.group_size or alloc.scale_dtype != policy.scale_dtype:
        raise ValueError(
            f"allocation g{alloc.group_size}/{alloc.scale_dtype} != policy "
            f"g{decision.group_size}/{policy.scale_dtype}"
        )
    return bits[0] if len(set(bits)) == 1 else list(bits)


def _load_allocation(path: Path | None, out_dir: Path) -> AllocationPlan | None:
    """Validate ``allocation.json`` and copy it into ``out_dir`` (reproducibility)."""
    if path is None:
        return None
    plan = AllocationPlan.load(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if path.resolve() != (out_dir / ALLOCATION_FILE).resolve():
        atomic_copy(path, out_dir / ALLOCATION_FILE)
    return plan


def _gptq_runner(hessian_dir: Path | None, config: GPTQConfig | None) -> GPTQRunner | None:
    if hessian_dir is None:
        if config is not None:
            logger.warning("gptq_config given without hessian_dir: GPTQ disabled (P0-1 RTN)")
        return None
    return GPTQRunner(hessian_dir, config)


def convert_model(
    model_dir: Path,
    out_dir: Path,
    *,
    policy: QuantPolicy | None = None,
    rotation: RotationConfig | None = None,
    guard: RSSGuard | None = None,
    model_id: str | None = None,
    max_shard_bytes: int = 2 * GIB,
    hessian_dir: Path | None = None,
    gptq_config: GPTQConfig | None = None,
    allocation_path: Path | None = None,
) -> QuantManifest:
    """Quantize every tensor of ``model_dir`` one at a time and write ``out_dir``.

    With ``hessian_dir`` the routed experts go through streaming layer-wise GPTQ
    (``gptq_report.json`` is written next to the manifest); with ``allocation_path``
    (P0-4 ``allocation.json``) each expert gets its allocated width, mixed projections are
    written as tiered buckets and the plan is copied to ``out_dir``. Without both the output
    is identical to P0-1.
    """
    policy = policy or QuantPolicy()
    rotation = rotation or RotationConfig()
    rss_guard = guard if guard is not None else RSSGuard()
    gptq = _gptq_runner(hessian_dir, gptq_config)
    alloc = _load_allocation(allocation_path, out_dir)
    plan = plan_model(model_dir)
    records: list[TensorQuantRecord] = []

    with ShardedSafetensorsWriter(out_dir, max_shard_bytes=max_shard_bytes) as writer:
        for shard in plan.shards:
            records.extend(
                _convert_shard(shard, policy, rotation, rss_guard, writer, gptq, alloc=alloc)
            )

    if gptq is not None:
        write_report(out_dir, gptq.entries, gptq.config, gptq.hessian_dir, gptq.calib_sha256)
    manifest = QuantManifest(
        model_id=model_id or model_dir.name,
        policy=policy,
        rotation=rotation,
        records=records,
        peak_rss_bytes=rss_guard.peak_bytes,
    )
    atomic_write_text(out_dir / MANIFEST_FILE, manifest.model_dump_json(indent=2))
    logger.info("done: %d records, peak RSS %.2f GiB", len(records), rss_guard.peak_bytes / GIB)
    return manifest


def _convert_shard(
    shard: ShardInfo,
    policy: QuantPolicy,
    rotation: RotationConfig,
    rss_guard: RSSGuard,
    writer: ShardedSafetensorsWriter,
    gptq: GPTQRunner | None = None,
    *,
    alloc: AllocationPlan | None = None,
) -> list[TensorQuantRecord]:
    """Stream one input shard tensor-by-tensor through ``decide`` + ``_convert_tensor``."""
    logger.info("shard %s (%d tensors)", shard.path.name, len(shard.tensors))
    records: list[TensorQuantRecord] = []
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
        _convert_tensor(info, arr, record, decision, policy, rotation, writer, gptq, alloc)
        del arr
        rss_guard.check(f"converted {info.name}")
        records.append(record)
    return records


# ----------------------------------------------------------------------------- HF streaming
SOURCE_INDEX_FILE = "source.safetensors.index.json"  # copy of the upstream index
PROGRESS_FILE = "hf_progress.json"  # resume checkpoint (one entry per completed input shard)
GPTQ_PROGRESS_FILE = "gptq_progress.json"  # per input shard GPTQ report entries (GPTQ only)
STAGE_DIR = ".hf_stage"  # per-shard download cache; wiped after every shard
META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
)

Downloader = Callable[[str, str, str | None, Path], Path]
"""``(repo_id, filename, revision, cache_dir) -> local path`` (may be a symlink into blobs/)."""


def hf_download(repo_id: str, filename: str, revision: str | None, cache_dir: Path) -> Path:
    """Default downloader: ``hf_hub_download`` into a private cache (token from ``HF_TOKEN``)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, filename, revision=revision, cache_dir=cache_dir)
    if not isinstance(path, str):
        raise TypeError(f"unexpected hf_hub_download result for {filename}: {type(path)}")
    return Path(path)


class ShardProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outputs: list[str]  # output shard files written for this input shard
    records: list[TensorQuantRecord]


class HFProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_id: str
    revision: str | None
    fingerprint: str  # policy + rotation + max_shard_bytes; resume refuses on mismatch
    completed: dict[str, ShardProgress] = Field(default_factory=dict)
    peak_rss_bytes: int = 0


def _fingerprint(
    policy: QuantPolicy,
    rotation: RotationConfig,
    max_shard_bytes: int,
    gptq: GPTQRunner | None = None,
    allocation_sha256: str | None = None,
) -> str:
    """Resume key. Without GPTQ / allocation the blob (and hash) is byte-identical to P0-1."""
    blob = f"{policy.model_dump_json()}|{rotation.model_dump_json()}|{max_shard_bytes}"
    if gptq is not None:
        blob += f"|gptq={gptq.config.model_dump_json()}|hessian=1|calib={gptq.calib_sha256}"
    if allocation_sha256 is not None:
        blob += f"|allocation={allocation_sha256}"
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_gptq_progress(out_dir: Path, resume: bool) -> dict[str, list[dict[str, Any]]]:
    path = out_dir / GPTQ_PROGRESS_FILE
    if not (resume and path.exists()):
        return {}
    data: dict[str, list[dict[str, Any]]] = json.loads(path.read_text())
    return data


def _output_prefix(source_shard: str) -> str:
    return f"q-{Path(source_shard).stem}"


def _shard_outputs_valid(out_dir: Path, entry: ShardProgress) -> bool:
    """Every recorded output file exists and its header holds exactly the recorded keys."""
    want: dict[str, set[str]] = {f: set() for f in entry.outputs}
    for r in entry.records:
        for key, fname in r.outputs.items():
            want.setdefault(fname, set()).add(key)
    for fname, keys in want.items():
        try:
            have = {t.name for t in inspect_shard(out_dir / fname).tensors}
        except (OSError, ValueError):
            return False
        if have != keys:
            return False
    return True


def _write_state(
    out_dir: Path,
    progress: HFProgress,
    policy: QuantPolicy,
    rotation: RotationConfig,
    model_id: str,
) -> QuantManifest:
    """Atomically refresh checkpoint, output index and manifest at an input-shard boundary."""
    records = [r for e in progress.completed.values() for r in e.records]
    weight_map = {k: f for r in records for k, f in r.outputs.items()}
    total = sum(
        t.nbytes
        for f in sorted(set(weight_map.values()))
        for t in inspect_shard(out_dir / f).tensors
    )
    manifest = QuantManifest(
        model_id=model_id,
        policy=policy,
        rotation=rotation,
        records=records,
        peak_rss_bytes=progress.peak_rss_bytes,
    )
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    atomic_write_text(out_dir / PROGRESS_FILE, progress.model_dump_json(indent=2))
    atomic_write_text(out_dir / INDEX_FILE, json.dumps(index, indent=2, sort_keys=True))
    atomic_write_text(out_dir / MANIFEST_FILE, manifest.model_dump_json(indent=2))
    return manifest


def _fetch_meta(
    repo_id: str, revision: str | None, out_dir: Path, stage: Path, download: Downloader
) -> list[str]:
    """Download the upstream index (required) + light metadata files and copy them to out_dir."""
    copied: list[str] = []
    for name in (INDEX_FILE, *META_FILES):
        try:
            path = download(repo_id, name, revision, stage)
        except (EntryNotFoundError, FileNotFoundError):
            if name == INDEX_FILE:
                raise
            continue
        try:
            atomic_copy(path, out_dir / (SOURCE_INDEX_FILE if name == INDEX_FILE else name))
            copied.append(name)
        finally:
            purge_download(path)
    shutil.rmtree(stage, ignore_errors=True)
    return copied


def convert_hf_model(
    repo_id: str,
    out_dir: Path,
    *,
    revision: str | None = None,
    policy: QuantPolicy | None = None,
    rotation: RotationConfig | None = None,
    guard: RSSGuard | None = None,
    disk_guard: DiskGuard | None = None,
    model_id: str | None = None,
    max_shard_bytes: int = 2 * GIB,
    resume: bool = True,
    download: Downloader = hf_download,
    hessian_dir: Path | None = None,
    gptq_config: GPTQConfig | None = None,
    allocation_path: Path | None = None,
) -> QuantManifest:
    """HF streaming conversion: fetch ONE input shard, convert it, purge it, checkpoint, repeat.

    At most one original shard is on disk at any time (Plan 001 §4-1 disk budget). Output
    shards are named ``q-<input stem>-NNNNN.safetensors`` so a re-run of an input shard
    overwrites exactly its own files; ``resume`` skips shards whose checkpoint entry still
    matches valid outputs on disk. With ``hessian_dir``, per-shard GPTQ report entries are
    checkpointed in ``gptq_progress.json`` so ``gptq_report.json`` covers resumed shards too.
    ``allocation_path`` (P0-4) is fingerprinted by its SHA-256, so resume refuses a changed plan.
    """
    policy = policy or QuantPolicy()
    rotation = rotation or RotationConfig()
    rss_guard = guard if guard is not None else RSSGuard()
    disk = disk_guard if disk_guard is not None else DiskGuard()
    gptq = _gptq_runner(hessian_dir, gptq_config)
    model_id = model_id or repo_id
    stage = out_dir / STAGE_DIR

    disk.check(out_dir, "before conversion")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in cleanup_tmp_files(out_dir):
        logger.warning("removed stale temporary file %s", p.name)
    shutil.rmtree(stage, ignore_errors=True)  # a crashed run may have left a whole shard here

    alloc = _load_allocation(allocation_path, out_dir)
    alloc_sha = (
        hashlib.sha256(allocation_path.read_bytes()).hexdigest()
        if allocation_path is not None
        else None
    )
    fingerprint = _fingerprint(policy, rotation, max_shard_bytes, gptq, alloc_sha)
    progress = HFProgress(repo_id=repo_id, revision=revision, fingerprint=fingerprint)
    ckpt = out_dir / PROGRESS_FILE
    if resume and ckpt.exists():
        prev = HFProgress.model_validate_json(ckpt.read_text())
        if (prev.repo_id, prev.revision, prev.fingerprint) != (repo_id, revision, fingerprint):
            raise ValueError(f"{ckpt} was written for a different repo/revision/policy")
        progress = prev

    if not (resume and (out_dir / SOURCE_INDEX_FILE).exists()):
        _fetch_meta(repo_id, revision, out_dir, stage, download)
    source_index = json.loads((out_dir / SOURCE_INDEX_FILE).read_text())
    source_shards = sorted(set(source_index["weight_map"].values()))

    for name in list(progress.completed):
        if name not in source_shards or not _shard_outputs_valid(out_dir, progress.completed[name]):
            logger.warning("checkpoint entry %s is stale; reconverting", name)
            del progress.completed[name]
    gptq_done = {
        k: v for k, v in _load_gptq_progress(out_dir, resume).items() if k in progress.completed
    }

    manifest = _write_state(out_dir, progress, policy, rotation, model_id)
    for name in source_shards:
        if name in progress.completed:
            logger.info("resume: skipping completed shard %s", name)
            continue
        disk.check(out_dir, f"before downloading {name}")
        prefix = _output_prefix(name)
        for stale in out_dir.glob(f"{prefix}-*.safetensors"):
            stale.unlink()  # partial outputs of an interrupted attempt at this shard
        path: Path | None = None
        first_entry = len(gptq.entries) if gptq is not None else 0
        try:
            path = download(repo_id, name, revision, stage)
            writer = ShardedSafetensorsWriter(out_dir, max_shard_bytes, prefix=prefix)
            shard = inspect_shard(path)
            records = (  # no-GPTQ / no-allocation call kept identical to P0-1 (5 positional)
                _convert_shard(shard, policy, rotation, rss_guard, writer)
                if gptq is None and alloc is None
                else _convert_shard(shard, policy, rotation, rss_guard, writer, gptq, alloc=alloc)
            )
            writer.flush()
            outputs = sorted(set(writer.weight_map.values()))
        finally:
            if path is not None:
                purge_download(path)
            shutil.rmtree(stage, ignore_errors=True)
        progress.completed[name] = ShardProgress(outputs=outputs, records=records)
        progress.peak_rss_bytes = max(progress.peak_rss_bytes, rss_guard.peak_bytes)
        if gptq is not None:  # checkpoint the shard's GPTQ entries BEFORE the progress file
            gptq_done[name] = gptq.entries[first_entry:]
            atomic_write_text(out_dir / GPTQ_PROGRESS_FILE, json.dumps(gptq_done))
        manifest = _write_state(out_dir, progress, policy, rotation, model_id)

    if gptq is not None:
        entries = [e for k in sorted(gptq_done) for e in gptq_done[k]]
        write_report(out_dir, entries, gptq.config, gptq.hessian_dir, gptq.calib_sha256)

    logger.info(
        "hf done: %d records, peak RSS %.2f GiB",
        len(manifest.records),
        (manifest.peak_rss_bytes or 0) / GIB,
    )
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
            problems.extend(_check_tiered(r, headers, out_dir))

    orphans = set(headers) - referenced
    problems.extend(f"orphan output tensor {k}" for k in sorted(orphans))
    return problems


_BUCKET_RE = re.compile(r"\.bucket_(\d+)bit\.weight$")


def _check_packed(
    key: str,
    headers: dict[str, tuple[str, TensorInfo]],
    allowed_bits: set[int],
    group_size: int,
    d_in: int,
) -> list[str]:
    """``<stem>.weight`` (U32) + scales + biases consistent with ``d_in`` and some allowed b."""
    stem = key.removesuffix(".weight")
    parts = [headers.get(k) for k in (key, f"{stem}.scales", f"{stem}.biases")]
    if any(p is None for p in parts):
        return [f"{key}: missing weight/scales/biases"]
    packed, scales, biases = (p[1] for p in parts if p is not None)
    out: list[str] = []
    if packed.dtype != "U32":
        out.append(f"{key}: packed dtype {packed.dtype} != U32")
    if scales.shape != biases.shape or scales.dtype != biases.dtype:
        out.append(f"{key}: scales {scales.shape} / biases {biases.shape} mismatch")
    if scales.shape[-1] * group_size != d_in:
        out.append(f"{key}: input dim {scales.shape[-1] * group_size} != source {d_in}")
    bits = packed.shape[-1] * 32 // d_in if d_in else 0
    if (
        packed.shape[-1] * 32 != d_in * bits
        or bits not in allowed_bits
        or packed.shape[:-1] != scales.shape[:-1]
    ):
        out.append(f"{key}: packed {packed.shape} inconsistent with scales {scales.shape}")
    return out


def _check_quantized(r: TensorQuantRecord, headers: dict[str, tuple[str, TensorInfo]]) -> list[str]:
    """Uniform outputs: policy ``bits`` (or any of ``bucket_bits`` under an allocation)."""
    assert r.bits is not None and r.group_size is not None
    allowed = {r.bits} if r.bucket_bits is None else set(r.bucket_bits)
    out: list[str] = []
    for key in r.outputs:
        if not (key.endswith(".weight") or key == r.source_name) or ".bucket_" in key:
            continue
        if key not in headers:
            continue  # already reported as missing
        # d_in = source last axis (gate_up_proj [E, 2m, d] -> d for both halves; down -> m)
        out.extend(_check_packed(key, headers, allowed, r.group_size, r.source_shape[-1]))
    return out


def _read_index(out_dir: Path, headers: dict[str, tuple[str, TensorInfo]], key: str) -> np.ndarray:
    with safe_open(str(out_dir / headers[key][0]), framework="numpy") as f:
        return np.asarray(f.get_tensor(key))


def _check_tiered(
    r: TensorQuantRecord, headers: dict[str, tuple[str, TensorInfo]], out_dir: Path
) -> list[str]:
    """Tiered stems: U32 ``bucket_id`` / ``local_idx`` forming a bijection onto the buckets,
    ascending bucket widths, per-bucket packing, and ``sum(E_b) == E``."""
    assert r.group_size is not None
    out: list[str] = []
    stems = [k.removesuffix(".bucket_id") for k in r.outputs if k.endswith(".bucket_id")]
    if stems and r.bucket_bits is None:
        out.append(f"{r.source_name}: tiered outputs without bucket_bits")
    allowed = set(r.bucket_bits or [])
    n_exp = r.source_shape[0]
    for stem in stems:
        idx_keys = (f"{stem}.bucket_id", f"{stem}.local_idx")
        if any(k not in headers for k in idx_keys):
            continue  # already reported as missing
        for k in idx_keys:
            t = headers[k][1]
            if t.dtype != "U32" or list(t.shape) != [n_exp]:
                out.append(f"{k}: expected U32 [{n_exp}], got {t.dtype} {list(t.shape)}")
        buckets = sorted(
            int(m.group(1))
            for k in r.outputs
            if k.startswith(f"{stem}.bucket_") and (m := _BUCKET_RE.search(k))
        )
        bad: list[str] = []
        if len(buckets) < 2:
            bad.append(f"{stem}: tiered projection needs >= 2 buckets, got {buckets}")
        sizes: list[int] = []
        for b in buckets:
            key = f"{stem}.bucket_{b}bit.weight"
            bad.extend(_check_packed(key, headers, {b} & allowed, r.group_size, r.source_shape[-1]))
            sizes.append(int(headers[key][1].shape[0]) if key in headers else -1)
        if sum(sizes) != n_exp:
            bad.append(f"{stem}: bucket sizes {sizes} do not sum to {n_exp}")
        if not bad:  # value-level bijection e <-> (bucket_id[e], local_idx[e])
            bid, lid = (_read_index(out_dir, headers, k).astype(np.int64) for k in idx_keys)
            if np.any(bid >= len(buckets)):
                bad.append(f"{stem}: bucket_id out of range")
            for slot, size in enumerate(sizes):
                members = np.flatnonzero(bid == slot)  # ascending expert order
                if not np.array_equal(lid[members], np.arange(size)):
                    bad.append(f"{stem}: bucket {buckets[slot]}bit local_idx is not 0..{size - 1}")
        out.extend(bad)
    return out
