"""Streaming read/write, release behaviour and RSS guard tests."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import psutil
import pytest

from mlx_qwen4_edge import streaming
from mlx_qwen4_edge.inspect_model import INDEX_FILE, inspect_shard, plan_model
from mlx_qwen4_edge.streaming import (
    GIB,
    MemoryGuardError,
    RSSGuard,
    ShardedSafetensorsWriter,
    iter_tensors,
    read_hwm_bytes,
    read_rss_bytes,
)

MIB = 1024**2


def _seq_reader(values: list[int]) -> Iterator[int]:
    yield from values
    while True:
        yield values[-1]


def test_roundtrip_preserves_values_and_dtypes(tmp_path: Path) -> None:
    src = {
        "a.bf16": (mx.arange(24, dtype=mx.float32).reshape(2, 3, 4) / 7).astype(mx.bfloat16),
        "b.f32": mx.random.normal((5, 8)),
        "c.i64": mx.array([3, -1, 7], dtype=mx.int64),
    }
    path = tmp_path / "s.safetensors"
    mx.save_safetensors(str(path), src)
    shard = inspect_shard(path)
    seen = {}
    for info, arr in iter_tensors(shard, RSSGuard()):
        assert arr.dtype == src[info.name].dtype
        assert tuple(arr.shape) == info.shape
        assert mx.array_equal(arr, src[info.name]).item()
        seen[info.name] = info.data_offsets[0]
        del arr
    assert set(seen) == set(src)
    assert list(seen.values()) == sorted(seen.values())  # sequential on-disk order


def test_streaming_releases_tensors_between_steps(tmp_path: Path) -> None:
    """Peak RSS must scale with ONE tensor, not with the number of tensors streamed."""
    n_tensors, tensor_bytes = 12, 32 * MIB
    numel = tensor_bytes // 2  # bf16
    path = tmp_path / "big.safetensors"
    mx.save_safetensors(
        str(path),
        {f"t{i}": mx.full((numel,), float(i), dtype=mx.bfloat16) for i in range(n_tensors)},
    )
    streaming.release_memory()
    guard = RSSGuard(hwm_reader=lambda: None)  # sampled RSS: process HWM includes earlier tests
    base = read_rss_bytes()
    checksum = 0.0
    for _, arr in iter_tensors(inspect_shard(path), guard):
        first = arr[0].item()
        assert isinstance(first, float)
        checksum += first
        del arr
    assert checksum == sum(range(n_tensors))
    growth = guard.peak_bytes - base
    streamed = n_tensors * tensor_bytes / MIB
    print(f"streamed {streamed:.0f} MiB, peak RSS growth {growth / MIB:.1f} MiB")
    assert growth < 4 * tensor_bytes, f"RSS grew {growth / MIB:.1f} MiB: tensors are leaking"


def test_guard_warns_and_collects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(streaming, "release_memory", lambda: calls.append(1))
    values = _seq_reader([5 * GIB, 12 * GIB + 1, 11 * GIB])
    guard = RSSGuard(rss_reader=lambda: next(values), hwm_reader=lambda: None)
    assert guard.check("ok") == 5 * GIB
    with caplog.at_level(logging.WARNING, logger="mlx_qwen4_edge.streaming"):
        assert guard.check("hot") == 11 * GIB  # re-sampled after GC
    assert calls == [1] and guard.warn_count == 1
    assert "forcing GC" in caplog.text and "hot" in caplog.text
    assert guard.peak_bytes == 12 * GIB + 1


def test_guard_raises_at_hard_limit() -> None:
    guard = RSSGuard(rss_reader=lambda: int(13.5 * GIB), hwm_reader=lambda: None)
    with pytest.raises(MemoryGuardError, match="Gate 2"):
        guard.check("too big")
    assert guard.peak_bytes == int(13.5 * GIB)


def test_peak_includes_hwm_but_limit_uses_current_rss() -> None:
    """Transient peaks between samples are reported via VmHWM without latching the guard."""
    guard = RSSGuard(rss_reader=lambda: 2 * GIB, hwm_reader=lambda: int(13.9 * GIB))
    assert guard.check("after spike") == 2 * GIB  # no MemoryGuardError
    assert guard.peak_bytes == int(13.9 * GIB) and guard.warn_count == 0


def test_guard_thresholds_are_injectable_and_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        RSSGuard(warn_bytes=2 * GIB, limit_bytes=GIB)
    path = tmp_path / "s.safetensors"
    mx.save_safetensors(str(path), {"x": mx.zeros((4,)), "y": mx.zeros((4,))})
    tiny = RSSGuard(warn_bytes=1, limit_bytes=2)  # real RSS always exceeds 2 bytes
    with pytest.raises(MemoryGuardError):
        for _ in iter_tensors(inspect_shard(path), tiny):
            pass


def test_read_rss_proc_and_psutil_fallback(tmp_path: Path) -> None:
    rss = read_rss_bytes()
    assert 10 * MIB < rss < 14 * GIB
    hwm = read_hwm_bytes()
    if streaming.PROC_STATUS.exists():  # Linux (CT 109 / CI): kernel VmHWM available
        assert hwm is not None and hwm >= rss
    else:  # macOS (Mac M5 Pro): no /proc -> no HWM, callers fall back to sampled RSS
        assert hwm is None
    assert read_hwm_bytes(tmp_path / "does-not-exist") is None
    fallback = read_rss_bytes(tmp_path / "does-not-exist")
    assert abs(fallback - psutil.Process().memory_info().rss) < 256 * MIB


def test_writer_splits_shards_and_writes_index(tmp_path: Path) -> None:
    out = tmp_path / "out"
    arrays = {f"w{i}": mx.full((256,), float(i)) for i in range(5)}  # 1 KiB each
    with ShardedSafetensorsWriter(out, max_shard_bytes=2048) as w:
        files = {k: w.add(k, v) for k, v in arrays.items()}
        with pytest.raises(KeyError):
            w.add("w0", arrays["w0"])
    index = json.loads((out / INDEX_FILE).read_text())
    assert index["weight_map"] == files
    assert len(set(files.values())) == 3  # 2 + 2 + 1 tensors
    assert index["metadata"]["total_size"] == 5 * 1024
    plan = plan_model(out)
    for shard in plan.shards:
        for info, arr in iter_tensors(shard):
            assert mx.array_equal(arr, arrays[info.name]).item()
            del arr
