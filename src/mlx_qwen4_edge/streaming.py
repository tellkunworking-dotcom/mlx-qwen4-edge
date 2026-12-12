"""One-tensor-at-a-time safetensors streaming with an RSS guard (Plan 001 §4-1).

* Reading: ``safetensors.safe_open`` enumerates keys and loads NumPy-native dtypes.
  BF16 (the dtype of essentially every Qwen4 weight) cannot go through NumPy, so for BF16
  we ``seek`` to the header-declared ``data_offsets`` and read exactly that tensor's bytes,
  then reinterpret ``uint16 -> mx.bfloat16`` (zero numeric conversion).
* Release: every yielded tensor is ``mx.eval``-ed, and dropped with ``del`` +
  ``gc.collect()`` + ``mx.clear_cache()`` before the next one is read.
* Guard: RSS is sampled after each tensor. >= 12.0 GiB -> warning + GC,
  >= 13.5 GiB -> ``MemoryGuardError`` (Gate 2 escalation). Thresholds are injectable.
* Disk: ``DiskGuard`` refuses to proceed below ``min_free_bytes`` (default 15 GiB) free on
  the output filesystem; every output file is written to a dot-prefixed ``.tmp`` sibling and
  committed with ``os.replace`` so a crash never leaves a truncated file under its final name.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType

import mlx.core as mx
import numpy as np
import psutil
from safetensors import safe_open

from mlx_qwen4_edge.inspect_model import INDEX_FILE, ShardInfo, TensorInfo

logger = logging.getLogger(__name__)

GIB = 1024**3
DEFAULT_WARN_BYTES = int(12.0 * GIB)
DEFAULT_LIMIT_BYTES = int(13.5 * GIB)
PROC_STATUS = Path("/proc/self/status")


class MemoryGuardError(RuntimeError):
    """RSS crossed the hard limit; stop and escalate (Gate 2)."""


def read_rss_bytes(proc_status: Path = PROC_STATUS) -> int:
    """Current RSS: ``/proc/self/status`` VmRSS first, ``psutil`` as fallback."""
    try:
        for line in proc_status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024  # value is in kB
    except (OSError, ValueError, IndexError):
        pass
    return int(psutil.Process().memory_info().rss)


def read_hwm_bytes(proc_status: Path = PROC_STATUS) -> int | None:
    """Kernel RSS high-water mark (VmHWM); ``None`` where ``/proc`` is unavailable (macOS)."""
    try:
        for line in proc_status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def release_memory() -> None:
    """Drop unreachable Python objects and return MLX's cached buffers to the OS."""
    gc.collect()
    mx.clear_cache()


@dataclass
class RSSGuard:
    """Threshold checks use the CURRENT RSS; ``peak_bytes`` also folds in the kernel VmHWM.

    Sampling only happens between tensors, so transient peaks inside one conversion step
    (BF16 source + FP32 rotated half + packed output) are invisible to samples alone; the
    monotonic VmHWM captures them for reporting. It is not used for the limit check, since
    a high-water mark never decreases and would latch the guard after a single spike.
    """

    warn_bytes: int = DEFAULT_WARN_BYTES
    limit_bytes: int = DEFAULT_LIMIT_BYTES
    rss_reader: Callable[[], int] = read_rss_bytes
    hwm_reader: Callable[[], int | None] = read_hwm_bytes
    peak_bytes: int = field(default=0, init=False)
    warn_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0 < self.warn_bytes < self.limit_bytes:
            raise ValueError("RSSGuard requires 0 < warn_bytes < limit_bytes")

    def _sample(self) -> int:
        rss = self.rss_reader()
        self.peak_bytes = max(self.peak_bytes, rss, self.hwm_reader() or 0)
        return rss

    def check(self, context: str = "") -> int:
        rss = self._sample()
        if rss >= self.limit_bytes:
            raise MemoryGuardError(
                f"RSS {rss / GIB:.2f} GiB >= limit {self.limit_bytes / GIB:.2f} GiB "
                f"({context or 'n/a'}); halting for Gate 2 escalation"
            )
        if rss >= self.warn_bytes:
            self.warn_count += 1
            logger.warning(
                "RSS %.2f GiB >= warn %.2f GiB (%s); forcing GC",
                rss / GIB,
                self.warn_bytes / GIB,
                context or "n/a",
            )
            release_memory()
            rss = self._sample()
        return rss


# ----------------------------------------------------------------------------- disk
DEFAULT_MIN_FREE_BYTES = int(15.0 * GIB)


class DiskGuardError(RuntimeError):
    """Free space on the output filesystem fell below the floor; stop and escalate (Gate 2)."""


def _existing_ancestor(path: Path) -> Path:
    p = path.absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _free_bytes(path: Path) -> int:
    return int(shutil.disk_usage(path).free)


@dataclass
class DiskGuard:
    """Checks free bytes of ``path`` (or its nearest existing ancestor) before disk writes."""

    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES
    usage_reader: Callable[[Path], int] = _free_bytes

    def check(self, path: Path, context: str = "") -> int:
        target = _existing_ancestor(path)
        free = self.usage_reader(target)
        if free < self.min_free_bytes:
            raise DiskGuardError(
                f"free disk {free / GIB:.2f} GiB < floor {self.min_free_bytes / GIB:.2f} GiB "
                f"at {target} ({context or 'n/a'}); halting for Gate 2 escalation"
            )
        return free


# ----------------------------------------------------------------------------- atomic io
TMP_MARKER = ".tmp"


def tmp_path_for(final: Path) -> Path:
    """``dir/name.ext`` -> ``dir/.name.ext.tmp`` (``.name.tmp.safetensors`` for safetensors)."""
    if final.suffix == ".safetensors":
        return final.with_name(f".{final.stem}{TMP_MARKER}.safetensors")
    return final.with_name(f".{final.name}{TMP_MARKER}")


def atomic_write_text(path: Path, text: str) -> None:
    tmp = tmp_path_for(path)
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_copy(src: Path, dst: Path) -> None:
    tmp = tmp_path_for(dst)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def atomic_save_safetensors(
    path: Path, arrays: Mapping[str, mx.array], metadata: dict[str, str] | None = None
) -> None:
    tmp = tmp_path_for(path)
    mx.save_safetensors(str(tmp), dict(arrays), metadata=metadata)
    os.replace(tmp, path)


def cleanup_tmp_files(out_dir: Path) -> list[Path]:
    """Remove leftover ``.<name>.tmp*`` files from an interrupted run; returns what was removed."""
    if not out_dir.is_dir():
        return []
    removed = [
        p
        for p in out_dir.iterdir()
        if p.is_file() and p.name.startswith(".") and TMP_MARKER in p.name
    ]
    for p in removed:
        p.unlink()
    return removed


def purge_download(path: Path) -> None:
    """Delete a downloaded file AND its symlink target (the HF cache ``blobs/`` payload)."""
    if path.is_symlink():
        target = Path(os.path.realpath(path))
        path.unlink()
        target.unlink(missing_ok=True)
    else:
        path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- reading
_NUMPY_DTYPES = frozenset({"F64", "F32", "F16", "I64", "I32", "I16", "I8", "U8", "BOOL"})


def _read_bf16(raw: io.BufferedReader, shard: ShardInfo, info: TensorInfo) -> mx.array:
    buf = bytearray(info.nbytes)
    raw.seek(shard.data_start + info.data_offsets[0])
    if raw.readinto(buf) != info.nbytes:
        raise OSError(f"short read for {info.name} in {shard.path.name}")
    arr = mx.array(np.frombuffer(buf, dtype=np.uint16)).view(mx.bfloat16)
    del buf
    return arr.reshape(info.shape)


def iter_tensors(
    shard: ShardInfo, guard: RSSGuard | None = None
) -> Iterator[tuple[TensorInfo, mx.array]]:
    """Yield ``(info, array)`` one tensor at a time in on-disk order.

    The caller must drop its own reference to ``array`` before advancing the iterator;
    the generator releases its reference (``del`` + GC + MLX cache clear) on resume.
    """
    with safe_open(str(shard.path), framework="numpy") as st, shard.path.open("rb") as raw:
        available = set(st.keys())
        for info in shard.tensors:
            if info.name not in available:
                raise KeyError(f"{info.name} missing from {shard.path.name}")
            if info.dtype == "BF16":
                arr = _read_bf16(raw, shard, info)
            elif info.dtype in _NUMPY_DTYPES:
                arr = mx.array(st.get_tensor(info.name))
            else:
                raise TypeError(f"unsupported dtype {info.dtype} for {info.name}")
            mx.eval(arr)
            if guard is not None:
                guard.check(f"read {info.name}")
            yield info, arr
            del arr
            release_memory()


# ----------------------------------------------------------------------------- writing
class ShardedSafetensorsWriter:
    """Buffer output tensors and flush a new shard whenever ``max_shard_bytes`` is reached."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = 2 * GIB, prefix: str = "model"):
        if max_shard_bytes <= 0:
            raise ValueError("max_shard_bytes must be positive")
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self.prefix = prefix
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0
        self._buffer: dict[str, mx.array] = {}
        self._buffer_bytes = 0
        self._index = 0
        out_dir.mkdir(parents=True, exist_ok=True)

    @property
    def current_file(self) -> str:
        return f"{self.prefix}-{self._index:05d}.safetensors"

    def add(self, key: str, arr: mx.array) -> str:
        """Queue ``arr`` under ``key``; returns the shard file it will be written to."""
        if key in self.weight_map:
            raise KeyError(f"duplicate output key {key}")
        mx.eval(arr)
        target = self.current_file
        self._buffer[key] = arr
        self.weight_map[key] = target
        self._buffer_bytes += arr.nbytes
        self.total_bytes += arr.nbytes
        if self._buffer_bytes >= self.max_shard_bytes:
            self.flush()
        return target

    def flush(self) -> None:
        if not self._buffer:
            return
        atomic_save_safetensors(
            self.out_dir / self.current_file, self._buffer, metadata={"format": "mlx"}
        )
        self._buffer = {}
        self._buffer_bytes = 0
        self._index += 1
        release_memory()

    def close(self) -> dict[str, str]:
        self.flush()
        index = {"metadata": {"total_size": self.total_bytes}, "weight_map": self.weight_map}
        atomic_write_text(self.out_dir / INDEX_FILE, json.dumps(index, indent=2, sort_keys=True))
        return self.weight_map

    def __enter__(self) -> ShardedSafetensorsWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
