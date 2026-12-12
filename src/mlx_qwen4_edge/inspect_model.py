"""Header-only safetensors inspection and shard planning (no tensor data is loaded).

A safetensors file is laid out as ``[u64 LE header_len][JSON header][raw tensor bytes]``.
Only the first ``8 + header_len`` bytes are read here, so planning the 113 GB / 33-shard
Qwen4 checkpoint costs a few MB of RAM.
"""

from __future__ import annotations

import json
import struct
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from mlx_qwen4_edge.config import TensorCategory, classify_tensor, ple_shard_index

DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_MAX_HEADER_BYTES = 100 * 1024 * 1024  # mirrors the safetensors reference limit
INDEX_FILE = "model.safetensors.index.json"


class TensorInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]  # relative to the end of the header
    category: TensorCategory

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]


class ShardInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: Path
    header_len: int
    tensors: tuple[TensorInfo, ...]

    @property
    def data_start(self) -> int:
        return 8 + self.header_len

    def find(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(f"{name} not in {self.path.name}")


class CategoryStats(BaseModel):
    tensors: int = 0
    params: int = 0
    bytes: int = 0


class ModelPlan(BaseModel):
    model_dir: Path
    shards: tuple[ShardInfo, ...]

    def iter_tensors(self) -> list[tuple[ShardInfo, TensorInfo]]:
        return [(s, t) for s in self.shards for t in s.tensors]

    def summary(self) -> dict[TensorCategory, CategoryStats]:
        stats: dict[TensorCategory, CategoryStats] = defaultdict(CategoryStats)
        for _, t in self.iter_tensors():
            s = stats[t.category]
            s.tensors += 1
            s.params += t.numel
            s.bytes += t.nbytes
        return dict(stats)

    def largest_tensor(self) -> TensorInfo | None:
        tensors = [t for _, t in self.iter_tensors()]
        return max(tensors, key=lambda t: t.nbytes) if tensors else None

    def ple_shard_indices(self) -> list[int]:
        return sorted(
            i for _, t in self.iter_tensors() if (i := ple_shard_index(t.name)) is not None
        )


def read_safetensors_header(path: Path) -> tuple[int, dict[str, object]]:
    """Read only the JSON header of a safetensors file."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len > _MAX_HEADER_BYTES:
            raise ValueError(f"{path}: header too large ({header_len} bytes)")
        header = json.loads(f.read(header_len))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    return header_len, header


def inspect_shard(path: Path) -> ShardInfo:
    header_len, header = read_safetensors_header(path)
    tensors: list[TensorInfo] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"{path}: malformed entry for {name}")
        dtype = str(meta["dtype"])
        shape = tuple(int(d) for d in meta["shape"])
        start, end = (int(o) for o in meta["data_offsets"])
        info = TensorInfo(
            name=name,
            dtype=dtype,
            shape=shape,
            data_offsets=(start, end),
            category=classify_tensor(name),
        )
        if dtype in DTYPE_BYTES and info.numel * DTYPE_BYTES[dtype] != info.nbytes:
            raise ValueError(f"{path}: size mismatch for {name}")
        tensors.append(info)
    tensors.sort(key=lambda t: t.data_offsets[0])  # on-disk order => sequential reads
    return ShardInfo(path=path, header_len=header_len, tensors=tuple(tensors))


def list_shards(model_dir: Path) -> list[Path]:
    """Shard files in index order (falls back to sorted ``*.safetensors``)."""
    index = model_dir / INDEX_FILE
    if index.exists():
        weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        files = sorted(set(weight_map.values()))
        return [model_dir / f for f in files]
    return sorted(model_dir.glob("*.safetensors"))


def plan_model(model_dir: Path) -> ModelPlan:
    shards = list_shards(model_dir)
    if not shards:
        raise FileNotFoundError(f"no safetensors shards under {model_dir}")
    return ModelPlan(model_dir=model_dir, shards=tuple(inspect_shard(p) for p in shards))
