"""HF single-shard streaming: purge-after-convert, atomic resume and disk guard (network-free)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from conftest import DummyQwen4
from huggingface_hub.errors import EntryNotFoundError

from mlx_qwen4_edge.cli import build_parser
from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, RotationConfig, TensorQuantRecord
from mlx_qwen4_edge.inspect_model import INDEX_FILE, ShardInfo, list_shards
from mlx_qwen4_edge.quant import convert_hf_model, convert_model, pipeline, verify_output
from mlx_qwen4_edge.runtime import load_quantized_weights
from mlx_qwen4_edge.streaming import (
    GIB,
    DiskGuard,
    DiskGuardError,
    RSSGuard,
    ShardedSafetensorsWriter,
    atomic_write_text,
    cleanup_tmp_files,
    purge_download,
    tmp_path_for,
)

REPO = "dummy/Qwen4-tiny"
MAX_SHARD = 64 * 1024  # forces several output files per input shard


class FakeHub:
    """Serves files of a local dir like ``hf_hub_download``: snapshots/<f> -> blobs/<f>.blob."""

    def __init__(self, repo_dir: Path) -> None:
        self.repo_dir = repo_dir
        self.calls: list[str] = []
        self.returned: list[Path] = []
        self.blob_roots: set[Path] = set()
        self.fail_on: str | None = None

    def live_blobs(self) -> list[Path]:
        return [b for root in self.blob_roots for b in root.rglob("*.blob")]

    def __call__(self, repo_id: str, filename: str, revision: str | None, cache: Path) -> Path:
        assert repo_id == REPO and revision == "abc123"
        self.calls.append(filename)
        if filename.endswith(".safetensors"):
            # Invariant: no other original shard payload may still be on disk.
            assert self.live_blobs() == [], f"original shard left behind before {filename}"
        src = self.repo_dir / filename
        if not src.exists():
            raise EntryNotFoundError(f"{filename} not in {repo_id}")
        blobs, snap = cache / "blobs", cache / "snapshots" / revision
        blobs.mkdir(parents=True, exist_ok=True)
        snap.mkdir(parents=True, exist_ok=True)
        self.blob_roots.add(blobs)
        blob = blobs / f"{filename}.blob"
        shutil.copyfile(src, blob)
        link = snap / filename
        link.symlink_to(os.path.relpath(blob, snap))
        self.returned.append(link)
        return link


def _rotation(m: DummyQwen4) -> RotationConfig:
    return RotationConfig(hidden_size=m.hidden, moe_intermediate_size=m.moe_intermediate)


def _hf(
    m: DummyQwen4,
    out: Path,
    hub: FakeHub,
    *,
    resume: bool = True,
    disk_guard: DiskGuard | None = None,
    max_shard_bytes: int = MAX_SHARD,
) -> QuantManifest:
    return convert_hf_model(
        REPO,
        out,
        revision="abc123",
        policy=QuantPolicy.p0_1_default(group_size=32),
        rotation=_rotation(m),
        disk_guard=disk_guard,
        max_shard_bytes=max_shard_bytes,
        resume=resume,
        download=hub,
    )


def _shards(m: DummyQwen4) -> list[str]:
    return [p.name for p in list_shards(m.path)]


def _assert_same_as_local(m: DummyQwen4, out: Path, hf_manifest: QuantManifest, tmp: Path) -> None:
    local_out = tmp / "local"
    local = convert_model(
        m.path,
        local_out,
        policy=QuantPolicy.p0_1_default(group_size=32),
        rotation=_rotation(m),
        max_shard_bytes=MAX_SHARD,
    )

    def strip(man: QuantManifest) -> list[dict[str, Any]]:
        return [
            r.model_dump(exclude={"outputs"}) | {"keys": sorted(r.outputs)} for r in man.records
        ]

    assert strip(hf_manifest) == strip(local)
    a, b = load_quantized_weights(out), load_quantized_weights(local_out)
    assert sorted(a) == sorted(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and mx.array_equal(a[k], b[k]).item(), k


@pytest.fixture
def repo(dummy_qwen4: DummyQwen4) -> DummyQwen4:
    (dummy_qwen4.path / "config.json").write_text(json.dumps({"model_type": "qwen4_tiny"}))
    return dummy_qwen4


def test_single_shard_download_convert_purge(repo: DummyQwen4, tmp_path: Path) -> None:
    hub = FakeHub(repo.path)
    out = tmp_path / "q"
    manifest = _hf(repo, out, hub)

    shard_calls = [c for c in hub.calls if c.endswith(".safetensors")]
    assert shard_calls == _shards(repo)  # each shard fetched exactly once, in order
    assert hub.live_blobs() == []  # every blobs/ payload purged, not only the symlink
    assert all(not p.exists() and not p.is_symlink() for p in hub.returned)
    assert not (out / pipeline.STAGE_DIR).exists()
    assert (out / "config.json").exists() and (out / pipeline.SOURCE_INDEX_FILE).exists()
    assert "tokenizer.json" in hub.calls and not (out / "tokenizer.json").exists()  # optional
    assert not list(out.glob(".*tmp*"))

    assert verify_output(out) == []
    outputs = {f for r in manifest.records for f in r.outputs.values()}
    assert all(f.startswith("q-model-") for f in outputs)
    assert set(json.loads((out / INDEX_FILE).read_text())["weight_map"].values()) == outputs
    assert 0 < (manifest.peak_rss_bytes or 0) < 14 * GIB
    _assert_same_as_local(repo, out, manifest, tmp_path)


def test_resume_after_interrupt_skips_completed_shard(
    repo: DummyQwen4, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _shards(repo)
    out = tmp_path / "q"
    real_convert = pipeline._convert_shard

    def crashing(
        shard: ShardInfo,
        policy: QuantPolicy,
        rotation: RotationConfig,
        guard: RSSGuard,
        writer: ShardedSafetensorsWriter,
    ) -> list[TensorQuantRecord]:
        if shard.path.name == second:
            # Leave behind what a real crash could: a committed partial output + a tmp file.
            writer.add("partial", mx.zeros((4,)))
            writer.flush()
            (out / f".{pipeline._output_prefix(second)}-00009.tmp.safetensors").write_bytes(b"x")
            raise RuntimeError("simulated crash in shard 2")
        return real_convert(shard, policy, rotation, guard, writer)

    hub = FakeHub(repo.path)
    monkeypatch.setattr(pipeline, "_convert_shard", crashing)
    with pytest.raises(RuntimeError, match="simulated"):
        _hf(repo, out, hub)
    assert hub.live_blobs() == []  # purged in `finally` even though conversion raised
    progress = pipeline.HFProgress.model_validate_json((out / pipeline.PROGRESS_FILE).read_text())
    assert list(progress.completed) == [first]
    assert verify_output(out) == []  # boundary state is self-consistent (shard 1 only)
    (out / pipeline.STAGE_DIR).mkdir()
    (out / pipeline.STAGE_DIR / "leftover.blob").write_bytes(b"4GB pretend")

    monkeypatch.setattr(pipeline, "_convert_shard", real_convert)
    hub2 = FakeHub(repo.path)
    manifest = _hf(repo, out, hub2, resume=True)
    assert [c for c in hub2.calls if c.endswith(".safetensors")] == [second]  # shard 1 skipped
    assert pipeline.SOURCE_INDEX_FILE not in hub2.calls and INDEX_FILE not in hub2.calls
    assert not list(out.glob(".*tmp*")) and not (out / pipeline.STAGE_DIR).exists()
    assert verify_output(out) == []
    assert "partial" not in load_quantized_weights(out)  # stale partial output removed
    _assert_same_as_local(repo, out, manifest, tmp_path)


def test_resume_reconverts_shard_with_corrupt_output(repo: DummyQwen4, tmp_path: Path) -> None:
    out = tmp_path / "q"
    _hf(repo, out, FakeHub(repo.path))
    first = _shards(repo)[0]
    victim = sorted(out.glob(f"{pipeline._output_prefix(first)}-*.safetensors"))[0]
    victim.write_bytes(b"\x00" * 4)  # truncated header -> must not be trusted
    hub = FakeHub(repo.path)
    _hf(repo, out, hub, resume=True)
    assert [c for c in hub.calls if c.endswith(".safetensors")] == [first]
    assert verify_output(out) == []


def test_resume_rejects_policy_mismatch(repo: DummyQwen4, tmp_path: Path) -> None:
    out = tmp_path / "q"
    _hf(repo, out, FakeHub(repo.path))
    with pytest.raises(ValueError, match="different"):
        _hf(repo, out, FakeHub(repo.path), max_shard_bytes=2 * MAX_SHARD)


def test_disk_guard_blocks_before_any_download(repo: DummyQwen4, tmp_path: Path) -> None:
    hub = FakeHub(repo.path)
    low = DiskGuard(min_free_bytes=int(15 * GIB), usage_reader=lambda _: int(14.9 * GIB))
    with pytest.raises(DiskGuardError, match="Gate 2"):
        _hf(repo, tmp_path / "q", hub, disk_guard=low)
    assert hub.calls == []


def test_disk_guard_stops_mid_run_before_next_shard(repo: DummyQwen4, tmp_path: Path) -> None:
    first, second = _shards(repo)
    seen: list[Path] = []

    def reader(p: Path) -> int:  # call 1: start, 2: before shard 1, 3: before shard 2
        seen.append(p)
        return 100 * GIB if len(seen) <= 2 else 1 * GIB

    hub = FakeHub(repo.path)
    with pytest.raises(DiskGuardError):
        _hf(repo, tmp_path / "q", hub, disk_guard=DiskGuard(usage_reader=reader))
    assert [c for c in hub.calls if c.endswith(".safetensors")] == [first]  # shard 2 suppressed
    assert second not in hub.calls and hub.live_blobs() == []
    assert seen[0] == tmp_path  # out_dir did not exist yet -> nearest existing ancestor


def test_atomic_helpers_and_purge(tmp_path: Path) -> None:
    assert tmp_path_for(tmp_path / "a.safetensors").name == ".a.tmp.safetensors"
    assert tmp_path_for(tmp_path / "manifest.json").name == ".manifest.json.tmp"
    atomic_write_text(tmp_path / "manifest.json", "{}")
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]
    (tmp_path / ".x.tmp.safetensors").write_bytes(b"")
    (tmp_path / ".hidden").write_bytes(b"")  # not a tmp file: kept
    assert [p.name for p in cleanup_tmp_files(tmp_path)] == [".x.tmp.safetensors"]
    assert (tmp_path / ".hidden").exists()

    blob = tmp_path / "blobs" / "sha"
    blob.parent.mkdir()
    blob.write_bytes(b"payload")
    link = tmp_path / "snap.safetensors"
    link.symlink_to(blob)
    purge_download(link)
    assert not link.is_symlink() and not blob.exists()


def test_cli_quantize_hf_options() -> None:
    args = build_parser().parse_args(
        ["quantize-hf", REPO, "/tmp/o", "--revision", "r1", "--no-resume", "--min-free-gib", "20"]
    )
    assert (args.repo_id, args.revision, args.resume, args.min_free_gib) == (REPO, "r1", False, 20)
    args = build_parser().parse_args(["quantize-hf", REPO, "/tmp/o"])
    assert args.resume is True and args.min_free_gib == 15.0
    old = build_parser().parse_args(["quantize", "/m", "/o", "--group-size", "32"])
    assert old.group_size == 32 and old.func.__name__ == "_cmd_quantize"
