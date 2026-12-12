"""Schema validation, tensor classification and header-only inspection tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from safetensors.numpy import save_file

from mlx_qwen4_edge.config import (
    SENSITIVE_CATEGORIES,
    CategoryRule,
    QuantManifest,
    QuantPolicy,
    RotationConfig,
    TensorCategory,
    classify_tensor,
)
from mlx_qwen4_edge.inspect_model import INDEX_FILE, plan_model, read_safetensors_header

LM = "model.language_model"

C = TensorCategory


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (f"{LM}.layers.0.mlp.experts.gate_up_proj", C.MOE_ROUTED_EXPERTS),
        (f"{LM}.layers.39.mlp.experts.down_proj", C.MOE_ROUTED_EXPERTS),
        (f"{LM}.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", C.PLE_TABLE),
        (f"{LM}.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight", C.PLE_TABLE),
        # The table lives only in Layer 1 (0-indexed) per the audit §3-3.
        (f"{LM}.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight", C.PLE_PROJ_OTHER),
        (f"{LM}.layers.1.ple.ple_embedding.ngram_heads_offsets", C.PLE_PROJ_OTHER),
        (f"{LM}.layers.1.ple.key_proj.weight", C.PLE_PROJ_OTHER),
        (f"{LM}.layers.5.mlp.gate.weight", C.MOE_ROUTER),
        (f"{LM}.layers.5.mlp.shared_expert.down_proj.weight", C.MOE_SHARED_EXPERT),
        (f"{LM}.layers.5.mlp.shared_expert_gate.weight", C.MOE_SHARED_EXPERT),
        (f"{LM}.layers.5.attn_hyper_connection.input_mix_weight_down", C.HYPER_CONNECTION),
        (f"{LM}.layers.5.mlp_hyper_connection.hc_norm.weight", C.HYPER_CONNECTION),
        (f"{LM}.layers.4.linear_attn.in_proj_qkv.weight", C.LINEAR_ATTN_GDN),
        (f"{LM}.layers.3.self_attn.q_proj.weight", C.SPARSE_ATTN_QSA),
        (f"{LM}.layers.3.self_attn.indexer.index_qk_proj.weight", C.SPARSE_ATTN_QSA),
        (f"{LM}.embed_tokens.weight", C.EMBED_AND_LM_HEAD),
        ("lm_head.weight", C.EMBED_AND_LM_HEAD),
        ("mtp.layers.0.mlp.experts.gate_up_proj", C.MTP),
        ("model.visual.blocks.0.attn.qkv.weight", C.VISION),
        (f"{LM}.layers.0.input_layernorm.weight", C.OTHER),
        (f"{LM}.norm.weight", C.OTHER),
    ],
)
def test_classify_tensor(name: str, expected: TensorCategory) -> None:
    assert classify_tensor(name) == expected


def test_default_policy_matches_p0_1_plan() -> None:
    p = QuantPolicy()
    experts = p.rule_for(C.MOE_ROUTED_EXPERTS)
    assert (experts.action, experts.bits, experts.group_size, experts.rotate) == (
        "quantize",
        3,
        64,
        True,
    )
    ple = p.rule_for(C.PLE_TABLE)
    assert (ple.bits, ple.group_size, ple.rotate) == (3, 64, False)
    assert p.rule_for(C.MOE_ROUTER).action == "keep"
    assert p.rule_for(C.VISION).action == "skip"
    for cat in SENSITIVE_CATEGORIES:
        assert p.rule_for(cat).bits == 8
    assert QuantPolicy.p0_1_default(include_vision=True).rule_for(C.VISION).bits == 8


def test_policy_guardrails() -> None:
    rules = QuantPolicy().rules
    q8 = CategoryRule(action="quantize", bits=8, group_size=64)
    with pytest.raises(ValidationError, match="moe_router"):
        QuantPolicy(rules={**rules, C.MOE_ROUTER: q8})
    rotated_ple = CategoryRule(action="quantize", bits=3, group_size=64, rotate=True)
    with pytest.raises(ValidationError, match="only rotates"):
        QuantPolicy(rules={**rules, C.PLE_TABLE: rotated_ple})
    with pytest.raises(ValidationError, match="missing"):
        QuantPolicy(rules={C.MOE_ROUTER: CategoryRule(action="keep")})
    with pytest.raises(ValidationError):
        CategoryRule(action="quantize", bits=7, group_size=64)
    with pytest.raises(ValidationError):
        CategoryRule(action="keep", bits=8)
    with pytest.raises(ValidationError):
        RotationConfig(hidden_size=2000)


def test_manifest_json_roundtrip() -> None:
    m = QuantManifest(model_id="dummy", policy=QuantPolicy(), rotation=RotationConfig())
    again = QuantManifest.model_validate_json(m.model_dump_json())
    assert again == m


def test_plan_model_reads_headers_only(tmp_path: Path) -> None:
    a = {
        f"{LM}.layers.0.mlp.experts.down_proj": np.zeros((2, 8, 4), np.float32),
        f"{LM}.layers.0.mlp.gate.weight": np.zeros((2, 8), np.float32),
    }
    ple = f"{LM}.layers.1.ple.ple_embedding"
    b = {
        f"{ple}.ngram_embedding.shard_0.weight": np.zeros((5, 128), np.float32),
        f"{ple}.ngram_heads_offsets": np.zeros((16,), np.int64),
    }
    save_file(a, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(b, str(tmp_path / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in a} | {
        k: "model-00002-of-00002.safetensors" for k in b
    }
    (tmp_path / INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))

    plan = plan_model(tmp_path)
    assert [s.path.name for s in plan.shards] == sorted(set(weight_map.values()))
    summary = plan.summary()
    assert summary[C.MOE_ROUTED_EXPERTS].params == 2 * 8 * 4
    assert summary[C.PLE_TABLE].bytes == 5 * 128 * 4
    assert plan.ple_shard_indices() == [0]
    largest = plan.largest_tensor()
    assert largest is not None and largest.shape == (5, 128)
    meta = plan.shards[1].find(f"{ple}.ngram_heads_offsets")
    assert meta.dtype == "I64"

    header_len, header = read_safetensors_header(plan.shards[0].path)
    assert header_len < 1024 and f"{LM}.layers.0.mlp.gate.weight" in header


def test_truncated_header_rejected(tmp_path: Path) -> None:
    p = tmp_path / "bad.safetensors"
    p.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="truncated"):
        read_safetensors_header(p)
