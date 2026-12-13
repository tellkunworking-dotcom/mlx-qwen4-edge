"""Pydantic v2 quantization schemas and the Qwen4-35B-A3B tensor category classifier.

Category names and protection levels follow the header-only audit
(`docs/experiments/001-qwen4-architecture-audit.md` §2) and ADR-002 §4:

* ``moe_routed_experts`` -> WHT local rotation + 3-bit / g64 (P0-1)
* ``ple_table``          -> **unrotated** 3-bit / g64 in P0-1 (Layer 1 ``shard_0..127`` only)
* sensitive layers       -> 8-bit / g64
* ``moe_router``         -> BF16 (kept verbatim, never quantized)
* ``vision``             -> excluded by default
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SUPPORTED_BITS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 8})
SUPPORTED_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})
# mx.hadamard_transform supports 2^k <= 8192 for float32 inputs (m = 1, Sylvester form).
MAX_WHT_DIM_FP32 = 8192


class TensorCategory(StrEnum):
    MOE_ROUTED_EXPERTS = "moe_routed_experts"
    PLE_TABLE = "ple_table"
    MOE_ROUTER = "moe_router"
    EMBED_AND_LM_HEAD = "embed_and_lm_head"
    LINEAR_ATTN_GDN = "linear_attn_gdn"
    SPARSE_ATTN_QSA = "sparse_attn_qsa"
    HYPER_CONNECTION = "hyper_connection"
    MOE_SHARED_EXPERT = "moe_shared_expert"
    PLE_PROJ_OTHER = "ple_proj_other"
    MTP = "mtp"
    VISION = "vision"
    OTHER = "other"  # norms, scalars and anything not covered by the audit


SENSITIVE_CATEGORIES: frozenset[TensorCategory] = frozenset(
    {
        TensorCategory.EMBED_AND_LM_HEAD,
        TensorCategory.LINEAR_ATTN_GDN,
        TensorCategory.SPARSE_ATTN_QSA,
        TensorCategory.HYPER_CONNECTION,
        TensorCategory.MOE_SHARED_EXPERT,
        TensorCategory.PLE_PROJ_OTHER,
    }
)

Action = Literal["quantize", "keep", "skip"]
RotationKind = Literal["none", "wht_in", "wht_mid"]
ScaleDType = Literal["bfloat16", "float16", "float32"]


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# --------------------------------------------------------------------------------------
# Tensor classifier (order matters: mtp/vision prefixes shadow the generic MoE patterns)
# --------------------------------------------------------------------------------------
_PLE_TABLE_RE = re.compile(
    r"(?:^|\.)layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)
# Sub-model prefixes are matched first so that e.g. ``mtp.*.mlp.experts.*`` is not taken
# for a main-model routed expert.
_PREFIX_RULES: tuple[tuple[re.Pattern[str], TensorCategory], ...] = (
    (re.compile(r"(?:^|\.)mtp\."), TensorCategory.MTP),
    (re.compile(r"(?:^|\.)(?:visual|vision_tower|vision_model)\."), TensorCategory.VISION),
)
_RULES: tuple[tuple[re.Pattern[str], TensorCategory], ...] = (
    (re.compile(r"\.ple\."), TensorCategory.PLE_PROJ_OTHER),  # non-table PLE tensors / I64 meta
    (re.compile(r"\.mlp\.experts\."), TensorCategory.MOE_ROUTED_EXPERTS),
    (re.compile(r"\.mlp\.gate\.weight$"), TensorCategory.MOE_ROUTER),
    (re.compile(r"\.mlp\.shared_expert(?:_gate)?\."), TensorCategory.MOE_SHARED_EXPERT),
    (re.compile(r"hyper_connection\."), TensorCategory.HYPER_CONNECTION),
    (re.compile(r"\.linear_attn\."), TensorCategory.LINEAR_ATTN_GDN),
    (re.compile(r"\.self_attn\."), TensorCategory.SPARSE_ATTN_QSA),
    (re.compile(r"(?:embed_tokens\.weight|lm_head\.weight)$"), TensorCategory.EMBED_AND_LM_HEAD),
)


def ple_shard_index(name: str) -> int | None:
    """Return the PLE shard index for a Layer-1 N-gram table tensor, else ``None``."""
    m = _PLE_TABLE_RE.search(name)
    return int(m.group(1)) if m else None


def classify_tensor(name: str) -> TensorCategory:
    """Map an HF tensor name of ``Qwen4-35B-A3B`` onto an audit category."""
    for pattern, category in _PREFIX_RULES:
        if pattern.search(name):
            return category
    if ple_shard_index(name) is not None:
        return TensorCategory.PLE_TABLE
    for pattern, category in _RULES:
        if pattern.search(name):
            return category
    return TensorCategory.OTHER


# --------------------------------------------------------------------------------------
# Policy schemas
# --------------------------------------------------------------------------------------
class CategoryRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Action
    bits: int | None = None
    group_size: int | None = None
    rotate: bool = False

    @model_validator(mode="after")
    def _check(self) -> CategoryRule:
        if self.action == "quantize":
            if self.bits not in SUPPORTED_BITS:
                raise ValueError(f"bits must be one of {sorted(SUPPORTED_BITS)}, got {self.bits}")
            if self.group_size not in SUPPORTED_GROUP_SIZES:
                raise ValueError(
                    f"group_size must be one of {sorted(SUPPORTED_GROUP_SIZES)}, "
                    f"got {self.group_size}"
                )
        elif self.bits is not None or self.group_size is not None or self.rotate:
            raise ValueError(f"action={self.action!r} must not set bits/group_size/rotate")
        return self


def _q(bits: int, group_size: int, rotate: bool = False) -> CategoryRule:
    return CategoryRule(action="quantize", bits=bits, group_size=group_size, rotate=rotate)


def p0_1_rules(
    *,
    group_size: int = 64,
    include_vision: bool = False,
    ple_bits: int = 3,
    ple_group_size: int | None = None,
) -> dict[str, CategoryRule]:
    """Default P0-1 rule table (Plan 001 §1, ADR-002 §4).

    ``ple_bits`` / ``ple_group_size`` (P0-4 PLE comparison, e.g. 2-bit / g128) default to
    3-bit / ``group_size``, i.e. exactly the P0-1 table.
    """
    keep = CategoryRule(action="keep")
    ple_g = group_size if ple_group_size is None else ple_group_size
    rules: dict[str, CategoryRule] = {
        TensorCategory.MOE_ROUTED_EXPERTS: _q(3, group_size, rotate=True),
        TensorCategory.PLE_TABLE: _q(ple_bits, ple_g),  # unrotated (ADR-002 §4)
        TensorCategory.MOE_ROUTER: keep,
        TensorCategory.MTP: _q(8, group_size),
        TensorCategory.VISION: _q(8, group_size) if include_vision else CategoryRule(action="skip"),
        TensorCategory.OTHER: keep,
    }
    for cat in SENSITIVE_CATEGORIES:
        rules[cat] = _q(8, group_size)
    return rules


class QuantPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: dict[TensorCategory, CategoryRule] = Field(
        default_factory=lambda: {TensorCategory(k): v for k, v in p0_1_rules().items()}
    )
    scale_dtype: ScaleDType = "bfloat16"

    @classmethod
    def p0_1_default(
        cls,
        *,
        group_size: int = 64,
        include_vision: bool = False,
        ple_bits: int = 3,
        ple_group_size: int | None = None,
    ) -> QuantPolicy:
        rules = p0_1_rules(
            group_size=group_size,
            include_vision=include_vision,
            ple_bits=ple_bits,
            ple_group_size=ple_group_size,
        )
        return cls(rules={TensorCategory(k): v for k, v in rules.items()})

    @model_validator(mode="after")
    def _check(self) -> QuantPolicy:
        missing = set(TensorCategory) - set(self.rules)
        if missing:
            raise ValueError(f"policy is missing rules for {sorted(missing)}")
        if self.rules[TensorCategory.MOE_ROUTER].action != "keep":
            raise ValueError("moe_router must be kept in BF16 (routing-collapse guardrail)")
        for cat, rule in self.rules.items():
            if rule.rotate and cat != TensorCategory.MOE_ROUTED_EXPERTS:
                raise ValueError(f"P0-1 only rotates moe_routed_experts; {cat} has rotate=True")
        return self

    def rule_for(self, category: TensorCategory) -> CategoryRule:
        return self.rules[category]


class RotationConfig(BaseModel):
    """Local exact rotation inside the MoE block (math-foundations §1-3)."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["wht"] = "wht"
    hidden_size: int = 2048  # R_in in O(hidden_size): gate_proj / up_proj input axis
    moe_intermediate_size: int = 512  # R_mid in O(moe_intermediate_size): down_proj input axis
    ple_rotation: Literal["none"] = "none"  # P0-1: PLE stays unrotated (ADR-002 §4)

    @field_validator("hidden_size", "moe_intermediate_size")
    @classmethod
    def _pow2(cls, v: int) -> int:
        if not is_power_of_two(v) or v > MAX_WHT_DIM_FP32:
            raise ValueError(f"WHT dimension must be a power of two <= {MAX_WHT_DIM_FP32}: {v}")
        return v


class TensorQuantRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_name: str
    source_shard: str
    category: TensorCategory
    action: Action
    source_shape: list[int]
    source_dtype: str
    bits: int | None = None
    group_size: int | None = None
    rotation: RotationKind = "none"
    outputs: dict[str, str] = Field(default_factory=dict)  # output key -> output shard file
    note: str | None = None
    # P0-4: distinct bit widths actually emitted when an allocation.json drove this record
    # (tiered buckets and/or uniform outputs at a non-policy width); None = policy ``bits``.
    bucket_bits: list[int] | None = None


class QuantManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format_version: Literal[1] = 1
    model_id: str
    policy: QuantPolicy
    rotation: RotationConfig
    records: list[TensorQuantRecord] = Field(default_factory=list)
    peak_rss_bytes: int | None = None

    def records_for(self, category: TensorCategory) -> list[TensorQuantRecord]:
        return [r for r in self.records if r.category == category]
