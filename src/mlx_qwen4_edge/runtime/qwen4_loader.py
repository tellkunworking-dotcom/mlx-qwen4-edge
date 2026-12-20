"""Mac loader for quantized ``Qwen4-35B-A3B`` on the pinned ``mlx-lm`` ``qwen4_exp`` model.

Two layers, so CT 109 (``--extra cpu``, no ``mlx-lm``) can import and test everything:

* **Pure helpers** (no ``mlx_lm``): key remapping, weight-file / tokenizer resolution,
  per-module quantization inference, and the ``RotatedSwitchGLU`` module itself (the
  ``mlx_lm`` sort helpers are injected).
* **Mac entry points** (``build_rotated_switch_glu`` / ``load_qwen4_model`` /
  ``load_qwen4_tokenizer``): ``mlx_lm`` / ``transformers`` / ``huggingface_hub`` are imported
  lazily inside the functions. ``load_qwen4_model`` refuses to run without Metal so a full
  35B load can never be triggered on CT 109 (AGENTS.md §3 Memory).

Rotated MoE forward (math-foundations §1-3, ADR-002 §2), per token with Top-K experts:
``x~ = x R_in`` once -> ``h_k = SwiGLU(x~ W'_gate,k^T, x~ W'_up,k^T)`` -> ``h~_k = h_k R_mid``
-> ``y_k = h~_k W'_down,k^T``. Since ``W' = W R`` and ``R^T R = I`` this equals the
unrotated expert MLP before quantization; attention stays on MLX standard SDPA.
"""

from __future__ import annotations

import gc
import importlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import psutil

from mlx_qwen4_edge.rotation.hadamard import rotate_activation
from mlx_qwen4_edge.runtime.kv_quant import (
    DEFAULT_KV_GROUP_SIZE,
    patch_sparse_quant_kv,
    validate_kv_mode,
)
from mlx_qwen4_edge.runtime.tiered_moe import (
    QuantizedBucketLinear,
    TieredBucketSwitchLinear,
    tiered_specs_from_weights,
)

logger = logging.getLogger(__name__)

GIB = 1024**3
EXPERTS_KEY = ".mlp.experts."
SWITCH_KEY = ".mlp.switch_mlp."
MTP_PREFIXES = ("mtp.", "model.mtp.")
INDEX_FILE = "model.safetensors.index.json"
MTP_SHARD = "model-mtp.safetensors"
TOKENIZER_COMPAT_DIR = "tokenizer-compat"
HF_WEIGHT_PATTERNS = ["*.safetensors", "*.bin", "*.pt", "*.gguf"]
DEFAULT_TOKENIZER_REPO = "Qwen/Qwen4-35B-A3B"
SORT_THRESHOLD = 64  # mlx-lm SwitchGLU: sort tokens by expert when indices.size >= 64
SUPPORTED_BITS = (2, 3, 4, 5, 6, 8)
SUPPORTED_GROUP_SIZES = (32, 64, 128)  # MLX affine quantization

GatherSort = Callable[[mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]
ScatterUnsort = Callable[..., mx.array]


# --------------------------------------------------------------------------------------
# Pure helpers (CT 109 testable)
# --------------------------------------------------------------------------------------
def remap_expert_keys(weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
    """``*.mlp.experts.*`` -> ``*.mlp.switch_mlp.*`` (mlx-lm layout); MTP keys untouched."""
    out: dict[str, mx.array] = {}
    for key, value in weights.items():
        new = key
        if EXPERTS_KEY in key and not key.startswith(MTP_PREFIXES):
            new = key.replace(EXPERTS_KEY, SWITCH_KEY)
        if new in out:
            raise ValueError(f"key collision after expert remap: {key!r} -> {new!r}")
        out[new] = value
    return out


def resolve_tokenizer_dir(root: Path) -> Path:
    """Prefer ``root/tokenizer-compat`` (standard ``AutoTokenizer``, no remote code)."""
    compat = root / TOKENIZER_COMPAT_DIR
    return compat if compat.is_dir() else root


def has_local_tokenizer(root: Path) -> bool:
    return (root / TOKENIZER_COMPAT_DIR).is_dir() or (root / "tokenizer.json").is_file()


def list_weight_files(model_path: Path) -> list[Path]:
    """Index shards first; else ``model-*.safetensors`` without ``model-mtp.safetensors``."""
    index = model_path / INDEX_FILE
    if index.is_file():
        weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        files = [model_path / f for f in sorted(set(weight_map.values()))]
    else:
        files = sorted(p for p in model_path.glob("model-*.safetensors") if p.name != MTP_SHARD)
    if not files:
        raise FileNotFoundError(f"no model safetensors under {model_path}")
    return files


def infer_quant_config(
    path: str, in_dims: int, weights: Mapping[str, mx.array]
) -> dict[str, int] | None:
    """Recover ``{bits, group_size}`` of module ``path`` from its packed tensors (or ``None``).

    Affine packing stores ``weight [..., out, in*bits/32]`` (uint32) and
    ``scales [..., out, in/group_size]``, so both are exact integer ratios of ``in_dims``.
    Handles mixed precision (e.g. 3-bit experts + 8-bit attention) without a config table.
    """
    scales = weights.get(f"{path}.scales")
    if scales is None:
        return None
    packed_cols = int(weights[f"{path}.weight"].shape[-1])
    n_groups = int(scales.shape[-1])
    if in_dims % n_groups or (packed_cols * 32) % in_dims:
        raise ValueError(f"{path}: in_dims={in_dims} inconsistent with packed tensors")
    bits, group_size = packed_cols * 32 // in_dims, in_dims // n_groups
    if bits not in SUPPORTED_BITS or group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"{path}: inferred unsupported bits={bits} / group_size={group_size}")
    return {"bits": bits, "group_size": group_size}


def quantize_like_weights(model: nn.Module, weights: Mapping[str, mx.array]) -> dict[str, int]:
    """``nn.quantize`` exactly the modules that have ``.scales`` in ``weights``.

    Returns counts per ``"<bits>bit/g<group_size>"`` (``quant_module_counts``).
    """
    counts: dict[str, int] = {}

    def predicate(path: str, module: nn.Module) -> dict[str, int] | bool:
        if isinstance(module, (TieredBucketSwitchLinear, QuantizedBucketLinear)):
            return False  # already quantized buckets (patch_tiered_moe)
        weight = getattr(module, "weight", None)
        if weight is None:
            return False
        cfg = infer_quant_config(path, int(weight.shape[-1]), weights)
        if cfg is None:
            return False
        tag = f"{cfg['bits']}bit/g{cfg['group_size']}"
        counts[tag] = counts.get(tag, 0) + 1
        return cfg

    nn.quantize(model, class_predicate=predicate)
    return dict(sorted(counts.items()))


def patch_tiered_moe(
    model: nn.Module, weights: Mapping[str, mx.array], *, fused_metal: bool = True
) -> dict[str, int]:
    """Swap every projection that has ``<path>.bucket_id`` in ``weights`` for a
    ``TieredBucketSwitchLinear`` (bits / group size / bucket sizes inferred from the bucket
    tensors, ``d_in`` from the module being replaced). Uniform projections are untouched.
    ``fused_metal`` enables the P2-1 fused Metal Decode kernel (auto-fallback elsewhere).

    Returns counts per ``"<b1>+<b2>..bit/g<g>"`` (``tiered_module_counts``).
    """
    stems = sorted(k.removesuffix(".bucket_id") for k in weights if k.endswith(".bucket_id"))
    if not stems:
        return {}
    modules = dict(model.named_modules())
    counts: dict[str, int] = {}
    for stem in stems:
        parent_path, _, attr = stem.rpartition(".")
        parent = modules.get(parent_path)
        old = parent.get(attr) if parent is not None else None
        if parent is None or old is None:
            raise ValueError(f"tiered tensors for {stem} but no such module in the model")
        weight = getattr(old, "weight", None)
        if weight is None:
            raise ValueError(f"{stem}: cannot infer input dims from {type(old).__name__}")
        input_dims = int(weight.shape[-1])
        specs, n, d_out, sd = tiered_specs_from_weights(stem, input_dims, weights)
        if tuple(weight.shape[:-1]) != (n, d_out):
            raise ValueError(f"{stem}: module shape {tuple(weight.shape)} vs tiered [{n}, {d_out}]")
        parent[attr] = TieredBucketSwitchLinear(
            input_dims, d_out, n, specs, sd, use_fused_metal=fused_metal
        )
        groups = sorted({g for _, g in specs.values()})
        tag = "+".join(str(b) for b in sorted(specs)) + "bit/g" + "+".join(map(str, groups))
        counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items()))


class RotatedSwitchGLU(nn.Module):
    """Drop-in for mlx-lm ``SwitchGLU`` on WHT-rotated expert weights.

    Keeps the wrapped ``gate_proj`` / ``up_proj`` / ``down_proj`` (same parameter paths, so
    ``load_weights`` still matches) and the standard prefill path: ``_gather_sort`` ->
    ``sorted_indices=True`` ``gather_qmm`` -> ``_scatter_unsort``. Adds ``R_in`` once at the
    entry (shared by all Top-K experts) and ``R_mid`` right after SwiGLU.
    """

    def __init__(
        self, base: Any, *, gather_sort: GatherSort, scatter_unsort: ScatterUnsort
    ) -> None:
        super().__init__()
        # Duck-typed SwitchGLU: (Quantized)SwitchLinear projections + SwiGLU(x_up, x_gate).
        self.gate_proj: Any = base.gate_proj
        self.up_proj: Any = base.up_proj
        self.down_proj: Any = base.down_proj
        self.activation: Any = base.activation
        self._gather_sort = gather_sort
        self._scatter_unsort = scatter_unsort

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = rotate_activation(x)  # R_in, once per token
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= SORT_THRESHOLD
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = self._gather_sort(x, indices)
        if self.training:
            idx = mx.stop_gradient(idx)
        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        h = rotate_activation(self.activation(x_up, x_gate))  # R_mid
        y = self.down_proj(h, idx, sorted_indices=do_sort)
        if do_sort:
            y = self._scatter_unsort(y, inv_order, indices.shape)
        return y.squeeze(-2)


def patch_rotated_moe(model: nn.Module, wrap: Callable[[nn.Module], nn.Module]) -> int:
    """Replace every ``<...>.mlp.switch_mlp`` with ``wrap(switch_mlp)``; return the count."""
    patched = 0
    for name, module in model.named_modules():
        if (name == "mlp" or name.endswith(".mlp")) and "switch_mlp" in module:
            module.switch_mlp = wrap(module["switch_mlp"])
            patched += 1
    return patched


def apply_lora_adapter(
    model: nn.Module, adapter_path: Path, *, merge: bool = True
) -> dict[str, Any]:
    """Attach + strictly load a P3-3 LoRA adapter, then (default) merge it into the base.

    The ``LoRAConfig`` (targets / rank / alpha / layers) comes from the adapter's own
    safetensors metadata. ``merge=True`` folds every wrapper into its (quantized) base so
    decode speed is unchanged (Gate 1 Guard 1); ``merge=False`` keeps the toggleable
    ``FrozenLoRALinear`` wrappers (A/B evaluation, ``lora_disabled``).
    """
    from mlx_qwen4_edge.training.lora import (  # lazy: keeps runtime <-> training acyclic
        attach_qwen4_lora,
        load_lora_adapters,
        merge_lora_into_quantized,
        read_adapter_config,
    )

    adapter_path = Path(adapter_path)
    cfg = read_adapter_config(adapter_path)
    attach = attach_qwen4_lora(model, cfg)
    loaded = load_lora_adapters(model, adapter_path)
    info: dict[str, Any] = {
        "adapter_path": str(adapter_path),
        "adapter_tensors": loaded["loaded_tensors"],
        "adapter_mib": attach["trainable_mib"],
        "adapter_merged": merge,
    }
    if merge:
        info["merge"] = merge_lora_into_quantized(model)
    return info


def expected_moe_layers(config: Mapping[str, Any]) -> int | None:
    text = config.get("text_config", config)
    n = text.get("num_hidden_layers", config.get("num_hidden_layers"))
    return int(n) if n is not None else None


# --------------------------------------------------------------------------------------
# Mac entry points (lazy mlx_lm / transformers / huggingface_hub imports)
# --------------------------------------------------------------------------------------
def _switch_layers_module() -> Any:
    for name in ("mlx_lm.models.switch_layers", "mlx_lm.layers.moe"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("mlx-lm SwitchGLU helpers not found; install the `mac` extra")


def build_rotated_switch_glu(base_switch_glu: nn.Module) -> RotatedSwitchGLU:
    """Wrap an mlx-lm ``SwitchGLU`` with online ``R_in`` / ``R_mid`` (Mac only)."""
    sl = _switch_layers_module()
    return RotatedSwitchGLU(
        base_switch_glu, gather_sort=sl._gather_sort, scatter_unsort=sl._scatter_unsort
    )


def load_qwen4_model(
    model_path: Path,
    *,
    rotated: bool = False,
    require_metal: bool = True,
    fused_metal: bool = True,
    kv_bits: int | Literal["auto"] | None = None,
    kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
    adapter_path: Path | None = None,
    merge_adapter: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a quantized Qwen4 checkpoint into ``qwen4_exp.Model`` (``strict=True``).

    ``adapter_path`` (P3-3) applies a trained LoRA adapter via ``apply_lora_adapter``;
    ``merge_adapter=True`` (default) folds it into the 8-bit / BF16 bases (zero decode
    overhead), ``False`` keeps the wrappers. ``None`` leaves the model untouched.

    ``rotated=True`` swaps every layer's ``mlp.switch_mlp`` for ``RotatedSwitchGLU``
    (required for WHT-converted checkpoints such as E1; never for B0).
    ``fused_metal=False`` disables the P2-1 fused mixed-bit Decode kernel (A/B baseline);
    it only affects tiered checkpoints (E3b): uniform B0 / E1 / E2 are unchanged.
    ``kv_bits in (4, 8)`` enables the P2-2 QSA-sparse quantized KV cache (``cache[0]`` only,
    Indexer stays BF16) via ``model.make_cache``; ``None`` (default) leaves the model as is.
    ``kv_bits="auto"`` (P3-1) wraps the QSA layers but keeps the BF16 ``make_cache``; build
    per-request caches with ``kv_quant.make_adaptive_kv_cache``.
    """
    validate_kv_mode(kv_bits, kv_group_size)  # fail before the 35B load
    if adapter_path is not None and not Path(adapter_path).is_file():
        raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
    if require_metal and not mx.metal.is_available():
        raise RuntimeError("load_qwen4_model is Mac-only (Metal unavailable; CT 109 guard)")
    from mlx_lm.models import qwen4_exp  # type: ignore[import-not-found]
    from mlx_lm.utils import load_config  # type: ignore[import-not-found]

    model_path = Path(model_path)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    config = load_config(model_path)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))

    weights: dict[str, mx.array] = {}
    for f in list_weight_files(model_path):
        loaded = mx.load(str(f))
        assert isinstance(loaded, dict)
        weights.update(loaded)
    weights = remap_expert_keys(weights)
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    # P0-4 mixed-bit (no-op for E1/E2/B0); P2-1 fused Metal Decode toggle
    tiered_counts = patch_tiered_moe(model, weights, fused_metal=fused_metal)
    quant_counts = quantize_like_weights(model, weights)
    model.load_weights(list(weights.items()), strict=True)
    del weights

    patched = 0
    if rotated:
        patched = patch_rotated_moe(model, build_rotated_switch_glu)
        expected = expected_moe_layers(config)
        if patched == 0 or (expected is not None and patched != expected):
            raise RuntimeError(f"rotated: patched {patched} MoE layers, expected {expected}")
    model.eval()
    # P2-2: after strict load (wrapping re-parents self_attn params); no-op for kv_bits=None
    patch_sparse_quant_kv(model, kv_bits=kv_bits, kv_group_size=kv_group_size)
    adapter_info: dict[str, Any] = {}
    if adapter_path is not None:  # P3-3: attach + load (+ merge) before the final eval / gc
        adapter_info = apply_lora_adapter(model, adapter_path, merge=merge_adapter)
        model.eval()
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()

    meta: dict[str, Any] = {
        "load_sec": round(time.perf_counter() - t0, 3),
        "rotated": rotated,
        "fused_metal": fused_metal,
        "patched_moe_layers": patched,
        "quant_module_counts": quant_counts,
        "tiered_module_counts": tiered_counts,
        "kv_bits": kv_bits,
        "kv_group_size": kv_group_size if kv_bits is not None else None,
        "sparse_kv_patched": kv_bits is not None,
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "adapter_merged": bool(adapter_path is not None and merge_adapter),
        "adapter": adapter_info or None,
        "active_mem_gib": mx.get_active_memory() / GIB,
        "peak_load_mem_gib": mx.get_peak_memory() / GIB,
        "process_rss_gib": psutil.Process().memory_info().rss / GIB,
    }
    logger.info("loaded %s: %s", model_path, meta)
    return model, meta


def load_qwen4_tokenizer(model_path: Path, *, fallback_repo: str = DEFAULT_TOKENIZER_REPO) -> Any:
    """Standard ``AutoTokenizer`` from local ``tokenizer-compat/`` / ``tokenizer.json``.

    Otherwise downloads tokenizer files only (no weights) from ``fallback_repo``.
    """
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    root = Path(model_path)
    if not has_local_tokenizer(root):
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(fallback_repo, ignore_patterns=HF_WEIGHT_PATTERNS))
    return AutoTokenizer.from_pretrained(str(resolve_tokenizer_dir(root)))
