"""Frozen-E3b BF16 LoRA + Probe-1-safe checkpointed forward for Qwen4 (P3-2 / Plan 003).

Default targets (``rank = 8``): 30 GDN ``linear_attn.{in_proj_qkv, out_proj}`` + 40
``mlp.shared_expert.{gate,up,down}_proj`` + 40 ``mlp.gate`` routers = 220 modules /
440 tensors / ``7.13M`` params / ``13.59 MiB``. Routed experts stay frozen (Non-Goal).

``forward_hidden_checkpointed`` encapsulates the two MLX constraints found by Probe 1:

* **A**: layer checkpointing uses ``nn.utils.checkpoint(layer, fn)``. Bare
  ``mx.checkpoint`` treats module parameters as constants and silently drops LoRA grads.
* **B**: Layer 1 PLE gathers on the integer ``ids``. ``ids`` and ``mask`` are therefore
  closed over inside ``_run_layer`` and never passed as checkpoint arguments (else
  ``[gather] Cannot calculate VJP with respect to indices``).

Zero ``mlx_lm`` imports at module level (the causal-mask helper is imported lazily).
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint as module_checkpoint
from mlx.utils import tree_flatten
from pydantic import BaseModel, ConfigDict, Field

ADAPTER_FORMAT = "mlx-qwen4-edge-lora-v1"
LORA_KEYS = ("lora_a", "lora_b")
_RESERVED_META = ("format", "config")


class LoRAConfig(BaseModel):
    """LoRA placement / init. ``init_b_std = 0`` (production) makes step 0 an exact no-op."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(default=8, ge=1)
    alpha: float = 16.0
    target_gdn: bool = True
    target_shared_expert: bool = True
    target_router: bool = True
    layer_indices: list[int] | None = None
    init_b_std: float = Field(default=0.0, ge=0.0)


def _linear_dims(base: nn.Module) -> tuple[int, int]:
    """``(in_dims, out_dims)`` of a ``nn.Linear`` / ``nn.QuantizedLinear``."""
    weight = base["weight"]
    if isinstance(base, nn.QuantizedLinear):
        return weight.shape[-1] * 32 // base.bits, weight.shape[0]
    if isinstance(base, nn.Linear):
        return weight.shape[1], weight.shape[0]
    raise TypeError(f"LoRA target must be nn.Linear / nn.QuantizedLinear, got {type(base)!r}")


class FrozenLoRALinear(nn.Module):
    """``y = base(x) + scale * (x @ A) @ B`` around a frozen (quantized) linear.

    ``lora_a [in, r]`` ~ U(+-1/sqrt(in)), ``lora_b [r, out]`` = 0 (or N(0, init_b_std)),
    both BF16. With ``enabled = False`` the call is exactly ``base(x)`` (no LoRA compute),
    which gives the frozen reference policy for the P3-3 KL term without a second model.
    """

    def __init__(self, base: nn.Module, *, rank: int, alpha: float, init_b_std: float = 0.0):
        super().__init__()
        in_dims, out_dims = _linear_dims(base)
        base.freeze()
        self.base = base
        bound = 1.0 / math.sqrt(in_dims)
        self.lora_a = mx.random.uniform(-bound, bound, (in_dims, rank)).astype(mx.bfloat16)
        if init_b_std > 0.0:
            self.lora_b = (init_b_std * mx.random.normal((rank, out_dims))).astype(mx.bfloat16)
        else:
            self.lora_b = mx.zeros((rank, out_dims), dtype=mx.bfloat16)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.enabled = True

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if not self.enabled:
            return y
        z = (x @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(y.dtype)


def _lora_modules(model: nn.Module) -> list[tuple[str, FrozenLoRALinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, FrozenLoRALinear)]


def _layer_targets(layer: Any, cfg: LoRAConfig) -> list[tuple[nn.Module, str]]:
    """``(parent, attr)`` LoRA targets of one decoder layer."""
    out: list[tuple[nn.Module, str]] = []
    if cfg.target_gdn and getattr(layer, "layer_type", None) == "linear_attention":
        out += [(layer.linear_attn, a) for a in ("in_proj_qkv", "out_proj")]
    if cfg.target_shared_expert:
        out += [(layer.mlp.shared_expert, a) for a in ("gate_proj", "up_proj", "down_proj")]
    if cfg.target_router:
        out.append((layer.mlp, "gate"))
    return out


def lora_summary(model: nn.Module) -> dict[str, Any]:
    mods = _lora_modules(model)
    trainable: list[tuple[str, mx.array]] = tree_flatten(model.trainable_parameters())  # type: ignore[assignment]
    return {
        "rank": mods[0][1].rank if mods else 0,
        "alpha": mods[0][1].alpha if mods else 0.0,
        "wrapped_modules": len(mods),
        "trainable_tensors": len(trainable),
        "trainable_params": sum(int(a.size) for _, a in trainable),
        "trainable_mib": sum(int(a.nbytes) for _, a in trainable) / 2**20,
    }


def attach_qwen4_lora(model: nn.Module, config: LoRAConfig | None = None) -> dict[str, Any]:
    """Freeze ``model`` and wrap the configured targets in ``FrozenLoRALinear`` (in place)."""
    cfg = config or LoRAConfig()
    qwen: Any = model  # qwen4_exp attribute tree (Ground Truth Contract), not typed by MLX
    layers = qwen.model.layers
    indices = range(len(layers)) if cfg.layer_indices is None else sorted(set(cfg.layer_indices))
    if bad := [i for i in indices if not 0 <= i < len(layers)]:
        raise ValueError(f"layer_indices out of range [0, {len(layers)}): {bad}")
    if _lora_modules(model):
        raise ValueError("LoRA is already attached to this model")
    model.freeze()
    for i in indices:
        for parent, attr in _layer_targets(layers[i], cfg):
            wrapped = FrozenLoRALinear(
                getattr(parent, attr), rank=cfg.rank, alpha=cfg.alpha, init_b_std=cfg.init_b_std
            )
            setattr(parent, attr, wrapped)
    mx.eval(model.trainable_parameters())
    return lora_summary(model)


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle every LoRA wrapper; returns the number of wrappers touched."""
    mods = _lora_modules(model)
    for _, m in mods:
        m.enabled = enabled
    return len(mods)


@contextmanager
def lora_disabled(model: nn.Module) -> Generator[nn.Module]:
    """Run the frozen base policy (LoRA off); restores each wrapper's previous state."""
    mods = _lora_modules(model)
    previous = [m.enabled for _, m in mods]
    for _, m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for (_, m), state in zip(mods, previous, strict=True):
            m.enabled = state


def _adapter_arrays(model: nn.Module) -> dict[str, mx.array]:
    return {f"{name}.{key}": m[key] for name, m in _lora_modules(model) for key in LORA_KEYS}


def save_lora_adapters(
    model: nn.Module,
    path: Path,
    *,
    config: LoRAConfig | None = None,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically write ONLY ``lora_a`` / ``lora_b`` (+ JSON config) to ``*.safetensors``."""
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError(f"adapter path must end with .safetensors: {path}")
    arrays = _adapter_arrays(model)
    if not arrays:
        raise ValueError("model has no LoRA adapters to save")
    extra = dict(metadata or {})
    if clash := [k for k in _RESERVED_META if k in extra]:
        raise ValueError(f"metadata keys {clash} are reserved")
    if config is None:
        first = _lora_modules(model)[0][1]
        config = LoRAConfig(rank=first.rank, alpha=first.alpha)
    meta = {"format": ADAPTER_FORMAT, "config": config.model_dump_json(), **extra}

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.safetensors")
    try:
        mx.save_safetensors(str(tmp), arrays, metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_lora_adapters(model: nn.Module, path: Path) -> dict[str, Any]:
    """Strictly load adapters into an already-attached model (exact keys AND shapes)."""
    loaded: Any = mx.load(str(path), return_metadata=True)
    arrays: dict[str, mx.array] = loaded[0]
    meta: dict[str, str] = loaded[1]
    if meta.get("format") != ADAPTER_FORMAT:
        raise ValueError(f"not a {ADAPTER_FORMAT} adapter file: format={meta.get('format')!r}")
    expected = _adapter_arrays(model)
    missing = sorted(expected.keys() - arrays.keys())
    unexpected = sorted(arrays.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"adapter key mismatch: missing={missing[:5]} (n={len(missing)}), "
            f"unexpected={unexpected[:5]} (n={len(unexpected)})"
        )
    if bad := [k for k, a in arrays.items() if a.shape != expected[k].shape]:
        raise ValueError(f"adapter shape mismatch for {bad[:5]} (n={len(bad)})")
    modules = dict(model.named_modules())
    for key, arr in arrays.items():
        mod_name, attr = key.rsplit(".", 1)
        modules[mod_name][attr] = arr.astype(expected[key].dtype)
    mx.eval(model.trainable_parameters())
    return {
        "path": str(path),
        "loaded_tensors": len(arrays),
        "config": json.loads(meta["config"]),
        "metadata": {k: v for k, v in meta.items() if k not in _RESERVED_META},
    }


def _lora_delta_f32(m: FrozenLoRALinear) -> mx.array:
    """FP32 ``scale * (A @ B)^T = scale * B^T A^T`` in the ``[out, in]`` weight layout."""
    a = m.lora_a.astype(mx.float32)
    b = m.lora_b.astype(mx.float32)
    return m.scale * (b.T @ a.T)


def _merge_quantized(base: nn.QuantizedLinear, delta: mx.array) -> None:
    """Re-quantize ``dequant(W) + delta`` in place with FP32 input (Gate 1 Guard 1).

    The FP32 sum goes **directly** into ``mx.quantize`` (a BF16 intermediate would add a
    7-mantissa-bit rounding before the 8-bit grid); only the resulting scales / biases are
    cast back to their original dtypes, so the footprint is unchanged (no FP32 bloat).
    """
    mode = getattr(base, "mode", "affine")
    if mode != "affine":
        raise ValueError(f"merge supports affine quantization only, got mode={mode!r}")
    weight: mx.array = base["weight"]
    scales: mx.array = base["scales"]
    biases: mx.array = base["biases"]
    s_dtype, b_dtype = scales.dtype, biases.dtype
    w_f32 = mx.dequantize(
        weight,
        scales.astype(mx.float32),
        biases.astype(mx.float32),
        group_size=base.group_size,
        bits=base.bits,
    )
    qw, qs, qb = mx.quantize(w_f32 + delta, group_size=base.group_size, bits=base.bits)
    base.weight = qw
    base.scales = qs.astype(s_dtype)
    base.biases = qb.astype(b_dtype)
    mx.eval(base.weight, base.scales, base.biases)  # bound the live FP32 temporaries
    del w_f32, qw, qs, qb


def merge_lora_into_quantized(model: nn.Module) -> dict[str, Any]:
    """Fold every ``FrozenLoRALinear`` into its frozen base and unwrap it (in place).

    Removes the per-call LoRA matmuls (E3b Decode-512: 440-tensor unmerged ``47.42`` ->
    merged ``54.93 tok/s``). ``nn.QuantizedLinear``: FP32 dequant + delta -> direct 8-bit
    (or base-bit) re-quantization; ``nn.Linear`` (routers): FP32 add, cast back to the
    original weight dtype. Irreversible: keep the adapter file to undo.
    """
    modules = dict(model.named_modules())
    wrappers = _lora_modules(model)
    n_quant = n_linear = 0
    for name, wrapper in wrappers:
        base = wrapper.base
        delta = _lora_delta_f32(wrapper)
        if isinstance(base, nn.QuantizedLinear):
            _merge_quantized(base, delta)
            n_quant += 1
        elif isinstance(base, nn.Linear):
            w: mx.array = base["weight"]
            base.weight = (w.astype(mx.float32) + delta).astype(w.dtype)
            mx.eval(base.weight)
            n_linear += 1
        else:
            raise TypeError(f"{name}: cannot merge LoRA into {type(base).__name__}")
        parent_name, _, attr = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        setattr(parent, attr, base)
        del delta
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    return {
        "merged_modules": n_quant + n_linear,
        "quantized_merged": n_quant,
        "linear_merged": n_linear,
        "remaining_lora_wrappers": len(_lora_modules(model)),
    }


def read_adapter_config(path: Path) -> LoRAConfig:
    """``LoRAConfig`` stored in an adapter file's safetensors metadata (format-checked)."""
    loaded: Any = mx.load(str(path), return_metadata=True)
    meta: dict[str, str] = loaded[1]
    if meta.get("format") != ADAPTER_FORMAT:
        raise ValueError(f"not a {ADAPTER_FORMAT} adapter file: format={meta.get('format')!r}")
    return LoRAConfig.model_validate_json(meta["config"])


_MASK_MODULES = ("mlx_lm.layers.attention", "mlx_lm.models.base")


def _causal_mask(h: mx.array) -> Any:
    """``mlx_lm`` ``create_attention_mask`` when available (Mac), else an additive array.

    ``mlx-lm @ ba37bdb78`` moved it to ``mlx_lm.layers.attention``; older trees keep it
    in ``mlx_lm.models.base``. Probe both, newest first.
    """
    for mod_name in _MASK_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:  # CT 109: no mlx_lm
            continue
        fn = getattr(mod, "create_attention_mask", None)
        if fn is not None:
            return fn(h, None)
    return nn.MultiHeadAttention.create_additive_causal_mask(h.shape[1]).astype(h.dtype)


def forward_hidden_checkpointed(
    model: nn.Module,
    ids: mx.array,
    *,
    mask: Any = None,
    use_checkpoint: bool = True,
) -> mx.array:
    """Qwen4 trunk ``ids [B, T] -> hidden [B, T, D]`` (before ``lm_head``), layer-checkpointed."""
    qwen: Any = model
    inner = qwen.model
    h = mx.tile(inner.embed_tokens(ids), (1, 1, inner.hc))
    if mask is None and ids.shape[1] > 1:
        mask = _causal_mask(h)
    for layer in inner.layers:
        if use_checkpoint:

            def _run_layer(x: mx.array, _l: nn.Module = layer) -> mx.array:
                return _l(x, mask=mask, conv_mask=None, cache=None, ids=ids)  # B: closed over

            h = module_checkpoint(layer, _run_layer)(h)  # A: nn.utils.checkpoint
        else:
            h = layer(h, mask=mask, conv_mask=None, cache=None, ids=ids)
    return inner.hyper_connection_mixer(h)
