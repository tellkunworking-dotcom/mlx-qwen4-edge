"""ADR-001 §3-2 (4) two-pass evaluation: B0 and candidates never share the 48 GB Mac.

* Pass 1 (``run_pass1_reference``): load the reference (B0) under ``wired_memory_limit``, run
  the fixed corpus, atomically write ``b0_ref.safetensors`` (FP16 logits ``logits.<pid>``,
  ``tokens.<pid>``, FP32 hidden states ``hidden.L<l>``) and ``b0_bench.json`` (PPL, load meta,
  corpus / file SHA-256).
* Pass 2 (``run_pass2_compare``): verify both SHA-256s, load the candidate, recompute the same
  tensors and write the ``compare_tensors_against_ref`` report atomically.

Model / tokenizer loaders are injectable so the full flow is unit-tested on CT 109 with a tiny
model; defaults are the Mac loaders in ``runtime.qwen4_loader``.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_qwen4_edge.eval.corpus import DOMAINS, EVAL_PASSAGES, corpus_sha256
from mlx_qwen4_edge.eval.metrics import DEFAULT_HOOK_LAYERS, compare_tensors_against_ref, nll_sum
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.runtime.qwen4_loader import GIB, load_qwen4_model, load_qwen4_tokenizer

logger = logging.getLogger(__name__)

REF_FILE = "b0_ref.safetensors"
BENCH_FILE = "b0_bench.json"
_LAYER_PATHS = (
    "layers",
    "model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.language_model.layers",
)

ModelLoader = Callable[..., tuple[Any, dict[str, Any]]]
TokenizerLoader = Callable[[Path], Any]


# --------------------------------------------------------------------------------------
# Hidden-state capture + corpus forward
# --------------------------------------------------------------------------------------
class _CaptureLayer(nn.Module):
    """Transparent proxy that records a decoder layer's output."""

    def __init__(self, inner: Any, sink: dict[int, mx.array], index: int) -> None:
        super().__init__()
        self.inner = inner
        self._sink = sink
        self._index = index

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            inner = self.get("inner")
            if inner is None:
                raise
            return getattr(inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        self._sink[self._index] = out[0] if isinstance(out, tuple) else out
        return out


def _find_layers_and_mixer(model: Any) -> tuple[list[Any], Any | None]:
    """Decoder layer list plus its container's ``hyper_connection_mixer`` (Qwen4), if any."""
    for path in _LAYER_PATHS:
        *parents, leaf = path.split(".")
        container = model
        for part in parents:
            container = getattr(container, part, None)
            if container is None:
                break
        if container is None:
            continue
        obj = getattr(container, leaf, None)
        if isinstance(obj, list) and obj:
            return obj, getattr(container, "hyper_connection_mixer", None)
    raise AttributeError(f"no decoder layer list found at any of {_LAYER_PATHS}")


def find_decoder_layers(model: Any) -> list[Any]:
    return _find_layers_and_mixer(model)[0]


def collect_eval_tensors(
    model: Any, tokenizer: Any, hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS
) -> tuple[dict[str, mx.array], dict[str, float], dict[str, int]]:
    """Run the corpus once: tensors for comparison, per-domain PPL and per-passage token counts.

    Logits / hidden states keep only the ``n - 1`` next-token prediction positions scored by
    ``nll_sum``; ``tokens.<pid>`` keeps all ``n`` ids for tokenizer parity. The last decoder
    layer is captured after ``hyper_connection_mixer`` (Qwen4: 4 HC streams -> hidden size).
    """
    layers, mixer = _find_layers_and_mixer(model)
    last = len(layers) - 1
    if max(hook_layers) >= len(layers):
        raise ValueError(f"hook layers {tuple(hook_layers)} exceed {len(layers)} decoder layers")
    sink: dict[int, mx.array] = {}
    originals = {i: layers[i] for i in hook_layers}
    for i in hook_layers:
        layers[i] = _CaptureLayer(originals[i], sink, i)

    tensors: dict[str, mx.array] = {}
    hidden: dict[int, list[mx.array]] = {i: [] for i in hook_layers}
    groups: tuple[str, ...] = (*DOMAINS, "overall")
    nll: dict[str, float] = dict.fromkeys(groups, 0.0)
    count: dict[str, int] = dict.fromkeys(groups, 0)
    token_counts: dict[str, int] = {}
    try:
        for pid, domain, text in EVAL_PASSAGES:
            ids = [int(t) for t in tokenizer.encode(text)]
            toks = mx.array(ids, dtype=mx.int32)
            sink.clear()
            logits = model(toks[None])
            n = len(ids)
            logits = logits.reshape(n, -1)
            s, c = nll_sum(logits, toks)
            for key in (domain, "overall"):
                nll[key] += s
                count[key] += c
            tensors[f"logits.{pid}"] = logits[:-1].astype(mx.float16)
            tensors[f"tokens.{pid}"] = toks
            for i in hook_layers:
                h_i = mixer(sink[i]) if i == last and mixer is not None else sink[i]
                hidden[i].append(h_i.astype(mx.float32).reshape(n, -1)[:-1])
            mx.eval(tensors[f"logits.{pid}"], *(hidden[i][-1] for i in hook_layers))
            token_counts[pid] = c
    finally:
        for i, layer in originals.items():
            layers[i] = layer
    for i in hook_layers:
        tensors[f"hidden.L{i}"] = mx.concatenate(hidden[i], axis=0)
    mx.eval(list(tensors.values()))
    ppl = {k: math.exp(nll[k] / count[k]) if count[k] else float("nan") for k in nll}
    return tensors, ppl, token_counts


# --------------------------------------------------------------------------------------
# Atomic I/O + integrity
# --------------------------------------------------------------------------------------
def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _atomic_save_safetensors(path: Path, tensors: Mapping[str, mx.array]) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.safetensors")
    mx.save_safetensors(str(tmp), dict(tensors), metadata={"corpus_sha256": corpus_sha256()})
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _extract_ppl(bench: Mapping[str, Any]) -> dict[str, float]:
    """Overall / ja / en / code PPL from ``ppl`` or legacy (Experiment 003) ``ppl_eval``."""
    keys = ("overall", *DOMAINS)
    ppl = bench.get("ppl")
    if isinstance(ppl, Mapping) and all(k in ppl for k in keys):
        return {k: float(ppl[k]) for k in keys}
    legacy = bench.get("ppl_eval")
    if isinstance(legacy, Mapping):
        try:
            by_lang = legacy["by_lang"]
            out = {"overall": float(legacy["overall_ppl"])}
            return out | {d: float(by_lang[d]["ppl"]) for d in DOMAINS}
        except (KeyError, TypeError) as exc:
            raise KeyError(f"{BENCH_FILE} 'ppl_eval' block is incomplete: {exc!r}") from exc
    raise KeyError(f"{BENCH_FILE} has no 'ppl' or 'ppl_eval' block (overall/ja/en/code)")


def verify_reference(ref_dir: Path) -> dict[str, Any]:
    """Check the saved reference against the current corpus and its recorded file hash.

    Raises on any mismatch; a missing recorded hash (legacy bench JSON) is logged, not fatal.
    """
    bench: dict[str, Any] = json.loads((ref_dir / BENCH_FILE).read_text())
    current = corpus_sha256()
    recorded_corpus = bench.get("corpus_sha256")
    if recorded_corpus is not None and recorded_corpus != current:
        raise ValueError(f"corpus SHA-256 mismatch: reference {recorded_corpus} != {current}")
    ref_hash = file_sha256(ref_dir / REF_FILE)
    recorded_ref = bench.get("ref_sha256")
    if recorded_ref is not None and recorded_ref != ref_hash:
        raise ValueError(f"{REF_FILE} SHA-256 mismatch: recorded {recorded_ref} != {ref_hash}")
    if recorded_corpus is None or recorded_ref is None:
        logger.warning("legacy %s: corpus/ref SHA-256 not recorded, skipped", BENCH_FILE)
    bench["ppl"] = _extract_ppl(bench)
    bench["verification"] = {
        "corpus_sha256": current,
        "corpus_sha256_checked": recorded_corpus is not None,
        "ref_sha256": ref_hash,
        "ref_sha256_checked": recorded_ref is not None,
    }
    return bench


# --------------------------------------------------------------------------------------
# Pass 1 / Pass 2
# --------------------------------------------------------------------------------------
def _load_and_collect(
    model_dir: Path,
    *,
    rotated: bool,
    tokenizer_path: Path | None,
    hook_layers: Sequence[int],
    wired_limit_gib: float | None,
    model_loader: ModelLoader,
    tokenizer_loader: TokenizerLoader,
) -> tuple[dict[str, mx.array], dict[str, float], dict[str, int], dict[str, Any]]:
    limit = int(wired_limit_gib * GIB) if wired_limit_gib is not None else None
    with wired_memory_limit(limit) as applied:
        model, meta = model_loader(model_dir, rotated=rotated)
        tokenizer = tokenizer_loader(tokenizer_path or model_dir)
        tensors, ppl, counts = collect_eval_tensors(model, tokenizer, hook_layers)
        meta = dict(meta) | {"wired_limit_bytes": applied}
        del model
        gc.collect()
        mx.clear_cache()
    return tensors, ppl, counts, meta


def run_pass1_reference(
    model_dir: Path,
    ref_dir: Path,
    *,
    rotated: bool = False,
    tokenizer_path: Path | None = None,
    hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS,
    wired_limit_gib: float | None = None,
    model_loader: ModelLoader = load_qwen4_model,
    tokenizer_loader: TokenizerLoader = load_qwen4_tokenizer,
) -> dict[str, Any]:
    tensors, ppl, counts, meta = _load_and_collect(
        model_dir,
        rotated=rotated,
        tokenizer_path=tokenizer_path,
        hook_layers=hook_layers,
        wired_limit_gib=wired_limit_gib,
        model_loader=model_loader,
        tokenizer_loader=tokenizer_loader,
    )
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ref_dir / REF_FILE
    _atomic_save_safetensors(ref_path, tensors)
    bench = {
        "schema": 1,
        "role": "reference",
        "model_dir": str(model_dir),
        "rotated": rotated,
        "corpus_sha256": corpus_sha256(),
        "ref_file": REF_FILE,
        "ref_sha256": file_sha256(ref_path),
        "ref_bytes": ref_path.stat().st_size,
        "hook_layers": list(hook_layers),
        "tokens": counts,
        "total_tokens": sum(counts.values()),
        "ppl": ppl,
        "load": meta,
    }
    _atomic_write_json(ref_dir / BENCH_FILE, bench)
    logger.info("pass 1 reference written to %s (%d tokens)", ref_dir, bench["total_tokens"])
    return bench


def run_pass2_compare(
    name: str,
    model_dir: Path,
    ref_dir: Path,
    out_json: Path,
    *,
    rotated: bool = False,
    tokenizer_path: Path | None = None,
    baseline_name: str = "B0",
    hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS,
    wired_limit_gib: float | None = None,
    model_loader: ModelLoader = load_qwen4_model,
    tokenizer_loader: TokenizerLoader = load_qwen4_tokenizer,
) -> dict[str, Any]:
    bench = verify_reference(ref_dir)  # fail fast before the expensive candidate load
    cand, cand_ppl, _, meta = _load_and_collect(
        model_dir,
        rotated=rotated,
        tokenizer_path=tokenizer_path,
        hook_layers=hook_layers,
        wired_limit_gib=wired_limit_gib,
        model_loader=model_loader,
        tokenizer_loader=tokenizer_loader,
    )
    loaded = mx.load(str(ref_dir / REF_FILE))
    assert isinstance(loaded, dict)
    report = compare_tensors_against_ref(
        loaded,
        cand,
        bench["ppl"],
        cand_ppl,
        candidate_name=name,
        baseline_name=baseline_name,
        active_mem_gib=float(meta["active_mem_gib"]),
        hook_layers=hook_layers,
    )
    report |= {
        "candidate_model_dir": str(model_dir),
        "rotated": rotated,
        "candidate_load": meta,
        "reference": {"dir": str(ref_dir), **bench["verification"]},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_json, report)
    logger.info("pass 2 %s vs %s: %d/4 RL gates", name, baseline_name, report["rl_gates_passed"])
    return report
