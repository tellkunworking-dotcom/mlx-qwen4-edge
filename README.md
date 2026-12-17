# mlx-qwen4-edge

**Sub-24 GiB mixed-bit quantization, branchless Metal inference kernels, QSA-sparse quantized KV caching, and Pure Lean 4 structural proofs for `Qwen/Qwen4-35B-A3B` on Apple Silicon (MLX).**

`Qwen/Qwen4-35B-A3B` ships with **56.82B total parameters** (33 BF16 shards, `113.65 GB`): `32.21B` routed MoE experts (40 layers × 256 experts, Top-8), `20.48B` Layer-1 N-gram Per-Layer Embeddings (PLE, 128 shards), `2.83B` dense/attention/embedding layers (30 GatedDeltaNet + 10 QSA sparse attention), `0.86B` inline MTP head, and `0.45B` vision tower. A standard 4-bit MLX checkpoint (`unsloth/Qwen4-35B-A3B-MLX-4bit`, **B0**) consumes **31.67 GiB** resident memory on a 48 GB Mac, leaving limited headroom for long context, IDEs, or batched rollouts.

`mlx-qwen4-edge` compresses `Qwen/Qwen4-35B-A3B` to **23.49–23.56 GiB active resident memory (`-8.19 GiB` / `-25.8%` vs. 4-bit B0)** via shard-by-shard streaming quantization (peak `< 4.4 GiB` RAM on a 16 GiB CPU host), recovers decode speed to **54.69 tok/s** with a branchless custom Metal kernel, compresses 32K KV cache by **3.56×** without losing QSA sparsity, and matches 4-bit B0 in blind Japanese downstream evaluation (`6–8–6` dead heat on ELYZA-tasks-100).

---

## Measured Benchmark Highlights (MacBook Pro M5 Pro / 48 GB UMA)

All Mac benchmarks use `mx.set_wired_limit()` (system default `37.44 GiB`, no `sysctl` changes), `model.eval()`, `temp=0.0`, `enable_thinking=False`, and MLX `0.32.5` + pinned `mlx-lm @ ba37bdb78`.

### 1. Progressive Quantization & Kernel Trajectory (vs. 4-bit Baseline B0)

| Variant | Configuration | Active Resident | Decode-512 | KL vs. B0 (nats) | JA ΔPPL vs. B0 | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **B0** | `unsloth/Qwen4-35B-A3B-MLX-4bit` | `31.67 GiB` | `50.2 tok/s` | `0.0000` | `0.00%` | 4-bit reference baseline ([003](./docs/experiments/003-e1-vs-b0-comparison.md)) |
| **E1** | P0-1: WHT + uniform 3-bit MoE/PLE, 8-bit sensitive | `24.29 GiB` | `51.76 tok/s` | `0.1930` | `+9.89%` | Streaming peak `4.02 GiB` on Linux CPU ([002](./docs/experiments/002-p0-1-wht3b-benchmark.md), [003](./docs/experiments/003-e1-vs-b0-comparison.md)) |
| **E2** | P0-2: WHT + 128K FP64-CPU GPTQ 3-bit | `24.30 GiB` | `58.13 tok/s` | `0.1737` | `+15.11%` | 0 Cholesky failures, peak `4.33 GiB` ([004](./docs/experiments/004-p0-2-e2-gptq-benchmark.md)) |
| **E3b (MLX)** | P0-4: `{3,4}`-bit MCKP GPTQ (42.1% 4-bit) + PLE 2-bit/g64 | `23.56 GiB` | `45.16 tok/s` | `0.1378` | `+0.64%` | 2-bucket `gather_qmm` overhead `+4.94 ms/tok` ([005](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md)) |
| **E3b (V4 Metal)** | **P2-1: Branchless Fused `{3,4}`-bit Metal Decode (`T=1`)** | **`23.56 GiB`** | **`54.69 tok/s`** | **`0.1371`** | **`+0.64%`** | **+21.1% decode recovery; `-0.0007` KL improvement via FP32 accum** ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)) |

### 2. Long-Context & Batched Decode with QSA-Sparse Quantized KV (E3b, P2-2)

| Workload | KV Setting | KV Cache Size | Decode Speed | Quality / Sparsity Check |
| :--- | :--- | ---: | ---: | :--- |
| **32K Needle-in-a-Haystack** (31,722 non-repeating tok, 10%/50%/80%) | BF16 (`kv_bits=None`) | `645.0 MiB` | `49.04 tok/s` | `3/3` exact match (`dense_fallback=0`) |
| **32K Needle-in-a-Haystack** | **4-bit / g64 (Sparse Gather-before-Dequant)** | **`181.4 MiB` (`3.56×`)** | **`47.54 tok/s` (`96.9%`)** | **`3/3` exact match (`dense_fallback=0`)** ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)) |
| **32K Sync Decode** (vs. naive `QuantizedKVCache`) | 4-bit Sparse vs. Naive Dense 4-bit | `181.4 MiB` | `40.39` vs. `30.93 tok/s` | **`+30.6%` faster** by preserving QSA top-2,048 sparsity |
| **Batched Rollout (`B=4`, 4K × 4)** | 4-bit / g64 Sparse KV | `95.6 MiB` | **`103.8 agg tok/s`** | Peak `26.53 GiB`, `dense_fallback=0` |

### 3. Downstream Japanese & Reasoning Evaluation — 600 Items, Zero-Leak Verified (E3b vs. B0)

Evaluated in two isolated processes (`prompts_600.jsonl`, seed `42`, **0/600 overlap** with the 128K calibration corpus; [Experiment 008](./docs/experiments/008-downstream-ja-benchmark.md)):

| Metric | **E3b (`23.49 GiB` active)** | **B0 (`31.67 GiB` active)** | Delta / Statistical Test |
| :--- | ---: | ---: | :--- |
| **600-Item Peak Unified Memory** | **`24.98 GiB`** | `33.13 GiB` | **`-8.15 GiB` (`-24.6%`)** |
| **600-Item Effective Decode Throughput** | **`55.14 tok/s`** (`56,281 tok`) | `57.49 tok/s` (`49,466 tok`) | `95.9%` of B0 |
| **ELYZA-tasks-100 (Blind 20-Item Pairwise)** | **`6 wins` (8 ties)** | **`6 wins` (8 ties)** | **Exact `50.0% / 50.0%` dead heat** |
| **ELYZA-tasks-100 Surface Audit (All 100)** | **Chinese leaks: `12/100`** (`11` non-JIS / `18` chars), trunc `0`, mojibake `0` | Chinese leaks: `15/100` (`15` non-JIS / `31` chars), trunc `0`, mojibake `0` | **PLE 2-bit causes zero Chinese degradation** |
| **JCommonsenseQA** (`n=200`, valid-v1.3) | `93.00%` (186) | `94.50%` (189) | `-1.50 pp`, McNemar `p = 0.3750` (n.s.) |
| **JMMLU Balanced 4-Domain** (`n=200`) | `73.50%` (147) | `77.50%` (155) | `-4.00 pp`, McNemar `p = 0.2430` (n.s.) |
| **GSM8K** (`n=100`, main/test) | `90.00%` (90) | `95.00%` (95) | `-5.00 pp`, McNemar `p = 0.0625` (4/5 misses were non-looping `max_tokens=512` truncations) |

---

## Architecture, Key Findings & Evidence-Based Negative Results

### What Worked
- **Layer-1 PLE 2-bit/g64 Has No Quality Cliff (`-2.38 GiB` Reinvestment):** A 2×2 splice diagnostic ([005](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md)) showed that 96% of E2's KL loss came from 3-bit MoE experts rather than the `20.48B` PLE table. Dropping PLE from 3-bit to 2-bit/g64 freed `2.38 GiB` with virtually zero perplexity cliff—enough to promote the top **42.1% (`12,936 / 30,720`)** of MoE matrices (`up_proj`/`down_proj`) to 4-bit via MCKP (`--min-bits 3`, zero 2-bit MoE experts), cutting JA ΔPPL from `+15.11%` down to **`+0.64%`**.
- **M5 Pro NAX Numerical Precision Discipline:** On Apple M5 Pro GPUs, FP32 matrix multiplications execute at TF32-equivalent precision. Running calibration Hessian accumulation ($H = X^T X$) explicitly under `stream=mx.cpu` with FP64 accumulation avoids TF32 truncation drift while running faster than GPU for small reductions ([003](./docs/experiments/003-e1-vs-b0-comparison.md), [004](./docs/experiments/004-p0-2-e2-gptq-benchmark.md)).
- **Branchless V4 Mixed-Bit Metal Kernel (`fused_tiered_moe.py`):** Replacing 2-bucket pure-MLX `gather_qmm` with a single branchless `mx.fast.metal_kernel` during Decode (`T == 1`, automatic pure-MLX fallback for Prefill and CPU/Linux) recovered decode speed from `45.16` to **`54.69 tok/s`**. Making the MSL buffer indexing address-space-agnostic eliminated Metal `constant` vs. `device` compilation failures on small test buffers.
- **Fixing `mlx-lm` `CacheList` Silent No-Op & Preserving QSA Sparsity (`kv_quant.py`):** Stock `mlx_lm.generate.maybe_quantize_kv_cache` silently no-ops on `qwen4_exp`'s `CacheList`, and raw `QuantizedKVCache` disables QSA sparse attention (`sparse=False`), collapsing 32K speed to `30.93 tok/s`. Wrapping `qwen4_exp.Attention` with **Gather-before-Dequantize** (keeping the QSA Indexer strictly in BF16 and dequantizing only the selected top-2,048 tokens) preserves 97% of BF16 speed at `3.56×` smaller KV memory.

### Negative Results & Deliberate Rejections (Documented with Evidence)
- **P2-3 (Post-RoPE K/V WHT Rotation) — Skipped ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)):** Tested two variants on 32K 4-bit KV: K-only WHT reduced KL vs. BF16 by only `-5.7%` (`0.03373 → 0.03180`, below the `-15%` threshold), while K+V WHT crashed decode speed by `-54.6%` (`21.58 tok/s`) and worsened KL (`0.03579`). Skipped.
- **Inline MTP Self-Speculative Decoding — Deferred / No-Go ([007](./docs/experiments/007-p3-mtp-preflight-probe.md)):** Verified the upstream `Qwen4` MTP forward equation against vLLM and Ollama, confirmed load-time 3-bit MTP MoE fits within `≤ 24.0 GiB` (`23.87 GiB`) with zero acceptance-rate loss ($\alpha_1 = 0.7240$), and built a bitwise-exact (`state_max_diff = 0.0`) single-pass 30-layer GatedDeltaNet trajectory rollback kernel (`+0.78–0.95 ms`). Even so, real E2E speculative decode topped out at **`61.18 tok/s` (`+13.0%` overall, `1.00×–1.08×` on Japanese)**—below the `63 / 68 tok/s` Go/No-Go bar—due to two physical bottlenecks: (1) 256-expert Top-8 MoE reads ~2.4× more unique experts at `T=3` (`1.41×` pure GPU time), and (2) per-round host rollback breaks `mx.async_eval` overlap, exposing `~4.8 ms/round` of Python graph-build latency.
- **P0-3 (SpinQuant Learned Rotations) — Deferred:** With 42.1% of MoE matrices already promoted to 4-bit in E3b (`+0.64%` JA ΔPPL), dense learned rotations add decode overhead with diminishing accuracy upside.
- **Non-Goal: Tensor-Level CPU/GPU Offloading ([ADR-002](./docs/decisions/002-compute-split-and-quant-architecture.md)):** On Apple UMA, moving cold MoE experts to CPU does not increase memory bandwidth and degrades throughput via synchronization overhead.

---

## Pure Lean 4 Formal Verification (`formal/`)

An independent, dependency-free **Pure Lean 4** suite (`leanprover/lean4:v4.37.0`, **zero Mathlib / zero external packages**, `lake-manifest.json: "packages": []`) formally proves **19 discrete structural theorems** in `< 1 second` (`0.734s` clean build, `360.2 MiB` peak RSS, `0` warnings, **`0` `sorryAx` / custom axioms** verified by `AxiomCheck.lean`):

| Module | Theorems | Verified Structural Properties | Mapped Production Code |
| :--- | :---: | :--- | :--- |
| [`formal/MlxQwen4Edge/MckpBudget.lean`](./formal/MlxQwen4Edge/MckpBudget.lean) | 7 | Addition-form budget guard (`used + delta + maxIndexBytes ≤ budget`, avoiding `Nat` saturating-subtraction pitfalls + explicit counterexample `sub_guard_unsound_without_reserve`), strict byte monotonicity in bit width, greedy budget preservation | [`src/mlx_qwen4_edge/alloc/mckp.py`](./src/mlx_qwen4_edge/alloc/mckp.py) |
| [`formal/MlxQwen4Edge/TieredBucket.lean`](./formal/MlxQwen4Edge/TieredBucket.lean) | 5 | In-bounds bucket/local indices, **bit-width preservation** (`active[bucketId[e]] = bits[e]`), left & right inverse bijection, and size conservation (`Σ |bucket| = E`, incl. `E = 256`) | [`src/mlx_qwen4_edge/alloc/mckp.py`](./src/mlx_qwen4_edge/alloc/mckp.py) |
| [`formal/MlxQwen4Edge/AffinePacking.lean`](./formal/MlxQwen4Edge/AffinePacking.lean) | 7 | Global buffer bounds for 2/3/4-bit affine weights (incl. branchless 3-bit `wo + need_hi` read) and scales/biases, UB-free shift window (`(32 - b_s) % 32 < 32` incl. `b_s = 0`), plus concrete Qwen4 `2048→512` / `512→2048` corollaries | [`src/mlx_qwen4_edge/runtime/fused_tiered_moe.py`](./src/mlx_qwen4_edge/runtime/fused_tiered_moe.py) |
| [`formal/MlxQwen4Edge/AxiomCheck.lean`](./formal/MlxQwen4Edge/AxiomCheck.lean) | — | `#print axioms` audit for all 19 theorems (`propext`, `Classical.choice`, `Quot.sound` only) | Trust-base audit |

> **Scope note:** The Lean 4 modules formalize the discrete mathematical and index-arithmetic models of the allocator, bucket mapper, and Metal kernels (not extracted directly from Python/MSL). Equivalence between the models, Python/MSL implementations, and floating-point behavior is covered by the `pytest` + `Hypothesis` test suite.

---

## Installation & Reproducibility

Requires **Python ≥ 3.12** and [`uv`](https://docs.astral.sh/uv/).

```bash
# macOS (Apple Silicon — Metal inference, calibration, evaluation; pins mlx-lm @ ba37bdb78)
uv sync --extra mac --extra dev

# Linux x86_64 (CPU-only streaming quantization, MCKP allocation, unit tests)
uv sync --extra cpu --extra dev
```

### End-to-End Quantization & Evaluation Pipeline

```bash
# 1. (Mac) Collect unrotated 128K calibration Hessians (CPU FP64) + MoE routing activity
uv run --extra mac mlx-qwen4-edge calibrate models/b0-unsloth-4bit models/calib/p0-2-128k \
  --calib-file models/calib/p0-2-calib-128k.jsonl --target-tokens 131072

# 2. (Linux or Mac) Solve {3,4}-bit MCKP allocation for <= 23.5 GiB total budget (PLE 2-bit/g64)
uv run mlx-qwen4-edge allocate \
  --activity models/calib/p0-2-128k/moe_activity.safetensors \
  --gptq-report models/p0-2-wht3b-gptq/gptq_report.json \
  --out allocation.json --total-budget-gib 23.5 --ple-bits 2 --ple-group-size 64 --min-bits 3

# 3. (Linux 16 GiB RAM or Mac) Stream-quantize 33 BF16 shards 1-by-1 (auto purge + resume + disk guard)
uv run mlx-qwen4-edge quantize-hf Qwen/Qwen4-35B-A3B ./out/e3b \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --hessian-dir ./calib/p0-2-128k --allocation allocation.json \
  --ple-bits 2 --ple-group-size 64 --resume

uv run mlx-qwen4-edge verify ./out/e3b

# 4. (Mac) Two-pass evaluation against B0 reference (48 GB safe)
uv run --extra mac mlx-qwen4-edge eval-ref models/b0-unsloth-4bit models/eval_ref/b0_unsloth_4bit
uv run --extra mac mlx-qwen4-edge eval-compare E3b ./out/e3b models/eval_ref/b0_unsloth_4bit ./e3b_eval.json --rotated
```

### Loading E3b in Python (Mac / MLX)

```python
from pathlib import Path
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.runtime.qwen4_loader import load_qwen4_model, load_qwen4_tokenizer

with wired_memory_limit():
    # Default: fused Metal decode enabled, BF16 KV cache (kv_bits=None)
    # Opt-in long-context / RL batching: pass kv_bits=4, kv_group_size=64
    model, meta = load_qwen4_model(
        Path("models/p0-4-e3b-mixed-gptq"),
        rotated=True,
        fused_metal=True,
        kv_bits=None,
    )
    tokenizer = load_qwen4_tokenizer(Path("models/p0-4-e3b-mixed-gptq"))
```

### Running Tests & Lean 4 Verification

```bash
# Lint, type-check, and tests (Mac: 639 passed, 2 skipped | Linux CPU: 249 passed, 392 skipped)
uv run ruff check .
uv run pyright
uv run pytest

# Pure Lean 4 proofs (requires Lean 4.37.0 via elan; use ELAN_HOME on separate storage if needed)
export ELAN_HOME=/path/to/elan
export PATH="$ELAN_HOME/bin:$PATH"
(cd formal && lake clean && lake build)
```

---

## Documentation & Experiment Index

- **Mathematical Foundations & Papers:** [`docs/math-foundations.md`](./docs/math-foundations.md), [`docs/papers/001-quantization-and-rotation.md`](./docs/papers/001-quantization-and-rotation.md)
- **Architecture Decisions (ADRs):**
  - [`001-benchmark-protocol.md`](./docs/decisions/001-benchmark-protocol.md) — Evaluation protocol & conditional RL gates
  - [`002-compute-split-and-quant-architecture.md`](./docs/decisions/002-compute-split-and-quant-architecture.md) — Quantization architecture & UMA non-goals
- **Macro Plans:**
  - [`001-phase1-quantization-pipeline.md`](./docs/plans/001-phase1-quantization-pipeline.md) — Phase 1: WHT → GPTQ → MCKP Mixed-Bit (`Completed`; P0-3 `Deferred`)
  - [`002-phase2-fused-kernels-and-kv-quant.md`](./docs/plans/002-phase2-fused-kernels-and-kv-quant.md) — Phase 2: Fused Metal Decode & QSA-Sparse KV (`Completed`; P2-3 `Skipped`)
- **Experiment Logs (`docs/experiments/`, written in Japanese with full numerical tables):**
  - [`001`](./docs/experiments/001-qwen4-architecture-audit.md) Architecture audit (56.82B / 1,466 tensors)
  - [`002`](./docs/experiments/002-p0-1-wht3b-benchmark.md) & [`003`](./docs/experiments/003-e1-vs-b0-comparison.md) E1 (WHT 3-bit) vs. B0 & M5 Pro NAX probe
  - [`004`](./docs/experiments/004-p0-2-e2-gptq-benchmark.md) E2 (128K GPTQ 3-bit)
  - [`005`](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md) E3b (`{3,4}`-bit MCKP + PLE 2-bit/g64)
  - [`006`](./docs/experiments/006-phase2-fused-and-kv-benchmark.md) Phase 2: Fused Metal (`54.69 tok/s`), 32K 4-bit Sparse KV (`3.56×`, NIAH `3/3`), P2-3 Skip
  - [`007`](./docs/experiments/007-p3-mtp-preflight-probe.md) Inline MTP self-speculative decoding pre-flight probe (No-Go / Deferred)
  - [`008`](./docs/experiments/008-downstream-ja-benchmark.md) 600-item downstream Japanese & reasoning benchmark (E3b vs. B0, blind `6–8–6`)
