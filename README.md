# mlx-qwen4-edge

**Sub-24 GiB mixed-bit quantization, branchless Metal inference kernels, QSA-sparse quantized KV caching, OpenAI-compatible local serving with a 2-state UTF-8 Japanese guard, single-Mac 48 GB on-device 35B RLVR (GRPO) with a custom Metal GatedDeltaNet VJP kernel, and Pure Lean 4 structural proofs for `Qwen/Qwen4-35B-A3B` on Apple Silicon (MLX).**

`Qwen/Qwen4-35B-A3B` ships with **56.82B total parameters** (33 BF16 shards, `113.65 GB`): `32.21B` routed MoE experts (40 layers × 256 experts, Top-8), `20.48B` Layer-1 N-gram Per-Layer Embeddings (PLE, 128 shards), `2.83B` dense/attention/embedding layers (30 GatedDeltaNet + 10 QSA sparse attention), `0.86B` inline MTP head, and `0.45B` vision tower. A standard 4-bit MLX checkpoint (`unsloth/Qwen4-35B-A3B-MLX-4bit`, **B0**) consumes **31.67 GiB** resident memory on a 48 GB Mac, leaving limited headroom for long context, IDEs, or on-device post-training.

`mlx-qwen4-edge` compresses `Qwen/Qwen4-35B-A3B` to **23.49–23.56 GiB active resident memory (`-8.19 GiB` / `-25.8%` vs. 4-bit B0)** via shard-by-shard streaming quantization (peak `4.47 GiB` RAM on a 16 GiB Linux CPU host), recovers decode speed to **54.69–55.62 tok/s** with a branchless custom Metal kernel, compresses 32K KV cache by **3.56×** without losing QSA sparsity, eliminates non-JIS Simplified-Chinese leakage on Japanese prompts (`0 / 100` on ELYZA-tasks-100 via an opt-in 2-state UTF-8 guard), and runs **full 64-step 35B GRPO RLVR on a single 48 GB Mac** (peak **`25.94 GiB`**, `7.63×` faster than stock MLX GatedDeltaNet autodiff) to erase the statistically significant 500-item downstream gap vs. 31.7 GiB 4-bit B0 (`p = 0.0259 → 0.2682` n.s.) with zero resident memory overhead after lossless Grid-Preserving 8-bit LoRA merging (`KL = 0.0000 nats` at ΔW = 0).

While this repository is a vertically integrated reference implementation for `Qwen/Qwen4-35B-A3B`, its core building blocks—including the chunk-checkpointed Metal `gated_delta_vjp` kernel, 248K Chunked-64 GRPO loss, Grid-Preserving 8-bit LoRA merger, 2-state UTF-8 Japanese guard, and MCKP/Lean 4 structural models—are designed to be model-agnostic and reusable across MLX hybrid MoE and linear-attention models.

---

## Measured Benchmark Highlights (MacBook Pro M5 Pro / 48 GB UMA)

All Mac benchmarks use `mx.set_wired_limit()` (system default `37.44 GiB`, no `sysctl` changes), `model.eval()`, `temp=0.0` for evaluation, `enable_thinking=False`, and MLX `0.32.5` + pinned `mlx-lm @ ba37bdb78`.

### 1. Progressive Quantization & Kernel Trajectory (vs. 4-bit Baseline B0)

| Variant | Configuration | Active Resident | Decode-512 | KL vs. B0 (nats) | JA ΔPPL vs. B0 | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **B0** | `unsloth/Qwen4-35B-A3B-MLX-4bit` | `31.67 GiB` | `50.2 tok/s` | `0.0000` | `0.00%` | 4-bit reference baseline ([003](./docs/experiments/003-e1-vs-b0-comparison.md)) |
| **E1** | P0-1: WHT + uniform 3-bit MoE/PLE, 8-bit sensitive | `24.29 GiB` | `51.76 tok/s` | `0.1930` | `+9.89%` | Streaming peak `4.02 GiB` on Linux CPU ([002](./docs/experiments/002-p0-1-wht3b-benchmark.md), [003](./docs/experiments/003-e1-vs-b0-comparison.md)) |
| **E2** | P0-2: WHT + 128K FP64-CPU GPTQ 3-bit | `24.30 GiB` | `58.13 tok/s` | `0.1737` | `+15.11%` | 0 Cholesky failures, peak `4.33 GiB` ([004](./docs/experiments/004-p0-2-e2-gptq-benchmark.md)) |
| **E3b (MLX)** | P0-4: `{3,4}`-bit MCKP GPTQ (42.1% 4-bit) + PLE 2-bit/g64 | `23.56 GiB` | `45.16 tok/s` | `0.1378` | `+0.64%` | 2-bucket `gather_qmm` overhead `+4.94 ms/tok` ([005](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md)) |
| **E3b (V4 Metal)** | **P2-1: Branchless Fused `{3,4}`-bit Metal Decode (`T=1`)** | **`23.56 GiB`** | **`54.69 tok/s`** | **`0.1371`** | **`+0.64%`** | **+21.1% decode recovery; `-0.0007` KL improvement via FP32 accum** ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)) |

### 2. Long-Context & Batched Decode with QSA-Sparse Quantized KV (E3b, P2-2 & P3-1)

| Workload | KV Setting | KV Cache Size | Decode Speed | Quality / Sparsity Check |
| :--- | :--- | ---: | ---: | :--- |
| **32K Needle-in-a-Haystack** (31,722 non-repeating tok, 10%/50%/80%) | BF16 (`kv_bits=None`) | `645.0 MiB` | `49.04 tok/s` | `3/3` exact match (`dense_fallback=0`) |
| **32K Needle-in-a-Haystack** | **4-bit / g64 (Sparse Gather-before-Dequant)** | **`181.4 MiB` (`3.56×`)** | **`47.54 tok/s` (`96.9%`)** | **`3/3` exact match (`dense_fallback=0`)** ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)) |
| **32K Sync Decode** (vs. naive `QuantizedKVCache`) | 4-bit Sparse vs. Naive Dense 4-bit | `181.4 MiB` | `40.39` vs. `30.93 tok/s` | **`+30.6%` faster** by preserving QSA top-2,048 sparsity |
| **Adaptive Sparse KV (`kv_bits="auto"`)** | BF16 `≤ 4,096`, 4-bit QSA `> 4,096` | Per-request | Short `54.7` / 8.9K auto-4-bit | Zero mid-generation cache conversion, `dense_fallback=0` |
| **Batched Rollout (`B=4`, 4K × 4)** | 4-bit / g64 Sparse KV | `95.6 MiB` | **`103.8 agg tok/s`** | Peak `26.53 GiB`, `dense_fallback=0` |

### 3. Single-Mac 48 GB On-Device 35B Training & RLVR (P3-2 & P3-3)

Training targets: 220 frozen-base `FrozenLoRALinear` modules (30 GDN + 40 Shared Expert + 40 Router, `rank=8`, `alpha=16.0`, `7.13M` params, **FP32 master weights** `27.19 MiB` cast to BF16 in forward) with all 256 routed experts frozen ([Plan 003](./docs/plans/003-phase3-serving-and-ondevice-rlvr.md), [Experiment 009](./docs/experiments/009-phase3-ondevice-rlvr-benchmark.md)):

| Benchmark / Run | Configuration | Wall Time / Step | Peak Unified Memory | Verification |
| :--- | :--- | ---: | ---: | :--- |
| **Stock `mlx-lm` GDN Autodiff** (`B=1, T=512`, no ckpt) | Pure MLX `gated_delta_ops` | OOM | `37.49 GiB` (OOM) | GDN alone takes `+4.13 GiB/layer` |
| **Stock `mlx-lm` GDN + `nn.utils.checkpoint`** (`B=1, T=512`) | Pure MLX + Chunked-64 Loss | `19.45 s/step` | `27.98 GiB` | 440/440 grads reached |
| **P3-2 Custom Metal `gated_delta_vjp` (`C=32`)** (`B=1, T=512`) | **Chunk-checkpointed MSL + Chunked-64 GRPO** | **`2.52 s/step` (`7.63×`)** | **`25.02 GiB`** | FP32 CPU parity incl. $g_t = 0.0, \beta_t = 0.0$, 0 NaN |
| **P3-2 Stress Shapes** (`B=2, T=512` / `B=1, T=1024`) | Custom Metal `gated_delta_vjp` + Chunked-64 | `4.77 s` / `5.04 s` | `26.25` / `25.81 GiB` | `> 11 GiB` headroom inside `37.44 GiB` wired limit |
| **P3-3 Full 64-Step GRPO RLVR Production Run** | `2,210`-item zero-leak pool (`445` prompts / `1,780` rollouts, `lr=1e-5`, $\beta_{\mathrm{KL}}=0.04$, 4-bit QSA rollouts) | **`89.1 min` total** (`64` updates: `57` GSM8K + `7` JCQA) | **`25.94 GiB`** | `0` NaN, `0` consecutive KL > 0.15, `0.000 GiB` leak |
| **Grid-Preserving 8-bit LoRA Merge** (`init_b_std=0.0`) | 180 × 8-bit `QuantizedLinear` + 40 × BF16 router | `0.78 s` on load | `23.49 GiB` (`+0.000 GiB`) | **`KL = 0.000000 nats`**, `top1 = 100.00%`, **`55.27 tok/s`** |

### 4. Downstream 600-Item Holdout Benchmark — Zero-Leak Verified (Base E3b vs. E3b+RLVR-64 vs. 4-bit B0)

Evaluated in isolated processes on the fixed 600-item holdout (`prompts_600.jsonl`, seed `42`, **0/600 overlap** with both the 128K calibration corpus and the 2,210-item RLVR pool). To prevent holdout overfitting, `adapters_step_0064.safetensors` was **pre-selected strictly from `grpo_metrics.jsonl` training logs** before running the 600-item evaluation ([Experiment 008](./docs/experiments/008-downstream-ja-benchmark.md), [Experiment 009](./docs/experiments/009-phase3-ondevice-rlvr-benchmark.md)):

| Metric | **Base E3b** (`23.49 GiB`) | **E3b + RLVR-64 Merged** (`23.49 GiB`) | **4-bit B0** (`31.67 GiB`) | RLVR vs. Base E3b | RLVR vs. B0 |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Active / 600-Item Peak RAM** | `23.49` / `24.98 GiB` | **`23.49` / `24.98 GiB`** | `31.67` / `33.13 GiB` | **`+0.000 GiB`** | **`-8.19` / `-8.15 GiB`** |
| **Decode Speed** (ELYZA eff. / long median) | `54.66` / `54.99 tok/s` | **`55.62` / `56.21 tok/s`** *(Stage 2)* | `57.05` / `57.23 tok/s` | No penalty (`--ja-guard` ON) | `97.5%` of B0 |
| **GSM8K** (`n=100`, main/test) | `90.00%` (90, trunc `4`) | **`94.00%`** (`93.00%` strict non-trunc\*; trunc `3`) | `95.00%` (95, trunc `0`) | **`+4.00 pp`** (`+4/-0`, strict `+3/-0`) | `-1.00 pp`, `p = 1.000` (n.s.) |
| **JCommonsenseQA** (`n=200`, valid-v1.3) | `93.00%` (186) | **`94.00%` (188)** | `94.50%` (189) | **`+1.00 pp`** (`+2/-0`, `p = 0.500`) | `-0.50 pp`, `p = 1.000` (n.s.) |
| **JMMLU Balanced 4-Domain** (`n=200`) | `73.50%` (147, trunc `44`) | **`74.50%` (149, trunc `40`)** | `77.50%` (155, trunc `21`) | **`+1.00 pp`** (Social `+6.0 pp`, STEM ties B0) | `-3.00 pp`, `p = 0.377` (n.s.) |
| **500-Item Auto-Graded Total** | `84.60%` (423) | **`86.20%` (431)** | `87.80%` (439) | **`+1.60 pp`** (`+20/-12`, `p = 0.215`) | **`-1.60 pp`**, **`p = 0.268` (n.s.)** *(gap erased)* |
| **ELYZA-tasks-100 Blind 20-Item Pairwise** | `6–8–6` vs. B0 | **`7–6–7` vs. Base E3b** | `6–8–6` vs. Base E3b | Exact `50.0% / 50.0%` dead heat | — |
| **ELYZA-100 Non-JIS Simplified Chinese** (`ja_guard=OFF`) | `11/100` (`18` chars) + `1` phrase | `13/100` (`26` chars) | `15/100` (`31` chars) | Base-model trait (not PLE 2-bit) | — |
| **ELYZA-100 Non-JIS Simplified Chinese (`--ja-guard` ON)** | — | **`0 / 100` (`0` chars, `0` mojibake)** | — | **100% blocked at `55.62 tok/s`** | — |

*\*Strict GSM8K audit:* Of RLVR's `+4/-0` wins over Base E3b, three (`gsm8k_020`, `gsm8k_073` rescued from `512 tok` truncation, and `gsm8k_093` beating both Base E3b and B0) are clean `stop` completions (`93.0%` strict non-truncated). One item (`gsm8k_004`) truncated at `**Step 4:` and matched gold `4` via numeric regex fallback.

---

## Architecture, Key Findings & Honest Limitations

### What Worked
- **Layer-1 PLE 2-bit/g64 Has No Quality Cliff (`-2.38 GiB` Reinvestment):** A 2×2 splice diagnostic ([005](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md)) showed that 96% of E2's KL loss came from 3-bit MoE experts rather than the `20.48B` PLE table. Dropping PLE to 2-bit/g64 freed `2.38 GiB` to promote the top **42.1% (`12,936 / 30,720`)** of MoE matrices (`up_proj`/`down_proj`) to 4-bit via MCKP (`--min-bits 3`, zero 2-bit MoE experts), cutting JA ΔPPL from `+15.11%` down to **`+0.64%`**.
- **M5 Pro NAX Numerical Precision Discipline:** On Apple M5 Pro GPUs, FP32 matrix multiplications execute at TF32-equivalent precision. Running calibration Hessian accumulation ($H = X^T X$) explicitly under `stream=mx.cpu` with FP64 accumulation avoids TF32 truncation drift while running faster than GPU for small reductions ([003](./docs/experiments/003-e1-vs-b0-comparison.md), [004](./docs/experiments/004-p0-2-e2-gptq-benchmark.md)).
- **Branchless V4 Mixed-Bit Metal Kernel (`fused_tiered_moe.py`):** Replacing 2-bucket pure-MLX `gather_qmm` with a single branchless `mx.fast.metal_kernel` during Decode (`T == 1`, automatic pure-MLX fallback for Prefill and CPU/Linux) recovered decode speed from `45.16` to **`54.69 tok/s`**.
- **QSA-Sparse Quantized KV (`kv_quant.py`):** Stock `mlx_lm.generate.maybe_quantize_kv_cache` silently no-ops on `qwen4_exp`'s `CacheList`, and raw `QuantizedKVCache` disables QSA sparse attention (`sparse=False`). Wrapping `qwen4_exp.Attention` with **Gather-before-Dequantize** (keeping the QSA Indexer in BF16 and dequantizing only the top-2,048 tokens) preserves 97% of BF16 speed at `3.56×` smaller KV memory, and pairs with `kv_bits="auto"` (`> 4,096` auto-switch) in `serve`.
- **2-State UTF-8 Non-JIS Japanese Guard (`ja_guard.py`):** Single-token static masking misses split-UTF-8 Simplified-Chinese characters (e.g., `裥 = [96000, 98]`, 2-byte prefix + 1-byte continuation). Adding a 2-state UTF-8 prefix state machine blocks 100% of single- and multi-token non-JIS Simplified-Chinese characters (`0 / 100` on ELYZA-100, `< 10 ms` cached startup, zero throughput penalty at `55.62 tok/s`) while remaining strictly opt-in (`--ja-guard` / `extra_body.ja_guard`).
- **Chunk-Checkpointed Custom Metal `gated_delta_vjp` (`C=32`, Zero Division):** Standard `mlx-lm` GatedDeltaNet autodiff OOMs at `37.49 GiB` without checkpointing and slows to `19.45 s/step` with checkpointing; naive $O(1)$ reverse-time state inversion divides by $g_t$ and diverges as $g_t \to 0$. Saving only chunk-boundary states every `C=32` steps and replaying forward inside each chunk achieves **`2.52 s/step` (`7.63×`)** at **`25.02 GiB`** with exact $g_t = 0.0$ / $\beta_t = 0.0$ stability.
- **Grid-Preserving 8-bit LoRA Merge + FP32 Master Weights (`training/lora.py`):** Naive `mx.quantize(dequant(W) + ΔW)` re-grids all 180 8-bit modules and casts FP32 scales down to BF16 post-hoc, injecting `0.0875 nats` KL even at `ΔW = 0`. Adding `round(ΔW / s)` directly to unpacked 8-bit integer codes (handling MLX's negative scales via `s != 0.0`, falling back per-group to BF16-aligned scales only on `[0, 255]` overflow) achieves **bit-exact `KL = 0.000000 nats` at `ΔW = 0`** and `+0.000 GiB` serving overhead. Keeping `lora_a`/`lora_b` in FP32 (`+40.78 MiB` incl. AdamW `m, v`) eliminates BF16 half-ULP swamping at `lr = 1e-5` (`827,123 / 827,124` elements in `|A| > 2^-6` updated on real E3b).

### Known Limitations & Honest Caveats
- **GSM8K Truncations (`4 → 3`) & Strict Audit (`93.0%` vs. `94.0%`):** Although GSM8K mean length dropped `-6.0%` (`238.4 → 224.1 tok`) and two prior truncation failures (`gsm8k_020`, `gsm8k_073`) were solved cleanly, total `512 tok` truncations fell `4 → 3` (short of the `≤ 1` Plan 003 target) because `gsm8k_004` became slightly longer and hit `512 tok` at `Step 4` (its regex fallback hit `4`, yielding `94.0%` raw vs. `93.0%` strict non-truncated).
- **ELYZA-100 Repetition Loops (`3 / 100` after RLVR):** Because the 64-step RLVR pool contained only GSM8K math + 1-letter JCQA multiple-choice items (no open-ended Japanese anchor), 3 free-form ELYZA prompts (`elyza_058`, `elyza_075`, `elyza_090`) entered repetition loops up to `1024 tok` (vs. `0 / 100` on Base E3b), even though blind 20-item Pairwise remained `7–6–7`. Because `--adapter` is **opt-in**, Base E3b + `--ja-guard` remains available with `0 / 100` truncations and `0 / 100` Chinese leaks for pure free-form Japanese serving, while E3b + RLVR adapter excels on math/MC workloads.
- **Thermal Throttling Sensitivity:** Running 600-item evaluation immediately after 89 minutes of continuous GPU RLVR training briefly throttled the first 7 minutes of Stage 1 (`jmmlu` at `27.7 tok/s`), pulling 600-item average throughput to `47.08 tok/s`, whereas cooled steady-state throughput remained `54.67 tok/s` (long median) and **`55.62 tok/s`** (`56.21 tok/s` median in Stage 2 with `--ja-guard` ON).

### Negative Results & Deliberate Rejections (Documented with Evidence)
- **P2-3 (Post-RoPE K/V WHT Rotation) — Skipped ([006](./docs/experiments/006-phase2-fused-and-kv-benchmark.md)):** K-only WHT cut 32K 4-bit KV KL by only `-5.7%` (`0.03373 → 0.03180`, below the `-15%` gate); K+V WHT cut decode speed by `-54.6%` (`21.58 tok/s`) and worsened KL (`0.03579`).
- **Inline MTP Self-Speculative Decoding — Deferred / No-Go ([007](./docs/experiments/007-p3-mtp-preflight-probe.md)):** Verified upstream `Qwen4` MTP forward, load-time 3-bit MTP MoE (`23.87 GiB`, $\alpha_1 = 0.7240$), and bitwise-exact (`diff = 0.0`) 30-layer GDN rollback, yet E2E speculative decode topped out at `61.18 tok/s` (`1.00×–1.08×` on Japanese) due to `T=3` MoE expert fan-out (`~2.4×` unique experts) and per-round Python host-rollback sync bubbles (`~4.8 ms/round`).
- **P0-3 (SpinQuant Learned Rotations) — Deferred:** With 42.1% of MoE matrices already promoted to 4-bit in E3b (`+0.64%` JA ΔPPL), dense rotations add decode overhead with diminishing upside.
- **Non-Goal: Tensor-Level CPU/GPU Offloading ([ADR-002](./docs/decisions/002-compute-split-and-quant-architecture.md)):** On Apple UMA, moving cold MoE experts to CPU does not increase bandwidth and hurts throughput via sync overhead.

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
# macOS (Apple Silicon — Metal inference, OpenAI server, calibration, on-device RLVR; pins mlx-lm @ ba37bdb78)
uv sync --extra mac --extra dev

# Linux x86_64 (CPU-only streaming quantization, MCKP allocation, unit tests)
uv sync --extra cpu --extra dev
```

### 1. OpenAI-Compatible Local Serving (`serve` — Zero Extra Web Dependencies)

```bash
# Serve E3b with Adaptive Sparse KV (BF16 <= 4K, 4-bit QSA > 4K) and opt-in Japanese guard
uv run --extra mac mlx-qwen4-edge serve models/p0-4-e3b-mixed-gptq \
  --rotated \
  --kv-bits auto \
  --default-ja-guard \
  --host 127.0.0.1 --port 8000

# Optional: load a trained RLVR LoRA adapter (losslessly merged into 8-bit bases by default;
# pass --no-merge-adapter to keep toggleable wrappers)
uv run --extra mac mlx-qwen4-edge serve models/p0-4-e3b-mixed-gptq \
  --rotated \
  --kv-bits auto \
  --default-ja-guard \
  --adapter models/rlvr/run_e3b_grpo_64steps/adapters_step_0064.safetensors
```

Supported endpoints: `POST /v1/chat/completions` (JSON + SSE `stream: true`, `extra_body.ja_guard`, `extra_body.kv_bits`, immediate cancel & GPU lock release on client disconnect), `GET /v1/models`, `GET /health`, plus CORS (`OPTIONS` preflight).

### 2. Single-Mac 48 GB On-Device RLVR (GRPO) Pipeline

```bash
# 1. Build leak-verified 2,210-item training pool (70% hard GSM8K + 30% JCommonsenseQA train, 0 overlap vs. holdout & calib)
uv run --extra mac mlx-qwen4-edge build-rlvr-pool models/rlvr/pool_2210.jsonl \
  --gsm8k-ratio 0.70 --seed 42

# 2. Run 64-step GRPO training on a single 48 GB Mac (peak ~25.94 GiB, ~89 min on M5 Pro)
uv run --extra mac mlx-qwen4-edge rlvr-train \
  models/p0-4-e3b-mixed-gptq \
  models/rlvr/pool_2210.jsonl \
  models/rlvr/run_e3b_grpo_64steps \
  --rotated --target-updates 64 --save-every 16 \
  --group-size 4 --lr 1e-5 --beta-kl 0.04 \
  --std-floor 0.25 --min-reward-std 0.05 --max-grad-norm 1.0 \
  --rollout-kv-bits 4
```

### 3. End-to-End Streaming Quantization & Evaluation Pipeline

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

### 4. Loading E3b (+ Optional Merged RLVR Adapter) in Python

```python
from pathlib import Path
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.runtime.qwen4_loader import load_qwen4_model, load_qwen4_tokenizer

with wired_memory_limit():
    # kv_bits: None (BF16), 4 / 8 (QSA-sparse), or "auto" (BF16 <= 4K, 4-bit > 4K)
    # adapter_path: optional P3-3 RLVR adapter (merge_adapter=True gives 0.0 decode overhead)
    model, meta = load_qwen4_model(
        Path("models/p0-4-e3b-mixed-gptq"),
        rotated=True,
        fused_metal=True,
        kv_bits="auto",
        adapter_path=None,
        merge_adapter=True,
    )
    tokenizer = load_qwen4_tokenizer(Path("models/p0-4-e3b-mixed-gptq"))
```

### 5. Running Tests & Lean 4 Verification

```bash
# Lint, type-check, and tests (Mac: 845 passed, 2 skipped | Linux CPU: 437 passed, 410 skipped)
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
  - [`003-phase3-serving-and-ondevice-rlvr.md`](./docs/plans/003-phase3-serving-and-ondevice-rlvr.md) — Phase 3: OpenAI Serving, `--ja-guard`, Metal `gated_delta_vjp` & Single-Mac RLVR (`Completed`)
- **Experiment Logs (`docs/experiments/`, written in Japanese with full numerical tables):**
  - [`001`](./docs/experiments/001-qwen4-architecture-audit.md) Architecture audit (56.82B / 1,466 tensors)
  - [`002`](./docs/experiments/002-p0-1-wht3b-benchmark.md) & [`003`](./docs/experiments/003-e1-vs-b0-comparison.md) E1 (WHT 3-bit) vs. B0 & M5 Pro NAX probe
  - [`004`](./docs/experiments/004-p0-2-e2-gptq-benchmark.md) E2 (128K GPTQ 3-bit)
  - [`005`](./docs/experiments/005-p0-4-e3b-mixed-bit-benchmark.md) E3b (`{3,4}`-bit MCKP + PLE 2-bit/g64)
  - [`006`](./docs/experiments/006-phase2-fused-and-kv-benchmark.md) Phase 2: Fused Metal (`54.69 tok/s`), 32K 4-bit Sparse KV (`3.56×`, NIAH `3/3`), P2-3 Skip
  - [`007`](./docs/experiments/007-p3-mtp-preflight-probe.md) Inline MTP self-speculative decoding pre-flight probe (No-Go / Deferred)
  - [`008`](./docs/experiments/008-downstream-ja-benchmark.md) 600-item downstream Japanese & reasoning benchmark (E3b vs. B0, blind `6–8–6`)
  - [`009`](./docs/experiments/009-phase3-ondevice-rlvr-benchmark.md) Phase 3: 48 GB single-Mac 64-step GRPO RLVR (`25.94 GiB` peak), 600-item holdout (GSM8K `90% → 94%` / strict `93%`, 500-item gap vs. B0 erased `p = 0.268`), and `--ja-guard` (`0/100` Chinese leaks at `55.62 tok/s`)

---

## License & Model Weights Notice

- **Code license:** Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](./LICENSE) for the full text.
- **Model weights are NOT bundled in this repository.** Users download `Qwen/Qwen4-35B-A3B` (and optionally `unsloth/Qwen4-35B-A3B-MLX-4bit` for baseline comparison) directly from Hugging Face; all model weights and derived checkpoints remain subject to the upstream `Qwen/Qwen4-35B-A3B` license terms.
