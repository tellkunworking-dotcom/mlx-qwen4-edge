# Plan 002: Phase 2 — Fused Mixed-Bit Metal カーネル ＆ Sparse 対応 KV キャッシュ量子化

- **Status:** Completed（**Gate 1 承認: 2026-12-14 / 全完了: 2026-12-15** — GitHub Issue: [#2](https://github.com/tellkunworking-dotcom/mlx-qwen4-edge/issues/2) / 実験ログ: [006-phase2-fused-and-kv-benchmark.md](../experiments/006-phase2-fused-and-kv-benchmark.md)）
- **Owner (Planner / Verifier):** Antigravity（Mac M5 Pro / 48GB）
- **Builder:** Claude Code（CT 109 `ml-sandbox` / 16GB）＋ Mac 実機カーネル数値・速度検証（Antigravity）
- **Target Checkpoint:** `E3b`（`models/p0-4-e3b-mixed-gptq` — MoE `{3,4}`-bit GPTQ + PLE 2-bit/g64、常駐 `23.56 GiB`・日本語 ΔPPL `+0.64%`）
- **References:**
  - Phase 1 マクロプラン: [001-phase1-quantization-pipeline.md](001-phase1-quantization-pipeline.md)
  - E3b 実機ベンチマーク: [005-p0-4-e3b-mixed-bit-benchmark.md](../experiments/005-p0-4-e3b-mixed-bit-benchmark.md)
  - 評価プロトコル & RL ゲート: [001-benchmark-protocol.md](../decisions/001-benchmark-protocol.md)
  - 計算分担 & 設計 ADR: [002-compute-split-and-quant-architecture.md](../decisions/002-compute-split-and-quant-architecture.md)
  - 数学基盤: [math-foundations.md](../math-foundations.md)

---

## 1. 事前実測プロファイル（Mac M5 Pro / E3b Ground Truth）

Phase 2 の最適化対象を推測ではなく実測で固定するため、MacBook Pro（M5 Pro / 48GB、`wired_memory_limit = 37.44 GiB`、`model.eval()`）上で E3b の 1 トークン Decode 内訳をプロファイルした。

### 1-1. 1 トークン Decode ゼロ同期アブレーション（`ctx = 128` / `4,940`）
※各層で `mx.eval()` を挟む細粒度計測は Metal コマンドバッファ同期（約 `160 µs/回` × 約 400 回）が支配的になるため、エンドツーエンドのゼロ同期アブレーションを正とする。

| 計測条件 | 1 tok レイテンシ（中央値） | 速度 | E3b 基準比差分 | 解釈 |
| :--- | ---: | ---: | ---: | :--- |
| **`stream_generate` E2（1 バケット 3-bit）** | `17.20 ms` | **`58.13 tok/s`** | **`-4.94 ms/tok`** | Phase 2 理論上限目安 |
| **`stream_generate` E3b（2 バケット `{3,4}`-bit）** | `22.14 ms` | `45.16 tok/s` | `0.00 ms`（基準） | 現在の本番ベースライン |
| 同期ループ E3b Full（`ctx=128`） | `24.23 ms` | `41.27 tok/s` | — | ホスト非同期パイプラインなし |
| 同期ループ E3b **WHT なし**（`R_in`/`R_mid` 恒等） | `24.01 ms` | `41.64 tok/s` | **`-0.22 ms/tok (-0.9%)`** | **オンライン WHT は既に極小** |
| 同期ループ E3b **1 バケット 3-bit**（`k=8` 単発） | `21.03 ms` | `47.56 tok/s` | **`-3.20 ms/tok (-13.2%)`** | 2 バケット GPU 二重実行コスト |
| 同期ループ E3b **1 バケット 4-bit**（`k=8` 単発） | `21.17 ms` | `47.23 tok/s` | **`-3.06 ms/tok (-12.6%)`** | 3-bit と 4-bit の差は `0.14 ms` のみ |
| 同期ループ E3b Full（`ctx=4,940` / QSA 発動） | `25.75 ms` | `38.84 tok/s` | `+1.52 ms/tok`（vs `ctx=128`） | 10 層 QSA スパース選択コスト |

**ボトルネック確定の 3 結論:**
1. **2 バケット `TieredBucketSwitchLinear` が `+4.94 ms/tok` の主因:**
   - 現行実装は 120 射影（40 層 × `gate/up/down`）ごとに、`bucket_3bit` と `bucket_4bit` の双方へ全 `k=8` スロットを流し（**計 16 GEMV = 2 倍の重み読込**、対象外スロットはダミー row 0 を計算して `mx.where` で破棄）、さらに 1 トークンあたり約 **1,200 個の余分な MLX グラフノード**（`~1.74 ms/tok` のホスト負荷）を生成している。
   - GPU 実計算削減（`~3.1–3.2 ms/tok`）＋ホストディスパッチ削減（`~1.7 ms/tok`）を単一の Fused Mixed-Bit Metal カーネルで同時に回収すれば、**`45.16 → 53〜57 tok/s`（B0 `50.2 tok/s` 超え）** が現実的に狙える。
2. **オンライン WHT（`mx.hadamard_transform`）は合計 `0.22 ms/tok`（<1%）:**
   - したがって **P2-1 では WHT を無理に Metal カーネルへ融合せず**、標準 `mx.hadamard_transform` を維持して実装リスク・保守コストを最小化する（必要時のみ将来検討）。
3. **`qwen4_exp` 固有の KV キャッシュ構造とトラップ（`qwen4_exp/layers.py:371-389` 実読で確認）:**
   - 30 層の GatedDeltaNet は定数状態（**`61.4 MiB`** / `B=1`）、KV が伸びるのは 10 層の QSA（`n_kv_heads=2, head_dim=256`、`20.0 MiB/1K tok`）＋ Indexer（`n_kv=1, d=128`、`5.0 MiB/1K tok`）のみ。
   - **重要発見:** `mlx-lm` 標準の `QuantizedKVCache` をそのまま挿すと、`qwen4_exp.Attention` 内の `sparse = ... and not quantized` により **QSA スパース選択（`token_budget = 2,048`）が無効化され、全 `kv_len` への密 SDPA に退行する**。よって Phase 2 では **QSA スパース選択を維持したまま量子化 KV を扱う専用ラッパー** が必須である。

---

## 2. ゴールとスコープ

### ゴール
1. **Decode 速度の回復（`> 50 tok/s` 達成）:** E3b の重みファイル（`models/p0-4-e3b-mixed-gptq`）を再量子化せずそのまま使い、単一 `mx.fast.metal_kernel` による混合 bit `gather_qmm` で **`45.16 → ≥ 52 tok/s`**（E2 比 `-10%` 以内・B0 超え）を数値等価（KL / ΔPPL 無劣化）で達成する。
2. **長文・RL 向け KV メモリ圧縮基盤の確立:** QSA の `O(budget=2048)` スパース性を保ったまま 10 層 KV キャッシュを `4-bit / 8-bit`（`group_size=64`）量子化し、128K コンテキストや将来 RL（8 軌道×32K〜64K ロールアウト）で **KV メモリを ~3.5× 削減** しつつ、48GB Mac（`wired_limit = 37.44 GiB`）内に収める。

### サブフェーズ構成（PR-D → PR-E → 条件付き PR-F）
1. **Sub-phase P2-1（PR-D）: Fused Mixed-Bit Metal `gather_qmm` カーネル**
   - `src/mlx_qwen4_edge/runtime/fused_tiered_moe.py` を新設。
   - **実行スコープ限定（Gate 1 技術ガード 1）:** カスタム `mx.fast.metal_kernel`（`FusedMixedBitSwitchLinear`）は **Decode（`T == 1` の GEMV、`sorted_indices=False`）専用** とし、**Prefill（`T > 1`、既に `1,170 tok/s`）および非 Metal 環境（`not mx.metal.is_available()`）は既存のゼロ同期 `TieredBucketSwitchLinear` へ自動フォールバック**する（CT 109 および Forgejo CI の `pytest` 完全通過を保証）。
   - 1 回の Metal カーネル起動で `bucket_id[e]` / `local_idx[e]` を GPU 上で参照し、各スレッドグループが担当する単一 Expert スロット（`k=8` 個のみ）の bit 幅（3-bit または 4-bit；一般化として 2-bit も対応可能）だけを復号・積和する。
   - 1 スレッドグループ = 1 Expert スロット × 出力行タイル のため **ワープ分岐（Warp Divergence）ゼロ**、ダミー row 0 読込ゼロ、ホスト側 MLX グラフノード 10× 削減。
   - **Mac M5 Pro 事前 MSL 実証契約（Gate 1 技術ガード 2）:** CT 109 上では MSL カーネルのコンパイル・実行検証ができないため、PR-D 投入前に Antigravity が Mac M5 Pro 上で **MLX `bits=3/4, group_size=64` の厳密ビットパッキング確認 ＋ 単一 `mx.fast.metal_kernel` プロトタイプのコンパイル通過・`TieredBucketSwitchLinear` との数値一致・目標レイテンシ達成** を実機確認し、検証済み MSL カーネルコードとグリッド／スレッドグループ設定を `## Ground Truth Contract` に埋め込んでから CT 109 へ指示する。
2. **Sub-phase P2-2（PR-E）: QSA スパース対応 Quantized KV キャッシュ**
   - `src/mlx_qwen4_edge/runtime/kv_quant.py` を新設（`mlx-lm` site-packages 本体は一切改変せず、`load_qwen4_model` のランタイムパッチとして注入）。
   - **QSA Indexer 保護（Gate 1 技術ガード 3）:** QSA Attention のスパース選択精度を守るため、**量子化対象は QSA Attention の K/V 本体（`cache[0]`, `20.0 MiB/1K tok`）のみ** とし、**QSA Indexer（`cache[1]`, `5.0 MiB/1K tok`）は BF16 のまま維持**する。
   - `kv_bits ∈ {4, 8}`, `kv_group_size = 64` に対応した `SparseQuantizedKVCache` と `SparseQuantizedAttentionWrapper` を実装。
   - Decode（`S == 1`）かつ `selection is not None` のとき、選択された `token_budget = 2,048` 行のみのパック済み K/V（1 層あたり約 `1.0 MiB`）を `mx.take` → 局所 `mx.dequantize` → MLX 標準 `mx.fast.scaled_dot_product_attention` へ渡す（独自 SDPA カーネル不要、QSA の `O(budget)` 速度と 4-bit メモリ削減を両立）。
   - 4K / 32K / 128K 単一系列および RL 8 軌道×32K 想定でのピークメモリ・Decode 速度・長文 KL / ΔPPL を実測検証。
3. **Sub-phase P2-3（PR-F / 条件付きゲート）: Post-RoPE K/V WHT 回転（`head_dim = 256`）**
   - **発動条件:** P2-2 の `kv_bits=4` 評価で、BF16 KV 比の品質劣化が **`ΔPPL > +0.5%` または `KL > +0.01 nats`** を超えた場合のみ着手する。
   - `head_dim = 256 = 2^8` を活かし、RoPE 適用後の `Q, K` へ `mx.hadamard_transform`（直交不変性 $(QR)(KR)^T = QK^T$）、`V` へ `mx.hadamard_transform`（SDPA 出力後に逆 WHT、$(A(VR))R^T = AV$）を適用して 4-bit KV 外れ値を分散する。モデル重みの再変換は不要。

### 明示的 Non-Goals（Phase 2 でやらないこと）
- **テンソル単位の CPU / GPU 異種デバイス配置:** UMA 環境で逆効果のため引き続き不採用（ADR-002 §5）。
- **独自 Flash Attention / SDPA Metal カーネルの自作:** MLX 標準 `mx.fast.scaled_dot_product_attention` を厳守する。
- **オンライン WHT の Metal カーネル融合:** 実測 `0.22 ms/tok`（<1%）のため費用対効果が低く、P2-1 スコープ外とする。
- **P0-3（SpinQuant 学習回転）および Pure Lean 4 証明:** 引き続き独立トラック／Deferred 扱い（Phase 2 で速度余白を回復後に再判定）。
- **`mlx-lm` site-packages の直接書き換え:** すべて `src/mlx_qwen4_edge/runtime/` のクリーンなモジュール置換・ラッパーで完結させる。

---

## 3. アーキテクチャ ＆ 実行フロー（Mermaid）

### 3-1. P2-1 Fused Mixed-Bit Metal カーネル ＆ P2-2 Sparse-Aware Quantized KV 構成

```mermaid
flowchart TB
    subgraph Decode["1-Token Decode on Mac M5 Pro (E3b: 23.56 GiB)"]
        direction TB
        In["Hidden State x (B, 1, 2048)"]
        In --> LayerType{"Layer Type\n(40 layers)"}

        LayerType -- "30 layers" --> GDN["GatedDeltaNet (Linear Attn)\nConstant State: 61.4 MiB"]
        LayerType -- "10 layers" --> QSA["QSA Attention + Indexer\n(budget = 2,048 tok)"]

        subgraph P2_2["P2-2: Sparse-Aware Quantized KV (cache[0])"]
            direction TB
            QKV["QuantizedKVCache\n4-bit or 8-bit / g64 (~3.5x smaller)"]
            Idx["QSAIndexer (cache[1], BF16)\nSelect top-512 blocks = 2,048 tok"]
            Gather["Sparse Gather (2,048 rows only)\n-> Local mx.dequantize (~1 MiB)"]
            SDPA["MLX Standard SDPA\nO(budget) speed + 4-bit memory"]
            Idx --> Gather
            QKV --> Gather --> SDPA
        end

        QSA --> P2_2
        GDN --> MoEIn["RotatedSwitchGLU Entry\nWHT R_in (0.22 ms total)"]
        P2_2 --> MoEIn

        subgraph P2_1["P2-1: Fused Mixed-Bit Metal gather_qmm (120 projs)"]
            direction TB
            Router["Top-8 Expert Indices (k=8)"]
            Dispatch{"Decode S=1 &\nMetal Available?"}
            Kernel["Single mx.fast.metal_kernel\nGrid: (tiles_N, k=8, B)\nEach TG reads bucket_id[e] once\n-> 3b OR 4b unpack (Zero Warp Divergence)"]
            Fallback["Existing TieredBucketSwitchLinear\n(Prefill sorted_indices=True / CT 109 CPU)"]

            Router --> Dispatch
            Dispatch -- "Yes (Mac Decode)" --> Kernel
            Dispatch -- "No (Prefill / CPU)" --> Fallback
        end

        MoEIn --> P2_1
        P2_1 --> Out["SwiGLU + WHT R_mid -> Down Fused Kernel\nTarget: >= 52 tok/s (+7 tok/s vs E3b)"]
    end
```

### 3-2. 開発・検証フロー（CT 109 実装 ↔ Mac M5 Pro Metal 検証）

```mermaid
flowchart LR
    Plan["Plan 002 Draft\n+ GitHub Issue #2"] --> G1{"Gate 1\nHuman LGTM"}
    G1 -- "LGTM" --> Probe["Antigravity\nPre-Flight Reality Probe\n(Metal kernel API / cache ABI)"]
    Probe --> CC["Claude Code (CT 109)\nPR-D / PR-E Implementation\n+ CPU Fallback & Unit Tests"]
    CC --> G25["Gate 2.5 (Antigravity on Mac M5 Pro)\n1. Diff & Math Review\n2. Metal Kernel Compile & Parity (<5e-3)\n3. Real E3b Speed & Long-Ctx Memory"]
    G25 -- "REJECT (max 2x)" --> CC
    G25 -- "PASS" --> G3{"Gate 3\nHuman Merge on Forgejo"}
```

---

## 4. メモリ予算 ＆ 速度ターゲット

### 4-1. 速度ターゲット（MacBook Pro M5 Pro / 48GB / `wired_memory_limit = 37.44 GiB`）

| 指標 | E2（1b 3-bit） | E3b 現行（2b MLX） | **P2-1 目標（Fused Metal）** | 検証基準 |
| :--- | ---: | ---: | ---: | :--- |
| Decode-512 中央値（3 回） | `58.13 tok/s` | `45.16 tok/s` | **`≥ 52.0 tok/s`（狙い `54–57`）** | B0（`50.2 tok/s`）明確超え |
| 5K Context Decode | — | `42.75 tok/s` | **`≥ 49.0 tok/s`** | QSA スパース維持 |
| 数値等価性（対 E3b 現行） | — | 基準 | **KL 差 `≤ 0.0005 nats` / Top-1 完全一致** | `assert_cpu_strict_and_gpu_nax` + 実機 `eval-compare` |

### 4-2. キャッシュメモリ予算（E3b 重み常駐 `23.56 GiB` ＋ `wired_limit = 37.44 GiB` → 残余 `13.88 GiB`）

| シナリオ | 総 KV トークン | BF16 KV + Idx + GDN | **P2-2 4-bit/g64 KV 適用後** | 削減量 | 37.44 GiB 枠内余裕 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 単一 32K（`B=1`） | 32K | `0.84 GiB` | **`0.40 GiB`** | `-0.44 GiB` | `+13.48 GiB` |
| 単一 128K（`B=1`） | 128K | `3.19 GiB` | **`1.41 GiB`** | **`-1.78 GiB`** | `+12.47 GiB` |
| 単一 512K（`B=1`） | 512K | `12.56 GiB`（逼迫） | **`5.48 GiB`** | **`-7.08 GiB`** | **`+8.40 GiB`** |
| **RL 8 軌道×32K（`B=8`）** | 256K | `6.74 GiB` | **`3.21 GiB`** | **`-3.53 GiB`** | **`+10.67 GiB`** |
| **RL 8 軌道×64K（`B=8`）** | 512K | `12.99 GiB`（LoRA 込み超過） | **`5.91 GiB`** | **`-7.08 GiB`** | **`+7.97 GiB`** |

※CT 109（RAM 16 GiB / 上限 14 GiB）では単体テストのみ実行し、35B モデル全体のロードや Metal 実行は行わない（`mx.metal.is_available()` で自動分岐）。

---

## 5. リスクと軽減策

| リスク | 影響 | 軽減策 |
| :--- | :--- | :--- |
| **Metal カーネルのビットパッキング不整合（3-bit の 32-bit 境界跨ぎ）** | 3-bit は `32 / 3` が割り切れず、32-bit word 3 個（96 bit = 32 要素）周期でパックされるため、復号式を誤ると出力が完全に破綻する | P2-1 実装前に Mac 実機で `mx.quantize(..., bits=3, group_size=64)` の exact bit layout を Pre-Flight Probe し、`Ground Truth Contract` にビット単位仕様を明記。最小ダミー行列で `mx.dequantize` 参照と max abs err `< 1e-4` を単体検証する。 |
| **M5 Pro GPU 最適化不足による速度伸び悩み** | 素朴なスカラー復号カーネルだと MLX 最適化済み `gather_qmm` より遅くなる恐れ | 1 スレッドグループ = 1 Expert スロット × 出力行タイル（例: `BN=8〜32`）、SIMD グループ協調積和（`simd_sum`）、`uint32` ベクトル化読込＋`group_size=64` 単位の `scale/bias` スカラーロードを採用。Gate 2.5 で必ず単一射影マイクロベンチ（目標 `< 175 µs`）と E3b 実機 Decode-512 を計測する。 |
| **CT 109 では Metal シェーダのコンパイル検証ができない** | Linux CPU 環境で MSL 構文エラーを検知できない | **Gate 1 技術ガード 2:** PR-D 投入前に Antigravity が Mac M5 Pro 実機で MSL カーネルプロトタイプのコンパイル・数値一致・目標レイテンシ達成を実証し、検証済み MSL コードとグリッド設定を `## Ground Truth Contract` へ埋め込んで CT 109 へ渡す。CT 109 は純 Python/MLX 参照・フォールバック・契約テストを全通し、Gate 2.5 で Mac 実機検証を完了する（AGENTS.md §4/§7）。 |
| **4-bit KV 量子化による長文精度劣化** | 32K+ で注目ヘッドのスコアが歪み、要約・Needle・KL が悪化 | まず `kv_bits=8`（ほぼ無劣化）と `kv_bits=4` を同一長文評価で比較し、`kv_bits=4` で `ΔPPL > +0.5%` または `KL > +0.01` なら条件付き **P2-3（Post-RoPE WHT K/V 回転）** を発動する。 |

---

## 6. Done Criteria（Phase 2 完了条件）

- [x] **P2-1（PR-D / `0360692`）:** `TieredBucketSwitchLinear` 内の分岐レス V4 MSL カーネルが E3b 実機で **Decode-512 中央値 `54.69 tok/s`（目標 `≥ 52.0` 達成）**、`T == 1` 全 907 tok 対 B0 KL が `-0.000717 nats` 改善、CT 109 / Mac 双方 `pytest` 0 failed・`ruff`/`pyright` 0 error。
- [x] **P2-2（PR-E / `956b4b1`）:** `SparseQuantizedAttention` + `make_qwen4_kv_cache`（Indexer BF16 保護・`kv_bits=None` 無傷）が `kv_bits ∈ {4, 8}`, `kv_group_size=64` で動作し、32K で **QSA スパース速度（`97.6%`、退行 `0`）を維持したまま KV 本体を `3.56×`（`-71.9%`）削減**、32K 針探し `3/3` 完全一致・RL `B=4` `103.8 agg tok/s` を [006-phase2-fused-and-kv-benchmark.md](../experiments/006-phase2-fused-and-kv-benchmark.md) へ記録。
- [x] **P2-3（PR-F, 条件付き — 正式 Skip 確定）:** Mac M5 Pro 2 変種プローブの結果、V1（K のみ WHT）は KL 改善 `-5.7%`（基準 `-15%` 未達）、V2（K+V WHT）は速度 `-54.6%`＆KL 悪化のため実測エビデンスに基づき Skip を確定し、実験ログ 006 へ根拠を明記。
- [x] **非回帰:** 既存の均一モデル（B0 / E1 / E2）・短文 `kv_bits=None`（`53.81 tok/s`）・全 `639 passed`（Mac）/ `249 passed`（CT 109）で 100% 維持。
