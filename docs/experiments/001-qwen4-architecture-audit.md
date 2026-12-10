# 001: `Qwen4-35B-A3B` 実モデル構造・特性・回転不変性監査レポート

- **調査日:** 2026-12-10
- **対象モデル:** `Qwen/Qwen4-35B-A3B`（比較参照: `mlx-community/Qwen4-35B-A3B-4bit`, `unsloth/Qwen4-35B-A3B-MLX-4bit`）
- **調査手法:** 16GB RAM ガードレールを遵守し、モデル本体は一切ロードせず、`config.json`・`model.safetensors.index.json` および全 33 シャードの safetensors ヘッダ（HTTP Range リクエスト）のみを取得・集計。

---

## 1. モデル全体スペック（実測値）

`Qwen4-35B-A3B` は通称「35B MoE（アクティブ 3B）」と呼ばれるが、実重みには **20.48B の N-gram Pattern Lookup Embedding（PLE）**・**0.86B の Multi-Token Prediction（MTP）**・**0.45B の Vision Encoder** が同梱されており、**総パラメータ数は 56.823B（BF16: 113.65 GB / 105.84 GiB）** に達する。

| 項目 | 実測値（`config.json` / ヘッダ集計） |
| :--- | :--- |
| Architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) |
| 総テンソル数 / シャード数 | 1,466 テンソル / 33 シャード（最大シャード 3.99 GB、最大単一テンソル 1.07 GB） |
| 総パラメータ数 / BF16 サイズ | **56.823 B** / **113.647 GB（105.842 GiB）** |
| Native Context Length | 1,048,576 tokens（1M、`rope_theta = 10,000,000`、`partial_rotary_factor = 0.25`） |
| 語彙サイズ（`vocab_size`） | 248,320（`tie_word_embeddings = false`） |
| 隠れ次元（`hidden_size`） | **2,048**（$2^{11}$） |
| レイヤ数（`num_hidden_layers`） | **40 層**（30 層 `linear_attention` [GDN] ＋ 10 層 `full_attention` [QSA]、4 層おき） |
| 残差構造（Hyper-Connections） | `hc_count = 4`（4 パス並列残差ストリーム: 8,192 次元）、`hc_lowrank = 256` |
| MoE 構成 | `num_experts = 256`（Top-8 active）＋ Shared Expert 1 基、`moe_intermediate_size = 512`（$2^9$） |
| N-gram Embedding（PLE） | `ngram_size = 3`, `ngram_vocab_size_base = 10,000,000`, `heads_per_ngram = 8`, `split_ngram_parts = 128`, `ple_embed_dim = 2048` |
| MTP（投機デコード内蔵ヘッド） | `mtp_num_hidden_layers = 1`（`full_attention` + MoE 1 層、約 0.859 B） |
| Vision Encoder | 27 層 ViT（`hidden_size = 1152`, `intermediate_size = 4304`, `out_hidden_size = 2048`、約 0.447 B） |

---

## 2. コンポーネント別パラメータ内訳（実測集計）

全 1,466 テンソルをカテゴリ別に集計した結果を以下に示す。**全体の 92.7% が `moe_routed_experts`（56.7%）と `ple_table`（36.0%）の 2 カテゴリのみに集中している。**

| カテゴリ | テンソル数 | パラメータ数 | 全体比率 | BF16 容量 | 量子化・メモリ戦略上の位置づけ |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`moe_routed_experts`** | 80 | **32.212 B** | **56.7%** | **64.425 GB** | **最優先圧縮対象**（WHT/SpinQuant + GPTQ + 活性自動 2/3/4bit） |
| **`ple_table`（N-gram）** | 131 | **20.480 B** | **36.0%** | **40.961 GB** | **第 2 の圧縮・オフロード対象**（128 分割・低ビット常駐 or mmap） |
| `embed_and_lm_head` | 2 | 1.017 B | 1.8% | 2.034 GB | 8-bit 維持推奨（精度影響大・容量小） |
| `linear_attn_gdn`（30 層） | 270 | 1.012 B | 1.8% | 2.023 GB | 8-bit 維持推奨（再帰状態劣化防止） |
| `mtp`（1 層） | 31 | 0.859 B | 1.5% | 1.717 GB | P2 ベースライン用（MoE 部 4-bit / 他 8-bit で ~0.5 GB） |
| `vision`（27 層 ViT） | 333 | 0.447 B | 0.8% | 0.893 GB | テキスト専用推論時は分離可能（残す場合 8-bit で ~0.45 GB） |
| `hyper_connection`（4 パス） | 323 | 0.343 B | 0.6% | 0.686 GB | **8-bit / BF16 維持必須**（残差ミキシングの要） |
| `sparse_attn_qsa`（10 層） | 90 | 0.286 B | 0.5% | 0.571 GB | 8-bit 維持推奨（Indexer / QKV 精度維持） |
| `moe_shared_expert`（40 層） | 160 | 0.126 B | 0.2% | 0.252 GB | **8-bit 維持必須**（全トークン常時活性） |
| `ple_proj_other` | 6 | 0.021 B | 0.0% | 0.042 GB | **8-bit / BF16 維持** |
| `moe_router`（40 層） | 40 | 0.021 B | 0.0% | 0.042 GB | **BF16 維持必須**（ルーティング崩壊防止） |
| **合計** | **1,466** | **56.823 B** | **100.0%** | **113.647 GB** | — |

> **核心的インサイト:** `moe_routed_experts` と `ple_table` を除く **繊細な全モジュール（Attention 40 層 + Hyper-Connections + Shared Expert + Router + Embed/LM Head + PLE Proj）の合計はわずか 2.83 B（5.0%）** しかない。これらを贅沢に **8-bit / BF16** に保護してもメモリ消費は **約 3.0 GB** に収まる。

---

## 3. アーキテクチャ特性と計算グラフ

```mermaid
flowchart TD
    In["Input Tokens (vocab 248,320)"] --> Emb["embed_tokens (248320 x 2048)"]
    Emb --> HCInit["4-Stream Residual Expansion (4 x 2048 = 8192)"]

    HCInit --> Block["40 Transformer Layers (30 GDN + 10 QSA)"]

    subgraph BlockDetail["1 Layer Internal Structure"]
        direction TB
        HCA["attn_hyper_connection (hc_count=4, lowrank=256)"]
        Attn{"Layer mod 4 == 3 ?"}
        GDN["Gated DeltaNet (30 layers)\nin_proj_qkv(8192x2048), conv1d(k=4),\nin_proj_z(4096x2048), in_proj_a/b(32x2048),\nout_proj(2048x4096)"]
        QSA["Qwen Sparse Attention (10 layers)\nindexer(budget=2048, compress=4),\nq_proj(8192x2048 w/ sigmoid gate),\nk/v_proj(512x2048), o_proj(2048x4096)"]
        PLE["Layer 1 Only: N-gram PLE\n128 shards x (1,250,028 x 128) = 20.48B\nkey_proj(8192x2048), value_proj(2048x2048), conv1d(k=4)"]
        HCM["mlp_hyper_connection (hc_count=4, lowrank=256)"]
        Router["MoE Router (256 x 2048, BF16)\nTop-8 Routed Experts"]
        Experts["256 Routed Experts\ngate_up_proj: [256, 1024, 2048]\ndown_proj: [256, 2048, 512]"]
        Shared["1 Shared Expert (512 hidden, 8-bit)\n+ shared_expert_gate(1 x 2048)"]

        HCA --> Attn
        Attn -- "No (30 layers)" --> GDN
        Attn -- "Yes (10 layers)" --> QSA
        GDN --> PLE
        QSA --> HCM
        PLE --> HCM
        HCM --> Router
        HCM --> Shared
        Router --> Experts
    end

    Block --> Head["lm_head (248320 x 2048)"]
    Block -.-> MTP["MTP Head (1 Full-Attn + MoE layer, 0.86B)\nP2 Speculative Decoding Baseline"]
```

### 3-1. ハイブリッドアテンション（GDN 30 層 + QSA 10 層）
- **Gated DeltaNet（`linear_attention`, 層 0,1,2, 4,5,6, ..., 36,37,38）:**
  - 定数サイズの再帰状態（`linear_num_key_heads = 16`, `linear_num_value_heads = 32`, `head_dim = 128`, `conv_kernel_dim = 4`, `mamba_ssm_dtype = float32`）を保持。長コンテキストでも KV キャッシュが増加しない。
- **Qwen Sparse Attention（`full_attention`, 層 3, 7, 11, ..., 39）:**
  - `num_attention_heads = 16`, `num_key_value_heads = 2`（GQA 8:1）, `head_dim = 256`、`q_proj` は出力ゲート込みで `[8192, 2048]`。
  - 専用 `indexer`（`index_qk_proj [640, 2048]`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`）で過去トークンブロックから高関連領域のみを選択し、1M コンテキストでも KV 計算・メモリを抑制する。
- **P3 への示唆:** KV キャッシュを持つのは 40 層中 10 層のみかつ既にブロック圧縮済みのため、KV 圧縮（P3）の優先度は低く、まずは重み容量（P0）が最大のボトルネックである。

### 3-2. Hyper-Connections（4 パス並列残差ストリーム）
- `attn_hyper_connection` / `mlp_hyper_connection` が全 40 層＋MTP に配置され、残差ストリームを $4 \times 2048 = 8192$ 次元で保持する。
- 各サブブロック前後で `hc_norm [8192]` → `input_mix_weight_down [256, 8192]` → `input_mix_weight_up [8192, 256]` と `block_inject_weight [4, 8192]` により動的にストリーム間混合を行う。

### 3-3. N-gram Pattern Lookup Embedding（PLE）の格納形式（重要発見）
- `config.json` では `ple_layer_ids: [2]` と記載されているが、**実テンソル名は 0-indexed の Layer 1**（`model.language_model.layers.1.ple.*`）に格納されている。
- **テーブル本体（20.480 B / BF16 40.96 GB）:**
  - `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`
  - **128 個の均等シャード**に分割されており、各シャードの形状は **`[1250028, 128]`（BF16 で 320.01 MB）**。
  - `model-00001-of-00033.safetensors`〜`model-00011-of-00033.safetensors` に連続配置されており、128 分割のまま 1 シャード（320 MB）ずつストリーミング量子化できる。
  - 補助メタテンソルとして `layer_multipliers [3] (I64)`, `ngram_heads_offsets [16] (I64)`, `ngram_heads_vocab_sizes [16] (I64)` が `shard 33` に存在する。
- **推論時の性質:** 1 トークンあたり参照されるのは 2〜3-gram × 8 ヘッド分の極少数行のみであり、**低ビット量子化常駐** または **OS ページキャッシュ依存の mmap / CPU オフロード** の双方と相性が良い。

### 3-4. MoE 構造と HF → MLX テンソル変換
- HF 原本では各層の 256 Experts がスタック格納されている：
  - `mlp.experts.gate_up_proj`: `[256, 1024, 2048]`（BF16: 1,073.74 MB / 層）
  - `mlp.experts.down_proj`: `[256, 2048, 512]`（BF16: 536.87 MB / 層）
- MLX（`mlx-lm` / Unsloth 形式）では `gate_up_proj` を `gate_proj [256, 512, 2048]` と `up_proj [256, 512, 2048]` に分割し、`SwitchLinear`（内部演算 `mx.gather_qmm`）として実行する。
- **重要な参考知見（`unsloth/Qwen4-35B-A3B-MLX-4bit` の構成）:**
  - Unsloth は `gate_proj / up_proj = 4-bit`、**`down_proj = 5-bit`**、Attention / Shared Expert / Hyper-Connections / Embed = `8-bit`、Router = `BF16` という混合精度を採用している。
  - `down_proj`（SwiGLU 積の直後）は外れ値スパイクが最も激しいため、**ここに WHT / SpinQuant 回転 ＋ GPTQ を適用することが 3-bit 以下での精度維持の生命線**となる。

---

## 4. アダマール変換適合性 & SpinQuant 回転不変性の境界分析

### 4-1. `mx.hadamard_transform` の次元適合性
MLX の `mx.hadamard_transform` は最終軸サイズ $n = m \cdot 2^k\ (m \in \{1, 12, 20, 28\},\ 2^k \le 8192\ \text{for f32} / 16384\ \text{for bf16/f16})$ をネイティブサポートする。

| 対象テンソル | 入力軸（量子化軸） | 適合性 | 備考 |
| :--- | ---: | :---: | :--- |
| `moe.gate_proj` / `up_proj` | `2048` ($2^{11}$) | **完全適合** | 入力 1 回回転で Top-8 Expert 全共有可能 |
| `moe.down_proj` | `512` ($2^9$) | **完全適合** | SwiGLU 後の外れ値分散に最重要 |
| `ple_table` (`shard_0..127`) | `128` ($2^7$) | **完全適合** | 行ベクトル単位の回転圧縮が可能 |
| `gdn.in_proj_*` / `qsa.qkv_proj` | `2048` ($2^{11}$) | **完全適合** | 8-bit 維持時は不要だが適用も可能 |
| `gdn.out_proj` / `qsa.o_proj` | `4096` ($2^{12}$) | **完全適合** | 同上 |
| `hyper_connection` | `8192` ($2^{13}$) / `256` ($2^8$) | **完全適合** | 8-bit 維持対象 |
| `vision` (`blocks.*`) | `1152` / `4304` | 非適用 | テキスト推論対象外または 8-bit 維持 |

### 4-2. Hyper-Connections 環境下での SpinQuant 回転不変性
従来の単一残差ストリーム Transformer（Llama 等）では、モデル全体を貫通する残差回転 $R_1 \in O(d)$ をオフライン吸収できる（QuaRot / SpinQuant の $R_1$）。しかし `Qwen4-35B-A3B` には以下の固有構造がある：
1. **4 ストリーム Hyper-Connections（`hc_norm [8192]` + `input_mix_weight_down/up`）:** 4 ストリーム結合後の要素別スケーリングと非線形ゲートにより、ナイーブな単一 $R_1$ 貫通には追加の重み吸収変換が必要。
2. **MoE Router（`gate.weight [256, 2048]`）:** ルーティング境界の数値誤差は Top-8 Expert 選択を離散的に反転させ得る。

**設計上の結論（Phase 1 方針）:**
- **局所厳密回転（Local Exact Rotation）を第一採用とする：**
  - **MoE 入力回転 $R_{\text{in}} \in O(2048)$:** MoE ブロック入口（Router 分岐**後**、または Router 重みにも同回転 $W_{\text{router}}' = W_{\text{router}} R_{\text{in}}$ を吸収）で入力 $x$ に 1 回だけ回転 $x' = x R_{\text{in}}$ を適用し、256 Experts の `gate_proj` / `up_proj` すべてへ $W' = W R_{\text{in}}$ を事前適用。
  - **MoE 中間回転 $R_{\text{mid}} \in O(512)$:** `down_proj` 入力（`SiLU(gate) * up` の出力、次元 512）にオンライン WHT（または学習済み $R_{\text{mid}}$）を適用し、`down_proj` 重みへ $W_{\text{down}}' = W_{\text{down}} R_{\text{mid}}$ を事前適用。
  - **計算コスト:** Top-8 活性トークンに対し 1 層あたり $2048 \log_2 2048$（入力 1 回）＋ $8 \times 512 \log_2 512$（`down_proj` 入力）のみで、Metal `mx.hadamard_transform` ではデコード速度低下を 1〜3% 未満に抑えられる。
  - **数学的厳密性:** Hyper-Connections / GDN / QSA / Router の一切の非線形構造を壊さず、量子化前の等価性 $x W^T = (x R)(W R)^T$ が **100% 厳密に成立** する。

---

## 5. `mlx-lm` 互換性とメモリ容量試算（MacBook Pro M5 Pro / 48GB）

### 5-1. `mlx-lm` 対応状況
- 公式 `mlx-lm` には Qwen4 MoE（テキストおよび画像入力）対応 PR が追加されているため、Mac 側（`uv --extra mac`）では `qwen4_moe` 対応済みの `mlx-lm` バージョン（または公式 `main` リビジョン固定）を採用する。
- **MLX カーネル制約（重要）:** `mx.gather_qmm(x, w, scales, biases, ..., bits=b)` は 1 つのスタック重み `w` に対して単一の `bits` のみサポートする。したがって、P0-4（同一層内での Expert 別 2/3/4-bit 混合配分）は **Tiered Bucket SwitchLinear（高々 3 バケットへ Expert を再配置し最大 3 回の `gather_qmm` で実行）** として実装する。

### 5-2. 構成別メモリ容量試算（`affine`, `group_size=64` 時 +0.5 bit/param オーバーヘッド込み）

| 構成案 | MoE Routed (32.21B) | N-gram PLE (20.48B) | 繊細層 8-bit (2.83B) | MTP (0.86B) | Vision (0.45B) | **推計モデル容量** | 48GB での余白 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原本 BF16 | 64.4 GB | 41.0 GB | 5.7 GB | 1.7 GB | 0.9 GB | **113.7 GB** | 搭載不可 |
| 既存 4-bit MLX（目安） | ~18.1 GB | ~11.5 GB | ~3.0 GB | ~0.5 GB | ~0.4 GB | **~33.5 GB** | ~14.5 GB（余裕小） |
| **P0-1: WHT + 一律 3-bit（PLE 3-bit 常駐）** | 14.1 GB | 9.0 GB | 3.0 GB | 0.5 GB | 除外 | **~26.6 GB** | ~21.4 GB |
| **P0-4A: 自動混合（MoE 平均 2.7b + PLE 3b 常駐）** | 12.9 GB | 9.0 GB | 3.0 GB | 0.5 GB | 除外 | **~25.4 GB** | ~22.6 GB |
| **P0-4B: 自動混合（MoE 平均 2.7b + PLE 2b/g128）** | 12.9 GB | 5.8 GB | 3.0 GB | 0.5 GB | 除外 | **~22.2 GB** | **~25.8 GB** |
| **P0-4C: 自動混合（MoE 平均 2.7b + PLE mmap）** | 12.9 GB | ~1–2 GB（活性ページ） | 3.0 GB | 0.5 GB | 除外 | **~17–19 GB 常駐** | **~29–31 GB** |

> **結論:** 48GB Mac で **「長コンテキスト ＋ P1 日本語補助モデル / P2 ANE ドラフト ＋ 条件付き双曲空間 RL」** を余裕で同時稼働させるには、**MoE の 2.5–3.0 bit 化（P0-1〜P0-4）と PLE（20.48B）の低ビット化／mmap 併用の両輪**が最も費用対効果が高い。
