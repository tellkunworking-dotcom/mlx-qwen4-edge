# ADR-002: CT 109 / Mac 計算分担および Qwen4 量子化アーキテクチャ選定

- **Status:** Proposed（Gate 1 レビュー待ち）
- **Date:** 2026-12-10
- **Author:** Antigravity
- **Related:** [001-qwen4-architecture-audit.md](../experiments/001-qwen4-architecture-audit.md), [math-foundations.md](../math-foundations.md)

---

## 1. 決定 1: CT 109（CPU / 16GB）vs Mac（M5 Pro GPU / 48GB）の実行分担

### 背景
P0 の拡張により、データフリーな WHT（P0-1）だけでなく、**キャリブレーション推論に基づくヘッセ行列収集（GPTQ, P0-2）**・**学習型直交回転（SpinQuant, P0-3）**・**MoE ルーティング活性統計収集（P0-4）** が必要になった。

### 検討した選択肢
1. **案 A（全工程を CT 109 CPU/16GB で実行）:**
   - 35B+ モデルを 16GB RAM 上で 1 層ずつディスクスワップしながら順伝播・回転学習するのは I/O・CPU 計算ともに数十時間〜現実的でない遅延が発生し、RAM 14GB ガードレール超過リスクも高い。→ **却下**
2. **案 B（全工程を Mac M5 Pro 48GB で実行）:**
   - 実装・CI・層単位ストリーミング量子化のバッチ処理を Mac 側へ寄せると、Mac 本体環境を長時間専有し、CT 109 の「16GB メモリ強制ガードレール環境」としての役割が形骸化する。→ **却下**
3. **案 C（ハイブリッド計算分担 — 採用）:**
   - **「モデル全体の順伝播・GPU 最適化が必要な統計収集 / 回転学習」は Mac M5 Pro（48GB）で実行**し、**「アルゴリズム実装・単体テスト・小規模ダミー検証・層単位ストリーミング量子化（パッキング）」は CT 109（CPU / 16GB）で実行**する。

### 確定した役割分担とデータ境界（`rsync` 同期）

| 処理工程 | 実行環境 | 理由・メモリ根拠 | 受け渡し成果物 |
| :--- | :--- | :--- | :--- |
| 実装・`ruff`/`pyright`/`pytest`・ダミー小規模モデル E2E 検証 | **CT 109** | 16GB 制約下で常に安全性を検証可能 | Git（Forgejo / GitHub） |
| **P0-1:** WHT + 3-bit 層単位ストリーミング変換 | **CT 109** | データフリー・最大単一テンソル 1.07 GB（ピーク < 6 GB） | `/mnt/models/quantized/p0-1-wht3b/` → `rsync` → Mac |
| **P0-2/P0-4:** キャリブレーション順伝播（層別 $H = X^T X$ 統計 & Expert ルーティング活性ログ収集） | **Mac (M5 Pro GPU)** | 既存 4-bit（~33 GB）または P0-1 モデルを使い Metal GPU で数分〜十数分で全 40 層の統計を収集可能 | `stats/layer_{00..39}_hessian.npz`, `stats/moe_activity.json` → `rsync` → CT 109 |
| **P0-2:** 層別 GPTQ（Cholesky 誤差補償＋誤差上限検証＋3-bit パッキング） | **CT 109** | $H_{2048 \times 2048}$ は FP32 で 16 MB、$H_{512 \times 512}$ は 1 MB のみ。1 層ずつ読込・補償・保存でピーク < 6 GB | `/mnt/models/quantized/p0-2-wht-gptq/` → `rsync` → Mac |
| **P0-3:** SpinQuant 回転行列 $R_{\text{in}}, R_{\text{mid}}$ の Cayley 最適化 | **Mac (M5 Pro GPU)** | 勾配計算・STE 最適化を Metal GPU で高速実行（$R$ のサイズは層あたり数 MB のみ） | `stats/spinquant_rotations.safetensors` → `rsync` → CT 109 |
| **P0-4:** 混合 bit 自動配分ソルバー実行 & Tiered Bucket パッキング | **CT 109** | 10,240 Experts の最適化は CPU で < 1 秒、層別パッキングもピーク < 6 GB | `/mnt/models/quantized/p0-4-auto-mixed/` → `rsync` → Mac |
| 全実機推論・PPL / KL / CKA / 日本語 LLM-as-a-Judge ベンチマーク | **Mac (M5 Pro GPU)** | 最終ターゲット環境での実測 | `docs/experiments/NNN-*.md` |

> **注記（P0-2 ヘッセ統計の精度に関する補足）:** Mac 48GB 上で 4-bit ベースライン（B0）から抽出した活性共分散 $H = X^T X$ は、BF16 活性共分散と極めて高い相関（コサイン類似度 > 0.99）を持つため、113GB BF16 原本を全ロードせずに実用上十分な GPTQ ヘッセ統計を高速取得できる。必要に応じて特定層の BF16 ストリーミング参照検証も追加可能とする。

---

## 2. 決定 2: 回転アーキテクチャ（局所厳密回転 vs 全層貫通回転）

- **採用:** **MoE ブロック局所厳密回転（$R_{\text{in}} \in O(2048)$ ＋ $R_{\text{mid}} \in O(512)$）**
- **理由:**
  1. `Qwen4-35B-A3B` は 4 パス並列 Hyper-Connections（`hc_count=4`, `8192` 次元）と 30 層 Gated DeltaNet を持ち、単一残差ストリーム前提の全層貫通オフライン回転は数学的不変性の維持コストとバグ面積が大きい。
  2. 一方、総パラメータの **56.7%（32.21 B）** は MoE Routed Experts に集中しており、MoE 局所回転のみで最大の圧縮対象を 100% 厳密な数学的等価性（$x W^T = (x R)(W R)^T$）のもとで保護できる。
  3. 推論時の追加計算は 1 トークン・1 層あたり $R_{\text{in}}$ が 1 回（Top-8 Expert 共通）＋ $R_{\text{mid}}$ が 8 回（512 次元）のみで、Metal `mx.hadamard_transform` ならオーバーヘッドを数%未満に抑えられる。

---

## 3. 決定 3: MoE 活性ベース自動混合 bit の MLX 実行構造

### 課題
`mx.gather_qmm(x, w, scales, biases, ..., bits=b)` は 1 つの重みテンソル `w` に対して単一の `bits` 値しか受け付けない。

### 採用: Tiered Bucket `SwitchLinear`（最大 3 バケット）
- 各層の 256 Experts をソルバー出力（2-bit / 3-bit / 4-bit）に基づき **最大 3 つの連続バケット** へソート再配置して保存する：
  - `bucket_4bit`: 高活性・高感度 Expert 群（`bits=4`, `group_size=64`）
  - `bucket_3bit`: 標準 Expert 群（`bits=3`, `group_size=64`）
  - `bucket_2bit`: 低活性・低感度 Expert 群（`bits=2`, `group_size=64`）
  - メタデータ: `expert_to_bucket [256]`, `expert_to_local_idx [256]`
- 推論時は Top-8 選択インデックスを各バケットに振り分け、空でないバケットのみ最大 3 回 `mx.gather_qmm` を実行して合算する。
- **利点:** Expert ごとに 256 個の別テンソルを回すことなく、MLX 標準の fused Metal カーネル（`gather_qmm`）をそのまま活用でき、推論スループット低下を最小化できる。

---

## 4. 決定 4: 20.48B N-gram PLE テーブルの圧縮・ロード方針

実測監査により、Layer 1 の `ngram_embedding.shard_{0..127}.weight`（各 `[1250028, 128]`, 320 MB）が **全体の 36.0%（BF16 40.96 GB）** を占めることが判明した。
- **P0-1〜P0-3:** まずは全 128 シャードを 1 シャードずつストリーミング量子化（WHT 128 次元 + 3-bit `group_size=64` → 計 **9.0 GB** 常駐）し、推論速度と精度の基準線を計測する。
- **P0-4 拡張比較:** ① 2-bit / `group_size=128`（**5.8 GB** 常駐）と ② `mmap` ベース（オンデマンド行フェッチ、常駐 ~1–2 GB）をベンチマーク比較し、ADR-001 の G-RL-4（総常駐 $\le 24\text{ GiB}$）と decode tok/s の最適バランスを採用する。
