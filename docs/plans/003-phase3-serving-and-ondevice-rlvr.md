# Plan 003: Phase 3 — 実用推論レイヤ（OpenAI API・簡体字ガード）＆ 自作 Metal GDN 逆伝播による 48GB 単機オンデバイス RLVR

- **Status:** Completed（**Gate 1 承認: 2026-12-17 / Phase 3 完了: 2026-12-20** — GitHub Issue: [#3](https://github.com/tellkunworking-dotcom/mlx-qwen4-edge/issues/3) / 最終検証: [009-phase3-ondevice-rlvr-benchmark.md](../experiments/009-phase3-ondevice-rlvr-benchmark.md)）
- **Owner (Planner / Verifier):** Antigravity（MacBook Pro M5 Pro / 48GB）
- **Builder:** Claude Code（CT 109 `ml-sandbox` / 16GB）＋ Mac 実機 Metal カーネル・RLVR 検証（Antigravity）
- **Target Checkpoint:** `E3b`（`models/p0-4-e3b-mixed-gptq` — MoE `{3,4}`-bit GPTQ + PLE 2-bit/g64 + P2-1 Fused Metal、常駐 `23.49–23.56 GiB`・Decode `54.69–55.14 tok/s`）
- **References:**
  - Phase 1 マクロプラン: [001-phase1-quantization-pipeline.md](001-phase1-quantization-pipeline.md)
  - Phase 2 マクロプラン: [002-phase2-fused-kernels-and-kv-quant.md](002-phase2-fused-kernels-and-kv-quant.md)
  - 下流日本語 600 問ベンチマーク: [008-downstream-ja-benchmark.md](../experiments/008-downstream-ja-benchmark.md)
  - 評価プロトコル ＆ 強化ゲート: [001-benchmark-protocol.md](../decisions/001-benchmark-protocol.md)
  - 計算分担 ＆ 設計 ADR: [002-compute-split-and-quant-architecture.md](../decisions/002-compute-split-and-quant-architecture.md)
  - 数学基盤: [math-foundations.md](../math-foundations.md)

---

## 1. 背景と事前実測エビデンス（Mac M5 Pro Pre-Flight Probes）

Phase 1〜2 および実験 008（600 問 2 パス下流評価）により、`E3b` は 4-bit B0 比 **`-8.19 GiB`（`23.49 GiB` 常駐）・`55.14 tok/s`・ELYZA-100 ブラインド `6–8–6` 互角** を達成した。一方で、`v1.0.0` 外部公開前にプロジェクトの技術コアと実用製品品質をもう一段引き上げるため、事前実測（Probe 1 / Probe 2、`src/` 無変更）で以下 2 領域のボトルネックと解決策を定量特定した。

### 1-1. Probe 1 実測（48GB Mac 単機での凍結 E3b オンデバイス学習限界）
凍結 E3b（`23.49 GiB`、実語彙数 **`248,320`**）の 256 Routed Experts を凍結し、30 層 GDN（`in_proj_qkv`, `out_proj`）＋ 40 層 Shared Expert（`gate/up/down`）＋ 40 層 Router（`mlp.gate`）へ BF16 `rank=8` LoRA（**440 テンソル / `7.13M` パラメータ / `13.59 MiB`**）を付与して実測した。

1. **Autodiff / VJP 互換性と 2 つの MLX 制約（確定）:**
   - `RotatedSwitchGLU`（WHT ＋ `_gather_sort` ＋ `TieredBucketSwitchLinear` 純 MLX `gather_qmm` ＋ `_scatter_unsort`）は **そのまま全 440 テンソルへ勾配が到達**（`grad_norm > 0`, `nan = 0`）。P2-1 の V4 Metal カーネルは `T == 1` 専用のため、学習時の `T > 1` は自動で純 MLX 経路へフォールバックし無害。
   - **MLX 制約 A:** 素の `mx.checkpoint(fn)` は `nn.Module` の LoRA パラメータを追跡しないため、層チェックポイントには必ず **`nn.utils.checkpoint(layer, fn)`** を使う必要がある。
   - **MLX 制約 B:** Layer 1 の PLE 層が整数トークン列 `ids` を `gather` するため、`nn.utils.checkpoint` へ `ids` を引数渡しすると `[gather] Cannot calculate VJP with respect to indices` で失敗する。**`ids` と `mask` はクロージャ変数として閉じ込め、微分対象は `(layer.trainable_parameters(), h)` のみに限定**する必要がある。
2. **OOM と低速の真犯人は `GatedDeltaNet` 単体（コンポーネント単位切り分け、`B=1, T=512`）:**
   - `1× QSA Attention`: `+0.153 GiB` / `224.7 ms`
   - `1× SparseMoeBlock`（256 Experts）: `+0.355 GiB` / `453.0 ms`
   - **`1× GatedDeltaNet`（`mlx-lm` 標準 `gated_delta_ops`）: `+4.134 GiB` / 層・`342–734 ms`**（512 ステップ展開で FP32 状態 `[B,32,128,128]` × 512 本分を保持。QSA の 27 倍・MoE の 12 倍）。
   - `248,320` 語彙 FP32 Logits + Loss: `B=1, T=512` で `+1.417 GiB` → Chunked-64 で **`+0.982 GiB`**、`B=2, T=512` で `+2.834 GiB` → Chunked-64 で **`+1.426 GiB`（半減）**。
3. **全 40 層 LoRA 1 ステップ実測（TRUE `nn.utils.checkpoint`, `440/440` 非ゼロ勾配検証済み）:**
   - Stock `gated_delta_ops`（チェックポイントなし）: `B=1, T=512` で **`37.485 GiB` OOM**。
   - Stock `gated_delta_ops`（`nn.utils.checkpoint` ＋ Chunk-64）: `B=1, T=512` は `27.978 GiB` に収まるが **`19.45 s/step`（`26.3 tok/s`）** と極端に遅い。
   - O(1) 状態 Metal GDN VJP Proxy（`nn.utils.checkpoint` ＋ Chunk-64）: **`B=1, T=512` で `24.852 GiB`（`+1.35 GiB`）・`2.46 s/step`**（実逆伝播 Metal カーネル実装見込み **`~2.8–3.2 s/step` / `~25.0–25.5 GiB`**、Stock 比 **6〜7 倍高速・`-2.5〜3.0 GiB`**）。`B=2, T=512`（`25.611 GiB`）および `B=1, T=1024`（`25.285 GiB`）も `37.44 GiB` 枠内で 11 GiB 以上の余裕を残して完走。

### 1-2. Probe 2 実測（推論時「非 JIS 簡体字ロジットマスク」の即効性と盲点特定）
- 実験 008 で E3b（`12/100` 問）・B0（`15/100` 問）双方に発生したベースモデル由来の中国語混入に対し、`248,320` 語彙から非 JIS X 0208 CJK（`24,795` 件）＋ JIS 重複中国語固有複合語（`197` 件）＝ **`24,992` トークン（`10.06%`）** を事前マスク。
- **速度影響:** 純 GPU 加算 `17.7 µs/tok`、インターリーブ A/B 差分 **`+0.114 ms/tok`**（通常 `54.69 tok/s` 帯換算で `-0.3 tok/s` / 実質ゼロ劣化）。
- **品質と盲点特定:** 元の中国語混入 **12/12 件すべてが自然な日本語へ置換**（`虽小`→`小さく`、`快復并未`→`快復していない`、`关键な事実`→`重要なポイント`、`永远`→`永遠`）。一方、`elyza_045` で `大袈裟` を書こうとして `大袈裥` が 1 文字出現した原因をトークン実測で特定：**`裥 = [96000, 98]`（2 バイト UTF-8 断片 `0xE8 0xA3` ＋ 1 バイト `0xA5`）** という 2 トークン分割 UTF-8 であり、単一トークン静的マスクでは原理的に防げない。**2 状態の UTF-8 プレフィックス状態機械** で 100% 封鎖できることを確認した。

---

## 2. ゴールと 3 サブフェーズ構成（PR-G → PR-H → PR-I）

### ゴール
1. **実用推論基盤の完成（P3-1）:** 外部ユーザーやローカル IDE / アプリから即座に使える OpenAI 互換 API（`mlx-qwen4-edge serve`）、長文自動 4-bit 切替（適応的 Sparse KV）、および速度劣化ゼロ・簡体字混入 0% の状態付き `--ja-guard` を整備する。
2. **独自技術コアの確立（P3-2）:** 上流 `mlx-lm` に未実装の **チャンク境界チェックポイント方式 Custom Metal `gated_delta_vjp`** と **248K 語彙 Chunked-64 Loss / GRPO Logprob** を実装し、M5 Pro 48GB 単機での 35B ハイブリッド MoE 学習速度を Stock 比 **6 倍以上高速化**・メモリ増分を **`+2.5 GiB` 以内** に収める。
3. **48GB 単機オンデバイス RLVR の実証（P3-3）:** P2-2 の `B=4` 軌道ロールアウト（`103.8 agg tok/s`）と P3-2 学習カーネルを接続し、検証可能報酬（GSM8K `train` 正解＋冗長打ち切り防止）で E3b 上の LoRA を GRPO 学習。実験 008 の固定 600 問ホールドアウト上で **打ち切り解消・GSM8K/JMMLU 正答率改善・ELYZA 品質維持・推論速度/メモリ無劣化** を実証する。

### サブフェーズ詳細 ＆ 技術ガード

#### Sub-phase P3-1（PR-G）: 実用推論レイヤ（`--ja-guard` / Adaptive Sparse KV / OpenAI 互換 `serve`）
1. **状態付き非 JIS 簡体字ガード (`src/mlx_qwen4_edge/runtime/ja_guard.py`):**
   - **Opt-in 徹底:** 既定は無効（中国語タスク・多言語ベンチを壊さない）。CLI は `--ja-guard`、API はリクエスト `extra_body.ja_guard`（またはサーバー既定フラグ `--default-ja-guard`）で制御。
   - **2 層封鎖設計:**
     - **Layer 1（静的単一トークンマスク）:** 非 JIS X 0208 CJK トークン ＋ JIS 重複中国語固有複合語トークンの `[vocab_size]` マスクを構築し、トークナイザ内容ハッシュ付きキャッシュファイル（例: `<cache_dir>/ja_guard_<hash>.npz`）へ保存することで 2 回目以降の起動を **`< 10 ms`** に短縮。
     - **Layer 2（2 状態 UTF-8 プレフィックス状態機械）:** 直前生成トークンが未完了 UTF-8 バイト列（1 バイトまたは 2 バイトのリードバイト）で終わった場合のみ発火（全トークンの `< 0.5%`）。事前計算テーブルから「現在の未完了バイト列と結合すると非 JIS CJK 文字を完成させる単バイト／後続トークン ID 群」のみを動的に `-inf` へ落とす。これにより `大袈裥`（`[96000, 98]`）等の分割 UTF-8 簡体字も **100% 封鎖** しつつ、通常の完結トークン列では追加コストゼロを維持する。
2. **適応的 Sparse KV ポリシー (`src/mlx_qwen4_edge/runtime/kv_quant.py` 拡張):**
   - **推論途中のキャッシュ変換は行わない（シンプル・バグゼロ優先）。**
   - リクエスト開始時に `estimated_total = prompt_tokens + max_tokens` を評価し、閾値 `adaptive_kv_threshold`（既定 **`4,096`**）を超える場合のみ 10 層 QSA へ `kv_bits=4, kv_group_size=64` の `SparseQuantizedKVCache` を割り当て、未満は BF16 キャッシュ（`kv_bits=None`、短文 `54.7 tok/s` 無傷）を維持する。
   - `load_qwen4_model` 起動時に `kv_bits="auto"`（または `kv_mode="adaptive"`）で `SparseQuantizedAttentionWrapper` を BF16 パススルー互換で装着しておき、リクエストごとの `make_cache(kv_bits=None | 4)` だけでゼロオーバーヘッド切替を実現する。
3. **OpenAI 互換ローカルサーバー (`src/mlx_qwen4_edge/server/openai_server.py` + CLI `serve`):**
   - **ゼロ追加重量依存:** FastAPI / uvicorn / starlette 等の新規重量依存は追加せず、Python 標準ライブラリ `http.server.ThreadingHTTPServer` ＋ 既存依存 `pydantic` で実装（CT 109 / Mac の `pyproject.toml` 依存をクリーンに保つ）。
   - **最小エンドポイント:**
     - `POST /v1/chat/completions`: 非ストリーミング JSON ＆ `stream: true` の **SSE（`text/event-stream`、`Cache-Control: no-cache`、終端 `data: [DONE]\n\n`）** 対応、`temperature` / `top_p` / `max_tokens` / `stop` / `enable_thinking` および `extra_body`（またはサーバー起動オプション `--default-ja-guard`, `--kv-bits`, `--adaptive-kv-threshold`）による `ja_guard` / `kv_bits` 制御をサポート。
     - `GET /v1/models`: ロード済みチェックポイント情報（モデル ID・量子化構成・コンテキスト上限）。
     - `GET /health`: 準備状態・`mlx` 常駐／ピークメモリ・`wired_memory_limit`・直近生成 `tok/s`・適応 KV 発火統計。
   - **外部クライアント（Open WebUI / Cline 等）実用堅牢性ガード（Gate 1 追記）:**
     1. **クライアント切断時の即時中断:** SSE 送信中または応答書出中に `BrokenPipeError` / `ConnectionResetError` を検知した場合、生成ループを即座に打ち切り（`try ... finally`）、GPU 推論ロックを確実に解放する。
     2. **CORS 対応:** `OPTIONS` プリフライト応答および `Access-Control-Allow-Origin` / `Access-Control-Allow-Headers` / `Access-Control-Allow-Methods` ヘッダを標準出力する（`--cors-origin` で設定可能、既定 `*`）。
     3. **SSE 準拠:** `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `Connection: keep-alive` および最終チャンク後の `data: [DONE]\n\n` を厳守する。
   - **単一 GPU 安全実行:** `wired_memory_limit` をサーバー寿命で保持し、`threading.Lock` により同時リクエストを安全に直列化（M5 Pro 48GB 上での二重推論 OOM を物理防止）。

#### Sub-phase P3-2（PR-H）: チャンク境界チェックポイント Custom Metal `gated_delta_vjp` ＆ Chunked-64 Loss
1. **数学仕様（数値安定・ゼロ除算なし）(`src/mlx_qwen4_edge/training/gated_delta_vjp.py`):**
   - `qwen4_exp` の GDN 順伝播（スカラー減衰 $g_t \in (0, 1]$、`Hk=16, Hv=32, Dk=Dv=128`）:
     $$s'_t = g_t s_{t-1}, \quad m_t = \langle s'_t, k_t \rangle, \quad \delta_t = \beta_t (v_t - m_t), \quad s_t = s'_t + \delta_t k_t, \quad y_t = \langle s_t, q_t \rangle$$
   - **純 O(1) 逆時間再計算（$s_{t-1} = (s_t - \delta_t k_t) / g_t$）の禁止:** $g_t \approx 0$ の記憶リセット時に $1 / g_t$ が発散し NaN / 勾配爆発を起こすため採用しない。
   - **チャンク境界チェックポイント方式（チャンク長 $C \in \{32, 64\}$、既定 $C = 32$）:**
     - **Forward Metal カーネル:** 既存 `gated_delta_kernel` と同一の 1 SIMD グループ（32 スレッド、各スレッド `float state[4]` レジスタ保持）で全 $T$ ステップを進め、チャンク境界 $t = mC$（$m = 0, \dots, \lceil T/C \rceil - 1$）の状態 $S_{mC}$ のみを `checkpoints [B, M, Hv, Dv, Dk]`（FP32）へ書き出す。
       - メモリ消費: $B=1, T=512, C=32$ で `16 × 2 MiB = 32 MiB/層`（$C=64$ なら `16 MiB/層`）— 素の `gated_delta_ops`（`4,134 MiB/層`）比 **129×〜258× 削減**。
     - **Backward Metal カーネル（逆チャンク $m = M-1 \dots 0$）:**
       1. 各チャンク開始時に境界状態 $S_{mC}$ をロードし、チャンク内 $C$ ステップのみを順方向再計算してローカル配列へ $s_{t-1}, s'_t, m_t, \delta_t$ を展開（割り算一切なし）。
       2. チャンク末尾から先頭へ逆伝播（随伴状態 $\bar{s}$ をレジスタ保持、初期値 $\bar{S}_{\text{out}}$）:
          $$\bar{q}_t \mathrel{+}= \bar{y}_t s_t, \quad \bar{s} \leftarrow \bar{s} + \bar{y}_t q_t, \quad \bar{\delta}_t = \langle \bar{s}, k_t \rangle, \quad \bar{v}_t = \beta_t \bar{\delta}_t$$
          $$\bar{\beta}_t \mathrel{+}= (v_t - m_t)\bar{\delta}_t, \quad \bar{m}_t = -\beta_t \bar{\delta}_t, \quad \bar{k}_t \mathrel{+}= \delta_t \bar{s} + \bar{m}_t s'_t$$
          $$\bar{s}' = \bar{s} + \bar{m}_t k_t, \quad \bar{g}_t \mathrel{+}= \langle \bar{s}', s_{t-1} \rangle, \quad \bar{s} \leftarrow g_t \bar{s}'$$
       3. $m = 0$ 完了後に $\bar{S}_0 = \bar{s}$ を書き出し、`dq, dk, dg, dbeta` の $D_v$ 軸（および `dq, dk` の $H_v \to H_k$ グループ軸）を決定論的 FP32 で集約する。
   - **Pre-Flight 実証契約（Gate 1 追記・P2-1 と同等の厳格ルール）:** PR-H を CT 109 へ投入する前に、Antigravity が Mac M5 Pro 実機上で `C=32` Metal `gated_delta_vjp` プロトタイプをコンパイル・実行し、FP32 CPU 参照 `gated_delta_ops` VJP に対する `dQ, dK, dV, dg, dbeta, dS0` の勾配一致（**$g_t = 0.0$ を含む境界ケースで NaN/Inf 0 件**）および実測速度を実証する。**検証済み MSL ソースコードと SHA-256 契約・グリッド設定を `## Ground Truth Contract` へ埋め込んでから CT 109 へ実装指示を渡す**こと。
   - **CT 109 / 非 Metal フォールバック:** `not mx.metal.is_available()` 時は純 MLX チャンクチェックポイント版（`mx.checkpoint` によるチャンク $C$ 単位 `gated_delta_ops`）へ自動フォールバックし、CT 109 上でも同一 API・同一勾配テストが 100% 通るようにする。
2. **Chunked-64 Cross-Entropy ＆ GRPO Logprob Loss (`src/mlx_qwen4_edge/training/chunked_loss.py`):**
   - `248,320` 語彙の `lm_head(h)` をシーケンス長 $T$ 方向へチャンク長 `64` ごとに分割し、`mx.checkpoint` で `logsumexp` と対象トークン `log_prob` のみ計算して FP32 ロジット全体（`2.83 GiB @ B=2, T=512`）をメモリに展開しない。
   - SFT 用 `chunked_cross_entropy` と RLVR 用 `chunked_token_logprobs`（＋ クリッピング済み GRPO 目的関数・参照 KL ペナルティ）を提供。
3. **Qwen4 LoRA ＆ チェックポイント学習ラッパー (`src/mlx_qwen4_edge/training/lora.py`):**
   - 凍結 E3b への BF16 LoRA 挿入（既定: 30 GDN `in_proj_qkv/out_proj` + 40 Shared Expert + 40 Router, `rank=8`、`13.59 MiB`）・`adapters.safetensors` 保存/読込。
   - Probe 1 で特定した 2 制約（`nn.utils.checkpoint(layer, fn)` ＋ Layer 1 PLE `ids` / `mask` のクロージャ閉じ込め）をカプセル化した `forward_hidden_checkpointed()` を標準提供。

#### Sub-phase P3-3（PR-I）: 48GB 単機オンデバイス RLVR（GRPO）パイプライン ＆ 実験検証
1. **データセット分離とリークゼロ自動検証 (`src/mlx_qwen4_edge/training/rlvr_data.py`):**
   - **訓練ソース（日本語忘却防止・Gate 1 追記）:** `openai/gsm8k` **`train` 分割**（`7,473` 問、評価は `test` 分割のため原理分離）を主軸としつつ、英語単独学習による日本語（JMMLU / ELYZA）忘却を防ぎ JMMLU の `96 tok` 打ち切り傾向もあわせて改善するため、**重複 0 件検証済みの日本語選択式 `train` データ（例: `yahoojapan/JGLUE` の `JCommonsenseQA` `train` 分割の一部、`valid` 評価と完全分離）を少量混合**する。
   - **強制リーク検査ゲート:** 学習開始前に、① 実験 008 固定 600 問ホールドアウト（`models/eval_downstream/prompts_600.jsonl`, `SHA-256: c322ff56b5d6526c...`）および ② P0-2 128K キャリブレーションコーパス（`models/calib/p0-2-calib-128k.jsonl`）に対する正規化完全一致 ＋ 45 文字部分一致スキャンを実行し、重複が **1 件でもあれば即時例外停止** する。
2. **検証可能報酬設計 (`src/mlx_qwen4_edge/training/rewards.py`):**
   - 簡体字除去は P3-1 `--ja-guard` へ完全委譲し、RLVR 報酬は **推論精度と簡潔性** に集中させる：
     - **R1（正確性報酬 `0.0` / `1.0`）:** 最終数値（`#### <num>` または `\boxed{...}` / 最終行数値抽出）の厳密一致。
     - **R2（形式・打ち切り防止報酬）:** `finish_reason == "length"`（`max_tokens=512` 打ち切り）に明確なペナルティ（例: `-0.3`）、指定フォーマットで完結かつ過度に冗長でない正解へボーナス（例: `+0.1`）。
     - **R3（選択式 1 文字遵守、補助時のみ）:** 「1 文字のみで回答」指示時に余計な解説を書かず記号のみで答えた場合に加点（実験 008 JMMLU の 44 件打ち切り対策）。
3. **単機 GRPO ループ (`src/mlx_qwen4_edge/training/grpo.py` + CLI `rlvr-train`):**
   - 1 イテレーションの流れ（すべて Mac M5 Pro 48GB 単機、`wired_memory_limit = 37.44 GiB` 内）:
     1. **Rollout Phase (`model.eval()`, P2-1 V4 Metal + P2-2 `B=4` バッチ生成):** 1 プロンプトに対しグループサイズ `G = 4`（または `2×4 = 8`）軌道をサンプリング（`temp=0.7, top_p=0.95, max_tokens=512`、実効 `~100 agg tok/s` で約 20 秒）。
     2. **Reference Logprob Phase（KL 正則化必須・Gate 1 追記）:** LoRA スケール `0.0`（`disable_lora`）の一時切替により **モデル再ロードゼロ（追加 RAM 0 GiB！）** で凍結 E3b 参照方策 $\pi_{\text{ref}}$ の Chunked-64 logprob を算出し、英語特化による日本語忘却を防ぐため **KL 正則化（$\beta_{\text{KL}} > 0$）を必須** とする。
     3. **GRPO Policy Update Phase (`model.train()`, P3-2 Metal GDN VJP + `nn.utils.checkpoint` + Chunked-64 Loss):** グループ内正規化 Advantage $A_i = (r_i - \mu_r) / (\sigma_r + \epsilon)$ に基づき、KL 正則化付きクリップ GRPO 損失（`β_KL = 0.04`）で勾配累積（マイクロバッチ `B=1` または `B=2`）し AdamW 更新。
   - **推論速度 `≥ 52 tok/s` 担保チェック（Gate 1 追記）:** 学習済み LoRA アダプタ（`13.59 MiB`）は `load_qwen4_model(..., adapter_path=...)` でホットロード可能にし、凍結 E3b 本体の `23.56 GiB` ベースラインを汚染しない。あわせて P3-3 検証時に **440 テンソル LoRA 装着時の Decode-512 実測が `≥ 52.0 tok/s` を維持できるかを実測確認** し、もし LoRA 呼出オーバーヘッドで `52 tok/s` を下回る場合は「非量子化層（Router 等）へのオンロード重みマージ」または「適用層絞り込み（例: 上位 N 層／GDN `out_proj`＋Shared Expert 等）」を評価して `≥ 52.0 tok/s` を満たす構成を最終採用する。

### 明示的 Non-Goals（Phase 3 でやらないこと）
- **256 Routed Experts の重み更新（フルファインチューニング / QLoRA 全層解除）:** 48GB 枠と 3-bit/4-bit パッキング制約を維持するため、Routed Experts は完全凍結とする。
- **純 O(1) 逆時間割り算型 GDN 逆伝播（$1 / g_t$）:** $g_t \approx 0$ での数値不安定リスクがあるため禁止（必ずチャンク境界チェックポイント方式）。
- **推論途中の動的 BF16→4-bit KV キャッシュ変換:** バグ面と再割り当てスパイクを避け、リクエスト開始時の `prompt + max_tokens` 閾値判定のみとする。
- **重量級 Web フレームワーク（FastAPI / vLLM 互換クラスタ機能等）の導入:** 依存肥大化を避け、ローカル単機利用に最適化した標準ライブラリ構成を厳守する。
- **モデル重み・LoRA アダプタ・データセットの Git コミット:** すべて `models/` 配下（Git 除外）に格納する。

---

## 3. アーキテクチャ ＆ 実行フロー（Mermaid）

### 3-1. Phase 3 全体アーキテクチャ（P3-1 実用推論 ＋ P3-2/P3-3 単機 RLVR）

```mermaid
flowchart TB
    subgraph P3_1["P3-1: Practical Serving Layer (Mac M5 Pro / E3b 23.56 GiB)"]
        direction TB
        Req["OpenAI Client / CLI"] --> Srv["mlx-qwen4-edge serve\n(stdlib ThreadingHTTPServer + GPU Lock)"]
        Srv --> KvDec{"prompt + max_tokens\n> 4,096 ?"}
        KvDec -- "No (Short)" --> BF16["BF16 KV Cache\n(54.7 tok/s intact)"]
        KvDec -- "Yes (Long)" --> Q4["QSA Sparse 4-bit KV\n(3.56x smaller, 0 fallback)"]
        BF16 --> Gen["E3b V4 Fused Metal Decode\n(+ Optional LoRA Adapter 13.6 MiB)"]
        Q4 --> Gen
        Gen --> GuardOpt{"ja_guard\nenabled?"}
        GuardOpt -- "Yes (Opt-in)" --> Guard["2-Layer Non-JIS Guard\n1. Cached Static Mask (24,992 tok)\n2. 2-State UTF-8 Prefix Automaton"]
        GuardOpt -- "No" --> SSE["SSE Stream / JSON Response"]
        Guard --> SSE
    end

    subgraph P3_23["P3-2 & P3-3: Single-Mac 48GB On-Device RLVR (GRPO)"]
        direction TB
        Data["GSM8K train (+ Format Tasks)\nAuto Leak-Check: 0 overlap vs Exp008 & Calib"] --> Roll["1. Rollout Phase (model.eval)\nP2-2 B=4 Batched Gen (~100 agg tok/s)"]
        Roll --> Rew["2. Verifiable Rewards\nNumerical Exact Match + Anti-Truncation"]
        Rew --> Ref["3. Ref Logprob (LoRA scale=0)\nZero Extra Model Load (0 GiB)"]
        Ref --> Upd["4. GRPO Update (model.train)\nnn.utils.checkpoint (ids/mask closed over)\n+ Metal Chunk-Ckpt gated_delta_vjp (C=32)\n+ Chunked-64 Logprob Loss (248K vocab)"]
        Upd --> Adapt["Save LoRA Adapter (13.6 MiB)\n(Base E3b 23.56 GiB Frozen)"]
    end

    Adapt -. "Hot-Load Adapter" .-> Gen
```

### 3-2. P3-2 チャンク境界チェックポイント `gated_delta_vjp` 数値安定データフロー

```mermaid
flowchart LR
    subgraph Fwd["Forward Metal Kernel (1 SIMD/row, 0 div)"]
        direction TB
        F1["Chunk 0 (t=0..C-1)\nSave S_0"] --> F2["Chunk 1 (t=C..2C-1)\nSave S_C"] --> F3["Chunk M-1\nSave S_(M-1)C"]
    end
    subgraph Bwd["Backward Metal Kernel (Reverse Chunks m=M-1..0)"]
        direction TB
        B1["Load S_mC (Checkpoint)"] --> B2["Local Forward Replay\n(t=mC..mC+C-1, no 1/g_t)"]
        B2 --> B3["Reverse Adjoint Pass\nCompute dQ, dK, dV, dg, dbeta\nPropagate adj state s_bar"]
    end
    Fwd -- "Boundary States S_mC\n(32 MiB/L @ T=512, C=32)" --> Bwd
```

---

## 4. メモリ予算 ＆ パフォーマンス目標

### 4-1. 計算・メモリ分担（CT 109 16GB vs Mac M5 Pro 48GB）

| 環境 | 役割 | ピークメモリ予算 | 実行上限 |
| :--- | :--- | ---: | ---: |
| **CT 109 (`ml-sandbox`)** | P3-1 / P3-2 / P3-3 実装、純 MLX フォールバック、`ruff`/`pyright`/`pytest`＋`Hypothesis`、サーバーモック・報酬・リーク検査テスト | **`< 2.0 GiB`**（小型ダミーモデルのみ） | `14.0 GiB` 上限厳守（35B ロード禁止） |
| **Mac M5 Pro (48GB)** | P3-1 実機 `serve`・簡体字 12/12 検証、P3-2 Metal MSL コンパイル・勾配一致・速度検証、P3-3 RLVR 学習 ＆ 実験 008 同一 600 問ホールドアウト評価 | **P3-1: `23.6–25.0 GiB`**<br>**P3-2/3: `25.0–27.0 GiB`** | `wired_limit = 37.44 GiB` 以内（`> 10 GiB` 余白維持） |

### 4-2. 学習ピークメモリ内訳（P3-2 / P3-3、E3b 凍結 `23.49 GiB` ベース）

| シナリオ | Base + LoRA + AdamW | GDN Chunk Ckpt (`C=32`, 層単位再計算) | Chunked-64 Logprob (`248K` 語彙) | **合計ピーク見込み** | `37.44 GiB` 枠余白 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`B=1, T=512`**（推奨マイクロバッチ） | `23.54 GiB` | `+0.40 GiB` | `+0.98 GiB` | **`~25.0–25.5 GiB`** | **`+11.9 GiB`** |
| **`B=2, T=512`**（並列マイクロバッチ） | `23.54 GiB` | `+0.80 GiB` | `+1.43 GiB` | **`~25.8–26.5 GiB`** | **`+10.9 GiB`** |
| **`B=1, T=1024`**（長思考軌道） | `23.54 GiB` | `+0.80 GiB` | `+1.05 GiB` | **`~25.5–26.2 GiB`** | **`+11.2 GiB`** |

---

## 5. リスクと軽減策

| リスク | 影響度 | 軽減策 |
| :--- | :--- | :--- |
| **MSL 逆伝播カーネルのレジスタ／スレッドグループメモリ不足** | 高 | チャンク長 `C=32`（`32×4` floats = 512B/スレッド）を既定にし、レジスタスピルが出る場合はチャンク内スクラッチをデバイス小バッファ（`32 MiB/層`、1 層実行ごとに解放）へ逃がす。Pre-Flight Probe で実機コンパイル＆速度確認後に CT 109 へ渡す。 |
| **RLVR の報酬ハッキング（短すぎ回答・日本語一般能力の忘却）** | 高 | 参照方策との KL ペナルティ（`β_KL > 0`）を必須化し、最終合格判定を GSM8K 単独ではなく **実験 008 の全 600 問（JCommonsenseQA / JMMLU / GSM8K / ELYZA-100）** で行う。 |
| **2 状態 UTF-8 ガードによる正当な日本語漢字の誤マスク** | 中 | JIS X 0208 全漢字（第 1・第 2 水準）＋ひらがな・カタカナ・ASCII・記号・絵文字をホワイトリスト保護し、ELYZA-100 および既存 `EVAL_PASSAGES` で誤ブロック 0 件を回帰テストで検証する。 |
| **サーバー同時リクエストによる GPU メモリ競合** | 中 | `ThreadingHTTPServer` 上でモデル推論全体を単一 `threading.Lock` で保護し、ヘルスチェック（`/health`）やモデル一覧（`/v1/models`）のみ非ブロックで応答する。 |
| **M5 Pro NAX TF32 による勾配・KL 比較の微小ドリフト** | 低 | `assert_cpu_strict_and_gpu_nax`（CPU FP32 厳格 `< 1e-4` / GPU NAX 許容）を P3-2 勾配テストへ最初から適用する（`AGENTS.md` §7）。 |

---

## 6. 完了条件（Definition of Done）

### P3-1（PR-G: 実用推論レイヤ — `3978d63` マージ済み）
- [x] `--ja-guard`（キャッシュ起動 `< 10 ms`＋ 2 状態 UTF-8 ガード）が Opt-in 動作し、ELYZA 混入 12 問および全 100 問（実験 009 Stage 2）で非 JIS 簡体字・中国語語句 **`0/100 件`（`大袈裥` 含む 100% 封鎖）**、Decode 速度 **`55.62 tok/s`**（劣化ゼロ）を確認。
- [x] 適応的 Sparse KV が `prompt + max_tokens ≤ 4096` で BF16（`54.7 tok/s` 無傷）、`> 4096` で `kv_bits=4`（`dense_fallback_over_budget_calls == 0`）を自動選択することをテスト・実機確認。
- [x] `mlx-qwen4-edge serve` が `/v1/chat/completions`（通常 ＆ SSE ストリーミング・`Cache-Control: no-cache`・`data: [DONE]\n\n`）、`/v1/models`、`/health`、CORS（`OPTIONS` プリフライト含む）、クライアント切断時の生成即中断＆GPU ロック解放で OpenAI クライアント互換動作し、追加重量依存ゼロで `ruff`/`pyright`/`pytest` 全通過。

### P3-2（PR-H: Custom Metal `gated_delta_vjp` ＆ Chunked-64 Loss — `a2f652b` マージ済み）
- [x] チャンク境界チェックポイント Metal `gated_delta_vjp`（`C=32`）が FP32 CPU 参照 `gated_delta_ops` VJP と `dQ, dK, dV, dg, dbeta, dS0` すべてで数値一致（**$g_t = 0.0$・$\beta_t = 0.0$ を含む境界ケースで NaN/Inf 0 件**）。
- [x] 凍結 E3b 全 40 層 LoRA（`440/440` テンソル非ゼロ勾配）の `B=1, T=512` 1 ステップが Mac M5 Pro 実機で **`2.52 s/step`（Stock `19.45s` 比 `7.63×` 高速）** かつ **ピーク `25.02 GiB`**（目標 `≤ 27.0 GiB`）を達成。
- [x] CT 109（純 MLX フォールバック）および Mac 双方で `ruff`/`pyright`/`pytest` 全通過、CT 109 ピーク RSS `< 14.0 GiB`。

### P3-3（PR-I: 48GB 単機オンデバイス RLVR ＆ 実験 009 検証 — `2c90179` ＋ FP32 LoRA マスター `792bbe9` マージ済み）
- [x] 訓練データ（`2,210` 問）と実験 008 固定 600 問（`70,306` 窓）および P0-2 128K キャリブ（`512,779` 窓）の **重複 0 件** を `assert_zero_leak` で自動担保。
- [x] Mac M5 Pro 単機（実測ピーク **`25.941 GiB`** ≤ `30.0 GiB`、`wired_limit = 37.44 GiB` 内、`89.1 分`、`NaN 0`）で 64 ステップ GRPO 学習を完走し、学習済み FP32 LoRA アダプタ（`27.2 MiB`）を Grid-Preserving 8-bit マージ（ゼロ更新 `KL = 0.0`）で E3b へ適用。
- [x] 実験 008 同一 600 問ホールドアウト評価（[009-phase3-ondevice-rlvr-benchmark.md](../experiments/009-phase3-ondevice-rlvr-benchmark.md)、事前確定 `adapters_step_0064.safetensors`）で以下を実測（残課題 2 点は過適合防止のため事後調整せず記録）：
  - **GSM8K 正答率向上（PASS）＆ 打ち切り削減（PARTIAL）:** `90.0% → 94.0%`（`+4/-0`、厳密完走ベースでも **`93.0%`**, `+3/-0` で目標 `≥ 93.0%` 達成）。打ち切りは `4 → 3 件`（`gsm8k_020`/`073` を救済、新規 `gsm8k_004` が `Step 4` で切断。目標 `≤ 1 件` には 2 件未達）。
  - **JCommonsenseQA / JMMLU の劣化なし（PASS）:** JCQA `93.0% → 94.0%`（`+2/-0`）、JMMLU `73.5% → 74.5%`（`+1.0 pp`、社会領域 `+6.0 pp`・打ち切り `44 → 40`）。500 問合算で 4-bit B0 との統計的有意差が消失（`p = 0.0259 → 0.2682` n.s.）。
  - **ELYZA-tasks-100 の日本語品質（PASS・残課題注記あり）:** `--ja-guard` 併用で非 JIS 簡体字・中国語混入 **`0/100 問`**。層化 20 問ブラインド比較は **`RLVR 7 勝 — 6 引き分け — Base E3b 7 勝`** で互角だが、自由記述アンカー未投入の影響で `1024 tok` 反復ループ `3 件`（`elyza_058, 075, 090`）が発生（`--adapter` は Opt-in 切替可能）。
  - **常駐メモリ `≤ 24.0 GiB`・Decode 速度無劣化（PASS）:** Grid-Preserving 8-bit マージ後、常駐 **`23.487 GiB`**（`--ja-guard` ON 時 `23.490 GiB`）・実効 Decode **`55.62 tok/s`**（中央値 `56.21 tok/s` ≥ `52.0 tok/s`）。
- [x] 各 PR（PR-G / PR-H / PR-I / FP32 LoRA マスター修正）で Gate 2.5 一次審査 `PASS` ＋ GitHub Issue `#3` への知識還元サマリ転記 ＋ Forgejo Gate 3 マージを完了。
