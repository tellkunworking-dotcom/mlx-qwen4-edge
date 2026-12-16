# 007: Phase 3 候補 B（内蔵 MTP 層による自己投機デコード）Mac M5 Pro 事前プローブ記録（No-Go / Deferred 確定）

## やさしい日本語の 5 行サマリ
1. **判定は No-Go（Deferred）確定：** 一次ソース確認済みの正確な `Qwen4-35B-A3B` 内蔵 MTP 実装を Mac M5 Pro 実機（E3b）上で E2E 計測した結果、最良の `K=2` でも実質 **`61.18 tok/s`（通常 Decode `54.15 tok/s` 比 `+13.0%`）** に留まり、Go/No-Go 基準（`< 63 tok/s` / `+15%` 未満）を下回りました。
2. **メモリ・受容率・GDN ロールバックの技術的成立性はすべて実証済み：** MTP の MoE 重みをロード時に 3-bit/g64 化することで常駐 **`23.87 GiB`（`≤ 24.0 GiB` 達成）** に収まり、平均 1-step 受容率は **$\alpha_1 = 0.7240$**（8-bit と完全一致・劣化 `0.0000`）を維持しました。
3. **GDN 30 層の正確な中間状態ロールバックも低コストで実現可能：** `gated_delta_step_packed_btree` 内に各ステップ $t$ のレジスタ状態を書き出す単一パス軌道カーネル（`gated_delta_step_packed_traj`）により、逐次 `T=1` と **ビット完全一致（`state_max_diff = [0.0, 0.0, 0.0]`）** かつ全 30 層合算 **`+0.63〜0.95 ms`** で実現できることを確認しました。
4. **速度が伸び悩んだ 2 つの物理的限界を特定：** ① 256-Expert MoE（Top-8）は `T=3` 検証時に約 2.4 倍の異なる Expert を DRAM から読むため純 GPU 時間だけで **`1.41×`（`18.54 → 26.19 ms`）** に膨らむこと、② 通常 Decode は `~4.8 ms` の Python グラフ構築を `mx.async_eval` で GPU 実行の裏に隠せる一方、投機デコードは受容判定・状態ロールバックの分岐で毎ラウンド同期が必須となり隠せないことです。
5. **特に日本語タスクでの改善幅がほぼゼロ（`1.00×〜1.08×`）：** Python コード生成では `69.53 tok/s`（`1.35×`）に達したものの、日本語 2 タスクは **`54.63〜59.64 tok/s`** に留まったため、Plan 003 は起票せず本知見のみ記録し、案 C（下流日本語ベンチマーク: E3b vs B0）へ切り替えます。

---

## 実験設計（仮説 → 変更 → 結果 → 考察）

- **実施日:** 2026-12-16
- **対象環境 ＆ モデル:**
  - **MacBook Pro (Apple M5 Pro / 48GB UMA)**、`uv --extra mac`（`mlx 0.32.5`, `mlx-lm @ ba37bdb78`）、`wired_memory_limit` 有効、`sysctl` 無変更
  - **ベースチェックポイント:** `E3b`（`models/p0-4-e3b-mixed-gptq` — MoE `{3,4}`-bit GPTQ + PLE 2-bit/g64 + 内蔵 8-bit `mtp.*` 75 テンソル `870.06 MiB`）
  - **コード影響:** なし（`src/`・`tests/` 未変更、スクラッチ検証のみ）
- **Go / No-Go 判定ライン（事前合意）:**
  - **GO（Plan 003 起票）:** 3-bit MTP MoE（常駐 `≤ 24.0 GiB`）で平均 $\alpha_1 \ge 0.65$ かつ実質 Decode 見込み **`≥ 68 tok/s`**（現行比 `+25%` 以上）。
  - **No-Go（Deferred・案 C へ切替）:** 実質 Decode 見込みが **`< 63 tok/s`**（`+15%` 未満）。
- **仮説:**
  1. E3b チェックポイントに既に含まれている内蔵 MTP 層（1 層 QSA + MoE、0.86B）の MoE 重みのみをロード時に 3-bit/g64 化すれば、33 シャード再変換なしで `≤ 24.0 GiB` に収めつつ $\alpha_1 \ge 0.65$ を維持できる。
  2. P2-1 Fused Metal を `B_eff = B * S`（`S ≤ 4`）へ拡張し、GDN 30 層に単一パス中間状態軌道カーネルを導入すれば、`T = 2, 3` 検証コストを抑えて `≥ 68 tok/s` を達成できる。
- **考察（なぜ No-Go となったか — 再調査防止の要点）:**
  1. **仮説 1 は完全成立:** 3-bit MTP MoE は `23.87 GiB`（`+391 MiB`）に収まり、$\alpha_1 = 0.7240$（8-bit と完全一致）、1 ステップ実行も `3.74 → 2.65 ms` へ高速化した。
  2. **仮説 2 の物理的壁（256-Expert MoE 帯域増 ＋ Python 同期バブル）:**
     - 密モデル（Dense LLM）では `T=1 → T=3` の重み読出量がほぼ `1.0×` だが、256-Expert / Top-8 の MoE では 3 トークンで活性化するユニーク Expert 数が約 2.4 倍に増え、Fused Metal `B_eff=S` 拡張後でも **純 GPU 時間だけで `18.54 ms (T=1) → 22.61 ms (T=2, 1.22×) → 26.19 ms (T=3, 1.41×) → 29.74 ms (T=4, 1.60×)`** と線形に重くなる（GDN 軌道カーネル自体の増分は `+0.63〜0.95 ms` と極めて小さい）。
     - さらに通常 Decode（`54.15 tok/s`）は `mx.async_eval` パイプラインにより Python 側の 40 層グラフ構築（`~4.8 ms`）を前トークンの GPU 実行の裏へ完全に隠蔽している。投機デコードではラウンド終端で受容数 `n_acc` をホスト判定して GDN/PLE/QSA をロールバックする依存関係があるため、この **`~4.8 ms` の CPU バブルが毎ラウンド露出** する（`T=3` 同期 `30.09 ms` ＋ `2×MTP 5.30 ms` ＝ `35.39 ms/round` → `2.198 / 0.03539 = 62.1 tok/s`、E2E 実測 **`61.18 tok/s`**）。
     - 仮に C++/Metal 静的グラフ実行環境（例: `ollama` 級の別ランタイム）で CPU バブルを理論上 `0.00 ms` まで潰せたとしても、`K=2` の純 GPU 上限は全体 `71.8 tok/s`・日本語 `~65 tok/s` に頭打ちとなるため、Python/MLX 実装コストに見合わない。
  3. **M5 Pro NAX の `T=1`（GEMV）対 `T=2`（GEMM）揺らぎ観察:** `mlx_lm` 標準（フック無し・MLX フォールバック同士）でも `T=1` と `T=2` の間で `max_logit_diff = 1.25` が生じ、接戦タイ（例: `20.0` vs `19.875`）で Greedy argmax が入れ替わることがある。GDN/PLE ロールバックフックや Fused Metal 拡張自体の追加誤差は `0.0000` だった。
  4. **将来の再検討条件:** もし将来 C++/MLX 静的ランタイムへ移行する、あるいはバッチ並列検証・Tree-Attention 型の高受容ドラフタ（`E[tok] ≥ 3.0`）が利用可能になった場合に限り、本プローブで実証済みの「一次確認済み MTP 順伝播式」「ロード時 3-bit MTP MoE」「単一パス GDN 軌道カーネル」を再利用できる。

---

<details>
<summary><strong>1. 一次ソース確認済み Qwen4 MTP 順伝播式 ＆ 重み結線仕様</strong></summary>

上流の 2 つの本番実装（`vllm-project/vllm`: `vllm/models/qwen4_exp/nvidia/mtp.py` ＋ `vllm/kernels/triton/fused_pre_fc_norms.py`、および `ollama/ollama`: `mlxrunner/model/qwen4_exp/mtp.go` ＋ `mlxrunner/mtp.go`）から一次確認した仕様：

1. **入力:**
   - `input_ids`: `[B, S]`（メインモデルが予測した次トークン $t_{i+1}$、または前段ドラフト $d_k$）
   - `hidden_states`: `[B, S, 8192]`（`hc_count * hidden_size` — メインモデル Layer 39 の **`hyper_connection_mixer` 適用前** 4 ストリーム隠れ状態。反復 2-step 目以降は MTP 自身の `multi_hidden` を入力）
2. **Pre-FC Norm（Gemma-style `1 + w`、全幅 RMSNorm）:**
   - チェックポイント `mtp.*` 内の全 9 個の BF16 Norm 重み（`pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `hc_norm` ×3, `q_norm`, `k_norm`, `q_layernorm`, `k_layernorm`）は raw HF 形式 `w`（例: `pre_fc_norm_embedding` 平均 `-0.8517`、`pre_fc_norm_hidden` 平均 `-0.3357`）のため、ロード時に `1.0 + w` を畳み込む。
   - `pre_fc_norm_embedding`: 全幅 `2048` RMSNorm、`pre_fc_norm_hidden`: 全幅 `8192` RMSNorm（グループ分割なし）。
3. **結合式（`residual_linear_shared`）:**
   ```python
   emb = fc_embedding(pre_fc_norm_embedding(embed_tokens(input_ids)))   # [B, S, 2048]
   h   = pre_fc_norm_hidden(hidden_states).reshape(B, S, 4, 2048)       # [B, S, 4, 2048]
   h   = fc_hidden(h) + emb[:, :, None, :]                              # 4 ストリーム共有 fc_hidden + 残差ブロードキャスト
   h   = h.reshape(B, S, 8192)
   ```
4. **MTP Decoder Layer ＆ 出力:**
   - `mtp.layers.0` は QSA `full_attention`（Indexer あり）＋ 256-Expert `SparseMoeBlock`（PLE なし）。
   - E3b チェックポイントの `mtp.layers.0.mlp.experts.gate_up_proj`（未分割 `[256, 1024, 512]`）は前半 `[:512]` が `gate_proj`・後半 `[512:]` が `up_proj`、`block_inject_weight` は `input_mix_weight_down` 末尾へ結合、`mtp.layers.0.mlp.gate`（8-bit/g64）はロード時 BF16 逆量子化。
   - `multi_hidden = mtp.layers.0(h, mask=mask, cache=mtp_cache)`
   - `sample_hidden = mtp.hyper_connection_mixer(multi_hidden)` → `logits = main_model.lm_head(sample_hidden)`
5. **MTP KV キャッシュ位置合わせ:**
   - スロット `S` は `(token[S+1], target_multi_hidden[S])` をペアリング。長さ `L` のプロンプトは `0 .. L-2`（`L-1` ペア）でプリフィルし、デコード初回はスロット `L-1` に `(t[L], H[L-1])` を投入して `d1 = t[L+1]` を予測する。

</details>

<details>
<summary><strong>2. 常駐メモリ ＆ 実測受容率（8-bit MTP MoE vs ロード時 3-bit MTP MoE）</strong></summary>

#### メモリ実測（`mx.get_active_memory()`）
| 構成 | 常駐メモリ (GiB) | E3b 比増分 (MiB) | `≤ 24.0 GiB` (G-RL-4) |
| :--- | ---: | ---: | :---: |
| E3b 単体 | `23.487` | — | PASS |
| E3b + 8-bit MTP（そのまま） | `24.337` | `+870.6` | FAIL |
| **E3b + ロード時 3-bit/g64 MTP MoE** | **`23.869–23.888`** | **`+382–401`** | **PASS** |

#### 受容率実測（4 プロンプト × 128 tok = 500 ステップ、同一 E3b Greedy 軌道）
| プロンプト | 8-bit $\alpha_1$ | **3-bit $\alpha_1$** | 8-bit $\alpha_2$ (joint) | **3-bit $\alpha_2$ (joint)** | 3-bit $\alpha_3$ (joint) | 3-bit $E[\text{tok}\mid K=1]$ | 3-bit $E[\text{tok}\mid K=2]$ | 3-bit $E[\text{tok}\mid K=3]$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja_explain` | 0.7120 | **0.7200** | 0.4880 | **0.4480** | 0.2480 | 1.720 | 2.168 | 2.416 |
| `ja_keigo` | 0.7040 | **0.7040** | 0.4560 | **0.4720** | 0.3040 | 1.704 | 2.176 | 2.480 |
| `en_tech` | 0.6640 | **0.6720** | 0.3680 | **0.3600** | 0.2080 | 1.672 | 2.032 | 2.240 |
| `code_py` | 0.8160 | **0.8000** | 0.6160 | **0.6160** | 0.4480 | 1.800 | 2.416 | 2.864 |
| **全体 (500 steps)** | **0.7240** | **0.7240** | **0.4820** | **0.4740** | **0.3020** | **1.724** | **2.198** | **2.500** |

</details>

<details>
<summary><strong>3. マイクロレイテンシ（同期 vs 純 GPU 限界）＆ 実機 E2E 投機デコード結果</strong></summary>

#### 数値一致検証
- **GDN 単一パス軌道カーネル（`gated_delta_step_packed_traj`, `T=3`）:** 逐次 `T=1` 実行に対し `state_max_diff = [0.0, 0.0, 0.0]`（全 3 ステップでビット完全一致）。
- **Fused Metal `B_eff = B * S` 拡張（`S=3` 単層）:** pure-MLX 2 バケット比 `up_proj max_diff = 0.000244`、`down_proj max_diff = 0.000061`（BF16 1 ULP 以内）。

#### マイクロレイテンシ（E3b @ `ctx=512`）
| 構成 | 同期 (ms) | 純 GPU パイプライン (ms) | 純 GPU 対 `T=1` 比 |
| :--- | ---: | ---: | ---: |
| Target `T=1`（Fused Metal） | 23.48 | **18.54** (`53.94 tok/s`) | `1.00×` |
| Target `T=2`（MLX 2-bucket fallback） | 29.27 | — | — |
| Target `T=2`（Fused `B_eff=2`, 通常 GDN） | 25.67 | 21.98 | `1.19×` |
| Target `T=2`（Fused `B_eff=2` + **GDN traj/rb**） | **26.45** | **22.61** | **`1.22×`** |
| Target `T=3`（MLX 2-bucket fallback） | 33.74 | — | — |
| Target `T=3`（Fused `B_eff=3`, 通常 GDN） | 29.14 | 25.63 | `1.38×` |
| Target `T=3`（Fused `B_eff=3` + **GDN traj/rb**） | **30.09** | **26.19** | **`1.41×`** |
| Target `T=4`（Fused `B_eff=4` + **GDN traj/rb**） | — | **29.74** | **`1.60×`** |
| MTP 1 層 + `lm_head`（8-bit / **3-bit**） | 3.74 / **2.65** | — / **2.21** | `0.12×` |

#### 実機 E2E 投機デコード壁時計計測（4 プロンプト × 192 tok・ラウンド内ホスト同期ゼロ・3-bit MTP MoE `23.87 GiB`）
| プロンプト | Plain E3b (tok/s) | `K=1` (tok/s / 倍率 / $E$) | **`K=2` (tok/s / 倍率 / $E$)** | `K=3` (tok/s / 倍率 / $E$) |
| :--- | ---: | ---: | ---: | ---: |
| `ja_explain` | 54.59 | 56.59 (`1.04×`, 1.63) | **54.63 (`1.00×`, 1.91)** | 52.38 (`0.96×`, 2.12) |
| `ja_keigo` | 55.36 | 57.27 (`1.03×`, 1.65) | **59.64 (`1.08×`, 2.05)** | 54.69 (`0.99×`, 2.20) |
| `en_tech` | 55.29 | 61.90 (`1.12×`, 1.77) | **64.96 (`1.17×`, 2.27)** | 63.62 (`1.15×`, 2.62) |
| `code_py` | 51.37 | 63.17 (`1.23×`, 1.80) | **65.50 (`1.28×`, 2.27)** | 69.53 (`1.35×`, 2.81) |
| **全体平均（実測 E2E）** | **54.15** | **59.73 (`1.10×`)** | **61.18 (`1.13×`)** | **60.06 (`1.11×`)** |
| *式推計（クリーン $E[\text{tok}]$ ＋ 同期 ms）* | *54.15* | *59.24 (`1.09×`)* | *62.11 (`1.15×`)* | *60.14 (`1.11×`)* |
| *参考：理論純 GPU 上限（CPU バブル 0 ms）* | *53.94* | *69.46 (`1.29×`)* | *71.81 (`1.33×`)* | *68.74 (`1.27×`)* |

</details>
