# 006: Phase 2 総合検証ログ（P2-1 Fused Mixed-Bit Metal カーネル ＋ P2-2 QSA スパース対応 Quantized KV ＋ P2-3 Skip 判定）

## やさしい日本語の 5 行サマリ
1. **P2-1（PR-D / マージ済み `0360692`）** にて、E3b の 2 バケット `{3,4}`-bit Decode を単一・分岐レス `mx.fast.metal_kernel`（V4 MSL）へ置換し、**常駐 `23.56 GiB` を維持したまま Decode-512 速度を `45.16 → 54.69 tok/s`（`+21.1%`、目標 `≥ 52.0` & B0 `50.2` 超え）** へ回復しました（`T == 1` 全 907 tok の対 B0 KL は `-0.000717 nats` 改善）。
2. **P2-2（PR-E / マージ済み `956b4b1`）** にて、`qwen4_exp` の QSA スパース選択（`budget = 2,048`）と BF16 Indexer を保護したまま 10 層 KV 本体を **Gather-before-Dequantize** で 4-bit / 8-bit 量子化し、**32K KV 容量を `645.0 → 181.4 MiB`（`3.56×` 圧縮 / `-71.9%`）**、Decode 速度を **BF16 比 `97.6%`（素の 4-bit 比 `+30.6%` 高速、全走査退行 `0`）** で維持しました。
3. 将来 RL 向けの **`B=4` 同時バッチ Decode（4K×4 軌道・4-bit KV）** も **`103.8 合算 tok/s`・KV 計 `95.6 MiB`・ピーク `26.53 GiB`（全走査退行 `0`）** で貫通し、既定 `kv_bits=None` の短文速度（`53.81 tok/s`）も完全無傷であることを確認しました。
4. **32K Needle-in-a-Haystack（非反復 31,722 tok・10% / 50% / 80%）** は BF16・8-bit・4-bit すべて **`3/3` 一字一句完全一致**（4-bit でも `47.54 tok/s`）を達成しました。
5. **P2-3（Post-RoPE K/V WHT 回転）** は Mac 実機 2 変種プローブの結果、K のみ WHT でも対 BF16 KL 改善が **`-5.7%`（`0.03373 → 0.03180`、基準 `-15%` 未達）**、K+V WHT は速度 `-54.6%`・KL 悪化と判明したため **エビデンス付きで Skip を確定** し、Phase 2（Plan 002）の目標をすべて完了しました。

## 人間の判断ポイント
- **① 実験ログ 006 の `main` コミット ＆ GitHub Issue `#2` クローズ承認:** 本ドキュメント（`docs/experiments/006-phase2-fused-and-kv-benchmark.md`）を `origin/main` へコミット・Push し、GitHub Issue `#2`（Plan 002）へ Phase 2 完了サマリを投稿してクローズしてよいか？
- **② 次のフェーズ（Phase 3 / 保留トラック）の優先順位:**
  - **案 A（Pure Lean 4 独立検証トラック `formal/*.lean`）:** Mathlib 禁止・`ELAN_HOME=/mnt/models/elan` で MCKP 予算制約・Tiered Bucket 全単射性・bit パッキング整合性を形式証明し、Phase 1–2 の構造保証を閉じる。
  - **案 B（P2 投機デコード — 内蔵 MTP 層活用 or GPU＋ANE ドラフト検証）:** E3b に既に 8-bit 保持済みの内蔵 MTP 層（1 層・0.86B）を使った投機デコードで、`54.7 tok/s → 80–100+ tok/s` を狙う。
  - **案 C（下流日本語ベンチマーク ＆ P1 日本語強化 / P0-3 再評価）:** ELYZA-tasks-100 / JCommonsenseQA 等で E3b 実運用モデル（`23.56 GiB` / `54.7 tok/s` / 32K 4-bit KV）の実力を定量測定し、次の一手を決める。

---

## 実験設計（仮説 → 変更 → 結果 → 考察）

- **実験期間:** 2026-12-14〜2026-12-15
- **対象環境 ＆ モデル:**
  - **MacBook Pro (Apple M5 Pro / 48GB UMA)**、`uv --extra mac`（`mlx 0.32.5`, `mlx-lm @ ba37bdb78`）、`wired_memory_limit = 37.44 GiB`、`sysctl` 無変更
  - **ベースチェックポイント:** `E3b`（`models/p0-4-e3b-mixed-gptq` — MoE `{3,4}`-bit GPTQ + PLE 2-bit/g64、常駐 `23.560 GiB`、日本語 ΔPPL `+0.64%`）
  - **最終 `main` コミット:** `956b4b1`（PR-D `0360692` ＋ PR-E `956b4b1` マージ済み、`pytest`: Mac **639 passed / 2 skipped / 0 failed**、CT 109 **249 passed / 392 skipped / 0 failed**）
- **仮説:**
  1. （P2-1）2 バケット `TieredBucketSwitchLinear` の `+4.94 ms/tok`（GPU 二重 `gather_qmm` `~3.20 ms` ＋ホストグラフ ~1,200 ノード `~1.74 ms`）を、スレッドグループ = 単一 Expert スロットの分岐レス単一 `mx.fast.metal_kernel` へ統合すれば、精度無劣化で `≥ 52.0 tok/s` へ回復できる。
  2. （P2-2）`qwen4_exp.Attention` に **Gather-before-Dequantize** ラッパー（`cache[0]` のみ 4/8-bit、`cache[1]` Indexer は BF16 保護）と `model.make_cache` 束縛を導入すれば、素の `QuantizedKVCache` で発生する非スパース退行（32K で `-26.5%` 失速）を完全に防ぎつつ KV 容量を 3.56× 圧縮できる。
  3. （P2-3 条件付き）4-bit KV の 32K 末尾劣化が大きい場合のみ、Post-RoPE WHT（`head_dim=256`）で外れ値を分散して改善できる。
- **考察:**
  1. **P2-1（Fused Metal）の数値・速度両立:** 分岐レス・アドレス空間非依存 V4 MSL（`const device` キャスト全廃で極小 `constant` バッファも完全コンパイル通過）により、**`45.16 → 54.69 tok/s`（`+21.1%`）** を達成。さらに `T == 1` 全 907 トークン（108,840/108,840 全射影で Metal 実行確認）の対 B0 KL は MLX `0.137837` → **Fused `0.137120`（`-0.000717 nats` 改善）** となり、IEEE FP32 累積が M5 Pro NAX TF32 より忠実であることを実証した。
  2. **P2-2（Sparse Quantized KV）の 32K / RL 効果:** 素の `QuantizedKVCache` が 32K で `30.93 tok/s` へ失速する問題を、`SparseQuantizedAttention` の Gather-before-Dequantize で **`40.39 tok/s`（同期ループ、BF16 比 `97.6%`）/ `stream_generate` 32K 針探し `47.54 tok/s`（BF16 `49.04 tok/s` 比 `96.9%`）** まで完全回復しつつ、KV 本体を `3.56×` 圧縮した。`B=4` 同時 Decode も `103.8 agg tok/s`・全走査退行 `0` で動作し、将来の RL 複数軌道ロールアウト基盤が整った。
  3. **P2-3（Post-RoPE WHT）を Skip 確定とした定量的根拠:** 32K 針探しは 4-bit 無回転時点で既に **`3/3` 一字一句完全一致**。また 32K 末尾 128 tok の ΔPPL は統計ブレ（5K `-1.59%` / 32K `+1.35%` / V1 `-1.15%`）が大きく、実態を表す対 BF16 KL では **K のみ WHT の改善幅が `-5.7%`（`0.03373 → 0.03180`、基準 `-15%` 未達）** にとどまった（8-bit KV でも MoE 40 層ルーティング境界感度により `0.01840` の床が存在）。一方 K+V 両方 WHT は逆 WHT コストで **`21.58 tok/s`（`-54.6%`）へ暴落かつ KL 悪化（`0.03579`）**。よって複雑性を増すだけの P2-3 は明確に Skip が合理的である。
  4. **32K Prefill ピークメモリ（`29.8 GiB`）の観察と将来の最適化余地:** 32K **Decode 時** は 4-bit KV が `24.37 GiB`（BF16 `24.85 GiB` 比 `-479 MiB`）と最小だった一方、32K **Prefill 時** は BF16 が `25.89 GiB`（`qwen4_exp` 組み込みの融合 `sparse_attention.indexed_attention` カーネル使用）なのに対し、4-bit / 8-bit は `29.1〜29.8 GiB`（`+3.2〜3.9 GiB`、`wired_limit 37.44 GiB` 内には約 7.6 GiB の余裕あり）となった。原因は `QUERY_BLOCK_SIZE = 128` チャンクで `(128, 2, 2052, 256)` の一時逆量子化バッファ＋MLX メモリプールが張られる点にあり、将来 128K+ 長文 Prefill でメモリをさらに締めたい場合は `QUERY_BLOCK_SIZE` を `64` または `32` へ縮小（または量子化版 `indexed_attention` カーネル導入）するだけで容易に削減可能である。

---

<details>
<summary><strong>1. Sub-phase P2-1（PR-D / Fused Mixed-Bit Metal カーネル）実測結果</strong></summary>

- **対象コミット:** `0360692`（`b51dc20`, `7ff02ab`, `a3ccbf6`）
- **MSL 契約（分岐レス・アドレス空間非依存 V4）:** `FUSED_34B_SOURCE` (`7515e7048e8b47b5`) / `FUSED_234B_SOURCE` (`5f76d82e0634fa99`)、`R=1, S_TG=4` (`TG=128`)

| 指標 | E2（1b 3-bit） | E3b 現行（2b MLX） | **E3b + P2-1（Fused Metal）** | 変化（vs E3b 現行） |
| :--- | ---: | ---: | ---: | :--- |
| 常駐アクティブメモリ | `24.365 GiB` | `23.560 GiB` | **`23.560 GiB`** | `0.000 GiB`（G-RL-4 維持 ✅） |
| Decode-512 ピークメモリ | `24.507 GiB` | `23.709 GiB` | **`23.710 GiB`** | `+0.001 GiB`（`≤ 24.0 GiB` ✅） |
| **Decode-512 中央値（3 回）** | `58.13 tok/s` | `45.16 tok/s` | **`54.69 tok/s`** (`[54.92, 54.61, 54.69]`) | **`+9.53 tok/s (+21.1%)`** ✅ |
| Decode-512 TTFT 中央値 | — | `204.7 ms` | **`195.4 ms`** | **`-9.3 ms`** ✅ |
| `T == 1` 全 907 tok 対 B0 KL | — | `0.137837` | **`0.137120`**（108,840/108,840 射影実行） | **`-0.000717 nats`（改善 ✅）** |
| `T == 1` 全 907 tok ΔPPL vs B0 | — | `+2.438%` | **`+2.317%`** | **`-0.121 pt`（改善 ✅）** |
| `pytest`（Mac / CT 109） | — | — | **601 passed, 2 skipped** / **211 passed, 392 skipped** | 0 failed ✅ |

</details>

<details>
<summary><strong>2. Sub-phase P2-2（PR-E / QSA スパース対応 Quantized KV キャッシュ）実測結果</strong></summary>

- **対象コミット:** `956b4b1`（`5674575`, `035c04a`）、`pytest`: Mac **639 passed / 2 skipped / 0 failed**、CT 109 **249 passed / 392 skipped / 0 failed**（ピーク RSS `0.51 GiB`）
- **Indexer 保護:** 全 10 `full_attention` 層で `cache[0]`（K/V 本体）のみ量子化、`cache[1]`（Indexer）は BF16 維持をアサート検証済み。

| シナリオ / 条件 | KV 本体 / Idx | 圧縮比 | Decode 速度 | ピークメモリ | `sparse_decode` / 全走査退行 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **短文 Opt-in 無傷** (`kv_bits=None`, `stream_generate`) | BF16 | `1.00×` | **`53.81 tok/s`** | `23.71 GiB` | パッチ未適用（無影響）✅ |
| 短文 `stream_generate` (`kv_bits=4`, 予算内) | 4-bit | — | **`53.00 tok/s`** | `23.71 GiB` | `dense_within_budget=660` / `0` ✅ |
| **5K `stream_generate`** (`4,813 tok`, `kv_bits=4`) | `28.1` / `25.0 MiB` | `3.56×` | **`49.22 tok/s`**（Prefill `769.9`） | `29.95 GiB` | `650` / **`0`** ✅ |
| **32K BF16 基準**（同期ループ / `stream_generate`） | `645.0` / `161.2 MiB` | `1.00×` | `41.38` / `49.04 tok/s` | Decode `24.85 GiB` | — |
| 32K 素の 4-bit（ラップなし参考・非スパース退行） | `181.4` / `161.2 MiB` | `3.56×` | ❌ `30.93 tok/s`（`-26.5%`） | Decode `24.85 GiB` | 退行あり ❌ |
| **32K Sparse 8-bit/g64**（公式 PR-E） | `342.7` / `161.2 MiB` | **`1.88×`** | **`40.03`** / `45.00 tok/s` | Decode `24.53 GiB` | `250` / **`0`** ✅ |
| **32K Sparse 4-bit/g64**（公式 PR-E） | **`181.4`** / `161.2 MiB` | **`3.56×` (`-71.9%`)** | **`40.39`** / **`47.54 tok/s`** | **Decode `24.37 GiB`** | `250` / **`0`** ✅ |
| **RL `B=4` 同時 Decode** (`4K×4`, `kv_bits=4`) | **`95.6 MiB`**（4 軌道計） | `3.56×` | **`103.8 agg tok/s`**（`38.53 ms/step`） | **`26.53 GiB`** | `130` / **`0`** ✅ |

</details>

<details>
<summary><strong>3. 32K Needle-in-a-Haystack（3 位置）＆ 32K 末尾 PPL/KL ＆ P2-3（Post-RoPE WHT）Skip 判定エビデンス</strong></summary>

- **32K 針探し条件:** 非反復の多様な日英文書 `31,722 tok` の 10% (`7492-ALPHA`)・50% (`青い鯨が三度鳴く`)・80% (`23時47分・第9格納庫`) に 3 事実を埋込、`stream_generate` (`temp=0.0`) で抽出。
- **32K 末尾評価条件:** 非反復自然文 `32,000 tok` プレフィックスに続く実継続 `128 tok`（位置 `32,000..32,128`）で BF16 KV 基準との KL / ΔPPL / Top-1 を算出。

| 条件（`32K` / E3b） | 32K 針探し | 32K Decode (`stream_generate`) | 32K 末尾 PPL | 対 BF16 ΔPPL | 対 BF16 KL | Top-1 | 3 軸 P2-3 ゲート判定 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **BF16 (`kv_bits=None`)** | **`3 / 3`** ✅ | `49.04 tok/s` | `4.8921` | 基準 | `0` | `100.0%` | 基準 |
| **8-bit/g64（回転なし）** | **`3 / 3`** ✅ | `45.00 tok/s` | `4.7907` | `-2.071%` | `0.01840` | `94.53%` | ゼロ劣化オプション |
| **4-bit/g64（現行・回転なし）** | **`3 / 3`** ✅ | **`47.54 tok/s`** | `4.9583` | `+1.354%` | `0.03373` | `92.97%` | **採用（現行維持）** |
| **P2-3 V1（4-bit + K のみ WHT）** | **`3 / 3`** ✅ | `47.43 tok/s` (`-0.2%` ✅) | `4.8359` | `-1.149%` ✅ | `0.03180` (**`-5.7%`** ❌) | `93.75%` | ❌ **Skip（KL `-15%` 未達）** |
| **P2-3 V2（4-bit + K+V WHT）** | **`3 / 3`** ✅ | ❌ `21.58 tok/s` (`-54.6%`) | `4.8477` | `-0.907%` | `0.03579` (**`+6.1%` 悪化** ❌) | `96.09%` | ❌ **完全不採用** |

- **結論:** P2-3 着手 3 条件（① 3/3 針探し、② ΔPPL `< +0.5%` かつ KL `-15%` 以上 [`≤ 0.02867`]、③ Decode 速度低下 `≤ 2%` [`≥ 46.5 tok/s`]）を両変種とも満たさなかったため、**P2-3 は正式に Skip 確定**とする。

</details>
