# [TEMP / 削除前提] IDE 連携用ハンドオフドキュメント（Stage 2 完了時点）

> **⚠️ 削除前提の仮ドキュメント（Temporary Handoff）**
> 本ファイルは、Antigravity（チャット側）で完了した Stage 2（要件整理・モデル監査・Phase 1 設計）の文脈を IDE 側エージェント・人間レビューへ引き継ぐための **一時ファイル** です。
> **Gate 1（Phase 1 Plan 承認）および IDE 連携の確認が完了した時点で削除（`git rm docs/TEMP_IDE_HANDOFF.md`）してください。**

---

## 1. 現在のフェーズと厳守ルール

- **現在位置:** **Stage 2 完了 → Gate 1（Plan 承認待ち — GitHub Issue [#1](https://github.com/tellkunworking-dotcom/mlx-qwen4-edge/issues/1) 起票済み）**
- **厳守事項:**
  1. **Gate 1 の人間承認（LGTM）が出るまで `src/`・`tests/` のコーディングには着手しない。**
  2. モデル重み（`*.safetensors` 等）やトークン/シークレットを絶対に Git に含めない（秘密情報は `.gitignore` 済みの `.claude/settings.local.json` または CT 109 環境変数へ隔離）。
  3. 35B+ モデルを全ロードしない（CT 109 は RAM 16GB 制限・ハード上限 14GB）。
  4. **Forgejo vs GitHub 運用 & Gate 2.5（Antigravity 一次レビュー）:** Issue・承認・報告・Gate 2.5 審査結果（`PASS` / `REJECT`）はすべて GitHub（`tellkunworking-dotcom/mlx-qwen4-edge`）の同一 Issue スレッドへ集約し、コード Push・CI・PR マージ正本は Forgejo（Forgejo API 連携不要）。PR では `Intent & Rejected Alternatives` ＋ 必須 4 セクションを記載して対応 GitHub Issue へ転記し、Antigravity が `git diff` を実読して一次審査する。`REJECT` 時は全体を再走せず `BLOCKER`/`MAJOR` の該当ファイル・行番号のみピンポイント差し戻し（最大 2 回、3 回目は Gate 2 エスカレーション）。
  5. **Pure Lean 4 独立検証ルール:** ① **Mathlib 導入禁止**（16GB RAM 保護のため Pure Lean 4 厳守）、② **責務分離**（Lean 4 = 離散・構造的不変条件 / `pytest` + `Hypothesis` = 浮動小数点誤差・直交性・GPTQ/KL 劣化）、③ **非ブロッキング**（Phase 1 初回実装・最小動作確認をブロックしない独立ステップ）、④ Antigravity 定理固定・15 ターン上限。`elan` は Gate 1 承認後の証明タスク着手直前に **`ELAN_HOME=/mnt/models/elan`** で導入する。

---

## 2. `Qwen4-35B-A3B` 実測特性・アーキテクチャ要点（全 33 シャード監査結果）

詳細: [`docs/experiments/001-qwen4-architecture-audit.md`](./experiments/001-qwen4-architecture-audit.md)

- **実総パラメータ / BF16 容量:** **56.823B / 113.65 GB**（1,466 テンソル / 33 シャード、最大シャード 3.99 GB、最大単一テンソル 1.07 GB）
- **全体の 92.7% が 2 カテゴリに集中:**
  1. **MoE Routed Experts（56.7% / 32.212B / 64.43 GB）:** 40 層 × 256 Experts（Top-8 active）。HF 原本は `gate_up_proj [256, 1024, 2048]` と `down_proj [256, 2048, 512]`。
  2. **N-gram PLE Table（36.0% / 20.480B / 40.96 GB）:** `config.json` は `ple_layer_ids: [2]` だが **実テンソルは 0-indexed Layer 1** にあり、**128 分割**（`shard_0..127`, 各 `[1250028, 128]` = 320 MB）。
- **残り全モジュール（繊細層）は合計たった 2.83B（5.0%）:**
  - Gated DeltaNet（30 層線形アテンション, 1.01B）、Qwen Sparse Attention（10 層 4 層おき, 0.29B）、**4 パス並列 Hyper-Connections**（`hc_count=4, lowrank=256`, 8,192 次元, 0.34B）、Shared Expert（0.13B）、Router（0.02B）、Embed/LM Head（1.02B）。
  - これらを **8-bit / BF16 に保護しても計 ~3.0 GB** のみ。別途 MTP（1 層 0.86B）と Vision（27 層 ViT 0.45B、テキスト推論時は分離可）が存在。
- **MLX 設計上の重要ポイント:**
  - 主要入力次元 `2048` / `512` / `128` はすべて $2^k$ で `mx.hadamard_transform` に完全適合。
  - Hyper-Connections 環境下で不変性を壊さないため、**MoE 局所厳密回転（$R_{\text{in}} \in O(2048)$, $R_{\text{mid}} \in O(512)$）** を採用。
  - `mx.gather_qmm` は単一ビット引数制約があるため、Expert 別 2/3/4-bit 自動配分（P0-4）は **Tiered Bucket `SwitchLinear`（最大 3 バケット）** で実装。
  - **目標メモリ:** 既存 4-bit（~33.5 GB）→ P0-4 で **20–24 GiB**（PLE mmap 併用なら 17–19 GiB 常駐）。

---

## 3. Stage 2 成果物一覧（IDE で参照すべきファイル）

| 種別 | パス | 内容 |
| :--- | :--- | :--- |
| プロジェクト規約 | [`AGENTS.md`](../AGENTS.md) / [`CLAUDE.md`](../CLAUDE.md) | 役割分担・ガードレール・3 関所ゲート・PR テンプレート |
| モデル構造監査 | [`docs/experiments/001-qwen4-architecture-audit.md`](./experiments/001-qwen4-architecture-audit.md) | `Qwen4-35B-A3B` 実測スペック・計算グラフ・回転適合性・メモリ試算 |
| 評価 & RL ゲート | [`docs/decisions/001-benchmark-protocol.md`](./decisions/001-benchmark-protocol.md) | 比較ライン B0/B1/E1〜E4・日本語 LLM-as-a-Judge・**非ユークリッド空間 RL 発動 4 条件** |
| 計算分担 & 設計 ADR | [`docs/decisions/002-compute-split-and-quant-architecture.md`](./decisions/002-compute-split-and-quant-architecture.md) | CT 109 vs Mac 実行分担・局所回転・Tiered Bucket・PLE 方針 |
| 数学基盤 | [`docs/math-foundations.md`](./math-foundations.md) | WHT / SpinQuant Cayley / GPTQ Cholesky & 誤差上限 / MoE MCKP / 双曲空間の数式 |
| 論文メモ | [`docs/papers/001-quantization-and-rotation.md`](./papers/001-quantization-and-rotation.md) | QuaRot / SpinQuant / GPTQ / MoE 混合精度 / GDN & HC / Hyperbolic RL |
| **Phase 1 Plan** | [`docs/plans/001-phase1-quantization-pipeline.md`](./plans/001-phase1-quantization-pipeline.md) | **Gate 1 承認対象**（Mermaid 図・メモリ予算・P0-1〜P0-4 マイクロコミット分割・DoD） |

---

## 4. 環境セットアップ済み状態

- **CT 109 (`ml-sandbox` / `192.168.1.210`):**
  - `/mnt/models` に **147 GB（空き 140 GB）** マウント済み（`hf_cache`, `quantized`, `raw`, `tmp/uv_cache` 初期化済み）
  - `uv 0.13.13`, `mlx 0.32.5` (`hadamard_transform` / `quantize` 確認済), `pyright 1.1.414`, Claude Code CLI + MCP (`context7`, `github` 接続確認済、重複プラグイン整理済み)
  - `.claude/settings.json`（`permissions.allow/deny` + パス系 `"env"` のみ、秘密情報なし）および最小スキル 2 種（`pre-commit-gate`, `pr-return`）整備済み、`claude -p` 非対話疎通確認済み
  - Issue/PR テンプレート整備済み（`.github/ISSUE_TEMPLATE/01-macro-plan.md`, `02-escalation.md`, `.forgejo/PULL_REQUEST_TEMPLATE.md`）
  - Lean 4（`elan`）は未導入（Gate 1 承認後の Lean 4 証明タスク着手直前に `ELAN_HOME=/mnt/models/elan` で導入予定）
- **Mac (M5 Pro / 48GB):**
  - Antigravity MCP (`context7`, `github`) 設定済み（`~/.gemini/config/mcp_config.json`）
  - Mac 側 `.venv`（`uv sync --extra mac --extra dev`）は Phase 1 実装 / ベースライン実測開始時に構築予定（Python バージョン固定の要否を確認）。

---

## 5. Gate 1 レビュー論点（IDE 側で確認・調整してほしいこと）

1. **Plan 001 の段階分割（P0-1 WHT → P0-2 GPTQ → P0-3 SpinQuant → P0-4 MoE 自動混合 bit）** の順序と粒度は妥当か？
2. **CT 109 ↔ Mac 計算分担（ADR-002）:** キャリブレーション統計収集と SpinQuant 回転学習を Mac M5 Pro GPU、層単位ストリーミング量子化と実装・CI を CT 109 とする境界で問題ないか？
3. **条件付き非ユークリッド空間 RL 発動ゲート（ADR-001 §5）:** `KL <= 0.05`, `ΔPPL <= +3.0%`, `Cosine >= 0.985 & CKA >= 0.98`, `常駐 <= 24 GiB` の閾値設定に修正要望はあるか？
4. **Gate 1 LGTM 後の初回作業:**
   - 本ファイル `docs/TEMP_IDE_HANDOFF.md` を削除
   - Plan 001 の Status を `Approved` に更新
   - CT 109 の Claude Code へ **Sub-phase P0-1**（マイクロコミット 1〜5）の実装を指示
