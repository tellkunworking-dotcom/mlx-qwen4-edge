<!--
  関所 2.5（Antigravity 一次レビュー）→ 関所 3（人間承認）PR テンプレート（Forgejo 正本）
  ※ Push Mirror では Forgejo PR 本文が GitHub に同期されないため、
    PR 作成後、本テンプレートの「0〜4」を対応する GitHub Issue にも必ずコメント転記すること。
-->

## 対応 GitHub Issue
- GitHub Issue: `tellkunworking-dotcom/mlx-qwen4-edge#<ISSUE_NUMBER>`
- 対象 Plan: `docs/plans/NNN-<topic>.md`

## 0. Intent & Rejected Alternatives（実装意図・捨てた別案・前提仮定）【必須】
- **なぜこの実装・設計を選んだか（変更ファイルごとの意図）:**
- **検討して捨てた代替案と不採用理由:**
- **実装上の前提・仮定（Assumptions / 境界条件）:**

## 1. TL;DR（3 行サマリ）
- **何を変更したか:**
- **主要メトリクス変化（容量 / 速度 / 精度）:**
- **残課題・次のサブフェーズ:**

## 2. Design & Math Mapping（設計と数学のマッピング）
`docs/math-foundations.md` の概念・数式と実装関数（および任意の Pure Lean 4 定理）の対応を直感的に記述する。

| 数学概念 (`docs/math-foundations.md`) | 実装関数 (`src/...`) | 検証 (`tests/...` / `formal/...`) |
| :--- | :--- | :--- |
| 例: §1-2 WHT 直交不変性 | `rotation/hadamard.py::apply_wht` | `tests/test_rotation.py` |

## 3. Verification（検証エビデンス）
- **静的解析 / テスト:**
  - [ ] `uv run ruff check .` 通過
  - [ ] `pyright` 通過
  - [ ] `uv run pytest` 通過（件数: `XX passed`）
  - [ ] モデル重み（`*.safetensors` 等）・秘密情報の誤コミットなし
- **CT 109 ピーク RAM:** `X.XX GiB`（上限 14.0 GiB 未満）
- **Mac M5 Pro 実機ベンチマーク:** （該当する場合のみ記載・詳細リンク）
  - 常駐 / ピーク Unified Memory: `XX.X GiB` / `XX.X GiB`
  - Decode 速度: `XX.X tok/s`
  - ΔPPL / KL / 日本語評価: `...`

## 4. Trade-offs & ADRs
- 関連 ADR: `docs/decisions/...`
- 関連実験ログ: `docs/experiments/...`
- 今回のトレードオフ判断:

## 5. GitHub Issue 転記チェック（必須）
- [ ] 上記 0〜4 の意図・知識還元サマリを対応する GitHub Issue（`#<ISSUE_NUMBER>`）にコメント転記し、Antigravity の Gate 2.5 一次レビュー待ちとした
