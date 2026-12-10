---
name: pre-commit-gate
description: コミット前に ruff / pyright / pytest、モデル重み・シークレット誤ステージング検知、および AGENTS.md 規約逸脱チェックを一括実行する。
---

# pre-commit-gate

コミットを実行する前に、以下の 5 項目を順に検証し、**1 つでも失敗したらコミットを中止して修正する**。

## 1. 静的解析・型チェック・単体テスト
以下をすべて実行し、終了コード 0（テスト未作成フェーズのみ pytest exit code 5 を許容）を確認する：
```bash
uv run ruff check .
pyright
uv run pytest
```

## 2. モデル重み・巨大バイナリ・シークレットの誤ステージング検知
`git status --short` および `git diff --cached --name-only` を確認し、以下が 1 件も含まれていないことを検証する：
- モデル重み・巨大ファイル: `*.safetensors`, `*.bin`, `*.gguf`, `*.npz`, `*.mlpackage`, `*.mlmodelc`, `models/` 配下
- 秘密情報ファイル: `.env`, `.claude/settings.local.json`, `*.pem`, `*credentials*`
- 差分内のトークン文字列: `git diff --cached | grep -E "github_pat_|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}"` が空であること

## 3. コミット粒度とブランチ保護チェック
- 現在のブランチが `main` ではないこと（機能実装は必ず作業ブランチで行う）。
- 1 コミットの変更量が目安（1 論理単位 / 約 100–300 LOC diff）から大きく逸脱していないこと。

## 4. `AGENTS.md` ガードレール逸脱チェック
- 承認済み `docs/plans/NNN-*.md` のスコープ外となる独断アーキテクチャ変更が含まれていないこと。
- 35B モデル全ロードを誘発するコードが含まれておらず、ストリーミング処理・解放規約に沿っていること。
- Pure Lean 4 タスクを含む場合: Mathlib 依存が混入していないこと、Antigravity 定義の定理文を書き換えていないこと。

## 5. 出力フォーマット
最後に以下を 5 行以内で報告して完了する：
- `ruff` / `pyright` / `pytest` 結果
- 重み・シークレット検査結果（PASS / FAIL）
- ブランチ名・ステージ済みファイル数・行数差分
- `AGENTS.md` 準拠判定（OK / 要修正）
