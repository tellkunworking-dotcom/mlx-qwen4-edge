# CLAUDE.md

プロジェクト全体のルール・環境・ドキュメント規約は `AGENTS.md` を必ず参照・遵守すること。

## Claude Code Specific Constraints (CT 109)
- 作業前に `docs/plans/` の承認済みプラン（および対応する GitHub Issue の Gate 1 LGTM）を確認し、スコープ外の設計変更は行わない。
- コミット前に必ずカスタムスキル `pre-commit-gate`（`uv run ruff check .` / `pyright` / `uv run pytest` / 重み・シークレット誤ステージング検知 / `AGENTS.md` 逸脱チェック）を実行し、全通過を確認する。
- PR 提出時はカスタムスキル `pr-return` に従い、`.forgejo/PULL_REQUEST_TEMPLATE.md` の必須 4 セクションを Forgejo PR に記載したうえで、同じ知識還元サマリを対応する GitHub Issue へ必ずコメント転記する。
- 他コンテナへの直接 `ssh` / `scp`、`main` ブランチへの直接 Push / `force push`、および GitHub 側での PR マージは禁止。
- Pure Lean 4 証明タスクでは Mathlib 導入禁止・定理文変更禁止・1 定理あたり上限 15 ターン/15 分を厳守し、超過時は Gate 2 エスカレーション Issue を起票して停止する。
- 5時間レートリミットに近づいた場合は、キリの良い単位で Commit / Push し、Gate 2 エスカレーション Issue を残して作業を終了する。
- 秘密情報は絶対に `.claude/settings.json` や Git 追跡ファイルへ書かず、`.gitignore` 済みの `.claude/settings.local.json` または CT 109 環境変数に隔離する。
