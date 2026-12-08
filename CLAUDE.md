# CLAUDE.md

プロジェクト全体のルール・環境・ドキュメント規約は `AGENTS.md` を必ず参照・遵守すること。

## Claude Code Specific Constraints (CT 109)
- 作業前に `docs/plans/` の承認済みプランを確認し、スコープ外の設計変更は行わない。
- コミット前に必ず `uv run ruff check .` と `uv run pytest` を実行し、全通過を確認する。
- 他コンテナへの直接 `ssh` / `scp`、`main` ブランチへの直接 `force push` は禁止。
- 5時間レートリミットに近づいた場合は、キリの良い単位で Commit / Push して作業を終了する。
