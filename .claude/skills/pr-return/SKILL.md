---
name: pr-return
description: .forgejo/PULL_REQUEST_TEMPLATE.md に沿った知識還元 4 セクションを作成し、Forgejo PR 作成と対応する GitHub Issue へのサマリ転記までを定型化する。
---

# pr-return

サブフェーズ完了時（Gate 3 提出時）に、以下の手順で Forgejo PR 本文の作成と GitHub Issue への知識還元転記を行う。

## 1. 事前確認
- `pre-commit-gate` が全項目 PASS していること。
- 作業ブランチが Forgejo（`origin`）へ Push 済みであること。
- 対応する GitHub Issue 番号（`tellkunworking-dotcom/mlx-qwen4-edge#<ISSUE_NUMBER>`）および対象プラン（`docs/plans/NNN-*.md`）を特定すること。

## 2. 知識還元 4 セクションの組み立て
`.forgejo/PULL_REQUEST_TEMPLATE.md` を読み込み、以下の必須 4 セクションを漏れなく埋める：
1. **TL;DR（3 行サマリ）:** 何を変更したか、主要メトリクス変化、次のサブフェーズ。
2. **Design & Math Mapping:** `docs/math-foundations.md` のセクション・数式、実装関数（`src/...`）、検証（`tests/...` または `formal/...`）の対応表。
3. **Verification:** `ruff` / `pyright` / `pytest` 結果、CT 109 ピーク RAM（< 14.0 GiB 証跡）、Mac M5 Pro ベンチ値（実測済みの場合）。
4. **Trade-offs & ADRs:** 関連する `docs/decisions/`・`docs/experiments/` へのリンクと設計判断の要約。

## 3. Forgejo PR 作成（正本）
- 正本リポジトリ（Forgejo: `http://192.168.1.204:3000/terukun/mlx-qwen4-edge`）上で、`main` 宛の PR を上記テンプレート本文で作成する（`tea` CLI / API が未設定の場合は、生成した PR 本文を提示して人間に作成を依頼する）。
- **禁止:** GitHub 側（Push Mirror）で PR をマージしてはならない。

## 4. 対応 GitHub Issue への知識還元サマリ転記（必須）
Push Mirror では Forgejo PR の本文・コメントが GitHub に同期されないため、`github` MCP の `add_issue_comment` を用いて、**対応する GitHub Issue（`tellkunworking-dotcom/mlx-qwen4-edge#<ISSUE_NUMBER>`）に必須 4 セクション＋Forgejo PR URL（またはブランチ/コミット SHA）を転記する**。

## 5. 完了チェック
- Forgejo PR 本文（または下書き）と GitHub Issue コメント URL を報告し、人間による Gate 3 レビュー待ち状態であることを明示する。
