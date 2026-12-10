---
name: "Macro Plan (Gate 1)"
about: "関所 1: 実装前のマクロ設計プラン・Mermaid 図・メモリ予算の人間承認用 Issue"
title: "[Plan] NNN: <トピック名>"
labels: ["plan", "gate-1"]
---

## 1. 目的・仮説
- **対象フェーズ / 優先度:** （例: Phase 1 / P0-1）
- **対応プランファイル:** `docs/plans/NNN-<topic>.md`
- **目的:**
- **仮説・期待メトリクス:**

## 2. アーキテクチャ / データフロー（Mermaid 必須）
```mermaid
flowchart LR
    A["Input"] --> B["Process"] --> C["Output"]
```

## 3. メモリ・計算予算（ガードレール確認）
- **CT 109 (RAM 16GB / 上限 14GB) ピーク見積もり:** `< X.X GiB`
- **Mac (M5 Pro / 48GB) 常駐・ピーク見積もり:** `< XX.X GiB`
- **CT 109 ↔ Mac 実行分担と `rsync` 境界:**
- **関連 ADR / 数学基盤:** `docs/decisions/...`, `docs/math-foundations.md`

## 4. 検証方針（責務分離）
- **単体・数値・性質テスト (`pytest` + `Hypothesis`):** 浮動小数点誤差・直交性・GPTQ/KL 劣化・メモリ上限
- **Pure Lean 4 独立検証（任意・非ブロッキング / Mathlib 禁止）:** 離散・構造的不変条件（対象がある場合のみ記載）

## 5. 完了条件（Definition of Done）
- [ ] `uv run ruff check .` / `pyright` / `uv run pytest` 全通過
- [ ] CT 109 ピーク RSS < 14.0 GiB 証跡確認
- [ ] Mac M5 Pro 実機ベンチ結果を `docs/experiments/` に記録
- [ ] Forgejo PR 作成 + 必須 4 セクション知識還元サマリを本 Issue へコメント転記

## 6. 関所 1（Gate 1）人間承認チェック
- [ ] 設計境界・Mermaid 図・数式マッピングに矛盾がない
- [ ] メモリ予算・リスク対策が妥当である
- [ ] **LGTM — CT 109 Claude Code の実装着手を許可する**
