# AGENTS.md — Shared Project Rules

## 1. Project Overview
- **Goal**: Apple MLX を拡張し、`Qwen4-35B-A3B` を MacBook Pro (M5 Pro / 48GB) 上で低容量・高精度・高日本語性能で稼働させる。
- **Infra**:
  - `Mac (M5 Pro / 48GB)`: Antigravity（設計・指揮）および `uv --extra mac` 隔離環境での実機推論・ベンチマーク。
  - `CT 109 (ml-sandbox / 192.168.1.210)`: Ubuntu 24.04 x86_64, RAM 16GB limit, `/mnt/models` 150GB。Claude Code（実装・単体テスト・レイヤ単位量子化）。
  - `CT 103 (ci-ops / 192.168.1.204)`: Forgejo / Actions Runner / GitHub Push Mirror。

## 2. Division of Roles
- **Antigravity (Planner / Verifier)**:
  - 全体設計と Mermaid 図入りの実装プラン（`docs/plans/NNN-*.md`）を作成する。
  - 人間の合意（GitHub Issue/PR またはチャット）を得る前に実装へ進めない。
  - Mac 実機でのベンチマーク実行と結果の記録（`docs/experiments/`）を担当する。
- **Claude Code (Builder / Quantizer)**:
  - 承認済みプランをタスク分解し、CT 109 上で実装・単体テスト・レイヤ単位量子化を行う。
  - アーキテクチャ変更が必要な場合は独断で書き換えず、停止して提案する。

## 3. Hard Guardrails (All Agents)
- **Memory**: 35Bモデルを全ロードしない。必ずシャード/レイヤ単位でストリーミング処理し都度解放する。
- **Weights**: モデル重みは `/mnt/models/`（CT 109）または `models/`（Mac）のみに置き、絶対に Git に含めない。転送は `rsync` を使用する。
- **Documentation**:
  - プラン（Mermaid必須）: `docs/plans/`
  - 技術選定（ADR）: `docs/decisions/`
  - 実験ログ（仮説→変更→結果→考察）: `docs/experiments/`
  - 論文メモ: `docs/papers/`
- **Secrets**: トークンやパスワードをコード・ログにハードコードしない。

## 4. Planning & PR Granularity Rules
- **Two-Tier Planning**:
  - `Antigravity` creates Macro Plans in `docs/plans/NNN-<topic>.md` (1 feature/phase per plan, mandatory Mermaid diagram, memory budget, and Done Criteria).
  - `Claude Code` breaks approved Macro Plans into micro-commits (1 logical unit / ~100-300 LOC diff per commit).
- **Human-in-the-Loop & Pre-Gate 3 Review Gates**:
  - **Gate 1 (Pre-code)**: Human approves `docs/plans/NNN-*.md` on the corresponding GitHub Macro Plan Issue.
  - **Gate 2 (Mid-code)**: Claude Code halts and escalates ONLY on architecture mismatch, RAM > 14GB risk, 5h rate limit, or Pure Lean 4 15-turn cap exceeded.
  - **Gate 2.5 (Antigravity Pre-Human Review & Rejection Loop)**: Before escalating a PR to human Gate 3, Antigravity inspects the actual `git diff` against `origin/main` plus Claude Code's stated intent/verification, and posts either `PASS (READY_FOR_GATE3)` or `REJECT (REQUEST_CHANGES)` on the **same GitHub Issue thread** (no Forgejo API integration required).
    - **Rejection Criteria (`REJECT`)**: (1) unapproved deviation from the Plan, (2) math/sign/transpose/scaling mismatch vs `docs/math-foundations.md`, (3) CT 109 RAM > 14GB / memory leak / weight or secret mishandling risk, (4) missing rationale or superficial tests not checking invariants/boundaries, (5) Pure Lean 4 rule violation (Mathlib import or altered theorem statement).
    - **Pinpoint Rework Rule (Rate-Limit Conservation)**: On `REJECT`, Antigravity must NOT ask `claude -p` to re-run the entire task from scratch; instead pass **only the `BLOCKER` / `MAJOR` findings with exact file paths and line numbers** for targeted fixes.
    - **Loop Cap**: Maximum **2 consecutive rejections** per PR. On a 3rd failure (or design contradiction), halt immediately and escalate to **Gate 2 (Human Escalation)**.
  - **Gate 3 (Post-Review)**: Human reviews Antigravity's PASS summary + Mac M5 Pro benchmark results on the GitHub Issue before merging the PR on Forgejo and unlocking the next phase.
- **PR Knowledge Return (Mandatory PR Template)**:
  Every PR description must include:
  0. **Intent & Rejected Alternatives**: Why this implementation/design was chosen, which alternatives were rejected and why, and explicit assumptions.
  1. **TL;DR (3 lines)**: What changed and key metric delta.
  2. **Design & Math Mapping**: Intuitive explanation linking the mathematical concept (`docs/math-foundations.md`) to the implemented functions.
  3. **Verification**: `ruff`/`pyright`/`pytest` status, CT 109 peak RAM, and Mac M5 Pro benchmark numbers.
  4. **Trade-offs & ADRs**: Links to `docs/decisions/` or `docs/experiments/`.

## 5. Forgejo vs GitHub Operations & Issue Sync Rules
- **Source of Truth Split**:
  - **GitHub (`tellkunworking-dotcom/mlx-qwen4-edge`)**: Issue 管理・マクロプラン承認（Gate 1）・異常エスカレーション（Gate 2）・進捗報告（Gate 3）。テンプレートは `.github/ISSUE_TEMPLATE/` を使用する。
  - **Forgejo (`http://192.168.1.204:3000/terukun/mlx-qwen4-edge.git`)**: コード Push・CI 実行・PR 作成および `main` マージの正本（GitHub へは一方向 Push Mirror。GitHub 側での PR マージは禁止）。PR テンプレートは `.forgejo/PULL_REQUEST_TEMPLATE.md` を使用する。
- **Mandatory PR-to-Issue Knowledge Sync**:
  - Push Mirror では Forgejo PR の本文・コメントが GitHub に同期されないため、**Forgejo で PR を作成したら、必須項目（Intent & Rejected Alternatives ＋ 4 セクション）の知識還元サマリを対応する GitHub Issue にも必ずコメント転記する**。
  - **Gate 2.5（Antigravity 一次レビュー）の審査結果（`REJECT` 指摘・再提出・最終 `PASS` 所見）もすべて同じ GitHub Issue スレッド上へ集約記録する**（Forgejo API 連携は不要）。

## 6. Formal Verification Rules (Pure Lean 4 + Hypothesis)
コアロジックの設計手戻りを防ぐため、任意・独立の形式検証ステップとして Pure Lean 4 を併用する。以下の制約を厳守すること：
1. **Mathlib 導入禁止（Pure Lean 4 厳守）**: CT 109 の 16GB RAM を保護するため、Mathlib 依存は一切追加しない。
2. **責務分離**:
   - **Pure Lean 4 (`formal/*.lean`)**: 離散・構造的不変条件（bit パッキング整合性、MoE 混合 bit 配分の総予算制約、Tiered Bucket 全単射性、シャード分割の網羅性など）に限定する。
   - **`pytest` + `Hypothesis` (`tests/`)**: 浮動小数点誤差、直交性（`||R^T R - I||`）、GPTQ / KL 劣化、CT 109 ピーク RAM 検証を担当する。
3. **非ブロッキング**: Phase 1 の初回実装・最小動作確認をブロックしない独立検証ステップとして扱う。
4. **定理文固定 & タイムボックス**: Antigravity が定理シグネチャ（`sorry` 付き）を起草し Gate 1 で承認する。Claude Code は定理文を変更せず **1 定理あたり上限 15 ターン / 15 分** で証明し、超過時は Gate 2 へエスカレーションする。
5. **導入タイミングと配置先**: CT 109 への Lean 4（`elan`）導入は Gate 1 承認後の Lean 4 証明タスク着手直前とし、OS 30GB ディスク圧迫防止のため **`ELAN_HOME=/mnt/models/elan`** を指定する。
