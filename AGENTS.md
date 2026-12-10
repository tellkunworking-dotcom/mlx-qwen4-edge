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
- **Human-in-the-Loop Gates**:
  - Gate 1 (Pre-code): Human approves `docs/plans/NNN-*.md`.
  - Gate 2 (Mid-code): Claude Code halts and escalates ONLY on architecture mismatch, RAM > 14GB risk, or rate limit.
  - Gate 3 (Post-PR): Human reviews PR summary + benchmark results before merging and unlocking the next phase.
- **PR Knowledge Return (Mandatory PR Template)**:
  Every PR description must include:
  1. **TL;DR (3 lines)**: What changed and key metric delta.
  2. **Design & Math Mapping**: Intuitive explanation linking the mathematical concept (`docs/math-foundations.md`) to the implemented functions.
  3. **Verification**: `ruff`/`pytest` status, CT 109 peak RAM, and Mac M5 Pro benchmark numbers.
  4. **Trade-offs & ADRs**: Links to `docs/decisions/` or `docs/experiments/`.
