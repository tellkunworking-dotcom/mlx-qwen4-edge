# CLAUDE.md — Project Rules & Architecture Guidelines

## 1. Project Goal
Apple MLX を拡張し、Qwen4-35B-A3B を MacBook Pro (M5 Pro / 48GB) 上で高精度・低容量・高日本語性能で動作させる推論エンジンを構築する。
5つのコア要素:
1. アダマール変換 (`mx.hadamard_transform`) + 3bit量子化 (`mx.quantize`)
2. 動的レイヤスキップ
3. KVキャッシュ重要度圧縮
4. ANEドラフト × GPU投機デコード
5. 日本語特化・超小型モデル連携フロー（A案: ドラフト兼用 / B案: 後処理パイプラインの両方を実装し評価比較）

## 2. Environment & Constraints
- **Current Node**: CT 109 (`ml-sandbox`, Ubuntu 24.04 x86_64, RAM 16GB limit, `/mnt/models` 150GB).
- **Memory Guardrail**: 35Bモデルを全ロードしてはならない。必ずシャード/レイヤ単位でストリーミング処理し、処理ごとにメモリを解放すること。
- **Weights**: モデル重みは `/mnt/models/` 配下にのみ配置し、Gitリポジトリには絶対に含めないこと。
- **Python Env**: `uv` を使用する（CT 109では `uv sync --extra cpu --extra dev`）。

## 3. Mandatory Workflow (Plan-First & Documentation)
コード実装に入る前に、必ず以下のフローを厳守すること：
1. **Plan with Mermaid**: 新機能・設計変更の前に、`docs/plans/NNN-<topic>.md` を作成し、アーキテクチャやデータフローを **Mermaid図** で記述して人間の合意を得る。
2. **ADR (Architecture Decision Records)**: 重要な技術選定やトレードオフ（例: オフライン融合 vs オンライン変換、A案 vs B案）は `docs/decisions/NNN-<topic>.md` に記録する。
3. **Experiment Logs**: 量子化誤差、ピークメモリ、ベンチマーク結果などの仮説検証は `docs/experiments/` に「仮説 → 変更 → 結果 → 考察」形式で残す。
4. **Papers**: 参考にした論文（QuIP#/QuaRot, KV圧縮, 投機デコード等）は `docs/papers/` に要点と採用理由を記録する。

## 4. Verification
- コミット前に必ず `uv run ruff check .` および `uv run pytest` を通すこと。
