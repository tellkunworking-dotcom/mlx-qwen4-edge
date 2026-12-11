# mlx-qwen4-edge

Apple MLX を拡張し、**`Qwen4-35B-A3B`**（実測 56.82B パラメータ: Core MoE 35B + N-gram PLE 20.48B + MTP 0.86B + Vision 0.45B）を **MacBook Pro（M5 Pro / 48GB Unified Memory）** 上で低容量・高精度・高日本語性能で稼働させる推論・量子化エンジンプロジェクト。

## 主な技術ロードマップ

| フェーズ / 優先度 | テーマ | 概要 |
| :---: | :--- | :--- |
| **Phase 1 / P0** | 段階的量子化パイプライン（[Plan 001](./docs/plans/001-phase1-quantization-pipeline.md)） | WHT ベースライン → **GPTQ（誤差保証）** → **SpinQuant（学習型直交回転）** → **MoE 活性ベース全自動混合 bit（2/3/4bit、`sorted_indices=True` 付きバケット化 `mx.gather_qmm`）** ＋ N-gram PLE 最適化。Attention は MLX 標準 SDPA を利用し、Mac 実機ベンチでは `mx.set_wired_limit()` でワーキングセットを固定 |
| **Phase 2（Plan 002 以降）** | 推論カーネル＆メモリ最適化 | ① **`mx.fast.metal_kernel()` による Fused MoE / MMQ カスタムカーネル**（WHT 逆回転＋混合 bit MMQ/MoE の融合でメモリアクセス削減）<br>② **KV キャッシュ量子化**（`kv_bits` / `kv_group_size` ＋ K/V 側直交回転拡張）：長文推論の帯域削減に加え、条件付き **非ユークリッド空間 RL（複数軌道ロールアウト時）のメモリ削減基盤** として位置づけ |
| **P1** | 日本語特化・超小型モデル連携 | A 案（ANE ドラフト兼用）vs B 案（後処理パイプライン）をベンチマーク + LLM-as-a-Judge で比較選定 |
| **P2** | ANE ドラフト × GPU 投機デコード | 内蔵 MTP ヘッドをベースラインに **GPU（ターゲット）＋ ANE（ドラフト）のモデル単位分業** で速度・精度を比較検証 |
| **P3** | 動的レイヤスキップ / 追加長文最適化 | ハイブリッドアテンション（30 層 GDN + 10 層 QSA）の実測ボトルネックを見極めて着手判断 |
| **Conditional** | 非ユークリッド空間 RL | P0 の量子化損失ゲート（ADR-001）達成時のみ着手：凍結量子化ベース + 双曲空間（Poincaré / Lorentz）LoRA/Critic による自己軌道改善・依存関係把握 RL（Phase 2 の KV 量子化を複数軌道ロールアウトのメモリ基盤として活用） |

> **明示的 Non-Goal（[ADR-002](./docs/decisions/002-compute-split-and-quant-architecture.md)）:** M5 Pro 48GB は UMA のため、**テンソル単位の CPU / GPU 異種デバイス配置は不採用** とする。将来の異種デバイス活用は GPU（ターゲット）＋ ANE（Draft）のモデル単位分業に限定する。

## インフラと役割分担

- **MacBook Pro（M5 Pro / 48GB）:** Antigravity（マクロ設計・検証・ベンチマーク）および `uv --extra mac` 隔離環境でのキャリブレーション・SpinQuant GPU 学習・実機推論。
- **CT 109（`ml-sandbox` / `192.168.1.210` / RAM 16GB / `/mnt/models` 150GB）:** Claude Code による実装・`ruff`/`pyright`/`pytest`・層単位ストリーミング量子化。
- **CT 103（`ci-ops` / `192.168.1.204`）:** Forgejo、Actions Runner CI、GitHub Push Mirror。

運用ルール・3 関所ゲート・PR テンプレートの詳細は [AGENTS.md](./AGENTS.md) および [CLAUDE.md](./CLAUDE.md) を参照。

## ドキュメント索引

- **設計プラン（Mermaid 必須）:** [`docs/plans/`](./docs/plans/)
  - [001-phase1-quantization-pipeline.md](./docs/plans/001-phase1-quantization-pipeline.md) — Phase 1（P0-1〜P0-4）マクロプラン
- **技術選定（ADR）:** [`docs/decisions/`](./docs/decisions/)
  - [001-benchmark-protocol.md](./docs/decisions/001-benchmark-protocol.md) — ベンチマーク指標 & 条件付き RL 発動ゲート
  - [002-compute-split-and-quant-architecture.md](./docs/decisions/002-compute-split-and-quant-architecture.md) — CT 109 / Mac 計算分担 & 量子化アーキテクチャ選定
- **実験・監査ログ:** [`docs/experiments/`](./docs/experiments/)
  - [001-qwen4-architecture-audit.md](./docs/experiments/001-qwen4-architecture-audit.md) — `Qwen4-35B-A3B` 実構造・全 1,466 テンソル監査レポート
- **数学基盤・論文メモ:**
  - [docs/math-foundations.md](./docs/math-foundations.md) — WHT / SpinQuant / GPTQ / MoE 自動混合 bit / 双曲空間の数式リファレンス
  - [docs/papers/001-quantization-and-rotation.md](./docs/papers/001-quantization-and-rotation.md) — 関連論文メモと採用理由
