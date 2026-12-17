# Plan 001: Phase 1 — `Qwen4-35B-A3B` 段階的量子化パイプライン（P0-1 〜 P0-4）

- **Status:** Completed（**2026-12-17 完了** — P0-1 / P0-1.5 / P0-2 / P0-4 / Pure Lean 4 完了、P0-3 SpinQuant は `Deferred`；GitHub Issue: [#1](https://github.com/tellkunworking-dotcom/mlx-qwen4-edge/issues/1)）
- **Owner (Planner / Verifier):** Antigravity
- **Builder / Quantizer:** Claude Code（CT 109 `ml-sandbox`）
- **Target Model:** `Qwen/Qwen4-35B-A3B`（56.82B params / 33 shards / BF16 113.65 GB）
- **References:**
  - アーキテクチャ監査: [001-qwen4-architecture-audit.md](../experiments/001-qwen4-architecture-audit.md)
  - 評価プロトコル & RL ゲート: [001-benchmark-protocol.md](../decisions/001-benchmark-protocol.md)
  - 計算分担 & 設計 ADR: [002-compute-split-and-quant-architecture.md](../decisions/002-compute-split-and-quant-architecture.md)
  - 数学基盤: [math-foundations.md](../math-foundations.md)

---

## 1. ゴールとスコープ

### ゴール
Apple MLX 上で `Qwen4-35B-A3B` を **20–24 GiB 帯（既存 4-bit 比 10–13 GiB 削減）** へ圧縮しつつ、4-bit ベースライン比の量子化劣化を極小化（ADR-001 の G-RL-1〜G-RL-4 水準を目標）する再現可能な量子化・推論パイプラインを構築する。

### 段階構成（P0-1 → P0-4）
1. **P0-1（基盤 + WHT + 3-bit）:** CT 109 向け層/テンソル単位ストリーミング変換基盤 ＋ WHT 局所厳密回転（MoE 側 $R_{\text{in}}, R_{\text{mid}}$）＋ 一律 3-bit（繊細層 8-bit/BF16 保護、PLE 128 シャードは推論整合リスク切り分けのため P0-1 では回転なし 3-bit）＋ Mac 推論ラッパー。
2. **P0-2（GPTQ 誤差保証）:** Mac キャリブレーションで収集した層別ヘッセ統計（`gate/up_proj` は未回転空間の層共有 $H_0$ 保存で P0-3 再利用可、`down_proj` は Expert 別 $H^{(e)}$ ＋低サンプル $N_e < 512$ 向け減衰強化）を用い、CT 109 で Cholesky 逐次誤差補償と層別再構成誤差上限 $\mathcal{E}_{\text{layer}} \le \tau_{\max}$ チェックを統合。
3. **P0-3（SpinQuant vs WHT 比較）:** Mac GPU 上で Cayley SGD により回転行列を学習（WHT 初期化）し、WHT と直接比較検証。デコード帯域コストを抑えるため **$R_{\text{mid}} \in O(512)$ フル学習 ＋ $R_{\text{in}} \in O(2048)$ は WHT 固定またはブロック対角合成 $R_{\text{blk}} H_{2048}$** を第一候補とする。
4. **P0-4（MoE 活性ベース全自動混合 bit + PLE 最適化）:** 256 Experts × 40 層のルーティング活性・感度に基づく自動 2/3/4-bit 配分ソルバー ＋ Tiered Bucket `SwitchLinear`（bit 幅ごとに Expert をバケット化し `sorted_indices=True` 付き `mx.gather_qmm` で実行）＋ N-gram PLE（20.48B）の 2-bit / mmap / WHT 適用可否の比較。

### Phase 1 推論・メモリ実行設計方針（スコープ肥大化防止）
- **ワーキングセットの固定（Mac 実機ベンチマーク）:** Mac（M5 Pro 48GB）側の推論・ベンチマークスクリプトに `mx.set_wired_limit()` を組み込み、IDE 併用時のメモリ圧縮・スワップによる tok/s 劣化を防ぐ（必要に応じ macOS 側 `iogpu.wired_limit_mb` の設定前提を明記、詳細は §4-2 および [ADR-002 §5](../decisions/002-compute-split-and-quant-architecture.md)）。
- **Attention 実装（自作禁止・標準利用）:** Flash Attention 相当の最適化は MLX 標準の `mx.fast.scaled_dot_product_attention`（SDPA）をそのまま利用し、Phase 1 での独自カーネル実装は行わない。
- **混合 bit MoE の実行ベースライン:** `mx.gather_qmm` が単一テンソル内で単一 bit 幅を前提とする制約を踏まえ、Phase 1 では 256 Experts を bit 幅（2/3/4-bit）ごとに最大 3 バケットへ再配置し、**`sorted_indices=True` 付き `mx.gather_qmm`** で実行するベースライン設計に徹する。

### 非スコープ / Phase 2（Plan 002 以降）へ切り出す事項
Phase 1 の実装対象には含めず、ロードマップ上の次フェーズ以降として切り出す：
- **Phase 2（推論カーネル＆メモリ最適化 / Plan 002 以降）:**
  - **Fused MoE / MMQ カスタム Metal カーネル:** `mx.fast.metal_kernel()` を用い、WHT 逆回転と混合 bit MMQ / MoE を融合してメモリアクセスを削減する専用カーネルの検証・実装。
  - **KV キャッシュ量子化:** `kv_bits` / `kv_group_size` による KV キャッシュ量子化、および WHT / SpinQuant の直交回転を K/V 側へ拡張する検証（長文推論の帯域削減に加え、条件付きフェーズである **非ユークリッド空間 RL の複数軌道ロールアウト時メモリ削減基盤** として位置づける）。
- **その他後続フェーズ:** P1（日本語特化小型モデル連携 A/B 案）、P2（GPU＋ANE ドラフト投機デコード）、P3（動的レイヤスキップ）、条件付き非ユークリッド空間 RL（ADR-001 のゲート判定後に別プランを起票）。

### 明示的 Non-Goals（不採用判断）
- **テンソル単位の CPU / GPU 異種デバイス配置は不採用:** M5 Pro 48GB は UMA（統一メモリ）であり、35B 量子化モデル（コア MoE＋繊細層 約 13–16 GiB、PLE 込み 20–24 GiB）が GPU 側に十分収まるため、コールドな Expert を CPU へ逃がしてもメモリ帯域が増えず、演算性能低下と同期オーバーヘッドで逆効果になる。将来（Phase 2〜3）に異種デバイスを活用する場合は、テンソル分割ではなく **GPU（ターゲットモデル）＋ ANE（投機デコード用 Draft モデル等）のモデル単位分業** に限定する（[ADR-002 §5](../decisions/002-compute-split-and-quant-architecture.md)）。

---

## 2. システム全体構成 & CT 109 ↔ Mac データパイプライン（Mermaid）

```mermaid
flowchart TB
    subgraph HF["Hugging Face Hub"]
        Raw["Qwen/Qwen4-35B-A3B\n33 shards / 113.65 GB BF16"]
    end

    subgraph CT109["CT 109 ml-sandbox (CPU / RAM 16GB / /mnt/models 150GB)"]
        direction TB
        Stream["Shard-by-Shard Streaming Loader\nmax 1 tensor = 1.07 GB in RAM"]
        RotApply["Local Exact Rotation\nWHT or SpinQuant R_in(2048), R_mid(512)"]
        GPTQ["Layer-wise GPTQ Engine\nCholesky H^-1 Compensation + Error Bound Guard"]
        Solver["MoE Activity Mixed-Bit Solver\nMCKP Greedy: 2/3/4-bit Allocation"]
        Pack["MLX Affine Quantizer & Tiered Bucket Packer\nmx.quantize + SwitchLinear / PLE 128-shard"]
        OutQ["/mnt/models/quantized/<exp_id>/\nQuantized safetensors + manifest.json"]

        Stream --> RotApply --> GPTQ --> Solver --> Pack --> OutQ
    end

    subgraph Mac["MacBook Pro M5 Pro (GPU / Unified Memory 48GB / uv --extra mac)"]
        direction TB
        Calib["Calibration Forward Runner\nCollect H=X^T X & MoE Routing Activity"]
        Spin["SpinQuant Cayley Trainer (Metal GPU)\nOptimize R_in, R_mid from WHT Init"]
        Infer["Custom MLX Inference Wrapper\nStandard SDPA + RotatedMoE + TieredBucket(sorted_indices=True)\n+ mx.set_wired_limit()"]
        Bench["Benchmark & Gate Evaluator\nMemory / tok/s / PPL / KL / CKA / JA Judge"]

        Calib --> Spin
        Infer --> Bench
    end

    Raw -- "1 shard at a time (<=4GB)" --> Stream
    OutQ -- "rsync (quantized weights)" --> Infer
    Calib -- "rsync (hessian.npz + activity.json)" --> GPTQ
    Calib -- "rsync (activity.json)" --> Solver
    Spin -- "rsync (rotations.safetensors)" --> RotApply
```

### 開発・検証ゲートフロー（Gate 1 → 2.5 → 3、サブフェーズ単位で反復）

```mermaid
flowchart LR
    P["Antigravity\nMacro Plan 001 +\nGitHub Plan Issue"] --> G1{"Gate 1: Plan Approval\nGitHub Issue LGTM"}
    G1 -- "LGTM" --> C1["Claude Code (CT 109)\nP0-1..P0-4 Micro-Commits\n(100-300 LOC / commit)"]
    G1 -. "独立・非ブロッキング\n(着手順番到来時)" .-> L4["Pure Lean 4 証明\nformal/*.lean (Mathlib禁止)\n上限15ターン/定理"]
    L4 -. "タイムボックス超過" .-> G2
    C1 -. "Arch mismatch /\nRAM > 14GB / Rate limit" .-> G2{"Gate 2: Escalation\nGitHub Escalation Issue"}
    C1 --> CI["Forgejo CI\nruff + pyright + pytest/Hypothesis"]
    CI --> PR["Forgejo PR (正本)\nIntent + 4項目を GitHub Issue 転記"]
    PR --> G25{"Gate 2.5: Antigravity Review\ngit diff 実読 + 意図・数式・メモリ審査"}
    G25 -- "REJECT (BLOCKER/MAJOR)\n該当ファイル/行のみピンポイント修正\n(上限2回)" --> C1
    G25 -- "2回超過 / 設計矛盾" --> G2
    G25 -- "PASS (GitHub Issue 記録)" --> M["Antigravity (Mac)\nM5 Pro 実機ベンチ & 記録"]
    M --> G3{"Gate 3: Human Review\nForgejo Merge & Next Phase"}
```

> **Forgejo vs GitHub 運用:** Issue 管理・承認・エスカレーション・Gate 2.5 レビュー/却下履歴・知識還元報告はすべて GitHub（`tellkunworking-dotcom/mlx-qwen4-edge`）の同一 Issue スレッドへ集約し、コード Push・CI・PR マージの正本は Forgejo とする（Forgejo API 連携不要）。PR 作成時は必須項目（Intent & Rejected Alternatives ＋ 4 セクション）を対応 GitHub Issue へコメント転記する（スキル `pr-return`）。

---

## 3. モジュール設計（想定パッケージ構造）

> **注:** 下記は Gate 1 承認後に Claude Code が `src/`・`tests/` へ実装する予定の境界定義であり、現時点では未作成。

```text
src/mlx_qwen4_edge/
├── __init__.py
├── config.py              # Pydantic スキーマ（QuantPolicy, RotationConfig, BucketSpec, Manifest）
├── inspect_model.py       # safetensors ヘッダ解析・シャード計画（無ロード）
├── streaming.py           # 1テンソル単位ストリーミング読込/書出 + RSS 監視ガード（14GB上限）
├── rotation/
│   ├── hadamard.py        # P0-1: mx.hadamard_transform 局所回転（重み側 & オンライン活性側）
│   └── spinquant.py       # P0-3: Cayley 変換による直交行列最適化（Mac GPU 実行用 + CT 109 小規模テスト）
├── quant/
│   ├── affine.py          # P0-1: mx.quantize ヘルパー・繊細層 8-bit/BF16 保護ポリシー
│   ├── gptq.py            # P0-2: Cholesky 逆ヘッセ補償 + 層別相対誤差上限チェック（§3-3）
│   └── moe_allocator.py   # P0-4: 活性頻度×感度による 2/3/4-bit 自動配分ソルバー（§4-2）
├── runtime/
│   ├── rotated_moe.py     # Mac 推論用: 局所回転付き SwitchLinear ラッパー（Attention は標準 SDPA 利用）
│   ├── tiered_moe.py      # P0-4 推論用: Tiered Bucket SwitchLinear（最大 3 回 sorted_indices=True gather_qmm）
│   └── ple_loader.py      # P0-4 推論用: 128 分割 PLE 量子化ロード / mmap 切替
├── calibration/
│   └── collect_stats.py   # Mac 実行用: キャリブレーション順伝播での H 統計・MoE 活性収集
└── cli.py                 # サブコマンド: quantize / calibrate / train-rotation / allocate / verify

tests/
├── conftest.py            # 小規模ダミー Qwen4 構造（hidden=64, experts=8, layers=2 等）フィクスチャ
├── test_streaming_mem.py  # ストリーミング解放・ピークメモリ上限ガードテスト
├── test_rotation.py       # WHT・Cayley 直交性 ||R^T R - I|| < 1e-5 & 量子化前厳密等価性（Hypothesis併用）
├── test_gptq.py           # GPTQ が RTN より層出力再構成 MSE を改善すること・誤差上限昇格の検証
├── test_moe_allocator.py  # 予算制約厳守・高活性 Expert 優先配分・Tiered Bucket 出力一致テスト
└── test_e2e_dummy.py      # ダミーモデル変換 → マニフェスト生成 → 推論一致 E2E テスト

formal/                    # 独立・非ブロッキング Pure Lean 4 検証（Mathlib 禁止 / Gate 1 承認後着手）
├── BitPacking.lean        # 3-bit/group_size パッキング境界・インデックス整合性
├── ShardCoverage.lean     # 33 シャード / 128 PLE 分割の完全被覆・重複ゼロ
└── MoeAllocation.lean     # P0-4: MoE 混合 bit 総予算制約 & Tiered Bucket 全単射性
```

### 3-1. 検証責務の分離（Pure Lean 4 vs `pytest` + `Hypothesis`）
1. **Mathlib 導入禁止（Pure Lean 4 厳守）:** CT 109 の 16GB RAM を保護するため、Mathlib 依存は一切導入しない。
2. **責務分離:**
   - **Pure Lean 4 (`formal/`):** 離散・構造的不変条件（bit パッキング整合性、MoE 混合 bit 配分の総予算制約、Tiered Bucket 全単射性、シャード分割の網羅性）に限定する。
   - **`pytest` + `Hypothesis` (`tests/`):** 浮動小数点誤差、直交性（`||R^T R - I||`）、GPTQ/KL 劣化、CT 109 ピーク RAM 上限を担当する。
3. **非ブロッキング:** Phase 1 の初回実装（P0-1）・最小動作確認をブロックしない独立検証トラックとする。Antigravity が定理文（`sorry` 付き）を固定し、Claude Code は定理文を変更せず **1 定理上限 15 ターン / 15 分** で証明する。
4. **ツールチェーン導入時期・配置先:** CT 109 への `elan`（Lean 4）導入は **Gate 1 承認後の Lean 4 証明タスク着手直前** に行い、OS 30GB ディスク圧迫防止のため必ず **`ELAN_HOME=/mnt/models/elan`** を指定する。

---

## 4. メモリ予算と安全ガードレール

### 4-1. CT 109（RAM 16 GiB 制限 / ハード上限 14.0 GiB）
1 テンソル処理時のワーストケース（`layers.*.mlp.experts.gate_up_proj`, `[256, 1024, 2048]` BF16 = 1.07 GB）：

| バッファ | 最大サイズ | 備考 |
| :--- | ---: | :--- |
| Python + MLX CPU ランタイム | ~0.40 GiB | 常駐 |
| `safe_open` 単一テンソル読込（BF16） | 1.00 GiB | `gate_up_proj` 1 層分 |
| `gate_proj` / `up_proj` 分割＋FP32 変換（片側ずつ処理） | 1.00 GiB | `[256, 512, 2048]` FP32 = 1.0 GiB |
| ヘッセ行列 $H_{2048 \times 2048}$ + 逆 Cholesky 因子（FP32） | 0.05 GiB | 層あたり 16 MB × 3 |
| 回転後テンソル + 量子化出力（`w_q`, `scales`, `biases`） | 1.30 GiB | 処理直後に `mx.eval` → 書出 → `del` & `gc.collect()` |
| **合計ピーク見積もり** | **~3.75 GiB** | **14.0 GiB 上限に対し 3.7 倍以上の安全マージン** |

- **実装必須ガード:** `streaming.py` に `psutil` / `/proc/self/status (VmRSS)` 監視を内蔵し、**RSS が 12.0 GiB を超えた時点で警告・GC、13.5 GiB 超過で即時例外停止（Gate 2 エスカレーション）**とする。
- **ディスク予算（`/mnt/models` 140 GiB 空き）:** 原本 113.65 GB を全量常駐させず、**必要なシャード群のみ都度ダウンロード → 量子化完了後にキャッシュ削除（または量子化済みのみ保持）** モードを備えることで 140 GiB 枠内で全実験を安全に回す。

### 4-2. MacBook Pro（M5 Pro / 48 GiB Unified Memory）
- **P0-1 / P0-2 / P0-3 目標:** モデル常駐 **~26.6 GiB**（PLE 3-bit 常駐、Vision 除外）、4K〜32K 推論ピーク **< 32 GiB**。
- **P0-4 目標:** モデル常駐 **20–24 GiB**（MoE 自動混合平均 ~2.7 bit ＋ PLE 2-bit/g128 または mmap）、長コンテキスト / P1 / P2 / 条件付き RL 余白 **24 GiB 以上** を確保。
- **ワーキングセット固定（必須ベンチ条件）:** Mac 実機推論・ベンチマークスクリプトでは `mx.set_wired_limit()`（`mx.metal.device_info()["max_recommended_working_set_size"]` を基準に設定し終了時復元）を組み込み、IDE 併用時のメモリ圧縮・スワップによる tok/s 劣化を防ぐ。デフォルト上限（RAM の約 66–75%）を超える計測が必要な場合は、事前に `sudo sysctl iogpu.wired_limit_mb=<MB>`（例: `36864`〜`40960`）を設定した上で実行し、設定値を実験ログへ明記する。

---

## 5. Claude Code 向けマイクロコミット分割計画（推奨粒度: 100–300 LOC / commit）

Gate 1 承認後、Claude Code は以下の順序でサブフェーズごとに PR を作成する（1 サブフェーズ = 1 PR、または P0-1 を 2 PR に分割可）。

### Sub-phase P0-1（基盤 + WHT + 一律 3-bit）
1. `feat(config): add package build config, dev deps (hypothesis/psutil), and Pydantic quantization schemas`
2. `feat(streaming): implement shard-by-shard tensor streaming with 14GB RSS guard`
3. `feat(rotation): implement local exact WHT rotation for MoE weights and activations`
4. `feat(quant): implement mixed-precision affine 3-bit/8-bit quantizer for Qwen4 layout (PLE unrotated 3-bit)`
5. `feat(runtime): add RotatedSwitchLinear wrapper (standard SDPA + wired_limit helper) and dummy E2E tests`

### Sub-phase P0-2（GPTQ 誤差保証）
6. `feat(calib): add streaming Hessian H=X^T X collector for Mac calibration runs`
7. `feat(gptq): implement block Cholesky GPTQ compensator with layer error bound guardrail`
8. `test(gptq): add MSE superiority vs RTN and error-bound bit promotion tests`

### Sub-phase P0-3（SpinQuant 学習型直交回転）
9. `feat(spinquant): implement Cayley SGD orthogonal rotation trainer from WHT init`
10. `feat(rotation): support loading trained rotations.safetensors in streaming converter and runtime`

### Sub-phase P0-4（MoE 活性自動混合 bit + PLE 最適化）
11. `feat(calib): add MoE routing frequency and gate-energy activity logger`
12. `feat(alloc): implement MCKP greedy auto mixed-bit (2/3/4-bit) solver per expert`
13. `feat(runtime): implement TieredBucketSwitchLinear (max 3 sorted_indices=True gather_qmm calls) and PLE mmap/2-bit option`

---

## 6. 完了条件（Definition of Done）

各サブフェーズ（P0-1〜P0-4）について以下をすべて満たし、Gate 3 で人間承認を得て次へ進む：

1. **静的解析 & テスト:** CT 109 および Forgejo CI 上で `uv run ruff check .`、`pyright`、`uv run pytest`（`Hypothesis` 性質テスト含む）が全通過すること（コミット前はスキル `pre-commit-gate` 実行）。
2. **メモリ遵守:** CT 109 上のストリーミング量子化でピーク RSS が **14.0 GiB 未満**（ログで証跡提出）であること。
3. **数学的・構造的検証:**
   - （`pytest` + `Hypothesis`）回転の直交誤差 $\|R^T R - I\|_F < 10^{-5}$、量子化前フォワード等価誤差 $< 10^{-4}$、GPTQ（P0-2）の再構成誤差改善、自動混合 bit（P0-4）の予算制約厳守。
   - （Pure Lean 4 / 非ブロッキング独立トラック）離散・構造的不変条件（bit パッキング・シャード網羅性・Tiered Bucket 全単射・予算制約）を Mathlib なしで証明（対象タスク着手時）。
4. **Gate 2.5 一次審査 & 実機ベンチ & 知識還元:** スキル `pr-return` で Forgejo PR へ必須項目（Intent & Rejected Alternatives ＋ 4 セクション）を記載し対応 GitHub Issue へ転記したのち、Antigravity による **Gate 2.5 一次レビュー（`PASS` / `REJECT`、最大 2 回ピンポイント差し戻し）** を通過すること。その後 Mac M5 Pro 上で `mx.set_wired_limit()` 有効下にて ADR-001 の指標を計測して `docs/experiments/` に記録し、同一 GitHub Issue 上で Gate 3 承認を得る。
