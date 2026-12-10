# 001: 量子化・直交回転・MoE 混合精度・双曲空間 RL 参考論文メモ

本プロジェクトの技術選定（ADR）および数学基盤（[math-foundations.md](../math-foundations.md)）の根拠となる主要論文の要点と、採用／不採用の判断をまとめる。

---

## 1. QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (Ashkboos et al., 2024)
- **要点:**
  - Walsh-Hadamard 変換（WHT）を用いて重みと活性の双方を直交回転し、外れ値を全次元へ分散させることで、訓練不要（データフリー）で低ビット量子化の劣化を大幅に抑制する。
  - 計算量は $O(d \log d)$ で、特に SwiGLU の `down_proj` 入力（オンライン WHT）に劇的な効果がある。
- **本プロジェクトでの採用:**
  - **P0-1 ベースラインとして全面採用。** MLX ネイティブの `mx.hadamard_transform` が `Qwen4-35B-A3B` の次元（`2048`, `512`, `128`）に完全適合するため、最小コストで強力なベースラインを構築できる。
- **不採用・修正点:**
  - 論文の全層貫通オフライン回転 $R_1$ は単一残差ストリームを前提としているため、`Qwen4` の 4 パス Hyper-Connections に対しては、まず MoE ブロック内への局所厳密回転（$R_{\text{in}}, R_{\text{mid}}$）を適用し、不変性破壊リスクを排除する。

## 2. SpinQuant: LLM Quantization with Learned Rotations (Liu et al., 2024 / ICLR 2025)
- **要点:**
  - WHT のような固定ランダム直交行列ではなく、キャリブレーションデータ上で **Cayley SGD（Stiefel 多様体上の最適化）** を用いて最適な直交回転行列 $R$ を学習することで、特に 3-bit / 4-bit 未満の極低ビット領域で WHT を大きく上回る精度を達成する。
- **本プロジェクトでの採用:**
  - **P0-3 にて WHT との直接比較対象として採用。** WHT 初期化（$R_0 = H_d$）から Mac M5 Pro GPU 上で回転行列を学習し、$\Delta\text{PPL}$ / KL 改善幅が推論時の行列積コストに見合うかを実測で採否判定する。

## 3. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (Frantar et al., 2022 / ICLR 2023)
- **要点:**
  - Optimal Brain Quantization を大規模モデル向けに高速化。層ごとの入力ヘッセ行列 $H = 2 X^T X + \lambda I$ の逆行列 Cholesky 因子を用い、列量子化で生じた誤差を残りの未量子化列に逐次補償する。
  - 1 層ずつ独立に実行できるため、35B+ モデルでも省メモリで適用可能。
- **本プロジェクトでの採用:**
  - **P0-2 として採用。** 誤差上限チェック（層別出力再構成相対誤差 $\mathcal{E}_{\text{layer}}$）と組み合わせることで、単なる RTN（Round-to-Nearest）では担保できない「誤差保証付き量子化」を実現する。
  - ヘッセ統計 $H$ は Mac M5 Pro 上のキャリブレーション順伝播で層別にストリーミング収集し、CT 109（16GB RAM）で 1 層ずつ Cholesky 補償・量子化を行うハイブリッド分業とする。

## 4. MoE 混合精度量子化（MoQE / MiLo / Unsloth Dynamic Quantization 系知見）
- **要点:**
  - MoE モデルでは全 Expert の重要度が均一ではなく、ルーティング頻度・ゲート重み・ヘッセ感度に強いロングテール偏りがある（高頻度 Expert と `down_proj` が精度を支配する）。
  - 一方、Routed Experts は総パラメータの大半（Qwen4 では 56.7%）を占めるため、低頻度 Expert を 2-bit に落とし高頻度 Expert を 4-bit に配分することで、平均 2.5–3.0 bit でも一律 3-bit を上回る精度・容量比を達成できる。
- **本プロジェクトでの採用:**
  - **P0-4（MoE 活性ベース全自動混合 bit 配分）として採用。** `mx.gather_qmm` の単一ビット制約を回避するため、層内で 256 Experts を高々 3 つのビットバケット（2/3/4bit）へ再配置する **Tiered Bucket SwitchLinear** 設計を考案・採用する。

## 5. Gated DeltaNet (Yang et al., 2024) & Hyper-Connections (Zhu et al., 2024)
- **要点:**
  - **Gated DeltaNet:** 減衰ゲート付きのデルタルール更新により、定数サイズ状態で高精度な長文脈連想記憶を実現する線形アテンション。再帰状態更新（`mamba_ssm_dtype = float32`）やゲート射影（`in_proj_a/b`）の数値精度に敏感。
  - **Hyper-Connections:** 残差接続を複数ストリーム（Qwen4 では 4 パス）へ拡張し、層ごとに学習可能な混合行列で接続を制御する。
- **本プロジェクトへの反映:**
  - 監査結果（[001-qwen4-architecture-audit.md](../experiments/001-qwen4-architecture-audit.md)）により、GDN（30 層）＋ QSA（10 層）＋ Hyper-Connections は合計でも全体の **2.9%（1.64 B）** しかないことが判明したため、これらは無理に 3-bit 化せず **8-bit / BF16 保護** とする方針を確定した。

## 6. Hyperbolic Representation Learning & Lorentz/Poincaré Models (Nickel & Kiela, 2017/2018; Ganea et al., 2018; Chen et al., 2022)
- **要点:**
  - 木構造・階層的依存グラフの埋め込みでは、負定曲率の双曲空間（Poincaré Ball / Lorentz Model）がユークリッド空間より劇的に低歪みである。
  - 特に Lorentz Model（Hyperboloid）は境界特異点を持たず、低精度演算環境での数値安定性に優れる。
- **本プロジェクトへの反映:**
  - 条件付き発展フェーズ（Conditional Phase: 非ユークリッド空間 RL）の設計基盤として採用予定。ただし ADR-001 の量子化損失ゲート（G-RL-1〜G-RL-4）通過後に詳細設計・実装へ進む。
