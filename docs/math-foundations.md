# Math Foundations — `mlx-qwen4-edge` 数学基盤リファレンス

本ドキュメントは、本リポジトリで実装する量子化・回転・混合 bit 配分・条件付き非ユークリッド空間 RL の数学的原理を整理したリファレンスである。すべての PR は、**PR Knowledge Return（Design & Math Mapping）** において本書のセクション番号・数式と実装関数の対応を明示すること。

---

## §1. 直交回転による外れ値分散（WHT: Walsh-Hadamard Transform）

### 1-1. 問題意識：なぜ素の 3-bit 量子化は崩壊するのか
アフィン一様量子化（`mx.quantize(..., mode="affine", bits=b, group_size=g)`）では、グループ $G$（サイズ $g=64$）の量子化ステップ幅は最大値と最小値の差で決まる：
$$
s_G = \frac{\max_{i \in G} w_i - \min_{i \in G} w_i}{2^b - 1}
$$
LLM（特に MoE の `down_proj` 入力や重み）にはごく少数の巨大な外れ値（Outlier）が存在するため、1 個の外れ値が $s_G$ を引き伸ばし、残り 63 個の通常重みの有効ビット解像度を破壊する。

### 1-2. 直交不変性とアダマール変換
直交行列 $Q \in O(d)$（$Q^T Q = Q Q^T = I_d$）を線形層 $y = x W^T$ に挿入しても、量子化前の出力は厳密に不変である：
$$
y = x W^T = (x Q)(W Q)^T = \tilde{x}\,\tilde{W}^T
$$
正規化アダマール行列 $H_d \in \mathbb{R}^{d \times d}$（$H_d^T H_d = I_d$, 要素 $\pm 1/\sqrt{d}$）を $Q = H_d$ として選ぶと：
- 任意のスパースな外れ値ベクトル $e_j$ のエネルギーが全 $d$ 次元へ均一に分散される（最大要素が $1/\sqrt{d}$ 倍に圧縮され、分布がガウス分布に近づく）。
- 計算量は高速ウォルシュ・アダマール変換（FWHT）により $O(d \log d)$ かつ乗算不要（加減算のみ）。
- MLX では `mx.hadamard_transform(a)` が Metal カーネルでネイティブ実装されており、`Qwen4-35B-A3B` の主要入力次元（$d \in \{2048, 512, 128\}$）はすべて $2^k$ であり完全適合する。

### 1-3. Qwen4 局所厳密回転（Hyper-Connections との両立）
`Qwen4-35B-A3B` は 4 パス並列残差（Hyper-Connections, $8192$ 次元）と MoE Router を持つため、Phase 1 ではまず **MoE ブロック内部に閉じた局所厳密回転** を採用する：
1. **MoE 入力回転（$R_{\text{in}} \in O(2048)$）:**
   - 変換時: $W_{\text{gate}}^{(e)\prime} = W_{\text{gate}}^{(e)} R_{\text{in}},\ W_{\text{up}}^{(e)\prime} = W_{\text{up}}^{(e)} R_{\text{in}}$
   - 推論時: Router 計算後に 1 回だけ $\tilde{x} = x R_{\text{in}}$ を計算し、Top-8 活性 Expert すべてで再利用。
2. **MoE 中間回転（$R_{\text{mid}} \in O(512)$）:**
   - 変換時: $W_{\text{down}}^{(e)\prime} = W_{\text{down}}^{(e)} R_{\text{mid}}$
   - 推論時: $h^{(e)} = \text{SiLU}(\tilde{x} W_{\text{gate}}^{(e)\prime T}) \odot (\tilde{x} W_{\text{up}}^{(e)\prime T})$ に対して $\tilde{h}^{(e)} = h^{(e)} R_{\text{mid}}$ を適用後に量子化 `down_proj` を実行。

---

## §2. 学習型直交回転（SpinQuant / Cayley 最適化）

### 2-1. WHT の限界と学習型回転の動機
WHT はデータ非依存の固定直交行列であり、「すべての入力チャネルを均等に混ぜる」ため、特定チャネル群に偏った高エネルギー活性（特に日本語・コード特有のサブスペース）に対しては最小量子化誤差を達成しない場合がある。

### 2-2. Stiefel 多様体（直交群 $O(d)$）上の Cayley 変換最適化
直交制約 $R^T R = I_d$ を保ったまま、キャリブレーションデータ $\mathcal{D}_{\text{cal}}$ 上のタスク損失（または層出力再構成 MSE / KL ダイバージェンス）を最小化する：
$$
\min_{R \in O(d)} \;\mathcal{L}\bigl(\text{Quant}(W R),\, X R\bigr)
$$
ここで直交性 $R \in O(d)$ を厳密に維持した勾配降下を行うため、歪対称行列 $A = -A^T$ を用いた **Cayley 変換** によるリトラクション（Cayley SGD / Adam）を用いる：
$$
R_{t+1} = \left(I + \frac{\eta}{2} A_t\right)^{-1} \left(I - \frac{\eta}{2} A_t\right) R_t, \qquad A_t = G_t R_t^T - R_t G_t^T
$$
（$G_t = \nabla_R \mathcal{L}$ はユークリッド勾配、量子化演算の勾配は Straight-Through Estimator [STE] で近似）。
- **初期化:** $R_0 = H_d$（WHT 初期化）から開始することで、最悪でも WHT 以上の品質を理論的に保証し、収束を高速化する。
- **計算コスト最適化（ブロック対角化オプション）:** $R_{\text{mid}} \in O(512)$ は行列積コストも小さくフル $512 \times 512$ で学習可能。$R_{\text{in}} \in O(2048)$ はフル $2048 \times 2048$ または $H_{2048}$ との合成（例: ブロック対角 $R_{\text{blk}} H_{2048}$）で推論オーバーヘッドと精度のトレードオフを制御する。

---

## §3. GPTQ（ヘッセ行列ベース逐次誤差補償と誤差保証）

### 3-1. 層別出力再構成問題
回転適用後の重み $\tilde{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ とキャリブレーション入力 $\tilde{X} \in \mathbb{R}^{N \times d_{\text{in}}}$ に対し、量子化後の出力誤差（二乗フロベニウスノルム）を最小化する：
$$
\min_{\widehat{W}} \;\|\tilde{X}\tilde{W}^T - \tilde{X}\widehat{W}^T\|_F^2 = \sum_{r=1}^{d_{\text{out}}} (\tilde{w}_r - \hat{w}_r)^T H (\tilde{w}_r - \hat{w}_r)
$$
ここで、ヘッセ行列（入力共分散）は次式で与えられる（数値安定化のため減衰項 $\lambda I$ を付加）：
$$
H = \frac{2}{N} \tilde{X}^T \tilde{X} + \lambda I, \qquad \lambda = \alpha \cdot \frac{\operatorname{tr}(H_0)}{d_{\text{in}}} \quad (\text{例: } \alpha = 0.01)
$$

### 3-2. 逆ヘッセ・Cholesky による逐次誤差補償（Optimal Brain Quantization）
列 $q$ を量子化したときの誤差 $\delta_q = \tilde{w}_{:,q} - \hat{w}_{:,q}$ を、未量子化列 $F = \{q+1, \dots, d_{\text{in}}\}$ へ最適に押し戻して相殺する：
$$
\tilde{W}_{:, F} \leftarrow \tilde{W}_{:, F} - \frac{\delta_q}{[H^{-1}]_{q,q}} \cdot [H^{-1}]_{q, F}
$$
実装では $H^{-1}$ の上三角 Cholesky 因子 $L = \operatorname{Cholesky}(H^{-1})^T$ を事前計算し、ブロックサイズ $B = 128$ の Lazy Batch Update により数値安定かつ高速に実行する。

### 3-3. 誤差保証（Error Bound & Guardrail）
各列（またはブロック）処理後、理論上の層出力再構成誤差（および相対誤差）をその場で厳密に評価できる：
$$
\mathcal{E}_{\text{layer}} = \frac{\|\tilde{X}(\tilde{W} - \widehat{W})^T\|_F^2}{\|\tilde{X}\tilde{W}^T\|_F^2}
= \frac{\operatorname{tr}\!\bigl((\tilde{W}-\widehat{W}) H_0 (\tilde{W}-\widehat{W})^T\bigr)}{\operatorname{tr}\!\bigl(\tilde{W} H_0 \tilde{W}^T\bigr)}
$$
- **誤差保証ルール:** 任意の Expert / 層で $\mathcal{E}_{\text{layer}} > \tau_{\max}$（例: $\tau_{\max} = 0.02$）を検出した場合、自動的に減衰 $\lambda$ の調整・`actorder`（対角ヘッセ降順並び替え）の有効化、または当該 Expert の **bit 幅昇格（例: 2→3bit, 3→4bit）** をトリガーし、誤差上限を保証する。

---

## §4. MoE 活性ベース全自動混合 bit 配分

### 4-1. Expert 重要度スコアの定式化
層 $\ell \in \{0,\dots,39\}$ の Expert $e \in \{0,\dots,255\}$ に対し、キャリブレーションデータ $\mathcal{D}_{\text{cal}}$ 上での重要度 $S_{\ell,e}$ を以下で定義する：
$$
S_{\ell,e} = p_{\ell,e} \cdot \left(\frac{1}{|\mathcal{T}_{\ell,e}|}\sum_{t \in \mathcal{T}_{\ell,e}} g_{\ell,e}(t)^2\right) \cdot \Delta \mathcal{E}_{\ell,e}(b)
$$
- $p_{\ell,e} = |\mathcal{T}_{\ell,e}| / N_{\text{tok}}$: Expert $e$ のルーティング活性頻度（選択確率）
- $g_{\ell,e}(t)$: ルーターの重み（ゲート確率）
- $\Delta \mathcal{E}_{\ell,e}(b)$: bit 幅 $b \in \{2, 3, 4\}$ における量子化誤差（§3-3 のヘッセ重み付き再構成誤差、または 1 次近似の重み分散 $\times 4^{-b}$）

### 4-2. メモリ予算制約下の最適化問題（Multiple-Choice Knapsack）
候補ビット集合 $\mathcal{B} = \{2, 3, 4\}$（グループサイズ $g=64$ での実効ビット $b_{\text{eff}} = b + 32/g$）に対し、総メモリ予算 $M_{\text{budget}}$ の下で全体期待誤差を最小化する割り当て $z_{\ell,e,b} \in \{0, 1\}$ を解く：
$$
\min_{z} \sum_{\ell=0}^{39} \sum_{e=0}^{255} \sum_{b \in \mathcal{B}} z_{\ell,e,b}\, \mathcal{L}_{\ell,e}(b)
\quad \text{s.t.} \quad
\sum_{b \in \mathcal{B}} z_{\ell,e,b} = 1, \quad
\sum_{\ell,e,b} z_{\ell,e,b}\, \operatorname{Mem}_{\ell,e}(b) \le M_{\text{budget}}
$$
- 変数は $40 \times 256 = 10,240$ 個であり、限界誤差改善あたりバイト比 $\frac{\mathcal{L}_{\ell,e}(b) - \mathcal{L}_{\ell,e}(b+1)}{\operatorname{Mem}(b+1) - \operatorname{Mem}(b)}$ に基づく貪欲法（またはラグランジュ緩和）により CPU 上で 1 秒未満で厳密に近い最適解が得られる。
- **MLX 実装への接続:** 得られた割り当てに基づき、各層内で 256 Experts を高々 3 バケット（2-bit / 3-bit / 4-bit）へ再配置し、**Tiered Bucket `SwitchLinear`** で最大 3 回の `mx.gather_qmm` により高速実行する。

---

## §5. 非ユークリッド空間（双曲空間）表現と条件付き RL 基礎

> **適用ゲート:** 本セクションの実装は ADR-001 の発動ゲート（G-RL-1〜G-RL-4）をすべて満たした場合にのみ着手する。

### 5-1. なぜ双曲空間が「自己軌道改善・依存関係把握」に有効か
推論の思考木（Self-Trajectory）やプログラム・文書の階層的依存グラフは、深さに対してノード数が指数的に増加する木状構造を持つ。ユークリッド空間 $\mathbb{R}^n$ の体積は半径の多項式でしか増えないため深い階層を低歪みで埋め込めないが、負定曲率 $-c < 0$ を持つ双曲空間は体積が半径に対して **指数的** に増大し、低次元（例: $d_h = 64 \sim 128$）でも階層的依存関係を低歪みで表現できる。

### 5-2. 2 つの標準モデル（Poincaré Ball vs Lorentz Model）
1. **Poincaré Ball Model $\mathbb{B}_c^d = \{u \in \mathbb{R}^d : c\|u\|^2 < 1\}$:**
   - 距離:
     $$
     d_{\mathbb{B}}(u, v) = \frac{1}{\sqrt{c}} \operatorname{arcosh}\!\left(1 + \frac{2c\|u - v\|^2}{(1 - c\|u\|^2)(1 - c\|v\|^2)}\right)
     $$
   - 接空間（原点）からの指数写像:
     $$
     \exp_0^c(v) = \tanh\!\bigl(\sqrt{c}\|v\|\bigr)\frac{v}{\sqrt{c}\|v\|}
     $$
   - 境界 $\|u\| \to 1/\sqrt{c}$ 付近で浮動小数点（FP16/BF16）の勾配発散・丸め誤差が起きやすいためクリッピングと FP32 計算が必須。
2. **Lorentz（Hyperboloid）Model $\mathbb{L}_c^d = \{x \in \mathbb{R}^{d+1} : \langle x, x \rangle_{\mathcal{L}} = -1/c,\; x_0 > 0\}$:**
   - ミンコフスキー内積: $\langle x, y \rangle_{\mathcal{L}} = -x_0 y_0 + \sum_{i=1}^d x_i y_i$
   - 距離:
     $$
     d_{\mathbb{L}}(x, y) = \frac{1}{\sqrt{c}} \operatorname{arcosh}\!\bigl(-c\langle x, y \rangle_{\mathcal{L}}\bigr)
     $$
   - 境界特異点がなく数値安定性に優れるため、Apple Silicon 上の混合精度学習では **Lorentz Model を第一候補** として ADR で比較選定する。

### 5-3. 48GB 制約下のパラメータ効率型アーキテクチャ（凍結ベース + 双曲ヘッド）
量子化済み `Qwen4-35B-A3B` 本体（$\le 24\text{ GiB}$）は完全凍結し、以下の軽量学習モジュールのみを学習する：
- 凍結モデルの最終（または中間）隠れ状態 $h_t \in \mathbb{R}^{2048}$ を軽量射影＋指数写像で双曲空間へ写像：$z_t = \exp_0^c(P_{\phi}(h_t)) \in \mathbb{L}_c^{d_h}$
- **依存関係把握損失:** 依存エッジ $(u, v)$ の双曲距離を近づけ、親子階層（抽象→具体）を原点からの双曲半径で順序付ける Entailment Cone / コントラスティブ損失。
- **自己軌道改善（GRPO / PPO 系軽量 RL）:** 双曲距離ベースの過程報酬（Process Reward / 目標状態への測地線接近度）を LoRA アダプタ（Attention / Shared Expert のみ、数千万パラメータ規模）と軽量双曲 Critic にフィードバックする。
