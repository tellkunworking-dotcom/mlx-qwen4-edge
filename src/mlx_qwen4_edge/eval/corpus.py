"""Fixed two-pass evaluation corpus (ADR-001 §3-2, docs/experiments/003).

8 passages (JA 3 / EN 3 / code 2, 907 tokens with the Qwen4 tokenizer). The saved B0 reference
``models/eval_ref/b0_unsloth_4bit/b0_ref.safetensors`` was dumped from exactly this text, so
NOT ONE character may change: ``corpus_sha256()`` is pinned by a unit test.
"""

from __future__ import annotations

import hashlib
import json

CORPUS_SHA256 = "70f5c24860ab7649e547baa54e25e5ffce01ea4f888a810a90a61ab171210a4a"

# (passage_id, domain, text); domain in {"ja", "en", "code"}.
EVAL_PASSAGES: tuple[tuple[str, str, str], ...] = (
    (
        "ja_news",
        "ja",
        "東京の秋は、九月の残暑がようやく和らぎ、空が高く澄み渡る十月頃から本格的に始まる。"
        "街路樹のイチョウが少しずつ黄金色に色づき、公園のベンチで読書をする人々の姿も増えていく。"
        "日本の鉄道網は秒単位の正確さで運行されており、通勤時間帯の都心部では数分おきに列車が到着する。"
        "一方で、地方のローカル線では人口減少に伴う利用者数の低下が課題となっており、"
        "観光資源としての活用や自治体との連携による維持策が模索されている。"
        "ソフトウェア開発の現場でも、大規模な設計変更を行う前には小さなプロトタイプで仮説を検証し、"
        "定量的な指標に基づいて段階的に改善を進めることが重要である。",
    ),
    (
        "ja_tech",
        "ja",
        "混合エキスパートモデル（MoE）では、各トークンに対して数百あるエキスパートの中から"
        "上位の数個のみを動的に選択して計算を行う。この疎な活性化構造により、"
        "総パラメータ数を大幅に増やしながらも一トークンあたりの浮動小数点演算量を一定に保つことができる。"
        "しかし、エッジ端末上で推論を実行する場合には、"
        "モデル全体の重み容量とメモリ帯域幅が支配的なボトルネックとなる。"
        "特に三ビット以下の低ビット量子化では、一部のチャネルに現れる極端な外れ値が"
        "量子化ステップ幅を押し広げ、通常重みの解像度を著しく損なうことが知られている。"
        "直交変換による外れ値分散と、ヘッセ行列を用いた逐次誤差補償を組み合わせることで、"
        "容量削減と日本語表現力の両立を目指す。",
    ),
    (
        "ja_keigo_lit",
        "ja",
        "拝啓、時下ますますご清栄のこととお慶び申し上げます。"
        "平素は格別のご高配を賜り、厚く御礼申し上げます。"
        "さて、先般ご依頼いただきました次期システムのアーキテクチャ設計書につきまして、"
        "社内の関係部署による一次レビューが完了いたしました。"
        "つきましては、来週火曜日の午後二時よりオンライン会議にて詳細をご説明申し上げたく存じます。"
        "ご多用の折、大変恐縮ではございますが、ご都合のほどをお知らせいただけますと幸いです。"
        "何卒よろしくお願い申し上げます。敬具。",
    ),
    (
        "en_ml",
        "en",
        "Large language models with Mixture-of-Experts architectures decouple total parameter "
        "capacity from per-token compute cost. By routing each token to a small subset of "
        "specialized feed-forward networks, sparse models achieve strong reasoning and "
        "multilingual performance while keeping active floating-point operations manageable. "
        "However, serving these models on edge hardware with unified memory remains constrained "
        "by total weight footprint and memory bandwidth during autoregressive decoding, making "
        "low-bit weight quantization with orthogonal outlier dispersion essential.",
    ),
    (
        "en_systems",
        "en",
        "Modern unified memory architectures allow CPUs and GPUs to access the same physical "
        "DRAM without explicit host-to-device copies. During autoregressive decoding with batch "
        "size one, arithmetic intensity is very low because each weight byte fetched from memory "
        "participates in only a single multiply-accumulate operation. Consequently, reducing "
        "weight precision from four bits to three bits directly increases effective token "
        "throughput, provided that dequantization and online orthogonal transforms remain fused "
        "or lightweight on the GPU.",
    ),
    (
        "en_science",
        "en",
        "In Riemannian geometry, spaces of constant negative sectional curvature exhibit "
        "exponential volume growth with respect to geodesic radius. This geometric property "
        "makes hyperbolic manifolds such as the Lorentz hyperboloid and the Poincare ball "
        "naturally suited for embedding hierarchical trees and dependency graphs with far lower "
        "distortion than Euclidean spaces of comparable dimension.",
    ),
    (
        "code_py",
        "code",
        "from __future__ import annotations\n"
        "\n"
        "def binary_search_left(nums: list[int], target: int) -> int:\n"
        '    """Return the leftmost index where target could be inserted to keep nums sorted."""\n'
        "    lo, hi = 0, len(nums)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n",
    ),
    (
        "code_ts",
        "code",
        "export interface CacheEntry<V> {\n"
        "  value: V;\n"
        "  expiresAt: number;\n"
        "}\n"
        "\n"
        "export function getValid<K, V>(store: Map<K, CacheEntry<V>>, key: K, now: number)"
        ": V | undefined {\n"
        "  const entry = store.get(key);\n"
        "  if (!entry) return undefined;\n"
        "  if (entry.expiresAt <= now) {\n"
        "    store.delete(key);\n"
        "    return undefined;\n"
        "  }\n"
        "  return entry.value;\n"
        "}\n",
    ),
)

DOMAINS = ("ja", "en", "code")


def corpus_sha256() -> str:
    """SHA-256 of the canonical JSON dump (identity check against saved B0 references)."""
    payload = json.dumps([list(x) for x in EVAL_PASSAGES], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
