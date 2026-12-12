"""``mlx-qwen4-edge`` CLI: ``inspect`` / ``quantize`` / ``verify`` (P0-1)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from mlx_qwen4_edge.config import QuantPolicy, RotationConfig
from mlx_qwen4_edge.inspect_model import plan_model
from mlx_qwen4_edge.quant.pipeline import convert_model, verify_output
from mlx_qwen4_edge.streaming import GIB, RSSGuard


def _cmd_inspect(args: argparse.Namespace) -> int:
    plan = plan_model(args.model_dir)
    summary = plan.summary()
    largest = plan.largest_tensor()
    report = {
        "shards": len(plan.shards),
        "categories": {
            str(cat): {"tensors": s.tensors, "params": s.params, "bytes": s.bytes}
            for cat, s in sorted(summary.items(), key=lambda kv: -kv[1].bytes)
        },
        "largest_tensor": {"name": largest.name, "bytes": largest.nbytes} if largest else None,
        "ple_shards": len(plan.ple_shard_indices()),
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    if args.policy:
        policy = QuantPolicy.model_validate_json(Path(args.policy).read_text())
    else:
        policy = QuantPolicy.p0_1_default(
            group_size=args.group_size, include_vision=args.include_vision
        )
    rotation = RotationConfig(
        hidden_size=args.hidden_size, moe_intermediate_size=args.moe_intermediate_size
    )
    guard = RSSGuard(
        warn_bytes=int(args.rss_warn_gib * GIB), limit_bytes=int(args.rss_limit_gib * GIB)
    )
    manifest = convert_model(
        args.model_dir,
        args.out_dir,
        policy=policy,
        rotation=rotation,
        guard=guard,
        model_id=args.model_id,
        max_shard_bytes=int(args.max_shard_gib * GIB),
    )
    peak = manifest.peak_rss_bytes or 0
    print(f"quantized {len(manifest.records)} tensors -> {args.out_dir}")
    print(f"peak RSS: {peak / GIB:.2f} GiB")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    problems = verify_output(args.out_dir)
    for p in problems:
        print(f"FAIL {p}")
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 0 if not problems else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlx-qwen4-edge")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="header-only shard/category summary")
    p.add_argument("model_dir", type=Path)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("quantize", help="streaming WHT + mixed-precision quantization")
    p.add_argument("model_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--policy", help="QuantPolicy JSON (overrides --group-size/--include-vision)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--include-vision", action="store_true")
    p.add_argument("--hidden-size", type=int, default=2048)
    p.add_argument("--moe-intermediate-size", type=int, default=512)
    p.add_argument("--rss-warn-gib", type=float, default=12.0)
    p.add_argument("--rss-limit-gib", type=float, default=13.5)
    p.add_argument("--max-shard-gib", type=float, default=2.0)
    p.add_argument("--model-id")
    p.set_defaults(func=_cmd_quantize)

    p = sub.add_parser("verify", help="check quantized output against manifest.json")
    p.add_argument("out_dir", type=Path)
    p.set_defaults(func=_cmd_verify)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
