"""``mlx-qwen4-edge`` CLI.

``inspect`` / ``quantize`` / ``quantize-hf`` / ``verify`` (CT 109) and
``eval-ref`` / ``eval-compare`` (ADR-001 two-pass evaluation, Mac).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, RotationConfig
from mlx_qwen4_edge.eval.two_pass import run_pass1_reference, run_pass2_compare
from mlx_qwen4_edge.inspect_model import plan_model
from mlx_qwen4_edge.quant.pipeline import convert_hf_model, convert_model, verify_output
from mlx_qwen4_edge.streaming import GIB, DiskGuard, RSSGuard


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


def _quant_settings(args: argparse.Namespace) -> tuple[QuantPolicy, RotationConfig, RSSGuard]:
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
    return policy, rotation, guard


def _report(manifest: QuantManifest, out_dir: Path) -> int:
    peak = manifest.peak_rss_bytes or 0
    print(f"quantized {len(manifest.records)} tensors -> {out_dir}")
    print(f"peak RSS: {peak / GIB:.2f} GiB")
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    policy, rotation, guard = _quant_settings(args)
    manifest = convert_model(
        args.model_dir,
        args.out_dir,
        policy=policy,
        rotation=rotation,
        guard=guard,
        model_id=args.model_id,
        max_shard_bytes=int(args.max_shard_gib * GIB),
    )
    return _report(manifest, args.out_dir)


def _cmd_quantize_hf(args: argparse.Namespace) -> int:
    policy, rotation, guard = _quant_settings(args)
    manifest = convert_hf_model(
        args.repo_id,
        args.out_dir,
        revision=args.revision,
        policy=policy,
        rotation=rotation,
        guard=guard,
        disk_guard=DiskGuard(min_free_bytes=int(args.min_free_gib * GIB)),
        model_id=args.model_id,
        max_shard_bytes=int(args.max_shard_gib * GIB),
        resume=args.resume,
    )
    return _report(manifest, args.out_dir)


def _add_quant_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", help="QuantPolicy JSON (overrides --group-size/--include-vision)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--include-vision", action="store_true")
    p.add_argument("--hidden-size", type=int, default=2048)
    p.add_argument("--moe-intermediate-size", type=int, default=512)
    p.add_argument("--rss-warn-gib", type=float, default=12.0)
    p.add_argument("--rss-limit-gib", type=float, default=13.5)
    p.add_argument("--max-shard-gib", type=float, default=2.0)
    p.add_argument("--model-id")


def _cmd_verify(args: argparse.Namespace) -> int:
    problems = verify_output(args.out_dir)
    for p in problems:
        print(f"FAIL {p}")
    print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
    return 0 if not problems else 1


def _cmd_eval_ref(args: argparse.Namespace) -> int:
    bench = run_pass1_reference(
        args.model_dir,
        args.ref_dir,
        rotated=args.rotated,
        tokenizer_path=args.tokenizer,
        wired_limit_gib=args.wired_limit_gib,
    )
    print(json.dumps({k: bench[k] for k in ("total_tokens", "ppl", "ref_sha256")}, indent=2))
    return 0


def _cmd_eval_compare(args: argparse.Namespace) -> int:
    report = run_pass2_compare(
        args.name,
        args.model_dir,
        args.ref_dir,
        args.out_json,
        rotated=args.rotated,
        tokenizer_path=args.tokenizer,
        baseline_name=args.baseline_name,
        wired_limit_gib=args.wired_limit_gib,
    )
    summary = {k: report[k] for k in ("overall", "representation", "rl_gates")}
    print(json.dumps(summary, indent=2))
    return 0


def _add_eval_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--rotated", action="store_true", help="WHT-converted checkpoint (RotatedSwitchGLU)"
    )
    p.add_argument("--tokenizer", type=Path, help="tokenizer dir (default: model_dir)")
    p.add_argument(
        "--wired-limit-gib", type=float, help="mx.set_wired_limit (default: system limit)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlx-qwen4-edge")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="header-only shard/category summary")
    p.add_argument("model_dir", type=Path)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("quantize", help="streaming WHT + mixed-precision quantization")
    p.add_argument("model_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    _add_quant_options(p)
    p.set_defaults(func=_cmd_quantize)

    p = sub.add_parser(
        "quantize-hf",
        help="HF streaming quantization: 1 shard download -> convert -> purge (resumable)",
    )
    p.add_argument("repo_id", help="Hugging Face repo id, e.g. Qwen/Qwen4-35B-A3B")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--revision", help="branch / tag / commit sha (pin for reproducibility)")
    p.add_argument("--min-free-gib", type=float, default=15.0)
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip input shards already completed in hf_progress.json (default: on)",
    )
    _add_quant_options(p)
    p.set_defaults(func=_cmd_quantize_hf)

    p = sub.add_parser("verify", help="check quantized output against manifest.json")
    p.add_argument("out_dir", type=Path)
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("eval-ref", help="ADR-001 Pass 1: dump B0 reference logits/hidden (Mac)")
    p.add_argument("model_dir", type=Path)
    p.add_argument("ref_dir", type=Path)
    _add_eval_options(p)
    p.set_defaults(func=_cmd_eval_ref)

    p = sub.add_parser(
        "eval-compare", help="ADR-001 Pass 2: KL / ΔPPL / Cosine / CKA / RL gates vs reference"
    )
    p.add_argument("name", help="candidate id, e.g. E1")
    p.add_argument("model_dir", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("out_json", type=Path)
    p.add_argument("--baseline-name", default="B0")
    _add_eval_options(p)
    p.set_defaults(func=_cmd_eval_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
