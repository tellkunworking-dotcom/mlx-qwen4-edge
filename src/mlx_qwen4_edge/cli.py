"""``mlx-qwen4-edge`` CLI.

``inspect`` / ``quantize`` / ``quantize-hf`` / ``verify`` (CT 109; ``--hessian-dir`` enables
P0-2 GPTQ), ``allocate`` (P0-4 MCKP mixed-bit allocation, CT 109),
``calibrate`` (P0-2/P0-4 Hessian + MoE activity collection, Mac),
``eval-ref`` / ``eval-compare`` (ADR-001 two-pass evaluation, Mac) and
``serve`` (P3-1 OpenAI-compatible local server, Mac; ``--adapter`` P3-3 LoRA),
``build-rlvr-pool`` (P3-3 leak-verified training pool) and
``rlvr-train`` (P3-3 single-Mac GRPO LoRA training, Mac).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from mlx_qwen4_edge.alloc.mckp import (
    QWEN4_FIXED_GIB,
    load_activity,
    load_gptq_errors,
    moe_budget_from_total,
    qwen4_dims,
    solve_allocation,
)
from mlx_qwen4_edge.calibration.collect_stats import (
    DEFAULT_LAYERS_PER_PASS,
    DEFAULT_MIN_TOKENS,
    run_calibration,
)
from mlx_qwen4_edge.calibration.corpus import DEFAULT_SEQ_LEN, DEFAULT_TARGET_TOKENS
from mlx_qwen4_edge.config import QuantManifest, QuantPolicy, RotationConfig
from mlx_qwen4_edge.eval.two_pass import run_pass1_reference, run_pass2_compare
from mlx_qwen4_edge.inspect_model import plan_model
from mlx_qwen4_edge.quant.gptq import GPTQConfig
from mlx_qwen4_edge.quant.pipeline import convert_hf_model, convert_model, verify_output
from mlx_qwen4_edge.runtime.kv_quant import DEFAULT_ADAPTIVE_KV_THRESHOLD, DEFAULT_KV_GROUP_SIZE
from mlx_qwen4_edge.runtime.memory import wired_memory_limit
from mlx_qwen4_edge.streaming import GIB, DiskGuard, RSSGuard, atomic_write_text

logger = logging.getLogger(__name__)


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
            group_size=args.group_size,
            include_vision=args.include_vision,
            ple_bits=args.ple_bits,
            ple_group_size=args.ple_group_size,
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


def _gptq_config(args: argparse.Namespace) -> GPTQConfig | None:
    """``GPTQConfig`` from ``--gptq-*`` (``None`` without ``--hessian-dir``: P0-1 RTN path)."""
    if args.hessian_dir is None:
        return None
    return GPTQConfig(
        damp_base=args.gptq_damp,
        min_tokens=args.gptq_min_tokens,
        error_threshold=args.gptq_error_threshold,
        actorder=args.gptq_actorder,
    )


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
        hessian_dir=args.hessian_dir,
        gptq_config=_gptq_config(args),
        allocation_path=args.allocation,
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
        hessian_dir=args.hessian_dir,
        gptq_config=_gptq_config(args),
        allocation_path=args.allocation,
    )
    return _report(manifest, args.out_dir)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    summary = run_calibration(
        args.model_dir,
        args.out_dir,
        calib_file=args.calib_file,
        tokenizer_path=args.tokenizer,
        target_tokens=args.target_tokens,
        seq_len=args.seq_len,
        layers_per_pass=args.layers_per_pass,
        min_tokens=args.min_tokens,
        wired_limit_gib=args.wired_limit_gib,
        resume=args.resume,
    )
    keys = ("calib_sha256", "total_tokens", "experts_ge_min_tokens_ratio", "passes_run")
    print(json.dumps({k: summary[k] for k in keys}, indent=2))
    return 0


def _cmd_allocate(args: argparse.Namespace) -> int:
    activity = load_activity(args.activity)
    errors = load_gptq_errors(args.gptq_report)
    ple_bytes: int | None = None
    if args.total_budget_gib is not None:
        moe_budget, ple_bytes = moe_budget_from_total(
            int(args.total_budget_gib * GIB),
            ple_bits=args.ple_bits,
            ple_group_size=args.ple_group_size,
            scale_dtype=args.scale_dtype,
            fixed_bytes=int(args.fixed_gib * GIB),
        )
    else:
        moe_budget = int(args.moe_budget_gib * GIB)
    result = solve_allocation(
        activity,
        errors,
        moe_budget_bytes=moe_budget,
        dims=qwen4_dims(args.hidden_size, args.moe_intermediate_size),
        group_size=args.group_size,
        scale_dtype=args.scale_dtype,
        bit2_penalty=args.bit2_penalty,
        min_hot_bits=args.min_hot_bits,
        min_bits=args.min_bits,
    )
    plan = result.plan
    args.out_allocation.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out_allocation, plan.to_json())
    s = plan.summary
    report: dict[str, object] = {
        "out": str(args.out_allocation),
        "solve_sec": round(result.solve_sec, 4),
        "variables": int(sum(len(v) for p in plan.layers.values() for v in p.values())),
        "moe_budget_gib": round(plan.moe_budget_bytes / GIB, 4),
        "moe_allocated_gib": round(plan.moe_allocated_bytes / GIB, 4),
        "uniform3_moe_gib": round(s.uniform3_bytes / GIB, 4),
        "per_proj": {p: v.model_dump() for p, v in s.per_proj.items()},
        "total": s.total.model_dump(),
        "expected_loss": s.expected_loss,
        "uniform3_loss": s.uniform3_loss,
        "loss_delta_vs_uniform3": s.loss_delta_vs_uniform3,
        "loss_ratio_vs_uniform3": s.loss_ratio_vs_uniform3,
        "top1pct_hot_min_bits": s.top1pct_hot_min_bits,
    }
    if ple_bytes is not None:
        total = plan.moe_allocated_bytes + ple_bytes + int(args.fixed_gib * GIB)
        report |= {
            "ple_gib": round(ple_bytes / GIB, 4),
            "fixed_gib": args.fixed_gib,
            "expected_total_loaded_gib": round(total / GIB, 4),
        }
    print(json.dumps(report, indent=2))
    return 0


def _add_allocate_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "allocate", help="P0-4 MCKP auto mixed-bit (2/3/4) allocation from activity + GPTQ report"
    )
    p.add_argument("activity", type=Path, help="moe_activity.safetensors (calibrate output)")
    p.add_argument("gptq_report", type=Path, help="uniform 3-bit P0-2 gptq_report.json")
    p.add_argument("out_allocation", type=Path, help="allocation.json to write")
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--moe-budget-gib", type=float, help="routed-expert byte budget")
    budget.add_argument(
        "--total-budget-gib",
        type=float,
        help="whole-model budget; PLE (--ple-bits/--ple-group-size) + fixed bytes subtracted",
    )
    p.add_argument("--ple-bits", type=int, choices=(2, 3, 4), default=3)
    p.add_argument("--ple-group-size", type=int, default=64)
    p.add_argument(
        "--fixed-gib",
        type=float,
        default=QWEN4_FIXED_GIB,
        help="non-expert, non-PLE loaded bytes (E2 measured, docs/experiments/004)",
    )
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--bit2-penalty", type=float, default=1.0)
    p.add_argument("--scale-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument(
        "--min-hot-bits",
        type=int,
        choices=(3, 4),
        help="floor for the top-1%% hottest (layer, expert) pairs (default: pure MCKP)",
    )
    p.add_argument(
        "--min-bits",
        type=int,
        choices=(2, 3),
        default=2,
        help="lowest expert width (3 => {3,4}-bit only, <= 2 buckets, faster decode)",
    )
    p.add_argument("--hidden-size", type=int, default=2048)
    p.add_argument("--moe-intermediate-size", type=int, default=512)
    p.set_defaults(func=_cmd_allocate)


def _add_quant_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", help="QuantPolicy JSON (overrides --group-size/--include-vision)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--include-vision", action="store_true")
    p.add_argument("--ple-bits", type=int, choices=(2, 3, 4), default=3, help="PLE table bits")
    p.add_argument(
        "--ple-group-size", type=int, default=None, help="PLE group size (default: --group-size)"
    )
    p.add_argument(
        "--allocation",
        type=Path,
        help="P0-4 allocation.json -> per-expert 2/3/4-bit tiered routed experts",
    )
    p.add_argument("--hidden-size", type=int, default=2048)
    p.add_argument("--moe-intermediate-size", type=int, default=512)
    p.add_argument("--rss-warn-gib", type=float, default=12.0)
    p.add_argument("--rss-limit-gib", type=float, default=13.5)
    p.add_argument("--max-shard-gib", type=float, default=2.0)
    p.add_argument("--model-id")
    g = p.add_argument_group("GPTQ (P0-2; active only with --hessian-dir)")
    g.add_argument(
        "--hessian-dir", type=Path, help="calibrate output dir (layer_XX.safetensors) -> GPTQ"
    )
    g.add_argument("--gptq-damp", type=float, default=0.01, help="damp_base (alpha in §3-1)")
    g.add_argument("--gptq-min-tokens", type=int, default=256, help="N_e below -> RTN fallback")
    g.add_argument("--gptq-error-threshold", type=float, default=0.02, help="tau_max (§3-3)")
    g.add_argument("--gptq-actorder", action="store_true", help="always use static_groups actorder")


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


def parse_kv_bits(value: str) -> int | str | None:
    """``--kv-bits``: ``none`` -> ``None``, ``auto`` -> ``"auto"``, ``4`` / ``8`` -> int."""
    v = value.strip().lower()
    if v == "none":
        return None
    if v == "auto":
        return "auto"
    if v in ("4", "8"):
        return int(v)
    raise argparse.ArgumentTypeError(f"invalid --kv-bits {value!r} (none, auto, 4, 8)")


def _cmd_serve(args: argparse.Namespace) -> int:
    from mlx_qwen4_edge.server.openai_server import MLXQwen4Engine, OpenAIServer

    limit = int(args.wired_limit_gib * GIB) if args.wired_limit_gib is not None else None
    with wired_memory_limit(limit) as applied:  # held for the whole server lifetime
        engine = MLXQwen4Engine(
            args.model_dir,
            model_id=args.model_id,
            rotated=args.rotated,
            fused_metal=args.fused_metal,
            tokenizer_path=args.tokenizer,
            kv_bits=args.kv_bits,
            kv_group_size=args.kv_group_size,
            adaptive_kv_threshold=args.adaptive_kv_threshold,
            default_ja_guard=args.default_ja_guard,
            ja_guard_cache_dir=args.ja_guard_cache_dir,
            wired_limit_bytes=applied,
            adapter_path=args.adapter,
            merge_adapter=args.merge_adapter,
        )
        server = OpenAIServer(engine, args.host, args.port, cors_origin=args.cors_origin)
        host, port = server.address
        logger.info(
            "serving %s on http://%s:%d/v1 (kv_bits=%s)", engine.model_id, host, port, args.kv_bits
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt: shutting down")
        finally:
            server.server_close()
    return 0


def _add_serve_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser("serve", help="P3-1 OpenAI-compatible local server (Mac)")
    p.add_argument("model_dir", type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model-id", help="model id reported by /v1/models (default: dir name)")
    p.add_argument(
        "--rotated", action="store_true", help="WHT-converted checkpoint (RotatedSwitchGLU)"
    )
    p.add_argument(
        "--no-fused-metal",
        dest="fused_metal",
        action="store_false",
        help="disable the P2-1 fused mixed-bit Metal Decode kernel",
    )
    p.add_argument("--tokenizer", type=Path, help="tokenizer dir (default: model_dir)")
    p.add_argument(
        "--wired-limit-gib", type=float, help="mx.set_wired_limit (default: system limit)"
    )
    p.add_argument(
        "--kv-bits",
        type=parse_kv_bits,
        default="auto",
        help="none | auto (BF16 <= threshold, else 4-bit QSA cache) | 4 | 8 (default: auto)",
    )
    p.add_argument("--kv-group-size", type=int, default=DEFAULT_KV_GROUP_SIZE)
    p.add_argument(
        "--adaptive-kv-threshold",
        type=int,
        default=DEFAULT_ADAPTIVE_KV_THRESHOLD,
        help="prompt + max_tokens above this -> 4-bit KV (kv_bits=auto)",
    )
    p.add_argument(
        "--default-ja-guard",
        action="store_true",
        help="enable the non-JIS Simplified-Chinese guard unless a request disables it",
    )
    p.add_argument("--ja-guard-cache-dir", type=Path, help="ja_guard .npz table cache dir")
    p.add_argument("--cors-origin", default="*", help="Access-Control-Allow-Origin value")
    p.add_argument(
        "--adapter", type=Path, help="P3-3 LoRA adapter .safetensors (rlvr-train output)"
    )
    p.add_argument(
        "--no-merge-adapter",
        dest="merge_adapter",
        action="store_false",
        help="keep unmerged LoRA wrappers (slower decode; default merges into the base)",
    )
    p.set_defaults(func=_cmd_serve)


DEFAULT_HOLDOUT_FILE = Path("models/eval_downstream/prompts_600.jsonl")
DEFAULT_CALIB_FILE = Path("models/calib/p0-2-calib-128k.jsonl")


def parse_rollout_kv_bits(value: str) -> int | None:
    """``--rollout-kv-bits``: ``none`` -> BF16 rollout cache, ``4`` / ``8`` -> QSA KV."""
    parsed = parse_kv_bits(value)
    if parsed == "auto":
        raise argparse.ArgumentTypeError("--rollout-kv-bits takes none, 4 or 8")
    return parsed  # type: ignore[return-value]


def _cmd_build_rlvr_pool(args: argparse.Namespace) -> int:
    from mlx_qwen4_edge.training.rlvr_data import (
        build_rlvr_pool,
        fetch_rlvr_raw_datasets,
        save_rlvr_pool,
    )

    gsm8k, jcqa = args.gsm8k_train, args.jcqa_train
    if gsm8k is None or jcqa is None:
        raw = fetch_rlvr_raw_datasets(args.download_dir)
        gsm8k, jcqa = gsm8k or raw["gsm8k"], jcqa or raw["jcqa"]
    items, summary = build_rlvr_pool(
        gsm8k,
        jcqa,
        holdout_path=args.holdout_file,
        calib_path=args.calib_file,
        gsm8k_ratio=args.gsm8k_ratio,
        seed=args.seed,
        max_items=args.max_items,
    )
    out = save_rlvr_pool(items, args.out_jsonl)
    summary_path = out.with_name(out.stem + ".summary.json")
    atomic_write_text(summary_path, json.dumps(summary, indent=2))  # ASCII: locale-safe
    print(json.dumps({"pool": str(out), "summary": str(summary_path), **summary}, indent=2))
    return 0


def _cmd_rlvr_train(args: argparse.Namespace) -> int:
    from mlx_qwen4_edge.runtime.qwen4_loader import load_qwen4_model, load_qwen4_tokenizer
    from mlx_qwen4_edge.training.grpo import GRPOConfig, run_grpo_training
    from mlx_qwen4_edge.training.lora import LoRAConfig, attach_qwen4_lora, load_lora_adapters
    from mlx_qwen4_edge.training.rlvr_data import assert_zero_leak, load_rlvr_pool

    config = GRPOConfig(
        group_size=args.group_size,
        lr=args.lr,
        beta_kl=args.beta_kl,
        std_floor=args.std_floor,
        min_reward_std=args.min_reward_std,
        max_grad_norm=args.max_grad_norm,
        target_updates=args.target_updates,
        max_prompts=args.max_prompts,
        save_every=args.save_every,
        rollout_kv_bits=args.rollout_kv_bits,
    )
    lora_config = LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha)
    pool = load_rlvr_pool(args.pool_jsonl)
    # Leak gate BEFORE the 35B load (run_grpo_training re-checks before the first rollout)
    assert_zero_leak(pool, holdout_path=args.holdout_file, calib_path=args.calib_file)
    limit = int(args.wired_limit_gib * GIB) if args.wired_limit_gib is not None else None
    with wired_memory_limit(limit):
        # "auto": QSA wrappers in place, BF16 default cache; rollouts pick 4-bit explicitly
        kv_mode = "auto" if config.rollout_kv_bits is not None else None
        model, meta = load_qwen4_model(args.model_dir, rotated=args.rotated, kv_bits=kv_mode)
        tokenizer = load_qwen4_tokenizer(args.tokenizer or args.model_dir)
        attach_qwen4_lora(model, lora_config)
        if args.resume_adapter is not None:
            load_lora_adapters(model, args.resume_adapter)
        summary = run_grpo_training(
            model,
            tokenizer,
            pool,
            args.out_dir,
            config=config,
            lora_config=lora_config,
            holdout_path=args.holdout_file,
            calib_path=args.calib_file,
        )
    print(json.dumps({"load_meta": meta, **summary}, indent=2, default=str))
    return 0


def _add_rlvr_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "build-rlvr-pool", help="P3-3 leak-verified GSM8K/JCQA train pool (downloads if needed)"
    )
    p.add_argument("out_jsonl", type=Path)
    p.add_argument("--gsm8k-train", type=Path, help="openai/gsm8k train JSONL")
    p.add_argument("--jcqa-train", type=Path, help="JGLUE jcommonsenseqa-v1.3 train JSON(L)")
    p.add_argument("--holdout-file", type=Path, default=DEFAULT_HOLDOUT_FILE)
    p.add_argument("--calib-file", type=Path, default=DEFAULT_CALIB_FILE)
    p.add_argument("--download-dir", type=Path, default=Path("models/rlvr_raw"))
    p.add_argument("--gsm8k-ratio", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-items", type=int)
    p.set_defaults(func=_cmd_build_rlvr_pool)

    p = sub.add_parser("rlvr-train", help="P3-3 single-Mac GRPO LoRA training on E3b (Mac)")
    p.add_argument("model_dir", type=Path)
    p.add_argument("pool_jsonl", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--holdout-file", type=Path, default=DEFAULT_HOLDOUT_FILE)
    p.add_argument("--calib-file", type=Path, default=DEFAULT_CALIB_FILE)
    p.add_argument("--target-updates", type=int, default=64)
    p.add_argument("--max-prompts", type=int)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--std-floor", type=float, default=0.25)
    p.add_argument("--min-reward-std", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=16)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--rollout-kv-bits", type=parse_rollout_kv_bits, default=4)
    p.add_argument(
        "--rotated", action="store_true", help="WHT-converted checkpoint (RotatedSwitchGLU)"
    )
    p.add_argument("--tokenizer", type=Path, help="tokenizer dir (default: model_dir)")
    p.add_argument(
        "--wired-limit-gib", type=float, help="mx.set_wired_limit (default: system limit)"
    )
    p.add_argument("--resume-adapter", type=Path, help="continue from an adapter .safetensors")
    p.set_defaults(func=_cmd_rlvr_train)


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

    p = sub.add_parser(
        "calibrate",
        help="P0-2/P0-4 Mac calibration: unrotated layer Hessians + MoE routing activity",
    )
    p.add_argument("model_dir", type=Path, help="UNROTATED model (e.g. B0 4-bit)")
    p.add_argument("out_dir", type=Path)
    p.add_argument(
        "--calib-file",
        type=Path,
        required=True,
        help='JSONL {"text": ..., "domain": "ja"|"en"|"code"|"math"} or plain text lines',
    )
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--layers-per-pass", type=int, default=DEFAULT_LAYERS_PER_PASS)
    p.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    p.add_argument("--tokenizer", type=Path, help="tokenizer dir (default: model_dir)")
    p.add_argument(
        "--wired-limit-gib", type=float, help="mx.set_wired_limit (default: system limit)"
    )
    p.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="recollect layers even if a valid layer_XX.safetensors exists",
    )
    p.set_defaults(func=_cmd_calibrate)

    _add_allocate_parser(sub)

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

    _add_serve_parser(sub)
    _add_rlvr_parsers(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
