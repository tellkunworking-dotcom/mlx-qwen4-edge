"""P3-2 chunk-checkpointed GDN VJP: MSL contract, CT 109 guards, fallback + kernel-math parity."""

from __future__ import annotations

import ast
import hashlib
import importlib
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_qwen4_edge.training.gated_delta_vjp import (
    BWD_CKPT_SHA256,
    BWD_CKPT_SOURCE,
    CHUNK_SIZE,
    FWD_CKPT_SHA256,
    FWD_CKPT_SOURCE,
    can_use_metal_gdn_vjp,
    compute_g_ref,
    gated_delta_chunked_mlx,
    gated_delta_metal_ckpt,
    gated_delta_ops_ref,
    gated_delta_update_vjp,
    gated_delta_vjp,
    patch_qwen4_gdn_vjp,
    verify_msl_contract,
)

# The package re-exports the *function* ``gated_delta_vjp``, which shadows the submodule
# attribute, so fetch the module object itself for monkeypatching / private helpers.
gdv = importlib.import_module("mlx_qwen4_edge.training.gated_delta_vjp")

HAS_METAL = mx.metal.is_available()
TRAINING_DIR = Path(__file__).resolve().parents[1] / "src" / "mlx_qwen4_edge" / "training"
T_CASES = (1, 17, 32, 33, 64)
CPU_REL_TOL = 1e-5
GPU_REL_TOL = 2e-3  # Mac E3b-verified kernel reaches ~1e-7 FP32; headroom for BF16 / NAX


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def rel_l2(a: mx.array, b: mx.array) -> float:
    a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
    num = mx.sqrt(mx.sum((a32 - b32) ** 2))
    den = mx.maximum(mx.sqrt(mx.sum(b32**2)), mx.array(1e-12))
    return float(np.array(num / den))


def all_finite(*xs: mx.array) -> bool:
    return all(mx.all(mx.isfinite(x.astype(mx.float32))).item() for x in xs)


def make_inputs(
    t_len: int,
    *,
    b: int = 2,
    hk: int = 2,
    hv: int = 4,
    dk: int = 32,
    dv: int = 32,
    g_mode: str = "rand",
    beta_zero: bool = False,
    seed: int = 0,
    dtype: mx.Dtype = mx.float32,
) -> dict[str, mx.array]:
    keys = iter(mx.random.split(mx.random.key(seed), 8))
    q = mx.random.normal((b, t_len, hk, dk), key=next(keys))
    k = mx.random.normal((b, t_len, hk, dk), key=next(keys))
    # L2-normalised q / k exactly like qwen4_exp GatedDeltaNet (keeps the scan contractive)
    q = q / mx.linalg.norm(q, axis=-1, keepdims=True) * (dk**-0.5)
    k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((b, t_len, hv, dv), key=next(keys))
    g = mx.random.uniform(0.5, 1.0, (b, t_len, hv), key=next(keys))
    if g_mode == "zero":
        g = mx.zeros_like(g)
    elif g_mode == "mixed":  # memory resets at t = 0, every 5th step, and a whole head
        t_idx = mx.arange(t_len)[None, :, None]
        h_idx = mx.arange(hv)[None, None, :]
        g = mx.where((t_idx % 5 == 0) | (h_idx == 1), 0.0, g)
    beta = mx.random.uniform(0.05, 0.95, (b, t_len, hv), key=next(keys))
    if beta_zero:
        beta = mx.where(mx.arange(t_len)[None, :, None] % 2 == 0, 0.0, beta)
    state = 0.1 * mx.random.normal((b, hv, dv, dk), key=next(keys))
    w_y = mx.random.normal((b, t_len, hv, dv), key=next(keys))
    w_s = mx.random.normal((b, hv, dv, dk), key=next(keys))
    out = {"q": q, "k": k, "v": v, "g": g, "beta": beta, "state": state, "w_y": w_y, "w_s": w_s}
    out = {n: (x.astype(dtype) if n in ("q", "k", "v", "beta") else x) for n, x in out.items()}
    mx.eval(out)
    return out


ScanFn = Callable[..., tuple[mx.array, mx.array]]


def grads_of(scan: ScanFn, x: dict[str, mx.array]) -> tuple[mx.array, list[mx.array]]:
    """Loss = <y, w_y> + <S_T, w_s> (non-zero dy AND dS_out); grads wrt all 6 primals."""

    def loss(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array, s: mx.array):
        y, s_out = scan(q, k, v, g, beta, s)
        return (y.astype(mx.float32) * x["w_y"]).sum() + (s_out.astype(mx.float32) * x["w_s"]).sum()

    val, grads = mx.value_and_grad(loss, argnums=tuple(range(6)))(
        x["q"], x["k"], x["v"], x["g"], x["beta"], x["state"]
    )
    mx.eval(val, grads)
    return val, list(grads)


GRAD_NAMES = ("dQ", "dK", "dV", "dg", "dbeta", "dS0")


def assert_grads_match(got: list[mx.array], want: list[mx.array], tol: float, what: str) -> None:
    for name, a, b in zip(GRAD_NAMES, got, want, strict=True):
        assert a.shape == b.shape, f"{what} {name} shape {a.shape} != {b.shape}"
        assert all_finite(a), f"{what} {name} has NaN/Inf"
        err = rel_l2(a, b)
        assert err < tol, f"{what} {name} rel L2 {err:.3e} >= {tol}"


# --------------------------------------------------------------------------------------
# 1. MSL contract + CT 109 import guards
# --------------------------------------------------------------------------------------
def test_msl_sources_match_m5_pro_verified_sha256() -> None:
    assert hashlib.sha256(FWD_CKPT_SOURCE.encode()).hexdigest() == FWD_CKPT_SHA256
    assert hashlib.sha256(BWD_CKPT_SOURCE.encode()).hexdigest() == BWD_CKPT_SHA256
    assert FWD_CKPT_SHA256 == "c5533de25a026bbb6b750a7871cae41cb06ff804c84b1361c783cad4579e6871"
    assert BWD_CKPT_SHA256 == "2b759b743a5d3e3b56515cd4b657fffe07255c8302c9bd2dd340ca92e5f2789b"
    assert (
        gdv.FWD_CKPT_HEADER
        == gdv.BWD_CKPT_HEADER
        == ("\n#include <metal_stdlib>\nusing namespace metal;\n")
    )
    assert CHUNK_SIZE == 32
    verify_msl_contract()


def test_verify_msl_contract_detects_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gdv, "BWD_CKPT_SOURCE", BWD_CKPT_SOURCE.replace("C * Dk", "C*Dk"))
    with pytest.raises(RuntimeError, match="BWD_CKPT_SOURCE SHA-256 mismatch"):
        verify_msl_contract()


def _module_level_nodes(tree: ast.Module) -> list[ast.AST]:
    """All nodes NOT nested in a function body (module + class level, incl. if-blocks)."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def test_no_top_level_mlx_lm_or_transformers_import_in_training() -> None:
    files = sorted(TRAINING_DIR.glob("*.py"))
    assert files, "training package missing"
    for path in files:
        for node in _module_level_nodes(ast.parse(path.read_text())):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for mod in mods:
                root = mod.split(".")[0]
                assert root not in ("mlx_lm", "transformers"), f"{path.name}: top-level {mod}"
            # metal_kernel may only be referenced inside the lazy @cache builders
            assert not (isinstance(node, ast.Attribute) and node.attr == "metal_kernel"), path


def test_cpu_path_never_compiles_metal_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("mx.fast.metal_kernel must not be called on the CPU path")

    monkeypatch.setattr(mx.fast, "metal_kernel", boom)
    gdv._fwd_kernel.cache_clear()
    gdv._bwd_kernel.cache_clear()
    x = make_inputs(5)
    with mx.stream(mx.cpu):
        _, grads = grads_of(lambda *a: gated_delta_vjp(*a), x)
    assert all_finite(*grads)


# --------------------------------------------------------------------------------------
# 2. Pure-MLX chunked fallback vs reference (CT 109 strict FP32)
# --------------------------------------------------------------------------------------
def test_reference_matches_explicit_recurrence() -> None:
    """Anchor ``gated_delta_ops_ref`` to the Plan 003 equations written out per element."""
    x = make_inputs(6, b=1, hk=1, hv=2, dk=4, dv=3, g_mode="mixed")
    y, s_out = gated_delta_ops_ref(x["q"], x["k"], x["v"], x["g"], x["beta"], x["state"])
    q, k = mx.repeat(x["q"], 2, -2), mx.repeat(x["k"], 2, -2)
    s = x["state"]
    for t in range(6):
        sp = x["g"][:, t, :, None, None] * s  # s'_t = g_t s_{t-1}
        m = (sp * k[:, t, :, None, :]).sum(-1)  # m_t = <s'_t, k_t>
        delta = x["beta"][:, t, :, None] * (x["v"][:, t] - m)
        s = sp + delta[..., None] * k[:, t, :, None, :]
        y_t = (s * q[:, t, :, None, :]).sum(-1)
        assert mx.allclose(y[:, t], y_t, atol=1e-6).item()
    assert mx.allclose(s_out, s, atol=1e-6).item()


@pytest.mark.parametrize("t_len", T_CASES)
@pytest.mark.parametrize("g_mode", ["rand", "mixed", "zero"])
def test_chunked_mlx_vjp_matches_reference(t_len: int, g_mode: str) -> None:
    x = make_inputs(t_len, g_mode=g_mode, seed=t_len)
    with mx.stream(mx.cpu):
        v_ref, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a), x)
        v_chk, g_chk = grads_of(lambda *a: gated_delta_chunked_mlx(*a), x)
        v_api, g_api = grads_of(lambda *a: gated_delta_vjp(*a, force_mlx=True), x)
    for v_got in (v_chk, v_api):
        assert rel_l2(v_got, v_ref) < CPU_REL_TOL
    assert_grads_match(g_chk, g_ref, CPU_REL_TOL, f"chunked T={t_len} g={g_mode}")
    assert_grads_match(g_api, g_ref, CPU_REL_TOL, f"api T={t_len} g={g_mode}")


@pytest.mark.parametrize("t_len", [17, 33])
def test_chunked_mlx_beta_zero_and_small_chunks(t_len: int) -> None:
    x = make_inputs(t_len, beta_zero=True, g_mode="mixed", seed=7)
    with mx.stream(mx.cpu):
        _, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a), x)
        for c in (1, 5, 32, 64):
            _, g_chk = grads_of(lambda *a, _c=c: gated_delta_chunked_mlx(*a, chunk_size=_c), x)
            assert_grads_match(g_chk, g_ref, CPU_REL_TOL, f"beta0 T={t_len} C={c}")


def test_chunked_mlx_mask_parity_and_default_state() -> None:
    x = make_inputs(40, seed=3)
    mask = mx.random.uniform(shape=(2, 40), key=mx.random.key(9)) > 0.3
    with mx.stream(mx.cpu):
        y_r, s_r = gated_delta_ops_ref(x["q"], x["k"], x["v"], x["g"], x["beta"], None, mask)
        y_c, s_c = gated_delta_chunked_mlx(x["q"], x["k"], x["v"], x["g"], x["beta"], mask=mask)
        _, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a, mask=mask), x)
        _, g_chk = grads_of(lambda *a: gated_delta_vjp(*a, mask=mask), x)
    assert rel_l2(y_c, y_r) < CPU_REL_TOL and rel_l2(s_c, s_r) < CPU_REL_TOL
    assert_grads_match(g_chk, g_ref, CPU_REL_TOL, "masked")


def test_chunked_mlx_rejects_bad_chunk_size() -> None:
    x = make_inputs(3)
    with pytest.raises(ValueError, match="chunk_size"):
        gated_delta_chunked_mlx(x["q"], x["k"], x["v"], x["g"], x["beta"], chunk_size=0)


def _update_ref(q, k, v, a, b, a_log, dt_bias, state):  # noqa: ANN001, ANN202
    beta = mx.sigmoid(b)
    g = mx.exp(-mx.exp(a_log.astype(mx.float32)) * mx.logaddexp(a + dt_bias, 0.0))
    return gated_delta_ops_ref(q, k, v, g, beta, state)


@pytest.mark.parametrize("t_len", [1, 33])
def test_gated_delta_update_vjp_grad_parity(t_len: int) -> None:
    x = make_inputs(t_len, seed=11)
    keys = mx.random.split(mx.random.key(5), 4)
    a = mx.random.normal((2, t_len, 4), key=keys[0])
    b = mx.random.normal((2, t_len, 4), key=keys[1])
    a_log = mx.random.normal((4,), key=keys[2])
    dt_bias = mx.random.normal((4,), key=keys[3])
    primals = (x["q"], x["k"], x["v"], a, b, a_log, dt_bias)

    def make_loss(fn: Callable[..., tuple[mx.array, mx.array]]) -> Callable[..., mx.array]:
        def loss(*p: mx.array) -> mx.array:
            y, s = fn(*p, x["state"])
            return (y * x["w_y"]).sum() + (s * x["w_s"]).sum()

        return loss

    with mx.stream(mx.cpu):
        argn = tuple(range(7))
        want = mx.grad(make_loss(_update_ref), argnums=argn)(*primals)
        got = mx.grad(make_loss(lambda *p: gated_delta_update_vjp(*p, use_kernel=False)), argn)(
            *primals
        )
        mx.eval(want, got)
    for name, gw, gg in zip(("q", "k", "v", "a", "b", "A_log", "dt_bias"), want, got, strict=True):
        assert all_finite(gg), name
        assert mx.any(gw != 0).item(), f"zero reference grad for {name}"
        assert rel_l2(gg, gw) < CPU_REL_TOL, f"d{name}: {rel_l2(gg, gw):.3e}"


def test_compute_g_ref_range_and_flags() -> None:
    a = mx.array([[[-50.0, 0.0, 50.0]]])
    g = compute_g_ref(mx.zeros((3,)), a, mx.zeros((3,)))
    assert g.dtype == mx.float32
    assert mx.all((g > 0) & (g <= 1)).item()
    x = make_inputs(4, hv=4)
    b = mx.zeros((2, 4, 4))
    args = (x["q"], x["k"], x["v"], mx.zeros((2, 4, 4)), b, mx.zeros((4,)), mx.zeros((4,)))
    y1, _ = gated_delta_update_vjp(*args)
    y2, _ = gated_delta_update_vjp(*args, allow_neg_eigval=True)
    assert not mx.allclose(y1, y2).item()  # beta doubled: sigmoid(0) = 0.5 -> 1.0
    with pytest.raises(NotImplementedError, match="lower_bound"):
        gated_delta_update_vjp(*args, lower_bound=0.1)


# --------------------------------------------------------------------------------------
# 3. Kernel-algorithm emulation: the exact MSL forward / backward math in pure MLX
# --------------------------------------------------------------------------------------
def emulate_fwd_kernel(q, k, v, g, beta, state_in):  # noqa: ANN001, ANN201
    """``gdn_fwd_ckpt_c32`` semantics: y, S_T and boundary states S_{mC} (FP32)."""
    hv = v.shape[-2]
    qe, ke = gdv._expand_heads(q.astype(mx.float32), k.astype(mx.float32), hv)
    s = state_in.astype(mx.float32)
    ys, ckpts = [], []
    for t in range(q.shape[1]):
        if t % CHUNK_SIZE == 0:
            ckpts.append(s)
        y, s = gdv._step_ref(
            qe[:, t], ke[:, t], v[:, t].astype(mx.float32), g[:, t].astype(mx.float32),
            beta[:, t].astype(mx.float32), s,
        )  # fmt: skip
        ys.append(y)
    return mx.stack(ys, 1).astype(q.dtype), s, mx.stack(ckpts, 1)


def emulate_bwd_kernel(q, k, v, g, beta, ckpts, dy, ds_out):  # noqa: ANN001, ANN201
    """``gdn_bwd_ckpt_c32`` algorithm: per-chunk zero-division replay + reverse adjoint.

    Mirrors Plan 003 §P3-2 / the MSL line by line (vectorised over B, Hv, Dv, Dk). Uses NO
    autograd, so agreement with ``mx.grad(gated_delta_ops_ref)`` validates the kernel math.
    """
    f32 = mx.float32
    b_, t_len, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    rep = hv // hk
    qe, ke = gdv._expand_heads(q.astype(f32), k.astype(f32), hv)
    v32, g32, b32, dy32 = v.astype(f32), g.astype(f32), beta.astype(f32), dy.astype(f32)
    ds = ds_out.astype(f32)
    dq_t: list[mx.array | None] = [None] * t_len
    dk_t: list[mx.array | None] = [None] * t_len
    dv_t: list[mx.array | None] = [None] * t_len
    dg_t: list[mx.array | None] = [None] * t_len
    db_t: list[mx.array | None] = [None] * t_len
    n_chunks = (t_len + CHUNK_SIZE - 1) // CHUNK_SIZE
    for m in range(n_chunks - 1, -1, -1):
        t0 = m * CHUNK_SIZE
        length = min(CHUNK_SIZE, t_len - t0)
        state = ckpts[:, m]
        hist = []  # sub-pass 1: forward replay, saves s_{t-1}, m_t, delta_t
        for j in range(length):
            t = t0 + j
            s_prev = state
            sp = g32[:, t, :, None, None] * s_prev
            m_t = (sp * ke[:, t, :, None, :]).sum(-1)
            d_t = (v32[:, t] - m_t) * b32[:, t, :, None]
            state = sp + d_t[..., None] * ke[:, t, :, None, :]
            hist.append((s_prev, m_t, d_t))
        for j in range(length - 1, -1, -1):  # sub-pass 2: reverse adjoint
            t = t0 + j
            s_prev, m_t, d_t = hist[j]
            g_t = g32[:, t, :, None, None]
            k_t, q_t = ke[:, t, :, None, :], qe[:, t, :, None, :]
            sp = g_t * s_prev
            st = sp + d_t[..., None] * k_t
            dyt = dy32[:, t][..., None]
            dq_t[t] = (dyt * st).sum(axis=2)  # (1) y = <s_t, q>
            ds = ds + dyt * q_t
            d_delta = (ds * k_t).sum(-1)  # (2) s_t = s' + delta k
            dv_t[t] = b32[:, t, :, None] * d_delta  # (3) delta = beta (v - m)
            db_t[t] = ((v32[:, t] - m_t) * d_delta).sum(-1)
            dm = -b32[:, t, :, None] * d_delta
            dk_t[t] = (d_t[..., None] * ds + dm[..., None] * sp).sum(axis=2)  # (4) m = <s', k>
            ds_prime = ds + dm[..., None] * k_t
            dg_t[t] = (ds_prime * s_prev).sum(axis=(-1, -2))  # (5) s' = g s_prev
            ds = g_t * ds_prime

    def stack(xs: list[mx.array | None]) -> mx.array:
        return mx.stack([x for x in xs if x is not None], axis=1)

    dq = stack(dq_t).reshape(b_, t_len, hk, rep, dk).sum(3)  # Hv -> Hk group reduction
    dkk = stack(dk_t).reshape(b_, t_len, hk, rep, dk).sum(3)
    return (
        dq.astype(q.dtype),
        dkk.astype(k.dtype),
        stack(dv_t).astype(v.dtype),
        stack(dg_t).astype(g.dtype),
        stack(db_t).astype(beta.dtype),
        ds,
    )


@pytest.fixture
def emulated_metal(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Swap the Metal launchers for the emulators and pretend a Metal GPU is the default."""
    calls = {"fwd": 0, "bwd": 0}

    def fwd(*a: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        calls["fwd"] += 1
        return emulate_fwd_kernel(*a)

    def bwd(*a: mx.array) -> tuple[mx.array, ...]:
        calls["bwd"] += 1
        return emulate_bwd_kernel(*a)

    monkeypatch.setattr(gdv, "_run_fwd_metal", fwd)
    monkeypatch.setattr(gdv, "_run_bwd_metal", bwd)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    return calls


@pytest.mark.parametrize("t_len", T_CASES)
@pytest.mark.parametrize(
    ("g_mode", "beta_zero"), [("rand", False), ("mixed", True), ("zero", False)]
)
def test_emulated_kernel_custom_vjp_matches_reference(
    emulated_metal: dict[str, int], t_len: int, g_mode: str, beta_zero: bool
) -> None:
    x = make_inputs(t_len, g_mode=g_mode, beta_zero=beta_zero, seed=100 + t_len)
    assert can_use_metal_gdn_vjp(x["q"], x["k"], x["v"], x["g"], x["beta"])
    with mx.stream(mx.cpu):
        v_ref, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a), x)
        v_met, g_met = grads_of(lambda *a: gated_delta_vjp(*a), x)  # -> custom_function
    assert emulated_metal["bwd"] == 1 and emulated_metal["fwd"] == 2  # fwd + VJP recompute
    assert rel_l2(v_met, v_ref) < CPU_REL_TOL
    assert_grads_match(g_met, g_ref, CPU_REL_TOL, f"emulated T={t_len} g={g_mode}")
    assert g_met[5].dtype == mx.float32


def test_emulated_kernel_bf16_casts_and_none_state(emulated_metal: dict[str, int]) -> None:
    x = make_inputs(33, dtype=mx.bfloat16, seed=4)
    with mx.stream(mx.cpu):
        y, s = gated_delta_vjp(x["q"], x["k"], x["v"], x["g"], x["beta"])  # state_in=None
        assert y.dtype == mx.bfloat16 and s.dtype == mx.float32
        assert emulated_metal["fwd"] == 1

        def loss(q: mx.array, k: mx.array, v: mx.array, g: mx.array, beta: mx.array) -> mx.array:
            out: Any = gated_delta_metal_ckpt(q, k, v, g, beta, x["state"])
            return (out[0].astype(mx.float32) * x["w_y"]).sum()

        grads = mx.grad(loss, argnums=(0, 1, 2, 3, 4))(x["q"], x["k"], x["v"], x["g"], x["beta"])
    assert [gr.dtype for gr in grads] == [mx.bfloat16] * 3 + [mx.float32, mx.bfloat16]
    assert all_finite(*grads)


def test_can_use_metal_gdn_vjp_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    x = make_inputs(4)
    q, k, v, g, beta = x["q"], x["k"], x["v"], x["g"], x["beta"]
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert not can_use_metal_gdn_vjp(q, k, v, g, beta)  # CT 109
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not can_use_metal_gdn_vjp(q, k, v, g, beta)  # CPU stream
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    assert can_use_metal_gdn_vjp(q, k, v, g, beta)
    assert not can_use_metal_gdn_vjp(q, k, v, g, beta, mask=mx.ones((2, 4), dtype=mx.bool_))
    assert not can_use_metal_gdn_vjp(q, k, v, g, beta, chunk_size=64)
    assert not can_use_metal_gdn_vjp(q, k, v, g[..., None] * mx.ones((32,)), beta)  # per-Dk g
    q48 = mx.zeros((2, 4, 2, 48))
    assert not can_use_metal_gdn_vjp(q48, q48, v, g, beta)  # Dk not in (32, 64, 128)
    assert not can_use_metal_gdn_vjp(q, mx.zeros((2, 4, 2, 64)), v, g, beta)  # Dk mismatch
    assert not can_use_metal_gdn_vjp(q, k, mx.zeros((2, 4, 3, 32)), g, beta)  # Hv % Hk != 0


# --------------------------------------------------------------------------------------
# 4. qwen4_exp monkey-patch context manager (fake mlx_lm on CT 109)
# --------------------------------------------------------------------------------------
@pytest.fixture
def fake_qwen4_layers(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    def stock(*_a: object, **_k: object) -> str:
        return "stock"

    names = ["mlx_lm", "mlx_lm.models", "mlx_lm.models.qwen4_exp", gdv.QWEN4_LAYERS_MODULE]
    mods = {n: types.ModuleType(n) for n in names}
    mods[gdv.QWEN4_LAYERS_MODULE].gated_delta_update = stock  # type: ignore[attr-defined]
    for n, mod in mods.items():
        monkeypatch.setitem(sys.modules, n, mod)
    return mods[gdv.QWEN4_LAYERS_MODULE]


def test_patch_qwen4_gdn_vjp_swaps_and_restores(fake_qwen4_layers: types.ModuleType) -> None:
    stock = fake_qwen4_layers.gated_delta_update
    x = make_inputs(3, hv=4)
    a = mx.zeros((2, 3, 4))
    with patch_qwen4_gdn_vjp(force_mlx=True) as layers:
        assert layers is fake_qwen4_layers
        patched = fake_qwen4_layers.gated_delta_update
        assert patched is not stock
        y, s = patched(
            x["q"], x["k"], x["v"], a=a, b=a, A_log=mx.zeros((4,)), dt_bias=mx.zeros((4,)),
            state=None, mask=None, use_kernel=False,
        )  # fmt: skip
        assert y.shape == (2, 3, 4, 32) and s.shape == (2, 4, 32, 32)
    assert fake_qwen4_layers.gated_delta_update is stock

    with pytest.raises(RuntimeError, match="step failed"), patch_qwen4_gdn_vjp():
        raise RuntimeError("step failed")
    assert fake_qwen4_layers.gated_delta_update is stock  # restored in finally


# --------------------------------------------------------------------------------------
# 5. Real Metal kernels (Mac M5 Pro only)
# --------------------------------------------------------------------------------------
metal_only = pytest.mark.skipif(not HAS_METAL, reason="Metal GPU required (CT 109 has none)")


@metal_only
@pytest.mark.parametrize("t_len", T_CASES)
@pytest.mark.parametrize(
    ("g_mode", "beta_zero"), [("rand", False), ("mixed", True), ("zero", False)]
)
def test_metal_vjp_matches_fp32_cpu_reference(t_len: int, g_mode: str, beta_zero: bool) -> None:
    x = make_inputs(t_len, b=1, hk=16, hv=32, dk=128, dv=128, g_mode=g_mode, beta_zero=beta_zero)
    with mx.stream(mx.cpu):
        _, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a), x)
    with mx.stream(mx.gpu):
        assert can_use_metal_gdn_vjp(x["q"], x["k"], x["v"], x["g"], x["beta"])
        _, g_met = grads_of(lambda *a: gated_delta_vjp(*a), x)
    assert_grads_match(g_met, g_ref, GPU_REL_TOL, f"metal fp32 T={t_len} g={g_mode}")


@metal_only
@pytest.mark.parametrize("t_len", [17, 64])
def test_metal_vjp_bf16_qwen4_dims(t_len: int) -> None:
    x = make_inputs(t_len, b=1, hk=16, hv=32, dk=128, dv=128, g_mode="mixed", dtype=mx.bfloat16)
    x32 = {n: a.astype(mx.float32) for n, a in x.items()}
    with mx.stream(mx.cpu):
        _, g_ref = grads_of(lambda *a: gated_delta_ops_ref(*a), x32)
    with mx.stream(mx.gpu):
        _, g_met = grads_of(lambda *a: gated_delta_vjp(*a), x)
    assert_grads_match(g_met, g_ref, 2e-2, f"metal bf16 T={t_len}")


@metal_only
def test_metal_forward_matches_reference_and_ckpts() -> None:
    x = make_inputs(65, b=2, hk=16, hv=32, dk=128, dv=128)
    with mx.stream(mx.gpu):
        y, s_out, ckpts = gdv._run_fwd_metal(x["q"], x["k"], x["v"], x["g"], x["beta"], x["state"])
        mx.eval(y, s_out, ckpts)
    with mx.stream(mx.cpu):
        y_r, s_r, ck_r = emulate_fwd_kernel(x["q"], x["k"], x["v"], x["g"], x["beta"], x["state"])
    assert ckpts.shape == (2, 3, 32, 128, 128)
    assert rel_l2(y, y_r) < GPU_REL_TOL and rel_l2(s_out, s_r) < GPU_REL_TOL
    assert rel_l2(ckpts, ck_r) < GPU_REL_TOL
