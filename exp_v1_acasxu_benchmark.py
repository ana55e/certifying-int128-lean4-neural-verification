"""
exp_v1_acasxu_benchmark.py — Exp V1: Full 186-Instance VNN-COMP ACAS Xu Benchmark

1. Validates quantized FastReLUMLP (`w_bits=24`) against exact FP64 ONNX evaluation across all 45 models.
2. Uses exact `fv.parse_vnnlib_spec_exact` (`fractions.Fraction`), outward/inward `x_bits=20` grids,
   `B_work=30, B_a=24, B_lam=16`, and subtracts the exact ONNX weight-quantization perturbation bound
   `eps_onnx_int` from EVERY UNSAT margin (root and BaB leaves).
3. Verifies EVERY SAT counterexample inside exact VNNLIB bounds against BOTH `eval_onnx_exact_f32`
   and `eval_onnx_exact_f64` (unquantized original ONNX weights).
4. Reports two apples-to-apples comparisons across all 186 instances:
     - Root-Only Parity (matched 16-step GPU alpha-CROWN slopes + -eps_onnx):
       `bf16_root`, `fp16_root`, `fp32_root`, `outward_fp64_root`, `triangle_lp_highs_root`, `ours_int128_root`
     - `5.0s` BaB+PGD Parity:
       `outward_fp64_bab` (CPU FP64 alpha/CPU PGD), `outward_fp64_gpu_bab` (matched GPU alpha/GPU PGD),
       vs `ours_gpu_to_int128_bab` (GPU alpha/PGD + batched C __int128)
5. Exports 2 complete 100% full-domain (`subbox_frac = 1.0`, uncropped VNNLIB input box) root-verified
   progressive-CROWN Lean 4 proofs using `theorem_perturbed_mlp_sound` (`rhsFloor - epsOnnx`) across
   parallel neuron/layer shard modules in `AcasXuCert/` (`by decide`, zero `sorryAx`, zero `ofReduceBool`).

Saves:
  - results/exp_v1_acasxu_186.csv
  - results/exp_v1_summary.json
  - lean_verifier/CertVerifier/Benchmarks/AcasXuCert.lean + shards
"""
# See results/exp_v1_acasxu_186.csv for the per-instance records.
import argparse
import csv
import ctypes
import heapq
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
import torch

import fast_verifier as fv
import control_train_utils as ctu

ROOT = Path(__file__).resolve().parent
ACAS_DIR = ROOT / "benchmarks" / "acasxu"


def eval_onnx_fp64(onnx_path: str, X: np.ndarray) -> np.ndarray:
    """Exact FP64 NumPy execution of an ACAS Xu ONNX graph."""
    model = onnx.load(onnx_path)
    inits: Dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init).astype(np.float64)
        for init in model.graph.initializer
    }
    in_candidates = [inp for inp in model.graph.input if inp.name not in inits]
    in_info = in_candidates[0] if in_candidates else model.graph.input[0]
    in_name = in_info.name
    in_shape = [d.dim_value if d.dim_value > 0 else -1 for d in in_info.type.tensor_type.shape.dim]
    x_shaped = np.asarray(X, dtype=np.float64)
    if len(in_shape) == 4:
        x_shaped = x_shaped.reshape(-1, 1, 1, x_shaped.shape[-1])

    env: Dict[str, np.ndarray] = {in_name: x_shaped}
    env.update(inits)

    for node in model.graph.node:
        op = node.op_type
        ins = [env[name] for name in node.input if name]
        if op == "Sub":
            val = ins[0] - ins[1]
        elif op == "Add":
            val = ins[0] + ins[1]
        elif op == "Flatten":
            val = ins[0].reshape(ins[0].shape[0], -1)
        elif op == "Reshape":
            val = ins[0].reshape(ins[1].astype(np.int64))
        elif op == "MatMul":
            val = ins[0] @ ins[1]
        elif op == "Gemm":
            A, B = ins[0], ins[1]
            C = ins[2] if len(ins) > 2 else 0.0
            attrs = {a.name: a for a in node.attribute}
            if "transA" in attrs and attrs["transA"].i:
                A = A.T
            if "transB" in attrs and attrs["transB"].i:
                B = B.T
            alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
            beta = attrs["beta"].f if "beta" in attrs else 1.0
            val = alpha * (A @ B) + beta * C
        elif op == "Relu":
            val = np.maximum(0.0, ins[0])
        else:
            raise ValueError(f"Unsupported ONNX op {op} in {onnx_path}")
        env[node.output[0]] = val

    out = env[model.graph.output[0].name]
    return out.reshape(out.shape[0], -1)


def validate_45_onnx_models(w_bits: int = 24) -> Tuple[Dict[str, fv.FastReLUMLP], dict]:
    print(f"Validating 45 ACAS Xu ONNX models at w_bits={w_bits} against exact FP64 ONNX...")
    onnx_files = sorted(ACAS_DIR.glob("*.onnx"))
    assert len(onnx_files) == 45, f"Expected 45 ONNX files, found {len(onnx_files)}"
    rng = np.random.default_rng(2026)
    pts = rng.uniform(-0.5, 0.5, size=(500, 5)).astype(np.float64)

    models: Dict[str, fv.FastReLUMLP] = {}
    max_abs = 0.0
    max_rel = 0.0
    worst_model = ""
    mean_max_abs = 0.0
    for p in onnx_files:
        m = fv.FastReLUMLP.from_onnx(str(p), w_bits=w_bits)
        y_onnx = eval_onnx_fp64(str(p), pts)
        y_q = m.eval_float(pts)
        abs_diff = np.abs(y_onnx - y_q)
        err = float(np.max(abs_diff))
        rel = float(np.max(abs_diff / np.maximum(1.0, np.abs(y_onnx))))
        mean_max_abs += err
        max_rel = max(max_rel, rel)
        if err > max_abs:
            max_abs = err
            worst_model = p.name
        assert err < 1e-4, f"Quantization drift too high on {p.name}: abs={err}, rel={rel}"
        models[p.name] = m

    mean_max_abs /= len(onnx_files)
    print(f"  PASS 45/45 ONNX models! max_abs={max_abs:.3e} ({worst_model}), max_rel={max_rel:.3e}, avg_max_abs={mean_max_abs:.3e}")
    return models, {
        "num_models": len(onnx_files),
        "w_bits": w_bits,
        "num_eval_pts": 500,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "avg_max_abs_err": mean_max_abs,
        "worst_model": worst_model,
    }


def _box_grids_from_exact(lo_f: List[Fraction], hi_f: List[Fraction], x_bits: int):
    assert all(v is not None for v in lo_f) and all(v is not None for v in hi_f)
    D_x = 1 << x_bits
    x_lo_outer_i = [(v.numerator * D_x) // v.denominator for v in lo_f]
    x_hi_outer_i = [((v.numerator * D_x) + v.denominator - 1) // v.denominator for v in hi_f]
    x_lo_inner_i = [((v.numerator * D_x) + v.denominator - 1) // v.denominator for v in lo_f]
    x_hi_inner_i = [(v.numerator * D_x) // v.denominator for v in hi_f]
    return x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i


def pgd_falsify_clause(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    x_lo_inner_i: List[int],
    x_hi_inner_i: List[int],
    x_bits: int,
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    device: str = "cpu",
    n_starts: int = 256,
    steps: int = 30,
    seed: int = 42,
    deadline: Optional[float] = None,
) -> Optional[List[int]]:
    """
    Search for an exact integer witness inside [x_lo_inner_i, x_hi_inner_i] <= [lo_f, hi_f]
    satisfying EVERY unsafe inequality c_vec^T Y(x) <= rhs in `clause_ex`.
    Strictly verified on the ORIGINAL unquantized ONNX network via BOTH `eval_onnx_exact_f32`
    and `eval_onnx_exact_f64` inside the exact Fraction VNNLIB box!
    """
    if any(x_lo_inner_i[j] > x_hi_inner_i[j] for j in range(model.in_dim)):
        return None
    if deadline is not None and time.perf_counter() >= deadline:
        return None
    D_x = 1 << x_bits

    def check_exact_onnx_cand(xi: List[int]) -> bool:
        for j in range(model.in_dim):
            if not (x_lo_inner_i[j] <= xi[j] <= x_hi_inner_i[j]):
                return False
            xf_exact = Fraction(xi[j], D_x)
            if xf_exact < lo_f[j] or xf_exact > hi_f[j]:
                return False
        x_np = np.array([[math.ldexp(v, -x_bits) for v in xi]], dtype=np.float64)
        y32 = model.eval_onnx_exact_f32(x_np)[0]
        y64 = model.eval_onnx_exact_f64(x_np)[0]
        for c_f, rhs_f in clause_ex:
            dot32 = sum(c_f[k] * Fraction(float(y32[k])) for k in range(model.out_dim) if c_f[k] != 0)
            dot64 = sum(c_f[k] * Fraction(float(y64[k])) for k in range(model.out_dim) if c_f[k] != 0)
            if dot32 > rhs_f or dot64 > rhs_f:
                return False
        return True

    xl_f = np.array([math.ldexp(v, -x_bits) for v in x_lo_inner_i], dtype=np.float64)
    xh_f = np.array([math.ldexp(v, -x_bits) for v in x_hi_inner_i], dtype=np.float64)

    Ws, bs = model.to_torch(device=device, dtype=torch.float32)
    xl_t = torch.tensor(xl_f, device=device, dtype=torch.float32)
    xh_t = torch.tensor(xh_f, device=device, dtype=torch.float32)
    C_mat = torch.tensor(
        np.stack([np.array([float(v) for v in c_f], dtype=np.float32) for c_f, _ in clause_ex]),
        device=device, dtype=torch.float32,
    )
    rhs_t = torch.tensor([float(r_f) for _, r_f in clause_ex], device=device, dtype=torch.float32)

    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        u_scan = torch.rand((4096, model.in_dim), generator=g, dtype=torch.float32).to(device)
        x_scan = xl_t + u_scan * (xh_t - xl_t)
        h_s = x_scan
        for l_idx in range(len(Ws) - 1):
            h_s = torch.relu(h_s @ Ws[l_idx].T + bs[l_idx])
        y_s = h_s @ Ws[-1].T + bs[-1]
        scan_viol = ((y_s @ C_mat.T) - rhs_t).max(dim=1).values
        scan_order = torch.argsort(scan_viol)[:16]
        if float(scan_viol[scan_order[0]].item()) < 0.05:
            for cand in x_scan[scan_order].cpu().numpy():
                if deadline is not None and time.perf_counter() >= deadline:
                    return None
                xi = [
                    max(x_lo_inner_i[j], min(x_hi_inner_i[j], int(round(float(cand[j]) * D_x))))
                    for j in range(model.in_dim)
                ]
                if check_exact_onnx_cand(xi):
                    return xi

    u = torch.rand((n_starts, model.in_dim), generator=g, dtype=torch.float32).to(device)
    x0 = xl_t + u * (xh_t - xl_t)
    if n_starts >= 16:
        with torch.no_grad():
            x0[:16] = x_scan[scan_order[:16]]
    x = x0.clone().detach().requires_grad_(True)
    step_sz = (xh_t - xl_t).clamp(min=1e-7) * 0.03

    for st_i in range(steps):
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        y = h @ Ws[-1].T + bs[-1]
        raw_margin = (y @ C_mat.T) - rhs_t
        loss = torch.maximum(raw_margin, torch.zeros_like(raw_margin)).sum() + 0.05 * raw_margin.max(dim=1).values.sum()
        loss.backward()
        with torch.no_grad():
            decay = 1.0 - 0.5 * (st_i / max(1, steps))
            x -= (step_sz * decay) * torch.sign(x.grad)
            x.clamp_(xl_t, xh_t)
            x.grad.zero_()

    with torch.no_grad():
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        y = h @ Ws[-1].T + bs[-1]
        max_viol = ((y @ C_mat.T) - rhs_t).max(dim=1).values
        order = torch.argsort(max_viol)[:24].cpu().numpy()
        x_cands = x[order].cpu().numpy()

    for cand in x_cands:
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        xi = [
            max(x_lo_inner_i[j], min(x_hi_inner_i[j], int(round(float(cand[j]) * D_x))))
            for j in range(model.in_dim)
        ]
        if check_exact_onnx_cand(xi):
            return xi
    return None


def _build_ineqs_with_eps(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    x_bits: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    alphas_list=None,
):
    x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i = _box_grids_from_exact(lo_f, hi_f, x_bits)
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)
    xl_out_f = np.array([v / D_x for v in x_lo_outer_i], dtype=np.float64)
    xh_out_f = np.array([v / D_x for v in x_hi_outer_i], dtype=np.float64)

    ineqs = []
    used_fb = False
    for k_idx, (c_f, rhs_f) in enumerate(clause_ex):
        assert all(c_f[j].denominator == 1 for j in range(model.out_dim))
        t_c_i = [int(c_f[j]) for j in range(model.out_dim)]
        t_c_f = np.array(t_c_i, dtype=np.float64)
        rhs_sc = (-rhs_f) * D_tot
        rhs_fl = rhs_sc.numerator // rhs_sc.denominator
        alp_k = alphas_list[k_idx] if alphas_list is not None else None
        res_root = fv.exact_int_verify_fast(
            model, x_lo_outer_i, x_hi_outer_i, x_bits, t_c_i,
            alphas_float=alp_k, B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
        )
        used_fb = used_fb or res_root["used_fallback"]
        eps_onnx = fv.compute_onnx_perturbation_bound_exact(
            model, res_root["u_b_int"], res_root["x_lo_b"], res_root["x_hi_b"], B_work, B_a, t_c_i
        )
        eff_rhs_fl = rhs_fl - eps_onnx
        eff_rhs_f64 = math.ldexp(eff_rhs_fl, -(B_a + B_work)) - 1e-12
        ineqs.append({
            "t_c_i": t_c_i,
            "t_c_f": t_c_f,
            "rhs_f": rhs_f,
            "rhs_floor": rhs_fl,
            "eps_onnx_int": eps_onnx,
            "eff_rhs_floor": eff_rhs_fl,
            "eff_rhs_f64": eff_rhs_f64,
            "root_res": res_root,
        })
    return x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i, xl_out_f, xh_out_f, ineqs, used_fb


def _precompute_clause_base_ineqs(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    x_bits: int,
    B_work: int,
    B_a: int,
    B_lam: int,
):
    """
    Precompute ONNX perturbation budgets outside baseline timers (`outward_fp64`, `triangle_lp`)
    so baselines are never penalized by C `__int128` calls. Note progressive CROWN `u_b_int`
    is purely input-box dependent (`alphas_float=None`), so computing it once per box suffices.
    """
    x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i = _box_grids_from_exact(lo_f, hi_f, x_bits)
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)
    xl_out_f = np.array([v / D_x for v in x_lo_outer_i], dtype=np.float64)
    xh_out_f = np.array([v / D_x for v in x_hi_outer_i], dtype=np.float64)

    probe_c = [1] + [0] * (model.out_dim - 1)
    probe_res = fv.exact_int_verify_fast(
        model, x_lo_outer_i, x_hi_outer_i, x_bits, probe_c,
        alphas_float=None, B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
    )

    pre_ineqs = []
    for c_f, rhs_f in clause_ex:
        assert all(c_f[j].denominator == 1 for j in range(model.out_dim))
        t_c_i = [int(c_f[j]) for j in range(model.out_dim)]
        t_c_f = np.array(t_c_i, dtype=np.float64)
        rhs_sc = (-rhs_f) * D_tot
        rhs_fl = rhs_sc.numerator // rhs_sc.denominator
        eps_onnx = fv.compute_onnx_perturbation_bound_exact(
            model, probe_res["u_b_int"], probe_res["x_lo_b"], probe_res["x_hi_b"], B_work, B_a, t_c_i
        )
        eff_rhs_fl = rhs_fl - eps_onnx
        eff_rhs_f64 = math.ldexp(eff_rhs_fl, -(B_a + B_work)) - 1e-12
        pre_ineqs.append({
            "t_c_i": t_c_i,
            "t_c_f": t_c_f,
            "rhs_f": rhs_f,
            "rhs_floor": rhs_fl,
            "eps_onnx_int": eps_onnx,
            "eff_rhs_floor": eff_rhs_fl,
            "eff_rhs_f64": eff_rhs_f64,
        })
    return x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i, xl_out_f, xh_out_f, pre_ineqs


def solve_bab_clause_parity(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    x_bits: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    backend: str,
    device: str,
    timeout_s: float,
    max_boxes: int = 4096,
    precomputed_clause=None,
) -> Tuple[str, int, bool]:
    """
    Shared BaB + PGD parity solver comparing:
      - `ours_int128`: GPU root alpha-CROWN/PGD + batched C __int128 with -eps_onnx_int
      - `outward_fp64_gpu`: IDENTICAL GPU root alpha-CROWN/PGD + C Outward-FP64 (`FE_UPWARD`) with -eps_onnx_f64
      - `outward_fp64`: CPU FP64 alpha-CROWN/PGD + C Outward-FP64 (`FE_UPWARD`) with -eps_onnx_f64
    """
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)
    is_out64 = backend in ("outward_fp64", "outward_fp64_gpu")
    if backend == "outward_fp64":
        alpha_dev, alpha_dtype, pgd_dev = "cpu", "float64", "cpu"
        assert precomputed_clause is not None
        x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i, xl_out_f, xh_out_f, ineqs = precomputed_clause
    elif backend == "outward_fp64_gpu":
        alpha_dev, alpha_dtype, pgd_dev = device, "float32", device
        assert precomputed_clause is not None
        x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i, xl_out_f, xh_out_f, ineqs = precomputed_clause
    else:
        alpha_dev, alpha_dtype, pgd_dev = device, "float32", device
        x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i = _box_grids_from_exact(lo_f, hi_f, x_bits)
        xl_out_f = np.array([v / D_x for v in x_lo_outer_i], dtype=np.float64)
        xh_out_f = np.array([v / D_x for v in x_hi_outer_i], dtype=np.float64)

    alphas_root = []
    A_roots = []
    for c_f, _ in clause_ex:
        if time.perf_counter() >= deadline:
            return "timeout", 0, False
        tc_f = np.array([int(c_f[k]) for k in range(model.out_dim)], dtype=np.float64)
        _, A_lo_r, _, alp_r, _, _ = fv.alpha_crown_torch(
            model, xl_out_f, xh_out_f, tc_f, steps=16, dtype_str=alpha_dtype, device=alpha_dev
        )
        alphas_root.append(alp_r)
        A_roots.append(A_lo_r)

    if is_out64:
        used_fb = False
    else:
        _, _, _, _, _, _, ineqs, used_fb = _build_ineqs_with_eps(
            model, lo_f, hi_f, clause_ex, x_bits, B_work, B_a, B_lam, alphas_list=alphas_root
        )

    boxes_evaled = 0
    best_root_score = -1e18
    best_alphas = None
    best_A_lo = None

    for k_idx, ineq in enumerate(ineqs):
        if time.perf_counter() >= deadline:
            return "timeout", boxes_evaled, used_fb
        boxes_evaled += 1
        if is_out64:
            out = fv.outward_fp64_verify(model, xl_out_f, xh_out_f, ineq["t_c_f"], alphas_float=alphas_root[k_idx])
            if out["lb"] + ineq["eff_rhs_f64"] > 0.0:
                return "UNSAT", boxes_evaled, False
            margin_f = out["lb"] + ineq["eff_rhs_f64"]
            A_cand = out["A_lo"]
        else:
            r = ineq["root_res"]
            if r["lb_int"] + ineq["eff_rhs_floor"] > 0:
                return "UNSAT", boxes_evaled, used_fb
            margin_f = (r["lb_int"] + ineq["eff_rhs_floor"]) / float(D_tot)
            A_cand = A_roots[k_idx]

        if margin_f > best_root_score:
            best_root_score = margin_f
            best_alphas = alphas_root[k_idx]
            best_A_lo = A_cand

    if time.perf_counter() >= deadline:
        return "timeout", boxes_evaled, used_fb

    if pgd_falsify_clause(
        model, lo_f, hi_f, x_lo_inner_i, x_hi_inner_i, x_bits, clause_ex,
        device=pgd_dev, deadline=deadline,
    ) is not None:
        return "SAT", boxes_evaled, used_fb

    pq = [(best_root_score, 0, x_lo_outer_i, x_hi_outer_i, best_A_lo)]
    nid = 1

    while pq and boxes_evaled < max_boxes and time.perf_counter() < deadline:
        children_lo = []
        children_hi = []
        pop_cnt = min(len(pq), 64)
        for _ in range(pop_cnt):
            _, _, blo, bhi, pA = heapq.heappop(pq)
            widths = [bhi[j] - blo[j] for j in range(model.in_dim)]
            best_dim = -1
            best_sc = -1.0
            for j in range(model.in_dim):
                if widths[j] < 2:
                    continue
                sens_j = float(abs(pA[j])) if pA is not None else 1.0
                sc_j = (sens_j + 1e-3) * float(widths[j])
                if sc_j > best_sc:
                    best_sc = sc_j
                    best_dim = j
            if best_dim < 0:
                if pgd_falsify_clause(
                    model, lo_f, hi_f,
                    [max(blo[j], x_lo_inner_i[j]) for j in range(model.in_dim)],
                    [min(bhi[j], x_hi_inner_i[j]) for j in range(model.in_dim)],
                    x_bits, clause_ex, device=pgd_dev, n_starts=16, steps=10, deadline=deadline,
                ) is not None:
                    return "SAT", boxes_evaled, used_fb
                return "timeout", boxes_evaled, used_fb

            mid = (blo[best_dim] + bhi[best_dim]) // 2
            hi_l = list(bhi); hi_l[best_dim] = mid
            lo_r = list(blo); lo_r[best_dim] = mid
            children_lo.extend([blo, lo_r])
            children_hi.extend([hi_l, bhi])

        if not children_lo:
            break

        c_lo_np = np.array(children_lo, dtype=np.int64)
        c_hi_np = np.array(children_hi, dtype=np.int64)
        boxes_evaled += len(children_lo)

        box_certified = [False] * len(children_lo)
        box_best_margin = [-1e18] * len(children_lo)
        box_best_A = [None] * len(children_lo)

        for k_idx, ineq in enumerate(ineqs):
            if time.perf_counter() >= deadline:
                return "timeout", boxes_evaled, used_fb
            rem_idx = [i for i, ok in enumerate(box_certified) if not ok]
            if not rem_idx:
                break
            for chunk_start in range(0, len(rem_idx), 16):
                if time.perf_counter() >= deadline:
                    return "timeout", boxes_evaled, used_fb
                sub_rem = rem_idx[chunk_start : chunk_start + 16]
                alp_for_ineq = [alphas_root[k_idx]] * len(sub_rem)
                if is_out64:
                    xl_b_f = c_lo_np[sub_rem].astype(np.float64) / float(D_x)
                    xh_b_f = c_hi_np[sub_rem].astype(np.float64) / float(D_x)
                    b_res = fv.outward_fp64_verify_batch(
                        model, xl_b_f, xh_b_f, ineq["t_c_f"], alphas_batch=alp_for_ineq
                    )
                    for local_k, orig_i in enumerate(sub_rem):
                        r = b_res[local_k]
                        marg_f = r["lb"] + ineq["eff_rhs_f64"]
                        if marg_f > 0.0:
                            box_certified[orig_i] = True
                        elif marg_f > box_best_margin[orig_i]:
                            box_best_margin[orig_i] = marg_f
                            box_best_A[orig_i] = r["A_lo"]
                else:
                    b_res = fv.exact_int_verify_batch_fast(
                        model, c_lo_np[sub_rem], c_hi_np[sub_rem], x_bits, ineq["t_c_i"],
                        alphas_batch=alp_for_ineq, B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=False,
                    )
                    for local_k, orig_i in enumerate(sub_rem):
                        r = b_res[local_k]
                        used_fb = used_fb or r["used_fallback"]
                        marg = r["lb_int"] + ineq["eff_rhs_floor"]
                        if marg > 0:
                            box_certified[orig_i] = True
                        else:
                            marg_f = marg / float(D_tot)
                            if marg_f > box_best_margin[orig_i]:
                                box_best_margin[orig_i] = marg_f
                                box_best_A[orig_i] = r["A_lo_int"]

        for i in range(len(children_lo)):
            if not box_certified[i]:
                heapq.heappush(pq, (box_best_margin[i], nid, children_lo[i], children_hi[i], box_best_A[i]))
                nid += 1

        if pq and pq[0][0] > -0.25 and time.perf_counter() < deadline:
            _, _, w_lo, w_hi, _ = pq[0]
            in_lo = [max(w_lo[j], x_lo_inner_i[j]) for j in range(model.in_dim)]
            in_hi = [min(w_hi[j], x_hi_inner_i[j]) for j in range(model.in_dim)]
            if all(in_lo[j] <= in_hi[j] for j in range(model.in_dim)):
                if pgd_falsify_clause(
                    model, lo_f, hi_f, in_lo, in_hi, x_bits, clause_ex,
                    device=pgd_dev, n_starts=32, steps=15, seed=nid, deadline=deadline,
                ) is not None:
                    return "SAT", boxes_evaled, used_fb

    if not pq:
        return "UNSAT", boxes_evaled, used_fb
    return "timeout", boxes_evaled, used_fb


def _get_gpu_root_alphas_clause(
    model: fv.FastReLUMLP, xl_f: np.ndarray, xh_f: np.ndarray, ineqs: list, device: str, alpha_cache: dict, key: tuple
):
    """Run (and cache) 16-step GPU FP32 alpha-CROWN slopes per clause inequality + cumulative Stage-1 timing."""
    if key in alpha_cache:
        return alpha_cache[key]
    alps = []
    cum_s = []
    t_acc = 0.0
    for ineq in ineqs:
        ts = time.perf_counter()
        _, _, _, alp, _, _ = fv.alpha_crown_torch(
            model, xl_f, xh_f, ineq["t_c_f"], steps=16, dtype_str="float32", device=device
        )
        t_acc += time.perf_counter() - ts
        alps.append(alp)
        cum_s.append(t_acc)
    alpha_cache[key] = (alps, cum_s)
    return alps, cum_s


def run_root_float_method(
    model: fv.FastReLUMLP, specs_ex, pre_spec_cache: dict, alpha_cache: dict, dtype_str: str, device: str
) -> Tuple[str, float]:
    t_stage2 = 0.0
    t_stage1 = 0.0
    for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
        for c_idx, clause_ex in enumerate(clauses_ex):
            _, _, _, _, xl_f, xh_f, ineqs = pre_spec_cache[(s_idx, c_idx)]
            alps, cum_s = _get_gpu_root_alphas_clause(
                model, xl_f, xh_f, ineqs, device, alpha_cache, (s_idx, c_idx)
            )
            clause_proved = False
            for k_idx, ineq in enumerate(ineqs):
                t0 = time.perf_counter()
                lb, _, _, _, _ = fv.crown_torch(
                    model, xl_f, xh_f, ineq["t_c_f"], dtype_str=dtype_str, device=device, alphas_float=alps[k_idx]
                )
                t_stage2 += time.perf_counter() - t0
                if lb + ineq["eff_rhs_f64"] > 0.0:
                    t_stage1 += cum_s[k_idx]
                    clause_proved = True
                    break
            if not clause_proved:
                if ineqs:
                    t_stage1 += cum_s[-1]
                return "unknown", t_stage1 + t_stage2
    return "UNSAT", t_stage1 + t_stage2


def run_root_outward_fp64(
    model: fv.FastReLUMLP, specs_ex, pre_spec_cache: dict, alpha_cache: dict, device: str
) -> Tuple[str, float]:
    """Matched 16-step GPU alpha-CROWN -> C FE_UPWARD Outward-FP64 root verifier with -eps_onnx_f64."""
    t_stage2 = 0.0
    t_stage1 = 0.0
    for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
        for c_idx, clause_ex in enumerate(clauses_ex):
            _, _, _, _, xl_f, xh_f, ineqs = pre_spec_cache[(s_idx, c_idx)]
            alps, cum_s = _get_gpu_root_alphas_clause(
                model, xl_f, xh_f, ineqs, device, alpha_cache, (s_idx, c_idx)
            )
            clause_proved = False
            for k_idx, ineq in enumerate(ineqs):
                t0 = time.perf_counter()
                out = fv.outward_fp64_verify(model, xl_f, xh_f, ineq["t_c_f"], alphas_float=alps[k_idx])
                t_stage2 += time.perf_counter() - t0
                if out["lb"] + ineq["eff_rhs_f64"] > 0.0:
                    t_stage1 += cum_s[k_idx]
                    clause_proved = True
                    break
            if not clause_proved:
                if ineqs:
                    t_stage1 += cum_s[-1]
                return "unknown", t_stage1 + t_stage2
    return "UNSAT", t_stage1 + t_stage2


def run_root_triangle_lp(
    model: fv.FastReLUMLP, specs_ex, pre_spec_cache: dict, timeout_s: float = 4.0
) -> Tuple[str, float]:
    t0 = time.perf_counter()
    for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
        for c_idx, clause_ex in enumerate(clauses_ex):
            _, _, _, _, xl_f, xh_f, ineqs = pre_spec_cache[(s_idx, c_idx)]
            clause_proved = False
            for ineq in ineqs:
                if (time.perf_counter() - t0) > timeout_s:
                    return "timeout", time.perf_counter() - t0
                lb_lp, _ = fv.triangle_lp_highs_bound(model, xl_f, xh_f, ineq["t_c_f"])
                if lb_lp is not None and (lb_lp + ineq["eff_rhs_f64"] > 0.0):
                    clause_proved = True
                    break
            if not clause_proved:
                return "unknown", time.perf_counter() - t0
    return "UNSAT", time.perf_counter() - t0


def run_root_ours_int128(
    model: fv.FastReLUMLP, specs_ex, pre_spec_cache: dict, alpha_cache: dict,
    x_bits: int, B_work: int, B_a: int, B_lam: int, device: str
) -> Tuple[str, float, Optional[dict], bool]:
    """Single root GPU 16-step alpha-CROWN -> C __int128 exact check with -eps_onnx_int."""
    t_stage2 = 0.0
    t_stage1 = 0.0
    used_fb = False
    single_root_cand = None

    for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
        for c_idx, clause_ex in enumerate(clauses_ex):
            x_lo_i, x_hi_i, _, _, xl_f, xh_f, ineqs = pre_spec_cache[(s_idx, c_idx)]
            alps, cum_s = _get_gpu_root_alphas_clause(
                model, xl_f, xh_f, ineqs, device, alpha_cache, (s_idx, c_idx)
            )
            clause_proved = False
            for k_idx, ineq in enumerate(ineqs):
                t0 = time.perf_counter()
                r = fv.exact_int_verify_fast(
                    model, x_lo_i, x_hi_i, x_bits, ineq["t_c_i"],
                    alphas_float=alps[k_idx], B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=False,
                )
                t_stage2 += time.perf_counter() - t0
                used_fb = used_fb or r["used_fallback"]
                if r["lb_int"] + ineq["eff_rhs_floor"] > 0:
                    t_stage1 += cum_s[k_idx]
                    clause_proved = True
                    if len(specs_ex) == 1 and len(clauses_ex) == 1:
                        single_root_cand = {
                            "target_c": ineq["t_c_i"],
                            "rhs_floor": ineq["rhs_floor"],
                            "eps_onnx_int": ineq["eps_onnx_int"],
                            "x_lo_i": x_lo_i,
                            "x_hi_i": x_hi_i,
                            "alphas": alps[k_idx],
                        }
                    break
            if not clause_proved:
                if ineqs:
                    t_stage1 += cum_s[-1]
                return "unknown", t_stage1 + t_stage2, None, used_fb
    return "UNSAT", t_stage1 + t_stage2, single_root_cand, used_fb


def _python_ibp_layer(W_int: np.ndarray, b_int: np.ndarray, w_bits: int, B_work: int, cur_lo: List[int], cur_hi: List[int]):
    D_w = 1 << w_bits
    scaleB = 1 << (B_work - w_bits)
    rows, cols = W_int.shape
    lo_o, hi_o = [], []
    for i in range(rows):
        row = W_int[i]
        ln = sum(int(row[j]) * (cur_lo[j] if row[j] >= 0 else cur_hi[j]) for j in range(cols))
        hn = sum(int(row[j]) * (cur_hi[j] if row[j] >= 0 else cur_lo[j]) for j in range(cols))
        bs = int(b_int[i]) * scaleB
        lo_o.append((ln // D_w) + bs)
        hi_o.append(-((-hn) // D_w) + bs)
    return lo_o, hi_o


def export_2_full_domain_acasxu_lean_certs(
    candidates: List[dict],
    models: Dict[str, fv.FastReLUMLP],
    B_work: int,
    B_a: int,
    B_lam: int,
    x_bits: int,
    prev_lean: Optional[dict] = None,
) -> dict:
    """
    Export 2 complete 100% full-domain (`subbox_frac = 1.0`, uncropped VNNLIB input box!)
    progressive-CROWN ACAS Xu proofs to `AcasXuCert/` using parallel 5-neuron shard lemmas
    (`checkNeuronList_append`, `checkAllPreactAux_step_first`, `checkAllPreactAux_step_mid`,
    `checkLinearLBCert_of_parts`) + `theorem_perturbed_mlp_sound` (`rhsFloor - epsOnnx`).
    """
    shift = B_work - x_bits
    ordered: List[dict] = []
    seen_props = set()
    for cand in candidates:
        if cand["vnnlib"] not in seen_props:
            ordered.append(cand)
            seen_props.add(cand["vnnlib"])
    for cand in candidates:
        if cand not in ordered:
            ordered.append(cand)

    chosen = []
    for cand in ordered:
        m = models[cand["onnx"]]
        xlo_b = [int(v) << shift for v in cand["x_lo_i"]]
        xhi_b = [int(v) << shift for v in cand["x_hi_i"]]
        cert = ctu.compute_linear_lb_cert_dict(
            m, xlo_b, xhi_b, cand["target_c"], B_work, B_a, B_lam, alphas_float=cand["alphas"]
        )
        # Recompute eps_onnx on progressive bounds to guarantee exact agreement
        eps_onnx = fv.compute_onnx_perturbation_bound_exact(
            m, cert["uBounds"], xlo_b, xhi_b, B_work, B_a, cand["target_c"]
        )
        if cert["lb_int"] + cand["rhs_floor"] - eps_onnx > 0:
            chosen.append((cand, m, cert, xlo_b, xhi_b, eps_onnx))
            if len(chosen) == 2:
                break

    assert len(chosen) == 2, f"Expected 2 full-domain progressive-CROWN ACAS Xu certs, found {len(chosen)}"

    shard_dir = ctu.BENCH_LEAN_DIR / "AcasXuCert"
    prev_json_path = ctu.RESULTS_DIR / "exp_v1_summary.json"
    if prev_lean is None and prev_json_path.exists():
        try:
            prev_lean = json.loads(prev_json_path.read_text(encoding="utf-8")).get("lean_acasxu_2full_proofs")
        except Exception:
            prev_lean = None
    if (
        "--rebuild-lean" not in sys.argv
        and (shard_dir / "Proof0.lean").exists()
        and (shard_dir / "Proof1.lean").exists()
        and prev_lean
        and len(prev_lean.get("instances", [])) == 2
    ):
        try:
            m0 = chosen[0][2]["lb_int"] + chosen[0][0]["rhs_floor"] - chosen[0][5]
            m1 = chosen[1][2]["lb_int"] + chosen[1][0]["rhs_floor"] - chosen[1][5]
            if (
                prev_lean["instances"][0]["onnx"] == chosen[0][0]["onnx"]
                and prev_lean["instances"][0]["vnnlib"] == chosen[0][0]["vnnlib"]
                and int(prev_lean["instances"][0]["net_margin_int"]) == int(m0)
                and prev_lean["instances"][1]["onnx"] == chosen[1][0]["onnx"]
                and prev_lean["instances"][1]["vnnlib"] == chosen[1][0]["vnnlib"]
                and int(prev_lean["instances"][1]["net_margin_int"]) == int(m1)
            ):
                ok_chk, dt_chk, log_chk = ctu.run_lake_build_module("CertVerifier.Benchmarks.AcasXuCert")
                if ok_chk and "sorryAx" not in log_chk and "ofReduceBool" not in log_chk:
                    print(f"Verified cached AcasXuCert (`{dt_chk:.2f}s` check); preserving cold compile_s={prev_lean['compile_s']}s.")
                    return prev_lean
        except Exception:
            pass

    shard_dir.mkdir(parents=True, exist_ok=True)
    for old_f in shard_dir.glob("*.lean"):
        old_f.unlink()

    chunk_sz = 5
    for idx, (cand, m, cert, xlo_b, xhi_b, eps_onnx) in enumerate(chosen):
        prefix = f"Proof{idx}"
        common_mod = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_Common"

        # Compute exact intermediate IBP boxes from progressive pre-activations
        ibpL_list, ibpU_list = [], []
        cur_l, cur_u = list(xlo_b), list(xhi_b)
        for l_idx in range(m.num_hidden):
            il, iu = _python_ibp_layer(m.W_int[l_idx], m.b_int[l_idx], m.w_bits, B_work, cur_l, cur_u)
            ibpL_list.append(il)
            ibpU_list.append(iu)
            cur_l = [max(0, v) for v in cert["lBounds"][l_idx]]
            cur_u = [max(0, v) for v in cert["uBounds"][l_idx]]

        c_lines = [
            f"/- Common Full-Domain Definitions for ACAS Xu Proof #{idx} ({cand['onnx']} | {cand['vnnlib']}) -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "",
            f"namespace CertVerifier.Benchmarks.AcasXuCert.{prefix}",
            "open CertVerifier",
            "",
            f"-- Instance: {cand['onnx']} | {cand['vnnlib']} (subbox_frac=1.0, full uncropped VNNLIB domain)",
        ]
        lay_names = []
        for l_idx in range(m.num_layers):
            W = m.W_int[l_idx].tolist()
            b = m.b_int[l_idx].tolist()
            r_names = []
            for r_idx, row in enumerate(W):
                rn = f"w_{l_idx}_{r_idx}"
                r_names.append(rn)
                c_lines.append(f"def {rn} : List Int := {ctu._fmt_int_list(row)}")
            ln = f"lay_{l_idx}"
            lay_names.append(ln)
            c_lines.append(
                f"def {ln} : LayerSpec := {{ weights := [{', '.join(r_names)}], biases := {ctu._fmt_int_list(b)} }}"
            )
        c_lines.append(f"def mLayers : List LayerSpec := [{', '.join(lay_names)}]")
        c_lines.append(f"def acasModel : DyadicMLP := {{ wBits := {m.w_bits}, layers := mLayers }}")
        c_lines.append(f"def xLo : List Int := {ctu._fmt_int_list(xlo_b)}")
        c_lines.append(f"def xHi : List Int := {ctu._fmt_int_list(xhi_b)}")
        c_lines.append(f"def targetC : List Int := {ctu._fmt_int_list(cand['target_c'])}")
        c_lines.append(f"def rhsFloor : Int := {cand['rhs_floor']}")
        c_lines.append(f"def epsOnnx : Int := {eps_onnx}")
        c_lines.append("")

        c_lines.append(f"def ibpL_0 : List Int := {ctu._fmt_int_list(ibpL_list[0])}")
        c_lines.append(f"def ibpU_0 : List Int := {ctu._fmt_int_list(ibpU_list[0])}")
        c_lines.append(f"def lB_0 : List Int := {ctu._fmt_int_list(cert['lBounds'][0])}")
        c_lines.append(f"def uB_0 : List Int := {ctu._fmt_int_list(cert['uBounds'][0])}")

        for l_idx in range(1, m.num_hidden):
            dim_l = m.dims[l_idx + 1]
            n_ch = (dim_l + chunk_sz - 1) // chunk_sz
            for nm, arr in (
                (f"ibpL_{l_idx}", ibpL_list[l_idx]),
                (f"ibpU_{l_idx}", ibpU_list[l_idx]),
                (f"lB_{l_idx}", cert["lBounds"][l_idx]),
                (f"uB_{l_idx}", cert["uBounds"][l_idx]),
            ):
                parts = []
                for c_i in range(n_ch):
                    sl = arr[c_i * chunk_sz : (c_i + 1) * chunk_sz]
                    c_lines.append(f"def {nm}_c{c_i} : List Int := {ctu._fmt_int_list(sl)}")
                    parts.append(f"{nm}_c{c_i}")
                expr = parts[0]
                for pt in parts[1:]:
                    expr = f"({expr} ++ {pt})"
                c_lines.append(f"def {nm} : List Int := {expr}")

        for l_idx in range(m.num_hidden):
            c_lines.append(f"def kap_{l_idx} : List Int := {ctu._fmt_int_list(cert['kappas'][l_idx])}")

        c_lines.extend([
            "def acasCert : LinearLBCert := {",
            f"  B_work := {B_work}, B_a := {B_a}, B_lam := {B_lam},",
            f"  lBounds := [{', '.join(f'lB_{l}' for l in range(m.num_hidden))}],",
            f"  uBounds := [{', '.join(f'uB_{l}' for l in range(m.num_hidden))}],",
            f"  kappas := [{', '.join(f'kap_{l}' for l in range(m.num_hidden))}],",
            f"  A_lo := {ctu._fmt_int_list(cert['A_lo'])},",
            f"  d_lo := {cert['d_lo']},",
            f"  lb_int := {cert['lb_int']}",
            "}",
            f"end CertVerifier.Benchmarks.AcasXuCert.{prefix}",
        ])
        (shard_dir / f"{prefix}_Common.lean").write_text("\n".join(c_lines), encoding="utf-8")

        layer_mods = []
        for l_idx in range(1, m.num_hidden):
            dim_l = m.dims[l_idx + 1]
            n_ch = (dim_l + chunk_sz - 1) // chunk_sz
            pref_lays = f"[{', '.join(f'lay_{j}' for j in range(l_idx + 1))}]"
            prev_lbs = f"[{', '.join(f'lB_{j}' for j in range(l_idx))}]"
            prev_ubs = f"[{', '.join(f'uB_{j}' for j in range(l_idx))}]"
            chunk_mods = []
            for c_i in range(n_ch):
                cm = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_L{l_idx}_C{c_i}"
                chunk_mods.append(cm)
                st_k = c_i * chunk_sz
                ch_lines = [
                    "import CertVerifier.Basic",
                    "import CertVerifier.Core",
                    f"import {common_mod}",
                    "set_option maxHeartbeats 0",
                    "set_option maxRecDepth 100000",
                    f"namespace CertVerifier.Benchmarks.AcasXuCert.{prefix}",
                    "open CertVerifier",
                    f"theorem hNeur_{l_idx}_c{c_i} :",
                    f"    checkNeuronList (pow2Int {m.w_bits}) (pow2Int {B_a}) (pow2Int {B_lam}) ({B_work} - {m.w_bits}) xLo xHi",
                    f"      {pref_lays} {prev_lbs} {prev_ubs} (heurKaps (pow2Int {B_lam}) {prev_lbs} {prev_ubs})",
                    f"      {st_k} {dim_l} ibpL_{l_idx}_c{c_i} ibpU_{l_idx}_c{c_i} lB_{l_idx}_c{c_i} uB_{l_idx}_c{c_i} = true := by decide",
                    f"end CertVerifier.Benchmarks.AcasXuCert.{prefix}",
                ]
                (shard_dir / f"{prefix}_L{l_idx}_C{c_i}.lean").write_text("\n".join(ch_lines), encoding="utf-8")

            lm = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_L{l_idx}"
            layer_mods.append(lm)
            l_lines = [
                "import CertVerifier.Basic",
                "import CertVerifier.Core",
                f"import {common_mod}",
                *[f"import {cm}" for cm in chunk_mods],
                "set_option maxHeartbeats 0",
                f"namespace CertVerifier.Benchmarks.AcasXuCert.{prefix}",
                "open CertVerifier",
                f"theorem hIbp_{l_idx} :",
                f"    ibpLayerCheck lay_{l_idx}.weights lay_{l_idx}.biases (pow2Int {m.w_bits}) ({B_work} - {m.w_bits})",
                f"      (reluIntList lB_{l_idx - 1}) (reluIntList uB_{l_idx - 1}) = (ibpL_{l_idx}, ibpU_{l_idx}, true) := by decide",
                f"theorem hLen_{l_idx} :",
                f"    ((ibpL_{l_idx}.length == lB_{l_idx}.length) && (ibpU_{l_idx}.length == lB_{l_idx}.length) && (uB_{l_idx}.length == lB_{l_idx}.length)) = true := by decide",
                f"theorem hNeur_{l_idx} :",
                f"    checkNeuronList (pow2Int {m.w_bits}) (pow2Int {B_a}) (pow2Int {B_lam}) ({B_work} - {m.w_bits}) xLo xHi",
                f"      {pref_lays} {prev_lbs} {prev_ubs} (heurKaps (pow2Int {B_lam}) {prev_lbs} {prev_ubs})",
                f"      0 lB_{l_idx}.length ibpL_{l_idx} ibpU_{l_idx} lB_{l_idx} uB_{l_idx} = true := by",
                f"  have s1 := checkNeuronList_append hNeur_{l_idx}_c0 hNeur_{l_idx}_c1",
            ]
            prev_s = "s1"
            for c_i in range(2, n_ch):
                cur_s = f"s{c_i}"
                l_lines.append(f"  have {cur_s} := checkNeuronList_append {prev_s} hNeur_{l_idx}_c{c_i}")
                prev_s = cur_s
            l_lines.extend([
                f"  exact {prev_s}",
                f"end CertVerifier.Benchmarks.AcasXuCert.{prefix}",
            ])
            (shard_dir / f"{prefix}_L{l_idx}.lean").write_text("\n".join(l_lines), encoding="utf-8")

        p_lines = [
            f"/- Top-Level Full-Domain ONNX-Perturbed Proof #{idx} ({cand['onnx']} | {cand['vnnlib']}) -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            f"import {common_mod}",
            *[f"import {lm}" for lm in layer_mods],
            "",
            "set_option maxHeartbeats 0",
            "set_option maxRecDepth 100000",
            "",
            f"namespace CertVerifier.Benchmarks.AcasXuCert.{prefix}",
            "open CertVerifier",
            "",
            "theorem hIbp_0 :",
            f"    ibpLayerCheck lay_0.weights lay_0.biases (pow2Int {m.w_bits}) ({B_work} - {m.w_bits}) xLo xHi = (ibpL_0, ibpU_0, true) := by decide",
            "theorem hLo_0 : listsLeBool lB_0 ibpL_0 = true := by decide",
            "theorem hHi_0 : listsLeBool ibpU_0 uB_0 = true := by decide",
            "",
            "theorem hPre : checkAllPreactAux acasModel.wBits acasCert.B_work acasCert.B_a acasCert.B_lam xLo xHi",
            "    acasModel.layers acasCert.lBounds acasCert.uBounds [] [] [] xLo xHi = true := by",
            f"  have step6 : checkAllPreactAux {m.w_bits} {B_work} {B_a} {B_lam} xLo xHi [lay_6] [] []",
            "      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_0, lB_1, lB_2, lB_3, lB_4, lB_5] [uB_0, uB_1, uB_2, uB_3, uB_4, uB_5]",
            "      (reluIntList lB_5) (reluIntList uB_5) = true := rfl",
            "  have step5 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3, lay_4]) hIbp_5 hLen_5 hNeur_5 step6",
            "  have step4 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3]) hIbp_4 hLen_4 hNeur_4 step5",
            "  have step3 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2]) hIbp_3 hLen_3 hNeur_3 step4",
            "  have step2 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1]) hIbp_2 hLen_2 hNeur_2 step3",
            "  have step1 := checkAllPreactAux_step_mid (p := lay_0) (ps := []) hIbp_1 hLen_1 hNeur_1 step2",
            "  exact checkAllPreactAux_step_first hIbp_0 hLo_0 hHi_0 step1",
            "",
            "theorem hTail :",
            "    let D_w := pow2Int acasModel.wBits",
            "    let D_a := pow2Int acasCert.B_a",
            "    let D_lam := pow2Int acasCert.B_lam",
            "    let targetA := targetC.map (· * D_a)",
            "    let (A0, d0, okBw) := backwardOnFwd D_w D_lam (acasCert.B_work - acasModel.wBits) xLo",
            "                            acasModel.layers acasCert.lBounds acasCert.uBounds acasCert.kappas targetA",
            "    let lbCheck := evalLinearMinOnBox A0 d0 xLo xHi",
            "    (!(acasModel.layers.isEmpty) && (acasModel.wBits ≤ acasCert.B_work) && okBw && (A0 == acasCert.A_lo) && (d0 == acasCert.d_lo) &&",
            "      (acasCert.A_lo.length == xLo.length) && (acasCert.lb_int ≤ lbCheck)) = true := by decide",
            "",
            f"theorem hPos : decide (0 < acasCert.lb_int + (rhsFloor - epsOnnx)) = true := by decide",
            "",
            "theorem acasxu_ok : checkBoxCert acasModel xLo xHi targetC (rhsFloor - epsOnnx) acasCert = true := by",
            "  have hLin := checkLinearLBCert_of_parts (m := acasModel) (xLo := xLo) (xHi := xHi) (targetC := targetC) (cert := acasCert) hPre hTail",
            "  unfold checkBoxCert",
            "  rw [hLin, hPos]",
            "  rfl",
            "",
            "theorem acasxu_perturbed_sound (fOrig : List Frac → List Frac)",
            f"    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int {B_work}) (pow2Int_pos {B_work}))",
            f"    (hPert : -Frac.ofDyadic epsOnnx (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) ≤",
            "             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ acasModel x)) :",
            "    Frac.zero < dotIntFrac targetC (fOrig x) +",
            f"      Frac.ofDyadic rhsFloor (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=",
            "  theorem_perturbed_mlp_sound acasModel xLo xHi targetC rhsFloor epsOnnx acasCert acasxu_ok fOrig x hx hPert",
            "",
            "#print axioms acasxu_perturbed_sound",
            f"end CertVerifier.Benchmarks.AcasXuCert.{prefix}",
        ]
        (shard_dir / f"{prefix}.lean").write_text("\n".join(p_lines), encoding="utf-8")

    lean_path = ctu.BENCH_LEAN_DIR / "AcasXuCert.lean"
    umbrella = [
        "/- Auto-generated Parallel Umbrella for 2 Full-Domain 100% Uncropped ACAS Xu ONNX-Perturbed Proofs -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof0",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof1",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert",
        "#print axioms Proof0.acasxu_perturbed_sound",
        "#print axioms Proof1.acasxu_perturbed_sound",
        "end CertVerifier.Benchmarks.AcasXuCert",
    ]
    lean_path.write_text("\n".join(umbrella), encoding="utf-8")

    print(f"Exported 2 full-domain (subbox_frac=1.0) ONNX-perturbed ACAS Xu proofs to {shard_dir}, running `lake build`...")
    ok, dt_s, log = ctu.run_lake_build_module("CertVerifier.Benchmarks.AcasXuCert")
    print(f"Lean AcasXuCert `lake build` success={ok}, time={dt_s:.2f}s")
    for line in log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  LEAN:", line)
    assert ok and "sorryAx" not in log and "ofReduceBool" not in log, f"AcasXuCert Lean build failed!\n{log[-1500:]}"

    return {
        "lean_file": str(lean_path),
        "compile_s": round(dt_s, 3),
        "verified": ok,
        "num_full_domain_proofs": 2,
        "subbox_frac": 1.0,
        "instances": [
            {
                "onnx": cand["onnx"],
                "vnnlib": cand["vnnlib"],
                "subbox_frac": 1.0,
                "x_lo_b": xlo_b,
                "x_hi_b": xhi_b,
                "lb_int": cert["lb_int"],
                "rhs_floor": cand["rhs_floor"],
                "eps_onnx_int": eps_onnx,
                "net_margin_int": cert["lb_int"] + cand["rhs_floor"] - eps_onnx,
            }
            for cand, _, cert, xlo_b, xhi_b, eps_onnx in chosen
        ],
    }


def _run_benchmark(refresh_idx: Optional[List[int]] = None):
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP V1: FULL 186-INSTANCE VNN-COMP ACAS XU BENCHMARK (w_bits=24, x_bits=20)")
    print("=" * 78)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_bits = 24
    x_bits = 20
    B_work, B_a, B_lam = 30, 24, 16
    models, onnx_val = validate_45_onnx_models(w_bits=w_bits)

    # Explicit CUDA warmup before benchmark timers start
    if device == "cuda":
        _wm = fv.FastReLUMLP.from_floats([np.eye(5), np.ones((1, 5))], [np.zeros(5), np.zeros(1)], w_bits=12)
        _ = fv.alpha_crown_torch(_wm, np.zeros(5), np.ones(5), np.ones(1), steps=2, dtype_str="float32", device="cuda")
        torch.cuda.synchronize()

    with open(ACAS_DIR / "acasxu_instances.csv", "r", encoding="utf-8") as f:
        inst_rows = [(r[0].strip(), r[1].strip(), float(r[2])) for r in csv.reader(f) if r]
    assert len(inst_rows) == 186

    p_csv = ctu.RESULTS_DIR / "exp_v1_acasxu_186.csv"
    p_json = ctu.RESULTS_DIR / "exp_v1_summary.json"
    refresh_set = set(refresh_idx) if refresh_idx is not None else None
    existing_rows: Optional[List[dict]] = None
    if refresh_set is not None:
        assert p_csv.exists(), f"Missing {p_csv} for --refresh-idx mode"
        assert all(0 <= i < 186 for i in refresh_set), f"Invalid indices in {refresh_idx}"
        with open(p_csv, "r", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
        assert len(existing_rows) == 186, f"Expected 186 rows in {p_csv}, got {len(existing_rows)}"
        print(f"Incremental refresh mode for indices: {sorted(refresh_set)}")

    vnn_cache: Dict[str, list] = {}
    root_keys = ["bf16_root", "fp16_root", "fp32_root", "outward_fp64_root", "triangle_lp_highs_root", "ours_int128_root"]
    bab_keys = ["outward_fp64_bab", "outward_fp64_gpu_bab", "ours_gpu_to_int128_bab"]
    counts = {
        k: {"UNSAT": 0, "SAT": 0, "other": 0, "time_sum": 0.0, "false_unsat": 0}
        for k in root_keys + bab_keys
    }
    rows = []
    lean_candidates = []
    by_prop: Dict[str, dict] = {}
    total_fallbacks = 0

    for idx, (onnx_name, vnn_name, vnn_to) in enumerate(inst_rows):
        if refresh_set is not None and idx not in refresh_set:
            assert existing_rows is not None
            er = existing_rows[idx]
            assert int(er["idx"]) == idx and er["onnx"] == onnx_name and er["vnnlib"] == vnn_name
            v_bf16, t_bf16 = er["bf16_status"], float(er["bf16_s"])
            v_fp16, t_fp16 = er["fp16_status"], float(er["fp16_s"])
            v_fp32, t_fp32 = er["fp32_status"], float(er["fp32_s"])
            v_out64_r, t_out64_r = er["outward64_root_status"], float(er["outward64_root_s"])
            v_lp, t_lp = er["triangle_lp_status"], float(er["triangle_lp_s"])
            v_ours_r, t_ours_r = er["ours_root_status"], float(er["ours_root_s"])
            v_out64_b, t_out64_b, out64_boxes = er["outward64_bab_status"], float(er["outward64_bab_s"]), int(er["outward64_boxes"])
            v_out64_g, t_out64_g, out64_g_boxes = er["outward64_gpu_bab_status"], float(er["outward64_gpu_bab_s"]), int(er["outward64_gpu_boxes"])
            v_ours_b, t_ours_b, ours_boxes = er["ours_status"], float(er["ours_s"]), int(er["ours_boxes"])
            row_fb = str(er["used_fallback"]).strip().lower() == "true"
            if row_fb:
                total_fallbacks += 1
        else:
            m = models[onnx_name]
            if vnn_name not in vnn_cache:
                vnn_cache[vnn_name] = fv.parse_vnnlib_spec_exact(str(ACAS_DIR / vnn_name), in_dim=5, out_dim=5)
            specs_ex = vnn_cache[vnn_name]

            # Precompute ONNX perturbation bounds outside baseline timers
            pre_spec_cache = {}
            for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
                for c_idx, clause_ex in enumerate(clauses_ex):
                    pre_spec_cache[(s_idx, c_idx)] = _precompute_clause_base_ineqs(
                        m, lo_f, hi_f, clause_ex, x_bits, B_work, B_a, B_lam
                    )

            # 1. Matched 16-step GPU alpha-CROWN + eps_onnx Root-Only Table
            alpha_cache: dict = {}
            v_bf16, t_bf16 = run_root_float_method(m, specs_ex, pre_spec_cache, alpha_cache, "bfloat16", device)
            v_fp16, t_fp16 = run_root_float_method(m, specs_ex, pre_spec_cache, alpha_cache, "float16", device)
            v_fp32, t_fp32 = run_root_float_method(m, specs_ex, pre_spec_cache, alpha_cache, "float32", device)
            v_out64_r, t_out64_r = run_root_outward_fp64(m, specs_ex, pre_spec_cache, alpha_cache, device)
            v_lp, t_lp = run_root_triangle_lp(m, specs_ex, pre_spec_cache, timeout_s=4.0)
            v_ours_r, t_ours_r, rcand, fb_r = run_root_ours_int128(
                m, specs_ex, pre_spec_cache, alpha_cache, x_bits, B_work, B_a, B_lam, device
            )
            if rcand is not None:
                lean_candidates.append({"onnx": onnx_name, "vnnlib": vnn_name, **rcand})

            # 2. Strict 5.0s BaB+PGD Parity Helper
            def run_bab_inst(backend_name: str):
                t0_b = time.perf_counter()
                st_tot = "UNSAT"
                bx_tot = 0
                fb_tot = False
                for s_idx, (lo_f, hi_f, clauses_ex) in enumerate(specs_ex):
                    for c_idx, clause_ex in enumerate(clauses_ex):
                        rem_t = 5.0 - (time.perf_counter() - t0_b)
                        if rem_t <= 0.0:
                            return "timeout", bx_tot, fb_tot, min(5.05, time.perf_counter() - t0_b)
                        pre_c = pre_spec_cache[(s_idx, c_idx)] if backend_name in ("outward_fp64", "outward_fp64_gpu") else None
                        st_c, n_bx, fb_c = solve_bab_clause_parity(
                            m, lo_f, hi_f, clause_ex, x_bits, B_work, B_a, B_lam,
                            backend=backend_name, device=device, timeout_s=rem_t, max_boxes=4096,
                            precomputed_clause=pre_c,
                        )
                        bx_tot += n_bx
                        fb_tot = fb_tot or fb_c
                        if st_c == "SAT":
                            return "SAT", bx_tot, fb_tot, time.perf_counter() - t0_b
                        if st_c != "UNSAT":
                            return "timeout", bx_tot, fb_tot, time.perf_counter() - t0_b
                return st_tot, bx_tot, fb_tot, time.perf_counter() - t0_b

            v_out64_b, out64_boxes, _, t_out64_b = run_bab_inst("outward_fp64")
            v_out64_g, out64_g_boxes, _, t_out64_g = run_bab_inst("outward_fp64_gpu")
            v_ours_b, ours_boxes, ours_fb, t_ours_b = run_bab_inst("ours_int128")
            row_fb = bool(fb_r or ours_fb)
            if row_fb:
                total_fallbacks += 1

        sat_truth = (v_ours_b == "SAT" or v_out64_b == "SAT" or v_out64_g == "SAT")
        verdicts = {
            "bf16_root": (v_bf16, t_bf16),
            "fp16_root": (v_fp16, t_fp16),
            "fp32_root": (v_fp32, t_fp32),
            "outward_fp64_root": (v_out64_r, t_out64_r),
            "triangle_lp_highs_root": (v_lp, t_lp),
            "ours_int128_root": (v_ours_r, t_ours_r),
            "outward_fp64_bab": (v_out64_b, t_out64_b),
            "outward_fp64_gpu_bab": (v_out64_g, t_out64_g),
            "ours_gpu_to_int128_bab": (v_ours_b, t_ours_b),
        }
        for k, (v_st, v_t) in verdicts.items():
            counts[k]["time_sum"] += v_t
            if v_st == "UNSAT":
                counts[k]["UNSAT"] += 1
                if sat_truth:
                    counts[k]["false_unsat"] += 1
            elif v_st == "SAT":
                counts[k]["SAT"] += 1
            else:
                counts[k]["other"] += 1

        for sk in (
            "outward_fp64_root", "triangle_lp_highs_root", "ours_int128_root",
            "outward_fp64_bab", "outward_fp64_gpu_bab", "ours_gpu_to_int128_bab",
        ):
            assert counts[sk]["false_unsat"] == 0, f"Soundness error in {sk} at idx={idx}!"

        prop_key = vnn_name.replace(".vnnlib", "")
        ps = by_prop.setdefault(
            prop_key,
            {
                "n": 0, "UNSAT": 0, "SAT": 0, "timeout": 0,
                "outward64_bab_UNSAT": 0, "outward64_bab_SAT": 0,
                "outward64_gpu_bab_UNSAT": 0, "outward64_gpu_bab_SAT": 0,
                "lp_UNSAT": 0,
            },
        )
        ps["n"] += 1
        ps[v_ours_b if v_ours_b in ("UNSAT", "SAT") else "timeout"] += 1
        if v_out64_b == "UNSAT":
            ps["outward64_bab_UNSAT"] += 1
        elif v_out64_b == "SAT":
            ps["outward64_bab_SAT"] += 1
        if v_out64_g == "UNSAT":
            ps["outward64_gpu_bab_UNSAT"] += 1
        elif v_out64_g == "SAT":
            ps["outward64_gpu_bab_SAT"] += 1
        if v_lp == "UNSAT":
            ps["lp_UNSAT"] += 1

        rows.append({
            "idx": idx,
            "onnx": onnx_name,
            "vnnlib": vnn_name,
            "vnn_timeout_s": vnn_to,
            "bf16_status": v_bf16, "bf16_s": round(t_bf16, 5),
            "fp16_status": v_fp16, "fp16_s": round(t_fp16, 5),
            "fp32_status": v_fp32, "fp32_s": round(t_fp32, 5),
            "outward64_root_status": v_out64_r, "outward64_root_s": round(t_out64_r, 5),
            "triangle_lp_status": v_lp, "triangle_lp_s": round(t_lp, 5),
            "ours_root_status": v_ours_r, "ours_root_s": round(t_ours_r, 5),
            "outward64_bab_status": v_out64_b, "outward64_bab_s": round(t_out64_b, 5),
            "outward64_boxes": out64_boxes,
            "outward64_gpu_bab_status": v_out64_g, "outward64_gpu_bab_s": round(t_out64_g, 5),
            "outward64_gpu_boxes": out64_g_boxes,
            "ours_status": v_ours_b, "ours_s": round(t_ours_b, 5),
            "ours_boxes": ours_boxes,
            "used_fallback": row_fb,
        })
        if (idx + 1) % 30 == 0 or (idx + 1) == 186:
            print(
                f"  [{idx + 1:3d}/186] OursBaB={counts['ours_gpu_to_int128_bab']['UNSAT']}U/{counts['ours_gpu_to_int128_bab']['SAT']}S | "
                f"Out64GPU={counts['outward_fp64_gpu_bab']['UNSAT']}U/{counts['outward_fp64_gpu_bab']['SAT']}S | "
                f"Out64CPU={counts['outward_fp64_bab']['UNSAT']}U/{counts['outward_fp64_bab']['SAT']}S | "
                f"Root(Ours={counts['ours_int128_root']['UNSAT']}, LP={counts['triangle_lp_highs_root']['UNSAT']})"
            )

    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ms_dict = {
        k: {**v, "solved": v["UNSAT"] + v["SAT"], "avg_s": round(v["time_sum"] / 186.0, 5)}
        for k, v in counts.items()
    }
    summary = {
        "benchmark": "Exp V1: 186-Instance VNN-COMP ACAS Xu Benchmark",
        "device": device,
        "precision": {"w_bits": w_bits, "x_bits": x_bits, "B_work": B_work, "B_a": B_a, "B_lam": B_lam},
        "onnx_validation": onnx_val,
        "ground_truth_note": (
            "benchmarks/acasxu/acasxu_instances.csv supplies (onnx, vnnlib, timeout) tuples without ground-truth labels; "
            "soundness is audited via zero disagreements between Outward-FP64, HiGHS Triangle-LP, Exact-Int128, and exact integer "
            "counterexample checking (eval_exact_int), plus Z3 exact SMT cross-validation in Exp V4."
        ),
        "total_instances": 186,
        "total_fallbacks": total_fallbacks,
        "root_method_summary": {k: ms_dict[k] for k in root_keys},
        "bab_method_summary": {k: ms_dict[k] for k in bab_keys},
        "method_summary": ms_dict,
        "by_property": by_prop,
    }
    prev_lean = None
    if p_json.exists():
        try:
            prev_lean = json.loads(p_json.read_text(encoding="utf-8")).get("lean_acasxu_2full_proofs")
        except Exception:
            prev_lean = None
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {p_csv} and initial {p_json}.")

    if refresh_set is not None:
        assert prev_lean is not None, "Expected cached lean_acasxu_2full_proofs in exp_v1_summary.json"
        ok_lean, dt_lean, out_lean = ctu.run_lake_build_module("CertVerifier.Benchmarks.AcasXuCert")
        assert ok_lean, f"AcasXuCert verification failed:\n{out_lean}"
        print(f"Verified cached AcasXuCert (`{dt_lean:.2f}s` check); preserving cold compile_s={prev_lean.get('compile_s')}s.")
        lean_info = prev_lean
    else:
        lean_info = export_2_full_domain_acasxu_lean_certs(
            lean_candidates, models, B_work, B_a, B_lam, x_bits=x_bits, prev_lean=prev_lean
        )
    summary["lean_acasxu_2full_proofs"] = lean_info
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n--- Exp V1 Root-Only Summary ---")
    print(json.dumps(summary["root_method_summary"], indent=2))
    print("\n--- Exp V1 5.0s BaB+PGD Parity Summary ---")
    print(json.dumps(summary["bab_method_summary"], indent=2))
    print(f"Updated {p_json} with 2 full-domain Lean 4 6x50 proofs! Exp V1 COMPLETE.")


def main():
    parser = argparse.ArgumentParser(description="Exp V1: 186-Instance VNN-COMP ACAS Xu Benchmark")
    parser.add_argument(
        "--refresh-idx",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of 0-based instance indices to re-run incrementally, recomputing full 186-row CSV/JSON summaries.",
    )
    args = parser.parse_args()
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        _run_benchmark(refresh_idx=args.refresh_idx)
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
