"""
exp_v4_z3_smt_comparison.py — Exp V4: Z3 Exact SMT Comparison Across All 5 Families

Encodes exact ReLU piecewise-linear networks (z3.If(z >= 0, z, 0)) and exact
dyadic rational constraints (z3.Q(num, den)) in Z3 (`timeout=15000ms`) across
5 benchmark families (5 queries each = 25 queries total):
  1. Pendulum 2D coupled cells (Exp C1)
  2. Path-Tracking Dubins 2D coupled cells (Exp C2)
  3. CartPole 4D boundary coupled cells (Exp C3)
  4. Quadrotor 6D boundary coupled cells (Exp C4)
  5. ACAS Xu 6-layer 50x50 root-verified safety queries (Exp V1, w_bits=24, x_bits=20, eps_onnx_int)

Compares Z3 solve time & timeout rate against C __int128 verification time,
verifying 100% verdict consistency whenever Z3 solves.

Saves:
  - results/exp_v4_z3_comparison.csv
  - results/exp_v4_summary.json
"""
# See results/exp_v4_z3_comparison.csv for the query-level measurements.
import ast
import csv
import json
import math
import re
import time
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple

import numpy as np
import z3

import fast_verifier as fv
import control_train_utils as ctu

ROOT = Path(__file__).resolve().parent
BENCH_DIR = ctu.BENCH_LEAN_DIR


def _extract_brace_block(text: str, open_brace_idx: int) -> str:
    depth = 0
    for i in range(open_brace_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i]
    raise ValueError("Unbalanced braces while parsing Lean definition")


def parse_lean_dyadic_mlp(text: str, def_name: str = "modelV") -> fv.FastReLUMLP:
    m = re.search(rf"def\s+{def_name}\s*:\s*DyadicMLP\s*:=\s*\{{", text)
    assert m, f"Could not find {def_name} in Lean file"
    body = _extract_brace_block(text, m.end() - 1)
    wb = int(re.search(r"wBits\s*:=\s*(\d+)", body).group(1))
    layers_m = re.search(r"layers\s*:=\s*\[(.*)\]", body, re.S)
    layer_blocks = re.findall(r"\{\s*weights\s*:=\s*(\[\[.*?\]\]),\s*biases\s*:=\s*(\[.*?\])\s*\}", layers_m.group(1), re.S)
    W_int_list, b_int_list = [], []
    for w_s, b_s in layer_blocks:
        W_int_list.append(np.array(ast.literal_eval(w_s), dtype=np.int64))
        b_int_list.append(np.array(ast.literal_eval(b_s), dtype=np.int64))
    return fv.FastReLUMLP(W_int_list, b_int_list, w_bits=wb)


def parse_lean_coupled_cells(text: str, limit: int = 5) -> List[dict]:
    """Parse both `CoupledCellCert` and `VerifiedCoupledCellCert` (`base := { ... }`)."""
    pat = re.compile(
        r"def\s+(?:(?:vcell|cell|boundaryCell)_(\d+)|bSub_\d+_leaf_(\d+))\s*:\s*(?:Verified)?CoupledCellCert\s*:=\s*\{"
    )
    cells = []
    for m in pat.finditer(text):
        cid = int(m.group(1) if m.group(1) is not None else m.group(2))
        outer_body = _extract_brace_block(text, m.end() - 1)
        bm = re.search(r"\bbase\s*:=\s*\{", outer_body)
        if bm is not None:
            body = _extract_brace_block(outer_body, bm.end() - 1)
        else:
            body = outer_body

        def get_field(fname):
            fm = re.search(rf"\b{fname}\s*:=\s*(\[.*?\]|\d+)", body, re.S)
            assert fm is not None, f"Missing field {fname} in cell {cid}"
            return ast.literal_eval(fm.group(1))

        bw = int(re.search(r"certX\s*:=\s*\{\s*B_work\s*:=\s*(\d+)", body).group(1))
        ba = int(re.search(r"certX\s*:=\s*\{[^}]*?B_a\s*:=\s*(\d+)", body).group(1))
        bl = int(re.search(r"certX\s*:=\s*\{[^}]*?B_lam\s*:=\s*(\d+)", body).group(1))
        cells.append({
            "id": cid,
            "xLo": get_field("xLo"),
            "xHi": get_field("xHi"),
            "yLo": get_field("yLo"),
            "yHi": get_field("yHi"),
            "B_dyn": int(get_field("B_dyn")),
            "A_f": ast.literal_eval(re.search(r"\bA_f\s*:=\s*(\[\[.*?\]\])", body, re.S).group(1)),
            "b_f": get_field("b_f"),
            "e_f": get_field("e_f"),
            "B_work": bw,
            "B_a": ba,
            "B_lam": bl,
        })
        if len(cells) >= limit:
            break
    return cells


def z3_real_dyadic(val_int: int, bits: int):
    return z3.Q(int(val_int), 1 << bits)


def z3_eval_mlp(model: fv.FastReLUMLP, x_vars: List[z3.ArithRef]) -> List[z3.ArithRef]:
    wb = model.w_bits
    h = list(x_vars)
    for l_idx in range(model.num_layers):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        z_next = []
        for i in range(W.shape[0]):
            expr = z3_real_dyadic(int(b[i]), wb)
            terms = [z3_real_dyadic(int(W[i, j]), wb) * h[j] for j in range(W.shape[1]) if W[i, j] != 0]
            if terms:
                expr = z3.Sum([expr] + terms)
            if l_idx < model.num_layers - 1:
                expr = z3.If(expr >= 0, expr, z3.RealVal(0))
            z_next.append(expr)
        h = z_next
    return h


def solve_z3_coupled_cell(V_model: fv.FastReLUMLP, cell: dict, timeout_ms: int = 15000) -> Tuple[str, float, float]:
    t0 = time.perf_counter()
    s = z3.Solver()
    dim = len(cell["xLo"])
    Bw = cell["B_work"]
    Bd = cell["B_dyn"]

    xs = [z3.Real(f"x_{j}") for j in range(dim)]
    ys = [z3.Real(f"y_{j}") for j in range(dim)]
    for j in range(dim):
        s.add(xs[j] >= z3_real_dyadic(cell["xLo"][j], Bw))
        s.add(xs[j] <= z3_real_dyadic(cell["xHi"][j], Bw))
        aff = z3_real_dyadic(cell["b_f"][j], Bd)
        terms = [z3_real_dyadic(cell["A_f"][j][k], Bd) * xs[k] for k in range(dim) if cell["A_f"][j][k] != 0]
        if terms:
            aff = z3.Sum([aff] + terms)
        err = z3_real_dyadic(cell["e_f"][j], Bd)
        s.add(ys[j] >= aff - err)
        s.add(ys[j] <= aff + err)

    vx = z3_eval_mlp(V_model, xs)[0]
    vy = z3_eval_mlp(V_model, ys)[0]
    s.add(vy >= vx)

    rem_ms = max(1, timeout_ms - int((time.perf_counter() - t0) * 1000.0))
    s.set("timeout", rem_ms)
    t_chk = time.perf_counter()
    res = s.check()
    solve_only_s = time.perf_counter() - t_chk
    total_s = time.perf_counter() - t0
    if res == z3.unsat:
        return "unsat", total_s, solve_only_s
    elif res == z3.sat:
        return "sat", total_s, solve_only_s
    return "timeout", total_s, solve_only_s


def z3_eval_mlp_preact(
    model: fv.FastReLUMLP,
    x_vars: List[z3.ArithRef],
    l_b: List[List[int]],
    u_b: List[List[int]],
    B_work: int,
    prefix: str,
) -> Tuple[List[z3.ArithRef], List[z3.BoolRef]]:
    """Encode MLP in Z3 pruned/tightened by exact progressive-CROWN preactivation bounds."""
    wb = model.w_bits
    h = list(x_vars)
    constrs: List[z3.BoolRef] = []
    for l_idx in range(model.num_layers):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        z_next = []
        for i in range(W.shape[0]):
            expr = z3_real_dyadic(int(b[i]), wb)
            terms = [z3_real_dyadic(int(W[i, j]), wb) * h[j] for j in range(W.shape[1]) if W[i, j] != 0]
            if terms:
                expr = z3.Sum([expr] + terms)
            if l_idx < model.num_layers - 1:
                li = int(l_b[l_idx][i])
                ui = int(u_b[l_idx][i])
                if li >= 0:
                    z_next.append(expr)
                elif ui <= 0:
                    z_next.append(z3.RealVal(0))
                else:
                    rv = z3.Real(f"{prefix}_{l_idx}_{i}")
                    constrs.append(rv == z3.If(expr >= 0, expr, z3.RealVal(0)))
                    constrs.append(rv >= 0)
                    constrs.append(rv <= z3_real_dyadic(ui, B_work))
                    z_next.append(rv)
            else:
                z_next.append(expr)
        h = z_next
    return h, constrs


def solve_z3_ibp_coupled_cell(V_model: fv.FastReLUMLP, cell: dict, timeout_ms: int = 15000) -> Tuple[str, float, float]:
    t0 = time.perf_counter()
    Bw, Ba, Bl, Bd = cell["B_work"], cell["B_a"], cell["B_lam"], cell["B_dyn"]
    rx = fv.exact_int_verify_fast(V_model, cell["xLo"], cell["xHi"], Bw, [1], B_work=Bw, B_a=Ba, B_lam=Bl, return_preact=True)
    ry = fv.exact_int_verify_fast(V_model, cell["yLo"], cell["yHi"], Bw, [1], B_work=Bw, B_a=Ba, B_lam=Bl, return_preact=True)

    s = z3.Solver()
    dim = len(cell["xLo"])
    xs = [z3.Real(f"x_{j}") for j in range(dim)]
    ys = [z3.Real(f"y_{j}") for j in range(dim)]
    for j in range(dim):
        s.add(xs[j] >= z3_real_dyadic(cell["xLo"][j], Bw))
        s.add(xs[j] <= z3_real_dyadic(cell["xHi"][j], Bw))
        aff = z3_real_dyadic(cell["b_f"][j], Bd)
        terms = [z3_real_dyadic(cell["A_f"][j][k], Bd) * xs[k] for k in range(dim) if cell["A_f"][j][k] != 0]
        if terms:
            aff = z3.Sum([aff] + terms)
        err = z3_real_dyadic(cell["e_f"][j], Bd)
        s.add(ys[j] >= aff - err)
        s.add(ys[j] <= aff + err)

    vx_l, cx = z3_eval_mlp_preact(V_model, xs, rx["l_b_int"], rx["u_b_int"], Bw, "px")
    vy_l, cy = z3_eval_mlp_preact(V_model, ys, ry["l_b_int"], ry["u_b_int"], Bw, "py")
    s.add(cx)
    s.add(cy)
    s.add(vy_l[0] >= vx_l[0])

    rem_ms = max(1, timeout_ms - int((time.perf_counter() - t0) * 1000.0))
    s.set("timeout", rem_ms)
    t_chk = time.perf_counter()
    res = s.check()
    solve_only_s = time.perf_counter() - t_chk
    total_s = time.perf_counter() - t0
    if res == z3.unsat:
        return "unsat", total_s, solve_only_s
    elif res == z3.sat:
        return "sat", total_s, solve_only_s
    return "timeout", total_s, solve_only_s


def time_ours_coupled_cell(V_model: fv.FastReLUMLP, cell: dict) -> float:
    Bw, Ba, Bl, Bd = cell["B_work"], cell["B_a"], cell["B_lam"], cell["B_dyn"]
    xlo = np.array([cell["xLo"]], dtype=np.int64)
    xhi = np.array([cell["xHi"]], dtype=np.int64)
    ylo = np.array([cell["yLo"]], dtype=np.int64)
    yhi = np.array([cell["yHi"]], dtype=np.int64)
    t0 = time.perf_counter()
    cx = fv.exact_int_verify_batch_fast(V_model, xlo, xhi, Bw, [1], B_work=Bw, B_a=Ba, B_lam=Bl, compute_upper=False)[0]
    cy = fv.exact_int_verify_batch_fast(V_model, ylo, yhi, Bw, [1], B_work=Bw, B_a=Ba, B_lam=Bl, compute_upper=True)[0]
    _, max_diff = ctu._compose_coupled_int_diff(
        cell["A_f"], cell["b_f"], cell["e_f"], cx, cy, cell["xLo"], cell["xHi"], Bw, Bd
    )
    dt = time.perf_counter() - t0
    assert max_diff < 0, f"Cell {cell['id']} expected certified (<0), got {max_diff}"
    return dt


def _run_ours_acasxu_mode(m, clause_ex, xlo_i, xhi_i, x_bits, Bw, Ba, Bl, device_str: str) -> Tuple[float, float]:
    D_tot = 1 << (Ba + Bw)
    Dx = 1 << x_bits
    if device_str == "cuda":
        fv.torch.cuda.synchronize()
    t0 = time.perf_counter()
    c_only_s = 0.0
    proved_root = False
    for c_f, rhs_f in clause_ex:
        tc = [int(c_f[k]) for k in range(5)]
        rhs_sc = (-rhs_f) * D_tot
        rhs_fl = rhs_sc.numerator // rhs_sc.denominator
        _, _, _, alp, _, _ = fv.alpha_crown_torch(
            m,
            np.array([v / Dx for v in xlo_i]),
            np.array([v / Dx for v in xhi_i]),
            np.array(tc, dtype=np.float64),
            steps=16,
            dtype_str="float32",
            device=device_str,
        )
        t_c0 = time.perf_counter()
        res_o = fv.exact_int_verify_fast(
            m, xlo_i, xhi_i, x_bits, tc, alphas_float=alp, B_work=Bw, B_a=Ba, B_lam=Bl, return_preact=True
        )
        eps_onnx = fv.compute_onnx_perturbation_bound_exact(
            m, res_o["u_b_int"], res_o["x_lo_b"], res_o["x_hi_b"], Bw, Ba, tc
        )
        c_only_s += time.perf_counter() - t_c0
        if res_o["lb_int"] + rhs_fl - eps_onnx > 0:
            proved_root = True
            break
    if device_str == "cuda":
        fv.torch.cuda.synchronize()
    tot_s = time.perf_counter() - t0
    assert proved_root, f"Expected ONNX-sound root UNSAT proof on ACAS Xu ({device_str})"
    return tot_s, c_only_s


def solve_z3_acasxu(onnx_name: str, vnnlib_name: str, timeout_ms: int = 15000) -> dict:
    onnx_path = ROOT / "benchmarks" / "acasxu" / onnx_name
    vnn_path = ROOT / "benchmarks" / "acasxu" / vnnlib_name
    # Match Exp V1 precision: w_bits=24, x_bits=20, B_work=30, B_a=24, B_lam=16, exact Fraction VNNLIB & eps_onnx_int
    m = fv.FastReLUMLP.from_onnx(str(onnx_path), w_bits=24)
    x_lo_f, x_hi_f, clauses_ex = fv.parse_vnnlib_spec_exact(str(vnn_path), in_dim=5, out_dim=5)[0]
    clause_ex = clauses_ex[0]

    x_bits = 20
    Bw, Ba, Bl = 30, 24, 16
    Dx = 1 << x_bits
    xlo_i = [(v.numerator * Dx) // v.denominator for v in x_lo_f]
    xhi_i = [((v.numerator * Dx) + v.denominator - 1) // v.denominator for v in x_hi_f]

    ours_cpu_s, c_cpu_s = _run_ours_acasxu_mode(m, clause_ex, xlo_i, xhi_i, x_bits, Bw, Ba, Bl, "cpu")
    if fv.torch.cuda.is_available():
        ours_gpu_s, c_gpu_s = _run_ours_acasxu_mode(m, clause_ex, xlo_i, xhi_i, x_bits, Bw, Ba, Bl, "cuda")
    else:
        ours_gpu_s, c_gpu_s = ours_cpu_s, c_cpu_s

    # Symmetric Vanilla Z3 timing: record BOTH total_s (AST build + check) AND solve_only_s (check only)
    t0_z = time.perf_counter()
    s = z3.Solver()
    xs = [z3.Real(f"x_{j}") for j in range(5)]
    for j in range(5):
        s.add(xs[j] >= z3_real_dyadic(xlo_i[j], x_bits))
        s.add(xs[j] <= z3_real_dyadic(xhi_i[j], x_bits))
    ys = z3_eval_mlp(m, xs)
    for c_f, rhs_f in clause_ex:
        expr = z3.Sum([z3.RealVal(int(c_f[k])) * ys[k] for k in range(5) if c_f[k] != 0])
        s.add(expr <= z3.Q(rhs_f.numerator, rhs_f.denominator))
    rem_ms_z = max(1, timeout_ms - int((time.perf_counter() - t0_z) * 1000.0))
    s.set("timeout", rem_ms_z)
    t_chk_z = time.perf_counter()
    res = s.check()
    z3_solve_only_s = time.perf_counter() - t_chk_z
    z3_total_s = time.perf_counter() - t0_z
    z_st = "unsat" if res == z3.unsat else ("sat" if res == z3.sat else "timeout")
    assert z_st != "sat", f"Soundness mismatch on {onnx_name}!"

    # Hardened Z3 + CROWN-Preact baseline (symmetric: total_s AND solve_only_s)
    t0_ip = time.perf_counter()
    res_p = fv.exact_int_verify_fast(m, xlo_i, xhi_i, x_bits, [1] + [0] * 4, B_work=Bw, B_a=Ba, B_lam=Bl, return_preact=True)
    s_ip = z3.Solver()
    xs_ip = [z3.Real(f"xp_{j}") for j in range(5)]
    for j in range(5):
        s_ip.add(xs_ip[j] >= z3_real_dyadic(xlo_i[j], x_bits))
        s_ip.add(xs_ip[j] <= z3_real_dyadic(xhi_i[j], x_bits))
    ys_ip, c_ip = z3_eval_mlp_preact(m, xs_ip, res_p["l_b_int"], res_p["u_b_int"], Bw, "ap")
    s_ip.add(c_ip)
    for c_f, rhs_f in clause_ex:
        expr = z3.Sum([z3.RealVal(int(c_f[k])) * ys_ip[k] for k in range(5) if c_f[k] != 0])
        s_ip.add(expr <= z3.Q(rhs_f.numerator, rhs_f.denominator))
    rem_ms = max(1, timeout_ms - int((time.perf_counter() - t0_ip) * 1000.0))
    s_ip.set("timeout", rem_ms)
    t_chk_ip = time.perf_counter()
    res_z3_ip = s_ip.check()
    z3_ibp_solve_only_s = time.perf_counter() - t_chk_ip
    z3_ibp_total_s = time.perf_counter() - t0_ip
    z_ip_st = "unsat" if res_z3_ip == z3.unsat else ("sat" if res_z3_ip == z3.sat else "timeout")
    assert z_ip_st != "sat", f"Soundness mismatch (Z3+CROWN) on {onnx_name}!"
    return {
        "z_st": z_st,
        "z3_total_s": z3_total_s,
        "z3_solve_only_s": z3_solve_only_s,
        "z_ip_st": z_ip_st,
        "z3_ibp_total_s": z3_ibp_total_s,
        "z3_ibp_solve_only_s": z3_ibp_solve_only_s,
        "ours_cpu_s": ours_cpu_s,
        "ours_gpu_s": ours_gpu_s,
        "ours_c_verify_ms": c_gpu_s * 1000.0,
    }


def main():
    ctu.ensure_dirs()
    z3_ver = z3.get_version_string()
    print("=" * 78)
    print(f"EXP V4: Z3 {z3_ver} EXACT SMT SOLVER VS C __int128 VERIFIER (25 QUERIES)")
    print("=" * 78)

    # Explicit CUDA warmup so first ACAS Xu GPU query includes zero context-init overhead
    if fv.torch.cuda.is_available():
        _wm = fv.FastReLUMLP.from_floats([np.eye(2), np.ones((1, 2))], [np.zeros(2), np.zeros(1)], w_bits=12)
        _ = fv.alpha_crown_torch(_wm, np.zeros(2), np.ones(2), np.ones(1), steps=2, dtype_str="float32", device="cuda")
        fv.torch.cuda.synchronize()

    timeout_ms = 15000
    rows = []

    def load_family(mod_name: str):
        base = BENCH_DIR / f"{mod_name}.lean"
        shard_dir = BENCH_DIR / mod_name
        common = shard_dir / "Common.lean"
        if common.exists():
            txt_m = common.read_text(encoding="utf-8")
            cells: List[dict] = []
            for sp in sorted(shard_dir.glob("Shard*.lean")):
                cells.extend(parse_lean_coupled_cells(sp.read_text(encoding="utf-8"), limit=5 - len(cells)))
                if len(cells) >= 5:
                    break
        else:
            txt_m = base.read_text(encoding="utf-8")
            cells = parse_lean_coupled_cells(txt_m, limit=5)
        V_mod = parse_lean_dyadic_mlp(txt_m, "modelV")
        return V_mod, cells

    fam_list = [
        ("Pendulum_2D", "PendulumFullCert"),
        ("PathTracking_2D", "PathTrackingCert"),
        ("CartPole_4D", "CartPole4DCert"),
        ("Quadrotor_6D", "Quadrotor6DCert"),
    ]
    for fam_name, mod_name in fam_list:
        V_mod, cells = load_family(mod_name)
        assert len(cells) >= 5, f"Missing cells in {mod_name}: found {len(cells)}"
        for c in cells[:5]:
            dt_ours = time_ours_coupled_cell(V_mod, c)
            z_st, dt_z3, dt_z3_chk = solve_z3_coupled_cell(V_mod, c, timeout_ms=timeout_ms)
            zip_st, dt_zip, dt_zip_chk = solve_z3_ibp_coupled_cell(V_mod, c, timeout_ms=timeout_ms)
            assert z_st != "sat" and zip_st != "sat", f"Disagreement in {fam_name} cell {c['id']}!"
            speedup = dt_z3 / max(1e-6, dt_ours)
            speedup_ip = dt_zip / max(1e-6, dt_ours)
            rows.append({
                "family": fam_name,
                "query_id": f"{fam_name}_cell_{c['id']}",
                "z3_status": z_st,
                "z3_time_s": round(dt_z3, 5),
                "z3_solve_only_s": round(dt_z3_chk, 5),
                "z3_ibp_status": zip_st,
                "z3_ibp_time_s": round(dt_zip, 5),
                "z3_ibp_solve_only_s": round(dt_zip_chk, 5),
                "ours_status": "unsat",
                "ours_time_s": round(dt_ours, 6),
                "ours_cpu_s": round(dt_ours, 6),
                "ours_gpu_s": round(dt_ours, 6),
                "ours_c_verify_ms": round(dt_ours * 1000.0, 4),
                "speedup_vs_z3": round(speedup, 1),
                "speedup_vs_z3_ibp": round(speedup_ip, 1),
                "speedup_vs_z3_cpu": round(speedup, 1),
                "speedup_vs_z3_ibp_cpu": round(speedup_ip, 1),
            })
            print(
                f"  [{fam_name:15s} cell_{c['id']:<3d}] Z3={z_st:7s} ({dt_z3:6.3f}s) | "
                f"Z3+CROWN={zip_st:7s} ({dt_zip:6.3f}s) | ours={dt_ours*1000:6.3f}ms ({speedup_ip:6.1f}x vs preact)"
            )

    # Family 5: 5 ACAS Xu 6x50 queries from Exp V1 root-verified single-branch instances
    acas_cands = []
    with open(ctu.RESULTS_DIR / "exp_v1_acasxu_186.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["ours_root_status"] == "UNSAT":
                if r["vnnlib"] in ("prop_1.vnnlib", "prop_3.vnnlib", "prop_4.vnnlib", "prop_5.vnnlib", "prop_9.vnnlib"):
                    specs_chk = fv.parse_vnnlib_spec_exact(str(ROOT / "benchmarks" / "acasxu" / r["vnnlib"]), in_dim=5, out_dim=5)
                    if len(specs_chk) == 1 and len(specs_chk[0][2]) == 1:
                        acas_cands.append((r["onnx"], r["vnnlib"]))
                        if len(acas_cands) == 5:
                            break
    assert len(acas_cands) == 5, f"Need 5 root-UNSAT ACAS Xu queries for Exp V4, found {len(acas_cands)}"
    for idx, (ox, vn) in enumerate(acas_cands):
        ac_r = solve_z3_acasxu(ox, vn, timeout_ms=timeout_ms)
        z_st = ac_r["z_st"]
        dt_z3 = ac_r["z3_total_s"]
        zip_st = ac_r["z_ip_st"]
        dt_zip = ac_r["z3_ibp_total_s"]
        dt_ours_gpu = ac_r["ours_gpu_s"]
        dt_ours_cpu = ac_r["ours_cpu_s"]
        speedup = dt_z3 / max(1e-6, dt_ours_gpu)
        speedup_ip = dt_zip / max(1e-6, dt_ours_gpu)
        rows.append({
            "family": "ACASXu_6x50",
            "query_id": f"{ox}_{vn}",
            "z3_status": z_st,
            "z3_time_s": round(dt_z3, 5),
            "z3_solve_only_s": round(ac_r["z3_solve_only_s"], 5),
            "z3_ibp_status": zip_st,
            "z3_ibp_time_s": round(dt_zip, 5),
            "z3_ibp_solve_only_s": round(ac_r["z3_ibp_solve_only_s"], 5),
            "ours_status": "UNSAT",
            "ours_time_s": round(dt_ours_gpu, 6),
            "ours_cpu_s": round(dt_ours_cpu, 6),
            "ours_gpu_s": round(dt_ours_gpu, 6),
            "ours_c_verify_ms": round(ac_r["ours_c_verify_ms"], 4),
            "speedup_vs_z3": round(speedup, 1),
            "speedup_vs_z3_ibp": round(speedup_ip, 1),
            "speedup_vs_z3_cpu": round(dt_z3 / max(1e-6, dt_ours_cpu), 1),
            "speedup_vs_z3_ibp_cpu": round(dt_zip / max(1e-6, dt_ours_cpu), 1),
        })
        print(
            f"  [ACASXu_6x50     #{idx}] Z3={z_st:7s} ({dt_z3:6.3f}s) | "
            f"Z3+CROWN={zip_st:7s} ({dt_zip:6.3f}s) | ours_cpu={dt_ours_cpu*1000:6.2f}ms | ours_gpu={dt_ours_gpu*1000:6.2f}ms | c={ac_r['ours_c_verify_ms']:.2f}ms"
        )

    p_csv = ctu.RESULTS_DIR / "exp_v4_z3_comparison.csv"
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fam_summary = {}
    for fam in ("Pendulum_2D", "PathTracking_2D", "CartPole_4D", "Quadrotor_6D", "ACASXu_6x50"):
        sub = [r for r in rows if r["family"] == fam]
        n_to = sum(1 for r in sub if r["z3_status"] == "timeout")
        n_ok = sum(1 for r in sub if r["z3_status"] == "unsat")
        n_ip_to = sum(1 for r in sub if r["z3_ibp_status"] == "timeout")
        n_ip_ok = sum(1 for r in sub if r["z3_ibp_status"] == "unsat")
        avg_z3 = sum(r["z3_time_s"] for r in sub) / len(sub)
        avg_z3_chk = sum(r["z3_solve_only_s"] for r in sub) / len(sub)
        avg_zip = sum(r["z3_ibp_time_s"] for r in sub) / len(sub)
        avg_zip_chk = sum(r["z3_ibp_solve_only_s"] for r in sub) / len(sub)
        avg_o_gpu = sum(r["ours_gpu_s"] for r in sub) / len(sub)
        avg_o_cpu = sum(r["ours_cpu_s"] for r in sub) / len(sub)
        avg_c_ms = sum(r["ours_c_verify_ms"] for r in sub) / len(sub)
        fam_summary[fam] = {
            "n": len(sub),
            "z3_unsat": n_ok,
            "z3_timeout": n_to,
            "z3_avg_s": round(avg_z3, 4),
            "z3_solve_only_avg_s": round(avg_z3_chk, 4),
            "z3_ibp_unsat": n_ip_ok,
            "z3_ibp_timeout": n_ip_to,
            "z3_ibp_avg_s": round(avg_zip, 4),
            "z3_ibp_solve_only_avg_s": round(avg_zip_chk, 4),
            "ours_avg_ms": round(avg_o_gpu * 1000.0, 3),
            "ours_cpu_avg_ms": round(avg_o_cpu * 1000.0, 3),
            "ours_gpu_avg_ms": round(avg_o_gpu * 1000.0, 3),
            "ours_c_verify_avg_ms": round(avg_c_ms, 3),
            "avg_speedup_lower_bound": round(avg_z3 / max(1e-6, avg_o_gpu), 1),
            "avg_speedup_vs_z3_ibp": round(avg_zip / max(1e-6, avg_o_gpu), 1),
            "avg_speedup_cpu_vs_z3_ibp": round(avg_zip / max(1e-6, avg_o_cpu), 1),
        }

    p_json = ctu.RESULTS_DIR / "exp_v4_summary.json"
    summary_obj = {
        "z3_version": z3_ver,
        "total_queries": len(rows),
        "timeout_ms": timeout_ms,
        "timing_methodology": (
            "Both Vanilla Z3 and Z3+CROWN-Preact record symmetric end-to-end total_s (AST build + CROWN preact + s.check()) "
            "and solve_only_s (s.check() only). ACASXu reports both CPU-vs-CPU parity (ours_cpu_s), GPU+C (ours_gpu_s), "
            "and pure C __int128 kernel time (ours_c_verify_ms)."
        ),
        "solver_scope_and_eps_note": (
            "Z3 is complete on ReLU MLPs for the exact quantized DyadicMLP specification without eps_onnx. "
            "Ours verifies a stricter ONNX-sound margin (lb_int + rhs_floor - eps_onnx > 0) on ACAS Xu using fixed-budget "
            "sound/incomplete CROWN + C __int128."
        ),
        "acasxu_query_scope": "single-branch root-UNSAT queries at w_bits=24, x_bits=20 with exact Fraction specs and eps_onnx_int (disjunctive multi-box properties handled by branch enumeration in Exp V1)",
        "families": fam_summary,
    }
    p_json.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    print("\n--- Exp V4 Summary ---")
    print(json.dumps(summary_obj, indent=2))
    print(f"Saved {p_csv} and {p_json} cleanly! Exp V4 COMPLETE.")


if __name__ == "__main__":
    main()
