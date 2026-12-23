"""
exp_v1_supplemental_audit.py — Supplemental ACAS Xu Audit:
  1. Missing CPU->int128 parity arm (`ours_cpu_to_int128_bab`) under identical 5.0s / 4096-box cap
     matching `outward_fp64_bab`'s Stage-1 CPU FP64 alpha-CROWN + PGD search.
  2. Fine-grained per-stage wall-clock profiling (Stage-1 alpha-CROWN, PGD, Stage-2 C __int128, Python/BaB orchestration).
  3. Exact-rational ONNX SAT witness validation via `eval_onnx_exact_rational` (fractions.Fraction, zero float rounding).
  4. Box-count tightness comparison vs. `outward_fp64_bab` (from results/exp_v1_acasxu_186.csv).

Saves: results/exp_v1_supplemental_audit.json
"""
# The CPU integer records are in results/exp_v1_supplemental_audit.json.
import csv
from fractions import Fraction
import heapq
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import fast_verifier as fv
import exp_v1_acasxu_benchmark as ev1

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
ACAS_DIR = ROOT / "benchmarks" / "acasxu"


def _verify_sat_witness_exact_rational(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    x_bits: int,
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    xi: List[int],
) -> bool:
    D_x = 1 << x_bits
    x_fracs = [Fraction(v, D_x) for v in xi]
    for j in range(model.in_dim):
        if x_fracs[j] < lo_f[j] or x_fracs[j] > hi_f[j]:
            return False
    y_q = model.eval_onnx_exact_rational(x_fracs)
    for c_f, rhs_f in clause_ex:
        dot_q = sum(c_f[k] * y_q[k] for k in range(model.out_dim) if c_f[k] != 0)
        if dot_q > rhs_f:
            return False
    return True


def solve_bab_cpu_int128_profiled(
    model: fv.FastReLUMLP,
    lo_f: List[Fraction],
    hi_f: List[Fraction],
    clause_ex: List[Tuple[List[Fraction], Fraction]],
    x_bits: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    timeout_s: float = 5.0,
    max_boxes: int = 4096,
):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)
    st = {"alpha_s": 0.0, "pgd_s": 0.0, "c_s": 0.0, "sat_rat_ok": False}

    x_lo_outer_i, x_hi_outer_i, x_lo_inner_i, x_hi_inner_i = ev1._box_grids_from_exact(lo_f, hi_f, x_bits)
    xl_out_f = np.array([v / D_x for v in x_lo_outer_i], dtype=np.float64)
    xh_out_f = np.array([v / D_x for v in x_hi_outer_i], dtype=np.float64)

    alphas_root = []
    A_roots = []
    for c_f, _ in clause_ex:
        if time.perf_counter() >= deadline:
            return "timeout", 0, False, st
        tc_f = np.array([int(c_f[k]) for k in range(model.out_dim)], dtype=np.float64)
        ta = time.perf_counter()
        _, A_lo_r, _, alp_r, _, _ = fv.alpha_crown_torch(
            model, xl_out_f, xh_out_f, tc_f, steps=16, dtype_str="float64", device="cpu"
        )
        st["alpha_s"] += time.perf_counter() - ta
        alphas_root.append(alp_r)
        A_roots.append(A_lo_r)

    # Precompute eps_onnx and evaluate root C __int128
    shift = B_work - x_bits
    x_lo_b = [v << shift for v in x_lo_outer_i]
    x_hi_b = [v << shift for v in x_hi_outer_i]
    ineqs = []
    used_fb = False
    boxes_evaled = 0
    best_root_score = -1e18
    best_A_lo = None

    for k_idx, (c_f, rhs_f) in enumerate(clause_ex):
        if time.perf_counter() >= deadline:
            return "timeout", boxes_evaled, used_fb, st
        t_c = [int(v) for v in c_f]
        rhs_sc = (-rhs_f) * D_tot
        rhs_fl = rhs_sc.numerator // rhs_sc.denominator
        tc0 = time.perf_counter()
        r = fv.exact_int_verify_fast(
            model, x_lo_outer_i, x_hi_outer_i, x_bits, t_c,
            alphas_float=alphas_root[k_idx], B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
        )
        st["c_s"] += time.perf_counter() - tc0
        used_fb = used_fb or r["used_fallback"]
        boxes_evaled += 1
        eps_int = fv.compute_onnx_perturbation_bound_exact(
            model, r["u_b_int"], x_lo_b, x_hi_b, B_work, B_a, t_c
        )
        eff_rhs_floor = rhs_fl - eps_int
        ineqs.append({"t_c_i": t_c, "eff_rhs_floor": eff_rhs_floor})
        marg = r["lb_int"] + eff_rhs_floor
        if marg > 0:
            return "UNSAT", boxes_evaled, used_fb, st
        mf = marg / float(D_tot)
        if mf > best_root_score:
            best_root_score = mf
            best_A_lo = A_roots[k_idx]

    if time.perf_counter() >= deadline:
        return "timeout", boxes_evaled, used_fb, st

    tp0 = time.perf_counter()
    xi_sat = ev1.pgd_falsify_clause(
        model, lo_f, hi_f, x_lo_inner_i, x_hi_inner_i, x_bits, clause_ex,
        device="cpu", deadline=deadline,
    )
    st["pgd_s"] += time.perf_counter() - tp0
    if xi_sat is not None:
        st["sat_rat_ok"] = _verify_sat_witness_exact_rational(model, lo_f, hi_f, x_bits, clause_ex, xi_sat)
        assert st["sat_rat_ok"], "SAT witness failed exact rational ONNX check!"
        return "SAT", boxes_evaled, used_fb, st

    pq = [(best_root_score, 0, x_lo_outer_i, x_hi_outer_i, best_A_lo)]
    nid = 1
    while pq and boxes_evaled < max_boxes and time.perf_counter() < deadline:
        children_lo = []
        children_hi = []
        pop_cnt = min(len(pq), 64)
        for _ in range(pop_cnt):
            _, _, blo, bhi, pA = heapq.heappop(pq)
            widths = [bhi[j] - blo[j] for j in range(model.in_dim)]
            best_dim, best_sc = -1, -1.0
            for j in range(model.in_dim):
                if widths[j] < 2:
                    continue
                sens_j = float(abs(pA[j])) if pA is not None else 1.0
                sc_j = (sens_j + 1e-3) * float(widths[j])
                if sc_j > best_sc:
                    best_sc = sc_j
                    best_dim = j
            if best_dim < 0:
                tp1 = time.perf_counter()
                xi_leaf = ev1.pgd_falsify_clause(
                    model, lo_f, hi_f,
                    [max(blo[j], x_lo_inner_i[j]) for j in range(model.in_dim)],
                    [min(bhi[j], x_hi_inner_i[j]) for j in range(model.in_dim)],
                    x_bits, clause_ex, device="cpu", n_starts=16, steps=10, deadline=deadline,
                )
                st["pgd_s"] += time.perf_counter() - tp1
                if xi_leaf is not None:
                    st["sat_rat_ok"] = _verify_sat_witness_exact_rational(model, lo_f, hi_f, x_bits, clause_ex, xi_leaf)
                    assert st["sat_rat_ok"], "SAT leaf witness failed exact rational ONNX check!"
                    return "SAT", boxes_evaled, used_fb, st
                return "timeout", boxes_evaled, used_fb, st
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
        box_cert = [False] * len(children_lo)
        box_marg = [-1e18] * len(children_lo)
        box_A = [None] * len(children_lo)

        for k_idx, ineq in enumerate(ineqs):
            if time.perf_counter() >= deadline:
                return "timeout", boxes_evaled, used_fb, st
            rem_idx = [i for i, ok in enumerate(box_cert) if not ok]
            if not rem_idx:
                break
            for cs in range(0, len(rem_idx), 16):
                if time.perf_counter() >= deadline:
                    return "timeout", boxes_evaled, used_fb, st
                sub_rem = rem_idx[cs : cs + 16]
                alp_b = [alphas_root[k_idx]] * len(sub_rem)
                tcb = time.perf_counter()
                b_res = fv.exact_int_verify_batch_fast(
                    model, c_lo_np[sub_rem], c_hi_np[sub_rem], x_bits, ineq["t_c_i"],
                    alphas_batch=alp_b, B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=False,
                )
                st["c_s"] += time.perf_counter() - tcb
                for lk, oi in enumerate(sub_rem):
                    r = b_res[lk]
                    used_fb = used_fb or r["used_fallback"]
                    marg = r["lb_int"] + ineq["eff_rhs_floor"]
                    if marg > 0:
                        box_cert[oi] = True
                    else:
                        mf = marg / float(D_tot)
                        if mf > box_marg[oi]:
                            box_marg[oi] = mf
                            box_A[oi] = r["A_lo_int"]

        for i in range(len(children_lo)):
            if not box_cert[i]:
                heapq.heappush(pq, (box_marg[i], nid, children_lo[i], children_hi[i], box_A[i]))
                nid += 1

        if pq and pq[0][0] > -0.25 and time.perf_counter() < deadline:
            _, _, w_lo, w_hi, _ = pq[0]
            in_lo = [max(w_lo[j], x_lo_inner_i[j]) for j in range(model.in_dim)]
            in_hi = [min(w_hi[j], x_hi_inner_i[j]) for j in range(model.in_dim)]
            if all(in_lo[j] <= in_hi[j] for j in range(model.in_dim)):
                tp2 = time.perf_counter()
                xi_p = ev1.pgd_falsify_clause(
                    model, lo_f, hi_f, in_lo, in_hi, x_bits, clause_ex,
                    device="cpu", n_starts=32, steps=15, seed=nid, deadline=deadline,
                )
                st["pgd_s"] += time.perf_counter() - tp2
                if xi_p is not None:
                    st["sat_rat_ok"] = _verify_sat_witness_exact_rational(model, lo_f, hi_f, x_bits, clause_ex, xi_p)
                    assert st["sat_rat_ok"], "SAT subbox witness failed exact rational ONNX check!"
                    return "SAT", boxes_evaled, used_fb, st

    if not pq:
        return "UNSAT", boxes_evaled, used_fb, st
    return "timeout", boxes_evaled, used_fb, st


def main():
    print("=" * 78)
    print("EXP V1 SUPPLEMENTAL AUDIT: CPU->int128 BaB + Stage Profiling + Exact Rational SAT")
    print("=" * 78)
    w_bits, x_bits, B_work, B_a, B_lam = 24, 20, 30, 24, 16
    models = {}
    for p in sorted(ACAS_DIR.glob("*.onnx")):
        models[p.name] = fv.FastReLUMLP.from_onnx(str(p), w_bits=w_bits)

    with open(ACAS_DIR / "acasxu_instances.csv", "r", encoding="utf-8") as f:
        inst_rows = [(r[0].strip(), r[1].strip(), float(r[2])) for r in csv.reader(f) if r]
    assert len(inst_rows) == 186
    orig_csv = list(csv.DictReader((RES_DIR / "exp_v1_acasxu_186.csv").open(encoding="utf-8")))
    assert len(orig_csv) == 186

    vnn_cache: Dict[str, list] = {}
    counts = {"UNSAT": 0, "SAT": 0, "other": 0}
    sat_rat_verified = 0
    fallbacks = 0
    tot_time = 0.0
    tot_alpha = 0.0
    tot_pgd = 0.0
    tot_c = 0.0
    per_inst = []
    disagreements = []

    for idx, (onnx_name, vnn_name, _) in enumerate(inst_rows):
        m = models[onnx_name]
        if vnn_name not in vnn_cache:
            vnn_cache[vnn_name] = fv.parse_vnnlib_spec_exact(str(ACAS_DIR / vnn_name), in_dim=5, out_dim=5)
        specs_ex = vnn_cache[vnn_name]

        t0 = time.perf_counter()
        st_tot = "UNSAT"
        bx_tot = 0
        fb_tot = False
        a_s = p_s = c_s = 0.0
        rat_ok = False
        for lo_f, hi_f, clauses_ex in specs_ex:
            for clause_ex in clauses_ex:
                rem_t = 5.0 - (time.perf_counter() - t0)
                if rem_t <= 0.0:
                    st_tot = "timeout"
                    break
                st_c, n_bx, fb_c, ps = solve_bab_cpu_int128_profiled(
                    m, lo_f, hi_f, clause_ex, x_bits, B_work, B_a, B_lam,
                    timeout_s=rem_t, max_boxes=4096,
                )
                bx_tot += n_bx
                fb_tot = fb_tot or fb_c
                a_s += ps["alpha_s"]
                p_s += ps["pgd_s"]
                c_s += ps["c_s"]
                if st_c == "SAT":
                    st_tot = "SAT"
                    rat_ok = rat_ok or ps["sat_rat_ok"]
                    break
                if st_c != "UNSAT":
                    st_tot = "timeout"
                    break
            if st_tot != "UNSAT":
                break
        dt = time.perf_counter() - t0
        o_s = max(0.0, dt - a_s - p_s - c_s)

        if st_tot == "UNSAT":
            counts["UNSAT"] += 1
        elif st_tot == "SAT":
            counts["SAT"] += 1
            if rat_ok:
                sat_rat_verified += 1
        else:
            counts["other"] += 1
        if fb_tot:
            fallbacks += 1

        tot_time += dt
        tot_alpha += a_s
        tot_pgd += p_s
        tot_c += c_s

        er = orig_csv[idx]
        for col in ("outward64_bab_status", "outward64_gpu_bab_status", "ours_status"):
            v_other = er[col]
            if (st_tot == "UNSAT" and v_other == "SAT") or (st_tot == "SAT" and v_other == "UNSAT"):
                disagreements.append({"idx": idx, "cpu_int128": st_tot, col: v_other})

        per_inst.append({
            "idx": idx,
            "onnx": onnx_name,
            "vnnlib": vnn_name,
            "cpu_int128_status": st_tot,
            "cpu_int128_s": round(dt, 5),
            "cpu_int128_boxes": bx_tot,
            "outward64_bab_status": er["outward64_bab_status"],
            "outward64_boxes": int(er["outward64_boxes"]),
            "alpha_s": round(a_s, 5),
            "pgd_s": round(p_s, 5),
            "c_int128_s": round(c_s, 5),
            "orch_other_s": round(o_s, 5),
            "sat_rational_verified": rat_ok,
        })
        if (idx + 1) % 31 == 0 or idx == 185:
            print(f"  [{idx+1:3d}/186] U={counts['UNSAT']} S={counts['SAT']} TO={counts['other']} avg={tot_time/(idx+1):.3f}s")

    assert len(disagreements) == 0, f"Verdict disagreement found: {disagreements}"
    assert sat_rat_verified == counts["SAT"], f"SAT rational mismatch: {sat_rat_verified} != {counts['SAT']}"

    # Compute box-count tightness on mutually solved UNSAT (CPU FP64 alpha parity)
    mutual_unsat = [r for r in per_inst if r["cpu_int128_status"] == "UNSAT" and r["outward64_bab_status"] == "UNSAT"]
    branched_mutual = [r for r in mutual_unsat if r["cpu_int128_boxes"] > 1 or r["outward64_boxes"] > 1]
    box_ratios = [r["cpu_int128_boxes"] / max(1, r["outward64_boxes"]) for r in mutual_unsat]
    branched_ratios = [r["cpu_int128_boxes"] / max(1, r["outward64_boxes"]) for r in branched_mutual]

    tot_orch = max(0.0, tot_time - tot_alpha - tot_pgd - tot_c)
    summary = {
        "benchmark": "Exp V1 Supplemental: CPU->int128 BaB + Per-Stage Profiling + Exact Rational SAT",
        "total_instances": 186,
        "ours_cpu_to_int128_bab": {
            "UNSAT": counts["UNSAT"],
            "SAT": counts["SAT"],
            "other": counts["other"],
            "solved": counts["UNSAT"] + counts["SAT"],
            "avg_s": round(tot_time / 186.0, 5),
            "time_sum_s": round(tot_time, 4),
            "fallbacks": fallbacks,
            "exact_rational_sat_verified": sat_rat_verified,
        },
        "stage_profiling_mean_s": {
            "stage1_alpha_crown_cpu_f64_s": round(tot_alpha / 186.0, 5),
            "stage1_pgd_attack_cpu_s": round(tot_pgd / 186.0, 5),
            "stage2_c_int128_kernel_s": round(tot_c / 186.0, 5),
            "python_bab_orchestration_s": round(tot_orch / 186.0, 5),
            "stage2_share_pct": round(100.0 * tot_c / max(1e-9, tot_time), 2),
        },
        "box_tightness_vs_outward64_cpu": {
            "mutual_unsat_count": len(mutual_unsat),
            "branched_mutual_unsat_count": len(branched_mutual),
            "mean_box_ratio_all_mutual": round(float(np.mean(box_ratios)), 4) if box_ratios else None,
            "mean_box_ratio_branched": round(float(np.mean(branched_ratios)), 4) if branched_ratios else None,
            "median_box_ratio_branched": round(float(np.median(branched_ratios)), 4) if branched_ratios else None,
            "max_box_ratio_branched": round(float(np.max(branched_ratios)), 4) if branched_ratios else None,
        },
        "disagreements": disagreements,
        "per_instance": per_inst,
    }
    out_p = RES_DIR / "exp_v1_supplemental_audit.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved supplemental audit -> {out_p}")
    print("Stage profile (mean s/inst):", summary["stage_profiling_mean_s"])
    print("Tightness vs outward64:", summary["box_tightness_vs_outward64_cpu"])


if __name__ == "__main__":
    main()
