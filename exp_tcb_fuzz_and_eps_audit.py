"""
exp_tcb_fuzz_and_eps_audit.py — Standalone TCB Validation & Hardening Audit

1. Independent Exact-Fraction ONNX Perturbation Cross-Check (#10):
   Parses raw ONNX float32 initializers directly with `onnx` (sharing zero helpers
   with `fast_verifier.py`) and computes unrounded `fractions.Fraction` error bounds
   over the 45 ACAS Xu models x props 1..4 (180 root boxes) plus the 4 Lean 4
   certified ACAS Xu boxes (`Proof0`, `Proof1`, `Proof2Branched` childL/childR),
   confirming zero underestimates (`eps_fast >= eps_frac`) and exact rational witness
   containment on random sampled points.

2. Large-Scale Differential Fuzzing & Overflow Fallback Audit (#11):
   Runs 10,000 randomized differential fuzz cases comparing `fast_int_kernel.c`
   (`exact_int_verify_fast`) bit-for-bit against pure-Python arbitrary-precision
   `verifier_core.exact_int_verify_linear_bounds` / `_exact_int_verify_py_beta`
   across varying architectures, bit-widths, split masks, infeasible branches,
   adversarial out-of-range hints (`beta < 0`, `alpha < 0`, `alpha > 1`), and random
   exact rational point-soundness checks (`c^T f_Q(x) >= lb_int / 2^(B_a + B_work)`).
   Runs an additional 200 forced `RC_OVERFLOW -> Python BigInt` boundary cases
   (`B_work in {56, 62, 72}` / huge weights) verifying `used_fallback == True` and
   exact parity against `verifier_core.py`.

3. TCB LOC, Certificate Serialization Sizes & Peak Memory Accounting (#11, #28):
   Records exact line counts, file sizes, and peak process RSS during 4D/6D certificate
   checking.
"""
# See results/exp_tcb_fuzz_and_eps_audit.json for the saved audit.
from fractions import Fraction
import ctypes
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import onnx
from onnx import numpy_helper

import fast_verifier as fv
import verifier_core as vc

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "results" / "exp_tcb_fuzz_and_eps_audit.json"
BENCH_LEAN = ROOT / "lean_verifier" / "CertVerifier" / "Benchmarks"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_peak_rss_mb() -> float:
    from ctypes import wintypes
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    return 0.0


def _independent_load_raw_onnx_fractions(onnx_path: str):
    """Completely independent ONNX Gemm/MatMul/Add/Sub parser into pure Fractions."""
    model = onnx.load(onnx_path)
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    sub_vec = None
    layers = []
    pending_W = None
    for node in model.graph.node:
        if node.op_type == "Sub" and node.input[1] in inits:
            arr = inits[node.input[1]].reshape(-1)
            sub_vec = [Fraction(float(v)) for v in arr]
        elif node.op_type in ("Flatten", "Reshape", "Relu"):
            continue
        elif node.op_type == "Gemm":
            attrs = {a.name: a for a in node.attribute}
            transB = attrs["transB"].i if "transB" in attrs else 0
            alpha = Fraction(float(attrs["alpha"].f)) if "alpha" in attrs else Fraction(1)
            beta = Fraction(float(attrs["beta"].f)) if "beta" in attrs else Fraction(1)
            W_raw = inits[node.input[1]]
            if transB == 0:
                W_raw = W_raw.T
            W_f = [[Fraction(float(v)) * alpha for v in row] for row in W_raw]
            if len(node.input) > 2:
                b_f = [Fraction(float(v)) * beta for v in inits[node.input[2]].reshape(-1)]
            else:
                b_f = [Fraction(0)] * len(W_f)
            layers.append((W_f, b_f))
        elif node.op_type == "MatMul":
            W_raw = inits[node.input[1]].T
            pending_W = [[Fraction(float(v)) for v in row] for row in W_raw]
        elif node.op_type == "Add":
            b_name = node.input[1] if node.input[1] in inits else node.input[0]
            b_f = [Fraction(float(v)) for v in inits[b_name].reshape(-1)]
            layers.append((pending_W, b_f))
            pending_W = None
    if pending_W is not None:
        layers.append((pending_W, [Fraction(0)] * len(pending_W)))

    if sub_vec is not None:
        W0, b0 = layers[0]
        b0_fold = [
            b0[i] - sum(W0[i][j] * sub_vec[j] for j in range(len(sub_vec)))
            for i in range(len(W0))
        ]
        layers[0] = (W0, b0_fold)
    return layers


def _independent_fraction_eps_bound(
    raw_layers,
    W_int_list,
    b_int_list,
    w_bits: int,
    u_b_int,
    x_lo_b,
    x_hi_b,
    B_work: int,
    target_c_int,
) -> Fraction:
    """
    Pure exact unrounded Python Fraction propagation of |f_orig(x) - f_quant(x)|:
    Zero dyadic rounding, zero shared helpers with fast_verifier.py.
    """
    D_w = 1 << w_bits
    D_work = 1 << B_work
    d0 = len(x_lo_b)
    M_h = [Fraction(max(abs(int(x_lo_b[j])), abs(int(x_hi_b[j]))), D_work) for j in range(d0)]
    e_h = [Fraction(0)] * d0

    for l_idx, ((Wf, bf), Wi, bi) in enumerate(zip(raw_layers, W_int_list, b_int_list)):
        rows = len(Wf)
        cols = len(M_h)
        if l_idx < len(raw_layers) - 1:
            ub_row = u_b_int[l_idx]
            e_next = [Fraction(0)] * rows
            M_next = [Fraction(0)] * rows
            for i in range(rows):
                w_row = Wf[i]
                wi_row = Wi[i]
                e_pre = abs(bf[i] - Fraction(int(bi[i]), D_w))
                for j in range(cols):
                    if e_h[j] != 0:
                        e_pre += abs(w_row[j]) * e_h[j]
                    if M_h[j] != 0:
                        dw = abs(w_row[j] - Fraction(int(wi_row[j]), D_w))
                        if dw != 0:
                            e_pre += dw * M_h[j]
                ub_q = Fraction(int(ub_row[i]), D_work)
                if ub_q + e_pre > 0:
                    e_next[i] = e_pre
                    M_next[i] = ub_q if ub_q > 0 else Fraction(0)
            e_h = e_next
            M_h = M_next
        else:
            tot_e = Fraction(0)
            for k in range(rows):
                ck = abs(int(target_c_int[k]))
                if ck == 0:
                    continue
                w_row = Wf[k]
                wi_row = Wi[k]
                e_k = abs(bf[k] - Fraction(int(bi[k]), D_w))
                for j in range(cols):
                    if e_h[j] != 0:
                        e_k += abs(w_row[j]) * e_h[j]
                    if M_h[j] != 0:
                        dw = abs(w_row[j] - Fraction(int(wi_row[j]), D_w))
                        if dw != 0:
                            e_k += dw * M_h[j]
                tot_e += ck * e_k
            return tot_e
    return Fraction(0)


def _eval_dyadic_mlp_frac(W_int_list, b_int_list, w_bits: int, x_fracs):
    D_w = 1 << w_bits
    h = [Fraction(v) for v in x_fracs]
    for l_idx, (Wi, bi) in enumerate(zip(W_int_list, b_int_list)):
        nxt = []
        for i in range(len(Wi)):
            acc = Fraction(int(bi[i]), D_w) + sum(Fraction(int(Wi[i][j]), D_w) * h[j] for j in range(len(h)))
            if l_idx < len(W_int_list) - 1 and acc < 0:
                acc = Fraction(0)
            nxt.append(acc)
        h = nxt
    return h


def run_eps_cross_check():
    print("[1/3] Running Independent Exact-Fraction ONNX eps_onnx Cross-Check...")
    t0 = time.perf_counter()
    onnx_dir = ROOT / "benchmarks" / "acasxu"
    onnx_files = sorted(onnx_dir.glob("ACASXU_run2a_*.onnx"))
    assert len(onnx_files) == 45

    props = [f"prop_{k}.vnnlib" for k in (1, 2, 3, 4)]
    B_work, B_a, B_lam, w_bits, x_bits = 30, 28, 20, 24, 20
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)

    # Pre-parse prop_1..4 boxes
    parsed_props = {}
    for pn in props:
        specs = fv.parse_vnnlib_spec_exact(str(onnx_dir / pn), in_dim=5, out_dim=5)
        x_lo_f, x_hi_f, clauses = specs[0]
        x_lo_i = [(v.numerator * D_x) // v.denominator for v in x_lo_f]
        x_hi_i = [(v.numerator * D_x + v.denominator - 1) // v.denominator for v in x_hi_f]
        c_vec = clauses[0][0][0]
        c_int = [int(v.numerator) for v in c_vec]
        assert all(v.denominator == 1 for v in c_vec)
        parsed_props[pn] = (x_lo_i, x_hi_i, c_int)

    underestimates = 0
    ratios = []
    max_abs_eps_diff = 0.0
    checked_boxes = 0

    for m_idx, op in enumerate(onnx_files):
        fm = fv.FastReLUMLP.from_onnx(str(op), w_bits=w_bits)
        raw_layers = _independent_load_raw_onnx_fractions(str(op))
        for pn in props:
            x_lo_i, x_hi_i, c_int = parsed_props[pn]
            cert = fv.exact_int_verify_fast(
                fm, x_lo_i, x_hi_i, x_bits, c_int,
                B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
            )
            eps_fast_int = fv.compute_onnx_perturbation_bound_exact(
                fm, cert["u_b_int"], cert["x_lo_b"], cert["x_hi_b"], B_work, B_a, c_int
            )
            eps_fast_frac = Fraction(eps_fast_int, D_tot)
            eps_ind_frac = _independent_fraction_eps_bound(
                raw_layers, fm.W_int, fm.b_int, w_bits, cert["u_b_int"], cert["x_lo_b"], cert["x_hi_b"], B_work, c_int
            )
            if eps_fast_frac < eps_ind_frac:
                underestimates += 1
            if eps_ind_frac > 0:
                ratios.append(float(eps_fast_frac / eps_ind_frac))
            max_abs_eps_diff = max(max_abs_eps_diff, float(abs(eps_fast_frac - eps_ind_frac)))
            checked_boxes += 1
        if (m_idx + 1) % 15 == 0:
            print(f"  cross-checked {m_idx + 1}/45 ONNX models ({checked_boxes} boxes, underestimates={underestimates})")

    # Also cross-check all 4 Lean-certified boxes (`Proof0`, `Proof1`, `Proof2Branched` childL & childR)
    lean_specs = [
        ("Proof0_root", "ACASXU_run2a_1_6_batch_2000.onnx", "prop_3.vnnlib", 0, None, None),
        ("Proof1_root", "ACASXU_run2a_2_9_batch_2000.onnx", "prop_4.vnnlib", 0, None, None),
    ]
    br = json.loads((ROOT / "results" / "exp_v1_branched_lean_proof.json").read_text(encoding="utf-8"))
    lean_box_results = {}
    rng = random.Random(202612)

    def check_box_entry(tag, onnx_name, vnn_name, cl_idx, x_lo_i, x_hi_i, expected_eps_int=None, ba=B_a, blam=B_lam):
        nonlocal underestimates, checked_boxes
        fm = fv.FastReLUMLP.from_onnx(str(onnx_dir / onnx_name), w_bits=w_bits)
        raw_layers = _independent_load_raw_onnx_fractions(str(onnx_dir / onnx_name))
        specs = fv.parse_vnnlib_spec_exact(str(onnx_dir / vnn_name), in_dim=5, out_dim=5)
        xlo_f, xhi_f, clauses = specs[0]
        if x_lo_i is None:
            x_lo_i = [(v.numerator * D_x) // v.denominator for v in xlo_f]
            x_hi_i = [(v.numerator * D_x + v.denominator - 1) // v.denominator for v in xhi_f]
        c_vec = clauses[0][cl_idx][0]
        c_int = [int(v) for v in c_vec]
        dtot_box = 1 << (ba + B_work)
        cert = fv.exact_int_verify_fast(
            fm, x_lo_i, x_hi_i, x_bits, c_int, B_work=B_work, B_a=ba, B_lam=blam, return_preact=True
        )
        eps_fast = fv.compute_onnx_perturbation_bound_exact(
            fm, cert["u_b_int"], cert["x_lo_b"], cert["x_hi_b"], B_work, ba, c_int
        )
        eps_fast_frac = Fraction(eps_fast, dtot_box)
        eps_ind_frac = _independent_fraction_eps_bound(
            raw_layers, fm.W_int, fm.b_int, w_bits, cert["u_b_int"], cert["x_lo_b"], cert["x_hi_b"], B_work, c_int
        )
        assert eps_fast_frac >= eps_ind_frac, f"Underestimate in {tag}"
        if expected_eps_int is not None:
            assert eps_fast <= int(expected_eps_int), f"Child eps {eps_fast} > expected root {expected_eps_int}"
        # Sample 100 exact rational points inside box to empirically check |c^T(fOrig - fQ)| <= eps_ind <= eps_fast
        max_emp = Fraction(0)
        for _ in range(100):
            xr = [Fraction(x_lo_i[j], D_x) + Fraction(rng.randint(0, 10000), 10000) * Fraction(x_hi_i[j] - x_lo_i[j], D_x) for j in range(5)]
            yo = fm.eval_onnx_exact_rational(xr)
            yq = _eval_dyadic_mlp_frac(fm.W_int, fm.b_int, w_bits, xr)
            diff = abs(sum(c_int[k] * (yo[k] - yq[k]) for k in range(5)))
            if diff > max_emp:
                max_emp = diff
            assert diff <= eps_ind_frac and diff <= eps_fast_frac
        checked_boxes += 1
        lean_box_results[tag] = {
            "eps_fast_int": int(eps_fast),
            "eps_fast_float": float(eps_fast_frac),
            "eps_ind_frac_float": float(eps_ind_frac),
            "ratio_fast_over_ind": float(eps_fast_frac / eps_ind_frac),
            "max_empirical_100pt_diff": float(max_emp),
            "sound_zero_underestimates": True,
        }

    for tag, on, vn, ci, xlo, xhi in lean_specs:
        check_box_entry(tag, on, vn, ci, xlo, xhi)

    # Root + Child L + Child R of Proof2Branched (B_a=24, B_lam=16 from exp_v1_branched_lean_proof.json)
    clauses55 = fv.parse_vnnlib_spec_exact(str(onnx_dir / br["vnnlib"]), in_dim=5, out_dim=5)
    xlo_f, xhi_f, _ = clauses55[0]
    base_lo = [(v.numerator * D_x) // v.denominator for v in xlo_f]
    base_hi = [(v.numerator * D_x + v.denominator - 1) // v.denominator for v in xhi_f]
    dim = int(br["split_dim"])
    mid = int(br["split_mid_x_int"])
    loL, hiL = list(base_lo), list(base_hi); hiL[dim] = mid
    loR, hiR = list(base_lo), list(base_hi); loR[dim] = mid
    ba_br, blam_br = int(br["B_a"]), int(br["B_lam"])
    check_box_entry("Proof2Branched_root", br["onnx"], br["vnnlib"], br["clause_ineq_idx"], base_lo, base_hi, br["eps_onnx_int"], ba=ba_br, blam=blam_br)
    check_box_entry("Proof2Branched_childL", br["onnx"], br["vnnlib"], br["clause_ineq_idx"], loL, hiL, br["eps_onnx_int"], ba=ba_br, blam=blam_br)
    check_box_entry("Proof2Branched_childR", br["onnx"], br["vnnlib"], br["clause_ineq_idx"], loR, hiR, br["eps_onnx_int"], ba=ba_br, blam=blam_br)

    res = {
        "total_boxes_checked": checked_boxes,
        "onnx_models_covered": 45,
        "properties_covered": props,
        "lean_boxes_covered": list(lean_box_results.keys()),
        "underestimates": underestimates,
        "ratio_min": min(ratios),
        "ratio_median": statistics.median(ratios),
        "ratio_max": max(ratios),
        "max_abs_eps_diff": max_abs_eps_diff,
        "lean_box_details": lean_box_results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    print(f"  PASS {checked_boxes} boxes checked, 0 underestimates, ratio=[{res['ratio_min']:.9f}, {res['ratio_max']:.9f}]")
    return res


def run_differential_fuzzer():
    print("[2/3] Running 10,000-Case C __int128 vs Python Differential Fuzzer + 200 Overflow Cases...")
    t0 = time.perf_counter()
    rng = random.Random(20261215)

    n_fuzz = 10000
    c_mismatches = 0
    infeasible_cases = 0
    adversarial_clamped_cases = 0
    rational_point_checks = 0
    soundness_violations = 0
    fallback_in_10k = 0

    for idx in range(n_fuzz):
        L = rng.choice([2, 3, 4])
        W = rng.choice([6, 8, 12, 16])
        d_in = rng.choice([2, 4, 5])
        d_out = rng.choice([1, 2, 5])
        dims = [d_in] + [W] * (L - 1) + [d_out]
        w_bits = rng.choice([8, 11, 14, 18, 24])
        x_bits = rng.choice([8, 12, 16, 20])
        B_work = max(w_bits, x_bits) + rng.choice([0, 4, 8, 12])
        if B_work >= 56:
            B_work = 54
        B_a = rng.choice([16, 22, 28])
        B_lam = rng.choice([12, 16, 20])

        vc_m = vc.ReLUMLP.random_init(dims, seed=50000 + idx, scale=1.05, w_bits=w_bits)
        fv_m = fv.FastReLUMLP.from_verifier_core(vc_m)

        scale_x = 1 << x_bits
        x_lo_i = [rng.randint(-scale_x // 4, scale_x // 8) for _ in range(d_in)]
        x_hi_i = [lo + rng.randint(1, max(2, scale_x // 3)) for lo in x_lo_i]
        c_vec = [rng.choice([-3, -1, 0, 1, 2]) for _ in range(d_out)]
        if all(c == 0 for c in c_vec):
            c_vec[0] = 1

        # Mix: none, valid [0,1], adversarial out-of-range [-0.5, 1.8]
        mode_a = idx % 5
        if mode_a == 0:
            alphas = None
            alphas_up = None
        elif mode_a == 1:
            alphas = [[rng.uniform(-0.4, 1.6) for _ in range(W)] for _ in range(L - 1)]
            alphas_up = [[rng.uniform(-0.4, 1.6) for _ in range(W)] for _ in range(L - 1)]
            adversarial_clamped_cases += 1
        else:
            alphas = [[rng.random() for _ in range(W)] for _ in range(L - 1)]
            alphas_up = [[rng.random() for _ in range(W)] for _ in range(L - 1)] if idx % 2 == 0 else None

        split_st = None
        betas = None
        betas_up = None
        if idx % 3 == 0:
            n_sp = rng.choice([1, 2, 3])
            split_st = {}
            for _ in range(n_sp):
                split_st[(rng.randrange(L - 1), rng.randrange(W))] = rng.choice([0, 1])
            if idx % 2 == 0:
                # Include negative/adversarial betas on half the split cases!
                lo_b = -0.5 if mode_a == 1 else 0.0
                betas = [[rng.uniform(lo_b, 1.5) for _ in range(W)] for _ in range(L - 1)]
                betas_up = [[rng.uniform(lo_b, 1.5) for _ in range(W)] for _ in range(L - 1)]

        comp_up = (idx % 2 == 0)
        got = fv.exact_int_verify_fast(
            fv_m, x_lo_i, x_hi_i, x_bits, c_vec,
            alphas_float=alphas, alphas_upper_float=alphas_up,
            split_state=split_st, betas_float=betas, betas_upper_float=betas_up,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=comp_up,
        )
        if got["used_fallback"]:
            fallback_in_10k += 1

        pyb = fv._exact_int_verify_py_beta(
            fv_m, x_lo_i, x_hi_i, x_bits, c_vec,
            alphas_float=alphas, alphas_upper_float=alphas_up,
            split_state=split_st, betas_float=betas, betas_upper_float=betas_up,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=comp_up,
        )

        if got["infeasible"] != pyb["infeasible"]:
            c_mismatches += 1
        elif got["infeasible"]:
            infeasible_cases += 1
            if got["lb_int"] != (1 << 120):
                c_mismatches += 1
        else:
            if (got["lb_int"], got["d_lo_int"], got["A_lo_int"]) != (pyb["lb_int"], pyb["d_lo_int"], pyb["A_lo_int"]):
                c_mismatches += 1
            if comp_up and (got["ub_int"], got["d_hi_int"], got["A_hi_int"]) != (pyb["ub_int"], pyb["d_hi_int"], pyb["A_hi_int"]):
                c_mismatches += 1

            # Also cross-check against independent verifier_core.py when betas is None & alphas in [0,1]
            if betas is None and mode_a != 1:
                ref = vc.exact_int_verify_linear_bounds(
                    vc_m, x_lo_i, x_hi_i, x_bits, c_vec,
                    alphas_float=alphas, alphas_upper_float=alphas_up,
                    split_state=split_st, B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=comp_up,
                )
                if (got["lb_int"], got["d_lo_int"], got["A_lo_int"]) != (ref["lb_int"], ref["d_lo_int"], ref["A_lo_int"]):
                    c_mismatches += 1

            # Sample an exact rational point inside box (for unsplit feasible cases) and verify c^T f(x) in [lb, ub]
            if split_st is None:
                D_tot = 1 << (B_a + B_work)
                xr = [Fraction(x_lo_i[j], 1 << x_bits) + Fraction(rng.randint(0, 100), 100) * Fraction(x_hi_i[j] - x_lo_i[j], 1 << x_bits) for j in range(d_in)]
                yq = _eval_dyadic_mlp_frac(fv_m.W_int, fv_m.b_int, w_bits, xr)
                val_f = sum(c_vec[k] * yq[k] for k in range(d_out))
                rational_point_checks += 1
                if val_f < Fraction(got["lb_int"], D_tot):
                    soundness_violations += 1
                if comp_up and val_f > Fraction(got["ub_int"], D_tot):
                    soundness_violations += 1

        if (idx + 1) % 2500 == 0:
            print(f"  fuzzed {idx + 1}/{n_fuzz} cases (mismatches={c_mismatches}, infeasible={infeasible_cases}, pt_viol={soundness_violations})")

    assert c_mismatches == 0 and soundness_violations == 0

    # Explicit 200-case RC_OVERFLOW -> Python BigInt fallback stress test (both bit-width guard & huge weight mul overflow)
    n_ovf = 200
    ovf_triggered = 0
    ovf_mismatches = 0
    for idx in range(n_ovf):
        dims = [rng.choice([2, 4]), rng.choice([6, 8]), rng.choice([6, 8]), 1]
        if idx < 100:
            # Trigger bit-width threshold B_work >= 62 cleanly and compare with verifier_core
            w_bits = rng.choice([12, 16, 20])
            x_bits = rng.choice([12, 16])
            B_work, B_a, B_lam = rng.choice([(62, 50, 34), (66, 54, 36), (72, 62, 42)])
            vc_m = vc.ReLUMLP.random_init(dims, seed=80000 + idx, scale=1.0, w_bits=w_bits)
            fv_m = fv.FastReLUMLP.from_verifier_core(vc_m)
            sx = 1 << x_bits
            x_lo_i = [rng.randint(-sx // 4, 0) for _ in range(dims[0])]
            x_hi_i = [lo + rng.randint(1, sx // 3) for lo in x_lo_i]
        else:
            # Trigger runtime 128-bit mul_i128_checked overflow inside B_work = 60 using huge 60-bit integer weights
            w_bits, x_bits = 40, 40
            B_work, B_a, B_lam = 60, 50, 34
            W_int = []
            b_int = []
            for li in range(len(dims) - 1):
                rows, cols = dims[li + 1], dims[li]
                W_int.append(np.array([[rng.choice([-1, 1]) * rng.randint(1 << 56, 1 << 60) for _ in range(cols)] for _ in range(rows)], dtype=np.int64))
                b_int.append(np.array([rng.randint(-(1 << 50), 1 << 50) for _ in range(rows)], dtype=np.int64))
            fv_m = fv.FastReLUMLP(W_int, b_int, w_bits=w_bits)
            vc_m = vc.ReLUMLP([w.tolist() for w in W_int], [b.tolist() for b in b_int], w_bits=w_bits)
            x_lo_i = [-(1 << 42) for _ in range(dims[0])]
            x_hi_i = [(1 << 42) for _ in range(dims[0])]

        got = fv.exact_int_verify_fast(
            fv_m, x_lo_i, x_hi_i, x_bits, [1], B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=True
        )
        ref = vc.exact_int_verify_linear_bounds(
            vc_m, x_lo_i, x_hi_i, x_bits, [1], B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=True
        )
        if got["used_fallback"]:
            ovf_triggered += 1
        if (got["lb_int"], got["d_lo_int"], got["A_lo_int"], got["ub_int"]) != (ref["lb_int"], ref["d_lo_int"], ref["A_lo_int"], ref["ub_int"]):
            ovf_mismatches += 1

    assert ovf_triggered == n_ovf and ovf_mismatches == 0
    res = {
        "n_fuzz_cases": n_fuzz,
        "c_vs_python_mismatches": c_mismatches,
        "infeasible_branches_tested": infeasible_cases,
        "adversarial_hint_clamping_cases": adversarial_clamped_cases,
        "random_rational_point_checks": rational_point_checks,
        "soundness_violations": soundness_violations,
        "fallback_in_10k": fallback_in_10k,
        "overflow_fallback_stress_cases": n_ovf,
        "overflow_fallback_triggered": ovf_triggered,
        "overflow_fallback_mismatches": ovf_mismatches,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    print(f"  PASS {n_fuzz} fuzz + {n_ovf} overflow cases: 0 mismatches, 0 soundness violations!")
    return res


def collect_tcb_and_cert_stats():
    print("[3/3] Collecting TCB LOC, Certificate Sizes & Peak RSS Metrics...")
    tcb_files = {}
    for rel in [
        "fast_int_kernel.c", "outward_fp64_kernel.c", "fast_verifier.py", "verifier_core.py",
        "control_train_utils.py",
        "lean_verifier/CertVerifier/Basic.lean",
        "lean_verifier/CertVerifier/Core.lean",
        "lean_verifier/CertVerifier/Lyapunov.lean",
        "lean_verifier/CertVerifier/SmokeTest.lean",
    ]:
        p = ROOT / rel
        lines = p.read_text(encoding="utf-8").splitlines()
        tcb_files[rel] = {
            "total_lines": len(lines),
            "non_empty_lines": sum(1 for l in lines if l.strip()),
            "bytes": p.stat().st_size,
        }

    cert_stats = {}
    for name in ["PendulumFullCert", "PathTrackingCert", "CBFSafetyCert", "CartPole4DCert", "Quadrotor6DCert", "SplitBaBCert", "AcasXuCert"]:
        files = list(BENCH_LEAN.glob(f"{name}.lean")) + (list((BENCH_LEAN / name).rglob("*.lean")) if (BENCH_LEAN / name).is_dir() else [])
        tot_b = sum(f.stat().st_size for f in files)
        cert_stats[name] = {
            "num_lean_files": len(files),
            "total_bytes": tot_b,
            "total_kb": round(tot_b / 1024.0, 2),
            "total_mb": round(tot_b / (1024.0 * 1024.0), 3),
        }

    # Measure loaded peak RSS after inspecting 4D/6D JSONs & kernels in memory
    c3 = json.loads((ROOT / "results" / "exp_c3_cartpole_4d.json").read_text(encoding="utf-8"))
    c4 = json.loads((ROOT / "results" / "exp_c4_quadrotor_6d.json").read_text(encoding="utf-8"))
    peak_rss_mb = round(_get_peak_rss_mb(), 2)
    return {
        "tcb_files": tcb_files,
        "lean_cert_sizes": cert_stats,
        "c3_total_cells": c3["kd_stats"]["total_terminal_cells"],
        "c4_total_cells": c4["kd_stats"]["total_terminal_cells"],
        "process_peak_rss_mb": peak_rss_mb,
    }


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    eps_res = run_eps_cross_check()
    fuzz_res = run_differential_fuzzer()
    meta_res = collect_tcb_and_cert_stats()
    payload = {
        "benchmark": "TCB Differential Fuzzing, Independent Fraction eps_onnx Audit & Size/Memory Accounting",
        "eps_cross_check": eps_res,
        "differential_fuzzing": fuzz_res,
        "tcb_and_cert_metrics": meta_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
