"""
exp_determinism_audit.py — Cross-Compiler-Flag Determinism & Soundness Audit

Compiles both `fast_int_kernel.c` (__int128) and `outward_fp64_kernel.c` (single-mode
FE_UPWARD FP64) under multiple GCC optimization / rounding / FMA-contraction profiles:
  - C __int128 profiles:
      1. gcc -O0
      2. gcc -O2
      3. gcc -O3
      4. gcc -O3 -mfma -ffp-contract=fast
  - Outward FP64 profiles:
      1. gcc -O2 -frounding-math -fno-fast-math          (reference baseline)
      2. gcc -O3 -frounding-math -fno-fast-math
      3. gcc -O3 -frounding-math -fno-fast-math -mfma -ffp-contract=fast
      4. gcc -O3 -ffast-math                             (unsafe rounding / FTZ demo)

Evaluates identical shared-alpha64 inputs across all 40 Exp V2 instances plus
ACASXu_run2a_1_1 (prop_1) and logs:
  - exact integer bit-identity across all C __int128 profiles,
  - test_rounding_modes_c() (including FTZ/DAZ subnormal check) per FP64 profile,
  - FP64 ULP drift / false-positive failures under unsafe optimization flags,
  - portability notes (MSVC / 32-bit targets lacking __int128).

Saves: results/exp_determinism_audit.json
"""
# Compare compiler profiles in results/exp_determinism_audit.json.
import _ctypes
import ctypes
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

import fast_verifier as fv
import exp_v2_soundness_and_bitwidth_ablation as ev2

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def _bind_int_dll(dll):
    _i32p = ctypes.POINTER(ctypes.c_int32)
    _i64p = ctypes.POINTER(ctypes.c_int64)
    _u64p = ctypes.POINTER(ctypes.c_uint64)
    dll.int_verify_linear_bounds_beta_c.argtypes = [
        ctypes.c_int, _i32p, _i64p, _i32p, _i64p, _i32p, _i32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _i64p, _i64p, _i64p,
        ctypes.c_int, _i64p, ctypes.c_int, _i64p, ctypes.c_int, _i32p,
        ctypes.c_int, _i64p, ctypes.c_int, _i64p, ctypes.c_int,
        _i64p, _u64p, _i64p, _u64p, _i64p, _u64p,
        _i64p, _u64p, _i64p, _u64p, _i64p, _u64p,
        _i64p, _u64p, _i64p, _u64p,
    ]
    dll.int_verify_linear_bounds_beta_c.restype = ctypes.c_int


def _bind_fp64_dll(dll):
    _i32p = ctypes.POINTER(ctypes.c_int32)
    _dblp = ctypes.POINTER(ctypes.c_double)
    dll.test_rounding_modes_c.argtypes = []
    dll.test_rounding_modes_c.restype = ctypes.c_int
    dll.outward_fp64_crown_c.argtypes = [
        ctypes.c_int, _i32p, _dblp, _i32p, _dblp, _i32p, _i32p,
        _dblp, _dblp, _dblp,
        ctypes.c_int, _dblp, ctypes.c_int, _i32p,
        _dblp, _dblp, _dblp, _dblp,
    ]
    dll.outward_fp64_crown_c.restype = ctypes.c_int
    dll.outward_fp64_beta_crown_c.argtypes = [
        ctypes.c_int, _i32p, _dblp, _i32p, _dblp, _i32p, _i32p,
        _dblp, _dblp, _dblp,
        ctypes.c_int, _dblp, ctypes.c_int, _i32p, ctypes.c_int, _dblp,
        _dblp, _dblp, _dblp, _dblp,
    ]
    dll.outward_fp64_beta_crown_c.restype = ctypes.c_int


def _build_40_exp_v2_cases():
    trained = ev2.make_trained_2d_boundary_net(seed=123)
    x_bits = 14
    cases = []
    for idx in range(10):
        xl, xh, xi, tv, _ = ev2.find_borderline_unsafe_trained_box(trained, seed=1000 + idx * 17, x_bits=x_bits)
        cases.append((f"tr_unsafe_{idx:02d}", True, trained, xl, xh, tv))
    for idx in range(15):
        m, xl, xh, xi, tv = ev2.build_ill_cond_instance(seed=2000 + idx * 31, want_unsafe=True, x_bits=x_bits)
        cases.append((f"ic_unsafe_{idx:02d}", True, m, xl, xh, tv))
    for idx in range(10):
        m, xl, xh, xi, tv, _ = ev2.build_fp32_catastrophic_exploit(idx, x_bits=x_bits)
        cases.append((f"fp32_cancel_{idx:02d}", True, m, xl, xh, tv))
    for idx in range(5):
        m, xl, xh, xi, tv = ev2.build_ill_cond_instance(seed=4000 + idx * 29, want_unsafe=False, x_bits=x_bits)
        cases.append((f"safe_margin_{idx:02d}", False, m, xl, xh, tv))

    prepared = []
    c_vec = np.array([1.0, -1.0], dtype=np.float64)
    for inst_id, is_unsafe, m, x_lo_i, x_hi_i, true_v in cases:
        xl = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
        xh = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)
        _, _, _, alp64, _, _ = fv.alpha_crown_torch(m, xl, xh, c_vec, steps=15, dtype_str="float64", device="cpu")
        prepared.append({
            "id": inst_id, "is_unsafe": is_unsafe, "model": m,
            "x_lo_i": x_lo_i, "x_hi_i": x_hi_i, "x_bits": x_bits,
            "xl": xl, "xh": xh, "c_vec": c_vec, "c_int": [1, -1],
            "alphas64": alp64, "true_v": true_v,
        })

    # Add realistic ACASXu 1_1 (prop_1) case
    acas_onnx = ROOT / "benchmarks" / "acasxu" / "ACASXU_run2a_1_1_batch_2000.onnx"
    acas_vnn = ROOT / "benchmarks" / "acasxu" / "prop_1.vnnlib"
    m_acas = fv.FastReLUMLP.from_onnx(str(acas_onnx), w_bits=24)
    specs = fv.parse_vnnlib_spec_exact(str(acas_vnn), in_dim=5, out_dim=5)
    lo_f, hi_f, clauses = specs[0]
    ax_bits = 20
    D_x = 1 << ax_bits
    ax_lo_i = [(v.numerator * D_x) // v.denominator for v in lo_f]
    ax_hi_i = [((v.numerator * D_x) + v.denominator - 1) // v.denominator for v in hi_f]
    axl = np.array([v / D_x for v in ax_lo_i], dtype=np.float64)
    axh = np.array([v / D_x for v in ax_hi_i], dtype=np.float64)
    c_acas_int = [int(v) for v in clauses[0][0][0]]
    c_acas_flt = np.array(c_acas_int, dtype=np.float64)
    _, _, _, alp_acas, _, _ = fv.alpha_crown_torch(m_acas, axl, axh, c_acas_flt, steps=16, dtype_str="float64", device="cpu")
    prepared.append({
        "id": "ACASXu_1_1_prop1", "is_unsafe": False, "model": m_acas,
        "x_lo_i": ax_lo_i, "x_hi_i": ax_hi_i, "x_bits": ax_bits,
        "xl": axl, "xh": axh, "c_vec": c_acas_flt, "c_int": c_acas_int,
        "alphas64": alp_acas, "true_v": None,
    })
    return prepared


def main():
    print("=" * 78)
    print("CROSS-COMPILER DETERMINISM & SOUNDNESS AUDIT (C __int128 vs Outward FP64)")
    print("=" * 78)
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    has_clang = subprocess.run(["where", "clang"], capture_output=True, text=True).returncode == 0
    prepared = _build_40_exp_v2_cases()
    print(f"GCC: {gcc_ver} | Clang available: {has_clang} | Prepared {len(prepared)} cases.")

    int_profiles = [
        ("int_O0", ["-O0"]),
        ("int_O2", ["-O2"]),
        ("int_O3", ["-O3"]),
        ("int_O3_fma", ["-O3", "-mfma", "-ffp-contract=fast"]),
    ]
    fp64_profiles = [
        ("fp64_O2_rounding_safe", ["-O2", "-frounding-math", "-fno-fast-math"]),
        ("fp64_O3_rounding_safe", ["-O3", "-frounding-math", "-fno-fast-math"]),
        ("fp64_O3_rounding_fma", ["-O3", "-frounding-math", "-fno-fast-math", "-mfma", "-ffp-contract=fast"]),
        ("fp64_O3_fastmath", ["-O3", "-ffast-math"]),
    ]

    orig_int_dll = fv._INT_DLL
    orig_fp64_dll = fv._FP64_DLL
    int_results = {}
    fp64_results = {}

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        # 1. C __int128 profiles
        ref_int_sig = None
        for name, flags in int_profiles:
            dll_p = tmp_path / f"{name}.dll"
            cmd = ["gcc", *flags, "-shared", "-static-libgcc", str(ROOT / "fast_int_kernel.c"), "-o", str(dll_p)]
            subprocess.check_call(cmd)
            dll = ctypes.CDLL(str(dll_p))
            _bind_int_dll(dll)
            fv._INT_DLL = dll
            vals = []
            try:
                for tc in prepared:
                    r = fv.exact_int_verify_fast(
                        tc["model"], tc["x_lo_i"], tc["x_hi_i"], tc["x_bits"], tc["c_int"],
                        alphas_float=tc["alphas64"],
                    )
                    assert not r["used_fallback"] and not r["infeasible"]
                    vals.append((tc["id"], tc["is_unsafe"], int(r["lb_int"]), int(r["d_lo_int"]), [int(x) for x in r["A_lo_int"]]))
            finally:
                fv._INT_DLL = orig_int_dll
                _ctypes.FreeLibrary(dll._handle)

            if ref_int_sig is None:
                ref_int_sig = vals
            bit_mismatches = sum(1 for a, b in zip(ref_int_sig, vals) if a != b)
            fps = sum(1 for _, u, lb, _, _ in vals if u and lb > 0)
            int_results[name] = {
                "flags": flags,
                "cases_checked": len(vals),
                "bit_mismatches_vs_O0": bit_mismatches,
                "false_positives_of_35": fps,
                "acasxu_1_1_lb_int": str(vals[-1][2]),
            }
            print(f"  [INT] {name:16s}: mismatches_vs_O0={bit_mismatches}, FP={fps}/35, ACAS_lb_int={vals[-1][2]}")

        # 2. Outward FP64 profiles
        ref_fp64 = None
        for name, flags in fp64_profiles:
            dll_p = tmp_path / f"{name}.dll"
            cmd = ["gcc", *flags, "-shared", "-static-libgcc", str(ROOT / "outward_fp64_kernel.c"), "-o", str(dll_p), "-lm"]
            subprocess.check_call(cmd)
            dll = ctypes.CDLL(str(dll_p))
            _bind_fp64_dll(dll)
            fv._FP64_DLL = dll
            try:
                rm_ok = int(dll.test_rounding_modes_c())
                runtime_guard_rejected = (rm_ok != 1)
                vals = []
                for tc in prepared:
                    if not runtime_guard_rejected:
                        out = fv.outward_fp64_verify(
                            tc["model"], tc["xl"], tc["xh"], tc["c_vec"], alphas_float=tc["alphas64"]
                        )
                        lb_v = float(out["lb"])
                    else:
                        # Test raw C kernel behavior when runtime guard is bypassed under unsafe compiler flags
                        m = tc["model"]
                        alp_flat = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in tc["alphas64"]]) if tc["alphas64"] is not None else None
                        lb_c = ctypes.c_double(0.0)
                        dl_c = ctypes.c_double(0.0)
                        Al_c = np.zeros(m.in_dim, dtype=np.float64)
                        Au_c = np.zeros(m.in_dim, dtype=np.float64)
                        _rc = dll.outward_fp64_crown_c(
                            m.num_layers, m.dims_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            m.W_flat_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            m.w_offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            m.b_flat_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            m.b_offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            m.h_offsets_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            tc["xl"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            tc["xh"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            tc["c_vec"].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            1 if alp_flat is not None else 0,
                            alp_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if alp_flat is not None else None,
                            0, None,
                            ctypes.byref(lb_c), ctypes.byref(dl_c),
                            Al_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            Au_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        )
                        lb_v = float("-inf") if _rc == -3 else (1e30 if _rc == 1 else float(lb_c.value))
                    vals.append((tc["id"], tc["is_unsafe"], lb_v, tc["true_v"]))
            finally:
                fv._FP64_DLL = orig_fp64_dll
                _ctypes.FreeLibrary(dll._handle)

            if ref_fp64 is None:
                ref_fp64 = vals
            diffs = [abs(a[2] - b[2]) for a, b in zip(ref_fp64, vals) if math.isfinite(a[2]) and math.isfinite(b[2])]
            max_abs_drift = max(diffs) if diffs else None
            n_neg_inf = sum(1 for _, _, lb, _ in vals if lb == float("-inf"))
            fps = sum(1 for _, u, lb, _ in vals if u and math.isfinite(lb) and lb > 0.0)
            unsound_vs_witness = sum(1 for _, u, lb, tv in vals if u and tv is not None and math.isfinite(lb) and lb > tv + 1e-12)
            fp64_results[name] = {
                "flags": flags,
                "test_rounding_modes_pass": rm_ok == 1,
                "runtime_guard_rejected": runtime_guard_rejected,
                "cases_checked": len(vals),
                "neg_inf_guarded_count": n_neg_inf,
                "false_positives_of_35": fps,
                "unsound_vs_witness": unsound_vs_witness,
                "max_abs_drift_vs_O2_safe": max_abs_drift,
                "acasxu_1_1_lb_f64": vals[-1][2] if math.isfinite(vals[-1][2]) else "-inf",
            }
            drift_s = f"{max_abs_drift:.3e}" if max_abs_drift is not None else "n/a(ftz_guarded)"
            print(
                f"  [FP64] {name:22s}: rm_ok={rm_ok}, guard_rej={runtime_guard_rejected}, FP={fps}/35, neg_inf={n_neg_inf}, "
                f"drift={drift_s}, ACAS={fp64_results[name]['acasxu_1_1_lb_f64']}"
            )

    summary = {
        "benchmark": "Cross-Compiler-Flag Determinism & Soundness Audit",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gcc_version": gcc_ver,
        "clang_available": has_clang,
        "msvc_int128_note": "__int128 is supported natively on 64-bit GCC/Clang targets (x86_64/aarch64) but not in MSVC or 32-bit ILP32 ABIs without wide-int emulation.",
        "c_int128_profiles": int_results,
        "outward_fp64_profiles": fp64_results,
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RES_DIR / "exp_determinism_audit.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved determinism audit -> {out_p}")


if __name__ == "__main__":
    main()
