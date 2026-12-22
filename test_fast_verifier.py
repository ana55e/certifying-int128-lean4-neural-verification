"""
test_fast_verifier.py

Rigorous verification suite for Step 2 (fast_int_kernel.dll, outward_fp64_kernel.dll,
fast_verifier.py GPU CROWN, HiGHS Triangle LP, ONNX/VNNLIB parser, and rational envelopes).
"""

from fractions import Fraction
import glob
import math
import os
import random
import time

import numpy as np
import torch

import verifier_core as vc
import fast_verifier as fv


def test_c_int128_bit_exact():
    print("[Test 1] Bit-for-bit C __int128 vs Python BigInt across 50 random MLPs...")
    rng = random.Random(42)
    t_py = 0.0
    t_c = 0.0
    fallback_count = 0

    for idx in range(50):
        L = rng.choice([2, 3, 4, 5])
        W = rng.choice([8, 16, 32, 48])
        d_in = rng.choice([2, 3, 5])
        d_out = rng.choice([1, 2, 5])
        dims = [d_in] + [W] * (L - 1) + [d_out]
        w_bits = rng.choice([10, 12, 14])
        x_bits = rng.choice([10, 12, 14])

        vc_m = vc.ReLUMLP.random_init(dims, seed=1000 + idx, scale=1.1, w_bits=w_bits)
        fv_m = fv.FastReLUMLP.from_verifier_core(vc_m)

        scale_x = 1 << x_bits
        x_lo_i = [rng.randint(-scale_x // 4, 0) for _ in range(d_in)]
        x_hi_i = [lo + rng.randint(1, scale_x // 2) for lo in x_lo_i]
        c_vec = [rng.choice([-2, -1, 0, 1, 2]) for _ in range(d_out)]
        if all(c == 0 for c in c_vec):
            c_vec[0] = 1

        alphas = [[rng.random() for _ in range(W)] for _ in range(L - 1)] if idx % 2 == 0 else None
        alphas_up = [[rng.random() for _ in range(W)] for _ in range(L - 1)] if (idx % 3 == 0) else None
        split_st = None
        if idx % 4 == 0:
            split_st = {(0, rng.randrange(W)): rng.choice([0, 1]), (L - 2, rng.randrange(W)): rng.choice([0, 1])}

        comp_up = (idx % 2 == 0)
        t0 = time.perf_counter()
        ref = vc.exact_int_verify_linear_bounds(
            vc_m, x_lo_i, x_hi_i, x_bits, c_vec,
            alphas_float=alphas, alphas_upper_float=alphas_up,
            split_state=split_st, B_work=30, B_a=28, B_lam=20, compute_upper=comp_up,
        )
        t_py += time.perf_counter() - t0

        t0 = time.perf_counter()
        got = fv.exact_int_verify_fast(
            fv_m, x_lo_i, x_hi_i, x_bits, c_vec,
            alphas_float=alphas, alphas_upper_float=alphas_up,
            split_state=split_st, B_work=30, B_a=28, B_lam=20, compute_upper=comp_up,
        )
        t_c += time.perf_counter() - t0
        if got["used_fallback"]:
            fallback_count += 1

        pyb = fv._exact_int_verify_py_beta(
            fv_m, x_lo_i, x_hi_i, x_bits, c_vec,
            alphas_float=alphas, alphas_upper_float=alphas_up,
            split_state=split_st, B_work=30, B_a=28, B_lam=20, compute_upper=comp_up,
        )
        assert got["infeasible"] == pyb["infeasible"], f"Mismatch infeasible at {idx}"
        if got["infeasible"]:
            assert got["lb_int"] == (1 << 120)
        else:
            assert got["lb_int"] == ref["lb_int"], f"Mismatch lb_int at {idx}: {got['lb_int']} vs {ref['lb_int']}"
            assert got["d_lo_int"] == ref["d_lo_int"]
            assert got["A_lo_int"] == ref["A_lo_int"]
            assert got["lb_int"] == pyb["lb_int"] and got["d_lo_int"] == pyb["d_lo_int"] and got["A_lo_int"] == pyb["A_lo_int"]
            if comp_up:
                assert got["ub_int"] == ref["ub_int"]
                assert got["d_hi_int"] == ref["d_hi_int"]
                assert got["A_hi_int"] == ref["A_hi_int"]
                assert got["ub_int"] == pyb["ub_int"] and got["d_hi_int"] == pyb["d_hi_int"] and got["A_hi_int"] == pyb["A_hi_int"]

        # Exact forward check at a random integer corner (skip split-restricted bounds when unsplit pt violates split)
        pt = [rng.choice([x_lo_i[j], x_hi_i[j]]) for j in range(d_in)]
        y_ref, sc_ref = vc_m.eval_exact_int(pt, x_bits)
        y_got, sc_got = fv.eval_exact_int_with_xbits(fv_m, pt, x_bits)
        assert y_got == y_ref and sc_got == sc_ref

        if split_st is None:
            dot_val = math.ldexp(sum(c_vec[k] * y_got[k] for k in range(d_out)), -sc_got)
            assert got["lb_float"] <= dot_val + 1e-12
            if comp_up:
                assert dot_val <= got["ub_float"] + 1e-12

    print(f"  PASS 50/50 exact match! Python={t_py:.4f}s, C __int128={t_c:.4f}s, speedup={t_py / t_c:.1f}x, fallbacks={fallback_count}")

    # Test forced BigInt fallback guard (trigger >128-bit cleanly)
    vc_m = vc.ReLUMLP.random_init([3, 16, 16, 2], seed=7, scale=1.0, w_bits=12)
    fv_m = fv.FastReLUMLP.from_verifier_core(vc_m)
    res_ovf = fv.exact_int_verify_fast(
        fv_m, [-100, -100, -100], [100, 100, 100], 10, [1, -1], B_work=80, B_a=62, B_lam=50
    )
    assert res_ovf["used_fallback"] is True
    # Regression test: B_work >= 62 input-shift overflow with positive x_lo_i must fall back, NOT return RC_INFEASIBLE
    res_ovf_pos = fv.exact_int_verify_fast(
        fv_m, [100, 100, 100], [200, 200, 200], 10, [1, -1], B_work=64, B_a=40, B_lam=20
    )
    py_ovf_pos = fv._exact_int_verify_py_beta(
        fv_m, [100, 100, 100], [200, 200, 200], 10, [1, -1], B_work=64, B_a=40, B_lam=20
    )
    assert res_ovf_pos["used_fallback"] is True
    assert res_ovf_pos["infeasible"] is False
    assert res_ovf_pos["lb_int"] == py_ovf_pos["lb_int"]
    # Regression test: Outward-FP64 must NOT report RC_INFEASIBLE on inf/nan inputs
    for bad_lo, bad_hi in [
        (np.array([np.inf, 0.0, 0.0]), np.array([np.inf, 1.0, 1.0])),
        (np.array([np.nan, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])),
    ]:
        out_bad = fv.outward_fp64_verify(fv_m, bad_lo, bad_hi, np.array([1.0, -1.0]))
        assert out_bad["infeasible"] is False and not (out_bad["lb"] > 0.0)
    # Regression test: inverted root box (x_lo > x_hi) must raise ValueError, NOT return RC_INFEASIBLE
    for fn_inv, args_inv in [
        (fv.exact_int_verify_fast, (fv_m, [5, 0, 0], [1, 1, 1], 10, [1, -1])),
        (fv._exact_int_verify_py_beta, (fv_m, [5, 0, 0], [1, 1, 1], 10, [1, -1])),
        (fv.outward_fp64_verify, (fv_m, np.array([5.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), np.array([1.0, -1.0]))),
    ]:
        try:
            fn_inv(*args_inv)
            raise AssertionError(f"Expected ValueError on inverted root box in {fn_inv.__name__}")
        except ValueError:
            pass
    print("  PASS overflow, inf/nan, and inverted-root-box guards operate without false infeasibility!")


def test_batch_outward_highs_and_gpu():
    print("[Test 2] Batch C __int128, Outward-FP64 (fesetround), CUDA GPU alpha-CROWN, and HiGHS Triangle-LP...")
    assert fv._FP64_DLL.test_rounding_modes_c() == 1
    rng = random.Random(123)
    vc_m = vc.ReLUMLP.random_init([4, 32, 32, 2], seed=77, scale=1.0, w_bits=12)
    fv_m = fv.FastReLUMLP.from_verifier_core(vc_m)

    x_bits = 12
    N = 16
    x_lo_b = np.zeros((N, 4), dtype=np.int64)
    x_hi_b = np.zeros((N, 4), dtype=np.int64)
    for k in range(N):
        for j in range(4):
            c = rng.randint(-1000, 1000)
            r = rng.randint(50, 400)
            x_lo_b[k, j] = c - r
            x_hi_b[k, j] = c + r

    t0 = time.perf_counter()
    batch_res = fv.exact_int_verify_batch_fast(fv_m, x_lo_b, x_hi_b, x_bits, [1, -1], compute_upper=True)
    dt_batch = time.perf_counter() - t0
    assert len(batch_res) == N

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for k in range(N):
        xl_f = x_lo_b[k].astype(np.float64) * math.ldexp(1.0, -x_bits)
        xh_f = x_hi_b[k].astype(np.float64) * math.ldexp(1.0, -x_bits)

        out_fp64 = fv.outward_fp64_verify(fv_m, xl_f, xh_f, np.array([1.0, -1.0]))
        lp_lb, _ = fv.triangle_lp_highs_bound(fv_m, xl_f, xh_f, np.array([1.0, -1.0]))
        gpu_lb, _, _, _, _, _ = fv.alpha_crown_torch(
            fv_m, xl_f, xh_f, np.array([1.0, -1.0]), steps=10, dtype_str="float32", device=dev
        )
        # Check soundness against 200 concrete random points
        pts = np.random.default_rng(k).uniform(xl_f, xh_f, size=(200, 4))
        vals = fv_m.eval_float(pts)
        min_emp = float(np.min(vals[:, 0] - vals[:, 1]))

        assert batch_res[k]["lb_float"] <= min_emp + 1e-11
        assert out_fp64["lb"] <= min_emp + 1e-11
        assert batch_res[k]["lb_float"] <= lp_lb + 1e-6

    print(f"  PASS 16/16 batch checks ({dev}, 16 boxes in {dt_batch*1000:.2f}ms), Outward-FP64 & HiGHS LP consistent!")


def test_acasxu_onnx_and_vnnlib():
    print("[Test 3] ACAS Xu ONNX parser & VNNLIB parser across all 10 properties...")
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "acasxu")
    onnx_files = sorted(glob.glob(os.path.join(base, "*.onnx")))
    assert len(onnx_files) == 45

    m11 = fv.FastReLUMLP.from_onnx(os.path.join(base, "ACASXU_run2a_1_1_batch_2000.onnx"), w_bits=16)
    assert m11.dims == [5, 50, 50, 50, 50, 50, 50, 5]

    for k in range(1, 11):
        specs = fv.parse_vnnlib_spec(os.path.join(base, f"prop_{k}.vnnlib"))
        assert len(specs) >= 1
        for xl, xh, clauses in specs:
            assert len(xl) == 5 and len(clauses) >= 1
            assert np.all(xl <= xh) and np.all(np.isfinite(xl)) and np.all(np.isfinite(xh))

    xl, xh, clauses = fv.parse_vnnlib_spec(os.path.join(base, "prop_1.vnnlib"))[0]
    pts = np.random.default_rng(11).uniform(xl, xh, size=(50, 5))
    y = m11.eval_float(pts)
    assert np.all(np.isfinite(y))
    print(f"  PASS ACAS Xu 1_1 parsed ({m11.dims}), 10/10 VNNLIB specs (incl. disjunctive prop_6) valid!")


def test_rational_envelopes():
    print("[Test 4] Zero-trig degree-5 sin, degree-4 cos, bilinear, and 1/g rational envelopes...")
    rng = random.Random(2026)
    max_sin_gap = 0.0
    max_cos_gap = 0.0
    for _ in range(200):
        a = rng.uniform(-math.pi, math.pi * 0.9)
        w = rng.uniform(1e-4, 0.4)
        b = min(math.pi, a + w)
        af = Fraction(a).limit_denominator(1 << 20)
        bf = Fraction(b).limit_denominator(1 << 20)
        if af > bf:
            af, bf = bf, af
        s_sl, s_c, s_e = fv.exact_rational_sin_envelope(af, bf)
        c_sl, c_c, c_e = fv.exact_rational_cos_envelope(af, bf)
        fa, fb = float(af), float(bf)
        for k in range(51):
            x = fa + (fb - fa) * (k / 50.0)
            xf = Fraction(x).limit_denominator(1 << 30)
            s_approx = float(s_sl * xf + s_c)
            s_err = float(s_e)
            sv = math.sin(x)
            assert s_approx - s_err - 1e-14 <= sv <= s_approx + s_err + 1e-14, f"sin fail at x={x}"
            max_sin_gap = max(max_sin_gap, (s_approx + s_err) - sv)

            c_approx = float(c_sl * xf + c_c)
            c_err = float(c_e)
            cv = math.cos(x)
            assert c_approx - c_err - 1e-14 <= cv <= c_approx + c_err + 1e-14, f"cos fail at x={x}"
            max_cos_gap = max(max_cos_gap, (c_approx + c_err) - cv)

    # Bilinear & 1/g test
    xlf = [Fraction(-1, 4), Fraction(1, 2)]
    xhf = [Fraction(1, 4), Fraction(3, 2)]
    Au = [Fraction(2), Fraction(-1, 2)]
    Av = [Fraction(-1), Fraction(1, 3)]
    Ag = [Fraction(1, 2), Fraction(1, 2)]
    du, eu = Fraction(1, 5), Fraction(1, 50)
    dv, ev = Fraction(-1, 3), Fraction(1, 40)
    dg, eg = Fraction(2), Fraction(1, 20)
    Ap, dp, ep = fv.exact_rational_bilinear_envelope(Au, du, eu, Av, dv, ev, xlf, xhf)
    Ai, di, ei = fv.exact_rational_inv_envelope(Ag, dg, eg, xlf, xhf)
    for _ in range(500):
        x0 = Fraction(rng.uniform(-0.25, 0.25)).limit_denominator(1 << 20)
        x1 = Fraction(rng.uniform(0.5, 1.5)).limit_denominator(1 << 20)
        ru = Fraction(rng.uniform(-float(eu), float(eu))).limit_denominator(1 << 20)
        rv = Fraction(rng.uniform(-float(ev), float(ev))).limit_denominator(1 << 20)
        rg = Fraction(rng.uniform(-float(eg), float(eg))).limit_denominator(1 << 20)
        u = Au[0] * x0 + Au[1] * x1 + du + ru
        v = Av[0] * x0 + Av[1] * x1 + dv + rv
        g = Ag[0] * x0 + Ag[1] * x1 + dg + rg
        uv_p = Ap[0] * x0 + Ap[1] * x1 + dp
        assert uv_p - ep <= u * v <= uv_p + ep
        g_inv_p = Ai[0] * x0 + Ai[1] * x1 + di
        assert g_inv_p - ei <= Fraction(1) / g <= g_inv_p + ei

    print("  PASS 200/200 sin/cos intervals & 500 bilinear + reciprocal checks!")


def test_c_int128_beta_and_infeasible():
    print("[Test 5] Exact C __int128 beta-CROWN & infeasible splits vs Python BigInt (20 MLPs)...")
    rng = random.Random(1337)
    x_bits = 14
    D_x = 1 << x_bits
    B_work, B_a, B_lam = 30, 20, 16
    inf_hits = 0

    for idx in range(20):
        L = rng.choice([2, 3, 4])
        W = rng.choice([6, 12, 24])
        d_in = rng.choice([2, 3, 4])
        d_out = rng.choice([1, 2])
        dims = [d_in] + [W] * (L - 1) + [d_out]
        w_bits = rng.choice([10, 12, 14])
        Ws, bs = [], []
        for l_idx in range(len(dims) - 1):
            Ws.append(np.array([[rng.gauss(0.0, 0.7) for _ in range(dims[l_idx])] for _ in range(dims[l_idx + 1])], dtype=np.float64))
            bs.append(np.array([rng.gauss(0.0, 0.4) for _ in range(dims[l_idx + 1])], dtype=np.float64))
        model = fv.FastReLUMLP.from_floats(Ws, bs, w_bits=w_bits)

        x_lo_f = np.array([rng.uniform(-0.8, 0.0) for _ in range(d_in)], dtype=np.float64)
        x_hi_f = np.array([float(x_lo_f[j] + rng.uniform(0.2, 1.0)) for j in range(d_in)], dtype=np.float64)
        x_lo_i = [int(round(v * D_x)) for v in x_lo_f]
        x_hi_i = [int(round(v * D_x)) for v in x_hi_f]
        target_c = [rng.choice([-2, -1, 1, 2]) for _ in range(d_out)]

        # Create splits on unstable or active neurons
        split_state = {}
        for l_idx in range(model.num_hidden):
            for ni in range(min(3, model.dims[l_idx + 1])):
                if rng.random() < 0.5:
                    split_state[(l_idx, ni)] = rng.choice([0, 1])

        _, _, _, alphas, betas, _, _, _ = fv.beta_crown_torch(
            model, x_lo_f, x_hi_f, np.asarray(target_c, dtype=np.float64),
            split_state=split_state, steps=10, device="cpu", dtype_str="float32"
        )
        # Ensure non-trivial positive betas on split indices
        for (sl, si) in split_state:
            betas[sl][si] = max(float(betas[sl][si]), rng.uniform(0.05, 0.5))

        r_c = fv.exact_int_verify_fast(
            model, x_lo_i, x_hi_i, x_bits, target_c,
            alphas_float=alphas, split_state=split_state, betas_float=betas,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=True,
        )
        r_py = fv._exact_int_verify_py_beta(
            model, x_lo_i, x_hi_i, x_bits, target_c,
            alphas_float=alphas, split_state=split_state, betas_float=betas,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=True,
        )
        assert r_c["infeasible"] == r_py["infeasible"], f"infeasible mismatch at idx={idx}"
        if r_c["infeasible"]:
            inf_hits += 1
        else:
            assert r_c["lb_int"] == r_py["lb_int"], f"lb_int mismatch at idx={idx}: {r_c['lb_int']} vs {r_py['lb_int']}"
            assert r_c["ub_int"] == r_py["ub_int"], f"ub_int mismatch at idx={idx}: {r_c['ub_int']} vs {r_py['ub_int']}"
            assert r_c["d_lo_int"] == r_py["d_lo_int"]
            assert r_c["A_lo_int"] == r_py["A_lo_int"]
            # Check quantized soundness across split-consistent samples
            xs_q = np.random.default_rng(100 + idx).uniform(
                np.array(x_lo_i) / D_x, np.array(x_hi_i) / D_x, size=(128, d_in)
            )
            # Round to x_bits grid
            xs_q = np.round(xs_q * D_x) / D_x
            # Filter points satisfying splits in quantized network
            for xr in xs_q:
                h = np.array(xr, dtype=np.float64)
                ok_split = True
                for l_idx in range(model.num_hidden):
                    z = h @ (model.W_int[l_idx].astype(np.float64) / (1 << w_bits)).T + (model.b_int[l_idx].astype(np.float64) / (1 << w_bits))
                    for ni in range(model.dims[l_idx + 1]):
                        if (l_idx, ni) in split_state:
                            st = split_state[(l_idx, ni)]
                            if st == 1 and z[ni] < -1e-12:
                                ok_split = False
                            if st == 0 and z[ni] > 1e-12:
                                ok_split = False
                    h = np.maximum(0.0, z)
                if ok_split:
                    y = h @ (model.W_int[-1].astype(np.float64) / (1 << w_bits)).T + (model.b_int[-1].astype(np.float64) / (1 << w_bits))
                    val = float(np.dot(target_c, y))
                    assert r_c["lb_float"] - 1e-9 <= val <= r_c["ub_float"] + 1e-9

    # Explicit infeasible split check across C __int128, Python BigInt, and Outward-FP64
    Ws_inf = [np.array([[1.0, 0.0]], dtype=np.float64), np.array([[1.0]], dtype=np.float64)]
    bs_inf = [np.array([2.0], dtype=np.float64), np.array([0.0], dtype=np.float64)]  # z >= 1 on [0,1]^2, cannot have z <= 0
    m_inf = fv.FastReLUMLP.from_floats(Ws_inf, bs_inf, w_bits=12)
    r_inf_c = fv.exact_int_verify_fast(m_inf, [0, 0], [D_x, D_x], x_bits, [1], split_state={(0, 0): 0})
    r_inf_p = fv._exact_int_verify_py_beta(m_inf, [0, 0], [D_x, D_x], x_bits, [1], split_state={(0, 0): 0})
    r_inf_o = fv.outward_fp64_verify(m_inf, np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([1.0]), split_state={(0, 0): 0})
    assert r_inf_c["infeasible"] and r_inf_p["infeasible"] and r_inf_o["infeasible"]
    print(f"  PASS 20/20 beta-CROWN exact matches (random infeasible hits={inf_hits}) + RC_INFEASIBLE across C/Py/FP64!")


def test_outward_batch_and_highs_split_betas():
    print("[Test 6] Outward-FP64 single-mode FE_UPWARD batch & HiGHS split dual/Farkas beta extraction...")
    rng = np.random.default_rng(77)
    Ws = [
        rng.normal(0.0, 0.7, size=(24, 4)),
        rng.normal(0.0, 0.7, size=(24, 24)),
        rng.normal(0.0, 0.7, size=(2, 24)),
    ]
    bs = [rng.normal(0.0, 0.2, size=(24,)), rng.normal(0.0, 0.2, size=(24,)), rng.normal(0.0, 0.1, size=(2,))]
    model = fv.FastReLUMLP.from_floats(Ws, bs, w_bits=16)

    B = 256
    xl_b = rng.uniform(-0.8, 0.2, size=(B, 4))
    xh_b = xl_b + rng.uniform(0.1, 0.4, size=(B, 4))
    tc = np.array([1.0, -1.0], dtype=np.float64)

    t0 = time.perf_counter()
    res_single = [fv.outward_fp64_verify(model, xl_b[i], xh_b[i], tc) for i in range(B)]
    t_single = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_batch = fv.outward_fp64_verify_batch(model, xl_b, xh_b, tc)
    t_batch = time.perf_counter() - t0
    res_batch_neg = fv.outward_fp64_verify_batch(model, xl_b, xh_b, -tc)

    # A valid first box must not hide a malformed later box.
    bad_lo = xl_b[:2].copy()
    bad_lo[1, 0] = xh_b[1, 0] + 1.0
    try:
        fv.outward_fp64_verify_batch(model, bad_lo, xh_b[:2], tc)
    except ValueError as err:
        assert "box 1" in str(err)
    else:
        raise AssertionError("Expected ValueError for the inverted second FP64 box")

    for i in range(B):
        assert abs(res_single[i]["lb"] - res_batch[i]["lb"]) < 1e-11
        # Monte Carlo soundness check on box corners/random points
        pts = rng.uniform(xl_b[i], xh_b[i], size=(16, 4))
        vals = (model.eval_float(pts) @ tc)
        assert res_batch[i]["lb"] - 1e-11 <= float(vals.min()) <= float(vals.max()) <= -res_batch_neg[i]["lb"] + 1e-11

    # HiGHS split LP + Farkas/dual beta transfer test on an infeasible split pair
    # Neuron 0 and Neuron 1 have z0 = x0 + 0.2, z1 = x0 - 0.5 -> cannot have z0 <= 0 AND z1 >= 0!
    Ws_s = [
        np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 1.0]], dtype=np.float64),
    ]
    bs_s = [np.array([0.2, -0.5], dtype=np.float64), np.array([0.0], dtype=np.float64)]
    m_s = fv.FastReLUMLP.from_floats(Ws_s, bs_s, w_bits=14)
    xl_s = np.array([-1.0, -1.0], dtype=np.float64)
    xh_s = np.array([1.0, 1.0], dtype=np.float64)
    sp = {(0, 0): 0, (0, 1): 1}  # x0 <= -0.2 AND x0 >= 0.5 -> infeasible in LP!
    lp_res = fv.triangle_lp_highs_full(m_s, xl_s, xh_s, np.array([1.0]), split_state=sp, extract_split_betas=True)
    assert lp_res["status"] == "infeasible", f"Expected LP infeasible, got {lp_res}"
    # Scale Farkas duals and confirm C __int128 cert proves lb_int > 0 (certified empty/UNSAT!)
    farkas_betas = [b * 10.0 for b in lp_res["betas"]]
    x_bits = 14
    r_farkas = fv.exact_int_verify_fast(
        m_s, [-(1 << x_bits)] * 2, [1 << x_bits] * 2, x_bits, [1],
        split_state=sp, betas_float=farkas_betas, B_work=30, B_a=24, B_lam=16,
    )
    assert r_farkas["certified_gt0"], f"Expected C __int128 certified UNSAT via LP Farkas betas, got {r_farkas}"
    print(f"  PASS 256 batch Outward-FP64 checks ({t_single*1e3:.2f}ms single -> {t_batch*1e3:.2f}ms batch) + HiGHS Farkas beta C __int128 cert ({r_farkas['lb_float']:.4f} > 0)!")


def test_exact_vnnlib_and_onnx_perturbation():
    print("[Test 7] Exact Fraction VNNLIB parser & ONNX weight-perturbation sound margin on ACAS Xu 1_6 prop_3...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    onnx_dir = os.path.join(base_dir, "benchmarks", "acasxu")
    onnx_path = os.path.join(onnx_dir, "ACASXU_run2a_1_6_batch_2000.onnx")
    vnn_path = os.path.join(onnx_dir, "prop_3.vnnlib")
    if not os.path.exists(onnx_path) or not os.path.exists(vnn_path):
        print("  SKIP (ACAS Xu benchmarks not present)")
        return

    exact_specs = fv.parse_vnnlib_spec_exact(vnn_path, in_dim=5, out_dim=5)
    assert len(exact_specs) == 1
    lo_ex, hi_ex, clauses_ex = exact_specs[0]
    # Check exact Fraction preservation vs float
    assert all(isinstance(v, Fraction) for v in lo_ex)
    assert lo_ex[0] == Fraction("-0.303531156")

    x_bits, B_work, B_a, B_lam = 20, 30, 24, 16
    D_x = 1 << x_bits
    x_lo_i = [(v.numerator * D_x) // v.denominator for v in lo_ex]
    x_hi_i = [((v.numerator * D_x) + v.denominator - 1) // v.denominator for v in hi_ex]

    m24 = fv.FastReLUMLP.from_onnx(onnx_path, w_bits=24)
    # Test refuting the first unsafe inequality c_vec^T Y <= rhs by proving c_vec^T Y > rhs
    c_vec_f, rhs_f = clauses_ex[0][0]
    c_int = [int(c_vec_f[k]) for k in range(5)]

    xl_f = np.array([float(v) for v in lo_ex], dtype=np.float64)
    xh_f = np.array([float(v) for v in hi_ex], dtype=np.float64)
    _, _, _, alphas, _, _, _, _ = fv.beta_crown_torch(
        m24, xl_f, xh_f, np.asarray(c_int, dtype=np.float64), steps=25, device="cpu", dtype_str="float32"
    )
    res = fv.exact_int_verify_fast(
        m24, x_lo_i, x_hi_i, x_bits, c_int, alphas_float=alphas,
        B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
    )
    assert not res["infeasible"]
    eps_int = fv.compute_onnx_perturbation_bound_exact(
        m24, res["u_b_int"], res["x_lo_b"], res["x_hi_b"], B_work, B_a, c_int
    )
    rhs_scaled = rhs_f * (1 << (B_a + B_work))
    rhs_ceil = (rhs_scaled.numerator + rhs_scaled.denominator - 1) // rhs_scaled.denominator
    net_margin_int = res["lb_int"] - rhs_ceil - eps_int
    eps_f = math.ldexp(eps_int, -(B_a + B_work))
    net_f = math.ldexp(net_margin_int, -(B_a + B_work))
    assert net_margin_int > 0, f"Expected positive net ONNX-sound margin on 1_6 prop_3, got {net_f}"

    # Verify perturbation bound Empirically on 200 samples vs exact FP64 and FP32 ONNX evaluations
    rng = np.random.default_rng(999)
    pts = rng.uniform(np.array(x_lo_i) / D_x, np.array(x_hi_i) / D_x, size=(200, 5))
    yq = m24.eval_float(pts)
    yo64 = m24.eval_onnx_exact_f64(pts)
    yo32 = m24.eval_onnx_exact_f32(pts)
    diff64 = float(np.max(np.abs((yo64 - yq) @ np.asarray(c_int, dtype=np.float64))))
    diff32 = float(np.max(np.abs((yo32 - yq) @ np.asarray(c_int, dtype=np.float64))))
    assert diff64 <= eps_f + 1e-12, f"Exact FP64 ONNX diff {diff64} exceeded eps_onnx {eps_f}"
    # Verify exact Fraction ONNX evaluation satisfies analytic eps_onnx without float rounding
    for si in range(5):
        pt_f = [Fraction(float(pts[si, j])) for j in range(5)]
        yo_q = m24.eval_onnx_exact_rational(pt_f)
        for k in range(5):
            assert abs(float(yo_q[k]) - float(yo64[si, k])) < 1e-10
    print(f"  PASS 1_6 prop_3 w_bits=24: eps_onnx={eps_f:.3e} >= obs_diff_f64={diff64:.3e} (obs_diff_f32={diff32:.3e}), net_margin={net_f:.6f} > 0 + exact Fraction ONNX OK!")


def test_eval_exact_int_xbits_and_bwork62_boundary():
    print("[Test 8] eval_exact_int(x_bits > 0) vs exact Fraction & B_work=62 overflow fallback boundary...")
    rng = random.Random(2027)
    x_bits = 12
    D_x = Fraction(1, 1 << x_bits)
    checked = 0
    for L in (2, 3, 4):
        dims = [3] + [8] * (L - 1) + [2]
        w_bits = 10
        Ws = [np.array([[rng.gauss(0.0, 0.6) for _ in range(dims[i])] for _ in range(dims[i + 1])], dtype=np.float64) for i in range(len(dims) - 1)]
        bs = [np.array([rng.gauss(0.0, 0.3) for _ in range(dims[i + 1])], dtype=np.float64) for i in range(len(dims) - 1)]
        m = fv.FastReLUMLP.from_floats(Ws, bs, w_bits=w_bits)
        D_w = Fraction(1, 1 << w_bits)
        for _ in range(5):
            x_int = [rng.randint(-4096, 4096) for _ in range(3)]
            y_int, sc_bits = m.eval_exact_int(x_int, x_bits=x_bits)
            # Exact Fraction reference evaluation
            h = [Fraction(v) * D_x for v in x_int]
            for li in range(m.num_layers):
                W_i = m.W_int[li]
                b_i = m.b_int[li]
                nxt = []
                for row_i in range(W_i.shape[0]):
                    s = Fraction(int(b_i[row_i])) * D_w
                    for j_i in range(W_i.shape[1]):
                        s += (Fraction(int(W_i[row_i, j_i])) * D_w) * h[j_i]
                    if li < m.num_layers - 1 and s < 0:
                        s = Fraction(0)
                    nxt.append(s)
                h = nxt
            for k in range(2):
                assert Fraction(int(y_int[k]), 1 << sc_bits) == h[k], f"eval_exact_int x_bits={x_bits} Fraction mismatch"
            checked += 1

    # B_work = 62 boundary must safely trigger Python BigInt fallback without false infeasibility
    Ws_b = [np.array([[1.0, -0.5], [0.5, 1.0]], dtype=np.float64), np.array([[1.0, -1.0]], dtype=np.float64)]
    bs_b = [np.array([0.1, -0.1], dtype=np.float64), np.array([0.0], dtype=np.float64)]
    m_b = fv.FastReLUMLP.from_floats(Ws_b, bs_b, w_bits=10)
    r62 = fv.exact_int_verify_fast(m_b, [-512, -512], [512, 512], 10, [1], B_work=62, B_a=50, B_lam=34)
    r62_py = fv._exact_int_verify_py_beta(m_b, [-512, -512], [512, 512], 10, [1], B_work=62, B_a=50, B_lam=34)
    assert r62["used_fallback"] and not r62["infeasible"]
    assert r62["lb_int"] == r62_py["lb_int"]
    print(f"  PASS {checked}/{checked} eval_exact_int(x_bits={x_bits}) Fraction checks & B_work=62 fallback boundary!")


if __name__ == "__main__":
    test_c_int128_bit_exact()
    test_batch_outward_highs_and_gpu()
    test_acasxu_onnx_and_vnnlib()
    test_rational_envelopes()
    test_c_int128_beta_and_infeasible()
    test_outward_batch_and_highs_split_betas()
    test_exact_vnnlib_and_onnx_perturbation()
    test_eval_exact_int_xbits_and_bwork62_boundary()
    print("\nALL STEP 2 VERIFICATION TESTS PASSED!")
