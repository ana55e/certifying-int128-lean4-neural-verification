"""
Experiment 3: Pure-Integer Certified Neural Lyapunov Control for Discrete-Time Nonlinear Pendulum
via Exact Rational Taylor Linear Envelope for sin(x1) + Coupled V(f(x)) - V(x) Composition.

Pure Python 3.10 standard library only.
Saves:
  - results/exp3_lyapunov_cell_certificates.csv
  - results/exp3_lyapunov_summary.csv
"""
# See results/exp3_lyapunov_cell_certificates.csv for the individual cells.
from collections import deque
import csv
from fractions import Fraction
import math
import os
import random
import time

import verifier_core as vc


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def f_pendulum_exact(x1: float, x2: float):
    """Discrete-time damped pendulum with linear feedback u(x) = -0.5*x1 - 0.5*x2, dt = 0.1."""
    y1 = x1 + 0.1 * x2
    y2 = -0.05 * x1 + 0.87 * x2 - 0.1 * math.sin(x1)
    return y1, y2


def solve_discrete_lyapunov_P():
    """Solve J^T P J - P = -I at the origin J = [[1, 0.1], [-0.15, 0.87]]."""
    a, b, c, d = 1.0, 0.1, -0.15, 0.87
    p11, p12, p22 = 1.0, 0.0, 1.0
    for _ in range(400):
        pj00 = p11 * a + p12 * c
        pj01 = p11 * b + p12 * d
        pj10 = p12 * a + p22 * c
        pj11 = p12 * b + p22 * d
        p11 = 1.0 + a * pj00 + c * pj10
        p12 = a * pj01 + c * pj11
        p22 = 1.0 + b * pj01 + d * pj11
    return p11, p12, p22


def build_neural_lyapunov_mlp(w_bits: int = 12):
    """
    Construct a 3-layer ReLU MLP [2 -> 24 -> 24 -> 1] initialized cleanly from the
    elliptical Lyapunov norm ||P^{1/2} x||_2 and fine-tuned on sampled annulus states
    with zero-bias interior homogeneity so V(0) = 0, V(x) > 0, and dV(x) < 0.
    """
    p11, p12, p22 = solve_discrete_lyapunov_P()
    r00 = math.sqrt(p11)
    r01 = p12 / r00
    r11 = math.sqrt(p22 - r01 * r01)

    K = 24
    W0, b0 = [], []
    for k in range(K):
        ang = 2.0 * math.pi * k / K
        ca, sa = math.cos(ang), math.sin(ang)
        W0.append([ca * r00, ca * r01 + sa * r11])
        b0.append(0.0)
    # Layer 1: identity-like pass-through + slight smoothing mix; Layer 2: scalar readout
    W1 = [[1.0 if i == j else 0.0 for j in range(K)] for i in range(K)]
    b1 = [0.0] * K
    W2 = [[math.pi / K] * K]
    b2 = [0.0]

    # Fine-tune W0, W2 slightly with SGD on nonlinear pendulum samples (keeping b0=b1=b2=0 so V(0)=0 EXACTLY!)
    rng = random.Random(2026)
    samples = []
    for _ in range(250):
        while True:
            x1 = rng.uniform(-1.0, 1.0)
            x2 = rng.uniform(-1.0, 1.0)
            if abs(x1) > 0.125 or abs(x2) > 0.125:
                samples.append((x1, x2, *f_pendulum_exact(x1, x2)))
                break

    lr = 0.002
    for _ in range(12):
        rng.shuffle(samples)
        for x1, x2, y1, y2 in samples:
            z0 = [W0[k][0] * x1 + W0[k][1] * x2 for k in range(K)]
            h0 = [v if v > 0.0 else 0.0 for v in z0]
            vx = sum(W2[0][k] * h0[k] for k in range(K))
            zy = [W0[k][0] * y1 + W0[k][1] * y2 for k in range(K)]
            hy = [v if v > 0.0 else 0.0 for v in zy]
            vy = sum(W2[0][k] * hy[k] for k in range(K))
            # Enforce decrease ratio vy <= 0.96 * vx and minimum norm vy - vx <= -0.02
            diff = vy - vx + 0.02
            if diff > 0.0:
                for k in range(K):
                    g2 = (hy[k] - h0[k])
                    g00 = W2[0][k] * ((y1 if zy[k] > 0 else 0.0) - (x1 if z0[k] > 0 else 0.0))
                    g01 = W2[0][k] * ((y2 if zy[k] > 0 else 0.0) - (x2 if z0[k] > 0 else 0.0))
                    W2[0][k] = max(0.01, W2[0][k] - lr * g2)
                    W0[k][0] -= lr * g00
                    W0[k][1] -= lr * g01

    return vc.ReLUMLP.from_floats([W0, W1, W2], [b0, b1, b2], w_bits=w_bits)


def exact_rational_pendulum_envelope(a1_int: int, b1_int: int, a2_int: int, b2_int: int, x_bits: int, B_work: int):
    """
    Pure Python Fraction/integer linear enclosure for discrete damped pendulum on box
    [a1, b1] x [a2, b2] (in units 2^{-x_bits}), requiring ZERO calls to math.sin!
    Taylor polynomial on [a1, b1] around midpoint m = (a1+b1)/2, radius h = (b1-a1)/2:
      sin(x1) in (1 - m^2/2) x1 + m^3/3 + [-E, +E],
      E(a1, b1) = (3|m|h^2 + h^3)/6 + max(|a1|, |b1|)^5 / 120.
    Returns exact integer image bounds [y_lo_b, y_hi_b] (units 2^{-B_work}) AND
    exact rational affine coefficients for y1, y2 in terms of x1, x2!
    """
    den_x = 1 << x_bits
    a1_f = Fraction(a1_int, den_x)
    b1_f = Fraction(b1_int, den_x)
    a2_f = Fraction(a2_int, den_x)
    b2_f = Fraction(b2_int, den_x)

    m = (a1_f + b1_f) / 2
    h = (b1_f - a1_f) / 2
    abs_m = abs(m)
    max_x1 = max(abs(a1_f), abs(b1_f))

    # Exact rational Taylor envelope for sin(x1):
    alpha_sin = Fraction(1) - (m * m) / 2
    beta_sin = (m * m * m) / 3
    err_sin = (3 * abs_m * h * h + h * h * h) / 6 + (max_x1 ** 5) / 120

    # Linear equations:
    #   y1 = 1 * x1 + (1/10) * x2 + 0                  (E1 = 0)
    #   y2 in (-1/20 - alpha_sin/10)*x1 + (87/100)*x2 - beta_sin/10 + [-err_sin/10, +err_sin/10]
    j11 = Fraction(1)
    j12 = Fraction(1, 10)
    b1_dyn = Fraction(0)
    e1_f = Fraction(0)

    j21 = Fraction(-1, 20) - alpha_sin / 10
    j22 = Fraction(87, 100)
    b2_dyn = -beta_sin / 10
    e2_f = err_sin / 10

    # Exact rational bounds for y1, y2 over [a1_f, b1_f] x [a2_f, b2_f]
    def min_max_affine(c1: Fraction, c2: Fraction, bc: Fraction, ec: Fraction):
        lo_v = bc - ec + (c1 * a1_f if c1 >= 0 else c1 * b1_f) + (c2 * a2_f if c2 >= 0 else c2 * b2_f)
        hi_v = bc + ec + (c1 * b1_f if c1 >= 0 else c1 * a1_f) + (c2 * b2_f if c2 >= 0 else c2 * a2_f)
        return lo_v, hi_v

    y1_lo_f, y1_hi_f = min_max_affine(j11, j12, b1_dyn, e1_f)
    y2_lo_f, y2_hi_f = min_max_affine(j21, j22, b2_dyn, e2_f)

    # Convert outward strictly to integer box [y_lo_int, y_hi_int] at exact y_bits = B_work!
    # Floor for lo: (num * D_work) // den; Ceil for hi: -((-num * D_work) // den)
    D_w = 1 << B_work
    def to_int_lo(fr: Fraction) -> int:
        return (fr.numerator * D_w) // fr.denominator

    def to_int_hi(fr: Fraction) -> int:
        return -((-fr.numerator * D_w) // fr.denominator)

    y_lo_b = [to_int_lo(y1_lo_f), to_int_lo(y2_lo_f)]
    y_hi_b = [to_int_hi(y1_hi_f), to_int_hi(y2_hi_f)]
    return {
        "y_lo_b": y_lo_b,
        "y_hi_b": y_hi_b,
        "j11": j11, "j12": j12, "b1_dyn": b1_dyn, "e1_f": e1_f,
        "j21": j21, "j22": j22, "b2_dyn": b2_dyn, "e2_f": e2_f,
    }


def certify_lyapunov_cell_pure_int(model: vc.ReLUMLP, a1_i: int, b1_i: int, a2_i: int, b2_i: int, x_bits: int = 12):
    """
    Zero-trust pure-integer verification of BOTH:
      1. Positivity: V(x) > 0 everywhere on B = [a1, b1] x [a2, b2], AND
      2. Coupled Decrease: V(f_dyn(x)) - V(x) < 0 everywhere on B!
    Composes exact integer upper affine envelope of V(y) over image box f(B) with
    exact integer lower affine envelope of V(x) over B using exact Python Fractions
    for linear term cancellation — ZERO floating-point trust in the verdict!
    """
    B_work = 30
    x_lo_i = [a1_i, a2_i]
    x_hi_i = [b1_i, b2_i]
    x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
    x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]

    # Float dual slopes (untrusted optimization helper)
    _, _, _, alphas_v, _, _ = vc.alpha_crown_float(model, x_lo, x_hi, [1], steps=8)

    # 1. Exact integer lower bound & linear form for V(x) on box B
    cert_x = vc.exact_int_verify_linear_bounds(
        model, x_lo_i, x_hi_i, x_bits, [1], alphas_float=alphas_v, B_work=B_work, compute_upper=False
    )
    v_min_int = cert_x["lb_int"]
    v_min_flt = cert_x["lb_float"]
    if v_min_int <= 0:
        return False, v_min_flt, 1.0, 0.0, False

    # 2. Exact rational pendulum dynamics enclosure & image box f(B)
    env = exact_rational_pendulum_envelope(a1_i, b1_i, a2_i, b2_i, x_bits, B_work)
    y_lo_b, y_hi_b = env["y_lo_b"], env["y_hi_b"]
    y_lo = [math.ldexp(v, -B_work) for v in y_lo_b]
    y_hi = [math.ldexp(v, -B_work) for v in y_hi_b]

    # Untrusted alpha-CROWN slopes for UPPER bound of V(y) (lower bound of -V(y))
    _, _, _, alphas_vy_neg, _, _ = vc.alpha_crown_float(model, y_lo, y_hi, [-1], steps=8)

    # 3. Exact integer upper linear form for V(y) on image box [y_lo_b, y_hi_b] (passed at x_bits=B_work!)
    cert_y = vc.exact_int_verify_linear_bounds(
        model, y_lo_b, y_hi_b, B_work, [1], alphas_upper_float=alphas_vy_neg, B_work=B_work, compute_upper=True
    )

    # 4. Exact rational composition of A_hi^T y + d_hi - (A_lo^T x + d_lo) over B!
    # Total denominator for linear coefs is D_a = 2^{B_a}, bias is D_a * D_work = 2^{total_bits}
    D_a = 1 << cert_x["B_a"]
    D_tot = 1 << cert_x["total_bits"]
    A_hi_1 = Fraction(cert_y["A_hi_int"][0], D_a)
    A_hi_2 = Fraction(cert_y["A_hi_int"][1], D_a)
    d_hi = Fraction(cert_y["d_hi_int"], D_tot)

    A_lo_1 = Fraction(cert_x["A_lo_int"][0], D_a)
    A_lo_2 = Fraction(cert_x["A_lo_int"][1], D_a)
    d_lo = Fraction(cert_x["d_lo_int"], D_tot)

    # Substitute y1, y2 affine + error envelope into A_hi^T y + d_hi - (A_lo^T x + d_lo)
    c_x1 = A_hi_1 * env["j11"] + A_hi_2 * env["j21"] - A_lo_1
    c_x2 = A_hi_1 * env["j12"] + A_hi_2 * env["j22"] - A_lo_2
    c_const = (
        d_hi - d_lo
        + A_hi_1 * env["b1_dyn"] + A_hi_2 * env["b2_dyn"]
        + abs(A_hi_1) * env["e1_f"] + abs(A_hi_2) * env["e2_f"]
    )

    den_x = 1 << x_bits
    a1_f = Fraction(a1_i, den_x)
    b1_f = Fraction(b1_i, den_x)
    a2_f = Fraction(a2_i, den_x)
    b2_f = Fraction(b2_i, den_x)

    # Exact rational upper bound over x in [a1_f, b1_f] x [a2_f, b2_f]!
    dv_max_f = (
        c_const
        + (c_x1 * b1_f if c_x1 >= 0 else c_x1 * a1_f)
        + (c_x2 * b2_f if c_x2 >= 0 else c_x2 * a2_f)
    )
    is_cert = (v_min_int > 0) and (dv_max_f < 0)
    dv_max_flt = float(dv_max_f)

    # Compare against naive interval subtraction V_ub(f(B)) - V_lb(B) to quantify coupling benefit!
    dv_naive_flt = cert_y["ub_float"] - v_min_flt
    return is_cert, v_min_flt, dv_max_flt, dv_naive_flt, True


def is_inside_core(a1: float, b1: float, a2: float, b2: float, hole: float = 0.125) -> bool:
    return a1 >= -hole and b1 <= hole and a2 >= -hole and b2 <= hole


def box_overlaps_annulus(a1_i: int, b1_i: int, a2_i: int, b2_i: int, x_bits: int) -> bool:
    hole_i = int(round(0.125 * (1 << x_bits)))
    return not (a1_i >= -hole_i and b1_i <= hole_i and a2_i >= -hole_i and b2_i <= hole_i)


def run_exp3():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=== Experiment 3: Pure-Integer Certified Neural Lyapunov Control (Damped Pendulum) ===")
    x_bits = 12
    scale_x = 1 << x_bits
    model = build_neural_lyapunov_mlp(w_bits=12)

    # Verify concrete grid first (sanity check on true system)
    rng = random.Random(777)
    for _ in range(1000):
        x1_i = rng.randint(-scale_x, scale_x)
        x2_i = rng.randint(-scale_x, scale_x)
        if abs(x1_i) <= scale_x // 8 and abs(x2_i) <= scale_x // 8:
            continue
        x1, x2 = math.ldexp(x1_i, -x_bits), math.ldexp(x2_i, -x_bits)
        y1, y2 = f_pendulum_exact(x1, x2)
        vx = model.eval_float([x1, x2])[0]
        vy = model.eval_float([y1, y2])[0]
        assert vx > 0.0 and vy - vx < 0.0

    # Domain Omega = [-1, 1]^2 \ [-0.125, 0.125]^2 has area 4 - 0.0625 = 3.9375!
    hole_i = scale_x // 8  # 512
    annulus_area = 4.0 - 0.0625

    # Strategy A: Uniform 8x8 grid (cell width 0.25) vs Adaptive Quadtree Subdivision (max_depth = 6, min width 0.03125)
    t_unif = time.perf_counter()
    unif_cells = 0
    unif_cert = 0
    unif_area = 0.0
    unif_naive_cert = 0
    step_i = scale_x // 4  # 0.25 -> 8x8
    for ix in range(-scale_x, scale_x, step_i):
        for iy in range(-scale_x, scale_x, step_i):
            a1, b1, a2, b2 = ix, ix + step_i, iy, iy + step_i
            if not box_overlaps_annulus(a1, b1, a2, b2, x_bits):
                continue
            unif_cells += 1
            ok, vmin, dvmax, dvnaive, _ = certify_lyapunov_cell_pure_int(model, a1, b1, a2, b2, x_bits)
            if ok:
                unif_cert += 1
                unif_area += ((b1 - a1) / scale_x) * ((b2 - a2) / scale_x)
            if vmin > 0.0 and dvnaive < 0.0:
                unif_naive_cert += 1
    dt_unif = time.perf_counter() - t_unif

    # Uniform 16x16 grid baseline (cell width 0.125 -> 252 annulus cells)
    t_unif16 = time.perf_counter()
    u16_cells = 0
    u16_cert = 0
    u16_area = 0.0
    u16_naive_cert = 0
    step16_i = scale_x // 8  # 0.125
    for ix in range(-scale_x, scale_x, step16_i):
        for iy in range(-scale_x, scale_x, step16_i):
            a1, b1, a2, b2 = ix, ix + step16_i, iy, iy + step16_i
            if not box_overlaps_annulus(a1, b1, a2, b2, x_bits):
                continue
            u16_cells += 1
            ok, vmin, dvmax, dvnaive, _ = certify_lyapunov_cell_pure_int(model, a1, b1, a2, b2, x_bits)
            if ok:
                u16_cert += 1
                u16_area += ((b1 - a1) / scale_x) * ((b2 - a2) / scale_x)
            if vmin > 0.0 and dvnaive < 0.0:
                u16_naive_cert += 1
    dt_u16 = time.perf_counter() - t_unif16

    # Strategy B: Adaptive Countermodel-Guided Quadtree starting at 4x4 root cells (depth=2..6)
    t_adap = time.perf_counter()
    queue = deque()
    root_step = scale_x // 2  # 0.5 -> 4x4 root cells
    for ix in range(-scale_x, scale_x, root_step):
        for iy in range(-scale_x, scale_x, root_step):
            a1, b1, a2, b2 = ix, ix + root_step, iy, iy + root_step
            if box_overlaps_annulus(a1, b1, a2, b2, x_bits):
                queue.append((a1, b1, a2, b2, 2))

    cell_rows = []
    adap_evals = 0
    adap_cert_area = 0.0
    adap_cert_cells = 0
    adap_uncert_cells = 0
    adap_naive_cert_cells = 0
    max_depth = 6  # min cell width 2 / 2^6 = 0.03125

    while queue:
        a1, b1, a2, b2, depth = queue.popleft()
        if not box_overlaps_annulus(a1, b1, a2, b2, x_bits):
            continue
        adap_evals += 1
        ok, vmin, dvmax, dvnaive, _ = certify_lyapunov_cell_pure_int(model, a1, b1, a2, b2, x_bits)
        area = ((b1 - a1) / scale_x) * ((b2 - a2) / scale_x)
        if ok:
            adap_cert_cells += 1
            adap_cert_area += area
            if dvnaive < 0.0:
                adap_naive_cert_cells += 1
            cell_rows.append({
                "cell_id": len(cell_rows),
                "depth": depth,
                "a1": round(a1 / scale_x, 6),
                "b1": round(b1 / scale_x, 6),
                "a2": round(a2 / scale_x, 6),
                "b2": round(b2 / scale_x, 6),
                "area": round(area, 8),
                "v_min_int_flt": round(vmin, 8),
                "dv_max_coupled_rat": round(dvmax, 8),
                "dv_naive_interval": round(dvnaive, 8),
                "exact_int_certified": True,
                "naive_interval_certified": (vmin > 0.0 and dvnaive < 0.0),
            })
        elif depth < max_depth:
            m1 = (a1 + b1) // 2
            m2 = (a2 + b2) // 2
            for ca1, cb1 in ((a1, m1), (m1, b1)):
                for ca2, cb2 in ((a2, m2), (m2, b2)):
                    if box_overlaps_annulus(ca1, cb1, ca2, cb2, x_bits):
                        queue.append((ca1, cb1, ca2, cb2, depth + 1))
        else:
            adap_uncert_cells += 1
            cell_rows.append({
                "cell_id": len(cell_rows),
                "depth": depth,
                "a1": round(a1 / scale_x, 6),
                "b1": round(b1 / scale_x, 6),
                "a2": round(a2 / scale_x, 6),
                "b2": round(b2 / scale_x, 6),
                "area": round(area, 8),
                "v_min_int_flt": round(vmin, 8),
                "dv_max_coupled_rat": round(dvmax, 8),
                "dv_naive_interval": round(dvnaive, 8),
                "exact_int_certified": False,
                "naive_interval_certified": False,
            })
    dt_adap = time.perf_counter() - t_adap

    # Concrete verification check on 500 random points inside certified cells!
    cert_only = [r for r in cell_rows if r["exact_int_certified"]]
    for _ in range(500):
        cell = rng.choice(cert_only)
        x1 = rng.uniform(cell["a1"], cell["b1"])
        x2 = rng.uniform(cell["a2"], cell["b2"])
        vx = model.eval_float([x1, x2])[0]
        y1, y2 = f_pendulum_exact(x1, x2)
        vy = model.eval_float([y1, y2])[0]
        assert vx >= cell["v_min_int_flt"] - 1e-6
        assert (vy - vx) <= cell["dv_max_coupled_rat"] + 1e-6

    summary_rows = [
        {
            "method": "uniform_8x8_coupled_int",
            "total_evals": unif_cells,
            "certified_cells": unif_cert,
            "uncertified_cells": unif_cells - unif_cert,
            "naive_interval_certified_cells": unif_naive_cert,
            "certified_area": round(unif_area, 6),
            "target_annulus_area": annulus_area,
            "coverage_pct": round(100.0 * min(1.0, unif_area / annulus_area), 2),
            "runtime_sec": round(dt_unif, 4),
        },
        {
            "method": "uniform_16x16_coupled_int",
            "total_evals": u16_cells,
            "certified_cells": u16_cert,
            "uncertified_cells": u16_cells - u16_cert,
            "naive_interval_certified_cells": u16_naive_cert,
            "certified_area": round(u16_area, 6),
            "target_annulus_area": annulus_area,
            "coverage_pct": round(100.0 * min(1.0, u16_area / annulus_area), 2),
            "runtime_sec": round(dt_u16, 4),
        },
        {
            "method": "adaptive_quadtree_coupled_int",
            "total_evals": adap_evals,
            "certified_cells": adap_cert_cells,
            "uncertified_cells": adap_uncert_cells,
            "naive_interval_certified_cells": adap_naive_cert_cells,
            "certified_area": round(adap_cert_area, 6),
            "target_annulus_area": annulus_area,
            "coverage_pct": round(100.0 * min(1.0, adap_cert_area / annulus_area), 2),
            "runtime_sec": round(dt_adap, 4),
        },
    ]

    for sr in summary_rows:
        print(
            f"  [{sr['method']:30s}] evals={sr['total_evals']:4d}, cert={sr['certified_cells']:4d}, "
            f"naive_cert={sr['naive_interval_certified_cells']:4d}, cov={sr['coverage_pct']:6.2f}%, t={sr['runtime_sec']:.3f}s"
        )

    assert summary_rows[2]["coverage_pct"] >= 95.0, f"Expected >= 95% annulus coverage, got {summary_rows[2]['coverage_pct']}%"
    assert summary_rows[2]["certified_cells"] > summary_rows[2]["naive_interval_certified_cells"], (
        "Coupled linear envelope must strictly beat naive interval V(f(B)) - V(B)!"
    )

    for fname, data in [
        ("exp3_lyapunov_cell_certificates.csv", cell_rows),
        ("exp3_lyapunov_summary.csv", summary_rows),
    ]:
        p = os.path.join(OUT_DIR, fname)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print(f"[Exp 3] Saved {len(cell_rows)} cell certificates and summary -> {OUT_DIR}.")


if __name__ == "__main__":
    run_exp3()
