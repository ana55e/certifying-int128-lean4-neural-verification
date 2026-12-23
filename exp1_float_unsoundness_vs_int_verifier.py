"""
Experiment 1: Floating-Point Soundness Audit vs. Zero-Trust Pure-Integer Verifier
& Depth/Width Scaling Overhead + Lean 4 Certificate Export.

Pure Python 3.10 standard library only.
Saves:
  - results/exp1_soundness_audit.csv
  - results/exp1_scaling_overhead.csv
  - results/sample_certified_margin.lean
"""
# See results/exp1_soundness_audit.csv for the recorded verdicts.
import csv
import math
import os
import random
import time

import verifier_core as vc


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def train_2d_boundary_mlp(seed: int = 123):
    """Train a 2 -> 16 -> 16 -> 2 ReLU MLP on a smooth curved classification boundary, then quantize cleanly."""
    rng = random.Random(seed)
    dims = [2, 16, 16, 2]
    W_flt, b_flt = [], []
    for l_idx in range(len(dims) - 1):
        d_in, d_out = dims[l_idx], dims[l_idx + 1]
        std = math.sqrt(2.0 / d_in)
        W_flt.append([[rng.gauss(0.0, std) for _ in range(d_in)] for _ in range(d_out)])
        b_flt.append([rng.gauss(0.0, 0.1) for _ in range(d_out)])

    # Generate 240 training points classifying r^2 + 0.25*sin(2*x1) > 0.72
    pts = []
    for _ in range(240):
        x1 = rng.uniform(-1.5, 1.5)
        x2 = rng.uniform(-1.5, 1.5)
        y = 1 if (x1 * x1 + 0.5 * x2 * x2 + 0.25 * math.sin(2.0 * x1) > 0.72) else 0
        pts.append(([x1, x2], y))

    lr = 0.03
    for epoch in range(45):
        rng.shuffle(pts)
        for x, target_cls in pts:
            # Forward pass
            hs = [x]
            zs = []
            h = x
            for l_idx in range(3):
                W, b = W_flt[l_idx], b_flt[l_idx]
                z = [sum(W[i][j] * h[j] for j in range(len(h))) + b[i] for i in range(len(W))]
                zs.append(z)
                h = [v if v > 0.0 else 0.0 for v in z] if l_idx < 2 else z
                hs.append(h)

            # Hinge loss on margin m = out[target] - out[other] >= 0.4
            margin = h[target_cls] - h[1 - target_cls]
            if margin >= 0.4:
                continue
            grad_h = [0.0, 0.0]
            grad_h[target_cls] = -1.0
            grad_h[1 - target_cls] = 1.0

            for l_idx in range(2, -1, -1):
                W, b = W_flt[l_idx], b_flt[l_idx]
                h_prev = hs[l_idx]
                grad_prev = [0.0] * len(h_prev)
                for i in range(len(W)):
                    g = grad_h[i]
                    if g == 0.0:
                        continue
                    b[i] -= lr * g
                    for j in range(len(h_prev)):
                        grad_prev[j] += g * W[i][j]
                        W[i][j] -= lr * g * h_prev[j]
                if l_idx > 0:
                    z_prev = zs[l_idx - 1]
                    grad_h = [grad_prev[j] if z_prev[j] > 0.0 else 0.0 for j in range(len(z_prev))]

    return vc.ReLUMLP.from_floats(W_flt, b_flt, w_bits=12)


def make_borderline_unsafe_trained_box(model: vc.ReLUMLP, seed: int, x_bits: int = 14):
    """
    Find a tiny box anchored at a decision-boundary crossing where an exact
    grid corner has slight negative margin (-0.012 <= exact_val < -0.0002),
    stress-testing float16/bfloat16 cancellation against exact integer checks.
    """
    rng = random.Random(seed)
    c_vec = [1, -1]
    scale_x = 1 << x_bits
    for _ in range(1500):
        c1 = rng.uniform(-1.3, 1.3)
        c2 = rng.uniform(-1.3, 1.3)
        c2_int = int(round(c2 * scale_x))
        lo_i = int(round((c1 - 0.35) * scale_x))
        hi_i = int(round((c1 + 0.35) * scale_x))
        v_lo = model.eval_exact_dot_float([lo_i, c2_int], x_bits, c_vec)
        v_hi = model.eval_exact_dot_float([hi_i, c2_int], x_bits, c_vec)
        if v_lo * v_hi >= 0.0:
            continue
        if v_lo > 0.0:
            lo_i, hi_i = hi_i, lo_i
        # Exact integer grid bisection until adjacent grid points straddle -0.001
        while abs(hi_i - lo_i) > 1:
            mid_i = (lo_i + hi_i) // 2 if hi_i > lo_i else (lo_i + hi_i + 1) // 2
            vm = model.eval_exact_dot_float([mid_i, c2_int], x_bits, c_vec)
            if vm < -0.0002:
                lo_i = mid_i
            else:
                hi_i = mid_i
        exact_m = model.eval_exact_dot_float([lo_i, c2_int], x_bits, c_vec)
        if -0.020 <= exact_m < -0.0002:
            step = 2 if lo_i < hi_i else -2
            p1_a, p1_b = min(lo_i, lo_i + step), max(lo_i, lo_i + step)
            x_lo_int = [p1_a, c2_int - 2]
            x_hi_int = [p1_b, c2_int + 2]
            return x_lo_int, x_hi_int, [lo_i, c2_int], exact_m
    raise RuntimeError("Could not locate borderline boundary box")


def make_ill_conditioned_instance(seed: int, want_unsafe: bool = True, x_bits: int = 14):
    """
    Construct a 3-layer ReLU MLP with large internal weights (~60-180) and near-cancelling
    output bias so true minimum on a unit box is tiny negative (if unsafe) or positive (if safe).
    Mimics realistic quantized / ill-conditioned ReLU layers where naive float loses bits!
    """
    rng = random.Random(seed)
    m = vc.ReLUMLP.random_init([3, 12, 12, 2], seed=seed, scale=18.0, w_bits=12)
    scale_shift = x_bits - 12
    x_lo_int = [rng.randint(-1024, 512) << scale_shift for _ in range(3)]
    rad = 256 << scale_shift  # radius = 0.0625
    x_hi_int = [v + rad for v in x_lo_int]
    x_lo = [math.ldexp(v, -x_bits) for v in x_lo_int]
    x_hi = [math.ldexp(v, -x_bits) for v in x_hi_int]
    c_vec = [1, -1]

    # Use float64 aCROWN + primal corner check to shift exact integer bias b_last[0]
    lb_ac, A_ac, _, alphas, _, _ = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=20)
    x_star_int = [x_lo_int[j] if A_ac[j] >= 0.0 else x_hi_int[j] for j in range(3)]
    exact_star = m.eval_exact_dot_float(x_star_int, x_bits, c_vec)

    if want_unsafe:
        # Shift output bias b_int[-1][0] so true exact_star is slightly negative (~ -0.004 to -0.025)
        desired = -rng.uniform(0.003, 0.020)
        shift_flt = desired - exact_star
        m.b_int[-1][0] += int(round(shift_flt * m.D_w))
        inv_dw = 1.0 / m.D_w
        m.b_flt[-1][0] = m.b_int[-1][0] * inv_dw
        true_val = m.eval_exact_dot_float(x_star_int, x_bits, c_vec)
        assert true_val < 0.0
        return m, x_lo_int, x_hi_int, x_star_int, true_val
    else:
        # Safe instance: shift so certified float64 CROWN LB is slightly positive (~ +0.02..+0.08)
        desired = rng.uniform(0.025, 0.08)
        shift_flt = desired - lb_ac
        m.b_int[-1][0] += int(round(shift_flt * m.D_w))
        inv_dw = 1.0 / m.D_w
        m.b_flt[-1][0] = m.b_int[-1][0] * inv_dw
        true_val = m.eval_exact_dot_float(x_star_int, x_bits, c_vec)
        return m, x_lo_int, x_hi_int, x_star_int, true_val


def run_part_1a():
    print("=== Experiment 1A: Float Precision Soundness Audit vs. Zero-Trust Pure-Integer Verifier ===")
    trained = train_2d_boundary_mlp(seed=123)
    # Increase output scale of trained MLP moderately (~20x) to reflect realistic logit scale while keeping exact boundary
    for i in range(len(trained.W_int[-1])):
        for j in range(len(trained.W_int[-1][i])):
            trained.W_int[-1][i][j] *= 24
            trained.W_flt[-1][i][j] *= 24.0
        trained.b_int[-1][i] *= 24
        trained.b_flt[-1][i] *= 24.0

    x_bits = 14
    c_vec = [1, -1]
    instances = []

    # 10 trained borderline unsafe instances
    for idx in range(10):
        x_lo_i, x_hi_i, p_i, true_v = make_borderline_unsafe_trained_box(trained, seed=1000 + idx * 17, x_bits=x_bits)
        instances.append(("trained_unsafe", f"tr_unsafe_{idx}", trained, x_lo_i, x_hi_i, p_i, true_v))

    # 10 ill-conditioned large-weight unsafe instances
    for idx in range(10):
        m, x_lo_i, x_hi_i, x_star_i, true_v = make_ill_conditioned_instance(seed=2000 + idx * 31, want_unsafe=True, x_bits=x_bits)
        instances.append(("ill_cond_unsafe", f"ic_unsafe_{idx}", m, x_lo_i, x_hi_i, x_star_i, true_v))

    # 10 genuinely safe margin instances (5 trained + 5 ill-conditioned)
    scale_x = 1 << x_bits
    rng = random.Random(555)
    safe_tr = 0
    while safe_tr < 5:
        c1 = rng.uniform(-1.3, 1.3)
        c2 = rng.uniform(-1.3, 1.3)
        x_lo_i = [int(round((c1 - 0.04) * scale_x)), int(round((c2 - 0.04) * scale_x))]
        x_hi_i = [int(round((c1 + 0.04) * scale_x)), int(round((c2 + 0.04) * scale_x))]
        lb, _, _, alphas, _, _ = vc.alpha_crown_float(
            trained, [math.ldexp(v, -x_bits) for v in x_lo_i], [math.ldexp(v, -x_bits) for v in x_hi_i], c_vec, steps=15
        )
        if lb > 0.15:
            p_i = [(x_lo_i[0] + x_hi_i[0]) // 2, (x_lo_i[1] + x_hi_i[1]) // 2]
            true_v = trained.eval_exact_dot_float(p_i, x_bits, c_vec)
            instances.append(("trained_safe", f"tr_safe_{safe_tr}", trained, x_lo_i, x_hi_i, p_i, true_v))
            safe_tr += 1

    for idx in range(5):
        m, x_lo_i, x_hi_i, x_star_i, true_v = make_ill_conditioned_instance(seed=3000 + idx * 29, want_unsafe=False, x_bits=x_bits)
        instances.append(("ill_cond_safe", f"ic_safe_{idx}", m, x_lo_i, x_hi_i, x_star_i, true_v))

    rows = []
    fp_counts = {"bfloat16": 0, "float16": 0, "noisy_float32": 0, "float64": 0, "exact_int": 0}
    tp_counts = {"bfloat16": 0, "float16": 0, "noisy_float32": 0, "float64": 0, "exact_int": 0}

    sample_lean_exported = False
    for kind, inst_id, m, x_lo_i, x_hi_i, x_adv_i, true_v in instances:
        x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
        x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]
        is_unsafe = ("unsafe" in kind)

        # Reduced & full precision float verifiers (CROWN / alpha-CROWN)
        lb_bf16, _, _, _, _ = vc.crown_float(m, x_lo, x_hi, c_vec, prec="bfloat16", seed=1)
        lb_f16, _, _, _, _ = vc.crown_float(m, x_lo, x_hi, c_vec, prec="float16", seed=1)
        lb_nf32, _, _, _, _ = vc.crown_float(m, x_lo, x_hi, c_vec, prec="noisy_float32", seed=7)
        lb_f64, _, _, alphas, _, _ = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=18)

        # Pure-integer zero-trust verifier
        t0 = time.perf_counter()
        lb_int, lb_int_flt, cert = vc.exact_int_verify_lower_bound(m, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas)
        dt_int = time.perf_counter() - t0

        # Strict mathematical soundness assertion!
        if is_unsafe:
            assert true_v < 0.0, "Unsafe instance missing negative counterexample"
            assert lb_int <= 0 and lb_int_flt <= true_v + 1e-12, f"INTEGER VERIFIER SOUNDNESS FAILURE on {inst_id}!"
            if lb_bf16 > 0.0:
                fp_counts["bfloat16"] += 1
            if lb_f16 > 0.0:
                fp_counts["float16"] += 1
            if lb_nf32 > 0.0:
                fp_counts["noisy_float32"] += 1
            if lb_f64 > 0.0:
                fp_counts["float64"] += 1
            if lb_int > 0:
                fp_counts["exact_int"] += 1
        else:
            if lb_bf16 > 0.0:
                tp_counts["bfloat16"] += 1
            if lb_f16 > 0.0:
                tp_counts["float16"] += 1
            if lb_nf32 > 0.0:
                tp_counts["noisy_float32"] += 1
            if lb_f64 > 0.0:
                tp_counts["float64"] += 1
            if lb_int > 0:
                tp_counts["exact_int"] += 1
            if not sample_lean_exported and kind == "trained_safe" and cert["certified_gt0"]:
                lean_path = os.path.join(OUT_DIR, "sample_certified_margin.lean")
                vc.export_lean4_certificate(lean_path, inst_id, m, x_lo_i, x_hi_i, x_bits, c_vec, cert)
                sample_lean_exported = True

        # Quantization gap vs float64 alpha-CROWN
        gap_int_vs_f64 = abs(lb_f64 - lb_int_flt)

        rows.append({
            "instance_id": inst_id,
            "kind": kind,
            "is_unsafe": is_unsafe,
            "exact_witness_val": round(true_v, 8),
            "lb_bfloat16": round(lb_bf16, 8),
            "lb_float16": round(lb_f16, 8),
            "lb_noisy_float32": round(lb_nf32, 8),
            "lb_float64_acrown": round(lb_f64, 8),
            "lb_exact_int_flt": round(lb_int_flt, 8),
            "lb_exact_int_raw": lb_int,
            "gap_f64_minus_int": float(f"{(lb_f64 - lb_int_flt):.4e}"),
            "fp_bfloat16": (is_unsafe and lb_bf16 > 0.0),
            "fp_float16": (is_unsafe and lb_f16 > 0.0),
            "fp_noisy_float32": (is_unsafe and lb_nf32 > 0.0),
            "fp_exact_int": (is_unsafe and lb_int > 0),
            "int_verify_time_sec": round(dt_int, 5),
        })

    print(f"  Unsafe instances (N=20): false positives -> bfloat16={fp_counts['bfloat16']}, "
          f"float16={fp_counts['float16']}, noisy_f32={fp_counts['noisy_float32']}, "
          f"f64={fp_counts['float64']}, EXACT_INT={fp_counts['exact_int']}")
    print(f"  Safe instances   (N=10): certified safe  -> bfloat16={tp_counts['bfloat16']}, "
          f"float16={tp_counts['float16']}, noisy_f32={tp_counts['noisy_float32']}, "
          f"f64={tp_counts['float64']}, EXACT_INT={tp_counts['exact_int']}")
    assert fp_counts["exact_int"] == 0, "Exact integer verifier must have ZERO false positives!"
    assert fp_counts["bfloat16"] >= 3 or fp_counts["float16"] >= 2, (
        f"Expected reduced-precision floats to exhibit clear false positives: {fp_counts}"
    )
    assert tp_counts["exact_int"] == tp_counts["float64"] == 10, "Integer verifier must match float64 true positives!"

    p_out = os.path.join(OUT_DIR, "exp1_soundness_audit.csv")
    with open(p_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Exp 1A] Saved 30 soundness audit instances + Lean 4 certificate to {OUT_DIR}.")


def run_part_1b():
    print("\n=== Experiment 1B: Depth/Width Pure-Integer Verification Overhead Benchmark ===")
    rows = []
    x_bits = 12
    x_lo_i = [-256, -256, -256, -256]
    x_hi_i = [256, 256, 256, 256]
    x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
    x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]
    c_vec = [1, -1]
    rng = random.Random(42)

    for depth in (2, 3, 4):
        for width in (16, 32, 64):
            dims = [4] + [width] * (depth - 1) + [2]
            m = vc.ReLUMLP.random_init(dims, seed=100 * depth + width, scale=1.1, w_bits=12)

            t0 = time.perf_counter()
            lb_f64, _, _, alphas, _, _ = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=15)
            dt_flt = time.perf_counter() - t0

            t1 = time.perf_counter()
            lb_int, lb_int_flt, cert = vc.exact_int_verify_lower_bound(
                m, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas
            )
            dt_int = time.perf_counter() - t1

            # Verify concrete points stay strictly above exact integer lower bound
            for _ in range(50):
                xi = [rng.randint(x_lo_i[j], x_hi_i[j]) for j in range(4)]
                assert m.eval_exact_dot_float(xi, x_bits, c_vec) >= lb_int_flt - 1e-12

            unstable = sum(
                1 for l in range(len(cert["l_b_int"])) for i in range(len(cert["l_b_int"][l]))
                if cert["l_b_int"][l][i] < 0 < cert["u_b_int"][l][i]
            )
            gap = lb_f64 - lb_int_flt
            assert 0.0 <= gap + 1e-12 and gap < 1e-4, f"Tightness gap exceeded threshold: {gap}"

            rows.append({
                "depth_layers": depth,
                "width": width,
                "total_hidden_neurons": (depth - 1) * width,
                "unstable_neurons": unstable,
                "float64_acrown_lb": round(lb_f64, 8),
                "exact_int_lb": round(lb_int_flt, 8),
                "quantization_gap": float(f"{gap:.4e}"),
                "float_sweep_sec": round(dt_flt, 5),
                "int_verify_sec": round(dt_int, 5),
                "int_over_float_ratio": round(dt_int / max(1e-6, dt_flt), 3),
            })
            print(
                f"  [L={depth}, W={width:2d}] unstable={unstable:3d}, gap={gap:.2e}, "
                f"flt={dt_flt:.4f}s, int={dt_int:.4f}s (ratio={dt_int/max(1e-6,dt_flt):.2f}x)"
            )

    p_out = os.path.join(OUT_DIR, "exp1_scaling_overhead.csv")
    with open(p_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Exp 1B] Saved 9 depth/width scaling rows -> {p_out}.")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    run_part_1a()
    run_part_1b()
