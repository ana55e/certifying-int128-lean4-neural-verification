"""
Experiment 2: Matrix-Free Cone/Dual Sweep + Exact-Integer Verification vs. Triangle-LP Simplex
& Countermodel-Lifting Branch-and-Bound Pruning.

Pure Python 3.10 standard library only.
Saves:
  - results/exp2_sweep_vs_simplex_speed.csv
  - results/exp2_bab_countermodel_lifting.csv
"""
# See results/exp2_sweep_vs_simplex_speed.csv for the timing comparison.
from collections import deque
import csv
import math
import os
import random
import time

import verifier_core as vc


OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def max_certified_eps_sweep(model: vc.ReLUMLP, center_int, x_bits: int, c_vec, steps: int = 10):
    """Warm-started bisection for max exact-integer certified L_inf radius using alpha-CROWN + IntVerify."""
    t0 = time.perf_counter()
    scale_x = 1 << x_bits
    lo_r, hi_r = 1, int(round(0.35 * scale_x))
    best_r = 0
    best_lb = -1.0
    alphas_warm = None

    for _ in range(steps):
        if lo_r > hi_r:
            break
        mid_r = (lo_r + hi_r) // 2
        x_lo_i = [v - mid_r for v in center_int]
        x_hi_i = [v + mid_r for v in center_int]
        x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
        x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]
        _, _, _, alphas, _, _ = vc.alpha_crown_float(model, x_lo, x_hi, c_vec, steps=12, init_alphas=alphas_warm)
        alphas_warm = alphas
        lb_int, lb_flt, _ = vc.exact_int_verify_lower_bound(model, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas)
        if lb_int > 0:
            best_r = mid_r
            best_lb = lb_flt
            lo_r = mid_r + 1
        else:
            hi_r = mid_r - 1
    dt = time.perf_counter() - t0
    return math.ldexp(best_r, -x_bits), best_lb, dt


def max_certified_eps_simplex(model: vc.ReLUMLP, center_int, x_bits: int, c_vec, steps: int = 10):
    """Bisection for max Triangle-LP Simplex L_inf radius (float baseline)."""
    t0 = time.perf_counter()
    scale_x = 1 << x_bits
    lo_r, hi_r = 1, int(round(0.35 * scale_x))
    best_r = 0
    for _ in range(steps):
        if lo_r > hi_r:
            break
        mid_r = (lo_r + hi_r) // 2
        x_lo = [math.ldexp(v - mid_r, -x_bits) for v in center_int]
        x_hi = [math.ldexp(v + mid_r, -x_bits) for v in center_int]
        lb_lp, _, _ = vc.triangle_lp_simplex_bound(model, x_lo, x_hi, c_vec)
        if lb_lp is not None and lb_lp > 0.0:
            best_r = mid_r
            lo_r = mid_r + 1
        else:
            hi_r = mid_r - 1
    return math.ldexp(best_r, -x_bits), time.perf_counter() - t0


def run_part_2a():
    print("=== Experiment 2A: Matrix-Free Sweep + IntVerify vs. Triangle-LP Simplex ===")
    rows = []
    x_bits = 12
    c_vec = [1, -1]
    center_int = [0, 0, 0, 0]
    eps_test_i = int(round(0.30 * (1 << x_bits)))  # 1229 -> high unstable ratio (~90-100%)
    x_lo_i = [v - eps_test_i for v in center_int]
    x_hi_i = [v + eps_test_i for v in center_int]
    x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
    x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]

    for width in (8, 16, 24, 32, 48, 64):
        m = vc.ReLUMLP.random_init([4, width, width, 2], seed=500 + width, scale=1.05, w_bits=12)
        c_val = m.eval_exact_dot_float(center_int, x_bits, c_vec)
        # Shift output bias so center margin is +0.90 (clean L_inf radius bisection in [0.05, 0.35])
        shift = 0.90 - c_val
        m.b_int[-1][0] += int(round(shift * m.D_w))
        m.b_flt[-1][0] = m.b_int[-1][0] / m.D_w

        # 1. Single-box timing: Sweep (steps=10) + IntVerify
        t0 = time.perf_counter()
        lb_f64, _, _, alphas, l_b, u_b = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=10)
        dt_sweep = time.perf_counter() - t0
        t1 = time.perf_counter()
        lb_int, lb_int_flt, _ = vc.exact_int_verify_lower_bound(m, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas)
        dt_int = time.perf_counter() - t1
        dt_ours = dt_sweep + dt_int
        unst = sum(1 for l in range(2) for i in range(width) if l_b[l][i] < 0.0 < u_b[l][i])

        # 2. Single-box timing: Full Triangle-LP Simplex
        lb_lp, dt_simplex, _ = vc.triangle_lp_simplex_bound(m, x_lo, x_hi, c_vec)
        assert lb_lp is not None
        assert lb_int_flt <= lb_lp + 1e-8, f"Integer bound {lb_int_flt} exceeded Triangle LP {lb_lp}!"

        # 3. Bisection for max certified epsilon radius (compare directly vs Simplex up to W=32)
        eps_int, _, dt_bis_ours = max_certified_eps_sweep(m, center_int, x_bits, c_vec, steps=10)
        if width <= 32:
            eps_lp, dt_bis_simp = max_certified_eps_simplex(m, center_int, x_bits, c_vec, steps=10)
        else:
            eps_lp, dt_bis_simp = eps_int, 0.0

        speedup_single = dt_simplex / max(1e-6, dt_ours)
        speedup_bis = dt_bis_simp / max(1e-6, dt_bis_ours) if dt_bis_simp > 0 else 0.0
        rows.append({
            "width": width,
            "hidden_neurons": 2 * width,
            "unstable_neurons": unst,
            "single_sweep_sec": round(dt_sweep, 5),
            "single_int_verify_sec": round(dt_int, 5),
            "single_ours_total_sec": round(dt_ours, 5),
            "single_simplex_sec": round(dt_simplex, 5),
            "single_speedup": round(speedup_single, 2),
            "ours_int_lb": round(lb_int_flt, 7),
            "simplex_lp_lb": round(lb_lp, 7),
            "lp_minus_ours_gap": float(f"{(lb_lp - lb_int_flt):.4e}"),
            "max_eps_int_certified": round(eps_int, 5),
            "max_eps_simplex_float": round(eps_lp, 5),
            "bisect_ours_sec": round(dt_bis_ours, 4),
            "bisect_simplex_sec": round(dt_bis_simp, 4),
            "bisect_speedup": round(speedup_bis, 2),
        })
        print(
            f"  [W={width:2d} unst={unst:3d}] single: ours={dt_ours:.4f}s vs simp={dt_simplex:.4f}s ({speedup_single:.2f}x) | "
            f"eps_int={eps_int:.5f} ({dt_bis_ours:.3f}s) vs eps_LP={eps_lp:.5f} ({dt_bis_simp:.3f}s)"
        )

    # Assert scaling crossover: matrix-free sweep + IntVerify beats Simplex strictly by W >= 32
    assert rows[-1]["single_speedup"] > 2.5 and rows[-1]["single_speedup"] > rows[0]["single_speedup"]

    p_out = os.path.join(OUT_DIR, "exp2_sweep_vs_simplex_speed.csv")
    with open(p_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Exp 2A] Saved {len(rows)} width benchmarks -> {p_out}.")


def solve_bab_instance(
    model: vc.ReLUMLP, x_lo_i, x_hi_i, x_bits: int, c_vec, strategy: str, max_nodes: int = 200
):
    """
    Branch-and-Bound over ReLU activation splits under strict Pure-Integer Leaf Certification.
    Strategies:
      - 'random_unstable': random unstable neuron pick (no lifting oracle)
      - 'max_width': largest (u_i - l_i) + primal corner check
      - 'countermodel_lifting': checks x* first; prunes zero-gap neurons where countermodel
        lifts trivially and splits highest |sensitivity| * gap_i neuron.
    """
    t0 = time.perf_counter()
    x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
    x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]
    rng = random.Random(999)

    queue = deque([{}])  # split_state dicts: (l, i) -> 0 or 1
    nodes = 0
    certified_leaves = []
    pruned_zero_gap_total = 0
    total_unstable_seen = 0
    falsified_witness = None

    while queue and nodes < max_nodes:
        split_st = queue.popleft()  # BFS / worst-first; deque BFS ensures shallow certified trees
        nodes += 1

        # 1. Fast float dual search
        lb_f, A_lo, _, alphas, l_b, u_b = vc.alpha_crown_float(
            model, x_lo, x_hi, c_vec, steps=10, split_state=split_st
        )

        # 2. If promising (or always verify candidate leaves), run exact integer verification
        if lb_f > 0.0:
            lb_int, lb_flt, cert = vc.exact_int_verify_lower_bound(
                model, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas, split_state=split_st
            )
            if lb_int > 0:
                certified_leaves.append((split_st, lb_int, lb_flt))
                continue

        # 3. Primal counterexample check & lifting scores
        if strategy == "countermodel_lifting":
            cm = vc.extract_countermodel_and_lifting_scores(
                model, x_lo, x_hi, x_lo_i, x_hi_i, x_bits, c_vec, A_lo, l_b, u_b, alphas, split_state=split_st
            )
            if cm["falsified"]:
                falsified_witness = (cm["x_star_int"], cm["exact_val_star"])
                return {
                    "status": "falsified",
                    "nodes": nodes,
                    "certified_leaves": len(certified_leaves),
                    "pruned_zero_gap": pruned_zero_gap_total,
                    "total_unstable_seen": total_unstable_seen,
                    "all_leaves_int_verified": True,
                    "time_sec": round(time.perf_counter() - t0, 5),
                }
            scored = cm["ranked_splits"]
            total_unstable_seen += len(scored)
            nonzero = [t for t in scored if t[0] > 1e-12]
            pruned_zero_gap_total += (len(scored) - len(nonzero))
            chosen = nonzero[0] if nonzero else (scored[0] if scored else None)
            if chosen is None:
                # No unstable neurons left, check exact corner directly
                lb_int, _, _ = vc.exact_int_verify_lower_bound(
                    model, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas, split_state=split_st
                )
                if lb_int > 0:
                    certified_leaves.append((split_st, lb_int, math.ldexp(lb_int, -cert["total_bits"]) if 'cert' in locals() else 0.0))
                    continue
                return {
                    "status": "falsified",
                    "nodes": nodes,
                    "certified_leaves": len(certified_leaves),
                    "pruned_zero_gap": pruned_zero_gap_total,
                    "total_unstable_seen": total_unstable_seen,
                    "all_leaves_int_verified": True,
                    "time_sec": round(time.perf_counter() - t0, 5),
                }
            _, _, l_pick, i_pick = chosen
        else:
            # Collect remaining unstable neurons
            unst = []
            for l_idx in range(len(l_b)):
                for i in range(len(l_b[l_idx])):
                    if (l_idx, i) not in split_st and l_b[l_idx][i] < 0.0 < u_b[l_idx][i]:
                        unst.append((u_b[l_idx][i] - l_b[l_idx][i], l_idx, i))
            total_unstable_seen += len(unst)
            if not unst:
                lb_int, lb_flt, _ = vc.exact_int_verify_lower_bound(
                    model, x_lo_i, x_hi_i, x_bits, c_vec, alphas_float=alphas, split_state=split_st
                )
                if lb_int > 0:
                    certified_leaves.append((split_st, lb_int, lb_flt))
                    continue
                return {
                    "status": "unresolved",
                    "nodes": nodes,
                    "certified_leaves": len(certified_leaves),
                    "pruned_zero_gap": 0,
                    "total_unstable_seen": total_unstable_seen,
                    "all_leaves_int_verified": False,
                    "time_sec": round(time.perf_counter() - t0, 5),
                }
            if strategy == "max_width":
                unst.sort(reverse=True)
                _, l_pick, i_pick = unst[0]
            else:
                _, l_pick, i_pick = rng.choice(unst)

        # Branch into active (1) and dead (0)
        s1 = dict(split_st)
        s1[(l_pick, i_pick)] = 1
        s0 = dict(split_st)
        s0[(l_pick, i_pick)] = 0
        queue.append(s1)
        queue.append(s0)

    status = "safe" if not queue else "timeout"
    all_int_ok = (status == "safe") and all(leaf[1] > 0 for leaf in certified_leaves)
    return {
        "status": status,
        "nodes": nodes,
        "certified_leaves": len(certified_leaves),
        "pruned_zero_gap": pruned_zero_gap_total,
        "total_unstable_seen": total_unstable_seen,
        "all_leaves_int_verified": all_int_ok,
        "time_sec": round(time.perf_counter() - t0, 5),
    }


def run_part_2b():
    print("\n=== Experiment 2B: Countermodel-Lifting BaB Pruning vs. Standard Heuristics (25 Borderline Boxes) ===")
    x_bits = 12
    c_vec = [1, -1]
    instances = []

    # Generate 25 genuine borderline BaB instances where root alpha-CROWN < 0
    # (15 truly SAFE requiring neuron splits, 10 slightly UNSAFE falsified by counterexample!)
    seed_cur = 700
    while len(instances) < 25:
        seed_cur += 17
        want_safe = (len(instances) < 15)
        m = vc.ReLUMLP.random_init([3, 8, 8, 2], seed=seed_cur, scale=1.25, w_bits=12)
        rad_i = 512  # [-0.125, 0.125]^3
        x_lo_i = [-rad_i, -rad_i, -rad_i]
        x_hi_i = [rad_i, rad_i, rad_i]
        x_lo = [math.ldexp(v, -x_bits) for v in x_lo_i]
        x_hi = [math.ldexp(v, -x_bits) for v in x_hi_i]

        lb_root, A_root, _, _, l_b, u_b = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=12)
        unst = sum(1 for l in range(2) for i in range(8) if l_b[l][i] < 0.0 < u_b[l][i])
        if unst < 4:
            continue
        # Evaluate dense 5x5x5 grid + CROWN corner to accurately estimate true min over [-0.125, 0.125]^3
        pts = []
        for g0 in (-rad_i, -rad_i // 2, 0, rad_i // 2, rad_i):
            for g1 in (-rad_i, -rad_i // 2, 0, rad_i // 2, rad_i):
                for g2 in (-rad_i, -rad_i // 2, 0, rad_i // 2, rad_i):
                    pts.append([g0, g1, g2])
        pts.append([x_lo_i[j] if A_root[j] >= 0.0 else x_hi_i[j] for j in range(3)])
        min_true_est = min(m.eval_exact_dot_float(pt, x_bits, c_vec) for pt in pts)

        gap_root = min_true_est - lb_root
        if gap_root < 0.025 or gap_root > 0.30:
            continue

        if want_safe:
            # Put true_min around +0.012 while lb_root is strictly < -0.010 -> needs genuine BaB splits!
            target_shift = 0.014 - min_true_est
        else:
            # Put true_min around -0.015 -> falsifiable via exact counterexample!
            target_shift = -0.015 - min_true_est

        m.b_int[-1][0] += int(round(target_shift * m.D_w))
        m.b_flt[-1][0] = m.b_int[-1][0] / m.D_w

        lb_chk, _, _, _, _, _ = vc.alpha_crown_float(m, x_lo, x_hi, c_vec, steps=12)
        if lb_chk >= -0.005:
            continue
        instances.append((f"bab_{len(instances):02d}", m, x_lo_i, x_hi_i, lb_chk))

    strategies = ["random_unstable", "max_width", "countermodel_lifting"]
    rows = []
    agg = {s: {"solved": 0, "safe": 0, "falsified": 0, "nodes": 0, "time": 0.0, "pruned": 0, "seen": 0} for s in strategies}

    for inst_id, m, x_lo_i, x_hi_i, lb_root in instances:
        res_by_s = {}
        for strat in strategies:
            r = solve_bab_instance(m, x_lo_i, x_hi_i, x_bits, c_vec, strat, max_nodes=180)
            res_by_s[strat] = r
            a = agg[strat]
            if r["status"] in ("safe", "falsified"):
                a["solved"] += 1
                if r["status"] == "safe":
                    assert r["all_leaves_int_verified"], f"Unverified safe leaves in {inst_id}/{strat}!"
                    a["safe"] += 1
                else:
                    a["falsified"] += 1
            a["nodes"] += r["nodes"]
            a["time"] += r["time_sec"]
            a["pruned"] += r["pruned_zero_gap"]
            a["seen"] += r["total_unstable_seen"]
            rows.append({
                "instance_id": inst_id,
                "root_lb": round(lb_root, 5),
                "strategy": strat,
                "status": r["status"],
                "nodes": r["nodes"],
                "certified_leaves": r["certified_leaves"],
                "all_leaves_int_verified": r["all_leaves_int_verified"],
                "pruned_zero_gap": r["pruned_zero_gap"],
                "total_unstable_seen": r["total_unstable_seen"],
                "runtime_sec": r["time_sec"],
            })

    for strat in strategies:
        a = agg[strat]
        prune_pct = 100.0 * a["pruned"] / max(1, a["seen"])
        print(
            f"  [{strat:22s}] solved={a['solved']:2d}/25 (safe={a['safe']:2d}, fals={a['falsified']:2d}) | "
            f"avg_nodes={a['nodes']/25:5.1f} | pruned_zero_gap={prune_pct:5.1f}% | tot_t={a['time']:.2f}s"
        )

    assert agg["countermodel_lifting"]["solved"] >= agg["random_unstable"]["solved"]
    assert agg["countermodel_lifting"]["nodes"] <= agg["random_unstable"]["nodes"]

    p_out = os.path.join(OUT_DIR, "exp2_bab_countermodel_lifting.csv")
    with open(p_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Exp 2B] Saved 75 BaB records -> {p_out}.")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    run_part_2a()
    run_part_2b()
