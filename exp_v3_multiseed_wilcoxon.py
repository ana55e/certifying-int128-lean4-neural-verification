"""
exp_v3_multiseed_wilcoxon.py — 5-Seed (200-MLP) Statistical ReLU BaB Ablation + Wilcoxon Signed-Rank Test

Runs 5 disjoint cohorts of 40 borderline [4, 16, 16, 2] ReLU MLPs (25 PGD-estimated SAFE +
15 UNSAFE per seed = 200 total instances) across all 5 branching rules from exp_v3_fair_bab_ablation.py,
and computes paired two-sided Wilcoxon signed-rank tests (PAR-1 nodes and runtime) alongside
per-seed mean +/- std summaries.

Saves:
  - results/exp_v3_multiseed_200.csv (1,000 runs)
  - results/exp_v3_multiseed_wilcoxon.json
"""
# See results/exp_v3_multiseed_200.csv for the paired observations.
import concurrent.futures
import csv
import json
import math
import statistics
import time
from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon
import torch

import fast_verifier as fv
import control_train_utils as ctu
import exp_v3_fair_bab_ablation as ev3


BASE_SEEDS = [5000, 30000, 55000, 80000, 105000]
STRATEGIES = ["random_unstable", "max_width", "babsr", "fsb", "countermodel_lifting"]


def generate_40_instances_seeded(base_seed: int, cohort_idx: int):
    x_bits = 12
    c_vec_int = [1, -1]
    c_vec = np.array(c_vec_int, dtype=np.float64)
    rad_i = 512  # [-0.125, 0.125]^4
    x_lo_i = [-rad_i] * 4
    x_hi_i = [rad_i] * 4
    x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
    x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)

    instances = []
    seed = base_seed
    while len(instances) < 40:
        seed += 23
        want_safe = (len(instances) < 25)
        m = ev3.make_random_mlp([4, 16, 16, 2], seed=seed, scale=1.20, w_bits=12)
        lb_root, _, _, _, _, l_b, u_b, inf_r = fv.beta_crown_torch(
            m, x_lo, x_hi, c_vec, steps=12, dtype_str="float32", device="cpu"
        )
        if inf_r:
            continue
        unst = sum(1 for l in range(2) for i in range(16) if l_b[l][i] < 0.0 < u_b[l][i])
        if unst < 6:
            continue

        min_est = ev3._est_true_min_pgd(m, x_lo, x_hi, seed=seed)
        gap_root = min_est - lb_root
        if gap_root < 0.025 or gap_root > 0.25:
            continue

        W_flt = [w.copy() for w in m.W_flt]
        b_flt = [b.copy() for b in m.b_flt]
        target_min = 0.020 if want_safe else -0.010
        b_flt[-1][0] += (target_min - min_est)
        m2 = fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=12)

        lb_chk, _, _, _, _, _, _, _ = fv.beta_crown_torch(
            m2, x_lo, x_hi, c_vec, steps=12, dtype_str="float32", device="cpu"
        )
        if lb_chk >= -0.005:
            continue
        instances.append((f"s{cohort_idx}_i{len(instances):02d}", "safe" if want_safe else "unsafe", m2, x_lo_i, x_hi_i, lb_chk))
    return instances


def run_single_cohort(args):
    cohort_idx, base_seed = args
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    t0 = time.perf_counter()
    instances = generate_40_instances_seeded(base_seed, cohort_idx)
    x_bits = 12
    c_vec_int = [1, -1]
    rows = []
    for inst_id, truth, m, xlo_i, xhi_i, lb_root in instances:
        for strat in STRATEGIES:
            res = ev3.solve_bab_fair(m, xlo_i, xhi_i, x_bits, c_vec_int, strat, max_nodes=180, timeout_s=6.0)
            solved = res["status"] in ("safe", "falsified")
            par1_nodes = res["nodes"] if solved else 180
            rows.append({
                "cohort": cohort_idx,
                "base_seed": base_seed,
                "instance_id": inst_id,
                "ground_truth_est": truth,
                "root_lb": round(lb_root, 6),
                "strategy": strat,
                "status": res["status"],
                "solved": solved,
                "nodes": res["nodes"],
                "par1_nodes": par1_nodes,
                "certified_leaves": res["certified_leaves"],
                "infeasible_leaves": res["infeasible_leaves"],
                "zero_slack_candidates": res["zero_slack_candidates"],
                "total_unstable": res["total_unstable"],
                "time_s": res["time_s"],
            })
    return cohort_idx, round(time.perf_counter() - t0, 2), rows


def _paired_wilcoxon(ours_vals: List[float], base_vals: List[float]) -> dict:
    a = np.asarray(ours_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b  # negative means ours < base (better nodes or time)
    wins = int(np.sum(diff < -1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff > 1e-12))
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        stat, p_two = 0.0, 1.0
    else:
        w = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        stat, p_two = float(w.statistic), float(w.pvalue)
    return {
        "n": len(ours_vals),
        "n_nonzero": int(len(nz)),
        "wins_ours_lt_base": wins,
        "ties": ties,
        "losses_ours_gt_base": losses,
        "median_diff_ours_minus_base": round(float(np.median(diff)), 5),
        "mean_diff_ours_minus_base": round(float(np.mean(diff)), 5),
        "wilcoxon_stat": stat,
        "p_value_two_sided": p_two,
        "significant_0_05": bool(p_two < 0.05),
    }


def main():
    ctu.ensure_dirs()
    t_all = time.perf_counter()
    print("=" * 78)
    print("EXP V3 MULTI-SEED STATISTICAL AUDIT (5 SEEDS x 40 = 200 [4,16,16,2] MLPs)")
    print("=" * 78)

    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(BASE_SEEDS)) as ex:
        for cohort_idx, elapsed, c_rows in ex.map(run_single_cohort, list(enumerate(BASE_SEEDS))):
            print(f"  Cohort {cohort_idx} (base_seed={BASE_SEEDS[cohort_idx]}) finished in {elapsed}s ({len(c_rows)} runs)")
            all_rows.extend(c_rows)

    all_rows.sort(key=lambda r: (r["cohort"], r["instance_id"], STRATEGIES.index(r["strategy"])))

    by_strat_inst: Dict[str, Dict[str, dict]] = {s: {} for s in STRATEGIES}
    for r in all_rows:
        assert r["status"] != "unresolved_empty", f"Unexpected unresolved_empty: {r}"
        by_strat_inst[r["strategy"]][r["instance_id"]] = r

    fsb_safe_ids = {iid for iid, rr in by_strat_inst["fsb"].items() if rr["status"] == "safe"}
    inst_ids = sorted(by_strat_inst[STRATEGIES[0]].keys())
    safe_est_ids = [iid for iid in inst_ids if by_strat_inst[STRATEGIES[0]][iid]["ground_truth_est"] == "safe"]

    summary = {
        "arch": [4, 16, 16, 2],
        "num_cohorts": len(BASE_SEEDS),
        "base_seeds": BASE_SEEDS,
        "instances_per_cohort": 40,
        "total_instances": len(inst_ids),
        "safe_estimated_total": len(safe_est_ids),
        "unsafe_estimated_total": len(inst_ids) - len(safe_est_ids),
        "max_nodes": 180,
        "timeout_s": 6.0,
        "wall_time_s": round(time.perf_counter() - t_all, 2),
        "strategies": {},
        "wilcoxon_countermodel_lifting_vs": {},
    }

    for strat in STRATEGIES:
        s_map = by_strat_inst[strat]
        s_rows = [s_map[iid] for iid in inst_ids]
        per_seed = []
        for c_idx in range(len(BASE_SEEDS)):
            c_sub = [r for r in s_rows if r["cohort"] == c_idx]
            per_seed.append({
                "cohort": c_idx,
                "base_seed": BASE_SEEDS[c_idx],
                "solved": sum(1 for r in c_sub if r["solved"]),
                "safe": sum(1 for r in c_sub if r["status"] == "safe"),
                "falsified": sum(1 for r in c_sub if r["status"] == "falsified"),
                "par1_nodes": round(sum(r["par1_nodes"] for r in c_sub) / len(c_sub), 2),
                "total_time_s": round(sum(r["time_s"] for r in c_sub), 3),
            })

        solved_tot = sum(1 for r in s_rows if r["solved"])
        safe_tot = sum(1 for r in s_rows if r["status"] == "safe")
        fals_tot = sum(1 for r in s_rows if r["status"] == "falsified")
        my_safe = {iid for iid, rr in s_map.items() if rr["status"] == "safe"}
        common_fsb = sorted(my_safe & fsb_safe_ids)
        zs_tot = sum(r["zero_slack_candidates"] for r in s_rows)
        un_tot = sum(r["total_unstable"] for r in s_rows)

        summary["strategies"][strat] = {
            "solved_total": solved_tot,
            "safe_total": safe_tot,
            "falsified_total": fals_tot,
            "solved_per_seed_mean": round(statistics.mean(p["solved"] for p in per_seed), 2),
            "solved_per_seed_std": round(statistics.stdev(p["solved"] for p in per_seed), 2),
            "safe_per_seed_mean": round(statistics.mean(p["safe"] for p in per_seed), 2),
            "safe_per_seed_std": round(statistics.stdev(p["safe"] for p in per_seed), 2),
            "par1_nodes_mean": round(statistics.mean(r["par1_nodes"] for r in s_rows), 2),
            "par1_nodes_per_seed_std": round(statistics.stdev(p["par1_nodes"] for p in per_seed), 2),
            "avg_nodes_all": round(statistics.mean(r["nodes"] for r in s_rows), 2),
            "avg_nodes_solved_only": round(statistics.mean(r["nodes"] for r in s_rows if r["solved"]), 2),
            "common_with_fsb_safe_n": len(common_fsb),
            "avg_nodes_common_with_fsb_safe": round(
                statistics.mean(s_map[iid]["nodes"] for iid in common_fsb), 2
            ) if common_fsb else None,
            "avg_time_s": round(statistics.mean(r["time_s"] for r in s_rows), 4),
            "total_time_s": round(sum(r["time_s"] for r in s_rows), 3),
            "zero_slack_candidates_pct": round(100.0 * zs_tot / max(1, un_tot), 2),
            "per_seed": per_seed,
        }

    ours_map = by_strat_inst["countermodel_lifting"]
    for base in [s for s in STRATEGIES if s != "countermodel_lifting"]:
        b_map = by_strat_inst[base]
        summary["wilcoxon_countermodel_lifting_vs"][base] = {
            "all_200_par1_nodes": _paired_wilcoxon(
                [ours_map[i]["par1_nodes"] for i in inst_ids],
                [b_map[i]["par1_nodes"] for i in inst_ids],
            ),
            "all_200_time_s": _paired_wilcoxon(
                [ours_map[i]["time_s"] for i in inst_ids],
                [b_map[i]["time_s"] for i in inst_ids],
            ),
            "safe_est_125_par1_nodes": _paired_wilcoxon(
                [ours_map[i]["par1_nodes"] for i in safe_est_ids],
                [b_map[i]["par1_nodes"] for i in safe_est_ids],
            ),
            "safe_est_125_time_s": _paired_wilcoxon(
                [ours_map[i]["time_s"] for i in safe_est_ids],
                [b_map[i]["time_s"] for i in safe_est_ids],
            ),
        }

    p_csv = ctu.RESULTS_DIR / "exp_v3_multiseed_200.csv"
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    p_json = ctu.RESULTS_DIR / "exp_v3_multiseed_wilcoxon.json"
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- 5-Seed Summary (N=200) ---")
    for s in STRATEGIES:
        st = summary["strategies"][s]
        print(f"  {s:22s}: solved={st['solved_total']}/200 (safe={st['safe_total']}/125), "
              f"PAR1={st['par1_nodes_mean']}, tot_t={st['total_time_s']}s")
    print("\n--- Paired Two-Sided Wilcoxon (countermodel_lifting vs FSB) ---")
    print(json.dumps(summary["wilcoxon_countermodel_lifting_vs"]["fsb"], indent=2))
    print(f"\nSaved {p_csv} and {p_json}.")


if __name__ == "__main__":
    main()
