"""
exp_v1_nnenum_and_groundtruth.py — Official VNN-COMP Ground-Truth Audit & nnenum 5s Parity Summary

Cross-validates all ACAS Xu verification arms against official VNN-COMP 2023 ground-truth
labels (cross-checked identically between `nnenum` and `alpha_beta_crown` official submissions,
zero disagreements across our 186 benchmark instances: 139 UNSAT + 47 SAT), integrates our
matched 5.0 s single-process `nnenum` workstation benchmark (`results/exp_v1_nnenum_186.csv`),
and diagnoses the 6 missed SAT instances under our 5.0 s BaB budget.
"""
# This comparison reads results/exp_v1_nnenum_186.csv from an earlier run.
import csv
import json
from pathlib import Path
import statistics
import urllib.request

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "benchmarks" / "acasxu"
RES = ROOT / "results"
GT_CSV = RES / "acasxu_vnncomp_ground_truth_186.csv"
NN_CSV = RES / "exp_v1_nnenum_186.csv"
V1_CSV = RES / "exp_v1_acasxu_186.csv"
SUPP_JSON = RES / "exp_v1_supplemental_audit.json"
OUT_JSON = RES / "exp_v1_external_and_gt.json"

URLS = {
    "vnncomp2023_nnenum": "https://raw.githubusercontent.com/VNN-COMP/vnncomp2023_results/main/nnenum/2023_acasxu/results.csv",
    "vnncomp2023_alpha_beta_crown": "https://raw.githubusercontent.com/VNN-COMP/vnncomp2023_results/main/alpha_beta_crown/2023_acasxu/results.csv",
}


def _fetch_vnncomp_map(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=15) as r:
        txt = r.read().decode("utf-8")
    out = {}
    for line in txt.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and parts[0] == "acasxu":
            key = (Path(parts[1]).name, Path(parts[2]).name)
            out[key] = parts[4].upper()
    return out


def load_or_build_ground_truth() -> dict:
    insts = []
    with open(BENCH / "acasxu_instances.csv", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                insts.append((idx, Path(parts[0]).name, Path(parts[1]).name))
    assert len(insts) == 186

    try:
        nn_gt = _fetch_vnncomp_map(URLS["vnncomp2023_nnenum"])
        ab_gt = _fetch_vnncomp_map(URLS["vnncomp2023_alpha_beta_crown"])
        rows = []
        gt_map = {}
        for idx, on, vn in insts:
            v1 = nn_gt[(on, vn)]
            v2 = ab_gt[(on, vn)]
            assert v1 == v2 and v1 in ("UNSAT", "SAT"), f"GT mismatch for {(on, vn)}: {v1} vs {v2}"
            gt_map[(on, vn)] = v1
            rows.append({"idx": idx, "onnx": on, "vnnlib": vn, "gt_status": v1, "source": "vnncomp2023_nnenum_and_abcrown"})
        with open(GT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["idx", "onnx", "vnnlib", "gt_status", "source"])
            w.writeheader()
            w.writerows(rows)
        print(f"Fetched & verified {len(rows)} official VNN-COMP 2023 ground-truth labels -> {GT_CSV}")
    except Exception as exc:
        if not GT_CSV.exists():
            raise RuntimeError(f"Could not fetch VNN-COMP GT ({exc}) and no cached {GT_CSV}")
        gt_map = {}
        with open(GT_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gt_map[(r["onnx"], r["vnnlib"])] = r["gt_status"]
        print(f"Loaded cached official ground truth ({len(gt_map)} entries) from {GT_CSV}")

    n_u = sum(1 for v in gt_map.values() if v == "UNSAT")
    n_s = sum(1 for v in gt_map.values() if v == "SAT")
    assert n_u == 139 and n_s == 47, f"Expected 139 UNSAT + 47 SAT, got {n_u} + {n_s}"
    return gt_map


def summarize_arm(records, gt_map):
    """
    records: list of dicts with keys (onnx, vnnlib, status, time_s, boxes_or_none)
    """
    assert len(records) == 186
    u_tp = s_tp = wrong = unk = box_cap = time_cap = 0
    all_t, solved_t = [], []
    by_prop = {}
    for rec in records:
        k = (rec["onnx"], rec["vnnlib"])
        gt = gt_map[k]
        st = rec["status"].upper()
        t = float(rec["time_s"])
        all_t.append(t)
        prop = rec["vnnlib"].replace(".vnnlib", "")
        bp = by_prop.setdefault(prop, {"n": 0, "gt_unsat": 0, "gt_sat": 0, "unsat": 0, "sat": 0, "unk": 0, "wrong": 0})
        bp["n"] += 1
        if gt == "UNSAT":
            bp["gt_unsat"] += 1
        else:
            bp["gt_sat"] += 1
        if st == "UNSAT":
            if gt == "UNSAT":
                u_tp += 1
            else:
                wrong += 1
                bp["wrong"] += 1
            bp["unsat"] += 1
            solved_t.append(t)
        elif st == "SAT":
            if gt == "SAT":
                s_tp += 1
            else:
                wrong += 1
                bp["wrong"] += 1
            bp["sat"] += 1
            solved_t.append(t)
        else:
            unk += 1
            bp["unk"] += 1
            bx = rec.get("boxes")
            if bx is not None and int(bx) >= 4096:
                box_cap += 1
            else:
                time_cap += 1

    return {
        "unsat_solved": u_tp,
        "unsat_gt": 139,
        "unsat_recall_pct": round(100.0 * u_tp / 139.0, 2),
        "sat_solved": s_tp,
        "sat_gt": 47,
        "sat_recall_pct": round(100.0 * s_tp / 47.0, 2),
        "total_solved": u_tp + s_tp,
        "unknown": unk,
        "wrong_vs_gt": wrong,
        "unknown_box_cap_4096": box_cap,
        "unknown_timeout": time_cap,
        "all_186_mean_s": round(sum(all_t) / 186.0, 4),
        "all_186_median_s": round(statistics.median(all_t), 4),
        "solved_only_mean_s": round(sum(solved_t) / len(solved_t), 4) if solved_t else 0.0,
        "solved_only_median_s": round(statistics.median(solved_t), 4) if solved_t else 0.0,
        "by_property": by_prop,
    }


def main():
    gt_map = load_or_build_ground_truth()
    v1_rows = list(csv.DictReader(V1_CSV.open(encoding="utf-8")))
    supp = json.loads(SUPP_JSON.read_text(encoding="utf-8"))
    nn_rows = list(csv.DictReader(NN_CSV.open(encoding="utf-8")))

    arms = {}
    # 1. External nnenum 1-proc 5.0 s baseline
    arms["nnenum_1proc_5s"] = summarize_arm([
        {"onnx": r["onnx"], "vnnlib": r["vnnlib"], "status": r["nnenum_status"], "time_s": float(r["nnenum_s"])}
        for r in nn_rows
    ], gt_map)

    # 2. CPU-matched ours_cpu_to_int128_bab
    arms["ours_cpu_to_int128_bab"] = summarize_arm([
        {"onnx": r["onnx"], "vnnlib": r["vnnlib"], "status": r["cpu_int128_status"], "time_s": float(r["cpu_int128_s"]), "boxes": r.get("cpu_int128_boxes")}
        for r in supp["per_instance"]
    ], gt_map)

    # 3. Exp V1 BaB and Root arms
    v1_specs = [
        ("ours_gpu_to_int128_bab", "ours_status", "ours_s", "ours_boxes"),
        ("outward_fp64_bab", "outward64_bab_status", "outward64_bab_s", "outward64_boxes"),
        ("outward_fp64_gpu_bab", "outward64_gpu_bab_status", "outward64_gpu_bab_s", "outward64_gpu_boxes"),
        ("ours_int128_root", "ours_root_status", "ours_root_s", None),
        ("outward_fp64_root", "outward64_root_status", "outward64_root_s", None),
        ("triangle_lp_highs_root", "triangle_lp_status", "triangle_lp_s", None),
        ("bf16_root", "bf16_status", "bf16_s", None),
        ("fp16_root", "fp16_status", "fp16_s", None),
        ("fp32_root", "fp32_status", "fp32_s", None),
    ]
    for name, sk, tk, bk in v1_specs:
        arms[name] = summarize_arm([
            {"onnx": r["onnx"], "vnnlib": r["vnnlib"], "status": r[sk], "time_s": float(r[tk]), "boxes": (r[bk] if bk else None)}
            for r in v1_rows
        ], gt_map)

    # 4. Missed SAT instance diagnostic & exact cross-arm comparison vs nnenum
    nn_by_k = {(r["onnx"], r["vnnlib"]): r for r in nn_rows}
    missed_sat = []
    for r in supp["per_instance"]:
        k = (r["onnx"], r["vnnlib"])
        if gt_map[k] == "SAT" and r["cpu_int128_status"].upper() != "SAT":
            nr = nn_by_k[k]
            missed_sat.append({
                "onnx": r["onnx"],
                "vnnlib": r["vnnlib"],
                "ours_cpu_status": r["cpu_int128_status"],
                "ours_cpu_s": float(r["cpu_int128_s"]),
                "ours_cpu_boxes": int(r["cpu_int128_boxes"]),
                "outward64_bab_status": r["outward64_bab_status"],
                "nnenum_status": nr["nnenum_status"],
                "nnenum_s": float(nr["nnenum_s"]),
                "nnenum_stars": int(nr["nnenum_stars"]),
            })

    # Head-to-head UNSAT & SAT agreement between nnenum_1proc_5s and ours_cpu_to_int128_bab
    both_solved = only_ours = only_nnenum = neither = 0
    for r in supp["per_instance"]:
        k = (r["onnx"], r["vnnlib"])
        o_ok = r["cpu_int128_status"].upper() in ("UNSAT", "SAT")
        n_ok = nn_by_k[k]["nnenum_status"].upper() in ("UNSAT", "SAT")
        if o_ok and n_ok:
            both_solved += 1
        elif o_ok:
            only_ours += 1
        elif n_ok:
            only_nnenum += 1
        else:
            neither += 1

    payload = {
        "benchmark": "Official VNN-COMP 2023 Ground-Truth Audit + nnenum 1.0.1 Matched 5.0s Baseline",
        "ground_truth": {"total": 186, "unsat": 139, "sat": 47, "sources": list(URLS.values())},
        "arms": arms,
        "head_to_head_vs_nnenum": {
            "both_solved": both_solved,
            "only_ours_cpu_solved": only_ours,
            "only_nnenum_solved": only_nnenum,
            "neither_solved": neither,
        },
        "missed_sat_analysis": missed_sat,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    for name in ["nnenum_1proc_5s", "ours_cpu_to_int128_bab", "outward_fp64_bab", "outward_fp64_gpu_bab", "ours_gpu_to_int128_bab"]:
        a = arms[name]
        print(f"  {name:24s}: {a['total_solved']:3d}/186 ({a['unsat_solved']:2d}/139 U, {a['sat_solved']:2d}/47 S, wrong={a['wrong_vs_gt']}), all_mean={a['all_186_mean_s']:.4f}s, med={a['all_186_median_s']:.4f}s, solved_mean={a['solved_only_mean_s']:.4f}s")
    print("  Head-to-head vs nnenum:", payload["head_to_head_vs_nnenum"])


if __name__ == "__main__":
    main()
