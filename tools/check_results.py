"""Check the saved paper results offline with Python 3.10+. No training or solver calls."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(stem):
    with (RESULTS / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def data(stem):
    return json.loads((RESULTS / (stem + ".json")).read_text(encoding="utf-8"))


def check(value, expected, label):
    if value != expected:
        raise ValueError(f"{label}: found {value}, expected {expected}")


def acas_index(records):
    by_key = {(int(r["idx"]), r["onnx"], r["vnnlib"]): r for r in records}
    check(len(records), 186, "input length")
    check({k[0] for k in by_key}, set(range(186)), "ACAS IDs")
    return by_key


def acas():
    gt = acas_index(rows("acasxu_vnncomp_ground_truth_186"))
    check(Counter(r["gt_status"] for r in gt.values()), {"UNSAT": 139, "SAT": 47}, "reference")
    ints = acas_index(data("exp_v1_supplemental_audit")["per_instance"])
    fps = acas_index(rows("exp_v1_acasxu_186"))
    ext = acas_index(rows("exp_v1_nnenum_186"))
    solved = []
    clocks = ["cpu_int128_s", "outward64_bab_s", "nnenum_s"]
    for label, arm, field, expected in [
        ("CPU integer", ints, "cpu_int128_status", (87, 41, 58)),
        ("CPU FP64", fps, "outward64_bab_status", (84, 41, 61)),
        ("nnenum", ext, "nnenum_status", (106, 42, 38)),
    ]:
        check(set(arm), set(gt), label + " instance keys")
        verdicts = {k: r[field].upper() for k, r in arm.items()}
        done = {k for k, v in verdicts.items() if v in ("SAT", "UNSAT")}
        errors = [k for k in done if verdicts[k] != gt[k]["gt_status"]]
        check(errors, [], label + " disagreements")
        counts = Counter(verdicts.values())
        result = (counts["UNSAT"], counts["SAT"], len(gt) - len(done))
        check(result, expected, label)
        print(label, "UNSAT, SAT, unresolved =", result, "reference disagreements =", len(errors))
        seconds = {k: float(r[clocks[len(solved)]]) for k, r in arm.items()}
        check([k for k in done if not 0 <= seconds[k] <= 5], [], label + " late solves")
        check({verdicts[k] for k in set(gt) - done}, {"TIMEOUT"}, label + " unresolved status")
        raw = math.fsum(seconds.values()) / len(gt)
        capped = math.fsum(seconds[k] if k in done else 5 for k in gt) / len(gt)
        print(f"  Mean recorded {raw:.4f} s, mean charging 5 s per timeout {capped:.4f} s, max {max(seconds.values()):.6f} s")
        solved.append(done)
    integer, fp64, nnenum = solved
    check([k for k in gt if ints[k]["outward64_bab_status"] != fps[k]["outward64_bab_status"]], [], "FP64 copies")
    check({k for k in gt if ints[k]["sat_rational_verified"] is True},
          {k for k in gt if ints[k]["cpu_int128_status"] == "SAT"}, "stored witness flags")
    for label, other, expected in [("FP64", fp64, (122, 6, 3, 55)), ("nnenum", nnenum, (120, 8, 28, 30))]:
        overlap = (len(integer & other), len(integer - other), len(other - integer), len(set(gt) - (integer | other)))
        check(overlap, expected, label + " overlap")
        print("CPU integer vs", label, "both, integer only, other only, neither =", overlap)


def branching(stats):
    runs = rows("exp_v3_multiseed_200")
    check(len(runs), 1000, "branching rows")
    strategies = ("countermodel_lifting", "fsb")
    pairs = [{r["instance_id"]: r for r in runs if r["strategy"] == s} for s in strategies]
    check([len(p) for p in pairs], [200, 200], "paired runs")
    check(set(pairs[0]), set(pairs[1]), "paired IDs")
    done = [{k for k, r in p.items() if r["solved"] == "True"} for p in pairs]
    common = done[0] & done[1]
    check((len(done[0]), len(done[1]), len(common)), (144, 144, 136), "solve counts")
    for subset, expected in [(set(pairs[0]), 9.0), (common, 35.4)]:
        times = [math.fsum(float(p[k]["time_s"]) for k in subset) for p in pairs]
        reduction = round(100 * (1 - times[0] / times[1]), 1)
        check(reduction, expected, "time reduction")
        print(f"Branching vs FSB on {len(subset)} networks: {times[0]:.3f} vs {times[1]:.3f} s, {reduction}% lower")

        if stats:
            from scipy.stats import wilcoxon
            for field in (["time_s", "par1_nodes"] if len(subset) == 200 else ["time_s"]):
                vecs = [[float(p[k][field]) for k in sorted(subset)] for p in pairs]
                result = wilcoxon(*vecs, zero_method="wilcox", alternative="two-sided")
                print(f"  Paired Wilcoxon {field}, n={len(subset)}, p={result.pvalue:.6g}")


def checks():
    unsafe = [r for r in rows("exp_v2_soundness_40") if r["is_unsafe"] == "True"]
    check(len(unsafe), 35, "unsafe cases")
    for field in ("fp_outward64", "fp_ours_int"):
        check({r[field] for r in unsafe}, {"False"}, field)
    print("False safety claims in 35 constructed unsafe cases: 0 per guarded checker")
    audit = data("exp_determinism_audit")
    profiles = list(audit["c_int128_profiles"].values())
    check([(r["cases_checked"], r["bit_mismatches_vs_O0"]) for r in profiles], [(41, 0)] * 4, "GCC profiles")
    fp = audit["outward_fp64_profiles"]
    ref = fp["fp64_O2_rounding_safe"]["acasxu_1_1_lb_f64"]
    fma = fp["fp64_O3_rounding_fma"]["acasxu_1_1_lb_f64"]
    gap = abs(ref - fma)
    check(gap / math.ulp(ref), 2.0, "ACAS ULP difference")
    print(f"ACAS 1_1 FP64 difference = {gap:.8g} ({gap / math.ulp(ref):g} ULPs)")
    z3 = rows("exp_v4_z3_comparison")
    check(len(z3), 25, "Z3 sample")
    for name, field, completed in [("Z3", "z3_status", 20), ("Z3+CROWN", "z3_ibp_status", 23)]:
        check(Counter(r[field].lower() for r in z3), {"unsat": completed, "timeout": 25 - completed}, name)
        check([r["query_id"] for r in z3 if r[field].lower() != "timeout" and r[field].upper() != r["ours_status"].upper()], [], name + " conflicts")
        print(f"{name}: {completed} completed, {25 - completed} timeouts, 0 conflicting completed verdicts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", action="store_true", help="also compute paired tests (requires SciPy)")
    args = parser.parse_args()
    acas()
    branching(args.stats)
    checks()
    print("Saved results agree with the reported counts checked here. No proof or solver was run.")
