"""
generate_paper_figures.py — Publication Vector PDF + 300-DPI PNG Figures

Reads verified experiment CSV/JSON outputs from `results/` and writes both vector
PDF (for LaTeX inclusion) and 300-DPI PNG (for preview/Markdown) for all 6 figures:
  0. fig0_architecture_pipeline.{pdf,png}
  1. fig1_soundness_and_bitwidth.{pdf,png}
  2. fig2_acasxu_cactus_and_throughput.{pdf,png}
  3. fig3_2d_lyapunov_and_cbf.{pdf,png}
  4. fig4_highdim_4d_6d_control.{pdf,png}
  5. fig5_bab_and_z3_comparison.{pdf,png}
"""
# See figures/README.md for the PDF and PNG file pairs.
import ast
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
try:
    import fontTools.ttLib.tables.otBase as _ot_base
    _ot_base.have_uharfbuzz = False
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
BENCH_LEAN = ROOT / "lean_verifier" / "CertVerifier" / "Benchmarks"


def _save_both(fig, stem: str):
    for ext in ("pdf", "png"):
        out = FIG / f"{stem}.{ext}"
        if ext == "pdf":
            fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
        else:
            fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {out}")
    plt.close(fig)


def _eval_lean_dyadic_mlp_grid(lean_common_path: Path, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Evaluate `def modelV : DyadicMLP` from a Lean Common.lean file on a 2D meshgrid."""
    txt = lean_common_path.read_text(encoding="utf-8")
    m = re.search(r"def\s+modelV\s*:\s*DyadicMLP\s*:=\s*\{", txt)
    assert m is not None, f"Missing modelV in {lean_common_path}"
    depth = 0
    end_idx = m.end() - 1
    for i in range(m.end() - 1, len(txt)):
        if txt[i] == "{":
            depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    body = txt[m.end() : end_idx]
    wb = int(re.search(r"wBits\s*:=\s*(\d+)", body).group(1))
    D_w = float(1 << wb)
    layers_m = re.search(r"layers\s*:=\s*\[(.*)\]", body, re.S)
    blocks = re.findall(
        r"\{\s*weights\s*:=\s*(\[\[.*?\]\]),\s*biases\s*:=\s*(\[.*?\])\s*\}",
        layers_m.group(1),
        re.S,
    )
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    h = pts
    for idx, (ws, bs) in enumerate(blocks):
        W = np.array(ast.literal_eval(ws), dtype=np.float64) / D_w
        b = np.array(ast.literal_eval(bs), dtype=np.float64) / D_w
        h = h @ W.T + b
        if idx < len(blocks) - 1:
            h = np.maximum(0.0, h)
    return h[:, 0].reshape(xs.shape)


plt.rcParams.update({
    "font.size": 10.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig0():
    """Draw Three-Stage Untrusted Search -> C __int128 -> Zero-Mathlib Lean 4 Architecture."""
    fig, ax = plt.subplots(figsize=(10.6, 4.15), dpi=300)
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 46.5)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, fc, ec, title_fc, lw=1.4):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(box)
        hdr_h = 4.6
        hdr = patches.FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.45,rounding_size=0.9",
            facecolor=title_fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2 + 0.05, title, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="white", zorder=4)
        body_y = y + h - hdr_h - 1.3
        for idx, line in enumerate(lines):
            ax.text(x + 0.70, body_y - idx * 3.35, line, ha="left", va="top",
                    fontsize=7.8, color="#1b2631", zorder=4)

    # Stage 1: Untrusted Search
    draw_box(
        0.6, 13.6, 29.2, 26.4,
        "STAGE 1: Heuristic Search",
        [
            "• CPU/GPU α,β-CROWN hints",
            "• PGD primal falsifier",
            "• HiGHS LP + Farkas duals",
            "• Modal kd / BFS splitting",
            "• Float bounds DISCARDED",
            "  (untrusted hints only)",
        ],
        fc="#fef5e7", ec="#d35400", title_fc="#d35400",
    )

    # Dashed certifying boundary (de Bruijn criterion)
    ax.plot([31.6, 31.6], [13.2, 42.0], ls="--", lw=1.7, color="#c0392b", zorder=5)
    ax.text(31.6, 42.7, "Certifying Boundary (de Bruijn)\n(Hints: α, β, splits, x*)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#922b21")

    # Stage 2: Guarded C __int128 Kernel
    draw_box(
        33.6, 13.6, 32.4, 26.4,
        "STAGE 2: Exact C __int128",
        [
            "• fast_int_kernel.c (-O3)",
            "  Dyadic grid (B_w, B_work, B_lam, B_a)",
            "• Floor div (→ -∞) & chord",
            "• Guards: RC_OVERFLOW (-2),",
            "  RC_OOM (-3), RC_BAD_ARGS (-1)",
            "• Parity: single FE_UPWARD FP64",
        ],
        fc="#eafaf1", ec="#1e8449", title_fc="#1e8449",
    )

    # Stage 3: Zero-Mathlib Lean 4 Kernel
    draw_box(
        70.2, 13.6, 35.2, 26.4,
        "STAGE 3: Lean v4.36.0 Kernel",
        [
            "• Unreduced Frac (den:Int, >0)",
            "• Core: SplitBaBTree, hPert, shards",
            "• Control: PlantProgram, deg-5/4",
            "  trigOracle, CellSubtree, EqBall",
            "• Witnesses: origin, safe point",
            "• 57 audited thms, 0 sorryAx",
        ],
        fc="#ebf5fb", ec="#1f618d", title_fc="#1f618d",
    )

    # Prominent arrows
    ax.annotate("", xy=(33.1, 26.8), xytext=(30.3, 26.8),
                arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=2.0, color="#922b21"), zorder=6)
    ax.annotate("", xy=(69.7, 26.8), xytext=(66.5, 26.8),
                arrowprops=dict(arrowstyle="->,head_width=0.38,head_length=0.55", lw=2.2, color="#1f618d"), zorder=6)

    # Bottom pills (ample clearance from top stage boxes)
    fb_box = patches.FancyBboxPatch(
        (33.6, 1.2), 32.4, 8.0, boxstyle="round,pad=0.4,rounding_size=0.8",
        facecolor="#f5eef8", edgecolor="#7d3c98", linewidth=1.2, zorder=2,
    )
    ax.add_patch(fb_box)
    ax.text(49.8, 5.2,
            "Python BigInt Fallback\nExact arbitrary-precision mirror\n(0 production fallbacks)",
            ha="center", va="center", fontsize=7.6, color="#4a235a", zorder=4)
    ax.annotate("", xy=(49.8, 9.7), xytext=(49.8, 13.1),
                arrowprops=dict(arrowstyle="<->", lw=1.4, color="#7d3c98"), zorder=6)

    tcb_box = patches.FancyBboxPatch(
        (0.6, 1.2), 29.2, 8.0, boxstyle="round,pad=0.4,rounding_size=0.8",
        facecolor="#fdfefe", edgecolor="#566573", linewidth=1.1, ls=":", zorder=2,
    )
    ax.add_patch(tcb_box)
    ax.text(15.2, 5.2,
            "Front-End TCB\nFraction VNNLIB, eps_onnx,\nexact-rational SAT check",
            ha="center", va="center", fontsize=7.6, color="#2c3e50", zorder=4)
    ax.plot([15.2, 15.2, 37.5], [9.7, 11.4, 11.4], ls=":", lw=1.2, color="#566573", zorder=5)
    ax.annotate("", xy=(37.5, 13.1), xytext=(37.5, 11.4),
                arrowprops=dict(arrowstyle="->", ls=":", lw=1.2, color="#566573"), zorder=5)

    ext_box = patches.FancyBboxPatch(
        (70.2, 1.2), 35.2, 8.0, boxstyle="round,pad=0.4,rounding_size=0.8",
        facecolor="#fdfefe", edgecolor="#566573", linewidth=1.1, ls=":", zorder=2,
    )
    ax.add_patch(ext_box)
    ax.text(87.8, 5.2,
            "External Kernel & Modeling TCB\nFrac→R ODE/trig lift, GMP Nat,\nPlantProgram & 4D/6D C outer trees",
            ha="center", va="center", fontsize=7.6, color="#2c3e50", zorder=4)
    ax.annotate("", xy=(87.8, 13.1), xytext=(87.8, 9.7),
                arrowprops=dict(arrowstyle="->", ls=":", lw=1.2, color="#566573"), zorder=5)

    _save_both(fig, "fig0_architecture_pipeline")


def make_fig1():
    d = json.loads((RES / "exp_v2_soundness_and_bitwidth.json").read_text(encoding="utf-8"))
    pa = d["part_a"]
    pb = d["part_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.85), dpi=300)

    with open(RES / "exp_v2_soundness_40.csv", "r", encoding="utf-8") as f:
        v2_rows = list(csv.DictReader(f))
    fp16_nans = sum(1 for r in v2_rows if str(r.get("lb_float16", "")).strip().lower() == "nan")

    names = ["BF16", "FP16", "FP32", "Out64\nC", "Ours\nint128"]
    keys = ["bfloat16", "float16", "float32", "outward_fp64", "ours_int128"]
    fps = [pa["false_positives"][k] for k in keys]
    tps = [pa["true_positives"][k] for k in keys]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, fps, width=w, color="#c0392b",
                 edgecolor="black", linewidth=0.7, label="Finite False Pos. (/35)")
    b2 = ax1.bar(x + w / 2, tps, width=w, color="#95a5a6", alpha=0.85, hatch="//",
                 edgecolor="black", linewidth=0.7, label="Safe Verified (/5)")
    for rect, val in zip(b1, fps):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val}",
                 ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    for rect, val in zip(b2, tps):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val}",
                 ha="center", va="bottom", fontsize=9.2)
    if fp16_nans > 0:
        ax1.text(1.0, max(fps[1], tps[1]) + 2.1, f"+{fp16_nans} NaN", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#4d5656",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#f4f6f7", ec="#95a5a6", lw=0.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 24.5)
    ax1.set_ylabel("Claim Count")
    ax1.set_title("A. Shared-α64 Stress Test (40 CPU Cases)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=8.6, frameon=True)
    ax1.annotate("10/10 FP32 cancel.\nconstructed exploits",
                 xy=(2 - w / 2, fps[2] + 1.6), xytext=(2.48, 15.6),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
                 ha="center", fontsize=8.0, color="#922b21",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fadbd8", ec="#c0392b", lw=0.7))
    inv_u = pa.get("unsplit_hi_lt_lo_inversions", {})
    if inv_u:
        ax1.text(0.98, 0.97,
                 f"u<l inv: BF16={inv_u.get('bfloat16', 0)}, FP16={inv_u.get('float16', 0)}",
                 transform=ax1.transAxes, ha="right", va="top", fontsize=8.1,
                 bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9f9", ec="#bdc3c7", lw=0.6))

    # Panel B: Bit-Width Ablation with distinct non-colliding colors and visible right spine
    mlp_rows = [r for r in pb if r["benchmark"] == "MLP_4x32x32x2"]
    acas_rows = [r for r in pb if r["benchmark"] == "ACASXu_1_1_6x50"]

    ax2.semilogy([r["B_work"] for r in mlp_rows], [max(1e-15, r["quant_gap"]) for r in mlp_rows],
                 "o-", color="#1f4e78", lw=2.0, markersize=4.5, label="MLP [4,32,32,2] Gap")
    ax2.semilogy([r["B_work"] for r in acas_rows], [max(1e-15, r["quant_gap"]) for r in acas_rows],
                 "s-", color="#e67e22", lw=2.0, markersize=4.5, label="ACAS Xu 6x50 Gap")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#1e8449")
    bws = [r["B_work"] for r in acas_rows]
    ax2_r.semilogy(bws, [r["c_int128_ms"] for r in acas_rows], "^--", color="#27ae60", lw=1.8, markersize=5, label="C int128 ms (6x50)")
    ax2_r.semilogy(bws, [r["outward_fp64_ms"] for r in acas_rows], ":", color="#c0392b", lw=2.0, label="Outward-FP64 ms (6x50)")
    ax2_r.semilogy(bws, [r["py_bigint_ms"] for r in acas_rows], "x-.", color="#8e44ad", lw=1.6, markersize=5, label="Python BigInt ms (6x50)")
    ax2_r.set_ylabel("1-Thread Latency (ms)", color="#1e8449")
    ax2_r.tick_params(axis="y", colors="#1e8449", direction="out", pad=3)
    ax2_r.set_ylim(5, 14000)

    for r in acas_rows:
        if r["used_fallback"]:
            ax2_r.scatter([r["B_work"]], [r["c_int128_ms"]], s=100, facecolors="none", edgecolors="red", lw=1.8, zorder=6)
            ax2_r.annotate(f"PyBigInt Fallback\n{r['c_int128_ms']:.0f} ms",
                           xy=(r["B_work"], r["c_int128_ms"]),
                           xytext=(48, 3200.0),
                           arrowprops=dict(arrowstyle="->", color="red", lw=1.2), fontsize=8.8, color="darkred",
                           bbox=dict(boxstyle="round,pad=0.2", fc="#fdebd0", ec="red", lw=0.7))

    ax2.set_xlabel("Working Bit-Width $B_{\\mathrm{work}}$")
    ax2.set_ylabel("Quantization Gap vs. FP64")
    ax2.set_title("B. Precision Scaling & Overflow Guard")
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.48, -0.20),
               ncol=2, fontsize=8.6, frameon=True)

    fig.tight_layout()
    _save_both(fig, "fig1_soundness_and_bitwidth")


def make_fig2():
    summary = json.loads((RES / "exp_v1_summary.json").read_text(encoding="utf-8"))
    with open(RES / "exp_v1_acasxu_186.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    supp_p = RES / "exp_v1_supplemental_audit.json"
    supp = json.loads(supp_p.read_text(encoding="utf-8")) if supp_p.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.2), dpi=300)

    ms = summary["method_summary"]
    methods = [
        ("outward64_bab_status", "outward64_bab_s", "outward_fp64_bab", "Out-FP64 CPU→C (125/186)", "#1f618d", "-", 2.1),
        ("outward64_gpu_bab_status", "outward64_gpu_bab_s", "outward_fp64_gpu_bab", "Out-FP64 GPU→C (124/186)", "#2980b9", "--", 1.8),
        ("ours_status", "ours_s", "ours_gpu_to_int128_bab", "Ours GPU→int128 (123/186)", "#27ae60", "-", 2.2),
        ("triangle_lp_status", "triangle_lp_s", "triangle_lp_highs_root", "HiGHS Float LP Root (16/186)", "#7f8c8d", "-.", 1.5),
        ("ours_root_status", "ours_root_s", "ours_int128_root", "Ours / Out64 Root (16/186)", "#2ecc71", ":", 1.8),
        ("fp32_status", "fp32_s", "fp32_root", "BF16/FP16/FP32 Root (16/186)", "#c0392b", ":", 1.5),
    ]
    for st_k, t_k, ms_k, lbl, col, ls, lw in methods:
        if ms_k not in ms or (rows and st_k not in rows[0]):
            continue
        times = sorted([max(1e-4, float(r[t_k])) for r in rows if r[st_k] in ("UNSAT", "SAT")])
        ax1.semilogx(times, np.arange(1, len(times) + 1), color=col, ls=ls, lw=lw, label=lbl)

    if supp is not None and "per_instance" in supp:
        c_rows = supp["per_instance"]
        c_times = sorted([max(1e-4, float(r["cpu_int128_s"])) for r in c_rows if r["cpu_int128_status"] in ("UNSAT", "SAT")])
        n_c = len(c_times)
        ax1.semilogx(c_times, np.arange(1, n_c + 1), color="#145a32", ls="-.", lw=2.0,
                     label=f"Ours CPU→int128 ({n_c}/186)")

    nn_p = RES / "exp_v1_nnenum_186.csv"
    if nn_p.exists():
        with open(nn_p, "r", encoding="utf-8") as fn:
            nn_rows = list(csv.DictReader(fn))
        nn_times = sorted([max(1e-4, float(r["nnenum_s"])) for r in nn_rows if r["nnenum_status"] in ("UNSAT", "SAT")])
        ax1.semilogx(nn_times, np.arange(1, len(nn_times) + 1), color="#8e44ad", ls="--", lw=1.9,
                     label=f"nnenum 1.0.1 CPU ({len(nn_times)}/186)")

    ax1.axvline(5.0, color="#566573", ls="--", lw=1.0, alpha=0.8)
    ax1.set_xlabel("Per-Instance Time (s, log scale)")
    ax1.set_ylabel("Solved Instances (max 186)")
    ax1.set_title("A. 186 ACAS Xu BaB, Root & SOTA Cactus")
    ax1.set_ylim(0, 195)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=8.1, frameon=True)

    # Panel B: CPU-matched per-property parity bar chart (matching Panel A & RQ2 headline)
    props = sorted(summary["by_property"].keys(), key=lambda s: int(s.split("_")[1]))
    bp = summary["by_property"]
    x = np.arange(len(props))
    if supp is not None and "per_instance" in supp:
        c_rows = supp["per_instance"]
        unsat_o = [sum(1 for r in c_rows if r["vnnlib"].replace(".vnnlib", "") == p and r["cpu_int128_status"] == "UNSAT") for p in props]
        sat_o = [sum(1 for r in c_rows if r["vnnlib"].replace(".vnnlib", "") == p and r["cpu_int128_status"] == "SAT") for p in props]
        unsat_o64 = [sum(1 for r in c_rows if r["vnnlib"].replace(".vnnlib", "") == p and r["outward64_bab_status"] == "UNSAT") for p in props]
        sat_o64 = [sum(1 for r in c_rows if r["vnnlib"].replace(".vnnlib", "") == p and r["outward64_bab_status"] == "SAT") for p in props]
    else:
        unsat_o = [bp[p]["UNSAT"] for p in props]
        sat_o = [bp[p]["SAT"] for p in props]
        unsat_o64 = [bp[p].get("outward64_bab_UNSAT", 0) for p in props]
        sat_o64 = [bp[p].get("outward64_bab_SAT", 0) for p in props]
    lp_o = [bp[p]["lp_UNSAT"] for p in props]
    totals = [bp[p]["n"] for p in props]

    w = 0.26
    ax2.bar(x - w, unsat_o, width=w, color="#145a32", edgecolor="black", lw=0.6, label="Ours CPU UNSAT")
    ax2.bar(x - w, sat_o, bottom=unsat_o, width=w, color="#f39c12", edgecolor="black", lw=0.6, label="Ours CPU SAT")
    ax2.bar(x, unsat_o64, width=w, color="#1f618d", edgecolor="black", lw=0.6, label="Out64 CPU UNSAT")
    ax2.bar(x, sat_o64, bottom=unsat_o64, width=w, color="#f7dc6f", edgecolor="black", lw=0.6, label="Out64 CPU SAT")
    ax2.bar(x + w, lp_o, width=w, color="#7f8c8d", edgecolor="black", lw=0.6, label="Float LP (Root)")
    for i, tot in enumerate(totals):
        ax2.plot([i - 0.38, i + 0.38], [tot, tot], color="black", lw=1.0, ls="--",
                 label="Prop. Total" if i == 0 else None)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"P{p.split('_')[1]}" for p in props])
    ax2.set_ylim(0, max(totals) * 1.42)
    ax2.set_ylabel("Instances")
    ov = summary["onnx_validation"]
    err_str = re.sub(r"e-0(\d)", r"e-\1", f"{ov['max_abs_err']:.0e}")
    ax2.set_title(f"B. CPU-Matched Per-Property Split (Quant. Err ≤ {err_str})")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, fontsize=8.5, frameon=True)

    lean_info = summary["lean_acasxu_2full_proofs"]
    br_p = RES / "exp_v1_branched_lean_proof.json"
    br_txt = " + 1 Branched (2-Box)" if br_p.exists() else ""
    ax2.text(
        0.02, 0.96,
        f"2 Root ({lean_info['compile_s']:.0f}s){br_txt} Lean Proofs\n"
        f"(AcasXuCert: w=24 + eps_onnx, 0 sorryAx)",
        transform=ax2.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.24", fc="#eafaf1", ec="#27ae60", lw=0.8),
    )

    fig.tight_layout()
    _save_both(fig, "fig2_acasxu_cactus_and_throughput")


def make_fig3():
    c1 = json.loads((RES / "exp_c1_pendulum_neural_ctrl.json").read_text(encoding="utf-8"))
    c1v = json.loads((RES / "exp_c1_viz.json").read_text(encoding="utf-8"))
    c2 = json.loads((RES / "exp_c2_pathtracking_and_cbf.json").read_text(encoding="utf-8"))
    c2v = json.loads((RES / "exp_c2_viz.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.4, 3.65), dpi=300)

    # Panel A: Exp C1 Pendulum
    for b in c1v["boxes"]:
        x0, y0 = b["x_lo"]
        w, h = b["x_hi"][0] - x0, b["x_hi"][1] - y0
        fc, ec = ("#2ecc71", "#145a32") if b["kind"] == "eqBall" else (("#ebedef", "#95a5a6") if b["kind"] == "outsideROA" else ("#d6eaf8", "#1b4f72"))
        ax1.add_patch(patches.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=0.3, alpha=0.88))
    gx1, gy1 = np.meshgrid(np.linspace(c1["domain"][0][0], c1["domain"][1][0], 180),
                           np.linspace(c1["domain"][0][1], c1["domain"][1][1], 180))
    V1_grid = _eval_lean_dyadic_mlp_grid(BENCH_LEAN / "PendulumFullCert" / "Common.lean", gx1, gy1)
    ax1.contour(gx1, gy1, V1_grid, levels=[c1["rho_roa"]], colors=["black"], linestyles=["--"], linewidths=1.2, zorder=4)
    for tr in c1v["trajectories"]:
        arr = np.array(tr)
        v0 = float(_eval_lean_dyadic_mlp_grid(BENCH_LEAN / "PendulumFullCert" / "Common.lean", np.array([[arr[0, 0]]]), np.array([[arr[0, 1]]]))[0, 0])
        in_roa = v0 <= c1["rho_roa"]
        col, ls = ("#c0392b", "-") if in_roa else ("#566573", "--")
        ax1.plot(arr[:, 0], arr[:, 1], color=col, ls=ls, lw=1.15 if in_roa else 0.95, zorder=5)
        ax1.scatter(arr[0, 0], arr[0, 1], color=col, s=12, zorder=6)
    eq_r1 = c1v["eq_r"]
    ax1.add_patch(patches.Rectangle((-eq_r1, -eq_r1), 2 * eq_r1, 2 * eq_r1, fill=False, ec="#145a32", lw=1.2, zorder=6))
    ax1.set_xlim(c1["domain"][0][0] - 0.02, c1["domain"][1][0] + 0.02)
    ax1.set_ylim(c1["domain"][0][1] - 0.05, c1["domain"][1][1] + 0.05)
    ax1.set_xlabel("$\\theta$ (rad)"); ax1.set_ylabel("$\\omega$ (rad/s)")
    kd1 = c1["kd_stats"]
    ax1.set_title(f"A. C1 Pendulum\n({kd1['leaf_certified']} Dec. + {kd1['outside_roa']} Out = {kd1['leaf_certified'] + kd1['outside_roa']} Lean)")
    ax1.legend(handles=[
        patches.Patch(fc="#d6eaf8", ec="#1b4f72", label="Coupled-Dec. Leaf"),
        patches.Patch(fc="#ebedef", ec="#95a5a6", label="V > ρ"),
        patches.Patch(fc="#2ecc71", ec="#145a32", label="eqBall"),
        Line2D([0], [0], color="black", ls="--", lw=1.1, label="V=ρ"),
        Line2D([0], [0], color="#c0392b", lw=1.1, label="In-ROA"),
        Line2D([0], [0], color="#566573", ls="--", lw=1.0, label="Ext."),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8, frameon=True)

    # Panel B: Exp C2A Dubins
    for b in c2v["dubins_boxes"]:
        x0, y0 = b["x_lo"]
        w, h = b["x_hi"][0] - x0, b["x_hi"][1] - y0
        fc, ec = ("#2ecc71", "#145a32") if b["kind"] == "eqBall" else (("#ebedef", "#95a5a6") if b["kind"] == "outsideROA" else ("#fdebd0", "#935116"))
        ax2.add_patch(patches.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=0.35, alpha=0.88))
    d2 = c2["partA_dubins"]["domain"]
    gx2, gy2 = np.meshgrid(np.linspace(d2[0][0], d2[1][0], 180), np.linspace(d2[0][1], d2[1][1], 180))
    V2_grid = _eval_lean_dyadic_mlp_grid(BENCH_LEAN / "PathTrackingCert" / "Common.lean", gx2, gy2)
    ax2.contour(gx2, gy2, V2_grid, levels=[c2["partA_dubins"]["rho_roa"]], colors=["black"], linestyles=["--"], linewidths=1.2, zorder=4)
    for tr in c2v["dubins_trajs"]:
        arr = np.array(tr)
        ax2.plot(arr[:, 0], arr[:, 1], color="#1f618d", lw=1.1, zorder=5)
        ax2.scatter(arr[0, 0], arr[0, 1], color="#1f618d", s=12, zorder=6)
    ax2.set_xlim(d2[0][0] - 0.02, d2[1][0] + 0.02)
    ax2.set_ylim(d2[0][1] - 0.02, d2[1][1] + 0.02)
    ax2.set_xlabel("$d_e$ (m)"); ax2.set_ylabel("$\\theta_e$ (rad)")
    kd2 = c2["partA_dubins"]["kd_stats"]
    ax2.set_title(f"B. C2A Dubins\n({kd2['leaf_certified']} Dec. + {kd2['outside_roa']} Out = {kd2['leaf_certified'] + kd2['outside_roa']} Lean)")
    ax2.legend(handles=[
        patches.Patch(fc="#fdebd0", ec="#935116", label="Coupled-Dec. Leaf"),
        patches.Patch(fc="#ebedef", ec="#95a5a6", label="V > ρ"),
        patches.Patch(fc="#2ecc71", ec="#145a32", label="eqBall"),
        Line2D([0], [0], color="black", ls="--", lw=1.1, label="V=ρ"),
        Line2D([0], [0], color="#1f618d", lw=1.1, label="Rollout"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8, frameon=True)

    # Panel C: Exp C2B Autonomous Neural Barrier (optCtrl = none)
    for b in c2v["cbf_boxes"]:
        x0, y0 = b["x_lo"]
        w, h = b["x_hi"][0] - x0, b["x_hi"][1] - y0
        fc, ec = ("#d5f5e3", "#1e8449") if b["kind"] == "leaf" else ("#fdebd0", "#b9770e")
        ax3.add_patch(patches.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=0.4, alpha=0.88))
    obs_r = float(c2v["obs_rad"])
    ax3.add_patch(patches.Circle((0.0, 0.0), obs_r, facecolor="#e74c3c", edgecolor="#922b21", lw=1.8, alpha=0.22, zorder=4))
    th = np.linspace(0, 2 * np.pi, 200)
    ax3.plot(np.cos(th), np.sin(th), "k:", lw=1.1, zorder=5)
    for tr in c2v["cbf_trajs"]:
        arr = np.array(tr)
        ax3.plot(arr[:, 0], arr[:, 1], color="#2c3e50", lw=1.05, zorder=6)
        ax3.scatter(arr[0, 0], arr[0, 1], color="#2c3e50", s=10, zorder=7)
    cd2 = c2["partB_cbf"]["domain"]
    ax3.set_xlim(cd2[0][0] - 0.04, cd2[1][0] + 0.04)
    ax3.set_ylim(cd2[0][1] - 0.04, cd2[1][1] + 0.04)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlabel("$x_1$"); ax3.set_ylabel("$x_2$")
    cbf_s = c2["partB_cbf"]["cbf_stats"]
    ax3.set_title(f"C. C2B Autonomous Barrier\n({cbf_s['obs_inside_cells']} obs, optCtrl=none)")
    ax3.legend(handles=[
        patches.Patch(fc="#d5f5e3", ec="#1e8449", label="Safe h≥0"),
        patches.Patch(fc="#fdebd0", ec="#b9770e", label="Outside h<0"),
        patches.Patch(fc="#f5b7b1", ec="#922b21", lw=1.4, label=f"Obs r={obs_r:.2f}"),
        Line2D([0], [0], color="black", ls=":", lw=1.1, label="Cycle r=1"),
        Line2D([0], [0], color="#2c3e50", lw=1.1, label="Rollout"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8, frameon=True)

    fig.tight_layout()
    _save_both(fig, "fig3_2d_lyapunov_and_cbf")


def make_fig4():
    c3 = json.loads((RES / "exp_c3_cartpole_4d.json").read_text(encoding="utf-8"))
    c3v = json.loads((RES / "exp_c3_viz.json").read_text(encoding="utf-8"))
    c4 = json.loads((RES / "exp_c4_quadrotor_6d.json").read_text(encoding="utf-8"))
    c4v = json.loads((RES / "exp_c4_viz.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.95), dpi=300)

    # Panel A: 4D CartPole
    for b in sorted([x for x in c3v["proj_boxes"] if x["kind"] != "outsideROA"], key=lambda x: x["kind"] == "eqBall"):
        x0, y0 = b["th_lo"], b["om_lo"]
        w, h = b["th_hi"] - x0, b["om_hi"] - y0
        is_eq = b["kind"] == "eqBall"
        fc, ec = ("#2ecc71", "#145a32") if is_eq else ("#d6eaf8", "#2471a3")
        ax1.add_patch(patches.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=0.25 if is_eq else 0.15, alpha=0.85 if is_eq else 0.35, zorder=4 if is_eq else 2))
    eqs3 = [b for b in c3v["proj_boxes"] if b["kind"] == "eqBall"]
    eq3_th0, eq3_th1 = min(b["th_lo"] for b in eqs3), max(b["th_hi"] for b in eqs3)
    eq3_om0, eq3_om1 = min(b["om_lo"] for b in eqs3), max(b["om_hi"] for b in eqs3)
    ax1.add_patch(patches.Rectangle((eq3_th0, eq3_om0), eq3_th1 - eq3_th0, eq3_om1 - eq3_om0,
                                    fill=False, ec="#0b5345", ls="--", lw=1.6, zorder=5))
    for tr in c3v["trajectories"]:
        arr = np.array(tr)
        ax1.plot(arr[:, 2], arr[:, 3], color="#c0392b", lw=1.25, zorder=6)
        ax1.scatter(arr[0, 2], arr[0, 3], color="#c0392b", s=22, edgecolor="white", lw=0.4, zorder=7)
    ax1.set_xlim(c3["domain"][0][2] - 0.02, c3["domain"][1][2] + 0.02)
    ax1.set_ylim(c3["domain"][0][3] - 0.03, c3["domain"][1][3] + 0.03)
    ax1.set_xlabel("Pole Angle $\\theta$ (rad)")
    ax1.set_ylabel("Pole Rate $\\dot{\\theta}$ (rad/s)")
    kd3 = c3["kd_stats"]
    roa_th_max3 = max(max(abs(b["th_lo"]), abs(b["th_hi"])) for b in c3v["proj_boxes"] if b["kind"] != "outsideROA")
    ax1.set_title(f"A. C3 4D CartPole (sample |θ|≤{roa_th_max3:.2f} rad)\n30,749 C Cells; eqBox (0.39%) + 16 Subtrees", fontsize=9.2)
    ax1.legend(handles=[
        patches.Patch(fc="#d6eaf8", ec="#2471a3", alpha=0.6, label=f"ROA Sample ({len(c3v['proj_boxes'])})"),
        patches.Patch(fc="#2ecc71", ec="#145a32", label=f"C-Tree eqBall ({len(eqs3)} cells)"),
        patches.Patch(fill=False, ec="#0b5345", ls="--", lw=1.4, label="Projected eqBall Box"),
        Line2D([0], [0], color="#c0392b", lw=1.3, marker="o", markersize=4, label="Rollouts"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.6, frameon=True)

    # Panel B: 6D PVTOL
    for b in sorted([x for x in c4v["proj_boxes"] if x["kind"] != "outsideROA"], key=lambda x: x["kind"] == "eqBall"):
        x0, y0 = b["th_lo"], b["om_lo"]
        w, h = b["th_hi"] - x0, b["om_hi"] - y0
        is_eq = b["kind"] == "eqBall"
        fc, ec = ("#2ecc71", "#145a32") if is_eq else ("#fdebd0", "#b9770e")
        ax2.add_patch(patches.Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=0.25 if is_eq else 0.15, alpha=0.85 if is_eq else 0.28, zorder=4 if is_eq else 2))
    eqs4 = [b for b in c4v["proj_boxes"] if b["kind"] == "eqBall"]
    eq4_th0, eq4_th1 = min(b["th_lo"] for b in eqs4), max(b["th_hi"] for b in eqs4)
    eq4_om0, eq4_om1 = min(b["om_lo"] for b in eqs4), max(b["om_hi"] for b in eqs4)
    ax2.add_patch(patches.Rectangle((eq4_th0, eq4_om0), eq4_th1 - eq4_th0, eq4_om1 - eq4_om0,
                                    fill=False, ec="#0b5345", ls="--", lw=1.6, zorder=5))
    for tr in c4v["trajectories"]:
        arr = np.array(tr)
        ax2.plot(arr[:, 2], arr[:, 5], color="#1f618d", lw=1.25, zorder=6)
        ax2.scatter(arr[0, 2], arr[0, 5], color="#1f618d", s=22, edgecolor="white", lw=0.4, zorder=7)
    ax2.set_xlim(c4["domain"][0][2] - 0.004, c4["domain"][1][2] + 0.004)
    ax2.set_ylim(c4["domain"][0][5] - 0.018, c4["domain"][1][5] + 0.018)
    ax2.set_xlabel("Roll Angle $\\theta$ (rad)")
    ax2.set_ylabel("Roll Rate $\\omega$ (rad/s)")
    th_max4 = c4["domain"][1][2]
    ax2.set_title(f"B. C4 6D PVTOL (|θ|≤{th_max4:.3f} rad, Compact)\n9,479 C Cells; eqBox (0.024%) + 16 Subtrees", fontsize=9.2)
    ax2.legend(handles=[
        patches.Patch(fc="#fdebd0", ec="#b9770e", alpha=0.6, label=f"Box Sample ({len(c4v['proj_boxes'])})"),
        patches.Patch(fc="#2ecc71", ec="#145a32", label=f"C-Tree eqBall ({len(eqs4)} cells)"),
        patches.Patch(fill=False, ec="#0b5345", ls="--", lw=1.4, label="Projected eqBall Box"),
        Line2D([0], [0], color="#1f618d", lw=1.3, marker="o", markersize=4, label="Rollouts"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.6, frameon=True)

    fig.tight_layout()
    _save_both(fig, "fig4_highdim_4d_6d_control")


def make_fig5():
    ms_v3_p = RES / "exp_v3_multiseed_wilcoxon.json"
    ms_v3 = json.loads(ms_v3_p.read_text(encoding="utf-8"))
    v4 = json.loads((RES / "exp_v4_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1), dpi=300)

    strats = ["random_unstable", "max_width", "babsr", "fsb", "countermodel_lifting"]
    labels = ["Rand.", "Width", "BaBSR", "FSB", "Ours"]
    safe_cnts = [ms_v3["strategies"][s]["safe_total"] for s in strats]
    fals_cnts = [ms_v3["strategies"][s]["falsified_total"] for s in strats]
    solved = [ms_v3["strategies"][s]["solved_total"] for s in strats]
    tot_ts = [ms_v3["strategies"][s]["total_time_s"] for s in strats]
    par_nodes = [ms_v3["strategies"][s]["par1_nodes_mean"] for s in strats]
    x = np.arange(len(strats))
    w1 = 0.48
    ax1.bar(x, fals_cnts, width=w1, color="#f39c12", edgecolor="black", lw=0.7, label="Falsified (/75)")
    ax1.bar(x, safe_cnts, bottom=fals_cnts, width=w1, color="#27ae60", edgecolor="black", lw=0.7, label="Proved Safe (/125)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color("#1f618d")
    ax1_r.plot(x, tot_ts, "D-", color="#1f618d", lw=1.8, markersize=5.5, markeredgecolor="white", markeredgewidth=0.9, zorder=7, label="Total Time (s, right)")
    ax1_r.set_ylabel("Total Time (s)", color="#1f618d")
    ax1_r.tick_params(axis="y", colors="#1f618d", direction="out", pad=3)
    ax1_r.set_ylim(0, 740)

    for xi, slv, pn in zip(x, solved, par_nodes):
        ax1.text(xi, slv + 3.0, f"{slv}\nPAR {pn:.1f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82), zorder=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 340)
    ax1.set_ylabel("Solved Instances (max 200)")
    ax1.set_title("A. 5-Seed BaB (N=200; time p=4.7e-6 vs FSB)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, fontsize=8.5, frameon=True)

    # Panel B: Z3 comparison (explicit TO labels on timed-out bars)
    fams = ["Pendulum_2D", "PathTracking_2D", "CartPole_4D", "Quadrotor_6D", "ACASXu_6x50"]
    fam_lbls = ["Pend.\n2D", "Path\n2D", "Cart\n4D", "PVTOL\n6D", "ACAS\n6x50"]
    z3_ms = [v4["families"][f]["z3_avg_s"] * 1000.0 for f in fams]
    zip_ms = [v4["families"][f].get("z3_ibp_avg_s", v4["families"][f]["z3_avg_s"]) * 1000.0 for f in fams]
    ours_cpu_ms = [v4["families"][f].get("ours_cpu_avg_ms", v4["families"][f]["ours_avg_ms"]) for f in fams]
    acas_gpu_ms = v4["families"]["ACASXu_6x50"].get("ours_gpu_avg_ms", v4["families"]["ACASXu_6x50"]["ours_avg_ms"])
    z3_to = [v4["families"][f]["z3_timeout"] for f in fams]
    zip_to = [v4["families"][f].get("z3_ibp_timeout", 0) for f in fams]
    z3_ver = v4.get("z3_version", "5.4.1")

    x2 = np.arange(len(fams)) * 1.24
    w2 = 0.20
    x_z3 = np.array([x2[0] - w2, x2[1] - w2, x2[2] - w2, x2[3] - w2, x2[4] - 1.5 * w2])
    x_zip = np.array([x2[0], x2[1], x2[2], x2[3], x2[4] - 0.5 * w2])
    x_ocpu = np.array([x2[0] + w2, x2[1] + w2, x2[2] + w2, x2[3] + w2, x2[4] + 0.5 * w2])
    x_ogpu = np.array([x2[4] + 1.5 * w2])

    b_z3 = ax2.bar(x_z3, z3_ms, width=w2, color="#e74c3c", edgecolor="black", lw=0.7, label=f"Z3 {z3_ver} Vanilla (15s cap)")
    b_zip = ax2.bar(x_zip, zip_ms, width=w2, color="#f39c12", edgecolor="black", lw=0.7, label=f"Z3 {z3_ver} + CROWN-Preact")
    b_ocpu = ax2.bar(x_ocpu, ours_cpu_ms, width=w2, color="#2ecc71", edgecolor="black", lw=0.7, label="Ours CPU (C int128)")
    b_ogpu = ax2.bar(x_ogpu, [acas_gpu_ms], width=w2, color="#1e8449", hatch="//", edgecolor="black", lw=0.7, label="Ours GPU+C (ACAS only)")

    ax2.set_yscale("log")
    ax2.set_ylim(0.08, 520000)
    ax2.set_xlim(-0.55, x2[-1] + 0.80)
    for idx_f, (rect, val, n_to) in enumerate(zip(b_z3, z3_ms, z3_to)):
        vtxt = f"{val/1000.0:.1f}s" if val >= 1000 else f"{val:.0f}"
        txt = f"{vtxt}\n({n_to}/5 TO)" if n_to > 0 else vtxt
        dx = -0.27 if idx_f == 4 else 0.0
        mult = 1.65 if idx_f == 4 else 1.32
        ax2.text(rect.get_x() + rect.get_width() / 2 + dx, val * mult, txt, ha="center", va="bottom", fontsize=7.0)
    for idx_f, (rect, val, n_to) in enumerate(zip(b_zip, zip_ms, zip_to)):
        vtxt = f"{val/1000.0:.1f}s" if val >= 1000 else f"{val:.0f}"
        txt = f"{vtxt}\n({n_to}/5 TO)" if n_to > 0 else vtxt
        dx = 0.28 if idx_f == 4 else (0.05 if idx_f == 2 else 0.03)
        mult = 1.35 if idx_f == 4 else 1.32
        ax2.text(rect.get_x() + rect.get_width() / 2 + dx, val * mult, txt, ha="center", va="bottom", fontsize=6.5)
    for idx_f, (rcpu, vcpu) in enumerate(zip(b_ocpu, ours_cpu_ms)):
        vtxt = f"{vcpu:.0f}" if idx_f == 4 else f"{vcpu:.2f}"
        dx = 0.01 if idx_f == 4 else 0.02
        mult = 1.60 if idx_f == 4 else 1.32
        fs = 6.0 if idx_f == 4 else 6.8
        ax2.text(rcpu.get_x() + rcpu.get_width() / 2 + dx, vcpu * mult, vtxt, ha="center", va="bottom", fontsize=fs)
    ax2.text(b_ogpu[0].get_x() + b_ogpu[0].get_width() / 2 + 0.06, acas_gpu_ms * 1.38, f"{acas_gpu_ms:.0f}", ha="center", va="bottom", fontsize=6.8)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(fam_lbls)
    ax2.set_ylabel("End-to-End Time (ms, log)")
    ax2.set_title(f"B. Stage-2 vs Z3 {z3_ver} (25 Pre-Cert Queries)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=8.5, frameon=True)

    fig.tight_layout(w_pad=2.8)
    _save_both(fig, "fig5_bab_and_z3_comparison")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("\nALL 6 VECTOR PDF + 300-DPI PNG FIGURES GENERATED CLEANLY!")


if __name__ == "__main__":
    main()
