"""
export_acasxu_branched_lean.py — Export & Compile a Complete Branched 2-Box 6x50 ACAS Xu Proof

Targets the smallest branched ACAS Xu UNSAT instance (`ACASXU_run2a_3_3_batch_2000.onnx | prop_4.vnnlib`,
solved in 2 boxes / 1 input split in Exp V1 CPU parity) on the full 100% uncropped VNNLIB box (`x_bits=20`),
sharded across 5-neuron hidden chunks and verified via `theorem_input_split_perturbed_sound` under the
global parent ONNX quantization perturbation bound `eps_onnx`.

Updates:
  - lean_verifier/CertVerifier/Benchmarks/AcasXuCert/Proof2Branched*.lean
  - lean_verifier/CertVerifier/Benchmarks/AcasXuCert.lean
Saves:
  - results/exp_v1_branched_lean_proof.json
"""
# Run lake build CertVerifier.Benchmarks.AcasXuCert from lean_verifier/ to check the saved examples.
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import control_train_utils as ctu
import exp_v1_acasxu_benchmark as ev1
import fast_verifier as fv


ROOT = Path(__file__).resolve().parent
BENCH_ACAS = ROOT / "benchmarks" / "acasxu"
SHARD_DIR = ctu.BENCH_LEAN_DIR / "AcasXuCert"


def _emit_child_branch(
    tag: str,
    model: fv.FastReLUMLP,
    cert: dict,
    xlo_b: List[int],
    xhi_b: List[int],
    box_lo_expr: str,
    box_hi_expr: str,
    B_work: int,
    B_a: int,
    B_lam: int,
    chunk_sz: int = 5,
):
    prefix = f"Proof2Branched_{tag}"
    common_mod = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_Common"
    model_mod = "CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model"

    ibpL_list, ibpU_list = [], []
    cur_l, cur_u = list(xlo_b), list(xhi_b)
    for l_idx in range(model.num_hidden):
        il, iu = ev1._python_ibp_layer(model.W_int[l_idx], model.b_int[l_idx], model.w_bits, B_work, cur_l, cur_u)
        ibpL_list.append(il)
        ibpU_list.append(iu)
        cur_l = [max(0, v) for v in cert["lBounds"][l_idx]]
        cur_u = [max(0, v) for v in cert["uBounds"][l_idx]]

    c_lines = [
        f"/- Child {tag} Progressive-CROWN Bounds & Certificate for Proof2Branched -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        f"import {model_mod}",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        "open CertVerifier",
        "",
        f"def ibpL_{tag}_0 : List Int := {ctu._fmt_int_list(ibpL_list[0])}",
        f"def ibpU_{tag}_0 : List Int := {ctu._fmt_int_list(ibpU_list[0])}",
        f"def lB_{tag}_0 : List Int := {ctu._fmt_int_list(cert['lBounds'][0])}",
        f"def uB_{tag}_0 : List Int := {ctu._fmt_int_list(cert['uBounds'][0])}",
    ]

    for l_idx in range(1, model.num_hidden):
        dim_l = model.dims[l_idx + 1]
        n_ch = (dim_l + chunk_sz - 1) // chunk_sz
        for nm, arr in (
            (f"ibpL_{tag}_{l_idx}", ibpL_list[l_idx]),
            (f"ibpU_{tag}_{l_idx}", ibpU_list[l_idx]),
            (f"lB_{tag}_{l_idx}", cert["lBounds"][l_idx]),
            (f"uB_{tag}_{l_idx}", cert["uBounds"][l_idx]),
        ):
            parts = []
            for c_i in range(n_ch):
                sl = arr[c_i * chunk_sz : (c_i + 1) * chunk_sz]
                c_lines.append(f"def {nm}_c{c_i} : List Int := {ctu._fmt_int_list(sl)}")
                parts.append(f"{nm}_c{c_i}")
            expr = parts[0]
            for pt in parts[1:]:
                expr = f"({expr} ++ {pt})"
            c_lines.append(f"def {nm} : List Int := {expr}")

    for l_idx in range(model.num_hidden):
        c_lines.append(f"def kap_{tag}_{l_idx} : List Int := {ctu._fmt_int_list(cert['kappas'][l_idx])}")

    c_lines.extend([
        f"def acasCert_{tag} : LinearLBCert := {{",
        f"  B_work := {B_work}, B_a := {B_a}, B_lam := {B_lam},",
        f"  lBounds := [{', '.join(f'lB_{tag}_{l}' for l in range(model.num_hidden))}],",
        f"  uBounds := [{', '.join(f'uB_{tag}_{l}' for l in range(model.num_hidden))}],",
        f"  kappas := [{', '.join(f'kap_{tag}_{l}' for l in range(model.num_hidden))}],",
        f"  A_lo := {ctu._fmt_int_list(cert['A_lo'])},",
        f"  d_lo := {cert['d_lo']},",
        f"  lb_int := {cert['lb_int']}",
        "}",
        "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
    ])
    (SHARD_DIR / f"{prefix}_Common.lean").write_text("\n".join(c_lines), encoding="utf-8")

    layer_mods = []
    for l_idx in range(1, model.num_hidden):
        dim_l = model.dims[l_idx + 1]
        n_ch = (dim_l + chunk_sz - 1) // chunk_sz
        pref_lays = f"[{', '.join(f'lay_{j}' for j in range(l_idx + 1))}]"
        prev_lbs = f"[{', '.join(f'lB_{tag}_{j}' for j in range(l_idx))}]"
        prev_ubs = f"[{', '.join(f'uB_{tag}_{j}' for j in range(l_idx))}]"
        chunk_mods = []
        for c_i in range(n_ch):
            cm = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_L{l_idx}_C{c_i}"
            chunk_mods.append(cm)
            st_k = c_i * chunk_sz
            ch_lines = [
                "import CertVerifier.Basic",
                "import CertVerifier.Core",
                f"import {model_mod}",
                f"import {common_mod}",
                "set_option maxHeartbeats 0",
                "set_option maxRecDepth 100000",
                "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
                "open CertVerifier",
                f"theorem hNeur_{tag}_{l_idx}_c{c_i} :",
                f"    checkNeuronList (pow2Int {model.w_bits}) (pow2Int {B_a}) (pow2Int {B_lam}) ({B_work} - {model.w_bits}) {box_lo_expr} {box_hi_expr}",
                f"      {pref_lays} {prev_lbs} {prev_ubs} (heurKaps (pow2Int {B_lam}) {prev_lbs} {prev_ubs})",
                f"      {st_k} {dim_l} ibpL_{tag}_{l_idx}_c{c_i} ibpU_{tag}_{l_idx}_c{c_i} lB_{tag}_{l_idx}_c{c_i} uB_{tag}_{l_idx}_c{c_i} = true := by decide",
                "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
            ]
            (SHARD_DIR / f"{prefix}_L{l_idx}_C{c_i}.lean").write_text("\n".join(ch_lines), encoding="utf-8")

        lm = f"CertVerifier.Benchmarks.AcasXuCert.{prefix}_L{l_idx}"
        layer_mods.append(lm)
        l_lines = [
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            f"import {model_mod}",
            f"import {common_mod}",
            *[f"import {cm}" for cm in chunk_mods],
            "set_option maxHeartbeats 0",
            "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
            "open CertVerifier",
            f"theorem hIbp_{tag}_{l_idx} :",
            f"    ibpLayerCheck lay_{l_idx}.weights lay_{l_idx}.biases (pow2Int {model.w_bits}) ({B_work} - {model.w_bits})",
            f"      (reluIntList lB_{tag}_{l_idx - 1}) (reluIntList uB_{tag}_{l_idx - 1}) = (ibpL_{tag}_{l_idx}, ibpU_{tag}_{l_idx}, true) := by decide",
            f"theorem hLen_{tag}_{l_idx} :",
            f"    ((ibpL_{tag}_{l_idx}.length == lB_{tag}_{l_idx}.length) && (ibpU_{tag}_{l_idx}.length == lB_{tag}_{l_idx}.length) && (uB_{tag}_{l_idx}.length == lB_{tag}_{l_idx}.length)) = true := by decide",
            f"theorem hNeur_{tag}_{l_idx} :",
            f"    checkNeuronList (pow2Int {model.w_bits}) (pow2Int {B_a}) (pow2Int {B_lam}) ({B_work} - {model.w_bits}) {box_lo_expr} {box_hi_expr}",
            f"      {pref_lays} {prev_lbs} {prev_ubs} (heurKaps (pow2Int {B_lam}) {prev_lbs} {prev_ubs})",
            f"      0 lB_{tag}_{l_idx}.length ibpL_{tag}_{l_idx} ibpU_{tag}_{l_idx} lB_{tag}_{l_idx} uB_{tag}_{l_idx} = true := by",
            f"  have s1 := checkNeuronList_append hNeur_{tag}_{l_idx}_c0 hNeur_{tag}_{l_idx}_c1",
        ]
        prev_s = "s1"
        for c_i in range(2, n_ch):
            cur_s = f"s{c_i}"
            l_lines.append(f"  have {cur_s} := checkNeuronList_append {prev_s} hNeur_{tag}_{l_idx}_c{c_i}")
            prev_s = cur_s
        l_lines.extend([
            f"  exact {prev_s}",
            "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        ])
        (SHARD_DIR / f"{prefix}_L{l_idx}.lean").write_text("\n".join(l_lines), encoding="utf-8")

    b_lines = [
        f"/- Child {tag} Top-Level Certificate Check for Proof2Branched -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        f"import {model_mod}",
        f"import {common_mod}",
        *[f"import {lm}" for lm in layer_mods],
        "",
        "set_option maxHeartbeats 0",
        "set_option maxRecDepth 100000",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        "open CertVerifier",
        "",
        f"theorem hIbp_{tag}_0 :",
        f"    ibpLayerCheck lay_0.weights lay_0.biases (pow2Int {model.w_bits}) ({B_work} - {model.w_bits}) {box_lo_expr} {box_hi_expr} = (ibpL_{tag}_0, ibpU_{tag}_0, true) := by decide",
        f"theorem hLo_{tag}_0 : listsLeBool lB_{tag}_0 ibpL_{tag}_0 = true := by decide",
        f"theorem hHi_{tag}_0 : listsLeBool ibpU_{tag}_0 uB_{tag}_0 = true := by decide",
        "",
        f"theorem hPre_{tag} : checkAllPreactAux acasModel.wBits acasCert_{tag}.B_work acasCert_{tag}.B_a acasCert_{tag}.B_lam {box_lo_expr} {box_hi_expr}",
        f"    acasModel.layers acasCert_{tag}.lBounds acasCert_{tag}.uBounds [] [] [] {box_lo_expr} {box_hi_expr} = true := by",
        f"  have step6 : checkAllPreactAux {model.w_bits} {B_work} {B_a} {B_lam} {box_lo_expr} {box_hi_expr} [lay_6] [] []",
        f"      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_{tag}_0, lB_{tag}_1, lB_{tag}_2, lB_{tag}_3, lB_{tag}_4, lB_{tag}_5] [uB_{tag}_0, uB_{tag}_1, uB_{tag}_2, uB_{tag}_3, uB_{tag}_4, uB_{tag}_5]",
        f"      (reluIntList lB_{tag}_5) (reluIntList uB_{tag}_5) = true := rfl",
        f"  have step5 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3, lay_4]) hIbp_{tag}_5 hLen_{tag}_5 hNeur_{tag}_5 step6",
        f"  have step4 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3]) hIbp_{tag}_4 hLen_{tag}_4 hNeur_{tag}_4 step5",
        f"  have step3 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2]) hIbp_{tag}_3 hLen_{tag}_3 hNeur_{tag}_3 step4",
        f"  have step2 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1]) hIbp_{tag}_2 hLen_{tag}_2 hNeur_{tag}_2 step3",
        f"  have step1 := checkAllPreactAux_step_mid (p := lay_0) (ps := []) hIbp_{tag}_1 hLen_{tag}_1 hNeur_{tag}_1 step2",
        f"  exact checkAllPreactAux_step_first hIbp_{tag}_0 hLo_{tag}_0 hHi_{tag}_0 step1",
        "",
        f"theorem hTail_{tag} :",
        "    let D_w := pow2Int acasModel.wBits",
        f"    let D_a := pow2Int acasCert_{tag}.B_a",
        f"    let D_lam := pow2Int acasCert_{tag}.B_lam",
        "    let targetA := targetC.map (· * D_a)",
        f"    let (A0, d0, okBw) := backwardOnFwd D_w D_lam (acasCert_{tag}.B_work - acasModel.wBits) {box_lo_expr}",
        f"                            acasModel.layers acasCert_{tag}.lBounds acasCert_{tag}.uBounds acasCert_{tag}.kappas targetA",
        f"    let lbCheck := evalLinearMinOnBox A0 d0 {box_lo_expr} {box_hi_expr}",
        f"    (!(acasModel.layers.isEmpty) && (acasModel.wBits ≤ acasCert_{tag}.B_work) && okBw && (A0 == acasCert_{tag}.A_lo) && (d0 == acasCert_{tag}.d_lo) &&",
        f"      (acasCert_{tag}.A_lo.length == {box_lo_expr}.length) && (acasCert_{tag}.lb_int ≤ lbCheck)) = true := by decide",
        "",
        f"theorem hPos_{tag} : decide (0 < acasCert_{tag}.lb_int + (rhsFloor - epsOnnx)) = true := by decide",
        "",
        f"theorem acasxu_{tag}_ok : checkBoxCert acasModel {box_lo_expr} {box_hi_expr} targetC (rhsFloor - epsOnnx) acasCert_{tag} = true := by",
        f"  have hLin := checkLinearLBCert_of_parts (m := acasModel) (xLo := {box_lo_expr}) (xHi := {box_hi_expr}) (targetC := targetC) (cert := acasCert_{tag}) hPre_{tag} hTail_{tag}",
        "  unfold checkBoxCert",
        f"  rw [hLin, hPos_{tag}]",
        "  rfl",
        "",
        "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
    ]
    (SHARD_DIR / f"{prefix}.lean").write_text("\n".join(b_lines), encoding="utf-8")


def main():
    w_bits = 24
    x_bits = 20
    B_work = 30
    B_a = 24
    B_lam = 16
    shift = B_work - x_bits
    D_x = 1 << x_bits
    D_tot = 1 << (B_a + B_work)

    cands = [
        ("ACASXU_run2a_5_5_batch_2000.onnx", "prop_4.vnnlib"),
        ("ACASXU_run2a_4_4_batch_2000.onnx", "prop_3.vnnlib"),
        ("ACASXU_run2a_4_9_batch_2000.onnx", "prop_4.vnnlib"),
    ]

    chosen = None
    for onnx_name, vnn_name in cands:
        model = fv.FastReLUMLP.from_onnx(str(BENCH_ACAS / onnx_name), w_bits=w_bits)
        specs = fv.parse_vnnlib_spec_exact(str(BENCH_ACAS / vnn_name), in_dim=model.in_dim, out_dim=model.out_dim)
        assert len(specs) == 1
        lo_f, hi_f, clauses = specs[0]
        assert len(clauses) == 1 and len(clauses[0]) >= 1

        x_lo_i, x_hi_i, _, _ = ev1._box_grids_from_exact(lo_f, hi_f, x_bits)
        xlo_b = [int(v) << shift for v in x_lo_i]
        xhi_b = [int(v) << shift for v in x_hi_i]

        probe_res = fv.exact_int_verify_fast(
            model, x_lo_i, x_hi_i, x_bits, [1] + [0] * (model.out_dim - 1),
            alphas_float=None, B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=True,
        )

        # Verify parent root genuinely fails EVERY clause even at 30-step float64 alpha-CROWN
        root_nets = []
        xl_p = np.array([v / D_x for v in x_lo_i], dtype=np.float64)
        xh_p = np.array([v / D_x for v in x_hi_i], dtype=np.float64)
        for k_idx, (c_f, rhs_f) in enumerate(clauses[0]):
            target_c = [int(v) for v in c_f]
            rhs_sc = (-rhs_f) * D_tot
            rhs_floor = rhs_sc.numerator // rhs_sc.denominator
            eps_onnx = fv.compute_onnx_perturbation_bound_exact(
                model, probe_res["u_b_int"], probe_res["x_lo_b"], probe_res["x_hi_b"], B_work, B_a, target_c
            )
            c_flt = np.array(target_c, dtype=np.float64)
            _, _, _, alp_root, _, _ = fv.alpha_crown_torch(model, xl_p, xh_p, c_flt, steps=30, dtype_str="float64", device="cpu")
            res_root = fv.exact_int_verify_fast(
                model, x_lo_i, x_hi_i, x_bits, target_c,
                alphas_float=alp_root, B_work=B_work, B_a=B_a, B_lam=B_lam, return_preact=False,
            )
            rn = res_root["lb_int"] + rhs_floor - eps_onnx
            root_nets.append(rn)
            print(f"Probe parent {onnx_name} | {vnn_name} k={k_idx}: root_net={rn}, eps_onnx={eps_onnx}")

        if max(root_nets) > 0:
            print(f"Skipping {onnx_name} | {vnn_name}: solved unbranched at root ({max(root_nets)} > 0)")
            continue

        best_cand = None
        for k_idx, (c_f, rhs_f) in enumerate(clauses[0]):
            target_c = [int(v) for v in c_f]
            rhs_sc = (-rhs_f) * D_tot
            rhs_floor = rhs_sc.numerator // rhs_sc.denominator
            eps_onnx = fv.compute_onnx_perturbation_bound_exact(
                model, probe_res["u_b_int"], probe_res["x_lo_b"], probe_res["x_hi_b"], B_work, B_a, target_c
            )
            c_flt = np.array(target_c, dtype=np.float64)
            root_net = root_nets[k_idx]

            for dim in range(model.in_dim):
                if x_hi_i[dim] - x_lo_i[dim] < 2:
                    continue
                mid_i = (x_lo_i[dim] + x_hi_i[dim]) // 2
                mid_b = int(mid_i) << shift
                xhi_L_i = list(x_hi_i); xhi_L_i[dim] = mid_i
                xlo_R_i = list(x_lo_i); xlo_R_i[dim] = mid_i
                xhi_L_b = list(xhi_b); xhi_L_b[dim] = mid_b
                xlo_R_b = list(xlo_b); xlo_R_b[dim] = mid_b

                xlL = np.array([v / D_x for v in x_lo_i], dtype=np.float64)
                xhL = np.array([v / D_x for v in xhi_L_i], dtype=np.float64)
                xlR = np.array([v / D_x for v in xlo_R_i], dtype=np.float64)
                xhR = np.array([v / D_x for v in x_hi_i], dtype=np.float64)
                _, _, _, alpL, _, _ = fv.alpha_crown_torch(model, xlL, xhL, c_flt, steps=20, dtype_str="float64", device="cpu")
                _, _, _, alpR, _, _ = fv.alpha_crown_torch(model, xlR, xhR, c_flt, steps=20, dtype_str="float64", device="cpu")

                certL = ctu.compute_linear_lb_cert_dict(model, xlo_b, xhi_L_b, target_c, B_work, B_a, B_lam, alphas_float=alpL)
                certR = ctu.compute_linear_lb_cert_dict(model, xlo_R_b, xhi_b, target_c, B_work, B_a, B_lam, alphas_float=alpR)
                netL = certL["lb_int"] + rhs_floor - eps_onnx
                netR = certR["lb_int"] + rhs_floor - eps_onnx
                if netL > 0 and netR > 0:
                    score = min(netL, netR)
                    if best_cand is None or score > best_cand[0]:
                        best_cand = (score, {
                            "onnx": onnx_name,
                            "vnnlib": vnn_name,
                            "clause_ineq_idx": k_idx,
                            "root_net_int": root_net,
                            "max_root_net_all_clauses_int": max(root_nets),
                            "model": model,
                            "xlo_b": xlo_b,
                            "xhi_b": xhi_b,
                            "xhi_L_b": xhi_L_b,
                            "xlo_R_b": xlo_R_b,
                            "split_dim": dim,
                            "split_mid_b": mid_b,
                            "split_mid_x_int": mid_i,
                            "target_c": target_c,
                            "rhs_floor": rhs_floor,
                            "eps_onnx": eps_onnx,
                            "certL": certL,
                            "certR": certR,
                            "netL": netL,
                            "netR": netR,
                        })
        if best_cand is not None:
            chosen = best_cand[1]
            break

    assert chosen is not None, "Could not find a 2-box (1-split) ACAS Xu candidate closing under Lean progressive CROWN!"

    m = chosen["model"]
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in SHARD_DIR.glob("Proof2Branched*.lean"):
        old_f.unlink()

    m_lines = [
        f"/- Shared Model & Domain for Branched 2-Box ACAS Xu Proof ({chosen['onnx']} | {chosen['vnnlib']}) -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        "open CertVerifier",
        "",
    ]
    lay_names = []
    for l_idx in range(m.num_layers):
        W = m.W_int[l_idx].tolist()
        b = m.b_int[l_idx].tolist()
        r_names = []
        for r_idx, row in enumerate(W):
            rn = f"w_{l_idx}_{r_idx}"
            r_names.append(rn)
            m_lines.append(f"def {rn} : List Int := {ctu._fmt_int_list(row)}")
        ln = f"lay_{l_idx}"
        lay_names.append(ln)
        m_lines.append(f"def {ln} : LayerSpec := {{ weights := [{', '.join(r_names)}], biases := {ctu._fmt_int_list(b)} }}")
    m_lines.extend([
        f"def mLayers : List LayerSpec := [{', '.join(lay_names)}]",
        f"def acasModel : DyadicMLP := {{ wBits := {m.w_bits}, layers := mLayers }}",
        f"def xLo : List Int := {ctu._fmt_int_list(chosen['xlo_b'])}",
        f"def xHi : List Int := {ctu._fmt_int_list(chosen['xhi_b'])}",
        f"def splitDim : Nat := {chosen['split_dim']}",
        f"def splitMid : Int := {chosen['split_mid_b']}",
        "def xHiL : List Int := replaceAtInt xHi splitDim splitMid",
        "def xLoR : List Int := replaceAtInt xLo splitDim splitMid",
        f"def targetC : List Int := {ctu._fmt_int_list(chosen['target_c'])}",
        f"def rhsFloor : Int := {chosen['rhs_floor']}",
        f"def epsOnnx : Int := {chosen['eps_onnx']}",
        "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
    ])
    (SHARD_DIR / "Proof2Branched_Model.lean").write_text("\n".join(m_lines), encoding="utf-8")

    _emit_child_branch("L", m, chosen["certL"], chosen["xlo_b"], chosen["xhi_L_b"], "xLo", "xHiL", B_work, B_a, B_lam)
    _emit_child_branch("R", m, chosen["certR"], chosen["xlo_R_b"], chosen["xhi_b"], "xLoR", "xHi", B_work, B_a, B_lam)

    top_lines = [
        f"/- Top-Level Branched 2-Box ONNX-Perturbed Proof ({chosen['onnx']} | {chosen['vnnlib']}) -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        "open CertVerifier",
        "",
        "theorem hBw : acasCert_R.B_work = acasCert_L.B_work := rfl",
        "theorem hBa : acasCert_R.B_a = acasCert_L.B_a := rfl",
        "",
        "theorem acasxu_branched_perturbed_sound (fOrig : List Frac → List Frac)",
        f"    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int {B_work}) (pow2Int_pos {B_work}))",
        f"    (hPert : -Frac.ofDyadic epsOnnx (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) ≤",
        "             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ acasModel x)) :",
        "    Frac.zero < dotIntFrac targetC (fOrig x) +",
        f"      Frac.ofDyadic rhsFloor (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=",
        "  theorem_input_split_perturbed_sound acasModel xLo xHi targetC rhsFloor epsOnnx",
        "    splitDim splitMid acasCert_L acasCert_R hBw hBa acasxu_L_ok acasxu_R_ok",
        "    fOrig x hx hPert",
        "",
        "#print axioms acasxu_branched_perturbed_sound",
        "end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
    ]
    (SHARD_DIR / "Proof2Branched.lean").write_text("\n".join(top_lines), encoding="utf-8")

    # Update AcasXuCert.lean umbrella cleanly
    umbrella = [
        "/- Auto-generated Parallel Umbrella for 2 Root + 1 Branched (2-Box) ACAS Xu ONNX-Perturbed Proofs -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof0",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof1",
        "import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched",
        "",
        "namespace CertVerifier.Benchmarks.AcasXuCert",
        "#print axioms Proof0.acasxu_perturbed_sound",
        "#print axioms Proof1.acasxu_perturbed_sound",
        "#print axioms Proof2Branched.acasxu_branched_perturbed_sound",
        "end CertVerifier.Benchmarks.AcasXuCert",
    ]
    (ctu.BENCH_LEAN_DIR / "AcasXuCert.lean").write_text("\n".join(umbrella), encoding="utf-8")

    print("Exported Proof2Branched shards cleanly; building CertVerifier.Benchmarks.AcasXuCert.Proof2Branched...")
    t0 = time.perf_counter()
    ok, compile_s, log = ctu.run_lake_build_module("CertVerifier.Benchmarks.AcasXuCert")
    print(f"Lake build AcasXuCert success={ok}, time={compile_s:.2f}s")
    for ln in log.splitlines():
        if "axioms" in ln or "error" in ln or "Build completed" in ln:
            print("  LEAN:", ln)
    assert ok and "sorryAx" not in log and "ofReduceBool" not in log, f"Proof2Branched build failed:\n{log[-2000:]}"

    out = {
        "onnx": chosen["onnx"],
        "vnnlib": chosen["vnnlib"],
        "clause_ineq_idx": chosen["clause_ineq_idx"],
        "root_net_int": str(chosen["root_net_int"]),
        "max_root_net_all_clauses_int": str(chosen["max_root_net_all_clauses_int"]),
        "w_bits": w_bits,
        "x_bits": x_bits,
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "split_dim": chosen["split_dim"],
        "split_mid_x_int": chosen["split_mid_x_int"],
        "split_mid_b": chosen["split_mid_b"],
        "eps_onnx_int": str(chosen["eps_onnx"]),
        "rhs_floor_int": str(chosen["rhs_floor"]),
        "left_lb_int": str(chosen["certL"]["lb_int"]),
        "left_net_margin_int": str(chosen["netL"]),
        "right_lb_int": str(chosen["certR"]["lb_int"]),
        "right_net_margin_int": str(chosen["netR"]),
        "num_boxes": 2,
        "compile_s": round(compile_s, 3),
        "lean_verified": True,
    }
    p_out = ctu.RESULTS_DIR / "exp_v1_branched_lean_proof.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {p_out}!")


if __name__ == "__main__":
    main()
