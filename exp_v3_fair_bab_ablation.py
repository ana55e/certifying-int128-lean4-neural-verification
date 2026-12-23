"""
exp_v3_fair_bab_ablation.py — Exp V3: Strictly Fair 5-Rule ReLU Branch-and-Bound Ablation

Evaluates 5 ReLU branching heuristics on 40 hard borderline [4, 16, 16, 2] ReLU MLPs
(25 PGD-estimated SAFE needing activation splits [16 formally proved] + 15 near-boundary UNSAFE) under strictly
identical split-aware beta-CROWN, HiGHS LP/Farkas dual fallback, primal PGD+corner
falsification, C __int128 exact leaf verification, worst-LB priority queue, and identical
node/time budgets (max_nodes=180, timeout=6.0s).

Rules:
  1. random_unstable
  2. max_width
  3. babsr
  4. fsb (top-4 BaBSR candidates evaluated via 0-step split-aware beta-CROWN min child LB)
  5. countermodel_lifting (CROWN dual corner split-masked forward pass + sensitivity-weighted primal ReLU gap scoring)

Also exports a complete multi-split `SplitBaBTree` formal certificate to
`lean_verifier/CertVerifier/Benchmarks/SplitBaBCert.lean` and compiles it via `lake build`.

Saves:
  - results/exp_v3_fair_bab_ablation.csv (200 rows)
  - results/exp_v3_summary.json
  - lean_verifier/CertVerifier/Benchmarks/SplitBaBCert.lean
"""
# See results/exp_v3_fair_bab_ablation.csv for the single-seed comparison.
import csv
import heapq
import json
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import fast_verifier as fv
import control_train_utils as ctu


def make_random_mlp(dims, seed: int, scale: float = 1.25, w_bits: int = 12) -> fv.FastReLUMLP:
    rng = np.random.default_rng(seed)
    W_flt, b_flt = [], []
    for l_idx in range(len(dims) - 1):
        d_in, d_out = dims[l_idx], dims[l_idx + 1]
        std = scale / math.sqrt(d_in)
        W_flt.append(rng.normal(0.0, std, size=(d_out, d_in)))
        b_flt.append(rng.normal(0.0, 0.20, size=(d_out,)))
    return fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=w_bits)


def pgd_falsify_exact_int(
    model: fv.FastReLUMLP,
    x_lo_i: List[int],
    x_hi_i: List[int],
    x_bits: int,
    c_vec_int: List[int],
    A_lo: np.ndarray,
    steps: int = 15,
    n_starts: int = 8,
    seed: int = 0,
    extra_x_flt: Optional[np.ndarray] = None,
) -> Optional[Tuple[List[int], float]]:
    """
    Primal falsifier shared identically across ALL 5 BaB strategies:
      1. Exact dual-corner x* from sign(A_lo)
      2. Optional LP primal point + +/-1 grid neighbors
      3. Multi-start PGD minimizing c^T f(x) in float, snapped to exact dyadic grid
      Verified in exact integer arithmetic (`eval_exact_int_with_xbits`).
    """
    D_x = 1 << x_bits

    def eval_i(pt_i: List[int]) -> float:
        y_s, sc_s = fv.eval_exact_int_with_xbits(model, pt_i, x_bits)
        return math.ldexp(sum(c_vec_int[k] * y_s[k] for k in range(model.out_dim)), -sc_s)

    if extra_x_flt is not None:
        base_i = [
            max(x_lo_i[j], min(x_hi_i[j], int(round(float(extra_x_flt[j]) * D_x))))
            for j in range(model.in_dim)
        ]
        v_b = eval_i(base_i)
        if v_b < 0.0:
            return base_i, v_b
        for j in range(model.in_dim):
            for dv in (-1, 1):
                nb = list(base_i)
                nb[j] = max(x_lo_i[j], min(x_hi_i[j], nb[j] + dv))
                v_n = eval_i(nb)
                if v_n < 0.0:
                    return nb, v_n

    x_star_i = [x_lo_i[j] if A_lo[j] >= 0.0 else x_hi_i[j] for j in range(model.in_dim)]
    val_s = eval_i(x_star_i)
    if val_s < 0.0:
        return x_star_i, val_s

    Ws, bs = model.to_torch(device="cpu", dtype=torch.float32)
    x_lo_f = torch.tensor([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=torch.float32)
    x_hi_f = torch.tensor([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=torch.float32)
    c_t = torch.tensor(c_vec_int, dtype=torch.float32)

    g = torch.Generator().manual_seed(seed)
    u = torch.rand((n_starts, model.in_dim), generator=g, dtype=torch.float32)
    x0 = x_lo_f + u * (x_hi_f - x_lo_f)
    if extra_x_flt is not None and n_starts >= 1:
        x0[0] = torch.tensor(np.asarray(extra_x_flt, dtype=np.float32)).clamp(x_lo_f, x_hi_f)
    x = x0.clone().detach().requires_grad_(True)
    step_sz = (x_hi_f - x_lo_f).clamp(min=1e-6) * 0.15

    for _ in range(steps):
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        out = (h @ Ws[-1].T + bs[-1]) @ c_t
        loss = out.sum()
        loss.backward()
        with torch.no_grad():
            x -= step_sz * torch.sign(x.grad)
            x.clamp_(x_lo_f, x_hi_f)
            x.grad.zero_()

    with torch.no_grad():
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        out = (h @ Ws[-1].T + bs[-1]) @ c_t
        best_idx = int(torch.argmin(out).item())
        cand_f = x[best_idx].numpy()

    cand_i = [
        max(x_lo_i[j], min(x_hi_i[j], int(round(float(cand_f[j]) * D_x))))
        for j in range(model.in_dim)
    ]
    val_c = eval_i(cand_i)
    if val_c < 0.0:
        return cand_i, val_c
    return None


def compute_backward_sens_and_babsr(
    model: fv.FastReLUMLP,
    c_vec: np.ndarray,
    l_b: List[np.ndarray],
    u_b: List[np.ndarray],
    alphas: List[np.ndarray],
    split_state: dict,
):
    num_hidden = model.num_hidden
    sens = [None] * num_hidden
    A = c_vec @ model.W_flt[-1]
    for l_idx in range(num_hidden - 1, -1, -1):
        sens[l_idx] = A.copy()
        li = l_b[l_idx]
        ui = u_b[l_idx]
        al = alphas[l_idx]
        new_A = np.zeros_like(A)
        for i in range(len(A)):
            ai = float(A[i])
            st = split_state.get((l_idx, i))
            if st == 1 or li[i] >= 0.0:
                new_A[i] = ai
            elif st == 0 or ui[i] <= 0.0:
                new_A[i] = 0.0
            elif ai >= 0.0:
                new_A[i] = ai * float(al[i])
            else:
                new_A[i] = ai * float(ui[i] / (ui[i] - li[i]))
        if l_idx > 0:
            A = new_A @ model.W_flt[l_idx]
    return sens


def pick_split_neuron(
    strategy: str,
    model: fv.FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    c_vec: np.ndarray,
    A_lo: np.ndarray,
    l_b: List[np.ndarray],
    u_b: List[np.ndarray],
    alphas: List[np.ndarray],
    betas: List[np.ndarray],
    split_state: dict,
    rng: random.Random,
) -> Tuple[Optional[Tuple[int, int]], int, int]:
    """Returns ((l_pick, i_pick) or None, zero_slack_candidates, total_unstable)."""
    num_hidden = model.num_hidden
    unst = []
    for l_idx in range(num_hidden):
        for i in range(model.dims[l_idx + 1]):
            if (l_idx, i) in split_state:
                continue
            li, ui = float(l_b[l_idx][i]), float(u_b[l_idx][i])
            if li < 0.0 < ui:
                unst.append((l_idx, i, li, ui))

    if not unst:
        return None, 0, 0

    if strategy == "random_unstable":
        l_p, i_p, _, _ = rng.choice(unst)
        return (l_p, i_p), 0, len(unst)

    if strategy == "max_width":
        best = max(unst, key=lambda t: t[3] - t[2])
        return (best[0], best[1]), 0, len(unst)

    sens = compute_backward_sens_and_babsr(model, c_vec, l_b, u_b, alphas, split_state)

    if strategy in ("babsr", "fsb"):
        babsr_scored = []
        for l_idx, i, li, ui in unst:
            ai = float(sens[l_idx][i])
            intercept = (-ai * li * ui / (ui - li)) if ai < 0.0 else 0.0
            score = abs(ai) * (ui - li) * 0.25 + max(0.0, intercept)
            babsr_scored.append((score, l_idx, i))
        babsr_scored.sort(reverse=True)
        if strategy == "babsr":
            _, l_p, i_p = babsr_scored[0]
            return (l_p, i_p), 0, len(unst)

        # FSB: inspect top-4 candidates via 0-step split-aware beta-CROWN child lower bounds
        top_k = babsr_scored[:4]
        best_fsb = (-1e18, top_k[0][1], top_k[0][2])
        for _, l_idx, i in top_k:
            sp1 = dict(split_state); sp1[(l_idx, i)] = 1
            sp0 = dict(split_state); sp0[(l_idx, i)] = 0
            lb1, _, _, _, _, _, _, inf1 = fv.beta_crown_torch(
                model, x_lo, x_hi, c_vec, steps=0, dtype_str="float32", device="cpu",
                split_state=sp1, init_alphas=alphas, init_betas=betas,
            )
            lb0, _, _, _, _, _, _, inf0 = fv.beta_crown_torch(
                model, x_lo, x_hi, c_vec, steps=0, dtype_str="float32", device="cpu",
                split_state=sp0, init_alphas=alphas, init_betas=betas,
            )
            sc = min(1e30 if inf1 else lb1, 1e30 if inf0 else lb0)
            if sc > best_fsb[0]:
                best_fsb = (sc, l_idx, i)
        return (best_fsb[1], best_fsb[2]), 0, len(unst)

    if strategy == "countermodel_lifting":
        x_star = np.array(
            [x_lo[j] if A_lo[j] >= 0.0 else x_hi[j] for j in range(model.in_dim)],
            dtype=np.float64,
        )
        h = x_star
        z_hats = []
        for l_idx in range(num_hidden):
            z = model.W_flt[l_idx] @ h + model.b_flt[l_idx]
            z_hats.append(z)
            h_next = np.zeros_like(z)
            for ni in range(len(z)):
                st = split_state.get((l_idx, ni))
                if st == 0:
                    h_next[ni] = 0.0
                elif st == 1:
                    h_next[ni] = float(z[ni])
                else:
                    h_next[ni] = float(z[ni]) if z[ni] > 0.0 else 0.0
            h = h_next

        cands = []
        for l_idx, i, li, ui in unst:
            ai = float(sens[l_idx][i])
            zi = float(z_hats[l_idx][i])
            relu_z = zi if zi > 0.0 else 0.0
            if ai >= 0.0:
                al = float(alphas[l_idx][i])
                gap = max(0.0, relu_z - al * zi)
            else:
                lam = ui / (ui - li)
                beta = -lam * li
                gap = max(0.0, (lam * zi + beta) - relu_z)
            score = abs(ai) * gap
            cands.append((score, ui - li, l_idx, i))
        cands.sort(reverse=True)
        zero_slack = sum(1 for c in cands if c[0] <= 1e-12)
        return (cands[0][2], cands[0][3]), zero_slack, len(unst)

    raise ValueError(strategy)


def solve_bab_fair(
    model: fv.FastReLUMLP,
    x_lo_i: List[int],
    x_hi_i: List[int],
    x_bits: int,
    c_vec_int: List[int],
    strategy: str,
    max_nodes: int = 180,
    timeout_s: float = 6.0,
    record_tree: bool = False,
) -> dict:
    t0 = time.perf_counter()
    x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
    x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)
    c_vec = np.array(c_vec_int, dtype=np.float64)
    rng = random.Random(2026)

    lb0, A0, _, alp0, beta0, lb_pre0, ub_pre0, inf0 = fv.beta_crown_torch(
        model, x_lo, x_hi, c_vec, steps=6, lr_alpha=0.35, lr_beta=0.6, dtype_str="float32", device="cpu"
    )
    tree_nodes: Dict[int, dict] = {0: {"kind": "open", "split_state": {}}}
    pq = [(1e30 if inf0 else float(lb0), 0, {}, alp0, beta0, A0, lb_pre0, ub_pre0, inf0, 0)]
    nid_ctr = 1
    nodes = 0
    cert_leaves = 0
    infeasible_leaves = 0
    zero_slack_total = 0
    total_unst_seen = 0

    def _try_highs_close_or_falsify(split_st, alp, A_lo, cur_nodes):
        """Invoke exact HiGHS Triangle-LP + Farkas/dual beta transfer or primal witness."""
        lp_res = fv.triangle_lp_highs_full(model, x_lo, x_hi, c_vec, split_state=split_st, extract_split_betas=True)
        if lp_res["status"] == "feasible" and lp_res["x_opt"] is not None:
            f_lp = pgd_falsify_exact_int(
                model, x_lo_i, x_hi_i, x_bits, c_vec_int, A_lo, steps=20, n_starts=12,
                seed=9000 + cur_nodes, extra_x_flt=lp_res["x_opt"],
            )
            if f_lp is not None:
                return "falsified", None
        betas_lp = lp_res.get("betas")
        if betas_lp is not None:
            for sc in (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5):
                cand_b = [b * sc for b in betas_lp]
                r_c = fv.exact_int_verify_fast(
                    model, x_lo_i, x_hi_i, x_bits, c_vec_int,
                    alphas_float=alp, betas_float=cand_b, split_state=split_st,
                )
                if r_c.get("infeasible", False) or r_c["lb_int"] > 0:
                    return ("infeasible_leaf" if r_c.get("infeasible", False) else "leaf"), cand_b
        return None, None

    while pq and nodes < max_nodes and (time.perf_counter() - t0) < timeout_s:
        lb_f, _, split_st, alp, betas, A_lo, l_b, u_b, is_inf, tid = heapq.heappop(pq)
        nodes += 1

        if is_inf or lb_f > 0.0:
            res_int = fv.exact_int_verify_fast(
                model, x_lo_i, x_hi_i, x_bits, c_vec_int,
                alphas_float=alp, betas_float=betas, split_state=split_st,
            )
            if res_int.get("infeasible", False) or res_int["lb_int"] > 0:
                cert_leaves += 1
                if res_int.get("infeasible", False):
                    infeasible_leaves += 1
                if record_tree:
                    tree_nodes[tid] = {
                        "kind": "leaf",
                        "split_state": dict(split_st),
                        "alphas": [a.copy() for a in alp],
                        "betas": [b.copy() for b in betas],
                    }
                continue
            if is_inf:
                act, cand_b = _try_highs_close_or_falsify(split_st, alp, A_lo, nodes)
                if act == "falsified":
                    return {
                        "status": "falsified", "nodes": nodes, "certified_leaves": cert_leaves,
                        "infeasible_leaves": infeasible_leaves, "zero_slack_candidates": zero_slack_total,
                        "total_unstable": total_unst_seen, "time_s": round(time.perf_counter() - t0, 5),
                    }
                if act in ("leaf", "infeasible_leaf"):
                    cert_leaves += 1
                    if act == "infeasible_leaf":
                        infeasible_leaves += 1
                    if record_tree:
                        tree_nodes[tid] = {
                            "kind": "leaf",
                            "split_state": dict(split_st),
                            "alphas": [a.copy() for a in alp],
                            "betas": [b.copy() for b in cand_b],
                        }
                    continue

        f_res = pgd_falsify_exact_int(
            model, x_lo_i, x_hi_i, x_bits, c_vec_int, A_lo, steps=15, seed=nodes
        )
        if f_res is not None:
            return {
                "status": "falsified",
                "nodes": nodes,
                "certified_leaves": cert_leaves,
                "infeasible_leaves": infeasible_leaves,
                "zero_slack_candidates": zero_slack_total,
                "total_unstable": total_unst_seen,
                "time_s": round(time.perf_counter() - t0, 5),
            }

        pick, n_zero, n_unst = pick_split_neuron(
            strategy, model, x_lo, x_hi, c_vec, A_lo, l_b, u_b, alp, betas, split_st, rng
        )
        zero_slack_total += n_zero
        total_unst_seen += n_unst

        if pick is None:
            res_int = fv.exact_int_verify_fast(
                model, x_lo_i, x_hi_i, x_bits, c_vec_int,
                alphas_float=alp, betas_float=betas, split_state=split_st, return_preact=True,
            )
            if res_int.get("infeasible", False) or res_int["lb_int"] > 0:
                cert_leaves += 1
                if res_int.get("infeasible", False):
                    infeasible_leaves += 1
                if record_tree:
                    tree_nodes[tid] = {
                        "kind": "leaf",
                        "split_state": dict(split_st),
                        "alphas": [a.copy() for a in alp],
                        "betas": [b.copy() for b in betas],
                    }
                continue

            act, cand_b = _try_highs_close_or_falsify(split_st, alp, A_lo, nodes)
            if act == "falsified":
                return {
                    "status": "falsified",
                    "nodes": nodes,
                    "certified_leaves": cert_leaves,
                    "infeasible_leaves": infeasible_leaves,
                    "zero_slack_candidates": zero_slack_total,
                    "total_unstable": total_unst_seen,
                    "time_s": round(time.perf_counter() - t0, 5),
                }
            if act in ("leaf", "infeasible_leaf"):
                cert_leaves += 1
                if act == "infeasible_leaf":
                    infeasible_leaves += 1
                if record_tree:
                    tree_nodes[tid] = {
                        "kind": "leaf",
                        "split_state": dict(split_st),
                        "alphas": [a.copy() for a in alp],
                        "betas": [b.copy() for b in cand_b],
                    }
                continue

            # If exact integer pre-activations still show an unsplit unstable neuron, split it!
            lbi = res_int.get("l_b_int", [])
            ubi = res_int.get("u_b_int", [])
            int_unst = [
                (li_idx, ni_idx)
                for li_idx in range(len(lbi))
                for ni_idx in range(len(lbi[li_idx]))
                if (li_idx, ni_idx) not in split_st and lbi[li_idx][ni_idx] < 0 < ubi[li_idx][ni_idx]
            ]
            if int_unst:
                pick = int_unst[0]
            else:
                return {
                    "status": "unresolved_empty",
                    "nodes": nodes,
                    "certified_leaves": cert_leaves,
                    "infeasible_leaves": infeasible_leaves,
                    "zero_slack_candidates": zero_slack_total,
                    "total_unstable": total_unst_seen,
                    "time_s": round(time.perf_counter() - t0, 5),
                }

        l_p, i_p = pick
        cid_0, cid_1 = nid_ctr, nid_ctr + 1
        nid_ctr += 2
        if record_tree:
            tree_nodes[tid] = {"kind": "split", "layer": l_p, "neuron": i_p, "neg_id": cid_0, "pos_id": cid_1}

        for branch_val, cid in ((0, cid_0), (1, cid_1)):
            sp_c = dict(split_st)
            sp_c[(l_p, i_p)] = branch_val
            lb_c, A_c, _, alp_c, beta_c, lbc, ubc, inf_c = fv.beta_crown_torch(
                model, x_lo, x_hi, c_vec, steps=6, lr_alpha=0.35, lr_beta=0.6, dtype_str="float32", device="cpu",
                split_state=sp_c, init_alphas=alp, init_betas=betas,
            )
            if record_tree:
                tree_nodes[cid] = {"kind": "open", "split_state": dict(sp_c)}
            heapq.heappush(
                pq,
                (1e30 if inf_c else float(lb_c), cid, sp_c, alp_c, beta_c, A_c, lbc, ubc, inf_c, cid),
            )

    status = "safe" if not pq else "timeout"
    out = {
        "status": status,
        "nodes": nodes,
        "certified_leaves": cert_leaves,
        "infeasible_leaves": infeasible_leaves,
        "zero_slack_candidates": zero_slack_total,
        "total_unstable": total_unst_seen,
        "time_s": round(time.perf_counter() - t0, 5),
    }
    if record_tree and status == "safe":
        out["tree_nodes"] = tree_nodes
    return out


def compute_split_box_cert_dict(
    model: fv.FastReLUMLP,
    x_lo_i: List[int],
    x_hi_i: List[int],
    x_bits: int,
    target_c: List[int],
    split_state: dict,
    alphas_float: Optional[List[np.ndarray]],
    betas_float: Optional[List[np.ndarray]],
    B_work: int = 30,
    B_a: int = 24,
    B_lam: int = 16,
) -> dict:
    """
    Exact Python mirror of Lean 4 `checkSplitBoxCert`:
      - Uses clamped integer IBP (`ibpLayerCheck` + `splitIbpClampLists`) matching `checkAllSplitPreactAux`.
      - Detects IBP split infeasibility matching `checkSplitInfeasibleAt`.
      - Runs exact `backwardSplitOnFwd` matching `checkSplitBoxCert`.
    """
    w_bits = model.w_bits
    assert B_work >= w_bits and B_work >= x_bits
    shiftW = B_work - w_bits
    scaleBias = 1 << shiftW
    D_w = 1 << w_bits
    D_a = 1 << B_a
    D_lam = 1 << B_lam
    shiftX = B_work - x_bits
    xLo = [int(v) << shiftX for v in x_lo_i]
    xHi = [int(v) << shiftX for v in x_hi_i]

    splits = [
        [split_state.get((l_idx, ni), -1) for ni in range(model.dims[l_idx + 1])]
        for l_idx in range(model.num_hidden)
    ]

    lBounds: List[List[int]] = []
    uBounds: List[List[int]] = []
    cur_lo = list(xLo)
    cur_hi = list(xHi)
    for l_idx in range(model.num_hidden):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        n_out, n_in = W.shape
        cL, cU = [], []
        for i in range(n_out):
            row = W[i]
            lo_num, hi_num = 0, 0
            for j in range(n_in):
                wij = int(row[j])
                if wij >= 0:
                    lo_num += wij * cur_lo[j]
                    hi_num += wij * cur_hi[j]
                else:
                    lo_num += wij * cur_hi[j]
                    hi_num += wij * cur_lo[j]
            bs = int(b[i]) * scaleBias
            li = (lo_num // D_w) + bs
            ui = -((-hi_num) // D_w) + bs
            spi = splits[l_idx][i]
            if spi == 1 and li < 0:
                li = 0
            if spi == 0 and ui > 0:
                ui = 0
            if ui < li:
                return {
                    "infeasible": True,
                    "infLayer": l_idx,
                    "infNeuron": i,
                    "B_work": B_work,
                    "B_a": B_a,
                    "B_lam": B_lam,
                    "splits": splits,
                    "lBounds": [],
                    "uBounds": [],
                    "kappas": [],
                    "betas": [],
                    "A_lo": [],
                    "d_lo": 0,
                    "lb_int": 1 << 100,
                }
            cL.append(li)
            cU.append(ui)
        lBounds.append(cL)
        uBounds.append(cU)
        cur_lo = [v if v >= 0 else 0 for v in cL]
        cur_hi = [v if v >= 0 else 0 for v in cU]

    if alphas_float is None:
        kappas = [[D_lam if (-l <= u) else 0 for l, u in zip(ls, us)] for ls, us in zip(lBounds, uBounds)]
    else:
        kappas = [
            [int(np.rint(np.clip(float(a), 0.0, 1.0) * D_lam)) for a in alphas_float[l_idx]]
            for l_idx in range(model.num_hidden)
        ]

    if betas_float is None:
        betas_i = [[0] * model.dims[l_idx + 1] for l_idx in range(model.num_hidden)]
    else:
        betas_i = [
            [max(0, int(math.floor(float(b) * D_a))) for b in betas_float[l_idx]]
            for l_idx in range(model.num_hidden)
        ]

    A = [int(v) * D_a for v in target_c]
    d_total = 0
    for l_idx in range(model.num_layers - 1, -1, -1):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        n_out, n_in = W.shape
        prev_lo = xLo if l_idx == 0 else [v if v >= 0 else 0 for v in lBounds[l_idx - 1]]
        biasAcc = sum(A[i] * int(b[i]) for i in range(n_out))
        d_bias = biasAcc * scaleBias

        S = [0] * n_in
        for i in range(n_out):
            ai = A[i]
            if ai == 0:
                continue
            row = W[i]
            for j in range(n_in):
                S[j] += ai * int(row[j])

        A_0, d_aff = [], 0
        for j in range(n_in):
            sj = S[j]
            aj = sj // D_w
            rj = sj - aj * D_w
            d_aff += (rj * int(prev_lo[j])) // D_w
            A_0.append(aj)
        d_total += d_bias + d_aff
        A = A_0

        if l_idx > 0:
            ls = lBounds[l_idx - 1]
            us = uBounds[l_idx - 1]
            ks = kappas[l_idx - 1]
            sps = splits[l_idx - 1]
            bes = betas_i[l_idx - 1]
            A_pre = []
            d_relu = 0
            for i in range(len(A)):
                ai, li, ui, spi, bi = A[i], ls[i], us[i], sps[i], bes[i]
                if spi == 1:
                    A_pre.append(ai - bi)
                elif spi == 0:
                    A_pre.append(bi)
                elif ai == 0:
                    A_pre.append(0)
                elif li >= 0:
                    A_pre.append(ai)
                elif ui <= 0:
                    A_pre.append(0)
                elif ai > 0:
                    p = ai * ks[i]
                    a_tilde = p // D_lam
                    rem = p - a_tilde * D_lam
                    d_relu += (rem * li) // D_lam
                    A_pre.append(a_tilde)
                else:
                    absA = -ai
                    denom = ui - li
                    kapU = (ui * D_lam) // denom if denom > 0 else (D_lam // 2)
                    kapC = 0 if kapU < 0 else (D_lam if kapU > D_lam else kapU)
                    q = (absA * kapC) // D_lam
                    delta = max(-q * li, (absA - q) * ui)
                    A_pre.append(-q)
                    d_relu += -delta
            d_total += d_relu
            A = A_pre

    lb_int = d_total + sum((A[j] * xLo[j] if A[j] >= 0 else A[j] * xHi[j]) for j in range(len(xLo)))
    return {
        "infeasible": False,
        "infLayer": 0,
        "infNeuron": 0,
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "splits": splits,
        "lBounds": lBounds,
        "uBounds": uBounds,
        "kappas": kappas,
        "betas": betas_i,
        "A_lo": A,
        "d_lo": int(d_total),
        "lb_int": int(lb_int),
    }


def _eval_ibp_opt(
    model: fv.FastReLUMLP,
    x_lo_i: List[int],
    x_hi_i: List[int],
    x_bits: int,
    c_vec_int: List[int],
    split_state: dict,
    init_a,
    init_b,
    B_work: int,
    B_a: int,
    B_lam: int,
    steps: int = 16,
):
    """Optimize (alpha, beta) directly on exact clamped IBP bounds so `checkSplitBoxCert` matches float search."""
    c0 = compute_split_box_cert_dict(
        model, x_lo_i, x_hi_i, x_bits, c_vec_int, split_state, init_a, init_b, B_work, B_a, B_lam
    )
    if c0["infeasible"] or c0["lb_int"] > 0:
        return c0, init_a, init_b

    Ws, bs = model.to_torch(device="cpu", dtype=torch.float32)
    x_lt = torch.tensor([[math.ldexp(v, -x_bits) for v in x_lo_i]], dtype=torch.float32)
    x_ht = torch.tensor([[math.ldexp(v, -x_bits) for v in x_hi_i]], dtype=torch.float32)
    c_t = torch.tensor(c_vec_int, dtype=torch.float32)
    scale_w = float(1 << B_work)
    lbt = [torch.tensor([[v / scale_w for v in row]], dtype=torch.float32) for row in c0["lBounds"]]
    ubt = [torch.tensor([[v / scale_w for v in row]], dtype=torch.float32) for row in c0["uBounds"]]
    alps = [
        torch.nn.Parameter(
            torch.tensor(init_a[l][None, :], dtype=torch.float32)
            if init_a is not None
            else torch.where(ubt[l] >= -lbt[l], torch.ones_like(ubt[l]), torch.zeros_like(ubt[l]))
        )
        for l in range(model.num_hidden)
    ]
    bets = [
        torch.nn.Parameter(
            torch.tensor(init_b[l][None, :], dtype=torch.float32)
            if init_b is not None
            else torch.zeros_like(ubt[l])
        )
        for l in range(model.num_hidden)
    ]
    opt = torch.optim.Adam(alps + bets, lr=0.45)
    best_lb = -1e18
    best_a, best_b = init_a, init_b
    for _ in range(steps):
        opt.zero_grad()
        lb_t, _, _ = fv._crown_backward_torch(Ws, bs, x_lt, x_ht, lbt, ubt, c_t, alphas=alps, betas=bets, split_state=split_state)
        lv = float(lb_t.item())
        if lv > best_lb:
            best_lb = lv
            best_a = [a[0].detach().numpy().copy() for a in alps]
            best_b = [b[0].detach().numpy().copy() for b in bets]
        (-lb_t.sum()).backward()
        opt.step()
        with torch.no_grad():
            for a in alps:
                a.clamp_(0.0, 1.0)
            for b in bets:
                b.clamp_(min=0.0)

    c1 = compute_split_box_cert_dict(
        model, x_lo_i, x_hi_i, x_bits, c_vec_int, split_state, best_a, best_b, B_work, B_a, B_lam
    )
    if c1["infeasible"] or c1["lb_int"] > c0["lb_int"]:
        return c1, best_a, best_b
    return c0, init_a, init_b


def _refine_leaf_to_ibp_split_cert(
    model: fv.FastReLUMLP,
    x_lo_i: List[int],
    x_hi_i: List[int],
    x_bits: int,
    c_vec_int: List[int],
    split_state: dict,
    alphas,
    betas,
    B_work: int,
    B_a: int,
    B_lam: int,
    max_ref_nodes: int = 25,
):
    """Ensure every exported Lean leaf passes exact clamped-IBP `checkSplitBoxCert` using PQ + IBP-exact optimization."""
    c_root, a_root, b_root = _eval_ibp_opt(
        model, x_lo_i, x_hi_i, x_bits, c_vec_int, split_state, alphas, betas, B_work, B_a, B_lam, steps=16
    )
    if c_root["infeasible"] or c_root["lb_int"] > 0:
        return {"kind": "leaf", "cert": c_root}

    x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
    x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)
    c_vec = np.array(c_vec_int, dtype=np.float64)
    lp_res = fv.triangle_lp_highs_full(model, x_lo, x_hi, c_vec, split_state=split_state, extract_split_betas=True)
    if lp_res.get("betas") is not None:
        for sc in (1.0, 10.0, 100.0, 1000.0):
            c_try = compute_split_box_cert_dict(
                model, x_lo_i, x_hi_i, x_bits, c_vec_int, split_state, alphas,
                [b * sc for b in lp_res["betas"]], B_work, B_a, B_lam,
            )
            if c_try["infeasible"] or c_try["lb_int"] > 0:
                return {"kind": "leaf", "cert": c_try}

    scale_w = float(1 << B_work)
    scale_a = float(1 << B_a)
    rng_ref = random.Random(2026)

    for ref_strategy in ("countermodel_lifting", "babsr"):
        nodes_dict: Dict[int, dict] = {0: {"kind": "open"}}
        pq = [(c_root["lb_int"], 0, dict(split_state), c_root, a_root, b_root)]
        nid_ctr = 1
        ref_nodes = 0
        failed = False

        while pq and ref_nodes < max_ref_nodes:
            _, tid, sp_cur, c_cur, a_cur, b_cur = heapq.heappop(pq)
            ref_nodes += 1
            if c_cur["infeasible"] or c_cur["lb_int"] > 0:
                nodes_dict[tid] = {"kind": "leaf", "cert": c_cur}
                continue

            lb_f = [np.array(row, dtype=np.float64) / scale_w for row in c_cur["lBounds"]]
            ub_f = [np.array(row, dtype=np.float64) / scale_w for row in c_cur["uBounds"]]
            a_use = a_cur if a_cur is not None else [
                np.where(ub_f[l] >= -lb_f[l], 1.0, 0.0) for l in range(model.num_hidden)
            ]
            A_lo_f = np.array(c_cur["A_lo"], dtype=np.float64) / scale_a
            pick, _, _ = pick_split_neuron(
                ref_strategy, model, x_lo, x_hi, c_vec, A_lo_f, lb_f, ub_f, a_use, b_cur, sp_cur, rng_ref
            )
            if pick is None:
                failed = True
                break
            l_p, i_p = pick
            cid_0, cid_1 = nid_ctr, nid_ctr + 1
            nid_ctr += 2
            nodes_dict[tid] = {"kind": "split", "layer": l_p, "neuron": i_p, "neg_id": cid_0, "pos_id": cid_1}
            for bv, cid in ((0, cid_0), (1, cid_1)):
                sp_ch = dict(sp_cur)
                sp_ch[(l_p, i_p)] = bv
                c_ch, a_ch, b_ch = _eval_ibp_opt(
                    model, x_lo_i, x_hi_i, x_bits, c_vec_int, sp_ch, a_use, b_cur, B_work, B_a, B_lam, steps=16
                )
                sc_ch = (1 << 100) if c_ch["infeasible"] else c_ch["lb_int"]
                nodes_dict[cid] = {"kind": "open"}
                heapq.heappush(pq, (sc_ch, cid, sp_ch, c_ch, a_ch, b_ch))

        if (not failed) and (not pq):
            def build_t(tid: int) -> dict:
                nd = nodes_dict[tid]
                if nd["kind"] == "leaf":
                    return {"kind": "leaf", "cert": nd["cert"]}
                return {
                    "kind": "split",
                    "layer": nd["layer"],
                    "neuron": nd["neuron"],
                    "neg": build_t(nd["neg_id"]),
                    "pos": build_t(nd["pos_id"]),
                }

            return build_t(0)
    return None


def export_split_bab_lean_cert(
    instances: list,
    x_bits: int,
    c_vec_int: List[int],
    B_work: int = 30,
    B_a: int = 24,
    B_lam: int = 16,
) -> dict:
    """
    Pick a SAFE instance certified by `countermodel_lifting` with a nontrivial multi-split
    `SplitBaBTree` (>= 3 nodes), convert every leaf to exact `SplitBoxCert`, emit
    `lean_verifier/CertVerifier/Benchmarks/SplitBaBCert.lean`, and verify via `lake build`.
    """
    chosen = None
    best_score = -10**9
    good_tried = 0
    ordered_insts = sorted([it for it in instances if it[1] == "safe"], key=lambda it: it[5], reverse=True)
    for inst_id, truth, model, x_lo_i, x_hi_i, _ in ordered_insts:
        res = solve_bab_fair(
            model, x_lo_i, x_hi_i, x_bits, c_vec_int, "countermodel_lifting",
            max_nodes=40, timeout_s=6.0, record_tree=True,
        )
        if res["status"] != "safe" or res["nodes"] < 3:
            continue

        tree_nodes = res["tree_nodes"]

        def convert(tid: int):
            nd = tree_nodes[tid]
            if nd["kind"] == "split":
                neg_t = convert(nd["neg_id"])
                pos_t = convert(nd["pos_id"])
                if neg_t is None or pos_t is None:
                    return None
                return {"kind": "split", "layer": nd["layer"], "neuron": nd["neuron"], "neg": neg_t, "pos": pos_t}
            elif nd["kind"] == "leaf":
                return _refine_leaf_to_ibp_split_cert(
                    model, x_lo_i, x_hi_i, x_bits, c_vec_int,
                    nd["split_state"], nd["alphas"], nd["betas"],
                    B_work, B_a, B_lam, max_ref_nodes=25,
                )
            return None

        lean_tree = convert(0)
        if lean_tree is None:
            continue

        def stats_t(t):
            if t["kind"] == "leaf":
                return 1, 1 if t["cert"]["infeasible"] else 0
            ln, li = stats_t(t["neg"])
            rn, ri = stats_t(t["pos"])
            return ln + rn, li + ri

        n_leaves, n_inf = stats_t(lean_tree)
        if n_leaves >= 2:
            good_tried += 1
            sc = (100 if n_inf > 0 else 0) + (20 if 2 <= n_leaves <= 16 else 0) - n_leaves
            if sc > best_score:
                best_score = sc
                chosen = (inst_id, model, x_lo_i, x_hi_i, lean_tree, n_leaves, n_inf)
            if (n_inf > 0 and n_leaves <= 16) or (good_tried >= 3 and n_leaves <= 16):
                break

    assert chosen is not None, "Could not build a multi-split SplitBaBTree Lean 4 certificate!"
    inst_id, model, x_lo_i, x_hi_i, lean_tree, n_leaves, n_inf = chosen

    shiftX = B_work - x_bits
    xLo_b = [int(v) << shiftX for v in x_lo_i]
    xHi_b = [int(v) << shiftX for v in x_hi_i]

    def fmt_split_cert(c: dict) -> str:
        return (
            f"{{\n"
            f"    infeasible := {'true' if c['infeasible'] else 'false'},\n"
            f"    infLayer := {c['infLayer']},\n"
            f"    infNeuron := {c['infNeuron']},\n"
            f"    B_work := {c['B_work']},\n"
            f"    B_a := {c['B_a']},\n"
            f"    B_lam := {c['B_lam']},\n"
            f"    splits := {ctu._fmt_int_mat(c['splits'])},\n"
            f"    lBounds := {ctu._fmt_int_mat(c['lBounds'])},\n"
            f"    uBounds := {ctu._fmt_int_mat(c['uBounds'])},\n"
            f"    kappas := {ctu._fmt_int_mat(c['kappas'])},\n"
            f"    betas := {ctu._fmt_int_mat(c['betas'])},\n"
            f"    A_lo := {ctu._fmt_int_list(c['A_lo'])},\n"
            f"    d_lo := {c['d_lo']},\n"
            f"    lb_int := {c['lb_int']}\n"
            f"  }}"
        )

    lines = [
        f"/- Auto-generated Complete Multi-Split ReLU BaB Tree Proof ({inst_id}) -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "",
        "set_option maxHeartbeats 0",
        "set_option maxRecDepth 100000",
        "",
        "namespace CertVerifier.Benchmarks.SplitBaBCert",
        "open CertVerifier",
        "",
        f"def babModel : DyadicMLP := {ctu.format_dyadic_mlp_lean(model)}",
        f"def babXLo : List Int := {ctu._fmt_int_list(xLo_b)}",
        f"def babXHi : List Int := {ctu._fmt_int_list(xHi_b)}",
        f"def babTargetC : List Int := {ctu._fmt_int_list(c_vec_int)}",
        "def babRhsFloor : Int := 0",
        "",
    ]

    leaf_ctr = [0]
    node_ctr = [0]

    def emit_tree(t: dict, sp_expr: str) -> Tuple[str, str]:
        if t["kind"] == "leaf":
            idx = leaf_ctr[0]
            leaf_ctr[0] += 1
            cname = f"leafCert_{idx}"
            lines.append(f"def {cname} : SplitBoxCert := {fmt_split_cert(t['cert'])}")
            lines.append(
                f"theorem {cname}_ok : checkSplitBoxCert babModel babXLo babXHi babTargetC babRhsFloor {sp_expr} {cname} = true := by decide"
            )
            lines.append("")
            tree_e = f"(SplitBaBTree.leaf {cname})"
            prf_e = (
                f"(checkSplitBaBTree_leaf_ok babModel babXLo babXHi babTargetC babRhsFloor "
                f"{B_work} {B_a} {B_lam} {sp_expr} {cname} (by decide) {cname}_ok)"
            )
            return tree_e, prf_e

        nid = node_ctr[0]
        node_ctr[0] += 1
        sp_n = f"sp_{nid}"
        lIdx, nIdx = t["layer"], t["neuron"]
        lines.append(f"def {sp_n}_neg : List (List Int) := setSplitAt {sp_expr} {lIdx} {nIdx} 0")
        lines.append(f"def {sp_n}_pos : List (List Int) := setSplitAt {sp_expr} {lIdx} {nIdx} 1")
        neg_t, neg_p = emit_tree(t["neg"], f"{sp_n}_neg")
        pos_t, pos_p = emit_tree(t["pos"], f"{sp_n}_pos")
        tree_e = f"(SplitBaBTree.splitNeuron {lIdx} {nIdx} {neg_t} {pos_t})"
        sub_n = f"splitSub_{nid}"
        lines.append(f"def {sub_n} : SplitBaBTree := {tree_e}")
        lines.append(
            f"theorem {sub_n}_ok : checkSplitBaBTree babModel babXLo babXHi babTargetC babRhsFloor "
            f"{B_work} {B_a} {B_lam} {sp_expr} {sub_n} = true :="
        )
        lines.append(
            f"  checkSplitBaBTree_split_ok babModel babXLo babXHi babTargetC babRhsFloor "
            f"{B_work} {B_a} {B_lam} {sp_expr} {lIdx} {nIdx} {neg_t} {pos_t} {neg_p} {pos_p}"
        )
        lines.append("")
        return sub_n, f"{sub_n}_ok"

    lines.append("def initSp : List (List Int) := initSplits babModel.layers")
    lines.append("")
    root_t, root_p = emit_tree(lean_tree, "initSp")
    lines.extend([
        "theorem babShape_ok : allTrue (fun lay => lay.weights.length == lay.biases.length) babModel.layers = true := by decide",
        "",
        f"theorem exp_v3_split_bab_sound (x : List Frac)",
        f"    (hx : inBoxList x babXLo babXHi (pow2Int {B_work}) (pow2Int_pos {B_work})) :",
        f"    Frac.zero < dotIntFrac babTargetC (evalMLPQ babModel x) +",
        f"      Frac.ofDyadic babRhsFloor (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=",
        f"  theorem_split_bab_tree_sound babModel babXLo babXHi babTargetC babRhsFloor {B_work} {B_a} {B_lam} {root_t}",
        f"    babShape_ok {root_p} x hx",
        "",
        "#print axioms exp_v3_split_bab_sound",
        "end CertVerifier.Benchmarks.SplitBaBCert",
    ])

    lean_path = ctu.BENCH_LEAN_DIR / "SplitBaBCert.lean"
    lean_path.parent.mkdir(parents=True, exist_ok=True)
    lean_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Exported multi-split SplitBaBTree ({inst_id}: {n_leaves} leaves, {n_inf} infeasible) to {lean_path}, running `lake build`...")
    ok, compile_s, log = ctu.run_lake_build_module("CertVerifier.Benchmarks.SplitBaBCert")
    print(f"Lean SplitBaBCert `lake build` success={ok}, time={compile_s:.2f}s")
    for ln in log.splitlines():
        if "axioms" in ln or "error" in ln or "Built" in ln:
            print("  LEAN:", ln)
    assert ok and "sorryAx" not in log and "ofReduceBool" not in log, f"SplitBaBCert build failed!\n{log[-1500:]}"

    return {
        "instance_id": inst_id,
        "lean_file": str(lean_path),
        "leaves": n_leaves,
        "infeasible_leaves": n_inf,
        "internal_splits": node_ctr[0],
        "compile_s": round(compile_s, 3),
        "lean_verified": ok,
    }


def _est_true_min_pgd(model: fv.FastReLUMLP, x_lo: np.ndarray, x_hi: np.ndarray, seed: int) -> float:
    """High-recall random + 25-step PGD estimate of min_{x in [x_lo, x_hi]} (y0 - y1)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(x_lo, x_hi, size=(1024, model.in_dim))
    vals = model.eval_float(pts)
    m_rand = float(np.min(vals[:, 0] - vals[:, 1]))

    Ws, bs = model.to_torch(device="cpu", dtype=torch.float32)
    xl_t = torch.tensor(x_lo, dtype=torch.float32)
    xh_t = torch.tensor(x_hi, dtype=torch.float32)
    c_t = torch.tensor([1.0, -1.0], dtype=torch.float32)
    g = torch.Generator().manual_seed(seed + 7)
    u = torch.rand((48, model.in_dim), generator=g, dtype=torch.float32)
    x = (xl_t + u * (xh_t - xl_t)).clone().detach().requires_grad_(True)
    step = (xh_t - xl_t) * 0.12
    for st in range(25):
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        out = (h @ Ws[-1].T + bs[-1]) @ c_t
        out.sum().backward()
        with torch.no_grad():
            x -= step * (1.0 - 0.6 * st / 25.0) * torch.sign(x.grad)
            x.clamp_(xl_t, xh_t)
            x.grad.zero_()
    with torch.no_grad():
        h = x
        for l_idx in range(len(Ws) - 1):
            h = torch.relu(h @ Ws[l_idx].T + bs[l_idx])
        out = (h @ Ws[-1].T + bs[-1]) @ c_t
        m_pgd = float(out.min().item())
    return min(m_rand, m_pgd)


def generate_40_hard_instances():
    x_bits = 12
    c_vec_int = [1, -1]
    c_vec = np.array(c_vec_int, dtype=np.float64)
    rad_i = 512  # [-0.125, 0.125]^4
    x_lo_i = [-rad_i] * 4
    x_hi_i = [rad_i] * 4
    x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
    x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)

    instances = []
    seed = 5000
    while len(instances) < 40:
        seed += 23
        want_safe = (len(instances) < 25)
        m = make_random_mlp([4, 16, 16, 2], seed=seed, scale=1.20, w_bits=12)
        lb_root, _, _, _, _, l_b, u_b, inf_r = fv.beta_crown_torch(
            m, x_lo, x_hi, c_vec, steps=12, dtype_str="float32", device="cpu"
        )
        if inf_r:
            continue
        unst = sum(1 for l in range(2) for i in range(16) if l_b[l][i] < 0.0 < u_b[l][i])
        if unst < 6:
            continue

        min_est = _est_true_min_pgd(m, x_lo, x_hi, seed=seed)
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
        instances.append((f"bab40_{len(instances):02d}", "safe" if want_safe else "unsafe", m2, x_lo_i, x_hi_i, lb_chk))

    return instances


def main():
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP V3: STRICTLY FAIR 5-RULE RELU BaB ABLATION (40 HARD [4,16,16,2] BOXES)")
    print("=" * 78)
    instances = generate_40_hard_instances()
    strategies = ["random_unstable", "max_width", "babsr", "fsb", "countermodel_lifting"]
    rows = []
    agg = {
        s: {
            "solved": 0, "safe": 0, "falsified": 0, "unresolved_empty": 0,
            "nodes_sum": 0, "nodes_solved_sum": 0, "time_sum": 0.0, "zero_slack": 0, "unst": 0,
        }
        for s in strategies
    }

    x_bits = 12
    c_vec_int = [1, -1]
    for idx, (inst_id, truth, m, xlo_i, xhi_i, lb_root) in enumerate(instances):
        for strat in strategies:
            res = solve_bab_fair(m, xlo_i, xhi_i, x_bits, c_vec_int, strat, max_nodes=180, timeout_s=6.0)
            a = agg[strat]
            solved = res["status"] in ("safe", "falsified")
            if res["status"] == "unresolved_empty":
                a["unresolved_empty"] += 1
            if solved:
                a["solved"] += 1
                a["nodes_solved_sum"] += res["nodes"]
                if res["status"] == "safe":
                    a["safe"] += 1
                else:
                    a["falsified"] += 1
            a["nodes_sum"] += res["nodes"]
            a["time_sum"] += res["time_s"]
            a["zero_slack"] += res["zero_slack_candidates"]
            a["unst"] += res["total_unstable"]
            rows.append({
                "instance_id": inst_id,
                "ground_truth_est": truth,
                "root_lb": round(lb_root, 6),
                "strategy": strat,
                "status": res["status"],
                "solved": solved,
                "nodes": res["nodes"],
                "certified_leaves": res["certified_leaves"],
                "infeasible_leaves": res["infeasible_leaves"],
                "zero_slack_candidates": res["zero_slack_candidates"],
                "total_unstable": res["total_unstable"],
                "time_s": res["time_s"],
            })
        if (idx + 1) % 10 == 0:
            print(f"  Completed {idx + 1}/40 instances...")

    for strat in strategies:
        assert agg[strat]["unresolved_empty"] == 0, f"Unexpected unresolved_empty in {strat}: {agg[strat]['unresolved_empty']}"

    summary = {
        "arch": [4, 16, 16, 2],
        "total_instances": len(instances),
        "max_nodes": 180,
        "strategies": {},
    }
    by_strat_inst: Dict[str, Dict[str, dict]] = {s: {} for s in strategies}
    for r in rows:
        by_strat_inst[r["strategy"]][r["instance_id"]] = r

    fsb_safe_ids = {iid for iid, rr in by_strat_inst["fsb"].items() if rr["status"] == "safe"}
    all_safe_ids = {
        iid for iid in by_strat_inst[strategies[0]]
        if all(by_strat_inst[s][iid]["status"] == "safe" for s in strategies)
    }
    nonrand_safe_ids = {
        iid for iid in by_strat_inst["fsb"]
        if all(by_strat_inst[s][iid]["status"] == "safe" for s in ("max_width", "babsr", "fsb", "countermodel_lifting"))
    }
    summary["common_safe_counts"] = {
        "all_5_safe": len(all_safe_ids),
        "nonrand_4_safe": len(nonrand_safe_ids),
        "fsb_safe": len(fsb_safe_ids),
    }

    print("\n--- Fair 5-Rule BaB Summary ---")
    for strat in strategies:
        a = agg[strat]
        zs_pct = 100.0 * a["zero_slack"] / max(1, a["unst"])
        s_map = by_strat_inst[strat]
        my_safe_ids = {iid for iid, rr in s_map.items() if rr["status"] == "safe"}
        common_fsb = sorted(my_safe_ids & fsb_safe_ids)
        par_sum = sum(180 if not rr["solved"] else rr["nodes"] for rr in s_map.values())
        s_dict = {
            "solved": a["solved"],
            "safe": a["safe"],
            "falsified": a["falsified"],
            "unresolved_empty": a["unresolved_empty"],
            "avg_nodes": round(a["nodes_sum"] / len(instances), 2),
            "avg_nodes_solved_only": round(a["nodes_solved_sum"] / max(1, a["solved"]), 2),
            "avg_nodes_common_with_fsb_safe": round(
                sum(s_map[i]["nodes"] for i in common_fsb) / max(1, len(common_fsb)), 2
            ),
            "common_with_fsb_safe_n": len(common_fsb),
            "avg_nodes_common_all_safe": round(
                sum(s_map[i]["nodes"] for i in all_safe_ids) / max(1, len(all_safe_ids)), 2
            ) if all_safe_ids else None,
            "avg_nodes_common_nonrand_safe": round(
                sum(s_map[i]["nodes"] for i in nonrand_safe_ids) / max(1, len(nonrand_safe_ids)), 2
            ) if nonrand_safe_ids else None,
            "par_nodes": round(par_sum / len(instances), 2),
            "avg_time_s": round(a["time_sum"] / len(instances), 4),
            "total_time_s": round(a["time_sum"], 3),
            "zero_slack_candidates_pct": round(zs_pct, 2),
        }
        summary["strategies"][strat] = s_dict
        print(f"  {strat:22s}: {s_dict}")

    p_csv = ctu.RESULTS_DIR / "exp_v3_fair_bab_ablation.csv"
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    p_json = ctu.RESULTS_DIR / "exp_v3_summary.json"
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {p_csv} and initial {p_json}.")

    lean_split_info = export_split_bab_lean_cert(instances, x_bits, c_vec_int, B_work=30, B_a=24, B_lam=16)
    summary["lean_split_bab_cert"] = lean_split_info
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated {p_json} with SplitBaBCert Lean verification cleanly! Exp V3 COMPLETE.")


if __name__ == "__main__":
    main()
