"""
exp_c2_pathtracking_and_cbf.py — Exp C2:
  Part A: 2D Path-Tracking Dubins Lyapunov (uses deg-5 sin, deg-4 cos, 1/(R - d_e), bilinear envelopes
          + saturated pure-ReLU steering controller + exact `PlantProgram` + full `checkROACover` Lean proof)
  Part B: 2D Nonlinear Obstacle-Avoidance Neural CBF (`checkCBFFullSafety`: gap-free `DyadicCBFTree` +
          gap-free `DyadicObsTree` + `PlantProgram` + `theorem_cbf_cover_sound`)
Exports BOTH as standalone verified Lean 4 modules:
  - `CertVerifier/Benchmarks/PathTrackingCert.lean`
  - `CertVerifier/Benchmarks/CBFSafetyCert.lean`
and compiles both via `lake.exe build`.
"""
# See PathTrackingCert.lean and CBFSafetyCert.lean under lean_verifier/CertVerifier/Benchmarks/.
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

import fast_verifier as fv
import control_train_utils as ctu

ROOT = Path(__file__).resolve().parent


def make_dubins_dyn_trace(B_work: int, B_dyn: int, aux_bits: int = 6):
    def dyn_trace_fn(x_lo_b, x_hi_b, ctrl_certs):
        b = ctu.DynTraceBuilder(x_lo_b, x_hi_b, B_work, B_dyn, ctrl_certs)
        r0 = b.state(0)  # d_e
        r1 = b.state(1)  # theta_e
        r2 = b.ctrl(0, 0)  # u
        r3 = b.sinStep(r1, aux_bits=aux_bits)
        r4 = b.cosStep(r1, aux_bits=aux_bits)
        r5 = b.linComb(1, [(-1, r0)], 4)        # R - d_e = 4 - d_e
        r6 = b.invStep(r5)                       # 1 / (4 - d_e)
        r7 = b.mulStep(r4, r6)                   # cos(theta_e) / (4 - d_e)
        # dt = 1/16, v = 1, ff = 1/4:
        # y0 = (16*d_e + sin(theta_e))/16
        # y1 = (64*theta_e + 4*u - 4*cos(theta_e)/(4 - d_e) + 1)/64
        r8 = b.linComb(16, [(16, r0), (1, r3)], 0)
        r9 = b.linComb(64, [(64, r1), (4, r2), (-4, r7)], 1)
        return b.finish([r8, r9])
    return dyn_trace_fn


def make_cbf_dyn_trace(B_work: int, B_dyn: int):
    def dyn_trace_fn(x_lo_b, x_hi_b, ctrl_certs):
        b = ctu.DynTraceBuilder(x_lo_b, x_hi_b, B_work, B_dyn, ctrl_certs)
        r0 = b.state(0)  # x1
        r1 = b.state(1)  # x2
        r2 = b.mulStep(r0, r0)  # x1^2
        r3 = b.mulStep(r1, r1)  # x2^2
        r4 = b.linComb(1, [(1, r2), (1, r3)], 0)  # r^2
        r5 = b.mulStep(r0, r4)  # x1 * r^2
        r6 = b.mulStep(r1, r4)  # x2 * r^2
        # dt = 1/16:
        # y0 = x1 + (1/16)*(0.5*(1-r^2)*x1 - x2) = (33*x1 - 2*x2 - x1*r^2)/32
        # y1 = x2 + (1/16)*(0.5*(1-r^2)*x2 + x1) = (2*x1 + 33*x2 - x2*r^2)/32
        r7 = b.linComb(32, [(33, r0), (-2, r1), (-1, r5)], 0)
        r8 = b.linComb(32, [(2, r0), (33, r1), (-1, r6)], 0)
        return b.finish([r7, r8])
    return dyn_trace_fn


def build_gapfree_cbf_and_obs_trees(
    H_fast: fv.FastReLUMLP,
    cbf_trace_fn,
    dom_lo_f: List[float],
    dom_hi_f: List[float],
    centers: List[Tuple[int, int]],
    B_obs: int,
    rad2_num: int,
    B_work: int = 18,
    B_a: int = 14,
    B_lam: int = 10,
    B_dyn: int = 18,
    one_minus_alpha_num: int = 3,
    B_alpha: int = 2,
    max_cells: int = 4000,
) -> Tuple[ctu.KDNode, ctu.KDNode, dict]:
    """
    Build 100% GAP-FREE `DyadicCBFTree` and `DyadicObsTree` covering the ENTIRE square domain
    `[dom_lo_f, dom_hi_f]` using exact C/Lean-synced enclosures!
    """
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    D_al = 1 << B_alpha
    D_obs = 1 << B_obs
    dom_lo_b = [int(round(v * D_b)) for v in dom_lo_f]
    dom_hi_b = [int(round(v * D_b)) for v in dom_hi_f]

    # 1. Build gap-free DyadicCBFTree: every leaf is either `.outsideSafe` (H < 0) or `.leaf` (y in dom & CBF inv)
    cbf_root = ctu.KDNode(list(dom_lo_b), list(dom_hi_b))
    cbf_queue = [cbf_root]
    cbf_out_cnt = 0
    cbf_leaf_cnt = 0
    cbf_uncert = 0

    while cbf_queue:
        if cbf_out_cnt + cbf_leaf_cnt + len(cbf_queue) > max_cells:
            cbf_uncert += len(cbf_queue)
            for nd in cbf_queue:
                nd.kind = "uncertified"
            break
        nd = cbf_queue.pop(0)
        lo, hi = nd.x_lo_b, nd.x_hi_b

        # First test `.outsideSafe`: is H(x) < 0 everywhere on [lo, hi]?
        c_neg = ctu.compute_ibp_only_linear_lb_cert_dict(H_fast, lo, hi, [-1], B_work, B_a, B_lam)
        if c_neg["lb_int"] <= 0:
            c_neg = ctu.compute_linear_lb_cert_dict(H_fast, lo, hi, [-1], B_work, B_a, B_lam)
        if c_neg["lb_int"] > 0:
            nd.kind = "outsideSafe"
            nd.cert_neg_h = c_neg
            cbf_out_cnt += 1
            continue

        # Otherwise test `.leaf`: y in dom and (1 - alpha) H(x) <= H(y)
        try:
            _, _, Af, bf, ef = cbf_trace_fn(lo, hi, [])
            ylo, yhi = ctu.image_box_from_int_enclosure(Af, bf, ef, lo, hi, B_work=B_work, B_dyn=B_dyn)
            y_in_dom = all(dom_lo_b[j] <= ylo[j] and yhi[j] <= dom_hi_b[j] for j in range(2))
            if y_in_dom:
                payload = ctu.build_verified_cbf_cell_dict(
                    H_fast, None, [1], lo, hi,
                    one_minus_alpha_num, B_alpha, B_work, B_a, B_lam, B_dyn,
                    cbf_trace_fn, dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b,
                )
                nd.kind = "leaf"
                nd.cbf_payload = payload
                cbf_leaf_cnt += 1
                continue
        except (ValueError, RuntimeError):
            pass

        widths = [hi[j] - lo[j] for j in range(2)]
        sd = 0 if widths[0] >= widths[1] else 1
        if widths[sd] < 2:
            nd.kind = "uncertified"
            cbf_uncert += 1
            continue
        mid = (lo[sd] + hi[sd]) // 2
        hi1 = list(hi); hi1[sd] = mid
        lo2 = list(lo); lo2[sd] = mid
        nd.kind = "split"
        nd.split_dim = sd
        nd.split_mid = mid
        nd.left = ctu.KDNode(list(lo), hi1)
        nd.right = ctu.KDNode(lo2, list(hi))
        cbf_queue.append(nd.left)
        cbf_queue.append(nd.right)

    # 2. Build gap-free DyadicObsTree: every leaf is `.outsideBall` OR `.insideObs` (H(x) < 0)
    obs_root = ctu.KDNode(list(dom_lo_b), list(dom_hi_b))
    obs_queue = [obs_root]
    obs_ball_out_cnt = 0
    obs_in_cnt = 0
    obs_uncert = 0

    def box_outside_ball_py(lo_b, hi_b) -> bool:
        sum_r = 0
        for idx, c_num in centers:
            lo_gap = lo_b[idx] * D_obs - c_num * D_b
            hi_gap = c_num * D_b - hi_b[idx] * D_obs
            g = lo_gap if lo_gap > 0 else (hi_gap if hi_gap > 0 else 0)
            sum_r += g * g
        return rad2_num * (D_b * D_b) < sum_r

    while obs_queue:
        if obs_ball_out_cnt + obs_in_cnt + len(obs_queue) > max_cells:
            obs_uncert += len(obs_queue)
            for nd in obs_queue:
                nd.kind = "uncertified"
            break
        nd = obs_queue.pop(0)
        lo, hi = nd.x_lo_b, nd.x_hi_b

        if box_outside_ball_py(lo, hi):
            nd.kind = "outsideBall"
            obs_ball_out_cnt += 1
            continue

        c_neg = ctu.compute_ibp_only_linear_lb_cert_dict(H_fast, lo, hi, [-1], B_work, B_a, B_lam)
        if c_neg["lb_int"] <= 0:
            c_neg = ctu.compute_linear_lb_cert_dict(H_fast, lo, hi, [-1], B_work, B_a, B_lam)
        if c_neg["lb_int"] > 0:
            nd.kind = "insideObs"
            nd.cert_neg_h = c_neg
            obs_in_cnt += 1
            continue

        widths = [hi[j] - lo[j] for j in range(2)]
        sd = 0 if widths[0] >= widths[1] else 1
        if widths[sd] < 2:
            nd.kind = "uncertified"
            obs_uncert += 1
            continue
        mid = (lo[sd] + hi[sd]) // 2
        hi1 = list(hi); hi1[sd] = mid
        lo2 = list(lo); lo2[sd] = mid
        nd.kind = "split"
        nd.split_dim = sd
        nd.split_mid = mid
        nd.left = ctu.KDNode(list(lo), hi1)
        nd.right = ctu.KDNode(lo2, list(hi))
        obs_queue.append(nd.left)
        obs_queue.append(nd.right)

    print(
        f"    [Gap-free CBF] cbf_outsideSafe={cbf_out_cnt} cbf_safeLeaf={cbf_leaf_cnt} uncert={cbf_uncert} | "
        f"obs_inside={obs_in_cnt} obs_outsideBall={obs_ball_out_cnt} obs_uncert={obs_uncert}"
    )
    metrics = {
        "cbf_outside_safe_cells": cbf_out_cnt,
        "cbf_safe_invariance_cells": cbf_leaf_cnt,
        "cbf_uncert": cbf_uncert,
        "obs_inside_cells": obs_in_cnt,
        "obs_outside_ball_cells": obs_ball_out_cnt,
        "obs_uncert": obs_uncert,
        "one_minus_alpha": one_minus_alpha_num / float(D_al),
        "obs_rad2": rad2_num / float(D_obs * D_obs),
    }
    return cbf_root, obs_root, metrics


def main():
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP C2: 2D PATH-TRACKING DUBINS + GAP-FREE 2D OBSTACLE CBF (FULL LEAN 4)")
    print("=" * 78)

    # =========================================================================
    # Part A: 2D Path-Tracking Dubins on circular path of radius R = 4.0, v = 1.0
    # =========================================================================
    dt_f = Fraction(1, 16)
    dt_flt = float(dt_f)
    R_f = Fraction(4)
    R_flt = 4.0
    v_f = Fraction(1)
    v_flt = 1.0
    ff_f = v_f / R_f  # 1/4 feedforward curvature
    u_max = 1.15      # Pure-ReLU steering correction saturation cap

    A_d = np.array([
        [1.0, dt_flt * v_flt],
        [-dt_flt * v_flt / (R_flt * R_flt), 1.0],
    ], dtype=np.float64)
    B_d = np.array([[0.0], [dt_flt]], dtype=np.float64)
    Q = np.diag([4.0, 2.0])
    R_cost = np.array([[0.04]])
    K_lqr, P_lqr = ctu.solve_discrete_lqr(A_d, B_d, Q, R_cost)
    print(f"Dubins LQR Gain K = {K_lqr.ravel().round(4)}, u_max = {u_max}")

    def dubins_step_torch(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        de = x[:, 0:1]
        th = x[:, 1:2]
        de_n = de + dt_flt * v_flt * torch.sin(th)
        omega_ctrl = float(ff_f) + u
        th_n = th + dt_flt * (omega_ctrl - (v_flt * torch.cos(th)) / torch.clamp(R_flt - de, min=1.0))
        return torch.cat([de_n, th_n], dim=-1)

    dom_lo = np.array([-0.75, -0.75], dtype=np.float64)
    dom_hi = np.array([0.75, 0.75], dtype=np.float64)
    eq_r = 0.04

    rng_bnd = np.random.default_rng(1)
    bnd_pts = rng_bnd.uniform(dom_lo, dom_hi, size=(4000, 2))
    bnd_pts[:1000, 0] = dom_lo[0]; bnd_pts[1000:2000, 0] = dom_hi[0]
    bnd_pts[2000:3000, 1] = dom_lo[1]; bnd_pts[3000:, 1] = dom_hi[1]
    rho_lqr_bnd = float(np.min(np.sqrt(np.sum((bnd_pts @ P_lqr) * bnd_pts, axis=1))))

    V_fast, ctrl_fast, train_info = ctu.train_lyapunov_and_controller(
        dim=2,
        step_torch_fn=dubins_step_torch,
        x_min=dom_lo,
        x_max=dom_hi,
        P_lqr=P_lqr,
        V_dims=[2, 12, 12, 1],
        ctrl_dims=[2, 8, 1],
        K_lqr=K_lqr,
        u_clip=np.array([u_max], dtype=np.float64),
        eq_radius=eq_r,
        rho_target=0.82 * rho_lqr_bnd,
        w_bits=11,
        warm_steps=950,
        cegis_rounds=12,
        round_steps=160,
        batch_size=2048,
        decrease_rate=0.015,
        seed=99,
        verbose=True,
    )

    rng = np.random.default_rng(19)
    b1 = rng.uniform(dom_lo, dom_hi, size=(8000, 2))
    b1[:2000, 0] = dom_lo[0]; b1[2000:4000, 0] = dom_hi[0]
    b1[4000:6000, 1] = dom_lo[1]; b1[6000:, 1] = dom_hi[1]
    v_bnd_min = float(V_fast.eval_float(b1).min())
    rho_roa = 0.80 * v_bnd_min
    nonlin = ctu.measure_control_nonlinearity(V_fast, ctrl_fast, dom_lo.tolist(), dom_hi.tolist(), rho=rho_roa, u_clip=[u_max])
    print(f"Dubins Boundary min V={v_bnd_min:.4f} -> rho={rho_roa:.4f}")
    print(f"Dubins Nonlinearity diagnostics: {nonlin}")
    assert nonlin["v_distinct_activation_patterns"] >= 8
    assert nonlin["ctrl_saturation_frac"] > 0.05, f"Expected active steering saturation > 5%, got {nonlin}"

    def dubins_dyn_env(x_lo_f, x_hi_f, Au, bu, eu):
        s_sin, c_sin, e_sin = fv.exact_rational_sin_envelope(x_lo_f[1], x_hi_f[1])
        A_f0 = [Fraction(1), dt_f * v_f * s_sin]
        b_f0 = dt_f * v_f * c_sin
        e_f0 = dt_f * v_f * e_sin

        s_cos, c_cos, e_cos = fv.exact_rational_cos_envelope(x_lo_f[1], x_hi_f[1])
        A_inv, d_inv, e_inv = fv.exact_rational_inv_envelope(
            [Fraction(-1), Fraction(0)], R_f, Fraction(0), x_lo_f, x_hi_f
        )
        A_inv, d_inv, e_inv = fv.dyadic_enclose_affine(A_inv, d_inv, e_inv, x_lo_f, x_hi_f, bits=22)
        A_rat, d_rat, e_rat = fv.exact_rational_bilinear_envelope(
            [Fraction(0), s_cos], c_cos, e_cos,
            A_inv, d_inv, e_inv,
            x_lo_f, x_hi_f,
        )
        A_f1 = [
            dt_f * (Au[0][0] - v_f * A_rat[0]),
            Fraction(1) + dt_f * (Au[0][1] - v_f * A_rat[1]),
        ]
        b_f1 = dt_f * (ff_f + bu[0] - v_f * d_rat)
        e_f1 = dt_f * (eu[0] + v_f * e_rat)
        return [A_f0, A_f1], [b_f0, b_f1], [e_f0, e_f1]

    B_work, B_a, B_lam, B_dyn = 18, 14, 10, 18
    D_b = 1 << B_work
    D_tot = 1 << (B_a + B_work)
    dubins_trace_fn = make_dubins_dyn_trace(B_work, B_dyn, aux_bits=6)

    root, kd_stats = ctu.certify_lyapunov_kdtree(
        V_model=V_fast,
        dom_lo_f=dom_lo.tolist(),
        dom_hi_f=dom_hi.tolist(),
        eq_lo_f=[-eq_r, -eq_r],
        eq_hi_f=[eq_r, eq_r],
        dyn_envelope_fn=dubins_dyn_env,
        ctrl_model=ctrl_fast,
        rho_bound=rho_roa,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        max_cells=25000,
        batch_chunk=256,
        verbose=True,
        enforce_pos_and_dom=True,
        dyn_trace_fn=dubins_trace_fn,
    )
    print(f"\nPath-Tracking C __int128 Stats: {json.dumps(kd_stats, indent=2)}")
    assert kd_stats["certified_volume_frac"] == 1.0 and kd_stats["uncertified"] == 0, "Dubins did not reach 100%!"

    eq_lo_b = [int(math.floor(-eq_r * D_b)), int(math.floor(-eq_r * D_b))]
    eq_hi_b = [int(math.ceil(eq_r * D_b)), int(math.ceil(eq_r * D_b))]
    rho_int = int(math.floor(rho_roa * D_tot))
    eq_root = ctu.certify_eq_ball_kdtree(
        V_model=V_fast, ctrl_model=ctrl_fast, dyn_trace_fn=dubins_trace_fn,
        eq_lo_b=eq_lo_b, eq_hi_b=eq_hi_b, dom_lo_b=root.x_lo_b, dom_hi_b=root.x_hi_b,
        rho_int=rho_int, B_work=B_work, B_a=B_a, B_lam=B_lam, B_dyn=B_dyn,
    )
    dummy_cc = ctu.compute_ctrl_certs_for_box(ctrl_fast, eq_lo_b, eq_hi_b, B_work, B_a, B_lam, ibp_only=True)
    dubins_prog, _, _, _, _ = dubins_trace_fn(eq_lo_b, eq_hi_b, dummy_cc)

    dubins_lean_out = ctu.BENCH_LEAN_DIR / "PathTrackingCert.lean"
    dubins_exp = ctu.export_lean_full_roa_benchmark(
        out_path=dubins_lean_out,
        module_name="CertVerifier.Benchmarks.PathTrackingCert",
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        c_V=[1],
        plant_prog=dubins_prog,
        dyn_trace_fn=dubins_trace_fn,
        root=root,
        eq_root=eq_root,
        eq_lo_b=eq_lo_b,
        eq_hi_b=eq_hi_b,
        rho_int=rho_int,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        shard_threshold=16,
    )
    print(f"Exported FULL Dubins ROA cert: {dubins_exp}, running `lake.exe build`...")
    ok_dub, dub_s, dub_log = ctu.run_lake_build_module("CertVerifier.Benchmarks.PathTrackingCert")
    print(f"Dubins Lean `lake build` success={ok_dub} time={dub_s:.2f}s")
    for line in dub_log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  DUBINS LEAN:", line)
    assert ok_dub and "sorryAx" not in dub_log, f"Dubins Lean build failed!\n{dub_log[-1500:]}"

    # =========================================================================
    # Part B: 2D Gap-Free Obstacle-Avoidance Neural CBF (`checkCBFFullSafety`)
    # =========================================================================
    print("\nTraining & Certifying 2D Gap-Free Obstacle-Avoidance Neural CBF...")
    cbf_dt_f = Fraction(1, 16)
    cbf_dt = float(cbf_dt_f)
    cbf_dom_lo_f = [-1.75, -1.75]
    cbf_dom_hi_f = [1.75, 1.75]

    def cbf_step_torch(x: torch.Tensor) -> torch.Tensor:
        r2 = torch.sum(x * x, dim=-1, keepdim=True)
        x1, x2 = x[:, 0:1], x[:, 1:2]
        dx1 = 0.5 * (1.0 - r2) * x1 - x2
        dx2 = 0.5 * (1.0 - r2) * x2 + x1
        return torch.cat([x1 + cbf_dt * dx1, x2 + cbf_dt * dx2], dim=-1)

    H_fast, cbf_train_info = ctu.train_neural_cbf(
        cbf_step_torch,
        h_dims=[2, 16, 16, 1],
        x_min=np.array(cbf_dom_lo_f, dtype=np.float32),
        x_max=np.array(cbf_dom_hi_f, dtype=np.float32),
        h_analytic_fn=lambda x: torch.clamp(torch.sum(x * x, dim=-1, keepdim=True) - 0.36, max=0.80),
        obs_mask_fn=lambda x: torch.sum(x * x, dim=-1, keepdim=True) <= 0.3125,
        safe_mask_fn=lambda x: torch.sum(x * x, dim=-1, keepdim=True) >= 0.34,
        one_minus_alpha=0.625,
        w_bits=11,
        steps=2600,
        verbose=True,
    )

    cbf_trace_fn = make_cbf_dyn_trace(B_work, B_dyn)
    cbf_dom_lo_b = [int(round(v * D_b)) for v in cbf_dom_lo_f]
    cbf_dom_hi_b = [int(round(v * D_b)) for v in cbf_dom_hi_f]
    cbf_prog, _, _, _, _ = cbf_trace_fn(cbf_dom_lo_b, cbf_dom_hi_b, [])

    # Obstacle ball ||x||^2 <= 5/16 = 0.3125 (B_obs=2, D_obs=4, rad2Num=5)
    centers = [(0, 0), (1, 0)]
    B_obs, rad2_num = 2, 5
    cbf_root, obs_root, cbf_stats = build_gapfree_cbf_and_obs_trees(
        H_fast, cbf_trace_fn, cbf_dom_lo_f, cbf_dom_hi_f,
        centers=centers, B_obs=B_obs, rad2_num=rad2_num,
        B_work=B_work, B_a=B_a, B_lam=B_lam, B_dyn=B_dyn,
        one_minus_alpha_num=5, B_alpha=3, max_cells=4000,
    )
    assert cbf_stats["cbf_uncert"] == 0 and cbf_stats["obs_uncert"] == 0, "Gap-free CBF did not reach 100%!"

    cbf_lean_out = ctu.BENCH_LEAN_DIR / "CBFSafetyCert.lean"
    cbf_exp = ctu.export_lean_cbf_full_safety_benchmark(
        out_path=cbf_lean_out,
        module_name="CertVerifier.Benchmarks.CBFSafetyCert",
        H_model=H_fast,
        ctrl_model=None,
        c_h=[1],
        plant_prog=cbf_prog,
        cbf_root=cbf_root,
        obs_root=obs_root,
        dom_lo_b=cbf_dom_lo_b,
        dom_hi_b=cbf_dom_hi_b,
        centers=centers,
        B_obs=B_obs,
        rad2_num=rad2_num,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        shard_threshold=56,
    )
    print(f"Exported FULL Gap-Free CBF Lean cert: {cbf_exp}, running `lake.exe build`...")
    ok_cbf, cbf_s, cbf_log = ctu.run_lake_build_module("CertVerifier.Benchmarks.CBFSafetyCert")
    print(f"CBF Lean `lake build` success={ok_cbf} time={cbf_s:.2f}s")
    for line in cbf_log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  CBF LEAN:", line)
    assert ok_cbf and "sorryAx" not in cbf_log, f"CBF Lean build failed!\n{cbf_log[-1500:]}"

    summary = {
        "benchmark": "Exp C2: 2D Path-Tracking Dubins Lyapunov + Gap-Free 2D Obstacle-Avoidance Neural CBF",
        "partA_dubins": {
            "domain": [dom_lo.tolist(), dom_hi.tolist()],
            "rho_roa": rho_roa,
            "u_max": u_max,
            "R": R_flt,
            "v": v_flt,
            "dt": dt_flt,
            "train_info": train_info,
            "nonlinearity": nonlin,
            "kd_stats": kd_stats,
            "lean_export": dubins_exp,
            "lean_verified": ok_dub,
            "lean_compile_s": dub_s,
        },
        "partB_cbf": {
            "domain": [cbf_dom_lo_f, cbf_dom_hi_f],
            "train_info": cbf_train_info,
            "cbf_stats": cbf_stats,
            "lean_export": cbf_exp,
            "lean_verified": ok_cbf,
            "lean_compile_s": cbf_s,
        },
        "lean_verified": ok_dub and ok_cbf,
        "lean_compile_s": dub_s + cbf_s,
    }
    out_json = ctu.RESULTS_DIR / "exp_c2_pathtracking_and_cbf.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save visualization data for Fig 3
    dub_leaves = ctu.collect_kd_leaves(root)
    dub_boxes = [
        {
            "kind": nd.kind,
            "x_lo": [v / float(D_b) for v in nd.x_lo_b],
            "x_hi": [v / float(D_b) for v in nd.x_hi_b],
        }
        for nd in dub_leaves
    ]
    # 6 interior-ROA (<= 0.90*rho) across all 4 quadrants + axes + 2 near-boundary (<= 0.98*rho)
    dubins_init_s0s = [
        [0.08, 0.32], [-0.15, 0.46], [-0.08, -0.32], [0.15, -0.48],
        [0.0, 0.42], [0.0, -0.42], [-0.20, 0.19], [0.20, -0.34],
    ]
    dub_trajs = []
    dub_traj_meta = []
    for s0 in dubins_init_s0s:
        cur = np.array(s0, dtype=np.float64)
        v0 = float(V_fast.eval_float(cur.reshape(1, -1))[0, 0])
        assert v0 <= 0.98 * rho_roa, f"Dubins trajectory start {s0} outside ROA ({v0:.4f} > {rho_roa:.4f})"
        dub_traj_meta.append({"s0": list(s0), "v0": v0, "v0_over_rho": v0 / rho_roa, "in_roa": v0 <= rho_roa})
        path = [cur.tolist()]
        for _ in range(140):
            u_val = float(ctrl_fast.eval_float(cur.reshape(1, -1))[0, 0])
            om = float(ff_f) + u_val
            nxt = np.array([
                cur[0] + dt_flt * v_flt * math.sin(cur[1]),
                cur[1] + dt_flt * (om - v_flt * math.cos(cur[1]) / (R_flt - cur[0])),
            ], dtype=np.float64)
            cur = nxt
            path.append(cur.tolist())
        dub_trajs.append(path)

    cbf_trajs = []
    for s0 in [[0.7, 0.0], [0.0, 0.7], [-0.7, 0.0], [0.0, -0.7], [1.4, 1.2], [-1.4, -1.2], [-1.3, 1.3], [1.3, -1.3]]:
        cur = np.array(s0, dtype=np.float64)
        path = [cur.tolist()]
        for _ in range(120):
            r2 = cur[0] ** 2 + cur[1] ** 2
            dx1 = 0.5 * (1.0 - r2) * cur[0] - cur[1]
            dx2 = 0.5 * (1.0 - r2) * cur[1] + cur[0]
            cur = np.array([cur[0] + cbf_dt * dx1, cur[1] + cbf_dt * dx2], dtype=np.float64)
            path.append(cur.tolist())
        cbf_trajs.append(path)

    cbf_boxes = []
    for nd in ctu.collect_kd_leaves(cbf_root):
        cbf_boxes.append({
            "kind": nd.kind,
            "x_lo": [v / float(D_b) for v in nd.x_lo_b],
            "x_hi": [v / float(D_b) for v in nd.x_hi_b],
        })

    (ctu.RESULTS_DIR / "exp_c2_viz.json").write_text(
        json.dumps({
            "dubins_boxes": dub_boxes,
            "dubins_trajs": dub_trajs,
            "dubins_traj_meta": dub_traj_meta,
            "cbf_boxes": cbf_boxes,
            "cbf_trajs": cbf_trajs,
            "eq_r": eq_r,
            "rho_roa": rho_roa,
            "obs_rad": math.sqrt(rad2_num / float(1 << (2 * B_obs))),
        }),
        encoding="utf-8",
    )
    print(f"\nSaved {out_json} cleanly! Exp C2 COMPLETE.")


if __name__ == "__main__":
    main()
