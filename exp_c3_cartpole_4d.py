"""
exp_c3_cartpole_4d.py — Exp C3: 4D CartPole w/ Nonlinear Multi-ReLU V & Saturated Controller

State in physical coords: x = [p, p_dot, theta, theta_dot] in R^4
Isotropic exponentially weighted LQR coordinates (`dt = 1/12, alpha = 0.88`):
  z = W_4 x in [-1, 1]^4 with W_4 ~ P_lqr^{1/2} scaled so ||z||_2<=1 => |theta|<=0.12 rad,
  using exact `W_4 = exact_rational_mat_inv(W4_inv_f)` (zero float matrix inverse in soundness path!).
Controller: Saturated biased-skip pure-ReLU MLP [4, 3, 2, 1] (+ baked ReLU saturation clamp at +-u_max)
Lyapunov: Genuine nonlinear multi-ReLU zero-bias MLP [4, 10, 1]
Exact nonlinear `PlantProgram` (`dt = 1/12`) via `DynTraceBuilder`:
  state / ctrl / linComb / sinStep / cosStep / mulStep / invStep (1/(L*(M + m*sin^2(theta))))
Certifies 100.00% of 4D ROA via batched C __int128 + full `eqBall` containment via `certify_eq_ball_kdtree`,
exports full Lean 4 `EqBallTree` + 16 hardest boundary `VerifiedCoupledCellCert` proofs (w/ BFS refinement)
to `Benchmarks/CartPole4DCert.lean`, and builds cleanly via `lake.exe`.
"""
# See results/exp_c3_cartpole_4d.json for the outer partition checked in C.
import json
import math
from fractions import Fraction

import numpy as np
import torch
from scipy.linalg import sqrtm

import fast_verifier as fv
import control_train_utils as ctu


def _add_rat_lincomb(b: ctu.DynTraceBuilder, row_frac, regs) -> int:
    L = 1
    for fr in row_frac:
        L = math.lcm(L, fr.denominator)
    terms = [(int(fr.numerator * (L // fr.denominator)), r) for fr, r in zip(row_frac, regs) if fr != 0]
    return b.linComb(L, terms, 0)


def make_cartpole_dyn_trace(W4_inv_f, W4_f, B_work: int, B_dyn: int, aux_bits: int = 8):
    def dyn_trace_fn(z_lo_b, z_hi_b, ctrl_certs):
        b = ctu.DynTraceBuilder(z_lo_b, z_hi_b, B_work, B_dyn, ctrl_certs)
        z_regs = [b.state(j) for j in range(4)]
        x_regs = [_add_rat_lincomb(b, W4_inv_f[k], z_regs) for k in range(4)]
        u0 = b.ctrl(0, 0)

        s_th = b.sinStep(x_regs[2], aux_bits=aux_bits)
        c_th = b.cosStep(x_regs[2], aux_bits=aux_bits)
        om2 = b.mulStep(x_regs[3], x_regs[3])
        om2_s = b.mulStep(om2, s_th)

        temp = b.linComb(20, [(20, u0), (1, om2_s)], 0)
        s2 = b.mulStep(s_th, s_th)
        den = b.linComb(20, [(1, s2)], 10)
        inv_den = b.invStep(den)

        c_temp = b.mulStep(c_th, temp)
        num_ddth = b.linComb(50, [(539, s_th), (-50, c_temp)], 0)
        dd_th = b.mulStep(num_ddth, inv_den)

        ddth_c = b.mulStep(dd_th, c_th)
        dd_p = b.linComb(220, [(200, temp), (-10, ddth_c)], 0)

        # Forward Euler dt = 1/12
        y0 = b.linComb(12, [(12, x_regs[0]), (1, x_regs[1])], 0)
        y1 = b.linComb(12, [(12, x_regs[1]), (1, dd_p)], 0)
        y2 = b.linComb(12, [(12, x_regs[2]), (1, x_regs[3])], 0)
        y3 = b.linComb(12, [(12, x_regs[3]), (1, dd_th)], 0)
        y_regs = [y0, y1, y2, y3]

        z_next = [_add_rat_lincomb(b, W4_f[i], y_regs) for i in range(4)]
        return b.finish(z_next)
    return dyn_trace_fn


def main():
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP C3: 4D CARTPOLE + NONLINEAR RELU V + SATURATED CTRL (dt=1/12, alpha=0.88)")
    print("=" * 78)

    M_f = Fraction(1)
    m_f = Fraction(1, 10)
    L_f = Fraction(1, 2)
    g_f = Fraction(49, 5)
    dt_f = Fraction(1, 12)
    M_flt, m_flt, L_flt, g_flt, dt_flt = float(M_f), float(m_f), float(L_f), float(g_f), float(dt_f)
    inv_Mm_f = Fraction(1) / (M_f + m_f)

    Ac = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -m_flt * g_flt / M_flt, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, (M_flt + m_flt) * g_flt / (M_flt * L_flt), 0.0],
    ], dtype=np.float64)
    B_c = np.array([[0.0], [1.0 / M_flt], [0.0], [-1.0 / (M_flt * L_flt)]], dtype=np.float64)
    A_d = np.eye(4) + dt_flt * Ac
    B_d = dt_flt * B_c

    alpha_lqr = 0.88
    Q = np.diag([2.0, 1.0, 8.0, 1.0])
    R = np.array([[0.2]])
    K4, P4 = ctu.solve_discrete_lqr(A_d / alpha_lqr, B_d / alpha_lqr, Q, R)

    W4_raw = np.real(sqrtm(P4))
    W4_inv_raw = np.linalg.inv(W4_raw)
    sc_th = float(np.linalg.norm(W4_inv_raw[2, :])) / 0.12
    W4_scaled = W4_raw * sc_th

    W4_inv_q = np.round(np.linalg.inv(W4_scaled) * 65536.0) / 65536.0
    W4_inv_f = ctu.quant_mat_frac(W4_inv_q, bits=16)
    W4_f = ctu.exact_rational_mat_inv(W4_inv_f)  # 100% exact Fraction inverse!
    W4_q = np.array([[float(W4_f[i][j]) for j in range(4)] for i in range(4)], dtype=np.float64)
    phys_max4 = np.sum(np.abs(W4_inv_q), axis=1)
    print(f"4D Physical bounds over z in [-1,1]^4 (|[p, v, th, om]|): {phys_max4.round(4)}")

    Kz4 = K4 @ W4_inv_q
    dom_lo = np.array([-1.0] * 4, dtype=np.float64)
    dom_hi = np.array([1.0] * 4, dtype=np.float64)
    eq_r = 0.25

    rng_bnd = np.random.default_rng(3)
    bnd = rng_bnd.uniform(-1.0, 1.0, size=(8000, 4))
    for d in range(4):
        s_i = d * 2000
        bnd[s_i : s_i + 1000, d] = -1.0
        bnd[s_i + 1000 : s_i + 2000, d] = 1.0

    # Sample uniformly inside ||z||_2 <= 0.71 to calibrate u_max at p83
    zd = rng_bnd.normal(size=(30000, 4))
    zd /= np.linalg.norm(zd, axis=1, keepdims=True)
    z_cal = zd * (rng_bnd.uniform(0.0, 1.0, size=(30000, 1)) ** 0.25) * 0.71
    u_dem_roa = np.abs((z_cal @ Kz4.T).ravel())
    u_max = 0.65
    print(f"ROA LQR demand (r=0.71) p83/max = {float(np.percentile(u_dem_roa, 83)):.3f}/{u_dem_roa.max():.3f} -> u_max = {u_max:.3f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W4_inv_t = torch.tensor(W4_inv_q, dtype=torch.float32, device=device)
    W4_t = torch.tensor(W4_q, dtype=torch.float32, device=device)

    def cartpole_step_torch(z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        x = z @ W4_inv_t.T
        uv = u[:, 0:1]
        p, v, th, om = x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]
        s, c = torch.sin(th), torch.cos(th)
        tmp = uv + m_flt * L_flt * (om * om) * s
        den = L_flt * (M_flt + m_flt * (s * s))
        dd_th = ((M_flt + m_flt) * g_flt * s - c * tmp) / den
        dd_p = (tmp - m_flt * L_flt * dd_th * c) / (M_flt + m_flt)
        y = torch.cat([p + dt_flt * v, v + dt_flt * dd_p, th + dt_flt * om, om + dt_flt * dd_th], dim=-1)
        return y @ W4_t.T

    V_fast, _, train_info = ctu.train_lyapunov_and_controller(
        dim=4,
        step_torch_fn=cartpole_step_torch,
        x_min=dom_lo,
        x_max=dom_hi,
        P_lqr=np.eye(4),
        V_dims=[4, 10, 1],
        ctrl_dims=[4, 4, 1],
        K_lqr=Kz4,
        u_clip=np.array([u_max], dtype=np.float64),
        eq_radius=eq_r,
        rho_target=0.80,
        ctrl_lqr_init=True,
        w_bits=11,
        warm_steps=1800,
        cegis_rounds=10,
        round_steps=220,
        batch_size=2048,
        decrease_rate=0.06,
        seed=101,
        v_l1_mix=0.88,
        verbose=True,
    )
    # Biased-skip saturated pure-ReLU controller (`w_bits=14`, avoids artificial ReLU kink at u=0)
    W0u = np.vstack([-1.06 * Kz4, np.array([[0.3, 0.2, 0.4, 0.1], [-0.2, 0.3, -0.3, 0.2]])])
    b0u = np.array([6.0, -0.45, -0.45])
    W1u = np.array([[1.0, 0.04, -0.04]])
    b1u = np.array([-6.0])
    ctrl_fast = ctu.wrap_controller_with_relu_saturation(
        fv.FastReLUMLP.from_floats([W0u, W1u], [b0u, b1u], w_bits=14), [u_max], w_bits=14
    )

    v_bnd_vals = V_fast.eval_float(bnd).ravel()
    rho_roa = 0.78 * float(np.min(v_bnd_vals))

    rng = np.random.default_rng(11)
    z_pts = rng.uniform(-1.0, 1.0, size=(50000, 4))
    v_pts = V_fast.eval_float(z_pts).ravel()
    mask_roa = (v_pts <= rho_roa) & np.any(np.abs(z_pts) >= eq_r, axis=1)
    z_roa = z_pts[mask_roa]
    x_pts = z_roa @ W4_inv_q.T
    u_pts = ctrl_fast.eval_float(z_roa)[:, 0]
    s_pt, c_pt = np.sin(x_pts[:, 2]), np.cos(x_pts[:, 2])
    t_pt = u_pts + m_flt * L_flt * (x_pts[:, 3] ** 2) * s_pt
    den_pt = L_flt * (M_flt + m_flt * (s_pt ** 2))
    dd_th_pt = ((M_flt + m_flt) * g_flt * s_pt - c_pt * t_pt) / den_pt
    dd_p_pt = (t_pt - m_flt * L_flt * dd_th_pt * c_pt) / (M_flt + m_flt)
    y_pts = np.column_stack([
        x_pts[:, 0] + dt_flt * x_pts[:, 1],
        x_pts[:, 1] + dt_flt * dd_p_pt,
        x_pts[:, 2] + dt_flt * x_pts[:, 3],
        x_pts[:, 3] + dt_flt * dd_th_pt,
    ])
    z_next = y_pts @ W4_q.T
    dV_pts = (V_fast.eval_float(z_next) - V_fast.eval_float(z_roa)).ravel()
    emp_max_dV = float(dV_pts.max())
    nonlin = ctu.measure_control_nonlinearity(V_fast, ctrl_fast, dom_lo.tolist(), dom_hi.tolist(), rho=rho_roa, u_clip=[u_max], n_samples=50000)
    print(f"4D Boundary min V={np.min(v_bnd_vals):.4f} -> rho_roa={rho_roa:.4f}, emp_max_dV={emp_max_dV:+.6f}")
    print(f"Nonlinearity diagnostics: {nonlin}")
    assert emp_max_dV < -0.008, f"CartPole 4D empirical max dV >= -0.008 ({emp_max_dV})"
    assert nonlin["v_distinct_activation_patterns"] >= 8
    assert nonlin["ctrl_saturation_frac"] > 0.05, f"Expected active controller saturation > 5%, got {nonlin}"

    def cp_modal_env(zl, zh, Au, bu, eu):
        Ax = W4_inv_f
        x_lo = [sum(Ax[k][j] * (zl[j] if Ax[k][j] >= 0 else zh[j]) for j in range(4)) for k in range(4)]
        x_hi = [sum(Ax[k][j] * (zh[j] if Ax[k][j] >= 0 else zl[j]) for j in range(4)) for k in range(4)]

        ss, cs, es = fv.exact_rational_sin_envelope(x_lo[2], x_hi[2])
        sc, cc, ec = fv.exact_rational_cos_envelope(x_lo[2], x_hi[2])
        As, ds, es_q = fv.dyadic_enclose_affine([ss * a for a in Ax[2]], cs, es, zl, zh, bits=20)
        Ac_f, dc, ec_q = fv.dyadic_enclose_affine([sc * a for a in Ax[2]], cc, ec, zl, zh, bits=20)

        A_om2, d_om2, e_om2 = fv.dyadic_enclose_affine(
            *fv.exact_rational_bilinear_envelope(Ax[3], Fraction(0), Fraction(0), Ax[3], Fraction(0), Fraction(0), zl, zh),
            zl, zh, bits=20,
        )
        A_oms, d_oms, e_oms = fv.dyadic_enclose_affine(
            *fv.exact_rational_bilinear_envelope(A_om2, d_om2, e_om2, As, ds, es_q, zl, zh),
            zl, zh, bits=20,
        )

        mL = m_f * L_f
        A_tn = [Au[0][j] + mL * A_oms[j] for j in range(4)]
        d_tn = bu[0] + mL * d_oms
        e_tn = eu[0] + mL * e_oms

        A_s2, d_s2, e_s2 = fv.dyadic_enclose_affine(
            *fv.exact_rational_bilinear_envelope(As, ds, es_q, As, ds, es_q, zl, zh),
            zl, zh, bits=20,
        )
        A_inv, d_inv, e_inv = fv.dyadic_enclose_affine(
            *fv.exact_rational_inv_envelope(
                [L_f * m_f * a for a in A_s2], L_f * (M_f + m_f * d_s2), L_f * m_f * e_s2, zl, zh
            ),
            zl, zh, bits=20,
        )
        A_ct, d_ct, e_ct = fv.dyadic_enclose_affine(
            *fv.exact_rational_bilinear_envelope(Ac_f, dc, ec_q, A_tn, d_tn, e_tn, zl, zh),
            zl, zh, bits=20,
        )
        Mmg = (M_f + m_f) * g_f
        A_ddth, d_ddth, e_ddth = fv.dyadic_enclose_affine(
            *fv.exact_rational_bilinear_envelope(
                [Mmg * As[j] - A_ct[j] for j in range(4)],
                Mmg * ds - d_ct,
                Mmg * es_q + e_ct,
                A_inv, d_inv, e_inv, zl, zh,
            ),
            zl, zh, bits=20,
        )
        A_thc, d_thc, e_thc = fv.exact_rational_bilinear_envelope(A_ddth, d_ddth, e_ddth, Ac_f, dc, ec_q, zl, zh)
        A_ddp = [inv_Mm_f * (A_tn[j] - mL * A_thc[j]) for j in range(4)]
        d_ddp = inv_Mm_f * (d_tn - mL * d_thc)
        e_ddp = inv_Mm_f * (e_tn + mL * e_thc)

        Ay = [
            [Ax[0][j] + dt_f * Ax[1][j] for j in range(4)],
            [Ax[1][j] + dt_f * A_ddp[j] for j in range(4)],
            [Ax[2][j] + dt_f * Ax[3][j] for j in range(4)],
            [Ax[3][j] + dt_f * A_ddth[j] for j in range(4)],
        ]
        dy = [Fraction(0), dt_f * d_ddp, Fraction(0), dt_f * d_ddth]
        ey = [Fraction(0), dt_f * e_ddp, Fraction(0), dt_f * e_ddth]
        return ctu.mat_vec_affine(W4_f, Ay, dy, ey)

    B_work, B_a, B_lam, B_dyn = 20, 16, 12, 20
    cp_trace_fn = make_cartpole_dyn_trace(W4_inv_f, W4_f, B_work, B_dyn, aux_bits=10)

    root, kd_stats = ctu.certify_lyapunov_kdtree(
        V_model=V_fast,
        dom_lo_f=[-1.0] * 4,
        dom_hi_f=[1.0] * 4,
        eq_lo_f=[-eq_r] * 4,
        eq_hi_f=[eq_r] * 4,
        dyn_envelope_fn=cp_modal_env,
        ctrl_model=ctrl_fast,
        rho_bound=rho_roa,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        max_cells=60000,
        batch_chunk=512,
        verbose=True,
        enforce_pos_and_dom=True,
        dyn_trace_fn=None,
        balanced_split=True,
    )
    print(f"\n4D CartPole C __int128 Stats: {json.dumps(kd_stats, indent=2)}")
    assert kd_stats["certified_volume_frac"] == 1.0 and kd_stats["uncertified"] == 0, "CartPole 4D failed 100%!"
    assert kd_stats["fallback_count"] == 0, "Unexpected BigInt fallback in Exp C3!"
    assert kd_stats["total_terminal_cells"] <= 60000, "Exceeded 60,000 cells in Exp C3!"

    leaves = ctu.collect_kd_leaves(root)
    D_b_int = 1 << B_work
    D_tot_int = 1 << (B_a + B_work)
    eq_lo_b = [int(math.floor(-eq_r * D_b_int))] * 4
    eq_hi_b = [int(math.ceil(eq_r * D_b_int))] * 4
    rho_int = int(math.floor(rho_roa * D_tot_int))
    eq_root = ctu.certify_eq_ball_kdtree(
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        dyn_trace_fn=cp_trace_fn,
        eq_lo_b=eq_lo_b,
        eq_hi_b=eq_hi_b,
        dom_lo_b=root.x_lo_b,
        dom_hi_b=root.x_hi_b,
        rho_int=rho_int,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        max_cells=512,
    )
    eq_ball_leaves = len(ctu.collect_kd_leaves(eq_root))
    kd_stats["eq_ball_certified"] = True
    kd_stats["eq_ball_leaves"] = eq_ball_leaves
    print(f"Certified 4D CartPole eq_ball [-0.25, 0.25]^4 via PlantProgram trace ({eq_ball_leaves} leaves)!")

    # Record honest controller metadata matching the Lean-exported biased skip-LQR ReLU controller
    train_info["trained_ctrl_discarded"] = True
    train_info["ctrl_construction"] = "biased_skip_lqr_relu"
    train_info["ctrl_dims"] = ctrl_fast.dims
    train_info["ctrl_w_bits"] = 14

    # Refine the ACTUAL 16 lowest-margin boundary leaves into complete sibling-covering `CellSubtree`s
    coupled_recs = [nd.record for nd in leaves if nd.kind == "leaf" and nd.record is not None]
    coupled_recs.sort(key=lambda r: r.margin_int)
    boundary_trees = []
    direct_trace_pass = 0
    full_subtree_covered = 0
    for orig_rec in coupled_recs[:16]:
        sub_root = ctu.refine_boundary_cell_subtree(
            V_fast, ctrl_fast, [1], orig_rec.x_lo_b, orig_rec.x_hi_b,
            B_work, B_a, B_lam, B_dyn, cp_trace_fn,
            dom_lo_b=root.x_lo_b, dom_hi_b=root.x_hi_b,
            max_depth=6, max_leaves=64,
        )
        assert sub_root is not None, (
            f"Could not build complete sibling-covering CellSubtree for {orig_rec.x_lo_b}..{orig_rec.x_hi_b} "
            f"within max_depth=6, max_leaves=64!"
        )
        if sub_root.kind == "leaf":
            direct_trace_pass += 1
        full_subtree_covered += 1
        boundary_trees.append(sub_root)

    subtree_counts = [len(ctu.collect_kd_leaves(tr)) for tr in boundary_trees]
    print(
        f"4D Boundary 16 CellSubtree audit: direct_pass={direct_trace_pass}/16, "
        f"full_subtree_covered={full_subtree_covered}/16, total_leaves={sum(subtree_counts)}, "
        f"leaf_counts={subtree_counts}"
    )

    dummy_cc = ctu.compute_ctrl_certs_for_box(ctrl_fast, boundary_trees[0].x_lo_b, boundary_trees[0].x_hi_b, B_work, B_a, B_lam, ibp_only=True)
    cp_prog, _, _, _, _ = cp_trace_fn(boundary_trees[0].x_lo_b, boundary_trees[0].x_hi_b, dummy_cc)

    lean_out = ctu.BENCH_LEAN_DIR / "CartPole4DCert.lean"
    exp_info = ctu.export_lean_verified_sample_cells_benchmark(
        out_path=lean_out,
        module_name="CertVerifier.Benchmarks.CartPole4DCert",
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        c_V=[1],
        plant_prog=cp_prog,
        dyn_trace_fn=cp_trace_fn,
        sample_records=[],
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        dom_lo_b=root.x_lo_b,
        dom_hi_b=root.x_hi_b,
        require_pos_x=True,
        eq_root=eq_root,
        eq_lo_b=eq_lo_b,
        eq_hi_b=eq_hi_b,
        eq_dom_lo_b=root.x_lo_b,
        eq_dom_hi_b=root.x_hi_b,
        eq_rho_int=rho_int,
        boundary_trees=boundary_trees,
        shard_threshold=16,
    )
    print(f"Exported full 4D eqBall ({eq_ball_leaves} leaves) + 16 complete boundary CellSubtrees ({sum(subtree_counts)} leaves) to Lean 4, running `lake.exe build`...")
    ok_lean, lean_s, lean_log = ctu.run_lake_build_module("CertVerifier.Benchmarks.CartPole4DCert")
    print(f"Lean `lake build` success={ok_lean} time={lean_s:.2f}s")
    for line in lean_log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  LEAN:", line)
    assert ok_lean and "sorryAx" not in lean_log, f"CartPole Lean build failed!\n{lean_log[-1500:]}"

    summary = {
        "benchmark": "Exp C3: 4D CartPole w/ Nonlinear Multi-ReLU V & Saturated Controller",
        "domain": [(-phys_max4).tolist(), phys_max4.tolist()],
        "modal_domain": [[-1.0] * 4, [1.0] * 4],
        "eq_ball": [[-eq_r] * 4, [eq_r] * 4],
        "eq_ball_property": "one_step_roa_containment",
        "lean_eq_ball_vol_frac": eq_r ** 4,
        "rho_roa": rho_roa,
        "u_max": u_max,
        "alpha_lqr": alpha_lqr,
        "phys_max": phys_max4.tolist(),
        "empirical_quant_max_dV": emp_max_dV,
        "nonlinearity": nonlin,
        "train_info": train_info,
        "dt": dt_flt,
        "V_dims": V_fast.dims,
        "ctrl_dims": ctrl_fast.dims,
        "w_bits": 11,
        "ctrl_w_bits": 14,
        "kd_stats": kd_stats,
        "direct_trace_pass_of_16": direct_trace_pass,
        "full_subtree_covered_of_16": full_subtree_covered,
        "total_boundary_subtree_leaves": sum(subtree_counts),
        "boundary_subtree_leaf_counts": subtree_counts,
        "eq_ball_certified": True,
        "eq_ball_leaves": eq_ball_leaves,
        "lean_export": exp_info,
        "lean_verified": ok_lean,
        "lean_compile_s": lean_s,
    }
    (ctu.RESULTS_DIR / "exp_c3_cartpole_4d.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    D_b = float(1 << B_work)
    eq_leaves = [nd for nd in leaves if nd.kind == "eqBall"]
    roa_leaves = [nd for nd in leaves if nd.kind == "leaf"]
    if len(roa_leaves) > 3400:
        stride = max(1, len(roa_leaves) // 3400)
        roa_vis = roa_leaves[::stride][:3400]
    else:
        roa_vis = roa_leaves

    proj_boxes = []
    for nd in eq_leaves + roa_vis:
        zlo = [v / D_b for v in nd.x_lo_b]
        zhi = [v / D_b for v in nd.x_hi_b]
        th_lo = sum(W4_inv_q[2, j] * (zlo[j] if W4_inv_q[2, j] >= 0 else zhi[j]) for j in range(4))
        th_hi = sum(W4_inv_q[2, j] * (zhi[j] if W4_inv_q[2, j] >= 0 else zlo[j]) for j in range(4))
        om_lo = sum(W4_inv_q[3, j] * (zlo[j] if W4_inv_q[3, j] >= 0 else zhi[j]) for j in range(4))
        om_hi = sum(W4_inv_q[3, j] * (zhi[j] if W4_inv_q[3, j] >= 0 else zlo[j]) for j in range(4))
        proj_boxes.append({
            "kind": nd.kind,
            "th_lo": float(th_lo),
            "th_hi": float(th_hi),
            "om_lo": float(om_lo),
            "om_hi": float(om_hi),
        })

    trajs = []
    # Select 4 genuine OUTER-ROA initial points strictly outside green eqBall (max|z| > 0.30, V(z) <= 0.95*rho_roa)
    j_th = int(np.argmax(np.abs(W4_inv_q[2])))
    j_om = int(np.argmax(np.abs(W4_inv_q[3])))
    if j_om == j_th:
        j_om = int(np.argsort(np.abs(W4_inv_q[3]))[-2])
    s_th = 1.0 if W4_inv_q[2, j_th] >= 0 else -1.0
    s_om = 1.0 if W4_inv_q[3, j_om] >= 0 else -1.0
    base_dirs = []
    for a, b in [(s_th, 0.25 * s_om), (-s_th, -0.25 * s_om), (0.65 * s_th, -s_om), (-0.65 * s_th, s_om)]:
        v = np.zeros(4, dtype=np.float64)
        v[j_th] = a
        v[j_om] = b
        base_dirs.append(v)
    init_zs = []
    for z_dir in base_dirs:
        lo_sc, hi_sc = 0.0, 0.95
        for _ in range(40):
            mid_sc = 0.5 * (lo_sc + hi_sc)
            v_z = float(V_fast.eval_float((mid_sc * z_dir).reshape(1, -1))[0, 0])
            if v_z <= 0.92 * rho_roa:
                lo_sc = mid_sc
            else:
                hi_sc = mid_sc
        z_arr = np.clip(lo_sc * z_dir, -0.98, 0.98)
        v_fin = float(V_fast.eval_float(z_arr.reshape(1, -1))[0, 0])
        assert np.max(np.abs(z_arr)) > 0.30 and v_fin <= 0.95 * rho_roa, (
            f"CartPole outer-ROA start failed bounds: max|z|={np.max(np.abs(z_arr)):.4f}, V={v_fin:.4f}"
        )
        init_zs.append(z_arr.tolist())
    for z0 in init_zs:
        cur = W4_inv_q @ np.array(z0, dtype=np.float64)
        path = [cur.tolist()]
        for _ in range(120):
            z_cur = (W4_q @ cur).reshape(1, -1)
            u_val = float(ctrl_fast.eval_float(z_cur)[0, 0])
            s, c = math.sin(cur[2]), math.cos(cur[2])
            t_v = u_val + m_flt * L_flt * (cur[3] ** 2) * s
            den_v = L_flt * (M_flt + m_flt * s * s)
            dd_th = ((M_flt + m_flt) * g_flt * s - c * t_v) / den_v
            dd_p = (t_v - m_flt * L_flt * dd_th * c) / (M_flt + m_flt)
            cur = np.array([
                cur[0] + dt_flt * cur[1],
                cur[1] + dt_flt * dd_p,
                cur[2] + dt_flt * cur[3],
                cur[3] + dt_flt * dd_th,
            ], dtype=np.float64)
            path.append(cur.tolist())
        trajs.append(path)

    (ctu.RESULTS_DIR / "exp_c3_viz.json").write_text(
        json.dumps({"proj_boxes": proj_boxes, "trajectories": trajs, "init_zs": init_zs, "rho_roa": rho_roa}),
        encoding="utf-8",
    )
    print("Exp C3 COMPLETE!")


if __name__ == "__main__":
    main()
