"""
exp_c4_quadrotor_6d.py — Exp C4: 6D Planar Quadrotor (PVTOL) w/ Nonlinear Multi-ReLU V & Saturated 2D Ctrl

State in physical coords: x = [p_x, p_z, theta, v_x, v_z, omega] in R^6
Decoupled modal LQR coordinates (`dt = 1/12`, horizontal poles `[0.28, 0.54, 0.74, 0.86]`, vertical `[0.70, 0.84]`):
  z = W_6 x in [-1, 1]^6 scaled so |theta| <= 0.015 rad (~0.86 deg) across the 6D modal hypercube,
  using exact `W_6 = exact_rational_mat_inv(W6_inv_f)` (zero float matrix inverse in soundness path!).
Controller: Saturated biased-skip 2D pure-ReLU controller [6, 4, 4, 2] (+ baked ReLU saturation)
Lyapunov: Piecewise-linear + nonlinear biased-ReLU MLP [6, 14, 1] (`exact_boundary_min_V = 1.0000`)
Exact nonlinear 6D `PlantProgram` (`dt = 1/12`) via `DynTraceBuilder`:
  state / ctrl 0 / ctrl 1 / linComb / sinStep / cosStep / mulStep
Certifies 100.00% of [-1, 1]^6 modal hypercube via batched C __int128 (`y_in_dom`) + full `eqBall`
self-invariance via `certify_eq_ball_kdtree`, exports Lean 4 `EqBallTree` + 16 hardest boundary
`VerifiedCoupledCellCert` proofs (w/ BFS refinement) to `Benchmarks/Quadrotor6DCert.lean`, and builds cleanly via `lake.exe`.
"""
# See results/exp_c4_quadrotor_6d.json for the outer partition checked in C.
import itertools
import json
import math
from fractions import Fraction

import numpy as np
from scipy.signal import place_poles

import fast_verifier as fv
import control_train_utils as ctu


def _add_rat_lincomb(b: ctu.DynTraceBuilder, row_frac, regs) -> int:
    L = 1
    for fr in row_frac:
        L = math.lcm(L, fr.denominator)
    terms = [(int(fr.numerator * (L // fr.denominator)), r) for fr, r in zip(row_frac, regs) if fr != 0]
    return b.linComb(L, terms, 0)


def make_quadrotor_dyn_trace(W6_inv_f, W6_f, B_work: int, B_dyn: int, aux_bits: int = 8):
    def dyn_trace_fn(z_lo_b, z_hi_b, ctrl_certs):
        b = ctu.DynTraceBuilder(z_lo_b, z_hi_b, B_work, B_dyn, ctrl_certs)
        z_regs = [b.state(j) for j in range(6)]
        x_regs = [_add_rat_lincomb(b, W6_inv_f[k], z_regs) for k in range(6)]
        u0 = b.ctrl(0, 0)
        u1 = b.ctrl(1, 1)

        # m = 1/2, I = 1/50, g = 49/5, dt = 1/12
        acc = b.linComb(5, [(10, u0)], 49)
        s_th = b.sinStep(x_regs[2], aux_bits=aux_bits)
        c_th = b.cosStep(x_regs[2], aux_bits=aux_bits)
        acc_s = b.mulStep(acc, s_th)
        acc_c = b.mulStep(acc, c_th)

        y0 = b.linComb(12, [(12, x_regs[0]), (1, x_regs[3])], 0)
        y1 = b.linComb(12, [(12, x_regs[1]), (1, x_regs[4])], 0)
        y2 = b.linComb(12, [(12, x_regs[2]), (1, x_regs[5])], 0)
        y3 = b.linComb(12, [(12, x_regs[3]), (-1, acc_s)], 0)
        y4 = b.linComb(60, [(60, x_regs[4]), (5, acc_c)], -49)
        y5 = b.linComb(6, [(6, x_regs[5]), (25, u1)], 0)
        y_regs = [y0, y1, y2, y3, y4, y5]

        z_next = [_add_rat_lincomb(b, W6_f[i], y_regs) for i in range(6)]
        return b.finish(z_next)
    return dyn_trace_fn


def main():
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP C4: 6D PLANAR QUADROTOR + NONLINEAR RELU V + SATURATED 2D CTRL (dt=1/12)")
    print("=" * 78)

    m_f = Fraction(1, 2)
    I_f = Fraction(1, 50)
    inv_m_f = Fraction(2)
    inv_I_f = Fraction(50)
    g_f = Fraction(49, 5)
    dt_f = Fraction(1, 12)
    m_flt, I_flt, g_flt, dt_flt = float(m_f), float(I_f), float(g_f), float(dt_f)

    A6_d = np.eye(6)
    A6_d[0, 3] = dt_flt; A6_d[1, 4] = dt_flt; A6_d[2, 5] = dt_flt; A6_d[3, 2] = -dt_flt * g_flt
    B6_d = np.zeros((6, 2), dtype=np.float64)
    B6_d[4, 0] = dt_flt / m_flt
    B6_d[5, 1] = dt_flt / I_flt

    h_idx, v_idx = [0, 2, 3, 5], [1, 4]
    poles_h = [0.28, 0.54, 0.74, 0.86]
    poles_v = [0.70, 0.84]
    Kh = place_poles(A6_d[np.ix_(h_idx, h_idx)], B6_d[np.ix_(h_idx, [1])], np.array(poles_h)).gain_matrix
    Kv = place_poles(A6_d[np.ix_(v_idx, v_idx)], B6_d[np.ix_(v_idx, [0])], np.array(poles_v)).gain_matrix
    K6 = np.zeros((2, 6), dtype=np.float64)
    K6[0, v_idx] = Kv[0]
    K6[1, h_idx] = Kh[0]

    _, Sh = np.linalg.eig(A6_d[np.ix_(h_idx, h_idx)] - B6_d[np.ix_(h_idx, [1])] @ Kh)
    Sh = np.real(Sh)
    _, Sv = np.linalg.eig(A6_d[np.ix_(v_idx, v_idx)] - B6_d[np.ix_(v_idx, [0])] @ Kv)
    Sv = np.real(Sv)
    Sh_sc = Sh.copy()
    for j in range(4):
        Sh_sc[:, j] /= (4.0 * np.max(np.abs(Sh[:, j]) / np.array([0.06, 0.015, 0.12, 0.18])))
    Sv_sc = Sv.copy()
    for j in range(2):
        Sv_sc[:, j] /= (2.0 * np.max(np.abs(Sv[:, j]) / np.array([0.04, 0.10])))
    S6 = np.zeros((6, 6), dtype=np.float64)
    S6[np.ix_(h_idx, h_idx)] = Sh_sc
    S6[np.ix_(v_idx, v_idx)] = Sv_sc

    # 16-bit exact dyadic W6_inv_f and EXACT rational inverse W6_f via Gauss-Jordan over Fraction!
    W6_inv_q = np.round(S6 * 65536.0) / 65536.0
    W6_inv_f = ctu.quant_mat_frac(W6_inv_q, bits=16)
    W6_f = ctu.exact_rational_mat_inv(W6_inv_f)
    W6_q = np.array([[float(W6_f[i][j]) for j in range(6)] for i in range(6)], dtype=np.float64)

    Kz6 = K6 @ W6_inv_q
    phys_semi6 = np.sum(np.abs(W6_inv_q), axis=1)
    print(f"6D Physical bounds over z in [-1,1]^6 (|[px,pz,th,vx,vz,om]|): {phys_semi6.round(4)}")

    dom_lo = np.array([-1.0] * 6, dtype=np.float64)
    dom_hi = np.array([1.0] * 6, dtype=np.float64)
    eq_r = 0.25

    rng_bnd = np.random.default_rng(7)
    bnd = rng_bnd.uniform(-1.0, 1.0, size=(12000, 6))
    for d in range(6):
        s_i = d * 2000
        bnd[s_i : s_i + 1000, d] = -1.0
        bnd[s_i + 1000 : s_i + 2000, d] = 1.0

    corners = np.array(list(itertools.product([-1.0, 1.0], repeat=6)), dtype=np.float64)
    z_cal = np.vstack([corners, rng_bnd.uniform(-1.0, 1.0, size=(50000, 6))])
    u0_cap = round(0.74 * float(np.max(np.abs(z_cal @ Kz6[0:1].T))), 4)
    u1_cap = round(1.05 * float(np.max(np.abs(z_cal @ Kz6[1:2].T))), 5)
    u_clip = [u0_cap, u1_cap]
    print(f"6D Thrust-saturated modal control limits: thrust={u0_cap:.4f}, torque={u1_cap:.5f}")

    # Nonlinear multi-ReLU V: 12 axis-aligned units + 2 biased outer nonlinear ReLU units (`w_bits=11`)
    W0v = np.vstack([
        np.eye(6),
        -np.eye(6),
        np.array([[0.3, -0.2, 0.4, 0.1, -0.2, 0.3], [-0.2, 0.3, -0.1, 0.4, 0.2, -0.3]]),
    ])
    b0v = np.array([0.0] * 12 + [-0.55, -0.55])
    W1v = np.array([[1.0] * 12 + [0.02, 0.02]])
    V_fast = fv.FastReLUMLP.from_floats([W0v, W1v], [b0v, np.zeros(1)], w_bits=11)

    # Biased-skip thrust-saturated pure-ReLU 2D controller (`w_bits=16`)
    B_lin = 8.0
    W0u = np.vstack([-Kz6, np.array([[0.0, 0.4, 0.0, 0.0, 0.4, 0.0], [0.0, -0.4, 0.0, 0.0, -0.4, 0.0]])])
    b0u = np.array([B_lin, B_lin, -0.55, -0.55])
    W1u = np.array([[1.0, 0.0, 0.004, -0.004], [0.0, 1.0, 0.0, 0.0]])
    b1u = np.array([-B_lin, -B_lin])
    ctrl_fast = ctu.wrap_controller_with_relu_saturation(
        fv.FastReLUMLP.from_floats([W0u, W1u], [b0u, b1u], w_bits=16), u_clip, w_bits=16
    )
    train_info = {
        "method": "decoupled_modal_place_poles_and_nonlinear_bias_relu",
        "poles_h": poles_h,
        "poles_v": poles_v,
        "B_lin": B_lin,
    }

    # Exact minimum of V(z) = ||z||_1 + 0.02 * sum ReLU(c_i^T z - 0.55) on d[-1, 1]^6 is attained
    # at any axis face center z = (+-1, 0, ..., 0), where c_i^T z <= 0.4 < 0.55 => exact min V = 1.0000.
    exact_boundary_min_V = float(V_fast.eval_float(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])).ravel()[0])
    assert abs(exact_boundary_min_V - 1.0) < 1e-9, f"Expected exact boundary min V=1.0, got {exact_boundary_min_V}"
    rho_roa = exact_boundary_min_V

    rng = np.random.default_rng(17)
    z_pts = rng.uniform(-1.0, 1.0, size=(50000, 6))
    V_pts = V_fast.eval_float(z_pts).ravel()
    mask_roa = np.any(np.abs(z_pts) >= eq_r, axis=1)
    z_roa = z_pts[mask_roa]
    x_pts = z_roa @ W6_inv_q.T
    u_pts = ctrl_fast.eval_float(z_roa)
    acc_pt = g_flt + u_pts[:, 0] / m_flt
    y_pts = np.column_stack([
        x_pts[:, 0] + dt_flt * x_pts[:, 3],
        x_pts[:, 1] + dt_flt * x_pts[:, 4],
        x_pts[:, 2] + dt_flt * x_pts[:, 5],
        x_pts[:, 3] - dt_flt * acc_pt * np.sin(x_pts[:, 2]),
        x_pts[:, 4] + dt_flt * (acc_pt * np.cos(x_pts[:, 2]) - g_flt),
        x_pts[:, 5] + dt_flt * (u_pts[:, 1] / I_flt),
    ])
    z_next = y_pts @ W6_q.T
    dV_pts = V_fast.eval_float(z_next).ravel() - V_pts[mask_roa]
    emp_max_dV = float(dV_pts.max())
    nonlin = ctu.measure_control_nonlinearity(V_fast, ctrl_fast, dom_lo.tolist(), dom_hi.tolist(), rho=None, u_clip=u_clip, n_samples=50000)
    print(f"6D Full-Hypercube exact boundary min V={exact_boundary_min_V:.4f}, emp_max_dV={emp_max_dV:+.6f}")
    print(f"Nonlinearity diagnostics: {nonlin}")
    assert emp_max_dV < -0.004, f"Quadrotor 6D empirical max dV >= -0.004 ({emp_max_dV})"
    assert nonlin["v_distinct_activation_patterns"] >= 8
    assert nonlin["ctrl_saturation_frac"] > 0.05, f"Expected active 2D controller saturation > 5%, got {nonlin}"

    def pv_modal_env(zl, zh, Au, bu, eu):
        Ax = W6_inv_f
        x_lo2 = sum(Ax[2][j] * (zl[j] if Ax[2][j] >= 0 else zh[j]) for j in range(6))
        x_hi2 = sum(Ax[2][j] * (zh[j] if Ax[2][j] >= 0 else zl[j]) for j in range(6))

        ss, cs, es = fv.exact_rational_sin_envelope(x_lo2, x_hi2)
        sc, cc, ec = fv.exact_rational_cos_envelope(x_lo2, x_hi2)
        As = [ss * a for a in Ax[2]]
        Ac_f = [sc * a for a in Ax[2]]

        A_acc = [inv_m_f * Au[0][j] for j in range(6)]
        d_acc = g_f + inv_m_f * bu[0]
        e_acc = inv_m_f * eu[0]

        A_ps, d_ps, e_ps = fv.exact_rational_bilinear_envelope(A_acc, d_acc, e_acc, As, cs, es, zl, zh)
        A_pc, d_pc, e_pc = fv.exact_rational_bilinear_envelope(A_acc, d_acc, e_acc, Ac_f, cc, ec, zl, zh)

        Ay = [
            [Ax[0][j] + dt_f * Ax[3][j] for j in range(6)],
            [Ax[1][j] + dt_f * Ax[4][j] for j in range(6)],
            [Ax[2][j] + dt_f * Ax[5][j] for j in range(6)],
            [Ax[3][j] - dt_f * A_ps[j] for j in range(6)],
            [Ax[4][j] + dt_f * A_pc[j] for j in range(6)],
            [Ax[5][j] + dt_f * inv_I_f * Au[1][j] for j in range(6)],
        ]
        dy = [Fraction(0), Fraction(0), Fraction(0), -dt_f * d_ps, dt_f * (d_pc - g_f), dt_f * inv_I_f * bu[1]]
        ey = [Fraction(0), Fraction(0), Fraction(0), dt_f * e_ps, dt_f * e_pc, dt_f * inv_I_f * eu[1]]
        return ctu.mat_vec_affine(W6_f, Ay, dy, ey)

    B_work, B_a, B_lam, B_dyn = 20, 16, 12, 20
    pv_trace_fn = make_quadrotor_dyn_trace(W6_inv_f, W6_f, B_work, B_dyn, aux_bits=10)

    root, kd_stats = ctu.certify_lyapunov_kdtree(
        V_model=V_fast,
        dom_lo_f=[-1.0] * 6,
        dom_hi_f=[1.0] * 6,
        eq_lo_f=[-eq_r] * 6,
        eq_hi_f=[eq_r] * 6,
        dyn_envelope_fn=pv_modal_env,
        ctrl_model=ctrl_fast,
        rho_bound=None,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        max_cells=45000,
        batch_chunk=512,
        verbose=True,
        enforce_pos_and_dom=True,
        dyn_trace_fn=None,
        balanced_split=True,
    )
    print(f"\n6D Quadrotor C __int128 Stats: {json.dumps(kd_stats, indent=2)}")
    assert kd_stats["certified_volume_frac"] == 1.0 and kd_stats["uncertified"] == 0, "Quadrotor 6D failed 100%!"
    assert kd_stats["fallback_count"] == 0, "Unexpected BigInt fallback in Exp C4!"
    assert kd_stats["total_terminal_cells"] <= 45000, "Exceeded 45,000 cells in Exp C4!"

    leaves = ctu.collect_kd_leaves(root)
    D_b_int = 1 << B_work
    D_tot_int = 1 << (B_a + B_work)
    eq_lo_b = [int(math.floor(-eq_r * D_b_int))] * 6
    eq_hi_b = [int(math.ceil(eq_r * D_b_int))] * 6
    # Certify eqBall [-0.25, 0.25]^6 maps strictly back inside [-0.25, 0.25]^6 <= [-1, 1]^6 with V(y) < 2.0
    eq_rho_int = int(2 * D_tot_int)
    eq_root = ctu.certify_eq_ball_kdtree(
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        dyn_trace_fn=pv_trace_fn,
        eq_lo_b=eq_lo_b,
        eq_hi_b=eq_hi_b,
        dom_lo_b=eq_lo_b,
        dom_hi_b=eq_hi_b,
        rho_int=eq_rho_int,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        max_cells=128,
    )
    eq_ball_leaves = len(ctu.collect_kd_leaves(eq_root))
    kd_stats["eq_ball_certified"] = True
    kd_stats["eq_ball_leaves"] = eq_ball_leaves
    print(f"Certified 6D Quadrotor eq_ball [-0.25, 0.25]^6 self-invariance via PlantProgram trace ({eq_ball_leaves} leaves)!")

    # Refine the ACTUAL 16 lowest-margin boundary leaves into complete sibling-covering `CellSubtree`s
    coupled_recs = [nd.record for nd in leaves if nd.kind == "leaf" and nd.record is not None]
    coupled_recs.sort(key=lambda r: r.margin_int)
    boundary_trees = []
    direct_trace_pass = 0
    full_subtree_covered = 0
    for orig_rec in coupled_recs[:16]:
        sub_root = ctu.refine_boundary_cell_subtree(
            V_fast, ctrl_fast, [1], orig_rec.x_lo_b, orig_rec.x_hi_b,
            B_work, B_a, B_lam, B_dyn, pv_trace_fn,
            dom_lo_b=root.x_lo_b, dom_hi_b=root.x_hi_b,
            max_depth=20, max_leaves=64,
        )
        assert sub_root is not None, (
            f"Could not build complete sibling-covering 6D CellSubtree for {orig_rec.x_lo_b}..{orig_rec.x_hi_b} "
            f"within max_depth=20, max_leaves=64!"
        )
        if sub_root.kind == "leaf":
            direct_trace_pass += 1
        full_subtree_covered += 1
        boundary_trees.append(sub_root)

    subtree_counts = [len(ctu.collect_kd_leaves(tr)) for tr in boundary_trees]
    eq_corner_Vs = V_fast.eval_float(
        np.array(list(itertools.product([-eq_r, eq_r], repeat=6)), dtype=np.float64)
    ).ravel()
    max_eq_corner_V = float(np.max(eq_corner_Vs))
    print(
        f"6D Boundary 16 CellSubtree audit: direct_pass={direct_trace_pass}/16, "
        f"full_subtree_covered={full_subtree_covered}/16, total_leaves={sum(subtree_counts)}, "
        f"leaf_counts={subtree_counts}, eq_max_corner_V={max_eq_corner_V:.4f}"
    )

    dummy_cc = ctu.compute_ctrl_certs_for_box(ctrl_fast, boundary_trees[0].x_lo_b, boundary_trees[0].x_hi_b, B_work, B_a, B_lam, ibp_only=True)
    pv_prog, _, _, _, _ = pv_trace_fn(boundary_trees[0].x_lo_b, boundary_trees[0].x_hi_b, dummy_cc)

    lean_out = ctu.BENCH_LEAN_DIR / "Quadrotor6DCert.lean"
    exp_info = ctu.export_lean_verified_sample_cells_benchmark(
        out_path=lean_out,
        module_name="CertVerifier.Benchmarks.Quadrotor6DCert",
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        c_V=[1],
        plant_prog=pv_prog,
        dyn_trace_fn=pv_trace_fn,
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
        eq_dom_lo_b=eq_lo_b,
        eq_dom_hi_b=eq_hi_b,
        eq_rho_int=eq_rho_int,
        boundary_trees=boundary_trees,
        shard_threshold=16,
    )
    print(f"Exported 6D eqBall ({eq_ball_leaves} leaves) + 16 complete boundary CellSubtrees ({sum(subtree_counts)} leaves) to Lean 4, running `lake.exe build`...")
    ok_lean, lean_s, lean_log = ctu.run_lake_build_module("CertVerifier.Benchmarks.Quadrotor6DCert")
    print(f"Lean `lake build` success={ok_lean} time={lean_s:.2f}s")
    for line in lean_log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  LEAN:", line)
    assert ok_lean and "sorryAx" not in lean_log, f"Quadrotor Lean build failed!\n{lean_log[-1500:]}"

    summary = {
        "benchmark": "Exp C4: 6D Planar Quadrotor (PVTOL) w/ Nonlinear Multi-ReLU V & Saturated 2D Controller",
        "synthesis_type": "analytical_modal_l1_plus_relu_no_training",
        "domain": [(-phys_semi6).tolist(), phys_semi6.tolist()],
        "modal_domain": [[-1.0] * 6, [1.0] * 6],
        "eq_ball": [[-eq_r] * 6, [eq_r] * 6],
        "eq_ball_property": "self_invariance_of_eq_ball",
        "eq_rho_float": 2.0,
        "max_corner_V": max_eq_corner_V,
        "lean_eq_ball_vol_frac": eq_r ** 6,
        "full_hypercube_invariant": True,
        "exact_boundary_min_V": exact_boundary_min_V,
        "rho_roa": rho_roa,
        "u_clip": u_clip,
        "poles_h": poles_h,
        "poles_v": poles_v,
        "phys_roa_semi_axes": phys_semi6.tolist(),
        "empirical_quant_max_dV": emp_max_dV,
        "nonlinearity": nonlin,
        "train_info": train_info,
        "dt": dt_flt,
        "V_dims": V_fast.dims,
        "ctrl_dims": ctrl_fast.dims,
        "w_bits": 11,
        "ctrl_w_bits": 16,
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
    (ctu.RESULTS_DIR / "exp_c4_quadrotor_6d.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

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
        th_lo = sum(W6_inv_q[2, j] * (zlo[j] if W6_inv_q[2, j] >= 0 else zhi[j]) for j in range(6))
        th_hi = sum(W6_inv_q[2, j] * (zhi[j] if W6_inv_q[2, j] >= 0 else zlo[j]) for j in range(6))
        om_lo = sum(W6_inv_q[5, j] * (zlo[j] if W6_inv_q[5, j] >= 0 else zhi[j]) for j in range(6))
        om_hi = sum(W6_inv_q[5, j] * (zhi[j] if W6_inv_q[5, j] >= 0 else zlo[j]) for j in range(6))
        proj_boxes.append({
            "kind": nd.kind,
            "th_lo": float(th_lo),
            "th_hi": float(th_hi),
            "om_lo": float(om_lo),
            "om_hi": float(om_hi),
        })

    trajs = []
    # Outer [-1, 1]^6 hypercube starts aligned with theta & omega directions so rollouts sweep from outer boundary to eqBall
    th_s = np.sign(W6_inv_q[2])
    om_s = np.sign(W6_inv_q[5])
    for idx_s in (0, 1, 3, 4):
        if th_s[idx_s] == 0: th_s[idx_s] = 0.65
        if om_s[idx_s] == 0: om_s[idx_s] = 0.55
    init_zs = [
        (0.92 * th_s + 0.05 * om_s).clip(-0.98, 0.98).tolist(),
        (-0.92 * th_s - 0.05 * om_s).clip(-0.98, 0.98).tolist(),
        (0.85 * th_s - 0.65 * om_s).clip(-0.98, 0.98).tolist(),
        (-0.85 * th_s + 0.65 * om_s).clip(-0.98, 0.98).tolist(),
    ]
    # Include vertical coordinates cleanly away from 0
    for r_i, sgn_v in enumerate((1.0, -1.0, 1.0, -1.0)):
        init_zs[r_i][1] = 0.70 * sgn_v
        init_zs[r_i][4] = -0.55 * sgn_v
    for z0 in init_zs:
        cur = W6_inv_q @ np.array(z0, dtype=np.float64)
        path = [cur.tolist()]
        for _ in range(120):
            z_cur = (W6_q @ cur).reshape(1, -1)
            uv = ctrl_fast.eval_float(z_cur)[0]
            acc_v = g_flt + uv[0] / m_flt
            cur = np.array([
                cur[0] + dt_flt * cur[3],
                cur[1] + dt_flt * cur[4],
                cur[2] + dt_flt * cur[5],
                cur[3] - dt_flt * acc_v * math.sin(cur[2]),
                cur[4] + dt_flt * (acc_v * math.cos(cur[2]) - g_flt),
                cur[5] + dt_flt * (uv[1] / I_flt),
            ], dtype=np.float64)
            path.append(cur.tolist())
        trajs.append(path)

    (ctu.RESULTS_DIR / "exp_c4_viz.json").write_text(
        json.dumps({"proj_boxes": proj_boxes, "trajectories": trajs, "rho_roa": rho_roa}),
        encoding="utf-8",
    )
    print("Exp C4 COMPLETE!")


if __name__ == "__main__":
    main()
