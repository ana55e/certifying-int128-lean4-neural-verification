"""
exp_c1_pendulum_neural_ctrl.py — Exp C1: 2D Inverted Pendulum + Saturated Neural Controller

Domain: Omega = [-0.88, 0.88] x [-2.4, 2.4] containing verified sublevel ROA S_rho = {V(x) <= rho}
Equilibrium ball: [-0.04, 0.04] x [-0.04, 0.04]
Controller: Pure ReLU MLP 2 -> 12 -> 1 + baked exact ReLU saturation at +-u_max
Lyapunov: Zero-bias ReLU MLP 2 -> 16 -> 16 -> 1 (nonlinear multi-ReLU)
Exact PlantProgram: state / ctrl / sinStep(auxBits=8) / linComb (verified end-to-end by checkROACover)
Exports COMPLETE kd-tree (`VerifiedDyadicTree` + `EqBallTree` + `PlantProgram`) to Lean 4
(`Benchmarks/PendulumFullCert.lean`) and compiles via `lake.exe build`.
"""
# See lean_verifier/CertVerifier/Benchmarks/PendulumFullCert.lean for the proof.
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

import fast_verifier as fv
import control_train_utils as ctu

ROOT = Path(__file__).resolve().parent


def make_pendulum_dyn_trace(B_work: int, B_dyn: int, aux_bits: int = 8):
    def dyn_trace_fn(x_lo_b, x_hi_b, ctrl_certs):
        b = ctu.DynTraceBuilder(x_lo_b, x_hi_b, B_work, B_dyn, ctrl_certs)
        r0 = b.state(0)
        r1 = b.state(1)
        r2 = b.ctrl(0, 0)
        r3 = b.sinStep(r0, aux_bits=aux_bits)
        # dt = 1/32, g/l = 49/5, damp = 1/4:
        # y0 = (32*x0 + x1)/32
        # y1 = (196*sin(x0) + 635*x1 + 20*u0)/640
        r4 = b.linComb(32, [(32, r0), (1, r1)], 0)
        r5 = b.linComb(640, [(196, r3), (635, r1), (20, r2)], 0)
        return b.finish([r4, r5])
    return dyn_trace_fn


def main():
    ctu.ensure_dirs()
    print("=" * 78)
    print("EXP C1: 2D INVERTED PENDULUM WITH SATURATED NEURAL CTRL + FULL LEAN 4 ROA")
    print("=" * 78)

    # Plant constants (all exact rationals!)
    dt_f = Fraction(1, 32)          # 0.03125 s
    dt_flt = float(dt_f)
    g_over_l_f = Fraction(49, 5)    # 9.8
    damp_f = Fraction(1, 4)         # 0.25
    u_max = 6.5

    # Linearized discrete system around (0, 0) for LQR warm-start
    A_d = np.array([
        [1.0, dt_flt],
        [dt_flt * float(g_over_l_f), 1.0 - dt_flt * float(damp_f)],
    ], dtype=np.float64)
    B_d = np.array([[0.0], [dt_flt]], dtype=np.float64)
    Q = np.diag([3.0, 0.6])
    R = np.array([[0.012]])
    K_lqr, P_lqr = ctu.solve_discrete_lqr(A_d, B_d, Q, R)
    print(f"LQR Gain K = {K_lqr.ravel().round(4)}, eig(A-BK) = {np.linalg.eigvals(A_d - B_d @ K_lqr).round(4)}")

    def step_torch(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        th = x[:, 0:1]
        om = x[:, 1:2]
        # u is already exact ReLU-saturated inside train_lyapunov_and_controller
        th_n = th + dt_flt * om
        om_n = om + dt_flt * (float(g_over_l_f) * torch.sin(th) - float(damp_f) * om + u)
        return torch.cat([th_n, om_n], dim=-1)

    dom_lo = np.array([-0.88, -2.4], dtype=np.float64)
    dom_hi = np.array([0.88, 2.4], dtype=np.float64)
    eq_r = 0.04

    # Focus CEGIS inside LQR boundary sublevel so actuator saturation u_max=6.5 stabilizes the entire ROA
    rng_bnd = np.random.default_rng(1)
    bnd_pts = rng_bnd.uniform(dom_lo, dom_hi, size=(4000, 2))
    bnd_pts[:1000, 0] = dom_lo[0]; bnd_pts[1000:2000, 0] = dom_hi[0]
    bnd_pts[2000:3000, 1] = dom_lo[1]; bnd_pts[3000:, 1] = dom_hi[1]
    rho_lqr_bnd = float(np.min(np.sqrt(np.sum((bnd_pts @ P_lqr) * bnd_pts, axis=1))))

    V_fast, ctrl_fast, train_info = ctu.train_lyapunov_and_controller(
        dim=2,
        step_torch_fn=step_torch,
        x_min=dom_lo,
        x_max=dom_hi,
        P_lqr=P_lqr,
        V_dims=[2, 16, 16, 1],
        ctrl_dims=[2, 12, 1],
        K_lqr=K_lqr,
        u_clip=np.array([u_max], dtype=np.float64),
        eq_radius=eq_r,
        rho_target=0.88 * rho_lqr_bnd,
        w_bits=11,
        warm_steps=950,
        cegis_rounds=12,
        round_steps=160,
        batch_size=2048,
        decrease_rate=0.015,
        seed=42,
        verbose=True,
    )

    # Choose largest invariant sublevel rho strictly contained inside interior of dom
    # so every cell with V(x) <= rho satisfies y in dom under PlantProgram over-approx
    rng = np.random.default_rng(7)
    b0 = rng.uniform(dom_lo, dom_hi, size=(8000, 2))
    b1 = b0.copy(); b1[:2000, 0] = dom_lo[0]; b1[2000:4000, 0] = dom_hi[0]
    b1[4000:6000, 1] = dom_lo[1]; b1[6000:, 1] = dom_hi[1]
    v_bnd_min = float(V_fast.eval_float(b1).min())
    rho_roa = 0.85 * v_bnd_min
    print(f"Boundary min V={v_bnd_min:.4f} -> Target certified ROA sublevel rho={rho_roa:.4f}")

    # Empirical check & nonlinearity diagnostics inside ROA
    pts = rng.uniform(dom_lo, dom_hi, size=(40000, 2))
    v_pts = V_fast.eval_float(pts).ravel()
    in_roa = (v_pts <= rho_roa) & (np.max(np.abs(pts), axis=1) >= eq_r)
    pts_roa = pts[in_roa]
    u_pts = ctrl_fast.eval_float(pts_roa)
    y_pts = np.column_stack([
        pts_roa[:, 0] + dt_flt * pts_roa[:, 1],
        pts_roa[:, 1] + dt_flt * (float(g_over_l_f) * np.sin(pts_roa[:, 0]) - float(damp_f) * pts_roa[:, 1] + u_pts[:, 0]),
    ])
    dV_pts = (V_fast.eval_float(y_pts) - V_fast.eval_float(pts_roa)).ravel()
    nonlin = ctu.measure_control_nonlinearity(V_fast, ctrl_fast, dom_lo.tolist(), dom_hi.tolist(), rho=rho_roa, u_clip=[u_max])
    print(f"Empirical max dV in ROA ({len(pts_roa)} pts): {dV_pts.max():+.6f}")
    print(f"Quantized controller max |u|: {np.abs(u_pts).max():.4f} (cap={u_max})")
    print(f"Nonlinearity diagnostics: {nonlin}")
    assert nonlin["v_distinct_activation_patterns"] >= 8
    assert nonlin["ctrl_saturation_frac"] > 0.05, f"Expected active controller saturation > 5%, got {nonlin}"

    def pendulum_dyn_env(x_lo_f, x_hi_f, Au, bu, eu):
        slope_s, const_s, err_s = fv.exact_rational_sin_envelope(x_lo_f[0], x_hi_f[0])
        A_f0 = [Fraction(1), dt_f]
        b_f0 = Fraction(0)
        e_f0 = Fraction(0)
        A_f1 = [
            dt_f * (g_over_l_f * slope_s + Au[0][0]),
            Fraction(1) - dt_f * damp_f + dt_f * Au[0][1],
        ]
        b_f1 = dt_f * (g_over_l_f * const_s + bu[0])
        e_f1 = dt_f * (g_over_l_f * err_s + eu[0])
        return [A_f0, A_f1], [b_f0, b_f1], [e_f0, e_f1]

    B_work, B_a, B_lam, B_dyn = 18, 14, 10, 18
    D_b = 1 << B_work
    D_tot = 1 << (B_a + B_work)
    dyn_trace_fn = make_pendulum_dyn_trace(B_work, B_dyn, aux_bits=8)

    root, kd_stats = ctu.certify_lyapunov_kdtree(
        V_model=V_fast,
        dom_lo_f=dom_lo.tolist(),
        dom_hi_f=dom_hi.tolist(),
        eq_lo_f=[-eq_r, -eq_r],
        eq_hi_f=[eq_r, eq_r],
        dyn_envelope_fn=pendulum_dyn_env,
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
        dyn_trace_fn=dyn_trace_fn,
    )
    print(f"\nC __int128 Certification Stats: {json.dumps(kd_stats, indent=2)}")
    assert kd_stats["certified_volume_frac"] == 1.0 and kd_stats["uncertified"] == 0, "Pendulum did not reach 100%!"

    eq_lo_b = [int(math.floor(-eq_r * D_b)), int(math.floor(-eq_r * D_b))]
    eq_hi_b = [int(math.ceil(eq_r * D_b)), int(math.ceil(eq_r * D_b))]
    dom_lo_b = root.x_lo_b
    dom_hi_b = root.x_hi_b
    rho_int = int(math.floor(rho_roa * D_tot))

    eq_root = ctu.certify_eq_ball_kdtree(
        V_model=V_fast, ctrl_model=ctrl_fast, dyn_trace_fn=dyn_trace_fn,
        eq_lo_b=eq_lo_b, eq_hi_b=eq_hi_b, dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b,
        rho_int=rho_int, B_work=B_work, B_a=B_a, B_lam=B_lam, B_dyn=B_dyn,
    )
    dummy_cc = ctu.compute_ctrl_certs_for_box(ctrl_fast, eq_lo_b, eq_hi_b, B_work, B_a, B_lam, ibp_only=True)
    plant_prog, _, _, _, _ = dyn_trace_fn(eq_lo_b, eq_hi_b, dummy_cc)

    lean_out = ctu.BENCH_LEAN_DIR / "PendulumFullCert.lean"
    exp_info = ctu.export_lean_full_roa_benchmark(
        out_path=lean_out,
        module_name="CertVerifier.Benchmarks.PendulumFullCert",
        V_model=V_fast,
        ctrl_model=ctrl_fast,
        c_V=[1],
        plant_prog=plant_prog,
        dyn_trace_fn=dyn_trace_fn,
        root=root,
        eq_root=eq_root,
        eq_lo_b=eq_lo_b,
        eq_hi_b=eq_hi_b,
        rho_int=rho_int,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        B_dyn=B_dyn,
        shard_threshold=20,
    )
    print(f"Exported FULL ROA Lean tree (`checkROACover`): {exp_info}, running `lake.exe build`...")
    ok_lean, lean_s, lean_log = ctu.run_lake_build_module("CertVerifier.Benchmarks.PendulumFullCert")
    print(f"Lean `lake build` success={ok_lean} time={lean_s:.2f}s")
    for line in lean_log.splitlines():
        if "axioms" in line or "error" in line or "Built" in line:
            print("  LEAN:", line)
    assert ok_lean and "sorryAx" not in lean_log, f"Lean build failed!\n{lean_log[-1500:]}"

    summary = {
        "benchmark": "Exp C1: 2D Inverted Pendulum + Saturated Neural Controller",
        "domain": [dom_lo.tolist(), dom_hi.tolist()],
        "eq_ball": [-eq_r, eq_r],
        "rho_roa": rho_roa,
        "u_max": u_max,
        "dt": dt_flt,
        "V_dims": V_fast.dims,
        "ctrl_dims": ctrl_fast.dims,
        "w_bits": V_fast.w_bits,
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "B_dyn": B_dyn,
        "train_info": train_info,
        "nonlinearity": nonlin,
        "kd_stats": kd_stats,
        "lean_export": exp_info,
        "lean_verified": ok_lean,
        "lean_compile_s": lean_s,
        "empirical_quant_max_dV": float(dV_pts.max()),
    }
    out_json = ctu.RESULTS_DIR / "exp_c1_pendulum_neural_ctrl.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save visualization boxes + closed-loop rollouts
    leaves = ctu.collect_kd_leaves(root)
    viz_boxes = [
        {
            "kind": nd.kind,
            "x_lo": [v / float(D_b) for v in nd.x_lo_b],
            "x_hi": [v / float(D_b) for v in nd.x_hi_b],
            "max_dV": float(nd.record.max_dV_flt) if nd.record and nd.record.kind == "leaf" else 0.0,
        }
        for nd in leaves
    ]
    starts = [
        [-0.75, 0.7], [0.75, -0.7], [-0.65, -0.4], [0.65, 0.4],
        [-0.45, 0.9], [0.45, -0.9], [0.0, 1.0], [0.0, -1.0], [-0.72, 0.0], [0.72, 0.0],
    ]
    trajs = []
    for s0 in starts:
        cur = np.array(s0, dtype=np.float64)
        path = [cur.tolist()]
        for _ in range(140):
            u_val = float(ctrl_fast.eval_float(cur.reshape(1, -1))[0, 0])
            nxt = np.array([
                cur[0] + dt_flt * cur[1],
                cur[1] + dt_flt * (float(g_over_l_f) * math.sin(cur[0]) - float(damp_f) * cur[1] + u_val),
            ], dtype=np.float64)
            cur = nxt
            path.append(cur.tolist())
        trajs.append(path)
    (ctu.RESULTS_DIR / "exp_c1_viz.json").write_text(
        json.dumps({"boxes": viz_boxes, "trajectories": trajs, "eq_r": eq_r, "rho_roa": rho_roa}), encoding="utf-8"
    )
    print(f"\nSaved {out_json} cleanly! Exp C1 COMPLETE.")


if __name__ == "__main__":
    main()
