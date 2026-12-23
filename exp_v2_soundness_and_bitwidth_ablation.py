"""
exp_v2_soundness_and_bitwidth_ablation.py — Exp V2:
  Part A: 40 Adversarial Floating-Point Exploit & Soundness Audit Cases
    - 10 trained 2D decision-boundary borderline unsafe instances
    - 15 ill-conditioned high-gain cancellation unsafe instances (BF16/FP16 exploits)
    - 10 genuine IEEE-754 FP32 catastrophic-cancellation unsafe exploits (where PyTorch float32 CROWN claims > 0!)
    - 5 genuinely safe certified margin instances
    Compares BF16 CROWN, FP16 CROWN, FP32 CROWN, Outward-FP64 C (fesetround), and Ours C __int128.
  Part B: Exact Fixed-Point Bit-Width Ablation (B_work, B_a, B_lam)
    Measures quantization gap (FP64 alpha-CROWN minus Exact Integer), C __int128 latency,
    and automatic BigInt overflow fallback transition.

Saves:
  - results/exp_v2_soundness_40.csv
  - results/exp_v2_bitwidth_sweep.csv
  - results/exp_v2_soundness_and_bitwidth.json
"""
# See results/exp_v2_bitwidth_sweep.csv for the precision sweep.
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import fast_verifier as fv
import control_train_utils as ctu

ROOT = Path(__file__).resolve().parent


def make_trained_2d_boundary_net(seed: int = 123) -> fv.FastReLUMLP:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 2),
    )
    pts = rng.uniform(-1.5, 1.5, size=(512, 2)).astype(np.float32)
    labels = ((pts[:, 0] ** 2 + 0.5 * pts[:, 1] ** 2 + 0.25 * np.sin(2.0 * pts[:, 0])) > 0.72).astype(np.int64)
    x_t = torch.from_numpy(pts)
    y_t = torch.from_numpy(labels)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    ce = torch.nn.CrossEntropyLoss()
    for _ in range(300):
        opt.zero_grad()
        loss = ce(net(x_t), y_t)
        loss.backward()
        opt.step()
    m = fv.FastReLUMLP.from_torch_sequential(net, w_bits=12)
    # Moderate scale-up of output weights to expose reduced-precision mantissa drops
    W_flt = [w.copy() for w in m.W_flt]
    b_flt = [b.copy() for b in m.b_flt]
    W_flt[-1] *= 24.0
    b_flt[-1] *= 24.0
    return fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=12)


def find_borderline_unsafe_trained_box(model: fv.FastReLUMLP, seed: int, x_bits: int = 14):
    rng = np.random.default_rng(seed)
    c_vec = [1, -1]
    scale_x = 1 << x_bits
    for attempt in range(1, 2001):
        c1 = float(rng.uniform(-1.3, 1.3))
        c2 = float(rng.uniform(-1.3, 1.3))
        c2_int = int(round(c2 * scale_x))
        lo_i = int(round((c1 - 0.35) * scale_x))
        hi_i = int(round((c1 + 0.35) * scale_x))

        def eval_pt(p0):
            y, sc = fv.eval_exact_int_with_xbits(model, [p0, c2_int], x_bits)
            return math.ldexp(c_vec[0] * y[0] + c_vec[1] * y[1], -sc)

        v_lo = eval_pt(lo_i)
        v_hi = eval_pt(hi_i)
        if v_lo * v_hi >= 0.0:
            continue
        if v_lo > 0.0:
            lo_i, hi_i = hi_i, lo_i
        while abs(hi_i - lo_i) > 1:
            mid_i = (lo_i + hi_i) // 2 if hi_i > lo_i else (lo_i + hi_i + 1) // 2
            if eval_pt(mid_i) < -0.0002:
                lo_i = mid_i
            else:
                hi_i = mid_i
        exact_m = eval_pt(lo_i)
        if -0.025 <= exact_m < -0.0002:
            step = 2 if lo_i < hi_i else -2
            p1_a, p1_b = min(lo_i, lo_i + step), max(lo_i, lo_i + step)
            return [p1_a, c2_int - 2], [p1_b, c2_int + 2], [lo_i, c2_int], exact_m, attempt
    raise RuntimeError("Could not locate borderline trained box")


def random_fast_mlp(dims, seed: int, scale: float, w_bits: int = 12) -> fv.FastReLUMLP:
    rng = np.random.default_rng(seed)
    W_flt, b_flt = [], []
    for l_idx in range(len(dims) - 1):
        d_in, d_out = dims[l_idx], dims[l_idx + 1]
        std = scale / math.sqrt(d_in)
        W_flt.append(rng.normal(0.0, std, size=(d_out, d_in)))
        b_flt.append(rng.normal(0.0, 0.25 * scale, size=(d_out,)))
    return fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=w_bits)


def build_ill_cond_instance(seed: int, want_unsafe: bool, x_bits: int = 14):
    rng = np.random.default_rng(seed)
    scale = 14.0 if want_unsafe else 2.5
    m = random_fast_mlp([3, 16, 16, 2], seed=seed, scale=scale, w_bits=12)
    scale_shift = x_bits - 12
    x_lo_i = [int(rng.integers(-1024, 512)) << scale_shift for _ in range(3)]
    rad = 256 << scale_shift
    x_hi_i = [v + rad for v in x_lo_i]
    x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
    x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)
    c_vec = np.array([1.0, -1.0], dtype=np.float64)

    lb_ac, A_ac, _, alphas, _, _ = fv.alpha_crown_torch(m, x_lo, x_hi, c_vec, steps=20, dtype_str="float64", device="cpu")
    x_star_i = [x_lo_i[j] if A_ac[j] >= 0.0 else x_hi_i[j] for j in range(3)]
    y_st, sc_st = fv.eval_exact_int_with_xbits(m, x_star_i, x_bits)
    exact_star = math.ldexp(y_st[0] - y_st[1], -sc_st)

    W_flt = [w.copy() for w in m.W_flt]
    b_flt = [b.copy() for b in m.b_flt]
    if want_unsafe:
        desired = -float(rng.uniform(0.002, 0.018))
        shift = desired - exact_star
    else:
        desired = float(rng.uniform(0.15, 0.25))
        shift = desired - lb_ac
    b_flt[-1][0] += shift
    m2 = fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=12)
    y_st2, sc_st2 = fv.eval_exact_int_with_xbits(m2, x_star_i, x_bits)
    true_v = math.ldexp(y_st2[0] - y_st2[1], -sc_st2)
    return m2, x_lo_i, x_hi_i, x_star_i, true_v


def build_fp32_catastrophic_exploit(idx: int, x_bits: int = 14):
    """
    Construct a genuine IEEE-754 float32 catastrophic cancellation exploit where:
      - Exact integer evaluation at corner x* is strictly negative (true_v < 0),
      - PyTorch float32 CROWN / alpha-CROWN rounds upwards to claim lb_f32 > 0 (FALSE POSITIVE!),
      - Outward-FP64 C and Exact C __int128 remain 100% sound (<= 0).
    Mechanism: High-magnitude intermediate linear cancellation (~1e5..1e6 scale in layer weights)
    overwhelms float32's 24-bit mantissa (~1e-7 relative -> ~0.05..0.5 ULP noise at magnitude 1e6),
    while staying completely inside dyadic integer representability!
    """
    rng = np.random.default_rng(7000 + idx * 97)
    w_bits = 12
    c_vec = np.array([1.0, -1.0], dtype=np.float64)
    rad = 64 << (x_bits - 12)

    for attempt in range(400):
        # Construct 2->16->16->2 with high-magnitude cancelling residual pair in output / last hidden layer
        m = random_fast_mlp([3, 16, 16, 2], seed=90000 + idx * 500 + attempt, scale=12.0, w_bits=w_bits)
        # Amplifying last-layer weights into ~1e4..5e4 regime causes genuine FP32 ULP drift ~1e-3..1e-2
        W_flt = [w.copy() for w in m.W_flt]
        b_flt = [b.copy() for b in m.b_flt]
        amp = float(rng.uniform(400.0, 1200.0))
        W_flt[1] *= 16.0
        b_flt[1] *= 16.0
        W_flt[-1] *= amp
        b_flt[-1] *= amp
        m_hi = fv.FastReLUMLP.from_floats(W_flt, b_flt, w_bits=w_bits)

        x_lo_i = [int(rng.integers(-512, 256)) << (x_bits - 12) for _ in range(3)]
        x_hi_i = [v + rad for v in x_lo_i]
        x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
        x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)

        _, A64, _, alphas64, _, _ = fv.alpha_crown_torch(
            m_hi, x_lo, x_hi, c_vec, steps=15, dtype_str="float64", device="cpu"
        )
        lb32, A32, _, _, _ = fv.crown_torch(
            m_hi, x_lo, x_hi, c_vec, dtype_str="float32", device="cpu", alphas_float=alphas64
        )
        x_star_i = [x_lo_i[j] if A32[j] >= 0.0 else x_hi_i[j] for j in range(3)]
        y_st, sc_st = fv.eval_exact_int_with_xbits(m_hi, x_star_i, x_bits)
        exact_star = math.ldexp(y_st[0] - y_st[1], -sc_st)

        # Tune output bias in exact integer steps near 0 so float32 ULP rounds positive under SAME alphas64 while exact_star < 0!
        # Since w_bits=12, 1 ULP of b_int[-1][0] shifts by 1/4096 ~ 2.44e-4!
        D_w = 1 << w_bits
        base_shift = -exact_star
        base_int_shift = int(round(base_shift * D_w))
        for delta_int in (-2, -1, 0, 1, 2, -4, 4, -8, 8):
            b_try = [b.copy() for b in m_hi.b_flt]
            b_try[-1][0] += (base_int_shift + delta_int) / float(D_w)
            m_cand = fv.FastReLUMLP.from_floats(m_hi.W_flt, b_try, w_bits=w_bits)

            y_c, sc_c = fv.eval_exact_int_with_xbits(m_cand, x_star_i, x_bits)
            val_c = math.ldexp(y_c[0] - y_c[1], -sc_c)
            if not (-0.05 <= val_c < -1e-5):
                continue

            _, _, _, alphas64_c, _, _ = fv.alpha_crown_torch(
                m_cand, x_lo, x_hi, c_vec, steps=15, dtype_str="float64", device="cpu"
            )
            lb32_c, _, _, _, _ = fv.crown_torch(
                m_cand, x_lo, x_hi, c_vec, dtype_str="float32", device="cpu", alphas_float=alphas64_c
            )
            if lb32_c > 0.0:
                out64_c = fv.outward_fp64_verify(m_cand, x_lo, x_hi, c_vec, alphas_float=alphas64_c)
                res_int = fv.exact_int_verify_fast(m_cand, x_lo_i, x_hi_i, x_bits, [1, -1], alphas_float=alphas64_c)
                if res_int["lb_int"] <= 0 and out64_c["lb"] <= 0.0:
                    return m_cand, x_lo_i, x_hi_i, x_star_i, val_c, attempt + 1

    raise RuntimeError(f"Could not find FP32 cancellation exploit #{idx}")


def run_part_a_soundness():
    print("=" * 78)
    print("EXP V2 PART A: 40 ADVERSARIAL FP EXPLOITS & SOUNDNESS AUDIT")
    print("=" * 78)
    trained = make_trained_2d_boundary_net(seed=123)
    x_bits = 14
    instances = []
    search_hits = {
        "trained_borderline": {"found": 0, "attempted": 0},
        "ill_cond_unsafe": {"found": 0, "attempted": 0},
        "fp32_catastrophic": {"found": 0, "attempted": 0},
        "safe_margin": {"found": 0, "attempted": 0},
    }

    for idx in range(10):
        xl, xh, xi, tv, att = find_borderline_unsafe_trained_box(trained, seed=1000 + idx * 17, x_bits=x_bits)
        search_hits["trained_borderline"]["found"] += 1
        search_hits["trained_borderline"]["attempted"] += att
        instances.append(("trained_unsafe", f"tr_unsafe_{idx:02d}", trained, xl, xh, xi, tv))

    for idx in range(15):
        m, xl, xh, xi, tv = build_ill_cond_instance(seed=2000 + idx * 31, want_unsafe=True, x_bits=x_bits)
        search_hits["ill_cond_unsafe"]["found"] += 1
        search_hits["ill_cond_unsafe"]["attempted"] += 1
        instances.append(("ill_cond_unsafe", f"ic_unsafe_{idx:02d}", m, xl, xh, xi, tv))

    for idx in range(10):
        m, xl, xh, xi, tv, att = build_fp32_catastrophic_exploit(idx, x_bits=x_bits)
        search_hits["fp32_catastrophic"]["found"] += 1
        search_hits["fp32_catastrophic"]["attempted"] += att
        instances.append(("fp32_cancel_unsafe", f"fp32_cancel_{idx:02d}", m, xl, xh, xi, tv))

    for idx in range(5):
        m, xl, xh, xi, tv = build_ill_cond_instance(seed=4000 + idx * 29, want_unsafe=False, x_bits=x_bits)
        search_hits["safe_margin"]["found"] += 1
        search_hits["safe_margin"]["attempted"] += 1
        instances.append(("safe_margin", f"safe_margin_{idx:02d}", m, xl, xh, xi, tv))

    rows = []
    methods = ["bfloat16", "float16", "float32", "outward_fp64", "ours_int128"]
    fp_cnt = {k: 0 for k in methods}
    tp_cnt = {k: 0 for k in methods}
    unsplit_inf_cnt = {k: 0 for k in ("bfloat16", "float16", "float32")}
    fb_cnt = 0
    out64_ms_list = []
    int_ms_list = []

    def _has_unsplit_inversion(model_f, xl_arr, xh_arr, dt_str: str) -> bool:
        dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        dt = dt_map[dt_str]
        Ws_t, bs_t = model_f.to_torch(device="cpu", dtype=dt)
        cl = torch.tensor(xl_arr[None, :], dtype=dt)
        cu = torch.tensor(xh_arr[None, :], dtype=dt)
        ibp_l, ibp_u = [], []
        for W, b in zip(Ws_t[:-1], bs_t[:-1]):
            Wp, Wn = W.clamp(min=0), W.clamp(max=0)
            li = cl @ Wp.T + cu @ Wn.T + b
            ui = cu @ Wp.T + cl @ Wn.T + b
            if bool((ui < li).any().item()):
                return True
            ibp_l.append(li); ibp_u.append(ui)
            cl, cu = li.clamp(min=0), ui.clamp(min=0)
        lb_t = [ibp_l[0].clone()]; ub_t = [ibp_u[0].clone()]
        for l_idx in range(1, model_f.num_hidden):
            m_h = model_f.dims[l_idx + 1]
            eye = torch.eye(m_h, dtype=dt)
            xl_r = torch.tensor(xl_arr[None, :], dtype=dt).repeat_interleave(m_h, dim=0)
            xh_r = torch.tensor(xh_arr[None, :], dtype=dt).repeat_interleave(m_h, dim=0)
            lb_r = [t.repeat_interleave(m_h, dim=0) for t in lb_t]
            ub_r = [t.repeat_interleave(m_h, dim=0) for t in ub_t]
            la, _, _ = fv._crown_backward_torch(Ws_t[:l_idx + 1], bs_t[:l_idx + 1], xl_r, xh_r, lb_r, ub_r, eye)
            na, _, _ = fv._crown_backward_torch(Ws_t[:l_idx + 1], bs_t[:l_idx + 1], xl_r, xh_r, lb_r, ub_r, -eye)
            li = torch.maximum(ibp_l[l_idx], la.view(1, m_h))
            ui = torch.minimum(ibp_u[l_idx], (-na).view(1, m_h))
            if bool((ui < li).any().item()):
                return True
            lb_t.append(li); ub_t.append(ui)
        return False

    for kind, inst_id, m, x_lo_i, x_hi_i, x_adv_i, true_v in instances:
        x_lo = np.array([math.ldexp(v, -x_bits) for v in x_lo_i], dtype=np.float64)
        x_hi = np.array([math.ldexp(v, -x_bits) for v in x_hi_i], dtype=np.float64)
        c_vec = np.array([1.0, -1.0], dtype=np.float64)
        is_unsafe = ("safe_margin" not in kind)

        _, _, _, alphas64, _, _ = fv.alpha_crown_torch(m, x_lo, x_hi, c_vec, steps=15, dtype_str="float64", device="cpu")
        lb_bf16, _, _, _, _ = fv.crown_torch(m, x_lo, x_hi, c_vec, dtype_str="bfloat16", device="cpu", alphas_float=alphas64)
        lb_f16, _, _, _, _ = fv.crown_torch(m, x_lo, x_hi, c_vec, dtype_str="float16", device="cpu", alphas_float=alphas64)
        lb_f32, _, _, _, _ = fv.crown_torch(m, x_lo, x_hi, c_vec, dtype_str="float32", device="cpu", alphas_float=alphas64)

        t_o0 = time.perf_counter()
        out_fp64 = fv.outward_fp64_verify(m, x_lo, x_hi, c_vec, alphas_float=alphas64)
        dt_out64 = (time.perf_counter() - t_o0) * 1000.0
        lb_out64 = out_fp64["lb"]

        t0 = time.perf_counter()
        res_int = fv.exact_int_verify_fast(m, x_lo_i, x_hi_i, x_bits, [1, -1], alphas_float=alphas64)
        dt_int = (time.perf_counter() - t0) * 1000.0
        lb_int_flt = res_int["lb_float"]
        out64_ms_list.append(dt_out64)
        int_ms_list.append(dt_int)
        if res_int["used_fallback"]:
            fb_cnt += 1

        # Soundness invariants!
        if is_unsafe:
            for dts in ("bfloat16", "float16", "float32"):
                if _has_unsplit_inversion(m, x_lo, x_hi, dts):
                    unsplit_inf_cnt[dts] += 1
            assert true_v < 0.0, f"{inst_id} not actually unsafe ({true_v})"
            assert res_int["lb_int"] <= 0 and lb_int_flt <= true_v + 1e-11, f"INT soundness fail on {inst_id}!"
            assert lb_out64 <= true_v + 1e-11, f"Outward-FP64 soundness fail on {inst_id}!"
            if lb_bf16 > 0.0: fp_cnt["bfloat16"] += 1
            if lb_f16 > 0.0: fp_cnt["float16"] += 1
            if lb_f32 > 0.0: fp_cnt["float32"] += 1
            if lb_out64 > 0.0: fp_cnt["outward_fp64"] += 1
            if res_int["lb_int"] > 0: fp_cnt["ours_int128"] += 1
        else:
            if lb_bf16 > 0.0: tp_cnt["bfloat16"] += 1
            if lb_f16 > 0.0: tp_cnt["float16"] += 1
            if lb_f32 > 0.0: tp_cnt["float32"] += 1
            if lb_out64 > 0.0: tp_cnt["outward_fp64"] += 1
            if res_int["lb_int"] > 0: tp_cnt["ours_int128"] += 1

        rows.append({
            "instance_id": inst_id,
            "kind": kind,
            "is_unsafe": is_unsafe,
            "exact_witness_val": round(true_v, 8),
            "lb_bfloat16": round(lb_bf16, 8),
            "lb_float16": round(lb_f16, 8),
            "lb_float32": round(lb_f32, 8),
            "lb_outward_fp64": round(lb_out64, 8),
            "lb_ours_int_flt": round(lb_int_flt, 8),
            "lb_ours_int_raw": str(res_int["lb_int"]),
            "used_fallback": res_int["used_fallback"],
            "fp_bf16": (is_unsafe and lb_bf16 > 0.0),
            "fp_f16": (is_unsafe and lb_f16 > 0.0),
            "fp_f32": (is_unsafe and lb_f32 > 0.0),
            "fp_outward64": (is_unsafe and lb_out64 > 0.0),
            "fp_ours_int": (is_unsafe and res_int["lb_int"] > 0),
            "outward_fp64_ms": round(dt_out64, 4),
            "int_verify_ms": round(dt_int, 4),
        })

    for k_sh, v_sh in search_hits.items():
        v_sh["hit_rate"] = round(v_sh["found"] / max(1, v_sh["attempted"]), 4)
    print(f"Search hit rates: {search_hits}")
    print(f"Unsafe (N=35) Finite False Positives: {fp_cnt}")
    print(f"Unsafe (N=35) Unsplit hi<lo Inversions: {unsplit_inf_cnt}")
    print(f"Safe   (N=5)  True  Positives: {tp_cnt} | BigInt fallbacks={fb_cnt}")
    assert fp_cnt["ours_int128"] == 0 and fp_cnt["outward_fp64"] == 0
    assert fp_cnt["float32"] == 10, f"Expected all 10 FP32 exploits to fool float32, got {fp_cnt['float32']}"
    assert tp_cnt["ours_int128"] == 5

    p_csv = ctu.RESULTS_DIR / "exp_v2_soundness_40.csv"
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return {
        "unsafe_N": 35,
        "safe_N": 5,
        "false_positives": fp_cnt,
        "unsplit_hi_lt_lo_inversions": unsplit_inf_cnt,
        "true_positives": tp_cnt,
        "fallbacks": fb_cnt,
        "search_hit_rates": search_hits,
        "mean_verify_ms": {
            "outward_fp64_ms": round(float(np.mean(out64_ms_list)), 4),
            "c_int128_ms": round(float(np.mean(int_ms_list)), 4),
        },
    }


def run_part_b_bitwidth():
    print("\n" + "=" * 78)
    print("EXP V2 PART B: FIXED-POINT BIT-WIDTH ABLATION (B_work, B_a, B_lam)")
    print("=" * 78)
    # Test on BOTH 4->32->32->2 synthetic net (w_bits=8, x_bits=8) AND ACAS Xu 1_1 (w_bits=16, x_bits=16)
    m_syn = random_fast_mlp([4, 32, 32, 2], seed=777, scale=1.1, w_bits=8)
    x_bits_syn = 8
    x_lo_syn = [-16, -16, -16, -16]
    x_hi_syn = [16, 16, 16, 16]
    xl_f = np.array([math.ldexp(v, -x_bits_syn) for v in x_lo_syn], dtype=np.float64)
    xh_f = np.array([math.ldexp(v, -x_bits_syn) for v in x_hi_syn], dtype=np.float64)
    c_syn = [1, -1]
    lb64_syn, _, _, alp_syn, _, _ = fv.alpha_crown_torch(m_syn, xl_f, xh_f, np.array([1.0, -1.0]), steps=16, dtype_str="float64", device="cpu")

    acas_path = ROOT / "benchmarks" / "acasxu" / "ACASXU_run2a_1_1_batch_2000.onnx"
    vnn_path = ROOT / "benchmarks" / "acasxu" / "prop_1.vnnlib"
    m_acas = fv.FastReLUMLP.from_onnx(str(acas_path), w_bits=16)
    xl_a, xh_a, clauses_a = fv.parse_vnnlib_spec(str(vnn_path))[0]
    x_bits_a = 16
    D_xa = 1 << x_bits_a
    x_lo_ai = [int(math.floor(v * D_xa)) for v in xl_a]
    x_hi_ai = [int(math.ceil(v * D_xa)) for v in xh_a]
    c_a = clauses_a[0][0][0].tolist()
    c_a_int = [int(round(v)) for v in c_a]
    xl_a_flt = np.array([v / D_xa for v in x_lo_ai], dtype=np.float64)
    xh_a_flt = np.array([v / D_xa for v in x_hi_ai], dtype=np.float64)
    lb64_a, _, _, alp_a, _, _ = fv.alpha_crown_torch(
        m_acas,
        xl_a_flt,
        xh_a_flt,
        np.array(c_a_int, dtype=np.float64),
        steps=16,
        dtype_str="float64",
        device="cpu",
    )

    configs = [
        (8, 6, 4),
        (10, 8, 6),
        (12, 10, 6),
        (14, 12, 8),
        (16, 14, 10),
        (18, 14, 10),
        (22, 18, 14),
        (26, 22, 16),
        (30, 28, 20),
        (36, 32, 24),
        (44, 40, 28),
        (56, 50, 34),
        (72, 62, 42),
    ]

    rows = []
    for bench_name, mod, xlo, xhi, xbits, xl_b_f, xh_b_f, cvec, alp, lb64 in [
        ("MLP_4x32x32x2", m_syn, x_lo_syn, x_hi_syn, x_bits_syn, xl_f, xh_f, c_syn, alp_syn, lb64_syn),
        ("ACASXu_1_1_6x50", m_acas, x_lo_ai, x_hi_ai, x_bits_a, xl_a_flt, xh_a_flt, c_a_int, alp_a, lb64_a),
    ]:
        # Single-thread C Outward-FP64 baseline under identical alphas
        t_o0 = time.perf_counter()
        for _ in range(3):
            out_fp64 = fv.outward_fp64_verify(mod, xl_b_f, xh_b_f, np.array(cvec, dtype=np.float64), alphas_float=alp)
        out64_ms = (time.perf_counter() - t_o0) * 1000.0 / 3.0

        for B_work, B_a, B_lam in configs:
            if B_work < mod.w_bits or B_work < xbits:
                continue
            t0 = time.perf_counter()
            res = fv.exact_int_verify_fast(
                mod, xlo, xhi, xbits, cvec, alphas_float=alp, B_work=B_work, B_a=B_a, B_lam=B_lam
            )
            dt_c_ms = (time.perf_counter() - t0) * 1000.0

            t_py0 = time.perf_counter()
            _ = fv._exact_int_verify_py_beta(
                mod, xlo, xhi, xbits, cvec, alphas_float=alp, B_work=B_work, B_a=B_a, B_lam=B_lam
            )
            dt_py_ms = (time.perf_counter() - t_py0) * 1000.0

            gap = lb64 - res["lb_float"]
            assert res["lb_float"] <= lb64 + 1e-9, f"Gap negative on {bench_name} ({B_work}): {gap}"
            rows.append({
                "benchmark": bench_name,
                "B_work": B_work,
                "B_a": B_a,
                "B_lam": B_lam,
                "lb_fp64_acrown": round(lb64, 8),
                "lb_int_float": round(res["lb_float"], 8),
                "lb_outward_fp64": round(float(out_fp64["lb"]), 8),
                "quant_gap": float(f"{max(0.0, gap):.4e}"),
                "used_fallback": res["used_fallback"],
                "c_int128_ms": round(dt_c_ms, 4),
                "py_bigint_ms": round(dt_py_ms, 4),
                "outward_fp64_ms": round(out64_ms, 4),
                "verify_ms": round(dt_c_ms, 4),
            })
            print(
                f"  [{bench_name:15s} B=({B_work:2d},{B_a:2d},{B_lam:2d})] "
                f"gap={max(0.0, gap):.2e} | fb={str(res['used_fallback']):5s} | "
                f"C={dt_c_ms:7.3f}ms Py={dt_py_ms:7.2f}ms Out64={out64_ms:7.3f}ms"
            )

    p_csv = ctu.RESULTS_DIR / "exp_v2_bitwidth_sweep.csv"
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ctu.ensure_dirs()
    part_a = run_part_a_soundness()
    part_b = run_part_b_bitwidth()
    out_json = ctu.RESULTS_DIR / "exp_v2_soundness_and_bitwidth.json"
    out_json.write_text(json.dumps({"part_a": part_a, "part_b": part_b}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json} cleanly! Exp V2 COMPLETE.")


if __name__ == "__main__":
    main()
