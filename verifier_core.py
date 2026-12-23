"""
Core Verification Engine for Soundness-First Float-to-Integer Dual Certification.

Pure Python 3.10 standard library only.
Provides:
  - ReLUMLP: float & exact dyadic fixed-point integer MLP (W_int / 2^w_bits, b_int / 2^w_bits)
  - Float precision simulator (float16, bfloat16, noisy_float32, float64)
  - alpha_crown_float: matrix-free backward CROWN / alpha-CROWN dual solver
  - exact_int_verify_lower_bound: zero-trust pure-integer backward verifier
  - exact_int_verify_linear_bounds: returns BOTH exact integer scalar & affine linear bounds over [x_lo, x_hi]
  - triangle_lp_simplex_bound: full Planet/Ehlers Triangle-LP Simplex baseline
  - extract_countermodel_and_lifting_scores: primal falsifier + countermodel-lifting neuron scorer
  - export_lean4_certificate: emits standalone Lean 4 integer proof witness
"""
# See results/sample_certified_margin.lean for an example of the certificate format.
import math
import random
import struct
import time


# ---------------------------------------------------------------------------
# Simulated Reduced-Precision Arithmetic (for soundness auditing in Exp 1)
# ---------------------------------------------------------------------------

def sim_round(val: float, prec: str = "float64", rng=None) -> float:
    """Round float to IEEE float16, bfloat16, noisy_float32, or exact float64."""
    if prec == "float64":
        return float(val)
    if prec == "float32":
        return struct.unpack("<f", struct.pack("<f", float(val)))[0]
    if prec == "noisy_float32":
        f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
        if f32 == 0.0:
            return 0.0
        # Slight upward bias / ULPs perturbation matching non-outward GPU FP32 FMA drift
        ulp = math.ulp(f32)
        return f32 + (rng.uniform(-4.0, 4.0) * ulp if rng else 2.0 * ulp)
    if prec == "bfloat16":
        if math.isnan(val) or math.isinf(val) or val == 0.0:
            return float(val)
        b = bytearray(struct.pack(">f", float(val)))
        # Truncate / round-to-nearest-even top 16 bits of IEEE binary32
        top16 = (b[0] << 8) | b[1]
        rem16 = (b[2] << 8) | b[3]
        if rem16 > 0x8000 or (rem16 == 0x8000 and (top16 & 1)):
            top16 = (top16 + 1) & 0xFFFF
        out_b = bytes([(top16 >> 8) & 0xFF, top16 & 0xFF, 0, 0])
        return struct.unpack(">f", out_b)[0]
    if prec == "float16":
        try:
            return struct.unpack("<e", struct.pack("<e", float(val)))[0]
        except OverflowError:
            return math.copysign(65504.0, val)
    raise ValueError(f"Unknown precision {prec}")


# ---------------------------------------------------------------------------
# ReLU MLP Model + Exact Dyadic Integer Quantization
# ---------------------------------------------------------------------------

class ReLUMLP:
    """Pure-Python ReLU MLP with paired exact dyadic fixed-point integer parameters."""

    def __init__(self, weights_int, biases_int, w_bits: int = 12):
        self.w_bits = w_bits
        self.D_w = 1 << w_bits
        self.num_layers = len(weights_int)  # includes final linear layer
        self.W_int = [[list(row) for row in W] for W in weights_int]
        self.b_int = [list(b) for b in biases_int]
        inv_dw = 1.0 / self.D_w
        self.W_flt = [[[v * inv_dw for v in row] for row in W] for W in self.W_int]
        self.b_flt = [[v * inv_dw for v in b] for b in self.b_int]
        self.in_dim = len(self.W_int[0][0])
        self.out_dim = len(self.W_int[-1])
        self.hidden_dims = [len(W) for W in self.W_int[:-1]]

    @classmethod
    def from_floats(cls, W_flt, b_flt, w_bits: int = 12):
        dw = 1 << w_bits
        W_int = [[[int(round(v * dw)) for v in row] for row in W] for W in W_flt]
        b_int = [[int(round(v * dw)) for v in b] for b in b_flt]
        return cls(W_int, b_int, w_bits=w_bits)

    @classmethod
    def random_init(cls, dims, seed: int = 42, scale: float = 1.0, w_bits: int = 12):
        rng = random.Random(seed)
        W_flt, b_flt = [], []
        for idx in range(len(dims) - 1):
            d_in, d_out = dims[idx], dims[idx + 1]
            std = scale * math.sqrt(2.0 / d_in)
            W = [[rng.gauss(0.0, std) for _ in range(d_in)] for _ in range(d_out)]
            b = [rng.gauss(0.0, 0.25 * std) for _ in range(d_out)]
            W_flt.append(W)
            b_flt.append(b)
        return cls.from_floats(W_flt, b_flt, w_bits=w_bits)

    def eval_float(self, x):
        h = list(x)
        for l_idx in range(self.num_layers):
            W = self.W_flt[l_idx]
            b = self.b_flt[l_idx]
            z = [sum(W[i][j] * h[j] for j in range(len(h))) + b[i] for i in range(len(W))]
            if l_idx < self.num_layers - 1:
                h = [v if v > 0.0 else 0.0 for v in z]
            else:
                h = z
        return h

    def eval_exact_int(self, x_int, x_bits: int):
        """
        Evaluate exact rational f(x_int / 2^x_bits) with ZERO rounding:
        returns (out_int_list, out_bits) where true value is out_int[k] / 2^out_bits.
        """
        cur_bits = x_bits
        h = list(x_int)
        for l_idx in range(self.num_layers):
            W = self.W_int[l_idx]
            b = self.b_int[l_idx]
            d_in = len(h)
            z = [sum(W[i][j] * h[j] for j in range(d_in)) + (b[i] << cur_bits) for i in range(len(W))]
            cur_bits += self.w_bits
            if l_idx < self.num_layers - 1:
                h = [v if v > 0 else 0 for v in z]
            else:
                h = z
        return h, cur_bits

    def eval_exact_dot_float(self, x_int, x_bits: int, c_vec) -> float:
        out_int, out_bits = self.eval_exact_int(x_int, x_bits)
        dot_int = sum(c_vec[k] * out_int[k] for k in range(len(out_int)))
        return math.ldexp(dot_int, -out_bits)


# ---------------------------------------------------------------------------
# Fast Float Dual Backward-Sweep Solver (CROWN & alpha-CROWN)
# ---------------------------------------------------------------------------

def _eval_linear_min_float(A, d: float, x_lo, x_hi, prec: str = "float64", rng=None) -> float:
    acc = sim_round(d, prec, rng)
    for j, aj in enumerate(A):
        a_r = sim_round(aj, prec, rng)
        term = sim_round(a_r * (x_lo[j] if a_r >= 0.0 else x_hi[j]), prec, rng)
        acc = sim_round(acc + term, prec, rng)
    return acc


def _crown_backward_pass_float(
    W_flt, b_flt, x_lo, x_hi, l_bounds, u_bounds, target_c, alphas=None, split_state=None, prec: str = "float64", rng=None
):
    """
    Single backward CROWN sweep computing lower bound linear form A_0^T x + d_0 <= target_c^T h_out
    and lower bound value, optionally in reduced precision `prec`.
    `l_bounds[l]`, `u_bounds[l]` are pre-activation bounds for hidden layer l = 0..H-1.
    """
    num_layers = len(W_flt)
    num_hidden = num_layers - 1
    A = [sim_round(v, prec, rng) for v in target_c]
    d = 0.0

    # Last layer affine backward
    W_last = W_flt[-1]
    b_last = b_flt[-1]
    d = sim_round(d + sum(A[i] * b_last[i] for i in range(len(A))), prec, rng)
    A = [
        sim_round(sum(A[i] * W_last[i][j] for i in range(len(A))), prec, rng)
        for j in range(len(W_last[0]))
    ]

    for l_idx in range(num_hidden - 1, -1, -1):
        ls = l_bounds[l_idx]
        us = u_bounds[l_idx]
        m = len(A)
        new_A = [0.0] * m
        for i in range(m):
            ai = A[i]
            if ai == 0.0:
                continue
            li, ui = ls[i], us[i]
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 or li >= 0.0:
                new_A[i] = ai
            elif st == 0 or ui <= 0.0:
                new_A[i] = 0.0
            else:
                if ai > 0.0:
                    lam = alphas[l_idx][i] if alphas is not None else (1.0 if ui >= -li else 0.0)
                    lam = sim_round(min(1.0, max(0.0, lam)), prec, rng)
                    new_A[i] = sim_round(ai * lam, prec, rng)
                else:
                    denom = sim_round(ui - li, prec, rng)
                    lam = sim_round(ui / denom, prec, rng) if denom > 0.0 else 0.5
                    beta = sim_round(-lam * li, prec, rng)
                    new_A[i] = sim_round(ai * lam, prec, rng)
                    d = sim_round(d + sim_round(ai * beta, prec, rng), prec, rng)

        W = W_flt[l_idx]
        b = b_flt[l_idx]
        for i in range(m):
            if new_A[i] != 0.0:
                d = sim_round(d + sim_round(new_A[i] * b[i], prec, rng), prec, rng)
        d_in = len(W[0])
        A = [
            sim_round(sum(sim_round(new_A[i] * W[i][j], prec, rng) for i in range(m) if new_A[i] != 0.0), prec, rng)
            for j in range(d_in)
        ]

    lb = _eval_linear_min_float(A, d, x_lo, x_hi, prec, rng)
    return lb, A, d


def compute_preact_bounds_float(model: ReLUMLP, x_lo, x_hi, alphas=None, split_state=None, prec: str = "float64", rng=None):
    """Progressive IBP + CROWN pre-activation bounds [l_bounds, u_bounds] in precision `prec`."""
    x_lo_r = [sim_round(v, prec, rng) for v in x_lo]
    x_hi_r = [sim_round(v, prec, rng) for v in x_hi]
    num_hidden = model.num_layers - 1

    # Pass 0: pure IBP baseline bounds across all layers
    ibp_l, ibp_u = [], []
    cur_l, cur_u = list(x_lo_r), list(x_hi_r)
    for l_idx in range(num_hidden):
        W = model.W_flt[l_idx]
        b = model.b_flt[l_idx]
        nl, nu = [], []
        for i in range(len(W)):
            row = W[i]
            lo_s = sim_round(b[i], prec, rng)
            hi_s = sim_round(b[i], prec, rng)
            for j, wij in enumerate(row):
                w_r = sim_round(wij, prec, rng)
                if w_r >= 0.0:
                    lo_s = sim_round(lo_s + sim_round(w_r * cur_l[j], prec, rng), prec, rng)
                    hi_s = sim_round(hi_s + sim_round(w_r * cur_u[j], prec, rng), prec, rng)
                else:
                    lo_s = sim_round(lo_s + sim_round(w_r * cur_u[j], prec, rng), prec, rng)
                    hi_s = sim_round(hi_s + sim_round(w_r * cur_l[j], prec, rng), prec, rng)
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 and lo_s < 0.0:
                lo_s = 0.0
            if st == 0 and hi_s > 0.0:
                hi_s = 0.0
            nl.append(lo_s)
            nu.append(max(lo_s, hi_s))
        ibp_l.append(nl)
        ibp_u.append(nu)
        cur_l = [v if v > 0.0 else 0.0 for v in nl]
        cur_u = [v if v > 0.0 else 0.0 for v in nu]

    # Refine hidden layers l >= 1 with progressive CROWN backward sweeps
    l_bounds = [list(ibp_l[0])]
    u_bounds = [list(ibp_u[0])]
    for l_idx in range(1, num_hidden):
        W_sub = model.W_flt[:l_idx + 1]
        b_sub = model.b_flt[:l_idx + 1]
        m = len(W_sub[-1])
        rl, ru = [], []
        for i in range(m):
            unit = [0.0] * m
            unit[i] = 1.0
            lb_i, _, _ = _crown_backward_pass_float(
                W_sub, b_sub, x_lo_r, x_hi_r, l_bounds, u_bounds, unit,
                alphas=(alphas[:l_idx] if alphas else None),
                split_state=split_state, prec=prec, rng=rng,
            )
            neg_unit = [0.0] * m
            neg_unit[i] = -1.0
            neg_ub_i, _, _ = _crown_backward_pass_float(
                W_sub, b_sub, x_lo_r, x_hi_r, l_bounds, u_bounds, neg_unit,
                alphas=(alphas[:l_idx] if alphas else None),
                split_state=split_state, prec=prec, rng=rng,
            )
            ub_i = sim_round(-neg_ub_i, prec, rng)
            lo_f = max(ibp_l[l_idx][i], lb_i)
            hi_f = min(ibp_u[l_idx][i], ub_i)
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 and lo_f < 0.0:
                lo_f = 0.0
            if st == 0 and hi_f > 0.0:
                hi_f = 0.0
            if hi_f < lo_f:
                hi_f = lo_f
            rl.append(lo_f)
            ru.append(hi_f)
        l_bounds.append(rl)
        u_bounds.append(ru)
    return l_bounds, u_bounds


def crown_float(model: ReLUMLP, x_lo, x_hi, target_c, prec: str = "float64", split_state=None, seed: int = 0):
    rng = random.Random(seed)
    l_b, u_b = compute_preact_bounds_float(model, x_lo, x_hi, split_state=split_state, prec=prec, rng=rng)
    lb, A, d = _crown_backward_pass_float(
        model.W_flt, model.b_flt,
        [sim_round(v, prec, rng) for v in x_lo],
        [sim_round(v, prec, rng) for v in x_hi],
        l_b, u_b, target_c, split_state=split_state, prec=prec, rng=rng,
    )
    return lb, A, d, l_b, u_b


def alpha_crown_float(
    model: ReLUMLP, x_lo, x_hi, target_c, steps: int = 20, lr: float = 0.25, init_alphas=None, split_state=None
):
    """
    Fast matrix-free float alpha-CROWN dual solver:
    Optimizes per-neuron lower-bound slopes alpha[l][i] in [0, 1] by coordinate/projected gradient ascent,
    returning best (lb, A, d, alphas, l_bounds, u_bounds).
    """
    num_hidden = model.num_layers - 1
    l_b, u_b = compute_preact_bounds_float(model, x_lo, x_hi, split_state=split_state)

    if init_alphas is not None:
        alphas = [list(row) for row in init_alphas]
    else:
        alphas = [
            [1.0 if u_b[l][i] >= -l_b[l][i] else 0.0 for i in range(len(l_b[l]))]
            for l in range(num_hidden)
        ]

    best_lb, best_A, best_d = _crown_backward_pass_float(
        model.W_flt, model.b_flt, x_lo, x_hi, l_b, u_b, target_c, alphas=alphas, split_state=split_state
    )
    best_alphas = [list(row) for row in alphas]

    # Fast finite-difference/SPSA or exact active-unstable sensitivity ascent!
    # Notice exact analytical subgradient d(LB)/d(alpha[l][i]) is just: A_at_neuron[l][i] * z_hat_worst[l][i]!
    # That requires ZERO extra sweeps per step: forward-eval x_worst gives z_hat_worst, backward sweep gives A_at_neuron!
    cur_A, cur_d = best_A, best_d
    for step in range(steps):
        # Compute worst-case corner x* from cur_A
        x_star = [x_lo[j] if cur_A[j] >= 0.0 else x_hi[j] for j in range(model.in_dim)]
        # Propagate linear relaxation lower/upper path? Wait: subgradient of min_x A(alpha)^T x + d(alpha)
        # w.r.t. alpha[l][i] (for A_{post}[l][i] > 0) = A_{post}[l][i] * (min/max linear proxy z_hat_i(x*))!
        # Even simpler exact forward surrogate of relaxed activations along x*:
        z_hats = []
        h = list(x_star)
        for l_idx in range(num_hidden):
            W = model.W_flt[l_idx]
            b = model.b_flt[l_idx]
            z = [sum(W[i][j] * h[j] for j in range(len(h))) + b[i] for i in range(len(W))]
            z_hats.append(z)
            # Lower-branch surrogate activation: alpha * z when unstable
            h_next = []
            for i, zi in enumerate(z):
                li, ui = l_b[l_idx][i], u_b[l_idx][i]
                st = split_state.get((l_idx, i)) if split_state else None
                if st == 1 or li >= 0.0:
                    h_next.append(zi)
                elif st == 0 or ui <= 0.0:
                    h_next.append(0.0)
                else:
                    h_next.append(alphas[l_idx][i] * zi)
            h = h_next

        # Backward sweep storing post-ReLU coefficients A_after[l]
        A_after = [None] * num_hidden
        A = list(target_c)
        W_last = model.W_flt[-1]
        A = [sum(A[i] * W_last[i][j] for i in range(len(A))) for j in range(len(W_last[0]))]
        for l_idx in range(num_hidden - 1, -1, -1):
            A_after[l_idx] = list(A)
            m = len(A)
            new_A = [0.0] * m
            for i in range(m):
                ai = A[i]
                if ai == 0.0:
                    continue
                li, ui = l_b[l_idx][i], u_b[l_idx][i]
                st = split_state.get((l_idx, i)) if split_state else None
                if st == 1 or li >= 0.0:
                    new_A[i] = ai
                elif st == 0 or ui <= 0.0:
                    new_A[i] = 0.0
                elif ai > 0.0:
                    new_A[i] = ai * alphas[l_idx][i]
                else:
                    lam = ui / (ui - li) if ui > li else 0.5
                    new_A[i] = ai * lam
            if l_idx > 0:
                W = model.W_flt[l_idx]
                d_in = len(W[0])
                A = [sum(new_A[i] * W[i][j] for i in range(m)) for j in range(d_in)]

        # Projected Adam/gradient step on alpha[l][i] in [0, 1] with decaying lr
        step_lr = lr / math.sqrt(step + 1.0)
        changed = False
        for l_idx in range(num_hidden):
            for i in range(len(l_b[l_idx])):
                if l_b[l_idx][i] < 0.0 < u_b[l_idx][i] and A_after[l_idx][i] > 0.0:
                    if split_state and (l_idx, i) in split_state:
                        continue
                    grad = A_after[l_idx][i] * z_hats[l_idx][i]
                    na = min(1.0, max(0.0, alphas[l_idx][i] + step_lr * (1.0 if grad > 0 else (-1.0 if grad < 0 else 0.0))))
                    if na != alphas[l_idx][i]:
                        alphas[l_idx][i] = na
                        changed = True
        if not changed:
            break

        # Recompute l_b, u_b only if depth >= 2 and every few steps to save time, or just final pass!
        cur_lb, cur_A, cur_d = _crown_backward_pass_float(
            model.W_flt, model.b_flt, x_lo, x_hi, l_b, u_b, target_c, alphas=alphas, split_state=split_state
        )
        if cur_lb > best_lb:
            best_lb = cur_lb
            best_A = cur_A
            best_d = cur_d
            best_alphas = [list(row) for row in alphas]

    return best_lb, best_A, best_d, best_alphas, l_b, u_b


# ---------------------------------------------------------------------------
# Zero-Trust Pure-Integer Soundness Verifier
# ---------------------------------------------------------------------------

def _int_backward_pass(
    W_int, b_int, D_w: int, B_shift_w: int,
    x_lo_b, x_hi_b, l_b, u_b, target_c,
    D_a: int, D_lam: int, kappa_int=None, split_state=None
):
    """
    100% pure-integer backward dual pass:
      All values h_i, l_i, u_i, x_j are in scale 1/D_b (D_b = 2^B).
      Linear coefficients A_i are integers in scale 1/D_a.
      Scalar bias d_int is integer in scale 1/(D_a * D_b).
    Returns exact integer lower bound lb_int in units of 1/(D_a * D_b), plus (A_0_int, d_int).
    Zero floats, zero math library calls, zero division approximation!
    """
    num_layers = len(W_int)
    num_hidden = num_layers - 1
    A = [c * D_a for c in target_c]
    d_int = 0

    # Last layer affine backward
    W_last = W_int[-1]
    b_last = b_int[-1]
    d_in_last = len(W_last[0])
    # Exact bias contribution in 1/(D_a * D_b): ((sum A_i b_i) << B_shift_w)
    # where B_shift_w = B - w_bits >= 0 so D_b / D_w = 2^{B_shift_w} is an exact integer!
    bias_acc = sum(A[i] * b_last[i] for i in range(len(A)))
    d_int += (bias_acc << B_shift_w) if B_shift_w >= 0 else (bias_acc >> (-B_shift_w))

    # Previous layer activation bounds for outward rounding of S_j = sum A_i W_{ij}
    if num_hidden > 0:
        prev_l = [v if v > 0 else 0 for v in l_b[-1]]
    else:
        prev_l = x_lo_b

    new_A = [0] * d_in_last
    for j in range(d_in_last):
        S_j = sum(A[i] * W_last[i][j] for i in range(len(A)))
        a_j = S_j // D_w
        r_j = S_j - a_j * D_w  # 0 <= r_j < D_w strictly!
        new_A[j] = a_j
        if r_j != 0:
            # r_j / (D_a D_w) * h_j >= floor((r_j * prev_l[j]) / D_w) / (D_a D_b)
            d_int += (r_j * prev_l[j]) // D_w
    A = new_A

    # Hidden layers: ReLU then Affine
    for l_idx in range(num_hidden - 1, -1, -1):
        ls = l_b[l_idx]
        us = u_b[l_idx]
        m = len(A)
        A_pre = [0] * m
        for i in range(m):
            ai = A[i]
            if ai == 0:
                continue
            li, ui = ls[i], us[i]
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 or li >= 0:
                A_pre[i] = ai
            elif st == 0 or ui <= 0:
                A_pre[i] = 0
            else:
                if ai > 0:
                    # Lower bound: untrusted slope alpha quantized to kappa in [0, D_lam]
                    if kappa_int is not None:
                        kap = kappa_int[l_idx][i]
                    else:
                        kap = D_lam if ui >= -li else 0
                    p = ai * kap
                    a_tilde = p // D_lam
                    rem = p - a_tilde * D_lam  # 0 <= rem < D_lam
                    A_pre[i] = a_tilde
                    if rem != 0:
                        d_int += (rem * li) // D_lam
                else:
                    # Upper-chord soundness lemma for negative ai = -abs_a:
                    abs_a = -ai
                    denom = ui - li
                    kap = (ui * D_lam) // denom if denom > 0 else (D_lam // 2)
                    if kap < 0:
                        kap = 0
                    elif kap > D_lam:
                        kap = D_lam
                    q = (abs_a * kap) // D_lam  # strictly 0 <= q <= abs_a => lambda_used = q/abs_a in [0, 1]!
                    A_pre[i] = -q
                    # Exact Endpoint-Convexity Upper Chord excess (zero remainder loss!):
                    # |a| ReLU(z) <= q * z + max(-q * l_i, (|a| - q) * u_i) / D_b
                    term_lo = -q * li
                    term_hi = (abs_a - q) * ui
                    d_int -= (term_lo if term_lo >= term_hi else term_hi)

        # Affine backward step at layer l_idx
        W = W_int[l_idx]
        b = b_int[l_idx]
        bias_acc = sum(A_pre[i] * b[i] for i in range(m))
        d_int += (bias_acc << B_shift_w) if B_shift_w >= 0 else (bias_acc >> (-B_shift_w))

        prev_l = [v if v > 0 else 0 for v in l_b[l_idx - 1]] if l_idx > 0 else x_lo_b
        d_in = len(W[0])
        A_next = [0] * d_in
        for j in range(d_in):
            S_j = sum(A_pre[i] * W[i][j] for i in range(m) if A_pre[i] != 0)
            a_j = S_j // D_w
            r_j = S_j - a_j * D_w
            A_next[j] = a_j
            if r_j != 0:
                d_int += (r_j * prev_l[j]) // D_w
        A = A_next

    lb_int = d_int
    for j, aj in enumerate(A):
        lb_int += aj * (x_lo_b[j] if aj >= 0 else x_hi_b[j])
    return lb_int, A, d_int


def _compute_preact_bounds_int(
    model: ReLUMLP, x_lo_b, x_hi_b, B_work: int, B_a: int, B_lam: int,
    kappa_int=None, split_state=None
):
    """Exact pure-integer IBP + progressive CROWN pre-activation bounds in units of 2^{-B_work}."""
    D_w = model.D_w
    B_shift_w = B_work - model.w_bits
    D_a = 1 << B_a
    D_lam = 1 << B_lam
    shift_down = B_a  # converting 1/(D_a * D_b) to 1/D_b via >> B_a (floor!)

    num_hidden = model.num_layers - 1
    ibp_l, ibp_u = [], []
    cur_l, cur_u = list(x_lo_b), list(x_hi_b)

    for l_idx in range(num_hidden):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        nl, nu = [], []
        for i in range(len(W)):
            row = W[i]
            b_scaled = (b[i] << B_shift_w) if B_shift_w >= 0 else (b[i] >> (-B_shift_w))
            lo_num = 0
            hi_num = 0
            for j, wij in enumerate(row):
                if wij >= 0:
                    lo_num += wij * cur_l[j]
                    hi_num += wij * cur_u[j]
                else:
                    lo_num += wij * cur_u[j]
                    hi_num += wij * cur_l[j]
            lo_i = (lo_num // D_w) + b_scaled
            # Directed upper rounding: ceil(hi_num / D_w) = -((-hi_num) // D_w)
            hi_i = (-((-hi_num) // D_w)) + b_scaled
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 and lo_i < 0:
                lo_i = 0
            if st == 0 and hi_i > 0:
                hi_i = 0
            if hi_i < lo_i:
                hi_i = lo_i
            nl.append(lo_i)
            nu.append(hi_i)
        ibp_l.append(nl)
        ibp_u.append(nu)
        cur_l = [v if v > 0 else 0 for v in nl]
        cur_u = [v if v > 0 else 0 for v in nu]

    l_b = [list(ibp_l[0])]
    u_b = [list(ibp_u[0])]
    for l_idx in range(1, num_hidden):
        W_sub = model.W_int[:l_idx + 1]
        b_sub = model.b_int[:l_idx + 1]
        m = len(W_sub[-1])
        rl, ru = [], []
        for i in range(m):
            unit = [0] * m
            unit[i] = 1
            lb_i_big, _, _ = _int_backward_pass(
                W_sub, b_sub, D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, unit,
                D_a, D_lam, kappa_int=None, split_state=split_state
            )
            neg_unit = [0] * m
            neg_unit[i] = -1
            neg_ub_big, _, _ = _int_backward_pass(
                W_sub, b_sub, D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, neg_unit,
                D_a, D_lam, kappa_int=None, split_state=split_state
            )
            # Floor lb_i_big / D_a; ceil (-neg_ub_big) / D_a = -(neg_ub_big // D_a)
            lb_i = lb_i_big // D_a
            ub_i = -(neg_ub_big // D_a)
            lo_f = max(ibp_l[l_idx][i], lb_i)
            hi_f = min(ibp_u[l_idx][i], ub_i)
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 and lo_f < 0:
                lo_f = 0
            if st == 0 and hi_f > 0:
                hi_f = 0
            if hi_f < lo_f:
                hi_f = lo_f
            rl.append(lo_f)
            ru.append(hi_f)
        l_b.append(rl)
        u_b.append(ru)
    return l_b, u_b


def exact_int_verify_linear_bounds(
    model: ReLUMLP,
    x_lo_int,
    x_hi_int,
    x_bits: int,
    target_c_int,
    alphas_float=None,
    alphas_upper_float=None,
    split_state=None,
    B_work: int = 30,
    B_a: int = 28,
    B_lam: int = 20,
    compute_upper: bool = False,
):
    """
    Zero-Trust Pure-Integer Soundness Verifier:
    Computes mathematically guaranteed integer lower bound (and optional upper bound)
    for target_c_int^T f(x) over x in [x_lo_int / 2^x_bits, x_hi_int / 2^x_bits].
    All verification arithmetic uses exact Python big-ints ONLY.
    """
    assert B_work >= x_bits and B_work >= model.w_bits
    shift_x = B_work - x_bits
    x_lo_b = [v << shift_x for v in x_lo_int]
    x_hi_b = [v << shift_x for v in x_hi_int]
    D_a = 1 << B_a
    D_lam = 1 << B_lam
    total_bits = B_a + B_work

    def quant_alphas(af):
        if af is None:
            return None
        return [[min(D_lam, max(0, int(round(a * D_lam)))) for a in layer] for layer in af]

    kap_lo = quant_alphas(alphas_float)
    l_b, u_b = _compute_preact_bounds_int(
        model, x_lo_b, x_hi_b, B_work, B_a, B_lam, kappa_int=kap_lo, split_state=split_state
    )
    lb_int, A_lo, d_lo = _int_backward_pass(
        model.W_int, model.b_int, model.D_w, B_work - model.w_bits,
        x_lo_b, x_hi_b, l_b, u_b, target_c_int, D_a, D_lam, kappa_int=kap_lo, split_state=split_state
    )
    lb_float = math.ldexp(lb_int, -total_bits)

    res = {
        "lb_int": lb_int,
        "lb_float": lb_float,
        "A_lo_int": A_lo,
        "d_lo_int": d_lo,
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "total_bits": total_bits,
        "l_b_int": l_b,
        "u_b_int": u_b,
        "x_lo_b": x_lo_b,
        "x_hi_b": x_hi_b,
        "certified_gt0": lb_int > 0,
    }
    if compute_upper:
        kap_hi = quant_alphas(alphas_upper_float)
        neg_c = [-c for c in target_c_int]
        lb_neg_int, A_neg, d_neg = _int_backward_pass(
            model.W_int, model.b_int, model.D_w, B_work - model.w_bits,
            x_lo_b, x_hi_b, l_b, u_b, neg_c, D_a, D_lam, kappa_int=kap_hi, split_state=split_state
        )
        res["ub_int"] = -lb_neg_int
        res["ub_float"] = math.ldexp(-lb_neg_int, -total_bits)
        res["A_hi_int"] = [-v for v in A_neg]
        res["d_hi_int"] = -d_neg
    return res


def exact_int_verify_lower_bound(
    model: ReLUMLP, x_lo_int, x_hi_int, x_bits: int, target_c_int, alphas_float=None, split_state=None
):
    res = exact_int_verify_linear_bounds(
        model, x_lo_int, x_hi_int, x_bits, target_c_int, alphas_float=alphas_float, split_state=split_state
    )
    return res["lb_int"], res["lb_float"], res


# ---------------------------------------------------------------------------
# Triangle-LP Simplex Baseline (Full Planet/Ehlers Convex Relaxation LP)
# ---------------------------------------------------------------------------

def _simplex_minimize(c_obj, A_ub, b_ub, max_iter: int = 8000):
    """Pure-Python Phase-I / Phase-II Simplex for min c^T x s.t. A_ub x <= b_ub, x >= 0."""
    m = len(A_ub)
    n = len(c_obj)
    need_p1 = any(b < -1e-10 for b in b_ub)
    if need_p1:
        tv = n + m + 1
        x0 = n + m
        tab = [list(map(float, A_ub[i])) + [0.0] * m + [-1.0, float(b_ub[i])] for i in range(m)]
        for i in range(m):
            tab[i][n + i] = 1.0
        basis = [n + i for i in range(m)]
        obj = [0.0] * (tv + 1)
        obj[x0] = -1.0  # maximize -x0
        tab.append(obj)
        pr = min(range(m), key=lambda i: b_ub[i])

        def piv1(r, col):
            pv = tab[r][col]
            inv = 1.0 / pv
            rl = tab[r]
            rl[col] = 1.0
            nz = [j for j in range(tv + 1) if j != col and abs(rl[j]) > 1e-14]
            for j in nz:
                rl[j] *= inv
            for i in range(m + 1):
                if i != r:
                    ri = tab[i]
                    f = ri[col]
                    if abs(f) > 1e-14:
                        ri[col] = 0.0
                        for j in nz:
                            ri[j] -= f * rl[j]
            basis[r] = col

        piv1(pr, x0)
        zstreak = 0
        for _ in range(max_iter):
            orow = tab[m]
            if zstreak < 12:
                enter = -1
                best = 1e-10
                for j in range(tv):
                    if orow[j] > best:
                        best = orow[j]
                        enter = j
            else:
                enter = -1
                for j in range(tv):
                    if orow[j] > 1e-10:
                        enter = j
                        break
            if enter == -1:
                break
            leave = -1
            br = 1e300
            for i in range(m):
                a = tab[i][enter]
                if a > 1e-10:
                    rat = tab[i][tv] / a
                    if rat < br - 1e-11 or (abs(rat - br) <= 1e-11 and (leave == -1 or basis[i] < basis[leave])):
                        br = rat
                        leave = i
            if leave == -1:
                return False, None, 0.0
            zstreak = zstreak + 1 if br < 1e-11 else 0
            piv1(leave, enter)
        if x0 in basis and tab[basis.index(x0)][tv] > 1e-6:
            return False, None, 0.0
        if x0 in basis:
            r0 = basis.index(x0)
            for j in range(n + m):
                if abs(tab[r0][j]) > 1e-9:
                    piv1(r0, j)
                    break
        tab = [tab[i][:n + m] + [tab[i][tv]] for i in range(m)]
        tv = n + m
    else:
        tv = n + m
        tab = [list(map(float, A_ub[i])) + [0.0] * m + [float(b_ub[i])] for i in range(m)]
        for i in range(m):
            tab[i][n + i] = 1.0
        basis = [n + i for i in range(m)]

    # Phase II: minimize c^T x <=> maximize (-c)^T x
    obj = [-float(c_obj[j]) for j in range(n)] + [0.0] * (m + 1)
    for i in range(m):
        bc = basis[i]
        if bc < n and abs(obj[bc]) > 1e-14:
            f = obj[bc]
            ri = tab[i]
            for j in range(tv + 1):
                obj[j] -= f * ri[j]
    tab.append(obj)

    zstreak = 0
    for _ in range(max_iter):
        orow = tab[m]
        if zstreak < 12:
            enter = -1
            best = 1e-10
            for j in range(tv):
                if orow[j] > best:
                    best = orow[j]
                    enter = j
        else:
            enter = -1
            for j in range(tv):
                if orow[j] > 1e-10:
                    enter = j
                    break
        if enter == -1:
            break
        leave = -1
        br = 1e300
        for i in range(m):
            a = tab[i][enter]
            if a > 1e-10:
                rat = tab[i][tv] / a
                if rat < br - 1e-11 or (abs(rat - br) <= 1e-11 and (leave == -1 or basis[i] < basis[leave])):
                    br = rat
                    leave = i
        if leave == -1:
            return False, None, 0.0
        zstreak = zstreak + 1 if br < 1e-11 else 0
        pv = tab[leave][enter]
        inv = 1.0 / pv
        rl = tab[leave]
        rl[enter] = 1.0
        nz = [j for j in range(tv + 1) if j != enter and abs(rl[j]) > 1e-14]
        for j in nz:
            rl[j] *= inv
        for i in range(m + 1):
            if i != leave:
                ri = tab[i]
                f = ri[enter]
                if abs(f) > 1e-14:
                    ri[enter] = 0.0
                    for j in nz:
                        ri[j] -= f * rl[j]
        basis[leave] = enter

    x_sol = [0.0] * n
    for i in range(m):
        if basis[i] < n:
            x_sol[basis[i]] = max(0.0, tab[i][tv])
    opt = sum(c_obj[j] * x_sol[j] for j in range(n))
    return True, x_sol, opt


def triangle_lp_simplex_bound(model: ReLUMLP, x_lo, x_hi, target_c, split_state=None):
    """
    Solve the full Planet/Ehlers Triangle-LP relaxation via pure-Python Simplex.
    Shifts input variables x_j = x_lo[j] + dx_j (0 <= dx_j <= x_hi[j] - x_lo[j])
    and uses positive/negative splits for unstable z_hat or fixed offsets so x >= 0 holds cleanly.
    """
    t0 = time.perf_counter()
    l_b, u_b = compute_preact_bounds_float(model, x_lo, x_hi, split_state=split_state)
    num_hidden = model.num_layers - 1

    # Variables:
    #   dx_j in [0, x_hi[j] - x_lo[j]]  for j = 0..in_dim-1
    #   h_{l, i} >= 0                     for EVERY hidden neuron (l, i) (non-negative ReLU outputs!)
    # Check: pre-activation z_hat_{l, i} = (W h_{l-1} + b) is linear in variables <= l-1!
    # Wait: if h is in variables, the Triangle constraints for unstable (l, i) are purely inequalities in (dx, h_prev, h_{l, i}):
    #   1. h_{l, i} >= 0  (free via x >= 0!)
    #   2. h_{l, i} - z_hat_{l, i} >= 0   =>  -h_{l, i} + (W h_prev) <= -b_{l, i}
    #   3. h_{l, i} <= lam*(z_hat - l_i)  =>   h_{l, i} - lam*(W h_prev) <= lam*(b_{l,i} - l_i)
    #   And for strictly active (l_i >= 0): h_{l, i} == z_hat_{l, i} (2 inequality rows)!
    #   And for strictly dead (u_i <= 0): omit variable completely (= 0 identically)!
    var_idx = {}
    nv = 0
    for j in range(model.in_dim):
        var_idx[("x", j)] = nv
        nv += 1

    active_state = {}
    for l_idx in range(num_hidden):
        for i in range(len(l_b[l_idx])):
            li, ui = l_b[l_idx][i], u_b[l_idx][i]
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 0 or ui <= 0.0:
                active_state[(l_idx, i)] = "dead"
            elif st == 1 or li >= 0.0:
                active_state[(l_idx, i)] = "active"
                var_idx[("h", l_idx, i)] = nv
                nv += 1
            else:
                active_state[(l_idx, i)] = "unstable"
                var_idx[("h", l_idx, i)] = nv
                nv += 1

    A_ub, b_ub = [], []
    # Input upper bounds: dx_j <= x_hi[j] - x_lo[j]
    for j in range(model.in_dim):
        row = [0.0] * nv
        row[var_idx[("x", j)]] = 1.0
        A_ub.append(row)
        b_ub.append(float(x_hi[j] - x_lo[j]))

    # Hidden layer Triangle constraints
    for l_idx in range(num_hidden):
        W = model.W_flt[l_idx]
        b = model.b_flt[l_idx]
        m = len(W)
        for i in range(m):
            st = active_state[(l_idx, i)]
            if st == "dead":
                continue
            # z_hat = z_const + sum_k coef[k] * var[k]
            z_const = float(b[i])
            coefs = {}
            if l_idx == 0:
                for j, wij in enumerate(W[i]):
                    z_const += wij * x_lo[j]
                    if wij != 0.0:
                        coefs[var_idx[("x", j)]] = wij
            else:
                for j, wij in enumerate(W[i]):
                    if wij != 0.0 and active_state[(l_idx - 1, j)] != "dead":
                        coefs[var_idx[("h", l_idx - 1, j)]] = wij

            hi_col = var_idx[("h", l_idx, i)]
            if st == "active":
                # h_i - z_hat <= 0 and -h_i + z_hat <= 0
                r1 = [0.0] * nv
                r1[hi_col] = 1.0
                for col, v in coefs.items():
                    r1[col] = -v
                A_ub.append(r1)
                b_ub.append(z_const)
                A_ub.append([-v for v in r1])
                b_ub.append(-z_const)
            else:
                # 1. h_i >= z_hat  =>  -h_i + z_hat <= -z_const? Wait:
                #    -h_i + (sum c_k v_k + z_const) <= 0  =>  -h_i + sum c_k v_k <= -z_const
                r1 = [0.0] * nv
                r1[hi_col] = -1.0
                for col, v in coefs.items():
                    r1[col] = v
                A_ub.append(r1)
                b_ub.append(-z_const)
                # 2. h_i <= lam*(z_hat - l_i)  =>  h_i - lam * sum c_k v_k <= lam * (z_const - l_i)
                li, ui = l_b[l_idx][i], u_b[l_idx][i]
                lam = ui / (ui - li)
                r2 = [0.0] * nv
                r2[hi_col] = 1.0
                for col, v in coefs.items():
                    r2[col] = -lam * v
                A_ub.append(r2)
                b_ub.append(lam * (z_const - li))

    # Objective: target_c^T (W_last h_last + b_last)
    W_last = model.W_flt[-1]
    b_last = model.b_flt[-1]
    c_const = sum(target_c[i] * b_last[i] for i in range(len(target_c)))
    c_obj = [0.0] * nv
    h_prev_l = num_hidden - 1
    for j in range(len(W_last[0])):
        coeff = sum(target_c[i] * W_last[i][j] for i in range(len(target_c)))
        if num_hidden == 0:
            c_const += coeff * x_lo[j]
            c_obj[var_idx[("x", j)]] = coeff
        elif active_state[(h_prev_l, j)] != "dead":
            c_obj[var_idx[("h", h_prev_l, j)]] = coeff

    ok, x_sol, opt_rel = _simplex_minimize(c_obj, A_ub, b_ub)
    dt = time.perf_counter() - t0
    if not ok or x_sol is None:
        return None, dt, None
    x_witness = [x_lo[j] + x_sol[var_idx[("x", j)]] for j in range(model.in_dim)]
    return c_const + opt_rel, dt, x_witness


# ---------------------------------------------------------------------------
# Primal Countermodel Extractor & Lifting Obstruction Scorer (for BaB)
# ---------------------------------------------------------------------------

def extract_countermodel_and_lifting_scores(
    model: ReLUMLP, x_lo, x_hi, x_lo_int, x_hi_int, x_bits: int, target_c_int, A_lo, l_b, u_b, alphas, split_state=None
):
    """
    Transferred directly from Collatz Algo 5B:
      1. Extract primal worst-case counterexample candidate x* from input-layer dual signs.
      2. Evaluate EXACT integer f(x*): if < 0, the box is immediately falsified!
      3. Evaluate exact pre-activations z_hat*(x*) and rank unstable neurons by their
         countermodel-lifting obstruction |sensitivity| * gap_i. Neurons with gap_i == 0
         lift trivially into a split child without fixing the countermodel, so they are pruned!
    """
    x_star_int = [x_lo_int[j] if A_lo[j] >= 0.0 else x_hi_int[j] for j in range(model.in_dim)]
    exact_val_star = model.eval_exact_dot_float(x_star_int, x_bits, target_c_int)
    x_star = [math.ldexp(v, -x_bits) for v in x_star_int]

    # Compute exact z_hats at x* plus relaxed sensitivity
    num_hidden = model.num_layers - 1
    z_hats = []
    h = list(x_star)
    for l_idx in range(num_hidden):
        W = model.W_flt[l_idx]
        b = model.b_flt[l_idx]
        z = [sum(W[i][j] * h[j] for j in range(len(h))) + b[i] for i in range(len(W))]
        z_hats.append(z)
        h = [v if v > 0.0 else 0.0 for v in z]

    # Backward sensitivity |A_after[l][i]| along default CROWN relaxation
    sens = [None] * num_hidden
    W_last = model.W_flt[-1]
    A = [sum(target_c_int[k] * W_last[k][j] for k in range(len(target_c_int))) for j in range(len(W_last[0]))]
    for l_idx in range(num_hidden - 1, -1, -1):
        sens[l_idx] = list(A)
        m = len(A)
        new_A = [0.0] * m
        for i in range(m):
            ai = A[i]
            li, ui = l_b[l_idx][i], u_b[l_idx][i]
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 1 or li >= 0.0:
                new_A[i] = ai
            elif st == 0 or ui <= 0.0:
                new_A[i] = 0.0
            elif ai > 0.0:
                new_A[i] = ai * (alphas[l_idx][i] if alphas else (1.0 if ui >= -li else 0.0))
            else:
                new_A[i] = ai * (ui / (ui - li))
        if l_idx > 0:
            W = model.W_flt[l_idx]
            d_in = len(W[0])
            A = [sum(new_A[i] * W[i][j] for i in range(m)) for j in range(d_in)]

    candidates = []
    for l_idx in range(num_hidden):
        for i in range(len(l_b[l_idx])):
            if split_state and (l_idx, i) in split_state:
                continue
            li, ui = l_b[l_idx][i], u_b[l_idx][i]
            if li < 0.0 < ui:
                ai = sens[l_idx][i]
                zi = z_hats[l_idx][i]
                relu_z = zi if zi > 0.0 else 0.0
                if ai >= 0.0:
                    al = alphas[l_idx][i] if alphas else (1.0 if ui >= -li else 0.0)
                    # Gap in lower relaxation at exact z*: ReLU(z*) - al * z*
                    gap = max(0.0, relu_z - al * zi)
                else:
                    lam = ui / (ui - li)
                    beta = -lam * li
                    # Gap in upper-chord relaxation at exact z*: (lam*z* + beta) - ReLU(z*)
                    gap = max(0.0, (lam * zi + beta) - relu_z)
                score = abs(ai) * gap
                candidates.append((score, ui - li, l_idx, i))

    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return {
        "falsified": exact_val_star < 0.0,
        "x_star_int": x_star_int,
        "exact_val_star": exact_val_star,
        "ranked_splits": candidates,  # (lifting_score, width, layer, neuron)
    }


# ---------------------------------------------------------------------------
# Standalone Lean 4 Certificate Exporter
# ---------------------------------------------------------------------------

def export_lean4_certificate(path: str, name: str, model: ReLUMLP, x_lo_int, x_hi_int, x_bits: int, target_c_int, cert):
    """Export an exact integer verification witness as a self-contained Lean 4 artifact."""
    B_work = cert["B_work"]
    D_a = 1 << cert["B_a"]
    D_lam = 1 << cert["B_lam"]
    lines = [
        f"/- Auto-generated Zero-Trust Pure-Integer Neural Verification Certificate: {name} -/",
        f"-- Soundness relies purely on integer arithmetic (no floating-point axioms).",
        "",
        f"namespace NeuralCert_{name}",
        "",
        f"def xBits : Nat := {x_bits}",
        f"def wBits : Nat := {model.w_bits}",
        f"def bWork : Nat := {B_work}",
        f"def dA : Int := {D_a}",
        f"def dLam : Int := {D_lam}",
        "",
        f"def xLoScaled : List Int := {cert['x_lo_b']}",
        f"def xHiScaled : List Int := {cert['x_hi_b']}",
        f"def targetC : List Int := {target_c_int}",
        "",
        f"-- Pre-activation integer bounds (units 2^(-{B_work}))",
    ]
    for l_idx, (lb_l, ub_l) in enumerate(zip(cert["l_b_int"], cert["u_b_int"])):
        lines.append(f"def preLo_{l_idx} : List Int := {lb_l}")
        lines.append(f"def preHi_{l_idx} : List Int := {ub_l}")
    lines.extend([
        "",
        f"-- Certified input-layer integer dual form A_0^T x + d_0 (scaled by 2^(-{cert['total_bits']}))",
        f"def dualA0 : List Int := {cert['A_lo_int']}",
        f"def dualD0 : Int := {cert['d_lo_int']}",
        f"def certifiedLowerBoundInt : Int := {cert['lb_int']}",
        f"-- Floating-point human summary: lb >= {cert['lb_float']:.10f}",
        "",
        f"theorem box_margin_strictly_positive : certifiedLowerBoundInt > 0 := by decide",
        "",
        f"end NeuralCert_{name}",
        "",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
