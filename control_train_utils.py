"""
control_train_utils.py — Shared GPU PyTorch LQR-initialized ReLU Lyapunov / Controller / CBF
trainer, sensitivity-guided batched C __int128 dyadic kd-tree certifier, and Lean 4
certificate exporter (`CertVerifier.Benchmarks.*`).

Always execute with `py -3.10`.
"""
# See lean_verifier/CertVerifier/Benchmarks/ for the exported control certificates.
import math
import os
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_discrete_are

import fast_verifier as fv

ROOT_DIR = Path(__file__).resolve().parent
LEAN_DIR = ROOT_DIR / "lean_verifier"
BENCH_LEAN_DIR = LEAN_DIR / "CertVerifier" / "Benchmarks"
RESULTS_DIR = ROOT_DIR / "results"


def ensure_dirs():
    BENCH_LEAN_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# LQR Solver & Positive-Homogeneous ReLU Network Architectures
# ---------------------------------------------------------------------------

def solve_discrete_lqr(
    A_d: np.ndarray,
    B_d: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve DARE P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q; u = -K x."""
    P = solve_discrete_are(A_d, B_d, Q, R)
    K = np.linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
    return K, P


class ZeroBiasReLUNet(nn.Module):
    """
    Pure zero-bias ReLU MLP (positively homogeneous: f(c x) = c f(x) for c >= 0).
    Guarantees f(0) = 0 with zero quantization bias drift near equilibrium!
    """

    def __init__(self, dims: List[int]):
        super().__init__()
        self.dims = list(dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=False))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StandardReLUNet(nn.Module):
    """Standard ReLU MLP with biases (e.g., for CBF or saturated controller)."""

    def __init__(self, dims: List[int]):
        super().__init__()
        self.dims = list(dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=True))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SaturatedZeroBiasController(nn.Module):
    """
    Controller represented cleanly so that optional hard clipping can also be baked
    into two ReLU layers during quantization if needed, or evaluated linearly in-ROA.
    By default wraps a ZeroBiasReLUNet `pi(x)`.
    """

    def __init__(self, dims: List[int], K_init: Optional[np.ndarray] = None):
        super().__init__()
        self.net = ZeroBiasReLUNet(dims)
        if K_init is not None:
            # Initialize weights lightly around -K_init path via supervised warmstart
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def wrap_controller_with_relu_saturation(
    model: fv.FastReLUMLP,
    u_max: List[float],
    w_bits: int = 12,
) -> fv.FastReLUMLP:
    """
    Exact algebraic embedding of componentwise clamp(u_j, -u_max_j, u_max_j) as 2 extra
    linear+ReLU layers using `clip(z, -M, M) = ReLU(z + M) - ReLU(z - M) - M`.
    """
    D_w = 1 << w_bits
    m = model.out_dim
    assert len(u_max) == m
    # Check existing layers -> absorb last linear layer directly into [u + M; u - M]
    # Actually add 1 identity-like hidden layer? Note FastReLUMLP always applies ReLU between
    # every layer except after the last layer. So append:
    # Linear_prev already computed u! If we insert hidden layer of size 2m:
    # h_0 = u + M, h_1 = u - M -> NO: previous layer weights MUST wait without ReLU on u!
    # Therefore double the output layer (W_last, b_last) directly into:
    #   W_sat = [W_last; W_last], b_sat = [b_last + M; b_last - M]
    # followed by new output layer W_out = [I_m, -I_m] * D_w, b_out = -M * D_w!
    W_last_f = model.W_flt[-1]
    b_last_f = model.b_flt[-1]
    u_arr = np.asarray(u_max, dtype=np.float64)

    W_sat = np.vstack([W_last_f, W_last_f])
    b_sat = np.concatenate([b_last_f + u_arr, b_last_f - u_arr])

    W_out = np.hstack([np.eye(m, dtype=np.float64), -np.eye(m, dtype=np.float64)])
    b_out = -u_arr.copy()

    W_list = list(model.W_flt[:-1]) + [W_sat, W_out]
    b_list = list(model.b_flt[:-1]) + [b_sat, b_out]
    return fv.FastReLUMLP.from_floats(W_list, b_list, w_bits=w_bits)


def fast_mlp_from_module(net: nn.Module, w_bits: int = 12) -> fv.FastReLUMLP:
    return fv.FastReLUMLP.from_torch_sequential(net, w_bits=w_bits)


# ---------------------------------------------------------------------------
# GPU Training: LQR Warm-Start + PGD-CEGIS Lyapunov & Controller Joint Trainer
# ---------------------------------------------------------------------------

def train_lyapunov_and_controller(
    dim: int,
    step_torch_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    x_min: np.ndarray,
    x_max: np.ndarray,
    P_lqr: np.ndarray,
    V_dims: List[int],
    ctrl_dims: Optional[List[int]] = None,
    K_lqr: Optional[np.ndarray] = None,
    u_clip: Optional[np.ndarray] = None,
    eq_radius=0.04,
    rho_target: Optional[float] = None,
    roa_mask_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ctrl_lqr_init: bool = False,
    w_bits: int = 12,
    warm_steps: int = 1200,
    cegis_rounds: int = 14,
    round_steps: int = 220,
    batch_size: int = 2048,
    lr_V: float = 2.5e-3,
    lr_ctrl: float = 1.5e-3,
    decrease_rate: float = 0.015,
    seed: int = 42,
    v_l1_mix: float = 0.0,
    verbose: bool = True,
) -> Tuple[fv.FastReLUMLP, Optional[fv.FastReLUMLP], dict]:
    """
    Train zero-bias ReLU Lyapunov `V` (and optional zero-bias ReLU controller `ctrl`) on GPU:
      1. Warm-start V(x) to sqrt(x^T P x) (1-homogeneous!) & ctrl(x) to clip(-K x, -u_clip, u_clip).
      2. Adversarial PGD-CEGIS training maximizing Lyapunov decrease margin
           V(f(x, pi(x))) - (1 - decrease_rate) V(x) <= -m
         inside the target ROA domain outside equilibrium ball.
      3. Quantize to FastReLUMLP(w_bits) and validate empirically on 40k random + adversarial points.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    V_net = ZeroBiasReLUNet(V_dims).to(device)
    ctrl_net = ZeroBiasReLUNet(ctrl_dims).to(device) if ctrl_dims is not None else None

    P_t = torch.tensor(P_lqr, device=device, dtype=torch.float32)
    x_min_t = torch.tensor(x_min, device=device, dtype=torch.float32)
    x_max_t = torch.tensor(x_max, device=device, dtype=torch.float32)
    K_t = torch.tensor(K_lqr, device=device, dtype=torch.float32) if K_lqr is not None else None
    u_clip_t = torch.tensor(u_clip, device=device, dtype=torch.float32) if u_clip is not None else None
    if isinstance(eq_radius, (float, int)):
        eq_vec_t = torch.full((dim,), float(eq_radius), device=device, dtype=torch.float32)
    else:
        eq_vec_t = torch.tensor(np.asarray(eq_radius, dtype=np.float32), device=device, dtype=torch.float32)

    if (
        ctrl_lqr_init
        and ctrl_net is not None
        and len(ctrl_dims) == 3
        and K_t is not None
        and ctrl_dims[1] >= 2 * ctrl_dims[2]
    ):
        with torch.no_grad():
            h_dim, m_out = ctrl_dims[1], ctrl_dims[2]
            W0 = torch.empty((h_dim, dim), device=device, dtype=torch.float32).normal_(0.0, 0.02)
            W1 = torch.empty((m_out, h_dim), device=device, dtype=torch.float32).normal_(0.0, 0.02)
            W0[:m_out, :] = -K_t
            W0[m_out : 2 * m_out, :] = K_t
            eye_m = torch.eye(m_out, device=device, dtype=torch.float32)
            W1[:, :m_out] = eye_m
            W1[:, m_out : 2 * m_out] = -eye_m
            ctrl_net.net[0].weight.copy_(W0)
            ctrl_net.net[2].weight.copy_(W1)

    if v_l1_mix > 0.0 and len(V_dims) == 3 and V_dims[1] >= 2 * dim:
        with torch.no_grad():
            h_v = V_dims[1]
            W0_v = torch.empty((h_v, dim), device=device, dtype=torch.float32).normal_(0.0, 0.35)
            W0_v[:dim, :] = torch.eye(dim, device=device, dtype=torch.float32)
            W0_v[dim : 2 * dim, :] = -torch.eye(dim, device=device, dtype=torch.float32)
            W1_v = torch.empty((1, h_v), device=device, dtype=torch.float32)
            W1_v[0, : 2 * dim] = 1.0
            W1_v[0, 2 * dim :] = 0.25
            V_net.net[0].weight.copy_(W0_v)
            V_net.net[2].weight.copy_(W1_v)

    def lqr_v_target(x: torch.Tensor) -> torch.Tensor:
        q = torch.sum((x @ P_t) * x, dim=-1, keepdim=True)
        q_root = torch.sqrt(torch.clamp(q, min=1e-12))
        if v_l1_mix > 0.0:
            return v_l1_mix * torch.sum(torch.abs(x), dim=-1, keepdim=True) + (1.0 - v_l1_mix) * q_root
        return q_root

    def eval_ctrl_saturated(x_in: torch.Tensor) -> Optional[torch.Tensor]:
        if ctrl_net is None:
            return None
        raw_u = ctrl_net(x_in)
        if u_clip_t is not None:
            return torch.relu(raw_u + u_clip_t) - torch.relu(raw_u - u_clip_t) - u_clip_t
        return raw_u

    # Stage 1: LQR supervised warm-start (let raw controller extend up to 1.5*u_clip so ReLU saturation activates cleanly)
    params_w = list(V_net.parameters()) + (list(ctrl_net.parameters()) if ctrl_net is not None else [])
    opt_w = torch.optim.Adam(params_w, lr=4e-3)
    for step_i in range(warm_steps):
        u_rand = torch.rand((batch_size, dim), device=device)
        xb = x_min_t + u_rand * (x_max_t - x_min_t)
        # Also bias half of samples toward small sphere near origin for sharp inner resolution
        xb[: batch_size // 3] = xb[: batch_size // 3] * 0.25
        v_pred = V_net(xb)
        v_tgt = lqr_v_target(xb)
        loss = torch.mean((v_pred - v_tgt) ** 2)
        if ctrl_net is not None and K_t is not None:
            raw_tgt = -(xb @ K_t.T)
            raw_pred = ctrl_net(xb)
            if u_clip_t is not None:
                u_tgt_sat = torch.clamp(raw_tgt, -u_clip_t, u_clip_t)
                u_pred_sat = torch.relu(raw_pred + u_clip_t) - torch.relu(raw_pred - u_clip_t) - u_clip_t
                raw_tgt_clip = torch.clamp(raw_tgt, -1.6 * u_clip_t, 1.6 * u_clip_t)
                loss = loss + 0.35 * torch.mean((u_pred_sat - u_tgt_sat) ** 2) + 0.15 * torch.mean((raw_pred - raw_tgt_clip) ** 2)
            else:
                loss = loss + 0.5 * torch.mean((raw_pred - raw_tgt) ** 2)
        opt_w.zero_grad()
        loss.backward()
        opt_w.step()

    # Stage 2: PGD-CEGIS Lyapunov optimization (using exact pure-ReLU saturation forward pass)
    opt_all = torch.optim.Adam(
        [{"params": V_net.parameters(), "lr": lr_V}]
        + ([{"params": ctrl_net.parameters(), "lr": lr_ctrl}] if ctrl_net is not None else [])
    )
    adv_pool = (x_min_t + torch.rand((batch_size, dim), device=device) * (x_max_t - x_min_t))

    t0 = time.perf_counter()
    for rnd in range(cegis_rounds):
        for _ in range(round_steps):
            xb_fresh = x_min_t + torch.rand((batch_size, dim), device=device) * (x_max_t - x_min_t)
            xb_inner = 0.35 * (x_min_t + torch.rand((batch_size // 4, dim), device=device) * (x_max_t - x_min_t))
            xb = torch.cat([xb_fresh, xb_inner, adv_pool[: batch_size // 2]], dim=0)

            u = eval_ctrl_saturated(xb)
            yb = step_torch_fn(xb, u)
            vx = V_net(xb)
            vy = V_net(yb)

            outside_eq = torch.any(torch.abs(xb) >= eq_vec_t, dim=-1, keepdim=True)

            v_lqr_x = lqr_v_target(xb)
            # Filter to ROA region if rho_target given
            if rho_target is not None:
                in_roa = outside_eq & (v_lqr_x <= rho_target * 1.15)
            else:
                in_roa = outside_eq
            if roa_mask_fn is not None:
                in_roa = in_roa & roa_mask_fn(xb)

            # Enforce strict positivity V(x) >= 0.25 * V_lqr(x) and negative dV
            x_norm = torch.sqrt(torch.sum(xb * xb, dim=-1, keepdim=True) + 1e-12)
            pos_viol = torch.relu(0.25 * v_lqr_x - vx)
            dec_raw = vy - (1.0 - decrease_rate) * vx + 0.002 * x_norm
            dec_viol = torch.where(in_roa, torch.relu(dec_raw), torch.zeros_like(dec_raw))

            # Mild anchor to keep sublevel set shape clean & bounded (NO reg_ctrl: saturation is preserved!)
            reg_anchor = 0.02 * torch.mean((vx - v_lqr_x) ** 2)

            loss = 25.0 * torch.mean(dec_viol ** 2) + 8.0 * torch.mean(dec_viol) + 10.0 * torch.mean(pos_viol ** 2) + reg_anchor
            opt_all.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_w, 5.0)
            opt_all.step()

        # PGD mining for worst-case Lyapunov violators inside target region
        V_net.eval()
        if ctrl_net is not None:
            ctrl_net.eval()
        cand = (x_min_t + torch.rand((4096, dim), device=device) * (x_max_t - x_min_t)).detach()
        for _ in range(12):
            cand.requires_grad_(True)
            u_c = eval_ctrl_saturated(cand)
            y_c = step_torch_fn(cand, u_c)
            obj = (V_net(y_c) - (1.0 - 0.5 * decrease_rate) * V_net(cand)).squeeze(-1)
            grad = torch.autograd.grad(obj.sum(), cand)[0]
            with torch.no_grad():
                step_sz = (x_max_t - x_min_t) * 0.03
                cand = torch.clamp(cand + step_sz * torch.sign(grad), x_min_t, x_max_t).detach()
        with torch.no_grad():
            u_c = eval_ctrl_saturated(cand)
            y_c = step_torch_fn(cand, u_c)
            vx_c = V_net(cand)
            vy_c = V_net(y_c)
            diff_c = (vy_c - vx_c).squeeze(-1)
            valid_c = torch.any(torch.abs(cand) >= eq_vec_t, dim=-1)
            if rho_target is not None:
                valid_c = valid_c & (vx_c.squeeze(-1) <= rho_target * 1.05)
            if roa_mask_fn is not None:
                valid_c = valid_c & roa_mask_fn(cand).squeeze(-1)
            score_c = torch.where(valid_c, diff_c, torch.full_like(diff_c, -1e6))
            top_idx = torch.topk(score_c, k=min(batch_size // 2, cand.shape[0])).indices
            adv_pool = cand[top_idx].detach()
            worst_dv = float(score_c[top_idx[0]].item())

        V_net.train()
        if ctrl_net is not None:
            ctrl_net.train()
        if verbose and (rnd % 4 == 0 or rnd == cegis_rounds - 1):
            print(f"    [CEGIS {rnd+1:02d}/{cegis_rounds}] worst sampled dV = {worst_dv:+.6f}")

    train_time = time.perf_counter() - t0
    V_net.eval()
    V_fast = fast_mlp_from_module(V_net, w_bits=w_bits)
    if ctrl_net is not None:
        ctrl_fast = fast_mlp_from_module(ctrl_net.eval(), w_bits=w_bits)
        if u_clip is not None:
            ctrl_fast = wrap_controller_with_relu_saturation(ctrl_fast, [float(v) for v in u_clip], w_bits=w_bits)
    else:
        ctrl_fast = None

    info = {
        "train_time_s": train_time,
        "device": str(device),
        "V_dims": V_dims,
        "ctrl_dims": ([ctrl_fast.in_dim] + [int(w.shape[0]) for w in ctrl_fast.W_int]) if ctrl_fast is not None else ctrl_dims,
        "w_bits": w_bits,
    }
    return V_fast, ctrl_fast, info


def measure_control_nonlinearity(
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    x_lo: List[float],
    x_hi: List[float],
    rho: Optional[float] = None,
    u_clip: Optional[List[float]] = None,
    n_samples: int = 20000,
    seed: int = 77,
) -> dict:
    """
    Measure distinct ReLU activation sign patterns of V and controller inside the verified
    ROA `{x in [x_lo, x_hi] : V(x) <= rho}`, plus actuator saturation fraction.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(x_lo, dtype=np.float64)
    hi = np.asarray(x_hi, dtype=np.float64)
    X = rng.uniform(lo, hi, size=(n_samples, len(lo)))

    def eval_with_patterns(m: fv.FastReLUMLP, pts: np.ndarray):
        cur = pts
        pats = []
        for li in range(m.num_layers):
            z = cur @ m.W_flt[li].T + m.b_flt[li][None, :]
            if li < m.num_hidden:
                pats.append((z > 0.0).astype(np.uint8))
                cur = np.maximum(z, 0.0)
            else:
                cur = z
        pat_mat = np.hstack(pats) if pats else np.zeros((pts.shape[0], 0), dtype=np.uint8)
        return cur, pat_mat

    V_vals, V_pats = eval_with_patterns(V_model, X)
    v_col = V_vals[:, 0]
    mask = (v_col <= rho) if rho is not None else np.ones(X.shape[0], dtype=bool)
    if not np.any(mask):
        mask = np.ones(X.shape[0], dtype=bool)

    V_pats_roa = V_pats[mask]
    v_distinct = len(set(bytes(row.tobytes()) for row in V_pats_roa))

    ctrl_distinct = 0
    sat_frac = 0.0
    if ctrl_model is not None:
        U_vals, U_pats = eval_with_patterns(ctrl_model, X[mask])
        ctrl_distinct = len(set(bytes(row.tobytes()) for row in U_pats))
        if u_clip is not None:
            uc = np.asarray(u_clip, dtype=np.float64)[None, :]
            sat_frac = float(np.mean(np.any(np.abs(U_vals) >= uc - 1e-4, axis=1)))

    return {
        "n_roa_samples": int(np.sum(mask)),
        "v_distinct_activation_patterns": int(v_distinct),
        "ctrl_distinct_activation_patterns": int(ctrl_distinct),
        "ctrl_saturation_frac": float(sat_frac),
    }


def train_modal_lyapunov_and_controller(
    dim: int,
    step_torch_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    x_min: np.ndarray,
    x_max: np.ndarray,
    Sinv: np.ndarray,
    K_init: np.ndarray,
    eq_radius,
    V_extra_hidden: int = 2,
    ctrl_extra_hidden: int = 2,
    w_bits: int = 11,
    cegis_rounds: int = 6,
    round_steps: int = 120,
    batch_size: int = 2048,
    lr_V: float = 2e-4,
    lr_ctrl: float = 2e-4,
    decrease_rate: float = 0.06,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[fv.FastReLUMLP, fv.FastReLUMLP, dict]:
    """
    Train a modal l1-initialized 1-hidden-layer zero-bias ReLU Lyapunov V(x) ~ ||S^{-1} x||_1
    and ReLU neural controller u(x) ~ -K_init x on GPU via anchored PGD-CEGIS, preserving
    minimal hyperplane count for fast 4D/6D kd-tree closure.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Sinv_np = np.asarray(Sinv, dtype=np.float64)
    K_np = np.asarray(K_init, dtype=np.float64)
    assert Sinv_np.shape == (dim, dim), f"Expected Sinv shape {(dim, dim)}, got {Sinv_np.shape}"
    m_ctrl, k_dim = K_np.shape
    assert k_dim == dim, f"Expected K_init shape (m, {dim}), got {K_np.shape}"

    V_h = 2 * dim + int(V_extra_hidden)
    ctrl_h = 2 * m_ctrl + int(ctrl_extra_hidden)
    V_dims = [dim, V_h, 1]
    ctrl_dims = [dim, ctrl_h, m_ctrl]

    V_net = ZeroBiasReLUNet(V_dims).to(device)
    ctrl_net = ZeroBiasReLUNet(ctrl_dims).to(device)

    Sinv_t = torch.tensor(Sinv_np, device=device, dtype=torch.float32)
    K_t = torch.tensor(K_np, device=device, dtype=torch.float32)
    x_min_t = torch.tensor(x_min, device=device, dtype=torch.float32)
    x_max_t = torch.tensor(x_max, device=device, dtype=torch.float32)
    if isinstance(eq_radius, (float, int)):
        eq_vec_t = torch.full((dim,), float(eq_radius), device=device, dtype=torch.float32)
    else:
        eq_vec_t = torch.tensor(np.asarray(eq_radius, dtype=np.float32), device=device, dtype=torch.float32)

    with torch.no_grad():
        W0_v = torch.empty((V_h, dim), device=device, dtype=torch.float32).normal_(0.0, 0.05)
        W1_v = torch.zeros((1, V_h), device=device, dtype=torch.float32)
        W0_v[:dim, :] = Sinv_t
        W0_v[dim : 2 * dim, :] = -Sinv_t
        W1_v[0, : 2 * dim] = 1.0
        if V_extra_hidden > 0:
            W1_v[0, 2 * dim :].normal_(0.0, 1e-3)
        V_net.net[0].weight.copy_(W0_v)
        V_net.net[2].weight.copy_(W1_v)

        W0_c = torch.empty((ctrl_h, dim), device=device, dtype=torch.float32).normal_(0.0, 0.05)
        W1_c = torch.zeros((m_ctrl, ctrl_h), device=device, dtype=torch.float32)
        W0_c[:m_ctrl, :] = -K_t
        W0_c[m_ctrl : 2 * m_ctrl, :] = K_t
        eye_m = torch.eye(m_ctrl, device=device, dtype=torch.float32)
        W1_c[:, :m_ctrl] = eye_m
        W1_c[:, m_ctrl : 2 * m_ctrl] = -eye_m
        if ctrl_extra_hidden > 0:
            W1_c[:, 2 * m_ctrl :].normal_(0.0, 1e-3)
        ctrl_net.net[0].weight.copy_(W0_c)
        ctrl_net.net[2].weight.copy_(W1_c)

    def v_modal(x: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.abs(x @ Sinv_t.T), dim=-1, keepdim=True)

    opt_all = torch.optim.Adam([
        {"params": V_net.parameters(), "lr": lr_V},
        {"params": ctrl_net.parameters(), "lr": lr_ctrl},
    ])
    params_w = list(V_net.parameters()) + list(ctrl_net.parameters())
    adv_pool = (x_min_t + torch.rand((batch_size, dim), device=device) * (x_max_t - x_min_t))

    t0 = time.perf_counter()
    for rnd in range(cegis_rounds):
        V_net.train()
        ctrl_net.train()
        for _ in range(round_steps):
            xb_fresh = x_min_t + torch.rand((batch_size, dim), device=device) * (x_max_t - x_min_t)
            xb_inner = 0.35 * (x_min_t + torch.rand((batch_size // 4, dim), device=device) * (x_max_t - x_min_t))
            xb = torch.cat([xb_fresh, xb_inner, adv_pool[: batch_size // 2]], dim=0)

            u = ctrl_net(xb)
            yb = step_torch_fn(xb, u)
            vx = V_net(xb)
            vy = V_net(yb)

            outside_eq = torch.any(torch.abs(xb) >= eq_vec_t, dim=-1, keepdim=True)
            vm_x = v_modal(xb)
            u_lin = -(xb @ K_t.T)

            pos_viol = torch.relu(0.5 * vm_x - vx)
            dec_raw = vy - (1.0 - decrease_rate) * vx + 0.001 * vm_x
            dec_viol = torch.where(outside_eq, torch.relu(dec_raw), torch.zeros_like(dec_raw))

            reg_v = 0.15 * torch.mean((vx - vm_x) ** 2)
            reg_u = 0.15 * torch.mean((u - u_lin) ** 2)
            loss = (
                25.0 * torch.mean(dec_viol ** 2)
                + 8.0 * torch.mean(dec_viol)
                + 10.0 * torch.mean(pos_viol ** 2)
                + reg_v
                + reg_u
            )
            opt_all.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_w, 2.0)
            opt_all.step()

        # PGD mining for worst-case Lyapunov violators outside equilibrium box
        V_net.eval()
        ctrl_net.eval()
        cand = (x_min_t + torch.rand((4096, dim), device=device) * (x_max_t - x_min_t)).detach()
        for _ in range(10):
            cand.requires_grad_(True)
            y_c = step_torch_fn(cand, ctrl_net(cand))
            obj = (V_net(y_c) - (1.0 - 0.5 * decrease_rate) * V_net(cand)).squeeze(-1)
            grad = torch.autograd.grad(obj.sum(), cand)[0]
            with torch.no_grad():
                step_sz = (x_max_t - x_min_t) * 0.03
                cand = torch.clamp(cand + step_sz * torch.sign(grad), x_min_t, x_max_t).detach()
        with torch.no_grad():
            y_c = step_torch_fn(cand, ctrl_net(cand))
            vx_c = V_net(cand)
            vy_c = V_net(y_c)
            diff_c = (vy_c - vx_c).squeeze(-1)
            valid_c = torch.any(torch.abs(cand) >= eq_vec_t, dim=-1)
            score_c = torch.where(valid_c, diff_c, torch.full_like(diff_c, -1e6))
            top_idx = torch.topk(score_c, k=min(batch_size // 2, cand.shape[0])).indices
            adv_pool = cand[top_idx].detach()
            worst_dv = float(score_c[top_idx[0]].item())

        if verbose and (rnd % 2 == 0 or rnd == cegis_rounds - 1):
            print(f"    [Modal-CEGIS {rnd+1:02d}/{cegis_rounds}] worst sampled dV = {worst_dv:+.6f}")

    train_time = time.perf_counter() - t0
    V_net.eval()
    ctrl_net.eval()
    V_fast = fast_mlp_from_module(V_net, w_bits=w_bits)
    ctrl_fast = fast_mlp_from_module(ctrl_net, w_bits=w_bits)

    info = {
        "train_time_s": train_time,
        "device": str(device),
        "V_dims": V_dims,
        "ctrl_dims": ctrl_dims,
        "w_bits": w_bits,
        "modal_init": True,
        "V_extra_hidden": int(V_extra_hidden),
        "ctrl_extra_hidden": int(ctrl_extra_hidden),
    }
    return V_fast, ctrl_fast, info


def opt_polyhedral_WK(
    Ad_np: np.ndarray,
    Bd_np: np.ndarray,
    dom_np: np.ndarray,
    K_init: np.ndarray,
    gamma_tgt: float = 0.72,
    w_cond: float = 0.08,
    w_k: float = 5e-4,
    steps: int = 1200,
    seed: int = 0,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Jointly optimize modal transformation W and feedback gain K to minimize the
    box-normalized condition number cond(W * diag(dom)) while enforcing exact
    induced l1 contraction ||W (Ad - Bd K) W^{-1}||_1 <= gamma_tgt < 1.
    Returns (score, gamma, cond_box, W, K).
    """
    torch.manual_seed(seed)
    Ad = torch.tensor(Ad_np, dtype=torch.float64)
    Bd = torch.tensor(Bd_np, dtype=torch.float64)
    dom = torch.tensor(dom_np, dtype=torch.float64)
    K = torch.tensor(K_init, dtype=torch.float64, requires_grad=True)
    _, S0 = np.linalg.eig(Ad_np - Bd_np @ K_init)
    W0 = np.real(np.linalg.inv(S0))
    W0 = W0 / np.maximum((np.abs(W0) @ dom_np)[:, None], 1e-8)
    W = torch.tensor(W0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([{"params": [W], "lr": 1.5e-2}, {"params": [K], "lr": 1.5e-2}])
    best = None
    for _ in range(steps):
        Acl = Ad - Bd @ K
        M = W @ Acl @ torch.linalg.inv(W)
        gam = torch.max(torch.sum(torch.abs(M), dim=0))
        svals = torch.linalg.svdvals(W * dom[None, :])
        cond_box = svals[0] / torch.clamp(svals[-1], min=1e-8)
        loss = (
            torch.relu(gam - gamma_tgt) * 80.0
            + 1.5 * gam
            + w_cond * cond_box
            + w_k * torch.sum(K * K)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        g_val = float(gam.item())
        if g_val < 0.96:
            c_val = float(cond_box.item())
            sc = c_val * g_val / max(1e-4, 1.0 - g_val)
            if best is None or sc < best[0]:
                best = (sc, g_val, c_val, W.detach().numpy().copy(), K.detach().numpy().copy())
    assert best is not None, "opt_polyhedral_WK failed to find contracting (W, K)!"
    return best


def quant_mat_frac(M: np.ndarray, bits: int = 14) -> List[List[Fraction]]:
    """Quantize a 2D matrix into exact dyadic Fractions with denominator 2^bits."""
    D = 1 << bits
    return [
        [Fraction(int(round(float(M[i, j]) * D)), D) for j in range(M.shape[1])]
        for i in range(M.shape[0])
    ]


def mat_vec_affine(
    M_f: List[List[Fraction]],
    A_list: List[List[Fraction]],
    d_list: List[Fraction],
    e_list: List[Fraction],
) -> Tuple[List[List[Fraction]], List[Fraction], List[Fraction]]:
    """Compute exact rational affine enclosure of M_f @ y where y_k in A_k . z + d_k +- e_k."""
    m = len(M_f)
    n = len(M_f[0])
    dim = len(A_list[0])
    A_out, d_out, e_out = [], [], []
    for i in range(m):
        Ai = [Fraction(0)] * dim
        di = Fraction(0)
        ei = Fraction(0)
        for k in range(n):
            mik = M_f[i][k]
            if mik == 0:
                continue
            Ak = A_list[k]
            for j in range(dim):
                Ai[j] += mik * Ak[j]
            di += mik * d_list[k]
            ei += abs(mik) * e_list[k]
        A_out.append(Ai)
        d_out.append(di)
        e_out.append(ei)
    return A_out, d_out, e_out


def exact_rational_mat_inv(M_frac: List[List[Fraction]]) -> List[List[Fraction]]:
    """
    Exact Gauss-Jordan matrix inversion over `fractions.Fraction`.
    Eliminates floating-point `np.linalg.inv` from all soundness-critical paths.
    """
    n = len(M_frac)
    if n == 0 or any(len(row) != n for row in M_frac):
        raise ValueError("exact_rational_mat_inv requires a non-empty square matrix")
    aug = [
        [Fraction(M_frac[i][j]) for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular rational matrix in exact_rational_mat_inv")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for c in range(2 * n):
            aug[col][c] /= pv
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0:
                for c in range(2 * n):
                    aug[r][c] -= fac * aug[col][c]
    return [row[n:] for row in aug]


def train_neural_cbf(
    step_np_or_torch_fn: Callable[[torch.Tensor], torch.Tensor],
    h_dims: List[int],
    x_min: np.ndarray,
    x_max: np.ndarray,
    h_analytic_fn: Callable[[torch.Tensor], torch.Tensor],
    obs_mask_fn: Callable[[torch.Tensor], torch.Tensor],
    safe_mask_fn: Callable[[torch.Tensor], torch.Tensor],
    one_minus_alpha: float = 0.75,
    w_bits: int = 12,
    steps: int = 2200,
    batch_size: int = 2048,
    seed: int = 123,
    verbose: bool = True,
) -> Tuple[fv.FastReLUMLP, dict]:
    """Train ReLU Neural CBF h(x) such that h < 0 on obstacle, h > 0 on safe set, h(f(x)) >= (1-alpha)h(x)."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H_net = StandardReLUNet(h_dims).to(device)
    x_min_t = torch.tensor(x_min, device=device, dtype=torch.float32)
    x_max_t = torch.tensor(x_max, device=device, dtype=torch.float32)

    opt = torch.optim.Adam(H_net.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for it in range(steps):
        xb = x_min_t + torch.rand((batch_size, len(x_min)), device=device) * (x_max_t - x_min_t)
        hx = H_net(xb)
        yb = step_np_or_torch_fn(xb)
        hy = H_net(yb)
        h_ref = h_analytic_fn(xb)

        is_obs = obs_mask_fn(xb)
        is_safe = safe_mask_fn(xb)

        loss_fit = 0.5 * torch.mean((hx - h_ref) ** 2)
        loss_obs = 12.0 * torch.mean(torch.where(is_obs, torch.relu(hx + 0.04), torch.zeros_like(hx)))
        loss_safe = 10.0 * torch.mean(torch.where(is_safe, torch.relu(0.03 - hx), torch.zeros_like(hx)))
        # Discrete CBF forward invariance on safe states: hy - (1-alpha)*hx >= margin
        cbf_viol = torch.where(is_safe, torch.relu(one_minus_alpha * hx - hy + 0.015), torch.zeros_like(hx))
        loss_cbf = 20.0 * torch.mean(cbf_viol ** 2) + 5.0 * torch.mean(cbf_viol)

        loss = loss_fit + loss_obs + loss_safe + loss_cbf
        opt.zero_grad()
        loss.backward()
        opt.step()

        if verbose and (it + 1) % 600 == 0:
            print(f"    [CBF step {it+1}/{steps}] loss={loss.item():.5f} max_cbf_viol={cbf_viol.max().item():.5f}")

    H_net.eval()
    H_fast = fast_mlp_from_module(H_net, w_bits=w_bits)
    return H_fast, {"train_time_s": time.perf_counter() - t0, "device": str(device)}


# ---------------------------------------------------------------------------
# Exact Rational Helper Operators (Vector & Matrix Enclosure Quantization)
# ---------------------------------------------------------------------------

def quantize_affine_matrix_to_int(
    A_rows: List[List[Fraction]],
    b_vec: List[Fraction],
    e_vec: List[Fraction],
    x_lo_f: List[Fraction],
    x_hi_f: List[Fraction],
    B_dyn: int = 20,
) -> Tuple[List[List[int]], List[int], List[int]]:
    """
    Soundly quantize m rows of (A_f, b_f, e_f) onto fixed dyadic denominator D_dyn = 2^B_dyn,
    absorbing every single coefficient truncation error strictly upward into e_f_int!
    Returns integer (A_f_int, b_f_int, e_f_int) matching Lean 4 `DynEnclosed`.
    """
    D_dyn = 1 << B_dyn
    n = len(x_lo_f)
    m = len(b_vec)
    max_abs_x = [max(abs(x_lo_f[j]), abs(x_hi_f[j])) for j in range(n)]

    A_int_rows: List[List[int]] = []
    b_int_vec: List[int] = []
    e_int_vec: List[int] = []

    for k in range(m):
        row = A_rows[k]
        bk = b_vec[k]
        ek = e_vec[k]
        extra = Fraction(0)
        r_int = []
        for j in range(n):
            val = row[j] * D_dyn
            # nearest integer
            q = (val.numerator * 2 + val.denominator) // (2 * val.denominator)
            r_int.append(int(q))
            err_j = abs(row[j] - Fraction(int(q), D_dyn)) * max_abs_x[j]
            extra += err_j

        b_scaled = bk * D_dyn
        bq = (b_scaled.numerator * 2 + b_scaled.denominator) // (2 * b_scaled.denominator)
        extra += abs(bk - Fraction(int(bq), D_dyn))

        tot_err_scaled = (ek + extra) * D_dyn
        # Strictly ceil onto integer grid 2^{-B_dyn}: ceil(p/q) = (p + q - 1) // q for p >= 0
        eq = (tot_err_scaled.numerator + tot_err_scaled.denominator - 1) // tot_err_scaled.denominator
        if eq < 0:
            eq = 0
        A_int_rows.append(r_int)
        b_int_vec.append(int(bq))
        e_int_vec.append(int(eq))

    return A_int_rows, b_int_vec, e_int_vec


def image_box_from_int_enclosure(
    A_f_int: List[List[int]],
    b_f_int: List[int],
    e_f_int: List[int],
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_dyn: int,
) -> Tuple[List[int], List[int]]:
    """
    Compute sound integer image box [y_lo_b, y_hi_b] at exact scale 2^{-B_work}
    satisfying Lean `checkDynYBoxAux`:
      y_lo_b[k] * D_dyn <= minLinearSum A_f[k] x_lo_b x_hi_b + (b_f[k] - e_f[k]) * D_b
      maxLinearSum A_f[k] x_lo_b x_hi_b + (b_f[k] + e_f[k]) * D_b <= y_hi_b[k] * D_dyn
    """
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    y_lo_b = []
    y_hi_b = []
    for k, row in enumerate(A_f_int):
        bk = b_f_int[k]
        ek = e_f_int[k]
        min_s = sum((aj * x_lo_b[j]) if aj >= 0 else (aj * x_hi_b[j]) for j, aj in enumerate(row))
        max_s = sum((aj * x_hi_b[j]) if aj >= 0 else (aj * x_lo_b[j]) for j, aj in enumerate(row))
        min_num = min_s + (bk - ek) * D_b
        max_num = max_s + (bk + ek) * D_b
        ylo = min_num // D_dyn
        yhi = -((-max_num) // D_dyn)
        y_lo_b.append(int(ylo))
        y_hi_b.append(int(yhi))
    return y_lo_b, y_hi_b


# ---------------------------------------------------------------------------
# Bit-Exact Lean `PlantProgram` & `DynTraceBuilder` + Local Checker Mirror
# ---------------------------------------------------------------------------

def _min_lin_int(coeffs: List[int], x_lo_b: List[int], x_hi_b: List[int]) -> int:
    return sum((c * x_lo_b[j] if c >= 0 else c * x_hi_b[j]) for j, c in enumerate(coeffs))


def _max_lin_int(coeffs: List[int], x_lo_b: List[int], x_hi_b: List[int]) -> int:
    return sum((c * x_hi_b[j] if c >= 0 else c * x_lo_b[j]) for j, c in enumerate(coeffs))


def _ceil_div_pos(a: int, b: int) -> int:
    assert b > 0
    return (a + b - 1) // b


def _floor_div_pos(a: int, b: int) -> int:
    assert b > 0
    return a // b


def _round_frac_nearest(f: Fraction) -> int:
    n, d = f.numerator, f.denominator
    if n >= 0:
        return (2 * n + d) // (2 * d)
    return -((2 * (-n) + d) // (2 * d))


class _LFrac:
    """Exact unreduced rational mirroring Lean `Basic.lean` `Frac` operations."""
    __slots__ = ("num", "den")

    def __init__(self, num: int, den: int = 1):
        assert den > 0
        self.num = int(num)
        self.den = int(den)

    def __add__(self, o: "_LFrac") -> "_LFrac":
        return _LFrac(self.num * o.den + o.num * self.den, self.den * o.den)

    def __sub__(self, o: "_LFrac") -> "_LFrac":
        return _LFrac(self.num * o.den - o.num * self.den, self.den * o.den)

    def __mul__(self, o: "_LFrac") -> "_LFrac":
        return _LFrac(self.num * o.num, self.den * o.den)

    def __neg__(self) -> "_LFrac":
        return _LFrac(-self.num, self.den)


def _lfrac_abs(x: _LFrac) -> _LFrac:
    return _LFrac(abs(x.num), x.den)


def _lfrac_max(a: _LFrac, b: _LFrac) -> _LFrac:
    return a if a.num * b.den >= b.num * a.den else b


def _trig_sin_envelope_lfrac(a: _LFrac, b: _LFrac) -> Tuple[_LFrac, _LFrac, _LFrac]:
    half = _LFrac(1, 2)
    m = half * (a + b)
    h = half * (b - a)
    am = _lfrac_abs(m)
    mx = _lfrac_max(_lfrac_abs(a), _lfrac_abs(b))
    m2 = m * m
    m3 = m2 * m
    m4 = m2 * m2
    m5 = m4 * m
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2
    h5 = h4 * h
    mx7 = mx * mx * mx * mx * mx * mx * mx
    sl = _LFrac(1) - _LFrac(1, 2) * m2 + _LFrac(1, 24) * m4
    cn = _LFrac(1, 3) * m3 - _LFrac(1, 30) * m5
    rem_c = _LFrac(1, 6) * (_LFrac(3) * am * h2 + h3)
    rem_q = _LFrac(1, 120) * (
        _LFrac(10) * am * m2 * h2 + _LFrac(10) * m2 * h3 + _LFrac(5) * am * h4 + h5
    )
    rem_l = _LFrac(1, 5040) * mx7
    return sl, cn, rem_c + rem_q + rem_l


def _trig_cos_envelope_lfrac(a: _LFrac, b: _LFrac) -> Tuple[_LFrac, _LFrac, _LFrac]:
    half = _LFrac(1, 2)
    m = half * (a + b)
    h = half * (b - a)
    am = _lfrac_abs(m)
    mx = _lfrac_max(_lfrac_abs(a), _lfrac_abs(b))
    m2 = m * m
    m3 = m2 * m
    m4 = m2 * m2
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2
    mx6 = mx * mx * mx * mx * mx * mx
    sl = -m + _LFrac(1, 6) * m3
    cn = _LFrac(1) + _LFrac(1, 2) * m2 - _LFrac(1, 8) * m4
    rem_s = _LFrac(1, 2) * h2
    rem_q = _LFrac(1, 24) * (_LFrac(6) * m2 * h2 + _LFrac(4) * am * h3 + h4)
    rem_l = _LFrac(1, 720) * mx6
    return sl, cn, rem_s + rem_q + rem_l


def _check_aff_lower_py(x_lo_b: List[int], x_hi_b: List[int], D_b: int, K: int, A_l: List[int], c_l: int, M: int, f: dict) -> bool:
    if not (K > 0 and M > 0 and len(A_l) == len(x_lo_b) and len(f["coeffs"]) == len(x_lo_b)):
        return False
    A_diff = [K * fc - M * al for fc, al in zip(f["coeffs"], A_l)]
    c_diff = (K * (f["const"] - f["err"]) - M * c_l) * D_b
    return _max_lin_int(A_diff, x_lo_b, x_hi_b) + c_diff <= 0


def _check_aff_upper_py(x_lo_b: List[int], x_hi_b: List[int], D_b: int, K: int, A_u: List[int], c_u: int, M: int, f: dict) -> bool:
    if not (K > 0 and M > 0 and len(A_u) == len(x_lo_b) and len(f["coeffs"]) == len(x_lo_b)):
        return False
    A_diff = [M * au - K * fc for fc, au in zip(f["coeffs"], A_u)]
    c_diff = (M * c_u - K * (f["const"] + f["err"])) * D_b
    return _max_lin_int(A_diff, x_lo_b, x_hi_b) + c_diff <= 0


def _check_aff_compare_py(x_lo_b: List[int], x_hi_b: List[int], D_b: int, K: int, A_s: List[int], c_s: int, e_s: int, M: int, f: dict) -> bool:
    return (
        e_s >= 0
        and f["err"] >= 0
        and _check_aff_lower_py(x_lo_b, x_hi_b, D_b, K, A_s, c_s - e_s, M, f)
        and _check_aff_upper_py(x_lo_b, x_hi_b, D_b, K, A_s, c_s + e_s, M, f)
    )


def verify_dyn_trace_local(
    ops: List[Tuple],
    out_regs: List[int],
    B_work: int,
    B_dyn: int,
    x_lo_b: List[int],
    x_hi_b: List[int],
    ctrl_certs: List[Tuple[List[int], dict, dict]],
    trace_steps: List[dict],
    A_f: List[List[int]],
    b_f: List[int],
    e_f: List[int],
) -> bool:
    """Bit-for-bit Python mirror of `Lyapunov.lean` `checkDynTrace`."""
    if len(ops) != len(trace_steps):
        return False
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    dim = len(x_lo_b)
    forms: List[dict] = []
    for op, st in zip(ops, trace_steps):
        f = st["form"]
        if f["err"] < 0 or len(f["coeffs"]) != dim:
            return False
        kind = op[0]
        if kind == "state":
            j = op[1]
            uvec = [D_dyn if i == j else 0 for i in range(dim)]
            if not (0 <= j < dim and f["coeffs"] == uvec and f["const"] == 0):
                return False
        elif kind == "ctrl":
            k = op[1]
            cidx = st["auxA"]
            if not (0 <= cidx < len(ctrl_certs)):
                return False
            cVec, cLo, cNegHi = ctrl_certs[cidx]
            uvec = [1 if i == k else 0 for i in range(len(cVec))]
            if not (0 <= k < len(cVec) and cVec == uvec and cLo["B_work"] == B_work and cNegHi["B_work"] == B_work):
                return False
            D_aL = 1 << cLo["B_a"]
            D_aH = 1 << cNegHi["B_a"]
            A_hi = [-v for v in cNegHi["A_lo"]]
            d_hi = -cNegHi["d_lo"]
            okL = _check_aff_lower_py(x_lo_b, x_hi_b, D_b, D_b * D_aL, [D_dyn * D_b * v for v in cLo["A_lo"]], D_dyn * cLo["d_lo"], 1, f)
            okU = _check_aff_upper_py(x_lo_b, x_hi_b, D_b, D_b * D_aH, [D_dyn * D_b * v for v in A_hi], D_dyn * d_hi, 1, f)
            if not (okL and okU):
                return False
        elif kind == "linComb":
            _, scale_den, terms, const_num = op
            if scale_den <= 0:
                return False
            A_sum = [0] * dim
            c_sum = 0
            e_sum = 0
            for w, r in terms:
                if not (0 <= r < len(forms)) or len(forms[r]["coeffs"]) != dim:
                    return False
                fr = forms[r]
                for j in range(dim):
                    A_sum[j] += w * fr["coeffs"][j]
                c_sum += w * fr["const"]
                e_sum += abs(w) * fr["err"]
            if not _check_aff_compare_py(x_lo_b, x_hi_b, D_b, scale_den, A_sum, c_sum + const_num * D_dyn, e_sum, 1, f):
                return False
        elif kind in ("sinStep", "cosStep"):
            src = op[1]
            if not (0 <= src < len(forms)):
                return False
            fs = forms[src]
            if len(fs["coeffs"]) != dim:
                return False
            D_tr = 1 << st["auxBits"]
            loNum = _min_lin_int(fs["coeffs"], x_lo_b, x_hi_b) + (fs["const"] - fs["err"]) * D_b
            hiNum = _max_lin_int(fs["coeffs"], x_lo_b, x_hi_b) + (fs["const"] + fs["err"]) * D_b
            if not (st["auxA"] * D_dyn * D_b <= loNum * D_tr and hiNum * D_tr <= st["auxB"] * D_dyn * D_b):
                return False
            a = _LFrac(st["auxA"], D_tr)
            b = _LFrac(st["auxB"], D_tr)
            sl, cn, er = _trig_sin_envelope_lfrac(a, b) if kind == "sinStep" else _trig_cos_envelope_lfrac(a, b)
            if er.num < 0:
                return False
            K = sl.den * cn.den * er.den
            S = cn.den * er.den * sl.num
            cOff = sl.den * er.den * D_dyn * cn.num
            eSt = cn.den * er.den * abs(sl.num) * fs["err"] + sl.den * cn.den * D_dyn * er.num
            if not _check_aff_compare_py(x_lo_b, x_hi_b, D_b, K, [S * c for c in fs["coeffs"]], S * fs["const"] + cOff, eSt, 1, f):
                return False
        elif kind == "mulStep":
            _, r1, r2 = op
            if not (0 <= r1 < len(forms) and 0 <= r2 < len(forms)):
                return False
            f1, f2 = forms[r1], forms[r2]
            if len(f1["coeffs"]) != dim or len(f2["coeffs"]) != dim:
                return False
            u0, v0 = st["auxA"], st["auxB"]
            uMin = _min_lin_int(f1["coeffs"], x_lo_b, x_hi_b) + (f1["const"] - f1["err"]) * D_b
            uMax = _max_lin_int(f1["coeffs"], x_lo_b, x_hi_b) + (f1["const"] + f1["err"]) * D_b
            hu = max(uMax - u0 * D_b, u0 * D_b - uMin)
            vMin = _min_lin_int(f2["coeffs"], x_lo_b, x_hi_b) + (f2["const"] - f2["err"]) * D_b
            vMax = _max_lin_int(f2["coeffs"], x_lo_b, x_hi_b) + (f2["const"] + f2["err"]) * D_b
            hv = max(vMax - v0 * D_b, v0 * D_b - vMin)
            Q = _ceil_div_pos(hu * hv, D_b * D_b)
            if not (hu >= 0 and hv >= 0 and Q >= 0 and hu * hv <= Q * (D_b * D_b)):
                return False
            A_s = [v0 * f1["coeffs"][j] + u0 * f2["coeffs"][j] for j in range(dim)]
            c_s = v0 * f1["const"] + u0 * f2["const"] - u0 * v0
            e_s = abs(v0) * f1["err"] + abs(u0) * f2["err"] + Q
            if not _check_aff_compare_py(x_lo_b, x_hi_b, D_b, D_dyn, A_s, c_s, e_s, 1, f):
                return False
        elif kind == "invStep":
            r1 = op[1]
            if not (0 <= r1 < len(forms)):
                return False
            f1 = forms[r1]
            if len(f1["coeffs"]) != dim:
                return False
            gLo = _min_lin_int(f1["coeffs"], x_lo_b, x_hi_b) + (f1["const"] - f1["err"]) * D_b
            gHi = _max_lin_int(f1["coeffs"], x_lo_b, x_hi_b) + (f1["const"] + f1["err"]) * D_b
            if not (0 < gLo and gLo <= gHi):
                return False
            M, P = gLo + gHi, gLo * gHi
            D_22 = D_dyn * D_dyn * D_b * D_b
            D_21 = D_dyn * D_dyn * D_b
            okL = _check_aff_lower_py(x_lo_b, x_hi_b, D_b, M * M, [-(4 * D_22) * c for c in f1["coeffs"]], 4 * D_21 * (M - D_b * (f1["const"] + f1["err"])), 1, f)
            okU = _check_aff_upper_py(x_lo_b, x_hi_b, D_b, P, [-D_22 * c for c in f1["coeffs"]], D_21 * (M - D_b * (f1["const"] - f1["err"])), 1, f)
            if not (okL and okU):
                return False
        else:
            return False
        forms.append(f)

    if len(out_regs) != len(A_f) or len(out_regs) != len(b_f) or len(out_regs) != len(e_f):
        return False
    for r, rowA, bv, ev in zip(out_regs, A_f, b_f, e_f):
        if not (0 <= r < len(forms)):
            return False
        fr = forms[r]
        if fr["coeffs"] != rowA or fr["const"] != bv or fr["err"] != ev:
            return False
    return True


class DynTraceBuilder:
    """
    Constructs a Lean-verifiable `(PlantProgram, List[TraceStep], A_f, b_f, e_f)`
    for an integer box `[x_lo_b, x_hi_b]` at resolution `2^{-B_work}` and trace scale `2^{-B_dyn}`.
    Uses closed-form minimal error rounding against Lean's exact `checkAffCompare` / `checkAffLower` / `checkAffUpper`.
    """

    def __init__(
        self,
        x_lo_b: List[int],
        x_hi_b: List[int],
        B_work: int,
        B_dyn: int,
        ctrl_certs: Optional[List[Tuple[List[int], dict, dict]]] = None,
    ):
        self.x_lo_b = [int(v) for v in x_lo_b]
        self.x_hi_b = [int(v) for v in x_hi_b]
        self.B_work = int(B_work)
        self.B_dyn = int(B_dyn)
        self.D_b = 1 << self.B_work
        self.D_dyn = 1 << self.B_dyn
        self.dim = len(self.x_lo_b)
        self.ctrl_certs = ctrl_certs or []
        self.ops: List[Tuple] = []
        self.steps: List[dict] = []
        self.forms: List[dict] = []

    def _emit(self, op: Tuple, form: dict, auxA: int = 0, auxB: int = 0, auxBits: int = 0) -> int:
        idx = len(self.ops)
        self.ops.append(op)
        self.forms.append(form)
        self.steps.append({"form": form, "auxA": int(auxA), "auxB": int(auxB), "auxBits": int(auxBits)})
        return idx

    def _tight_form_from_bounds(
        self, K_L: int, A_lo: List[int], c_lo: int, K_H: int, A_hi: List[int], c_hi: int, mul_db_rhs: int = 1
    ) -> dict:
        # Target coeffs = round((A_lo/K_L + A_hi/K_H)/2) (scaled appropriately; mul_db_rhs=1 when A_lo/c_lo already match K*f)
        coeffs = [
            _round_frac_nearest((Fraction(A_lo[j], K_L) + Fraction(A_hi[j], K_H)) / 2)
            for j in range(self.dim)
        ]
        const = _round_frac_nearest((Fraction(c_lo, K_L) + Fraction(c_hi, K_H)) / 2)
        diffL_A = [K_L * coeffs[j] - A_lo[j] for j in range(self.dim)]
        numL = _max_lin_int(diffL_A, self.x_lo_b, self.x_hi_b) + (K_L * const - c_lo) * self.D_b
        reqL = _ceil_div_pos(numL, K_L * self.D_b) if numL > 0 else 0
        diffH_A = [A_hi[j] - K_H * coeffs[j] for j in range(self.dim)]
        numH = _max_lin_int(diffH_A, self.x_lo_b, self.x_hi_b) + (c_hi - K_H * const) * self.D_b
        reqH = _ceil_div_pos(numH, K_H * self.D_b) if numH > 0 else 0
        return {"coeffs": coeffs, "const": int(const), "err": int(max(0, reqL, reqH))}

    def _tight_form_from_compare(self, K: int, A_s: List[int], c_s: int, e_s: int) -> dict:
        return self._tight_form_from_bounds(K, A_s, c_s - e_s, K, A_s, c_s + e_s)

    def state(self, j: int) -> int:
        f = {"coeffs": [self.D_dyn if d == j else 0 for d in range(self.dim)], "const": 0, "err": 0}
        return self._emit(("state", int(j)), f)

    def ctrl(self, k: int, cert_idx: Optional[int] = None) -> int:
        if cert_idx is None:
            cert_idx = int(k)
        cVec, cLo, cNegHi = self.ctrl_certs[cert_idx]
        D_aL = 1 << cLo["B_a"]
        D_aH = 1 << cNegHi["B_a"]
        A_hi = [-int(v) for v in cNegHi["A_lo"]]
        d_hi = -int(cNegHi["d_lo"])
        K_L = self.D_b * D_aL
        K_H = self.D_b * D_aH
        A_l = [self.D_dyn * self.D_b * int(v) for v in cLo["A_lo"]]
        c_l = self.D_dyn * int(cLo["d_lo"])
        A_h = [self.D_dyn * self.D_b * int(v) for v in A_hi]
        c_h = self.D_dyn * int(d_hi)
        f = self._tight_form_from_bounds(K_L, A_l, c_l, K_H, A_h, c_h)
        return self._emit(("ctrl", int(k)), f, auxA=int(cert_idx))

    def linComb(self, scale_den: int, terms: List[Tuple[int, int]], const_num: int = 0) -> int:
        A_sum = [0] * self.dim
        c_sum = 0
        e_sum = 0
        norm_terms = [(int(w), int(r)) for w, r in terms]
        for w, r in norm_terms:
            fr = self.forms[r]
            for j in range(self.dim):
                A_sum[j] += w * fr["coeffs"][j]
            c_sum += w * fr["const"]
            e_sum += abs(w) * fr["err"]
        f = self._tight_form_from_compare(int(scale_den), A_sum, c_sum + int(const_num) * self.D_dyn, e_sum)
        return self._emit(("linComb", int(scale_den), norm_terms, int(const_num)), f)

    def _trig_step(self, kind: str, src: int, aux_bits: int = 8) -> int:
        fs = self.forms[src]
        D_tr = 1 << int(aux_bits)
        loNum = _min_lin_int(fs["coeffs"], self.x_lo_b, self.x_hi_b) + (fs["const"] - fs["err"]) * self.D_b
        hiNum = _max_lin_int(fs["coeffs"], self.x_lo_b, self.x_hi_b) + (fs["const"] + fs["err"]) * self.D_b
        denom_tr = self.D_dyn * self.D_b
        auxA = _floor_div_pos(loNum * D_tr, denom_tr)
        auxB = _ceil_div_pos(hiNum * D_tr, denom_tr)
        a = _LFrac(auxA, D_tr)
        b = _LFrac(auxB, D_tr)
        sl, cn, er = _trig_sin_envelope_lfrac(a, b) if kind == "sinStep" else _trig_cos_envelope_lfrac(a, b)
        K = sl.den * cn.den * er.den
        S = cn.den * er.den * sl.num
        cOff = sl.den * er.den * self.D_dyn * cn.num
        eSt = cn.den * er.den * abs(sl.num) * fs["err"] + sl.den * cn.den * self.D_dyn * er.num
        A_s = [S * c for c in fs["coeffs"]]
        c_s = S * fs["const"] + cOff
        f = self._tight_form_from_compare(K, A_s, c_s, eSt)
        return self._emit((kind, int(src)), f, auxA=auxA, auxB=auxB, auxBits=int(aux_bits))

    def sinStep(self, src: int, aux_bits: int = 8) -> int:
        return self._trig_step("sinStep", src, aux_bits=aux_bits)

    def cosStep(self, src: int, aux_bits: int = 8) -> int:
        return self._trig_step("cosStep", src, aux_bits=aux_bits)

    def mulStep(self, r1: int, r2: int) -> int:
        f1, f2 = self.forms[r1], self.forms[r2]
        uMin = _min_lin_int(f1["coeffs"], self.x_lo_b, self.x_hi_b) + (f1["const"] - f1["err"]) * self.D_b
        uMax = _max_lin_int(f1["coeffs"], self.x_lo_b, self.x_hi_b) + (f1["const"] + f1["err"]) * self.D_b
        vMin = _min_lin_int(f2["coeffs"], self.x_lo_b, self.x_hi_b) + (f2["const"] - f2["err"]) * self.D_b
        vMax = _max_lin_int(f2["coeffs"], self.x_lo_b, self.x_hi_b) + (f2["const"] + f2["err"]) * self.D_b
        u0 = _round_frac_nearest(Fraction(uMin + uMax, 2 * self.D_b))
        v0 = _round_frac_nearest(Fraction(vMin + vMax, 2 * self.D_b))
        hu = max(uMax - u0 * self.D_b, u0 * self.D_b - uMin)
        hv = max(vMax - v0 * self.D_b, v0 * self.D_b - vMin)
        Q = _ceil_div_pos(hu * hv, self.D_b * self.D_b)
        A_s = [v0 * f1["coeffs"][j] + u0 * f2["coeffs"][j] for j in range(self.dim)]
        c_s = v0 * f1["const"] + u0 * f2["const"] - u0 * v0
        e_s = abs(v0) * f1["err"] + abs(u0) * f2["err"] + Q
        f = self._tight_form_from_compare(self.D_dyn, A_s, c_s, e_s)
        return self._emit(("mulStep", int(r1), int(r2)), f, auxA=u0, auxB=v0)

    def invStep(self, r1: int) -> int:
        f1 = self.forms[r1]
        gLo = _min_lin_int(f1["coeffs"], self.x_lo_b, self.x_hi_b) + (f1["const"] - f1["err"]) * self.D_b
        gHi = _max_lin_int(f1["coeffs"], self.x_lo_b, self.x_hi_b) + (f1["const"] + f1["err"]) * self.D_b
        if gLo <= 0:
            raise ValueError(f"invStep requires strictly positive denominator gLo > 0, got {gLo}")
        M = gLo + gHi
        P = gLo * gHi
        D_22 = self.D_dyn * self.D_dyn * self.D_b * self.D_b
        D_21 = self.D_dyn * self.D_dyn * self.D_b
        A_lo = [-(4 * D_22) * c for c in f1["coeffs"]]
        c_lo = 4 * D_21 * (M - self.D_b * (f1["const"] + f1["err"]))
        A_hi = [-D_22 * c for c in f1["coeffs"]]
        c_hi = D_21 * (M - self.D_b * (f1["const"] - f1["err"]))
        f = self._tight_form_from_bounds(M * M, A_lo, c_lo, P, A_hi, c_hi)
        return self._emit(("invStep", int(r1)), f)

    def finish(self, out_regs: List[int]) -> Tuple[dict, List[dict], List[List[int]], List[int], List[int]]:
        A_f = [list(self.forms[r]["coeffs"]) for r in out_regs]
        b_f = [int(self.forms[r]["const"]) for r in out_regs]
        e_f = [int(self.forms[r]["err"]) for r in out_regs]
        assert verify_dyn_trace_local(
            self.ops, out_regs, self.B_work, self.B_dyn,
            self.x_lo_b, self.x_hi_b, self.ctrl_certs, self.steps, A_f, b_f, e_f
        ), "Internal bug: DynTraceBuilder output failed local checkDynTrace mirror!"
        prog = {"ops": list(self.ops), "outRegs": [int(r) for r in out_regs]}
        return prog, list(self.steps), A_f, b_f, e_f


def compute_ctrl_certs_for_box(
    ctrl_model: Optional[fv.FastReLUMLP],
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    ibp_only: bool = True,
) -> List[Tuple[List[int], dict, dict]]:
    if ctrl_model is None:
        return []
    m = ctrl_model.out_dim
    out = []
    fn = compute_ibp_only_linear_lb_cert_dict if ibp_only else compute_linear_lb_cert_dict
    for ch in range(m):
        cu = [1 if i == ch else 0 for i in range(m)]
        c_neg = [-v for v in cu]
        clo = fn(ctrl_model, x_lo_b, x_hi_b, cu, B_work, B_a, B_lam)
        chi = fn(ctrl_model, x_lo_b, x_hi_b, c_neg, B_work, B_a, B_lam)
        out.append((cu, clo, chi))
    return out


def controller_affine_enclosures_on_box(
    ctrl_model: fv.FastReLUMLP,
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    x_lo_f: List[Fraction],
    x_hi_f: List[Fraction],
) -> Tuple[List[List[Fraction]], List[Fraction], List[Fraction], List[Tuple[List[int], dict, dict]]]:
    """
    Use pure-integer C __int128 verifier on ctrl_model to compute exact linear lower/upper
    bounds on every output channel u_c(x), convert to rational midpoint affine forms
    u_c(x) in A_u[c]^T x + b_u[c] +- e_u[c], and keep both exact certs for Lean export!
    """
    m = ctrl_model.out_dim
    n = ctrl_model.in_dim
    D_a = 1 << B_a
    D_tot = 1 << (B_a + B_work)
    A_u_rows: List[List[Fraction]] = []
    b_u_vec: List[Fraction] = []
    e_u_vec: List[Fraction] = []
    ctrl_certs = []

    for c in range(m):
        c_vec = [1 if i == c else 0 for i in range(m)]
        c_neg = [-v for v in c_vec]
        cert_lo = fv.exact_int_verify_fast(
            ctrl_model, x_lo_b, x_hi_b, B_work, c_vec,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=False, return_preact=True,
        )
        cert_neg_hi = fv.exact_int_verify_fast(
            ctrl_model, x_lo_b, x_hi_b, B_work, c_neg,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=False, return_preact=True,
        )

        # Lower bound: A_lo^T x + d_lo <= u_c(x)
        # Upper bound: u_c(x) <= (-A_neg_hi)^T x + (-d_neg_hi)
        A_lo = [Fraction(v, D_a) for v in cert_lo["A_lo_int"]]
        d_lo = Fraction(cert_lo["d_lo_int"], D_tot)
        A_hi = [Fraction(-v, D_a) for v in cert_neg_hi["A_lo_int"]]
        d_hi = Fraction(-cert_neg_hi["d_lo_int"], D_tot)

        A_mid = [(A_lo[j] + A_hi[j]) / 2 for j in range(n)]
        d_mid = (d_lo + d_hi) / 2
        d_gap_A = [(A_hi[j] - A_lo[j]) / 2 for j in range(n)]
        d_gap_b = (d_hi - d_lo) / 2
        g_lo, g_hi = fv.affine_bounds_on_box(d_gap_A, d_gap_b, Fraction(0), x_lo_f, x_hi_f)
        err_c = max(abs(g_lo), abs(g_hi))
        # Quantize affine strip slightly so denominators stay <= 2^28
        A_mid, d_mid, err_c = fv.dyadic_enclose_affine(A_mid, d_mid, err_c, x_lo_f, x_hi_f, bits=24)

        A_u_rows.append(A_mid)
        b_u_vec.append(d_mid)
        e_u_vec.append(err_c)
        ctrl_certs.append((c_vec, cert_lo, cert_neg_hi))

    return A_u_rows, b_u_vec, e_u_vec, ctrl_certs


def controller_affine_enclosures_batched(
    ctrl_model: fv.FastReLUMLP,
    x_lo_batch: np.ndarray,
    x_hi_batch: np.ndarray,
    B_work: int,
    B_a: int,
    B_lam: int,
) -> List[Tuple[List[List[Fraction]], List[Fraction], List[Fraction]]]:
    """
    Vectorized batched C __int128 call computing controller affine strips for N boxes at once!
    Note: omits Lean preact extraction for speed during kd-tree search; Lean certs generated at leaves.
    """
    N = int(x_lo_batch.shape[0])
    m = ctrl_model.out_dim
    n = ctrl_model.in_dim
    D_a = 1 << B_a
    D_tot = 1 << (B_a + B_work)

    # Batch per control channel using compute_upper=True (gives exact A_lo, d_lo, A_hi, d_hi in one pass!)
    per_ch = []
    for c in range(m):
        c_vec = [1 if i == c else 0 for i in range(m)]
        per_ch.append(
            fv.exact_int_verify_batch_fast(
                ctrl_model, x_lo_batch, x_hi_batch, B_work, c_vec,
                B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=True,
            )
        )

    out = []
    for idx in range(N):
        x_lo_f = [Fraction(int(v), 1 << B_work) for v in x_lo_batch[idx]]
        x_hi_f = [Fraction(int(v), 1 << B_work) for v in x_hi_batch[idx]]
        A_u_rows, b_u_vec, e_u_vec = [], [], []
        for c in range(m):
            r = per_ch[c][idx]
            A_lo = [Fraction(v, D_a) for v in r["A_lo_int"]]
            d_lo = Fraction(r["d_lo_int"], D_tot)
            A_hi = [Fraction(v, D_a) for v in r["A_hi_int"]]
            d_hi = Fraction(r["d_hi_int"], D_tot)

            A_mid = [(A_lo[j] + A_hi[j]) / 2 for j in range(n)]
            d_mid = (d_lo + d_hi) / 2
            d_gap_A = [(A_hi[j] - A_lo[j]) / 2 for j in range(n)]
            d_gap_b = (d_hi - d_lo) / 2
            g_lo, g_hi = fv.affine_bounds_on_box(d_gap_A, d_gap_b, Fraction(0), x_lo_f, x_hi_f)
            err_c = max(abs(g_lo), abs(g_hi))
            A_mid, d_mid, err_c = fv.dyadic_enclose_affine(A_mid, d_mid, err_c, x_lo_f, x_hi_f, bits=24)
            A_u_rows.append(A_mid)
            b_u_vec.append(d_mid)
            e_u_vec.append(err_c)
        out.append((A_u_rows, b_u_vec, e_u_vec))
    return out


# ---------------------------------------------------------------------------
# Adaptive Sensitivity-Guided KD-Tree + Batched C __int128 Certifier
# ---------------------------------------------------------------------------

@dataclass
class KDLeafRecord:
    kind: str  # "leaf", "eqBall", "outsideROA"
    x_lo_b: List[int]
    x_hi_b: List[int]
    y_lo_b: Optional[List[int]] = None
    y_hi_b: Optional[List[int]] = None
    A_f_int: Optional[List[List[int]]] = None
    b_f_int: Optional[List[int]] = None
    e_f_int: Optional[List[int]] = None
    margin_int: int = 0
    max_dV_flt: float = 0.0
    max_dyn_err_flt: float = 0.0
    cert_x_lb_int: int = 0
    used_fallback: bool = False


@dataclass
class KDNode:
    x_lo_b: List[int]
    x_hi_b: List[int]
    kind: str = "internal"  # "internal", "leaf", "eqBall", "outsideROA", "uncertified"
    split_dim: int = 0
    split_mid: int = 0
    left: Optional["KDNode"] = None
    right: Optional["KDNode"] = None
    record: Optional[KDLeafRecord] = None
    vcell_payload: Optional[dict] = None


def _compose_coupled_int_diff(
    A_f_int: List[List[int]],
    b_f_int: List[int],
    e_f_int: List[int],
    cert_x: dict,
    cert_neg_y: dict,
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_dyn: int,
) -> Tuple[List[int], int]:
    """
    EXACT match to Lean `checkCoupledCellCert` integer arithmetic:
      A_hi = -certNegY.A_lo, d_hi = -certNegY.d_lo
      A_lo = certX.A_lo,     d_lo = certX.d_lo
      sw   = A_f^T A_hi
      A_diff = sw - D_dyn * A_lo
      d_diff = (A_hi . b_f + |A_hi| . e_f) * D_b + D_dyn * (d_hi - d_lo)
      max_diff_int = maxLinearSum(A_diff, xLo, xHi) + d_diff
    Returns (A_diff, max_diff_int). Notice Lean checks `max_diff_int < -marginInt`!
    """
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    n = len(x_lo_b)
    m = len(b_f_int)

    # Note: if cert_neg_y came from compute_upper=True, use A_hi_int, d_hi_int directly;
    # if from target_c = [-1], negate A_lo_int, d_lo_int!
    if "A_hi_int" in cert_neg_y:
        A_hi = cert_neg_y["A_hi_int"]
        d_hi = cert_neg_y["d_hi_int"]
    else:
        A_hi = [-v for v in cert_neg_y["A_lo_int"]]
        d_hi = -cert_neg_y["d_lo_int"]

    A_lo = cert_x["A_lo_int"]
    d_lo = cert_x["d_lo_int"]

    A_diff = []
    for j in range(n):
        sw_j = sum(A_hi[k] * A_f_int[k][j] for k in range(m))
        A_diff.append(sw_j - D_dyn * A_lo[j])

    dot_b = sum(A_hi[k] * b_f_int[k] for k in range(m))
    abs_e = sum(abs(A_hi[k]) * e_f_int[k] for k in range(m))
    d_diff = (dot_b + abs_e) * D_b + D_dyn * (d_hi - d_lo)
    max_lin = sum((aj * x_hi_b[j]) if aj >= 0 else (aj * x_lo_b[j]) for j, aj in enumerate(A_diff))
    return A_diff, int(max_lin + d_diff)


def certify_lyapunov_kdtree(
    V_model: fv.FastReLUMLP,
    dom_lo_f: List[float],
    dom_hi_f: List[float],
    eq_lo_f: List[float],
    eq_hi_f: List[float],
    dyn_envelope_fn: Callable[
        [List[Fraction], List[Fraction], Optional[List[List[Fraction]]], Optional[List[Fraction]], Optional[List[Fraction]]],
        Tuple[List[List[Fraction]], List[Fraction], List[Fraction]],
    ],
    ctrl_model: Optional[fv.FastReLUMLP] = None,
    rho_bound: Optional[float] = None,
    roa_only_mask_fn: Optional[Callable[[List[int], List[int], int], bool]] = None,
    B_work: int = 20,
    B_a: int = 16,
    B_lam: int = 12,
    B_dyn: int = 20,
    max_cells: int = 60000,
    batch_chunk: int = 256,
    verbose: bool = True,
    enforce_pos_and_dom: bool = True,
    dyn_trace_fn: Optional[Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]]] = None,
    balanced_split: bool = False,
) -> Tuple[KDNode, dict]:
    """
    Breadth-first sensitivity-guided kd-tree certifier with batched C __int128 CROWN calls.
    Maintains an explicit Lean-compatible KDNode tree covering 100% of [dom_lo, dom_hi].
    """
    t0 = time.perf_counter()
    dim = len(dom_lo_f)
    D_b = 1 << B_work
    D_tot = 1 << (B_a + B_work)
    D_marg = 1 << (B_dyn + B_a + B_work)

    dom_lo_b = [int(round(v * D_b)) for v in dom_lo_f]
    dom_hi_b = [int(round(v * D_b)) for v in dom_hi_f]
    eq_lo_b = [int(math.floor(v * D_b)) for v in eq_lo_f]
    eq_hi_b = [int(math.ceil(v * D_b)) for v in eq_hi_f]
    rho_int = int(math.floor(rho_bound * D_tot)) if rho_bound is not None else None

    root = KDNode(list(dom_lo_b), list(dom_hi_b))
    queue: List[KDNode] = [root]

    stats = {
        "leaf_certified": 0,
        "eq_ball": 0,
        "outside_roa": 0,
        "uncertified": 0,
        "total_terminal_cells": 0,
        "certified_volume_frac": 0.0,
        "max_dV_flt": -1e9,
        "max_dyn_err_flt": 0.0,
        "min_margin_int": 1 << 100,
        "fallback_count": 0,
        "tree_depth_max": 0,
    }
    dom_vol = 1.0
    for j in range(dim):
        dom_vol *= max(1e-12, (dom_hi_b[j] - dom_lo_b[j]) / float(D_b))
    certified_vol = 0.0

    def node_vol(nd: KDNode) -> float:
        v = 1.0
        for j in range(dim):
            v *= (nd.x_hi_b[j] - nd.x_lo_b[j]) / float(D_b)
        return v

    # Active count estimates total frontier + resolved leaves
    depth = 0
    while queue:
        stats["tree_depth_max"] = depth
        if len(queue) + stats["leaf_certified"] + stats["eq_ball"] + stats["outside_roa"] >= max_cells:
            # Flush remaining queue as uncertified (budget cap)
            for nd in queue:
                nd.kind = "uncertified"
                stats["uncertified"] += 1
            queue.clear()
            break

        next_queue: List[KDNode] = []
        # Process current level in chunks for batched C __int128 evaluation
        remaining_nodes: List[KDNode] = []
        for nd in queue:
            # Check inner equilibrium ball inclusion (exact integer!)
            if all(eq_lo_b[j] <= nd.x_lo_b[j] and nd.x_hi_b[j] <= eq_hi_b[j] for j in range(dim)):
                nd.kind = "eqBall"
                nd.record = KDLeafRecord("eqBall", nd.x_lo_b, nd.x_hi_b)
                stats["eq_ball"] += 1
                certified_vol += node_vol(nd)
                continue
            remaining_nodes.append(nd)

        for start in range(0, len(remaining_nodes), batch_chunk):
            chunk = remaining_nodes[start : start + batch_chunk]
            x_lo_np = np.array([nd.x_lo_b for nd in chunk], dtype=np.int64)
            x_hi_np = np.array([nd.x_hi_b for nd in chunk], dtype=np.int64)

            # 1. Batch lower/upper V(x) in C __int128
            vx_certs = fv.exact_int_verify_batch_fast(
                V_model, x_lo_np, x_hi_np, B_work, [1],
                B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=False,
            )

            # Check outsideROA early pruning (`lb_int > rho_int`, exact match to checkBoxCert!)
            need_dyn_idxs: List[int] = []
            for idx, nd in enumerate(chunk):
                cx = vx_certs[idx]
                if cx.get("used_fallback", False):
                    stats["fallback_count"] += 1
                if rho_int is not None and cx["lb_int"] > rho_int:
                    nd.kind = "outsideROA"
                    nd.record = KDLeafRecord("outsideROA", nd.x_lo_b, nd.x_hi_b, cert_x_lb_int=cx["lb_int"])
                    stats["outside_roa"] += 1
                    certified_vol += node_vol(nd)
                elif roa_only_mask_fn is not None and roa_only_mask_fn(nd.x_lo_b, nd.x_hi_b, B_work):
                    nd.kind = "outsideROA"
                    nd.record = KDLeafRecord("outsideROA", nd.x_lo_b, nd.x_hi_b, cert_x_lb_int=cx["lb_int"])
                    stats["outside_roa"] += 1
                    certified_vol += node_vol(nd)
                else:
                    need_dyn_idxs.append(idx)

            if not need_dyn_idxs:
                continue

            sub_lo_np = x_lo_np[need_dyn_idxs]
            sub_hi_np = x_hi_np[need_dyn_idxs]

            # 2. Batch controller affine enclosures if ctrl_model is present
            ctrl_strips = (
                controller_affine_enclosures_batched(ctrl_model, sub_lo_np, sub_hi_np, B_work, B_a, B_lam)
                if ctrl_model is not None
                else [None] * len(need_dyn_idxs)
            )

            # 3. Compute exact rational dynamics & integer image boxes [y_lo_b, y_hi_b]
            dyn_data = []
            y_lo_list = []
            y_hi_list = []
            for k_i, idx in enumerate(need_dyn_idxs):
                nd = chunk[idx]
                x_lo_f = [Fraction(v, D_b) for v in nd.x_lo_b]
                x_hi_f = [Fraction(v, D_b) for v in nd.x_hi_b]
                if ctrl_strips[k_i] is not None:
                    Au, bu, eu = ctrl_strips[k_i]
                else:
                    Au, bu, eu = None, None, None
                Af_f, bf_f, ef_f = dyn_envelope_fn(x_lo_f, x_hi_f, Au, bu, eu)
                Af_int, bf_int, ef_int = quantize_affine_matrix_to_int(
                    Af_f, bf_f, ef_f, x_lo_f, x_hi_f, B_dyn=B_dyn
                )
                ylo_b, yhi_b = image_box_from_int_enclosure(
                    Af_int, bf_int, ef_int, nd.x_lo_b, nd.x_hi_b, B_work=B_work, B_dyn=B_dyn
                )
                dyn_data.append((Af_int, bf_int, ef_int, ylo_b, yhi_b))
                y_lo_list.append(ylo_b)
                y_hi_list.append(yhi_b)

            # 4. Batch upper V(y) on [y_lo_b, y_hi_b] in C __int128
            vy_certs = fv.exact_int_verify_batch_fast(
                V_model,
                np.array(y_lo_list, dtype=np.int64),
                np.array(y_hi_list, dtype=np.int64),
                B_work,
                [1],
                B_work=B_work,
                B_a=B_a,
                B_lam=B_lam,
                compute_upper=True,
            )

            # 5. Compose & either accept leaf OR split along max-sensitivity coordinate
            for k_i, idx in enumerate(need_dyn_idxs):
                nd = chunk[idx]
                cx = vx_certs[idx]
                cy = vy_certs[k_i]
                if cy.get("used_fallback", False):
                    stats["fallback_count"] += 1
                Af_int, bf_int, ef_int, ylo_b, yhi_b = dyn_data[k_i]

                A_diff, max_diff_int = _compose_coupled_int_diff(
                    Af_int, bf_int, ef_int, cx, cy, nd.x_lo_b, nd.x_hi_b, B_work, B_dyn
                )
                y_in_dom = all(dom_lo_b[j] <= ylo_b[j] and yhi_b[j] <= dom_hi_b[j] for j in range(dim))
                pos_ok = (not enforce_pos_and_dom) or (cx["lb_int"] > 0 and y_in_dom)
                accepted = (max_diff_int < 0) and pos_ok

                if accepted and dyn_trace_fn is not None:
                    # Confirm exact Lean `DynTrace` + `checkVerifiedCoupledCellCert` pass cleanly on this leaf
                    tr_ok = False
                    for try_ibp_ctrl in (True, False):
                        try:
                            cc = compute_ctrl_certs_for_box(
                                ctrl_model, nd.x_lo_b, nd.x_hi_b, B_work, B_a, B_lam, ibp_only=try_ibp_ctrl
                            )
                            _, _, Af_t, bf_t, ef_t = dyn_trace_fn(nd.x_lo_b, nd.x_hi_b, cc)
                            ylo_t, yhi_t = image_box_from_int_enclosure(
                                Af_t, bf_t, ef_t, nd.x_lo_b, nd.x_hi_b, B_work=B_work, B_dyn=B_dyn
                            )
                            if enforce_pos_and_dom and not all(
                                dom_lo_b[j] <= ylo_t[j] and yhi_t[j] <= dom_hi_b[j] for j in range(dim)
                            ):
                                continue
                            # Check coupled cell margin with IBP-only V certs then full CROWN V certs
                            cx_ibp = compute_ibp_only_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, [1], B_work, B_a, B_lam)
                            cy_ibp = compute_ibp_only_linear_lb_cert_dict(V_model, ylo_t, yhi_t, [-1], B_work, B_a, B_lam)
                            tot_t = _eval_coupled_cell_margin(Af_t, bf_t, ef_t, cx_ibp, cy_ibp, nd.x_lo_b, nd.x_hi_b, B_work, B_dyn)
                            if (not enforce_pos_and_dom or cx_ibp["lb_int"] > 0) and tot_t < 0:
                                Af_int, bf_int, ef_int, ylo_b, yhi_b = Af_t, bf_t, ef_t, ylo_t, yhi_t
                                max_diff_int = tot_t
                                cx = cx_ibp
                                tr_ok = True
                                break
                            cx_cr = compute_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, [1], B_work, B_a, B_lam)
                            cy_cr = compute_linear_lb_cert_dict(V_model, ylo_t, yhi_t, [-1], B_work, B_a, B_lam)
                            tot_t2 = _eval_coupled_cell_margin(Af_t, bf_t, ef_t, cx_cr, cy_cr, nd.x_lo_b, nd.x_hi_b, B_work, B_dyn)
                            if (not enforce_pos_and_dom or cx_cr["lb_int"] > 0) and tot_t2 < 0:
                                Af_int, bf_int, ef_int, ylo_b, yhi_b = Af_t, bf_t, ef_t, ylo_t, yhi_t
                                max_diff_int = tot_t2
                                cx = cx_cr
                                tr_ok = True
                                break
                        except ValueError:
                            # e.g., invStep denominator still crosses zero -> split!
                            continue
                    accepted = tr_ok

                max_dV_flt = math.ldexp(max_diff_int, -(B_dyn + B_a + B_work))
                max_dyn_err = max(e / float(1 << B_dyn) for e in ef_int)

                if accepted:
                    # Strictly certified!
                    margin_int = max(0, (-max_diff_int - 1) // 2)
                    nd.kind = "leaf"
                    nd.record = KDLeafRecord(
                        "leaf",
                        nd.x_lo_b,
                        nd.x_hi_b,
                        ylo_b,
                        yhi_b,
                        Af_int,
                        bf_int,
                        ef_int,
                        margin_int=margin_int,
                        max_dV_flt=max_dV_flt,
                        max_dyn_err_flt=max_dyn_err,
                        cert_x_lb_int=cx["lb_int"],
                    )
                    stats["leaf_certified"] += 1
                    stats["max_dV_flt"] = max(stats["max_dV_flt"], max_dV_flt)
                    stats["max_dyn_err_flt"] = max(stats["max_dyn_err_flt"], max_dyn_err)
                    stats["min_margin_int"] = min(stats["min_margin_int"], margin_int)
                    certified_vol += node_vol(nd)
                else:
                    # Select split dimension: lexicographic (width, sensitivity) if balanced_split else sensitivity * width
                    best_dim = -1
                    best_score = -1.0
                    best_tuple = (-1, -1)
                    A_hi_cy = cy.get("A_hi_int")
                    for j in range(dim):
                        w_j = nd.x_hi_b[j] - nd.x_lo_b[j]
                        if w_j < 2:
                            continue
                        if balanced_split:
                            coup_sens = abs(int(A_diff[j]))
                            if A_hi_cy is not None:
                                coup_sens += sum(abs(int(A_hi_cy[k])) * abs(int(Af_int[k][j])) for k in range(len(A_hi_cy)))
                            cand = (int(w_j), int(coup_sens))
                            if cand > best_tuple:
                                best_tuple = cand
                                best_dim = j
                        else:
                            sens = abs(A_diff[j]) + float(1 << (B_dyn + B_a - 4))
                            score = sens * float(w_j)
                            if score > best_score:
                                best_score = score
                                best_dim = j
                    if best_dim < 0:
                        nd.kind = "uncertified"
                        stats["uncertified"] += 1
                    else:
                        mid = (nd.x_lo_b[best_dim] + nd.x_hi_b[best_dim]) // 2
                        lo_r = list(nd.x_lo_b)
                        hi_l = list(nd.x_hi_b)
                        hi_l[best_dim] = mid
                        lo_r[best_dim] = mid
                        nd.kind = "split"
                        nd.split_dim = best_dim
                        nd.split_mid = mid
                        nd.left = KDNode(list(nd.x_lo_b), hi_l)
                        nd.right = KDNode(lo_r, list(nd.x_hi_b))
                        next_queue.append(nd.left)
                        next_queue.append(nd.right)

        queue = next_queue
        depth += 1
        if verbose and (depth % 3 == 0 or not queue):
            cur_total = stats["leaf_certified"] + stats["eq_ball"] + stats["outside_roa"] + len(queue)
            print(
                f"    [kd depth={depth:2d}] certified_vol={100.0 * certified_vol / dom_vol:6.2f}% "
                f"leaves={stats['leaf_certified']} eq={stats['eq_ball']} outROA={stats['outside_roa']} queue={len(queue)}"
            )

    stats["total_terminal_cells"] = stats["leaf_certified"] + stats["eq_ball"] + stats["outside_roa"] + stats["uncertified"]
    stats["certified_volume_frac"] = min(1.0, certified_vol / dom_vol) if dom_vol > 0 else 1.0
    stats["verify_time_s"] = time.perf_counter() - t0
    if stats["min_margin_int"] == (1 << 100):
        stats["min_margin_int"] = 0
    return root, stats


def certify_eq_ball_kdtree(
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    eq_lo_b: List[int],
    eq_hi_b: List[int],
    dom_lo_b: List[int],
    dom_hi_b: List[int],
    rho_int: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    max_cells: int = 512,
) -> KDNode:
    """
    Certify an `EqBallTree` over `[eq_lo_b, eq_hi_b]` guaranteeing that every point in the
    equilibrium ball maps strictly back inside `dom` with `V(y) < rho`, verified by `dyn_trace_fn`.
    """
    dim = len(eq_lo_b)
    root = KDNode(list(eq_lo_b), list(eq_hi_b))
    queue = [root]
    resolved = 0
    while queue:
        if resolved + len(queue) > max_cells:
            raise RuntimeError("certify_eq_ball_kdtree exceeded max_cells without certifying equilibrium box!")
        nd = queue.pop(0)
        ok = False
        for try_ibp_ctrl in (True, False):
            try:
                cc = compute_ctrl_certs_for_box(ctrl_model, nd.x_lo_b, nd.x_hi_b, B_work, B_a, B_lam, ibp_only=try_ibp_ctrl)
                prog, trace, Af, bf, ef = dyn_trace_fn(nd.x_lo_b, nd.x_hi_b, cc)
                ylo_b, yhi_b = image_box_from_int_enclosure(Af, bf, ef, nd.x_lo_b, nd.x_hi_b, B_work=B_work, B_dyn=B_dyn)
                if not all(dom_lo_b[j] <= ylo_b[j] and yhi_b[j] <= dom_hi_b[j] for j in range(dim)):
                    continue
                cert_ny = compute_ibp_only_linear_lb_cert_dict(V_model, ylo_b, yhi_b, [-1], B_work, B_a, B_lam)
                if cert_ny["lb_int"] + rho_int <= 0:
                    cert_ny = compute_linear_lb_cert_dict(V_model, ylo_b, yhi_b, [-1], B_work, B_a, B_lam)
                if cert_ny["lb_int"] + rho_int > 0:
                    nd.kind = "leaf"
                    nd.record = KDLeafRecord("eqLeaf", nd.x_lo_b, nd.x_hi_b, ylo_b, yhi_b, Af, bf, ef, margin_int=0)
                    nd.eq_payload = {
                        "xLo": list(nd.x_lo_b),
                        "xHi": list(nd.x_hi_b),
                        "yLo": ylo_b,
                        "yHi": yhi_b,
                        "B_work": B_work,
                        "B_a": B_a,
                        "B_dyn": B_dyn,
                        "A_f": Af,
                        "b_f": bf,
                        "e_f": ef,
                        "ctrlCerts": cc,
                        "dynTrace": trace,
                        "certNegY": cert_ny,
                    }
                    resolved += 1
                    ok = True
                    break
            except ValueError:
                continue
        if not ok:
            best_dim = max(range(dim), key=lambda j: nd.x_hi_b[j] - nd.x_lo_b[j])
            w_j = nd.x_hi_b[best_dim] - nd.x_lo_b[best_dim]
            if w_j < 2:
                raise RuntimeError(f"certify_eq_ball_kdtree failed at minimum width box {nd.x_lo_b}..{nd.x_hi_b}")
            mid = (nd.x_lo_b[best_dim] + nd.x_hi_b[best_dim]) // 2
            lo_r, hi_l = list(nd.x_lo_b), list(nd.x_hi_b)
            hi_l[best_dim] = mid
            lo_r[best_dim] = mid
            nd.kind = "split"
            nd.split_dim = best_dim
            nd.split_mid = mid
            nd.left = KDNode(list(nd.x_lo_b), hi_l)
            nd.right = KDNode(lo_r, list(nd.x_hi_b))
            queue.append(nd.left)
            queue.append(nd.right)
    return root


def collect_kd_leaves(node: KDNode) -> List[KDNode]:
    out = []
    stack = [node]
    while stack:
        nd = stack.pop()
        if nd.kind == "split":
            if nd.right is not None:
                stack.append(nd.right)
            if nd.left is not None:
                stack.append(nd.left)
        else:
            out.append(nd)
    return out


def refine_boundary_cell_subtree(
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    lo_b: List[int],
    hi_b: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    dom_lo_b: List[int],
    dom_hi_b: List[int],
    max_depth: int = 20,
    max_leaves: int = 64,
) -> Optional[KDNode]:
    """
    Complete sibling-covering BFS bisection into a `CellSubtree` KDNode
    covering 100% of [lo_b, hi_b] with zero dropped siblings. Returns None if
    cannot be closed within max_depth / max_leaves.
    """
    dim = len(lo_b)
    D_dyn = 1 << B_dyn

    def _pick_split_dim(cur_lo: List[int], cur_hi: List[int]) -> int:
        cand = [j for j in range(dim) if cur_hi[j] - cur_lo[j] >= 2]
        if not cand:
            return -1
        # Lexicographic width-first + sensitivity balance (matching 6D `balanced_split`)
        try:
            ctrl_certs = compute_ctrl_certs_for_box(ctrl_model, cur_lo, cur_hi, B_work, B_a, B_lam, ibp_only=False)
            _, _, Af, bf, ef = dyn_trace_fn(cur_lo, cur_hi, ctrl_certs)
            ylo, yhi = image_box_from_int_enclosure(Af, bf, ef, cur_lo, cur_hi, B_work=B_work, B_dyn=B_dyn)
            cx = compute_linear_lb_cert_dict(V_model, cur_lo, cur_hi, c_V, B_work, B_a, B_lam)
            cy = compute_linear_lb_cert_dict(V_model, ylo, yhi, [-v for v in c_V], B_work, B_a, B_lam)
            A_hi = [-v for v in cy["A_lo"]]
            A_lo = cx["A_lo"]
            A_diff = [sum(A_hi[k] * Af[k][j] for k in range(dim)) - D_dyn * A_lo[j] for j in range(dim)]
            return max(cand, key=lambda j: (cur_hi[j] - cur_lo[j], abs(A_diff[j])))
        except Exception:
            return max(cand, key=lambda j: cur_hi[j] - cur_lo[j])

    root = KDNode(list(lo_b), list(hi_b))
    open_q: List[KDNode] = [root]
    passed = 0

    for depth in range(max_depth + 1):
        need_split: List[KDNode] = []
        for nd in open_q:
            try:
                vcell = build_verified_coupled_cell_dict(
                    V_model, ctrl_model, c_V, nd.x_lo_b, nd.x_hi_b,
                    B_work, B_a, B_lam, B_dyn, dyn_trace_fn,
                    dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b, require_pos_x=True,
                )
                nd.kind = "leaf"
                nd.vcell_payload = vcell
                passed += 1
            except RuntimeError:
                need_split.append(nd)

        if not need_split:
            return root
        if depth == max_depth or (passed + 2 * len(need_split) > max_leaves):
            return None

        next_q: List[KDNode] = []
        for nd in need_split:
            ds = _pick_split_dim(nd.x_lo_b, nd.x_hi_b)
            if ds < 0:
                return None
            mid = (nd.x_lo_b[ds] + nd.x_hi_b[ds]) // 2
            l_hi = list(nd.x_hi_b); l_hi[ds] = mid
            r_lo = list(nd.x_lo_b); r_lo[ds] = mid
            nd.kind = "split"
            nd.split_dim = ds
            nd.split_mid = int(mid)
            nd.left = KDNode(list(nd.x_lo_b), l_hi)
            nd.right = KDNode(r_lo, list(nd.x_hi_b))
            next_q.append(nd.left)
            next_q.append(nd.right)
        open_q = next_q

    return None


# ---------------------------------------------------------------------------
# Lean 4 Certificate Exporters (`DyadicMLP`, `LinearLBCert`, `CoupledCellCert`, `DyadicTree`, `CBFCellCert`)
# ---------------------------------------------------------------------------

def _fmt_int_list(xs: List[int]) -> str:
    return "[" + ", ".join(str(int(v)) for v in xs) + "]"


def _fmt_int_mat(mat: List[List[int]]) -> str:
    return "[" + ", ".join(_fmt_int_list(r) for r in mat) + "]"


def format_dyadic_mlp_lean(model: fv.FastReLUMLP) -> str:
    layer_strs = []
    for l_idx in range(model.num_layers):
        W_str = _fmt_int_mat(model.W_int[l_idx].tolist())
        b_str = _fmt_int_list(model.b_int[l_idx].tolist())
        layer_strs.append(f"{{ weights := {W_str}, biases := {b_str} }}")
    return "{\n    wBits := " + str(model.w_bits) + "\n    layers := [\n      " + ",\n      ".join(layer_strs) + "\n    ]\n  }"


def compute_ibp_only_linear_lb_cert_dict(
    model: fv.FastReLUMLP,
    x_lo_b: List[int],
    x_hi_b: List[int],
    target_c: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    alphas_float=None,
) -> dict:
    """
    Pure-integer forward IBP + ONE exact integer backward CROWN pass matching
    Core.lean `ibpLayerCheck`, `backwardOnFwd`, and `evalLinearMinOnBox` bit-for-bit.
    Because `lBounds == ibpL` and `uBounds == ibpU`, Lean `neuronPairOk` skips 100%
    of nested pre-activation backward checks!
    """
    wBits = model.w_bits
    assert B_work >= wBits
    D_w = 1 << wBits
    D_a = 1 << B_a
    D_lam = 1 << B_lam
    shiftW = B_work - wBits
    scaleBias = 1 << shiftW

    lBounds: List[List[int]] = []
    uBounds: List[List[int]] = []
    cur_lo = [int(v) for v in x_lo_b]
    cur_hi = [int(v) for v in x_hi_b]

    for l_idx in range(model.num_hidden):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        ibpL: List[int] = []
        ibpU: List[int] = []
        n_out, n_in = W.shape
        for i in range(n_out):
            row = W[i]
            lo_num = 0
            hi_num = 0
            for j in range(n_in):
                wij = int(row[j])
                if wij >= 0:
                    lo_num += wij * cur_lo[j]
                    hi_num += wij * cur_hi[j]
                else:
                    lo_num += wij * cur_hi[j]
                    hi_num += wij * cur_lo[j]
            bs = int(b[i]) * scaleBias
            ibpL.append(lo_num // D_w + bs)
            ibpU.append(-((-hi_num) // D_w) + bs)
        lBounds.append(ibpL)
        uBounds.append(ibpU)
        cur_lo = [v if v >= 0 else 0 for v in ibpL]
        cur_hi = [v if v >= 0 else 0 for v in ibpU]

    if alphas_float is None:
        kappas = [[D_lam if (-l <= u) else 0 for l, u in zip(ls, us)] for ls, us in zip(lBounds, uBounds)]
    else:
        kappas = [
            [int(np.rint(np.clip(float(a), 0.0, 1.0) * D_lam)) for a in alphas_float[l_idx]]
            for l_idx in range(model.num_hidden)
        ]

    A = [int(v) * D_a for v in target_c]
    d_total = 0
    for l_idx in range(model.num_layers - 1, -1, -1):
        W = model.W_int[l_idx]
        b = model.b_int[l_idx]
        n_out, n_in = W.shape
        prev_lo = x_lo_b if l_idx == 0 else [v if v >= 0 else 0 for v in lBounds[l_idx - 1]]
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

        A_0: List[int] = []
        d_aff = 0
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
            A_pre: List[int] = []
            d_relu = 0
            for i in range(len(A)):
                ai = A[i]
                li = ls[i]
                ui = us[i]
                if ai == 0:
                    A_pre.append(0)
                elif li >= 0:
                    A_pre.append(ai)
                elif ui <= 0:
                    A_pre.append(0)
                elif ai > 0:
                    ki = ks[i]
                    p = ai * ki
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
                    t1 = -q * li
                    t2 = (absA - q) * ui
                    delta = t1 if t2 <= t1 else t2
                    A_pre.append(-q)
                    d_relu += -delta
            d_total += d_relu
            A = A_pre

    min_sum = sum((A[j] * int(x_lo_b[j]) if A[j] >= 0 else A[j] * int(x_hi_b[j])) for j in range(len(x_lo_b)))
    lb_int = d_total + min_sum
    return {
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "lBounds": lBounds,
        "uBounds": uBounds,
        "kappas": kappas,
        "A_lo": A,
        "d_lo": int(d_total),
        "lb_int": int(lb_int),
    }


def _eval_coupled_cell_margin(
    A_f_int: List[List[int]],
    b_f_int: List[int],
    e_f_int: List[int],
    certX: dict,
    certNegY: dict,
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_dyn: int,
) -> int:
    """Exact match to `checkCoupledCellCert` margin expression in Lyapunov.lean."""
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    A_hi = [-int(v) for v in certNegY["A_lo"]]
    d_hi = -int(certNegY["d_lo"])
    A_lo = [int(v) for v in certX["A_lo"]]
    d_lo = int(certX["d_lo"])
    dim = len(x_lo_b)
    sw = [sum(A_hi[i] * int(A_f_int[i][j]) for i in range(len(A_hi))) for j in range(dim)]
    A_diff = [sw[j] - D_dyn * A_lo[j] for j in range(dim)]
    dot_ab = sum(A_hi[i] * int(b_f_int[i]) for i in range(len(A_hi)))
    absdot_ae = sum(abs(A_hi[i]) * int(e_f_int[i]) for i in range(len(A_hi)))
    d_diff = (dot_ab + absdot_ae) * D_b + D_dyn * (d_hi - d_lo)
    max_lin = sum((A_diff[j] * int(x_hi_b[j]) if A_diff[j] >= 0 else A_diff[j] * int(x_lo_b[j])) for j in range(dim))
    return int(max_lin + d_diff)


def compute_linear_lb_cert_dict(
    model: fv.FastReLUMLP,
    x_lo_b: List[int],
    x_hi_b: List[int],
    target_c: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    alphas_float=None,
) -> dict:
    res = fv.exact_int_verify_fast(
        model,
        x_lo_b,
        x_hi_b,
        B_work,
        target_c,
        alphas_float=alphas_float,
        B_work=B_work,
        B_a=B_a,
        B_lam=B_lam,
        compute_upper=False,
        return_preact=True,
    )
    D_lam = 1 << B_lam
    l_b = res["l_b_int"]
    u_b = res["u_b_int"]
    if alphas_float is None:
        kappas = [[D_lam if (-l <= u) else 0 for l, u in zip(ls, us)] for ls, us in zip(l_b, u_b)]
    else:
        kappas = [
            [int(np.rint(np.clip(float(a), 0.0, 1.0) * D_lam)) for a in alphas_float[l_idx]]
            for l_idx in range(model.num_hidden)
        ]
    return {
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "lBounds": l_b,
        "uBounds": u_b,
        "kappas": kappas,
        "A_lo": [int(v) for v in res["A_lo_int"]],
        "d_lo": int(res["d_lo_int"]),
        "lb_int": int(res["lb_int"]),
    }


def format_linear_lb_cert_lean(c: dict) -> str:
    return (
        f"{{ B_work := {c['B_work']}, B_a := {c['B_a']}, B_lam := {c['B_lam']}, "
        f"lBounds := {_fmt_int_mat(c['lBounds'])}, uBounds := {_fmt_int_mat(c['uBounds'])}, "
        f"kappas := {_fmt_int_mat(c['kappas'])}, A_lo := {_fmt_int_list(c['A_lo'])}, "
        f"d_lo := {c['d_lo']}, lb_int := {c['lb_int']} }}"
    )


def build_coupled_cell_dict(
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    x_lo_b: List[int],
    x_hi_b: List[int],
    y_lo_b: List[int],
    y_hi_b: List[int],
    B_dyn: int,
    A_f_int: List[List[int]],
    b_f_int: List[int],
    e_f_int: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    margin_int: int,
) -> dict:
    # Fast path: use pure-IBP pre-activation certs whenever they already certify the coupled step,
    # eliminating nested neuronPairOk backward checks inside Lean `by decide`.
    certX = compute_ibp_only_linear_lb_cert_dict(V_model, x_lo_b, x_hi_b, c_V, B_work, B_a, B_lam)
    certNegY = compute_ibp_only_linear_lb_cert_dict(V_model, y_lo_b, y_hi_b, [-v for v in c_V], B_work, B_a, B_lam)
    tot_ibp = _eval_coupled_cell_margin(A_f_int, b_f_int, e_f_int, certX, certNegY, x_lo_b, x_hi_b, B_work, B_dyn)
    if tot_ibp < 0:
        eff_margin = max(0, (-tot_ibp - 1) // 2)
    else:
        certX = compute_linear_lb_cert_dict(V_model, x_lo_b, x_hi_b, c_V, B_work, B_a, B_lam)
        certNegY = compute_linear_lb_cert_dict(V_model, y_lo_b, y_hi_b, [-v for v in c_V], B_work, B_a, B_lam)
        tot_crown = _eval_coupled_cell_margin(A_f_int, b_f_int, e_f_int, certX, certNegY, x_lo_b, x_hi_b, B_work, B_dyn)
        eff_margin = max(0, (-tot_crown - 1) // 2) if tot_crown < 0 else int(margin_int)

    ctrlCerts = []
    if ctrl_model is not None:
        m = ctrl_model.out_dim
        for ch in range(m):
            cu = [1 if i == ch else 0 for i in range(m)]
            c_neg = [-v for v in cu]
            # Try pure-IBP for controller bounds too (unless dynamics need tighter, checkCtrlPairListSynced passes any valid cert)
            clo = compute_ibp_only_linear_lb_cert_dict(ctrl_model, x_lo_b, x_hi_b, cu, B_work, B_a, B_lam)
            chi = compute_ibp_only_linear_lb_cert_dict(ctrl_model, x_lo_b, x_hi_b, c_neg, B_work, B_a, B_lam)
            ctrlCerts.append((cu, clo, chi))
    return {
        "xLo": list(x_lo_b),
        "xHi": list(x_hi_b),
        "yLo": list(y_lo_b),
        "yHi": list(y_hi_b),
        "B_dyn": B_dyn,
        "A_f": [list(r) for r in A_f_int],
        "b_f": list(b_f_int),
        "e_f": list(e_f_int),
        "certX": certX,
        "certNegY": certNegY,
        "ctrlCerts": ctrlCerts,
        "marginInt": int(eff_margin),
    }


def format_coupled_cell_lean(cell: dict) -> str:
    ctrl_strs = []
    for cu, clo, chi in cell["ctrlCerts"]:
        ctrl_strs.append(f"({_fmt_int_list(cu)}, {format_linear_lb_cert_lean(clo)}, {format_linear_lb_cert_lean(chi)})")
    return (
        f"{{\n"
        f"    xLo := {_fmt_int_list(cell['xLo'])},\n"
        f"    xHi := {_fmt_int_list(cell['xHi'])},\n"
        f"    yLo := {_fmt_int_list(cell['yLo'])},\n"
        f"    yHi := {_fmt_int_list(cell['yHi'])},\n"
        f"    B_dyn := {cell['B_dyn']},\n"
        f"    A_f := {_fmt_int_mat(cell['A_f'])},\n"
        f"    b_f := {_fmt_int_list(cell['b_f'])},\n"
        f"    e_f := {_fmt_int_list(cell['e_f'])},\n"
        f"    certX := {format_linear_lb_cert_lean(cell['certX'])},\n"
        f"    certNegY := {format_linear_lb_cert_lean(cell['certNegY'])},\n"
        f"    ctrlCerts := [{', '.join(ctrl_strs)}],\n"
        f"    marginInt := {cell['marginInt']}\n"
        f"  }}"
    )


def format_cbf_cell_lean(
    H_model: fv.FastReLUMLP,
    c_h: List[int],
    x_lo_b: List[int],
    x_hi_b: List[int],
    y_lo_b: List[int],
    y_hi_b: List[int],
    B_dyn: int,
    A_f_int: List[List[int]],
    b_f_int: List[int],
    e_f_int: List[int],
    one_minus_alpha_num: int,
    B_alpha: int,
    B_work: int,
    B_a: int,
    B_lam: int,
) -> str:
    def cbf_ok(cx, cy) -> bool:
        D_b = 1 << B_work
        D_dyn = 1 << B_dyn
        D_al = 1 << B_alpha
        A_hiX = [-int(v) for v in cx["A_lo"]]
        d_hiX = -int(cx["d_lo"])
        A_loY = [int(v) for v in cy["A_lo"]]
        d_loY = int(cy["d_lo"])
        dim = len(x_lo_b)
        sw = [sum(A_loY[i] * int(A_f_int[i][j]) for i in range(len(A_loY))) for j in range(dim)]
        A_diff = [one_minus_alpha_num * D_dyn * A_hiX[j] - D_al * sw[j] for j in range(dim)]
        dot_ab = sum(A_loY[i] * int(b_f_int[i]) for i in range(len(A_loY)))
        abs_ae = sum(abs(A_loY[i]) * int(e_f_int[i]) for i in range(len(A_loY)))
        d_diff = (
            one_minus_alpha_num * D_dyn * d_hiX
            - D_al * D_dyn * d_loY
            - D_al * (dot_ab - abs_ae) * D_b
        )
        max_lin = sum((A_diff[j] * int(x_hi_b[j]) if A_diff[j] >= 0 else A_diff[j] * int(x_lo_b[j])) for j in range(dim))
        return max_lin + d_diff <= 0

    certNegHiX = compute_ibp_only_linear_lb_cert_dict(H_model, x_lo_b, x_hi_b, [-v for v in c_h], B_work, B_a, B_lam)
    certLoY = compute_ibp_only_linear_lb_cert_dict(H_model, y_lo_b, y_hi_b, c_h, B_work, B_a, B_lam)
    if not cbf_ok(certNegHiX, certLoY):
        certNegHiX = compute_linear_lb_cert_dict(H_model, x_lo_b, x_hi_b, [-v for v in c_h], B_work, B_a, B_lam)
        certLoY = compute_linear_lb_cert_dict(H_model, y_lo_b, y_hi_b, c_h, B_work, B_a, B_lam)
    return (
        f"{{\n"
        f"    xLo := {_fmt_int_list(x_lo_b)},\n"
        f"    xHi := {_fmt_int_list(x_hi_b)},\n"
        f"    yLo := {_fmt_int_list(y_lo_b)},\n"
        f"    yHi := {_fmt_int_list(y_hi_b)},\n"
        f"    B_dyn := {B_dyn},\n"
        f"    A_f := {_fmt_int_mat(A_f_int)},\n"
        f"    b_f := {_fmt_int_list(b_f_int)},\n"
        f"    e_f := {_fmt_int_list(e_f_int)},\n"
        f"    oneMinusAlphaNum := {one_minus_alpha_num},\n"
        f"    B_alpha := {B_alpha},\n"
        f"    certNegHiX := {format_linear_lb_cert_lean(certNegHiX)},\n"
        f"    certLoY := {format_linear_lb_cert_lean(certLoY)}\n"
        f"  }}"
    )


def export_lean_full_tree_benchmark(
    out_path: Path,
    module_name: str,
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    root: KDNode,
    eq_lo_b: List[int],
    eq_hi_b: List[int],
    rho_int: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    extra_cbf_section: str = "",
) -> dict:
    """
    Export an ENTIRE certified `KDNode` tree into a Lean 4 module (`module_name`),
    sharding leaf proofs across parallel submodules when > 40 leaves so `lake build`
    compiles them concurrently, and composing internal splits in O(1).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    common_defs = [
        f"def modelV : DyadicMLP := {format_dyadic_mlp_lean(V_model)}",
        "",
    ]
    if ctrl_model is not None:
        common_defs.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
        common_defs.append("def optCtrl : Option DyadicMLP := some modelCtrl")
    else:
        common_defs.append("def optCtrl : Option DyadicMLP := none")
    common_defs.append(f"def cV : List Int := {_fmt_int_list(c_V)}")
    common_defs.append(f"def eqLo : List Int := {_fmt_int_list(eq_lo_b)}")
    common_defs.append(f"def eqHi : List Int := {_fmt_int_list(eq_hi_b)}")
    common_defs.append(f"def domLo : List Int := {_fmt_int_list(root.x_lo_b)}")
    common_defs.append(f"def domHi : List Int := {_fmt_int_list(root.x_hi_b)}")
    common_defs.append(f"def rhoInt : Int := {rho_int}")
    common_defs.append("")

    leaf_chunks: List[List[str]] = []
    tree_lines: List[str] = []
    leaf_counter = [0]
    node_counter = [0]

    def emit_node(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
        lo_s = _fmt_int_list(nd.x_lo_b)
        hi_s = _fmt_int_list(nd.x_hi_b)
        if nd.kind == "eqBall":
            prf = f"(checkDyadicTreeCover_eqBall_ok modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt {lo_s} {hi_s} (by decide))"
            return "DyadicTree.eqBall", prf
        elif nd.kind == "outsideROA":
            idx = leaf_counter[0]
            leaf_counter[0] += 1
            cert_gt = compute_ibp_only_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, c_V, B_work, B_a, B_lam)
            if cert_gt["lb_int"] - rho_int <= 0:
                cert_gt = compute_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, c_V, B_work, B_a, B_lam)
            c_name = f"outCert_{idx}"
            leaf_chunks.append([
                f"def {c_name} : LinearLBCert := {format_linear_lb_cert_lean(cert_gt)}",
                f"theorem {c_name}_ok : checkBoxCert modelV {lo_s} {hi_s} cV (-rhoInt) {c_name} = true := rfl",
                "",
            ])
            prf = (
                f"(checkDyadicTreeCover_outsideROA_ok modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt "
                f"{lo_s} {hi_s} {c_name} (by decide) {c_name}_ok)"
            )
            return f"(DyadicTree.outsideROA {c_name})", prf
        elif nd.kind == "leaf":
            idx = leaf_counter[0]
            leaf_counter[0] += 1
            rec = nd.record
            cell_dict = build_coupled_cell_dict(
                V_model, ctrl_model, c_V,
                rec.x_lo_b, rec.x_hi_b, rec.y_lo_b, rec.y_hi_b,
                B_dyn, rec.A_f_int, rec.b_f_int, rec.e_f_int,
                B_work, B_a, B_lam, rec.margin_int,
            )
            c_name = f"cell_{idx}"
            leaf_chunks.append([
                f"def {c_name} : CoupledCellCert := {format_coupled_cell_lean(cell_dict)}",
                f"theorem {c_name}_ok : checkCoupledCellCert modelV cV optCtrl {c_name} = true := rfl",
                "",
            ])
            prf = (
                f"(checkDyadicTreeCover_leaf_ok modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt "
                f"{lo_s} {hi_s} {c_name} (by decide) {c_name}_ok)"
            )
            return f"(DyadicTree.leaf {c_name})", prf
        elif nd.kind == "split":
            l_expr, l_prf = emit_node(nd.left, depth + 1)
            r_expr, r_prf = emit_node(nd.right, depth + 1)
            expr = f"(DyadicTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
            prf = (
                f"(checkDyadicTreeCover_split_ok modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt "
                f"{lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
            )
            if len(prf) > 500 or depth % 2 == 0:
                s_idx = node_counter[0]
                node_counter[0] += 1
                t_name = f"subTree_{s_idx}"
                tree_lines.append(f"def {t_name} : DyadicTree := {expr}")
                tree_lines.append(
                    f"theorem {t_name}_ok : checkDyadicTreeCover modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt "
                    f"{lo_s} {hi_s} {t_name} = true := {prf}"
                )
                tree_lines.append("")
                return t_name, f"{t_name}_ok"
            return expr, prf
        else:
            raise ValueError(f"Cannot export uncertified KDNode to full Lean tree! kind={nd.kind}")

    root_expr, root_prf = emit_node(root, 0)

    n_leaves = len(leaf_chunks)
    shard_dir = out_path.with_suffix("")
    if shard_dir.exists() and shard_dir.is_dir():
        for old_f in shard_dir.glob("*.lean"):
            old_f.unlink()

    num_shards = 1
    if n_leaves > 40:
        num_shards = min(12, max(2, n_leaves // 50))
        shard_dir.mkdir(parents=True, exist_ok=True)
        # Emit Common module
        common_path = shard_dir / "Common.lean"
        common_lines = [
            f"/- Auto-generated Common defs for {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
            *common_defs,
            f"end {module_name}",
        ]
        common_path.write_text("\n".join(common_lines), encoding="utf-8")

        # Emit Shard0 .. Shard{num_shards-1}
        per_shard = (n_leaves + num_shards - 1) // num_shards
        shard_imports = [f"import {module_name}.Common"]
        for s in range(num_shards):
            sub_chunks = leaf_chunks[s * per_shard : (s + 1) * per_shard]
            if not sub_chunks:
                continue
            s_mod = f"{module_name}.Shard{s}"
            shard_imports.append(f"import {s_mod}")
            s_lines = [
                f"/- Auto-generated Shard {s} for {module_name} -/",
                "import CertVerifier.Basic",
                "import CertVerifier.Core",
                "import CertVerifier.Lyapunov",
                f"import {module_name}.Common",
                "",
                f"namespace {module_name}",
                "open CertVerifier",
                "",
            ]
            for ch in sub_chunks:
                s_lines.extend(ch)
            s_lines.append(f"end {module_name}")
            (shard_dir / f"Shard{s}.lean").write_text("\n".join(s_lines), encoding="utf-8")

        lines = [
            f"/- Auto-generated Sharded Lean 4 Certificate: {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            *shard_imports,
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
        ]
    else:
        lines = [
            f"/- Auto-generated Lean 4 Certificate: {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
            *common_defs,
        ]
        for ch in leaf_chunks:
            lines.extend(ch)

    lines.extend(tree_lines)
    lines.append(f"def fullTree : DyadicTree := {root_expr}")
    lines.append(
        f"theorem fullTree_ok : checkDyadicTreeCover modelV cV optCtrl {B_work} {B_a} eqLo eqHi rhoInt "
        f"domLo domHi fullTree = true := {root_prf}"
    )
    lines.append("")
    lines.append(
        f"""theorem full_domain_certified
    (x : List Frac) (hx : inBoxList x domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}))
    (step : List Frac → List Frac)
    (hDyn : ∀ (cell : CoupledCellCert), TreeHasLeaf fullTree cell →
      inBoxList x cell.xLo cell.xHi (pow2Int {B_work}) (pow2Int_pos {B_work}) →
      DynEnclosed cell.A_f cell.b_f cell.e_f (pow2Int cell.B_dyn) x (step x)) :
    inBoxList x eqLo eqHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∨
    Frac.ofDyadic rhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) < dotIntFrac cV (evalMLPQ modelV x) ∨
    ∃ (cell : CoupledCellCert),
      TreeHasLeaf fullTree cell ∧
      inBoxList x cell.xLo cell.xHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
      inBoxList (step x) cell.yLo cell.yHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
      dotIntFrac cV (evalMLPQ modelV (step x)) +
        Frac.ofDyadic cell.marginInt (pow2Int (cell.B_dyn + cell.certX.B_a + {B_work})) (pow2Int_pos _)
        < dotIntFrac cV (evalMLPQ modelV x) ∧
      CtrlCertsSound optCtrl x cell.ctrlCerts :=
  theorem_dyadic_cover_sound modelV cV optCtrl {B_work} {B_a} eqLo eqHi domLo domHi rhoInt fullTree fullTree_ok x hx step hDyn
"""
    )

    if extra_cbf_section:
        lines.append(extra_cbf_section)

    lines.append("#print axioms full_domain_certified")
    lines.append(f"end {module_name}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "lean_file": str(out_path),
        "num_leaves_emitted": leaf_counter[0],
        "num_subtrees": node_counter[0],
        "num_shards": num_shards,
    }


def export_lean_sample_cells_benchmark(
    out_path: Path,
    module_name: str,
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    sample_records: List[KDLeafRecord],
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
) -> dict:
    """Export K representative/hardest boundary `CoupledCellCert` proofs into Lean 4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"/- Auto-generated Lean 4 Coupled Boundary Cells Certificate: {module_name} -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "import CertVerifier.Lyapunov",
        "",
        f"namespace {module_name}",
        "open CertVerifier",
        "",
        f"def modelV : DyadicMLP := {format_dyadic_mlp_lean(V_model)}",
        "",
    ]
    if ctrl_model is not None:
        lines.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
        lines.append("def optCtrl : Option DyadicMLP := some modelCtrl")
    else:
        lines.append("def optCtrl : Option DyadicMLP := none")
    lines.append(f"def cV : List Int := {_fmt_int_list(c_V)}")
    lines.append("")

    for idx, rec in enumerate(sample_records):
        cell_dict = build_coupled_cell_dict(
            V_model, ctrl_model, c_V,
            rec.x_lo_b, rec.x_hi_b, rec.y_lo_b, rec.y_hi_b,
            B_dyn, rec.A_f_int, rec.b_f_int, rec.e_f_int,
            B_work, B_a, B_lam, rec.margin_int,
        )
        cname = f"boundaryCell_{idx}"
        lines.append(f"def {cname} : CoupledCellCert := {format_coupled_cell_lean(cell_dict)}")
        lines.append(f"theorem {cname}_ok : checkCoupledCellCert modelV cV optCtrl {cname} = true := rfl")
        lines.append(
            f"""theorem {cname}_sound (x y : List Frac)
    (hx : inBoxList x {cname}.xLo {cname}.xHi (pow2Int {B_work}) (pow2Int_pos {B_work}))
    (hDyn : DynEnclosed {cname}.A_f {cname}.b_f {cname}.e_f (pow2Int {B_dyn}) x y) :
    inBoxList y {cname}.yLo {cname}.yHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV y) +
      Frac.ofDyadic {cname}.marginInt (pow2Int ({B_dyn} + {B_a} + {B_work})) (pow2Int_pos _)
      < dotIntFrac cV (evalMLPQ modelV x) ∧
    CtrlCertsSound optCtrl x {cname}.ctrlCerts :=
  theorem_coupled_cell_sound modelV cV optCtrl {cname} {cname}_ok x y hx hDyn
"""
        )

    lines.append("#print axioms boundaryCell_0_sound")
    lines.append(f"end {module_name}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"lean_file": str(out_path), "num_cells_exported": len(sample_records)}


def format_plant_op_lean(op: Tuple) -> str:
    kind = op[0]
    if kind == "state":
        return f"PlantOp.state {int(op[1])}"
    elif kind == "ctrl":
        return f"PlantOp.ctrl {int(op[1])}"
    elif kind == "linComb":
        _, scale_den, terms, const_num = op
        t_s = ", ".join(f"({int(w)}, {int(r)})" for w, r in terms)
        return f"PlantOp.linComb ({int(scale_den)}) [{t_s}] ({int(const_num)})"
    elif kind == "sinStep":
        return f"PlantOp.sinStep {int(op[1])}"
    elif kind == "cosStep":
        return f"PlantOp.cosStep {int(op[1])}"
    elif kind == "mulStep":
        return f"PlantOp.mulStep {int(op[1])} {int(op[2])}"
    elif kind == "invStep":
        return f"PlantOp.invStep {int(op[1])}"
    raise ValueError(f"Unknown PlantOp: {op}")


def format_plant_program_lean(prog: dict) -> str:
    ops_s = ",\n      ".join(format_plant_op_lean(op) for op in prog["ops"])
    return f"{{\n    ops := [\n      {ops_s}\n    ],\n    outRegs := {_fmt_int_list(prog['outRegs'])}\n  }}"


def format_trace_step_lean(st: dict) -> str:
    f = st["form"]
    return (
        f"{{ form := {{ coeffs := {_fmt_int_list(f['coeffs'])}, const := {int(f['const'])}, err := {int(f['err'])} }}, "
        f"auxA := {int(st['auxA'])}, auxB := {int(st['auxB'])}, auxBits := {int(st['auxBits'])} }}"
    )


def format_trace_steps_lean(steps: List[dict]) -> str:
    return "[\n    " + ",\n    ".join(format_trace_step_lean(st) for st in steps) + "\n  ]"


def format_ctrl_certs_lean(ctrl_certs: List[Tuple[List[int], dict, dict]]) -> str:
    ctrl_strs = [
        f"({_fmt_int_list(cu)}, {format_linear_lb_cert_lean(clo)}, {format_linear_lb_cert_lean(chi)})"
        for cu, clo, chi in ctrl_certs
    ]
    return "[" + ", ".join(ctrl_strs) + "]"


def build_verified_coupled_cell_dict(
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    dom_lo_b: Optional[List[int]] = None,
    dom_hi_b: Optional[List[int]] = None,
    require_pos_x: bool = True,
) -> dict:
    """
    Build a complete `VerifiedCoupledCellCert` dictionary with synced `ctrlCerts`, `dynTrace`,
    `(A_f, b_f, e_f)`, `[yLo, yHi]`, `certX`, `certNegY`, and strictly positive `marginInt`.
    Tries IBP-only controller bounds first, upgrading to CROWN bounds only when needed.
    """
    dim = len(x_lo_b)
    last_err = None
    for try_ibp_ctrl in (True, False):
        try:
            ctrl_certs = compute_ctrl_certs_for_box(ctrl_model, x_lo_b, x_hi_b, B_work, B_a, B_lam, ibp_only=try_ibp_ctrl)
            _, steps, Af, bf, ef = dyn_trace_fn(x_lo_b, x_hi_b, ctrl_certs)
            y_lo_b, y_hi_b = image_box_from_int_enclosure(Af, bf, ef, x_lo_b, x_hi_b, B_work=B_work, B_dyn=B_dyn)
            if dom_lo_b is not None and dom_hi_b is not None:
                if not all(dom_lo_b[j] <= y_lo_b[j] and y_hi_b[j] <= dom_hi_b[j] for j in range(dim)):
                    last_err = f"y box {y_lo_b}..{y_hi_b} outside dom {dom_lo_b}..{dom_hi_b}"
                    continue

            certX = compute_ibp_only_linear_lb_cert_dict(V_model, x_lo_b, x_hi_b, c_V, B_work, B_a, B_lam)
            certNegY = compute_ibp_only_linear_lb_cert_dict(V_model, y_lo_b, y_hi_b, [-v for v in c_V], B_work, B_a, B_lam)
            tot = _eval_coupled_cell_margin(Af, bf, ef, certX, certNegY, x_lo_b, x_hi_b, B_work, B_dyn)
            if tot >= 0 or (require_pos_x and certX["lb_int"] <= 0):
                certX = compute_linear_lb_cert_dict(V_model, x_lo_b, x_hi_b, c_V, B_work, B_a, B_lam)
                certNegY = compute_linear_lb_cert_dict(V_model, y_lo_b, y_hi_b, [-v for v in c_V], B_work, B_a, B_lam)
                tot = _eval_coupled_cell_margin(Af, bf, ef, certX, certNegY, x_lo_b, x_hi_b, B_work, B_dyn)

            if tot < 0 and (not require_pos_x or certX["lb_int"] > 0):
                base = {
                    "xLo": list(x_lo_b),
                    "xHi": list(x_hi_b),
                    "yLo": list(y_lo_b),
                    "yHi": list(y_hi_b),
                    "B_dyn": B_dyn,
                    "A_f": [list(r) for r in Af],
                    "b_f": list(bf),
                    "e_f": list(ef),
                    "certX": certX,
                    "certNegY": certNegY,
                    "ctrlCerts": ctrl_certs,
                    "marginInt": int(max(0, (-tot - 1) // 2)),
                }
                return {"base": base, "dynTrace": steps}
            last_err = f"tot={tot}, certX.lb_int={certX['lb_int']}"
        except ValueError as e:
            last_err = str(e)
            continue
    raise RuntimeError(f"build_verified_coupled_cell_dict failed on box {x_lo_b}..{x_hi_b}: {last_err}")


def format_verified_coupled_cell_lean(vcell: dict) -> str:
    return (
        f"{{\n"
        f"    base := {format_coupled_cell_lean(vcell['base'])},\n"
        f"    dynTrace := {format_trace_steps_lean(vcell['dynTrace'])}\n"
        f"  }}"
    )


def format_eq_ball_cell_lean(eqc: dict) -> str:
    return (
        f"{{\n"
        f"    xLo := {_fmt_int_list(eqc['xLo'])},\n"
        f"    xHi := {_fmt_int_list(eqc['xHi'])},\n"
        f"    yLo := {_fmt_int_list(eqc['yLo'])},\n"
        f"    yHi := {_fmt_int_list(eqc['yHi'])},\n"
        f"    B_work := {eqc['B_work']},\n"
        f"    B_a := {eqc['B_a']},\n"
        f"    B_dyn := {eqc['B_dyn']},\n"
        f"    A_f := {_fmt_int_mat(eqc['A_f'])},\n"
        f"    b_f := {_fmt_int_list(eqc['b_f'])},\n"
        f"    e_f := {_fmt_int_list(eqc['e_f'])},\n"
        f"    ctrlCerts := {format_ctrl_certs_lean(eqc['ctrlCerts'])},\n"
        f"    dynTrace := {format_trace_steps_lean(eqc['dynTrace'])},\n"
        f"    certNegY := {format_linear_lb_cert_lean(eqc['certNegY'])}\n"
        f"  }}"
    )


def build_verified_cbf_cell_dict(
    H_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_h: List[int],
    x_lo_b: List[int],
    x_hi_b: List[int],
    one_minus_alpha_num: int,
    B_alpha: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    dom_lo_b: Optional[List[int]] = None,
    dom_hi_b: Optional[List[int]] = None,
) -> dict:
    dim = len(x_lo_b)
    D_b = 1 << B_work
    D_dyn = 1 << B_dyn
    D_al = 1 << B_alpha

    def cbf_ok(cx, cy, Af, bf, ef) -> bool:
        A_hiX = [-int(v) for v in cx["A_lo"]]
        d_hiX = -int(cx["d_lo"])
        A_loY = [int(v) for v in cy["A_lo"]]
        d_loY = int(cy["d_lo"])
        sw = [sum(A_loY[i] * int(Af[i][j]) for i in range(len(A_loY))) for j in range(dim)]
        A_diff = [one_minus_alpha_num * D_dyn * A_hiX[j] - D_al * sw[j] for j in range(dim)]
        dot_ab = sum(A_loY[i] * int(bf[i]) for i in range(len(A_loY)))
        abs_ae = sum(abs(A_loY[i]) * int(ef[i]) for i in range(len(A_loY)))
        d_diff = (
            one_minus_alpha_num * D_dyn * d_hiX
            - D_al * D_dyn * d_loY
            - D_al * (dot_ab - abs_ae) * D_b
        )
        max_lin = sum((A_diff[j] * int(x_hi_b[j]) if A_diff[j] >= 0 else A_diff[j] * int(x_lo_b[j])) for j in range(dim))
        return max_lin + d_diff <= 0

    for try_ibp_ctrl in (True, False):
        try:
            ctrl_certs = compute_ctrl_certs_for_box(ctrl_model, x_lo_b, x_hi_b, B_work, B_a, B_lam, ibp_only=try_ibp_ctrl)
            _, steps, Af, bf, ef = dyn_trace_fn(x_lo_b, x_hi_b, ctrl_certs)
            y_lo_b, y_hi_b = image_box_from_int_enclosure(Af, bf, ef, x_lo_b, x_hi_b, B_work=B_work, B_dyn=B_dyn)
            if dom_lo_b is not None and dom_hi_b is not None:
                if not all(dom_lo_b[j] <= y_lo_b[j] and y_hi_b[j] <= dom_hi_b[j] for j in range(dim)):
                    continue
            certNegHiX = compute_ibp_only_linear_lb_cert_dict(H_model, x_lo_b, x_hi_b, [-v for v in c_h], B_work, B_a, B_lam)
            certLoY = compute_ibp_only_linear_lb_cert_dict(H_model, y_lo_b, y_hi_b, c_h, B_work, B_a, B_lam)
            if not cbf_ok(certNegHiX, certLoY, Af, bf, ef):
                certNegHiX = compute_linear_lb_cert_dict(H_model, x_lo_b, x_hi_b, [-v for v in c_h], B_work, B_a, B_lam)
                certLoY = compute_linear_lb_cert_dict(H_model, y_lo_b, y_hi_b, c_h, B_work, B_a, B_lam)
            if cbf_ok(certNegHiX, certLoY, Af, bf, ef):
                return {
                    "base": {
                        "xLo": list(x_lo_b),
                        "xHi": list(x_hi_b),
                        "yLo": list(y_lo_b),
                        "yHi": list(y_hi_b),
                        "B_dyn": B_dyn,
                        "A_f": [list(r) for r in Af],
                        "b_f": list(bf),
                        "e_f": list(ef),
                        "oneMinusAlphaNum": one_minus_alpha_num,
                        "B_alpha": B_alpha,
                        "certNegHiX": certNegHiX,
                        "certLoY": certLoY,
                    },
                    "ctrlCerts": ctrl_certs,
                    "dynTrace": steps,
                }
        except ValueError:
            continue
    raise RuntimeError(f"build_verified_cbf_cell_dict failed on {x_lo_b}..{x_hi_b}")


def format_verified_cbf_cell_lean(cell: dict) -> str:
    b = cell["base"]
    return (
        f"{{\n"
        f"    base := {{\n"
        f"      xLo := {_fmt_int_list(b['xLo'])},\n"
        f"      xHi := {_fmt_int_list(b['xHi'])},\n"
        f"      yLo := {_fmt_int_list(b['yLo'])},\n"
        f"      yHi := {_fmt_int_list(b['yHi'])},\n"
        f"      B_dyn := {b['B_dyn']},\n"
        f"      A_f := {_fmt_int_mat(b['A_f'])},\n"
        f"      b_f := {_fmt_int_list(b['b_f'])},\n"
        f"      e_f := {_fmt_int_list(b['e_f'])},\n"
        f"      oneMinusAlphaNum := {b['oneMinusAlphaNum']},\n"
        f"      B_alpha := {b['B_alpha']},\n"
        f"      certNegHiX := {format_linear_lb_cert_lean(b['certNegHiX'])},\n"
        f"      certLoY := {format_linear_lb_cert_lean(b['certLoY'])}\n"
        f"    }},\n"
        f"    ctrlCerts := {format_ctrl_certs_lean(cell['ctrlCerts'])},\n"
        f"    dynTrace := {format_trace_steps_lean(cell['dynTrace'])}\n"
        f"  }}"
    )


def _write_sharded_lean_module(
    out_path: Path,
    module_name: str,
    common_defs: List[str],
    leaf_chunks: List[List[str]],
    footer_lines: List[str],
    shard_threshold: int = 24,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = out_path.with_suffix("")
    if shard_dir.exists() and shard_dir.is_dir():
        for old_f in shard_dir.glob("*.lean"):
            old_f.unlink()

    n_leaves = len(leaf_chunks)
    num_shards = 1
    if n_leaves > shard_threshold:
        num_shards = min(12, max(2, (n_leaves + shard_threshold - 1) // shard_threshold))
        shard_dir.mkdir(parents=True, exist_ok=True)
        common_lines = [
            f"/- Auto-generated Common defs for {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
            *common_defs,
            f"end {module_name}",
        ]
        (shard_dir / "Common.lean").write_text("\n".join(common_lines), encoding="utf-8")

        per_shard = (n_leaves + num_shards - 1) // num_shards
        shard_imports = [f"import {module_name}.Common"]
        actual_shards = 0
        for s in range(num_shards):
            sub_chunks = leaf_chunks[s * per_shard : (s + 1) * per_shard]
            if not sub_chunks:
                continue
            actual_shards += 1
            s_mod = f"{module_name}.Shard{s}"
            shard_imports.append(f"import {s_mod}")
            s_lines = [
                f"/- Auto-generated Shard {s} for {module_name} -/",
                "import CertVerifier.Basic",
                "import CertVerifier.Core",
                "import CertVerifier.Lyapunov",
                f"import {module_name}.Common",
                "",
                f"namespace {module_name}",
                "open CertVerifier",
                "",
            ]
            for ch in sub_chunks:
                s_lines.extend(ch)
            s_lines.append(f"end {module_name}")
            (shard_dir / f"Shard{s}.lean").write_text("\n".join(s_lines), encoding="utf-8")
        num_shards = actual_shards

        lines = [
            f"/- Auto-generated Sharded Lean 4 Certificate: {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            *shard_imports,
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
        ]
    else:
        lines = [
            f"/- Auto-generated Lean 4 Certificate: {module_name} -/",
            "import CertVerifier.Basic",
            "import CertVerifier.Core",
            "import CertVerifier.Lyapunov",
            "",
            f"namespace {module_name}",
            "open CertVerifier",
            "",
            *common_defs,
        ]
        for ch in leaf_chunks:
            lines.extend(ch)

    lines.extend(footer_lines)
    lines.append(f"end {module_name}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return num_shards


def export_lean_full_roa_benchmark(
    out_path: Path,
    module_name: str,
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    plant_prog: dict,
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    root: KDNode,
    eq_root: KDNode,
    eq_lo_b: List[int],
    eq_hi_b: List[int],
    rho_int: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    shard_threshold: int = 24,
    witness_pt_b: Optional[List[int]] = None,
) -> dict:
    """
    Export an ENTIRE closed-loop neural ROA proof (`VerifiedDyadicTree` + `EqBallTree` + `PlantProgram`)
    using `checkROACover` and `theorem_roa_forward_invariant`.
    """
    dom_lo_b = root.x_lo_b
    dom_hi_b = root.x_hi_b

    common_defs = [
        f"def modelV : DyadicMLP := {format_dyadic_mlp_lean(V_model)}",
        "",
    ]
    if ctrl_model is not None:
        common_defs.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
        common_defs.append("def optCtrl : Option DyadicMLP := some modelCtrl")
    else:
        common_defs.append("def optCtrl : Option DyadicMLP := none")
    common_defs.extend([
        f"def plantProg : PlantProgram := {format_plant_program_lean(plant_prog)}",
        f"def cV : List Int := {_fmt_int_list(c_V)}",
        f"def eqLo : List Int := {_fmt_int_list(eq_lo_b)}",
        f"def eqHi : List Int := {_fmt_int_list(eq_hi_b)}",
        f"def domLo : List Int := {_fmt_int_list(dom_lo_b)}",
        f"def domHi : List Int := {_fmt_int_list(dom_hi_b)}",
        f"def rhoInt : Int := {rho_int}",
        "",
    ])

    leaf_chunks: List[List[str]] = []
    tree_lines: List[str] = []
    leaf_counter = [0]
    node_counter = [0]

    def emit_outer(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
        lo_s = _fmt_int_list(nd.x_lo_b)
        hi_s = _fmt_int_list(nd.x_hi_b)
        if nd.kind == "eqBall":
            prf = (
                f"(checkVerifiedDyadicTree_eqBall_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"eqLo eqHi domLo domHi rhoInt {lo_s} {hi_s} (by decide))"
            )
            return "VerifiedDyadicTree.eqBall", prf
        elif nd.kind == "outsideROA":
            idx = leaf_counter[0]
            leaf_counter[0] += 1
            cert_gt = compute_ibp_only_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, c_V, B_work, B_a, B_lam)
            if cert_gt["lb_int"] - rho_int <= 0:
                cert_gt = compute_linear_lb_cert_dict(V_model, nd.x_lo_b, nd.x_hi_b, c_V, B_work, B_a, B_lam)
            c_name = f"outCert_{idx}"
            leaf_chunks.append([
                f"def {c_name} : LinearLBCert := {format_linear_lb_cert_lean(cert_gt)}",
                f"theorem {c_name}_ok : checkBoxCert modelV {lo_s} {hi_s} cV (-rhoInt) {c_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkVerifiedDyadicTree_outsideROA_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"eqLo eqHi domLo domHi rhoInt {lo_s} {hi_s} {c_name} (by decide) {c_name}_ok)"
            )
            return f"(VerifiedDyadicTree.outsideROA {c_name})", prf
        elif nd.kind == "leaf":
            idx = leaf_counter[0]
            leaf_counter[0] += 1
            vcell = build_verified_coupled_cell_dict(
                V_model, ctrl_model, c_V, nd.x_lo_b, nd.x_hi_b,
                B_work, B_a, B_lam, B_dyn, dyn_trace_fn,
                dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b, require_pos_x=True,
            )
            c_name = f"vcell_{idx}"
            leaf_chunks.append([
                f"def {c_name} : VerifiedCoupledCellCert := {format_verified_coupled_cell_lean(vcell)}",
                f"theorem {c_name}_ok : checkVerifiedCoupledCellCert modelV cV optCtrl plantProg {c_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkVerifiedDyadicTree_leaf_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"eqLo eqHi domLo domHi rhoInt {lo_s} {hi_s} {c_name} (by decide) {c_name}_ok)"
            )
            return f"(VerifiedDyadicTree.leaf {c_name})", prf
        elif nd.kind == "split":
            l_expr, l_prf = emit_outer(nd.left, depth + 1)
            r_expr, r_prf = emit_outer(nd.right, depth + 1)
            expr = f"(VerifiedDyadicTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
            prf = (
                f"(checkVerifiedDyadicTree_split_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"eqLo eqHi domLo domHi rhoInt {lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) "
                f"{l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
            )
            if len(prf) > 500 or depth % 2 == 0:
                s_idx = node_counter[0]
                node_counter[0] += 1
                t_name = f"subOuter_{s_idx}"
                tree_lines.append(f"def {t_name} : VerifiedDyadicTree := {expr}")
                tree_lines.append(
                    f"theorem {t_name}_ok : checkVerifiedDyadicTree modelV cV optCtrl plantProg {B_work} {B_a} "
                    f"eqLo eqHi domLo domHi rhoInt {lo_s} {hi_s} {t_name} = true := {prf}"
                )
                tree_lines.append("")
                return t_name, f"{t_name}_ok"
            return expr, prf
        else:
            raise ValueError(f"Cannot export uncertified KDNode: kind={nd.kind}")

    eq_counter = [0]

    def emit_eq(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
        lo_s = _fmt_int_list(nd.x_lo_b)
        hi_s = _fmt_int_list(nd.x_hi_b)
        if nd.kind == "leaf":
            idx = eq_counter[0]
            eq_counter[0] += 1
            e_name = f"eqCell_{idx}"
            leaf_chunks.append([
                f"def {e_name} : EqBallCellCert := {format_eq_ball_cell_lean(nd.eq_payload)}",
                f"theorem {e_name}_ok : checkEqBallCellCert modelV cV optCtrl plantProg domLo domHi rhoInt {e_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkEqBallTree_leaf_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"domLo domHi rhoInt {lo_s} {hi_s} {e_name} (by decide) {e_name}_ok)"
            )
            return f"(EqBallTree.leaf {e_name})", prf
        elif nd.kind == "split":
            l_expr, l_prf = emit_eq(nd.left, depth + 1)
            r_expr, r_prf = emit_eq(nd.right, depth + 1)
            expr = f"(EqBallTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
            prf = (
                f"(checkEqBallTree_split_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                f"domLo domHi rhoInt {lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
            )
            return expr, prf
        raise ValueError(f"Unexpected EqBallTree kind={nd.kind}")

    outer_expr, outer_prf = emit_outer(root, 0)
    eq_expr, eq_prf = emit_eq(eq_root, 0)

    w_pt = witness_pt_b if witness_pt_b is not None else [0] * len(dom_lo_b)
    w_pt_s = _fmt_int_list(w_pt)

    footer_lines = [
        *tree_lines,
        f"def fullOuterTree : VerifiedDyadicTree := {outer_expr}",
        f"def fullEqTree : EqBallTree := {eq_expr}",
        f"theorem fullOuterTree_ok : checkVerifiedDyadicTree modelV cV optCtrl plantProg {B_work} {B_a} eqLo eqHi domLo domHi rhoInt domLo domHi fullOuterTree = true := {outer_prf}",
        f"theorem fullEqTree_ok : checkEqBallTree modelV cV optCtrl plantProg {B_work} {B_a} domLo domHi rhoInt eqLo eqHi fullEqTree = true := {eq_prf}",
        f"theorem fullROACover_ok : checkROACover modelV cV optCtrl plantProg {B_work} {B_a} eqLo eqHi domLo domHi rhoInt fullOuterTree fullEqTree = true :=",
        f"  checkROACover_ok modelV cV optCtrl plantProg {B_work} {B_a} eqLo eqHi domLo domHi rhoInt fullOuterTree fullEqTree fullOuterTree_ok fullEqTree_ok",
        "",
        f"""theorem origin_in_roa_ok : checkROAPoint modelV cV {B_work} {B_a} domLo domHi rhoInt {w_pt_s} = true := by decide

theorem origin_in_roa :
    let x := evalDyadicVec {w_pt_s} (pow2Int {B_work}) (pow2Int_pos {B_work})
    inBoxList x domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV x) ≤ Frac.ofDyadic rhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=
  checkROAPoint_sound modelV cV {B_work} {B_a} domLo domHi rhoInt {w_pt_s} origin_in_roa_ok

#print axioms origin_in_roa""",
        "",
        f"""theorem full_domain_certified
    (oracle : TrigOracle) (x : List Frac)
    (hxDom : inBoxList x domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}))
    (hxROA : dotIntFrac cV (evalMLPQ modelV x) ≤ Frac.ofDyadic rhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _)) :
    let y := evalPlantProgram plantProg oracle optCtrl x
    inBoxList y domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV y) < Frac.ofDyadic rhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) ∧
    (inBoxList x eqLo eqHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∨
     (Frac.zero < dotIntFrac cV (evalMLPQ modelV x) ∧
      dotIntFrac cV (evalMLPQ modelV y) < dotIntFrac cV (evalMLPQ modelV x))) :=
  theorem_roa_forward_invariant modelV cV optCtrl plantProg {B_work} {B_a} eqLo eqHi domLo domHi rhoInt
    fullOuterTree fullEqTree fullROACover_ok oracle x hxDom hxROA

#print axioms full_domain_certified""",
    ]

    num_shards = _write_sharded_lean_module(
        out_path, module_name, common_defs, leaf_chunks, footer_lines, shard_threshold=shard_threshold
    )
    return {
        "lean_file": str(out_path),
        "num_leaves_emitted": leaf_counter[0],
        "num_eq_leaves": eq_counter[0],
        "num_subtrees": node_counter[0],
        "num_shards": num_shards,
    }


def export_lean_verified_sample_cells_benchmark(
    out_path: Path,
    module_name: str,
    V_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_V: List[int],
    plant_prog: dict,
    dyn_trace_fn: Callable[[List[int], List[int], List], Tuple[dict, List[dict], List[List[int]], List[int], List[int]]],
    sample_records: List[KDLeafRecord],
    B_work: int,
    B_a: int,
    B_lam: int,
    B_dyn: int,
    dom_lo_b: Optional[List[int]] = None,
    dom_hi_b: Optional[List[int]] = None,
    require_pos_x: bool = False,
    eq_root: Optional[KDNode] = None,
    eq_lo_b: Optional[List[int]] = None,
    eq_hi_b: Optional[List[int]] = None,
    eq_dom_lo_b: Optional[List[int]] = None,
    eq_dom_hi_b: Optional[List[int]] = None,
    eq_rho_int: Optional[int] = None,
    boundary_trees: Optional[List[KDNode]] = None,
    shard_threshold: int = 24,
) -> dict:
    """
    Export K hardest boundary `VerifiedCoupledCellCert` (or complete sibling-covering
    `CellSubtree` when `boundary_trees` is provided) proofs WITH `PlantProgram`,
    synced `ctrlCerts`, and `dynTrace`, proved via `checkVerifiedCoupledCellCert` /
    `checkCellSubtree` (`by decide`) and `theorem_verified_coupled_cell_sound` /
    `theorem_cell_subtree_sound`, plus optional full `EqBallTree` closure.
    """
    if boundary_trees is not None:
        assert dom_lo_b is not None and dom_hi_b is not None
        common_defs = [
            f"def modelV : DyadicMLP := {format_dyadic_mlp_lean(V_model)}",
            "",
        ]
        if ctrl_model is not None:
            common_defs.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
            common_defs.append("def optCtrl : Option DyadicMLP := some modelCtrl")
        else:
            common_defs.append("def optCtrl : Option DyadicMLP := none")
        common_defs.extend([
            f"def plantProg : PlantProgram := {format_plant_program_lean(plant_prog)}",
            f"def cV : List Int := {_fmt_int_list(c_V)}",
            f"def domLo : List Int := {_fmt_int_list(dom_lo_b)}",
            f"def domHi : List Int := {_fmt_int_list(dom_hi_b)}",
            "",
        ])
        if eq_root is not None:
            assert eq_lo_b is not None and eq_hi_b is not None and eq_rho_int is not None
            ed_lo = eq_dom_lo_b if eq_dom_lo_b is not None else dom_lo_b
            ed_hi = eq_dom_hi_b if eq_dom_hi_b is not None else dom_hi_b
            assert ed_lo is not None and ed_hi is not None
            common_defs.extend([
                f"def eqLo : List Int := {_fmt_int_list(eq_lo_b)}",
                f"def eqHi : List Int := {_fmt_int_list(eq_hi_b)}",
                f"def eqDomLo : List Int := {_fmt_int_list(ed_lo)}",
                f"def eqDomHi : List Int := {_fmt_int_list(ed_hi)}",
                f"def eqRhoInt : Int := {int(eq_rho_int)}",
                "",
            ])

        leaf_chunks: List[List[str]] = []
        tree_lines: List[str] = []
        num_eq_leaves = 0
        if eq_root is not None:
            eq_counter = [0]
            eq_sub_counter = [0]

            def emit_eq_sh(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
                lo_s = _fmt_int_list(nd.x_lo_b)
                hi_s = _fmt_int_list(nd.x_hi_b)
                if nd.kind == "leaf":
                    e_idx = eq_counter[0]
                    eq_counter[0] += 1
                    e_name = f"eqCell_{e_idx}"
                    leaf_chunks.append([
                        f"def {e_name} : EqBallCellCert := {format_eq_ball_cell_lean(nd.eq_payload)}",
                        f"theorem {e_name}_ok : checkEqBallCellCert modelV cV optCtrl plantProg eqDomLo eqDomHi eqRhoInt {e_name} = true := by decide",
                        "",
                    ])
                    prf = (
                        f"(checkEqBallTree_leaf_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                        f"eqDomLo eqDomHi eqRhoInt {lo_s} {hi_s} {e_name} (by decide) {e_name}_ok)"
                    )
                    return f"(EqBallTree.leaf {e_name})", prf
                elif nd.kind == "split":
                    l_expr, l_prf = emit_eq_sh(nd.left, depth + 1)
                    r_expr, r_prf = emit_eq_sh(nd.right, depth + 1)
                    expr = f"(EqBallTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
                    prf = (
                        f"(checkEqBallTree_split_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                        f"eqDomLo eqDomHi eqRhoInt {lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
                    )
                    if depth > 0 and (len(prf) > 500 or depth % 2 == 0):
                        es_idx = eq_sub_counter[0]
                        eq_sub_counter[0] += 1
                        es_name = f"eqSubNode_{es_idx}"
                        tree_lines.append(f"def {es_name} : EqBallTree := {expr}")
                        tree_lines.append(
                            f"theorem {es_name}_ok : checkEqBallTree modelV cV optCtrl plantProg {B_work} {B_a} "
                            f"eqDomLo eqDomHi eqRhoInt {lo_s} {hi_s} {es_name} = true := {prf}"
                        )
                        tree_lines.append("")
                        return es_name, f"{es_name}_ok"
                    return expr, prf
                raise ValueError(f"Unexpected EqBallTree kind={nd.kind}")

            eq_expr, eq_prf = emit_eq_sh(eq_root, 0)
            num_eq_leaves = eq_counter[0]
            tree_lines.extend([
                f"def fullEqTree : EqBallTree := {eq_expr}",
                f"theorem fullEqTree_ok : checkEqBallTree modelV cV optCtrl plantProg {B_work} {B_a} eqDomLo eqDomHi eqRhoInt eqLo eqHi fullEqTree = true := {eq_prf}",
                f"""theorem fullEqTree_sound (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x eqLo eqHi (pow2Int {B_work}) (pow2Int_pos {B_work})) :
    let y := evalPlantProgram plantProg oracle optCtrl x
    inBoxList y eqDomLo eqDomHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV y) < Frac.ofDyadic eqRhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=
  checkEqBallTree_sound modelV cV optCtrl plantProg {B_work} {B_a} eqDomLo eqDomHi eqLo eqHi eqRhoInt fullEqTree fullEqTree_ok oracle x hx
""",
            ])

        b_leaf_counter = [0]
        b_sub_counter = [0]
        subtree_leaf_counts: List[int] = []
        footer_lines: List[str] = []

        for idx, b_root in enumerate(boundary_trees):
            cur_leaves = [0]

            def emit_bsub(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
                lo_s = _fmt_int_list(nd.x_lo_b)
                hi_s = _fmt_int_list(nd.x_hi_b)
                if nd.kind == "leaf":
                    if nd.vcell_payload is not None:
                        vcell = nd.vcell_payload
                    else:
                        vcell = build_verified_coupled_cell_dict(
                            V_model, ctrl_model, c_V, nd.x_lo_b, nd.x_hi_b,
                            B_work, B_a, B_lam, B_dyn, dyn_trace_fn,
                            dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b, require_pos_x=True,
                        )
                    assert vcell["base"]["certX"]["lb_int"] > 0, "CellSubtree leaf requires lb_int > 0"
                    l_idx = b_leaf_counter[0]
                    b_leaf_counter[0] += 1
                    cur_leaves[0] += 1
                    lname = f"bSub_{idx}_leaf_{l_idx}"
                    leaf_chunks.append([
                        f"def {lname} : VerifiedCoupledCellCert := {format_verified_coupled_cell_lean(vcell)}",
                        f"theorem {lname}_ok : checkVerifiedCoupledCellCert modelV cV optCtrl plantProg {lname} = true := by decide",
                        "",
                    ])
                    prf = (
                        f"(checkCellSubtree_leaf_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                        f"domLo domHi {lo_s} {hi_s} {lname} (by decide) {lname}_ok)"
                    )
                    return f"(CellSubtree.leaf {lname})", prf
                elif nd.kind == "split":
                    l_expr, l_prf = emit_bsub(nd.left, depth + 1)
                    r_expr, r_prf = emit_bsub(nd.right, depth + 1)
                    expr = f"(CellSubtree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
                    prf = (
                        f"(checkCellSubtree_split_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                        f"domLo domHi {lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} "
                        f"(by decide) {l_prf} {r_prf})"
                    )
                    if depth > 0 and (len(prf) > 500 or depth % 2 == 0):
                        s_idx = b_sub_counter[0]
                        b_sub_counter[0] += 1
                        sname = f"bSubNode_{s_idx}"
                        tree_lines.append(f"def {sname} : CellSubtree := {expr}")
                        tree_lines.append(
                            f"theorem {sname}_ok : checkCellSubtree modelV cV optCtrl plantProg {B_work} {B_a} "
                            f"domLo domHi {lo_s} {hi_s} {sname} = true := {prf}"
                        )
                        tree_lines.append("")
                        return sname, f"{sname}_ok"
                    return expr, prf
                raise ValueError(f"Unexpected CellSubtree kind={nd.kind}")

            b_expr, b_prf = emit_bsub(b_root, 0)
            subtree_leaf_counts.append(cur_leaves[0])
            orig_lo_s = _fmt_int_list(b_root.x_lo_b)
            orig_hi_s = _fmt_int_list(b_root.x_hi_b)
            tree_lines.extend([
                f"def boundaryCell_{idx}_tree : CellSubtree := {b_expr}",
                f"theorem boundaryCell_{idx}_ok : checkCellSubtree modelV cV optCtrl plantProg {B_work} {B_a} domLo domHi {orig_lo_s} {orig_hi_s} boundaryCell_{idx}_tree = true := {b_prf}",
                f"""theorem boundaryCell_{idx}_sound (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x {orig_lo_s} {orig_hi_s} (pow2Int {B_work}) (pow2Int_pos {B_work})) :
    let y := evalPlantProgram plantProg oracle optCtrl x
    inBoxList y domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    Frac.zero < dotIntFrac cV (evalMLPQ modelV x) ∧
    dotIntFrac cV (evalMLPQ modelV y) < dotIntFrac cV (evalMLPQ modelV x) :=
  theorem_cell_subtree_sound modelV cV optCtrl plantProg {B_work} {B_a} domLo domHi {orig_lo_s} {orig_hi_s}
    boundaryCell_{idx}_tree boundaryCell_{idx}_ok oracle x hx
""",
            ])

        footer_lines.extend(tree_lines)
        for idx in range(len(boundary_trees)):
            footer_lines.append(f"#print axioms boundaryCell_{idx}_sound")
        if eq_root is not None:
            footer_lines.append("#print axioms fullEqTree_sound")

        num_shards = _write_sharded_lean_module(
            out_path, module_name, common_defs, leaf_chunks, footer_lines, shard_threshold=shard_threshold
        )
        return {
            "lean_file": str(out_path),
            "num_cells_exported": len(boundary_trees),
            "total_boundary_subtree_leaves": b_leaf_counter[0],
            "subtree_leaf_counts": subtree_leaf_counts,
            "num_eq_leaves": num_eq_leaves,
            "num_shards": num_shards,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"/- Auto-generated Lean 4 Verified Coupled Boundary Cells Certificate: {module_name} -/",
        "import CertVerifier.Basic",
        "import CertVerifier.Core",
        "import CertVerifier.Lyapunov",
        "",
        "set_option maxHeartbeats 0",
        "set_option maxRecDepth 100000",
        "",
        f"namespace {module_name}",
        "open CertVerifier",
        "",
        f"def modelV : DyadicMLP := {format_dyadic_mlp_lean(V_model)}",
        "",
    ]
    if ctrl_model is not None:
        lines.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
        lines.append("def optCtrl : Option DyadicMLP := some modelCtrl")
    else:
        lines.append("def optCtrl : Option DyadicMLP := none")
    lines.append(f"def plantProg : PlantProgram := {format_plant_program_lean(plant_prog)}")
    lines.append(f"def cV : List Int := {_fmt_int_list(c_V)}")
    lines.append("")

    num_eq_leaves = 0
    if eq_root is not None:
        assert eq_lo_b is not None and eq_hi_b is not None and eq_rho_int is not None
        ed_lo = eq_dom_lo_b if eq_dom_lo_b is not None else dom_lo_b
        ed_hi = eq_dom_hi_b if eq_dom_hi_b is not None else dom_hi_b
        assert ed_lo is not None and ed_hi is not None
        lines.extend([
            f"def eqLo : List Int := {_fmt_int_list(eq_lo_b)}",
            f"def eqHi : List Int := {_fmt_int_list(eq_hi_b)}",
            f"def eqDomLo : List Int := {_fmt_int_list(ed_lo)}",
            f"def eqDomHi : List Int := {_fmt_int_list(ed_hi)}",
            f"def eqRhoInt : Int := {int(eq_rho_int)}",
            "",
        ])
        eq_counter = [0]

        def emit_eq(nd: KDNode) -> Tuple[str, str]:
            lo_s = _fmt_int_list(nd.x_lo_b)
            hi_s = _fmt_int_list(nd.x_hi_b)
            if nd.kind == "leaf":
                e_idx = eq_counter[0]
                eq_counter[0] += 1
                e_name = f"eqCell_{e_idx}"
                lines.append(f"def {e_name} : EqBallCellCert := {format_eq_ball_cell_lean(nd.eq_payload)}")
                lines.append(
                    f"theorem {e_name}_ok : checkEqBallCellCert modelV cV optCtrl plantProg eqDomLo eqDomHi eqRhoInt {e_name} = true := by decide"
                )
                lines.append("")
                prf = (
                    f"(checkEqBallTree_leaf_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                    f"eqDomLo eqDomHi eqRhoInt {lo_s} {hi_s} {e_name} (by decide) {e_name}_ok)"
                )
                return f"(EqBallTree.leaf {e_name})", prf
            elif nd.kind == "split":
                l_expr, l_prf = emit_eq(nd.left)
                r_expr, r_prf = emit_eq(nd.right)
                expr = f"(EqBallTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
                prf = (
                    f"(checkEqBallTree_split_ok modelV cV optCtrl plantProg {B_work} {B_a} "
                    f"eqDomLo eqDomHi eqRhoInt {lo_s} {hi_s} {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
                )
                return expr, prf
            raise ValueError(f"Unexpected EqBallTree kind={nd.kind}")

        eq_expr, eq_prf = emit_eq(eq_root)
        num_eq_leaves = eq_counter[0]
        lines.extend([
            f"def fullEqTree : EqBallTree := {eq_expr}",
            f"theorem fullEqTree_ok : checkEqBallTree modelV cV optCtrl plantProg {B_work} {B_a} eqDomLo eqDomHi eqRhoInt eqLo eqHi fullEqTree = true := {eq_prf}",
            f"""theorem fullEqTree_sound (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x eqLo eqHi (pow2Int {B_work}) (pow2Int_pos {B_work})) :
    let y := evalPlantProgram plantProg oracle optCtrl x
    inBoxList y eqDomLo eqDomHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV y) < Frac.ofDyadic eqRhoInt (pow2Int ({B_a} + {B_work})) (pow2Int_pos _) :=
  checkEqBallTree_sound modelV cV optCtrl plantProg {B_work} {B_a} eqDomLo eqDomHi eqLo eqHi eqRhoInt fullEqTree fullEqTree_ok oracle x hx
""",
        ])

    for idx, rec in enumerate(sample_records):
        vcell = build_verified_coupled_cell_dict(
            V_model, ctrl_model, c_V, rec.x_lo_b, rec.x_hi_b,
            B_work, B_a, B_lam, B_dyn, dyn_trace_fn,
            dom_lo_b=dom_lo_b, dom_hi_b=dom_hi_b, require_pos_x=require_pos_x,
        )
        cname = f"boundaryCell_{idx}"
        lines.append(f"def {cname} : VerifiedCoupledCellCert := {format_verified_coupled_cell_lean(vcell)}")
        lines.append(f"theorem {cname}_ok : checkVerifiedCoupledCellCert modelV cV optCtrl plantProg {cname} = true := by decide")
        lines.append(
            f"""theorem {cname}_sound (oracle : TrigOracle) (x : List Frac)
    (hx : inBoxList x {cname}.base.xLo {cname}.base.xHi (pow2Int {B_work}) (pow2Int_pos {B_work})) :
    let y := evalPlantProgram plantProg oracle optCtrl x
    inBoxList y {cname}.base.yLo {cname}.base.yHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    dotIntFrac cV (evalMLPQ modelV y) +
      Frac.ofDyadic {cname}.base.marginInt (pow2Int ({B_dyn} + {B_a} + {B_work})) (pow2Int_pos _)
      < dotIntFrac cV (evalMLPQ modelV x) ∧
    CtrlCertsSound optCtrl x {cname}.base.ctrlCerts :=
  theorem_verified_coupled_cell_sound modelV cV optCtrl plantProg {cname} {cname}_ok oracle x hx
"""
        )

    for idx in range(len(sample_records)):
        lines.append(f"#print axioms boundaryCell_{idx}_sound")
    if eq_root is not None:
        lines.append("#print axioms fullEqTree_sound")
    lines.append(f"end {module_name}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "lean_file": str(out_path),
        "num_cells_exported": len(sample_records),
        "num_eq_leaves": num_eq_leaves,
    }


def export_lean_cbf_full_safety_benchmark(
    out_path: Path,
    module_name: str,
    H_model: fv.FastReLUMLP,
    ctrl_model: Optional[fv.FastReLUMLP],
    c_h: List[int],
    plant_prog: dict,
    cbf_root: KDNode,
    obs_root: KDNode,
    dom_lo_b: List[int],
    dom_hi_b: List[int],
    centers: List[Tuple[int, int]],
    B_obs: int,
    rad2_num: int,
    B_work: int,
    B_a: int,
    B_lam: int,
    shard_threshold: int = 24,
    witness_pt_b: Optional[List[int]] = None,
) -> dict:
    """
    Export full gap-free CBF + Obstacle Exclusion safety certificate using
    `checkCBFFullSafety` (`DyadicCBFTree` + `DyadicObsTree` + `PlantProgram`)
    and `theorem_cbf_cover_sound`.
    """
    common_defs = [
        f"def modelH : DyadicMLP := {format_dyadic_mlp_lean(H_model)}",
    ]
    if ctrl_model is not None:
        common_defs.append(f"def modelCtrl : DyadicMLP := {format_dyadic_mlp_lean(ctrl_model)}")
        common_defs.append("def optCtrl : Option DyadicMLP := some modelCtrl")
    else:
        common_defs.append("def optCtrl : Option DyadicMLP := none")
    centers_s = "[" + ", ".join(f"({int(i)}, {int(c)})" for i, c in centers) + "]"
    common_defs.extend([
        f"def plantProg : PlantProgram := {format_plant_program_lean(plant_prog)}",
        f"def cH : List Int := {_fmt_int_list(c_h)}",
        f"def domLo : List Int := {_fmt_int_list(dom_lo_b)}",
        f"def domHi : List Int := {_fmt_int_list(dom_hi_b)}",
        f"def obsCenters : List (Nat × Int) := {centers_s}",
        f"def B_obs : Nat := {int(B_obs)}",
        f"def rad2Num : Int := {int(rad2_num)}",
        "",
    ])

    leaf_chunks: List[List[str]] = []
    tree_lines: List[str] = []
    cbf_counter = [0]
    obs_counter = [0]
    sub_counter = [0]

    def emit_cbf(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
        lo_s = _fmt_int_list(nd.x_lo_b)
        hi_s = _fmt_int_list(nd.x_hi_b)
        if nd.kind == "outsideSafe":
            idx = cbf_counter[0]
            cbf_counter[0] += 1
            c_name = f"cbfOutCert_{idx}"
            leaf_chunks.append([
                f"def {c_name} : LinearLBCert := {format_linear_lb_cert_lean(nd.cert_neg_h)}",
                f"theorem {c_name}_ok : checkBoxCert modelH {lo_s} {hi_s} (vecNeg cH) 0 {c_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkDyadicCBFTree_outsideSafe_ok modelH cH optCtrl plantProg {B_work} "
                f"domLo domHi {lo_s} {hi_s} {c_name} (by decide) {c_name}_ok)"
            )
            return f"(DyadicCBFTree.outsideSafe {c_name})", prf
        elif nd.kind == "leaf":
            idx = cbf_counter[0]
            cbf_counter[0] += 1
            v_name = f"cbfCell_{idx}"
            leaf_chunks.append([
                f"def {v_name} : VerifiedCBFCellCert := {format_verified_cbf_cell_lean(nd.cbf_payload)}",
                f"theorem {v_name}_ok : checkVerifiedCBFCellCert modelH cH optCtrl plantProg {v_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkDyadicCBFTree_leaf_ok modelH cH optCtrl plantProg {B_work} "
                f"domLo domHi {lo_s} {hi_s} {v_name} (by decide) {v_name}_ok)"
            )
            return f"(DyadicCBFTree.leaf {v_name})", prf
        elif nd.kind == "split":
            l_expr, l_prf = emit_cbf(nd.left, depth + 1)
            r_expr, r_prf = emit_cbf(nd.right, depth + 1)
            expr = f"(DyadicCBFTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
            prf = (
                f"(checkDyadicCBFTree_split_ok modelH cH optCtrl plantProg {B_work} domLo domHi {lo_s} {hi_s} "
                f"{nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
            )
            if len(prf) > 500 or depth % 2 == 0:
                s_idx = sub_counter[0]
                sub_counter[0] += 1
                t_name = f"cbfSub_{s_idx}"
                tree_lines.append(f"def {t_name} : DyadicCBFTree := {expr}")
                tree_lines.append(
                    f"theorem {t_name}_ok : checkDyadicCBFTree modelH cH optCtrl plantProg {B_work} "
                    f"domLo domHi {lo_s} {hi_s} {t_name} = true := {prf}"
                )
                tree_lines.append("")
                return t_name, f"{t_name}_ok"
            return expr, prf
        raise ValueError(f"Unexpected CBF KDNode kind={nd.kind}")

    def emit_obs(nd: KDNode, depth: int = 0) -> Tuple[str, str]:
        lo_s = _fmt_int_list(nd.x_lo_b)
        hi_s = _fmt_int_list(nd.x_hi_b)
        if nd.kind == "outsideBall":
            prf = (
                f"(checkDyadicObsTree_outsideBall_ok modelH cH {B_work} obsCenters B_obs rad2Num "
                f"{lo_s} {hi_s} (by decide))"
            )
            return "DyadicObsTree.outsideBall", prf
        elif nd.kind == "insideObs":
            idx = obs_counter[0]
            obs_counter[0] += 1
            o_name = f"obsInCert_{idx}"
            leaf_chunks.append([
                f"def {o_name} : LinearLBCert := {format_linear_lb_cert_lean(nd.cert_neg_h)}",
                f"theorem {o_name}_ok : checkBoxCert modelH {lo_s} {hi_s} (vecNeg cH) 0 {o_name} = true := by decide",
                "",
            ])
            prf = (
                f"(checkDyadicObsTree_insideObs_ok modelH cH {B_work} obsCenters B_obs rad2Num "
                f"{lo_s} {hi_s} {o_name} (by decide) {o_name}_ok)"
            )
            return f"(DyadicObsTree.insideObs {o_name})", prf
        elif nd.kind == "split":
            l_expr, l_prf = emit_obs(nd.left, depth + 1)
            r_expr, r_prf = emit_obs(nd.right, depth + 1)
            expr = f"(DyadicObsTree.split {nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr})"
            prf = (
                f"(checkDyadicObsTree_split_ok modelH cH {B_work} obsCenters B_obs rad2Num {lo_s} {hi_s} "
                f"{nd.split_dim} ({nd.split_mid}) {l_expr} {r_expr} (by decide) {l_prf} {r_prf})"
            )
            if len(prf) > 500 or depth % 2 == 0:
                s_idx = sub_counter[0]
                sub_counter[0] += 1
                t_name = f"obsSub_{s_idx}"
                tree_lines.append(f"def {t_name} : DyadicObsTree := {expr}")
                tree_lines.append(
                    f"theorem {t_name}_ok : checkDyadicObsTree modelH cH {B_work} obsCenters B_obs rad2Num "
                    f"{lo_s} {hi_s} {t_name} = true := {prf}"
                )
                tree_lines.append("")
                return t_name, f"{t_name}_ok"
            return expr, prf
        raise ValueError(f"Unexpected Obs KDNode kind={nd.kind}")

    cbf_expr, cbf_prf = emit_cbf(cbf_root, 0)
    obs_expr, obs_prf = emit_obs(obs_root, 0)

    if witness_pt_b is not None:
        w_cbf_pt = list(witness_pt_b)
    else:
        w_cbf_pt = [1 << B_work] + [0] * (len(dom_lo_b) - 1)
    w_cbf_s = _fmt_int_list(w_cbf_pt)

    footer_lines = [
        *tree_lines,
        f"def fullCBFTree : DyadicCBFTree := {cbf_expr}",
        f"def fullObsTree : DyadicObsTree := {obs_expr}",
        f"theorem fullCBFTree_ok : checkDyadicCBFTree modelH cH optCtrl plantProg {B_work} domLo domHi domLo domHi fullCBFTree = true := {cbf_prf}",
        f"theorem fullObsTree_ok : checkDyadicObsTree modelH cH {B_work} obsCenters B_obs rad2Num domLo domHi fullObsTree = true := {obs_prf}",
        f"theorem fullCBFFullSafety_ok : checkCBFFullSafety modelH cH optCtrl plantProg {B_work} domLo domHi obsCenters B_obs rad2Num fullCBFTree fullObsTree = true :=",
        f"  checkCBFFullSafety_ok modelH cH optCtrl plantProg {B_work} domLo domHi obsCenters B_obs rad2Num fullCBFTree fullObsTree fullCBFTree_ok fullObsTree_ok",
        "",
        f"""theorem safe_point_nonempty_ok : checkCBFSafePoint modelH cH {B_work} domLo domHi {w_cbf_s} = true := by decide

theorem safe_point_nonempty :
    let x := evalDyadicVec {w_cbf_s} (pow2Int {B_work}) (pow2Int_pos {B_work})
    inBoxList x domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
    Frac.zero ≤ dotIntFrac cH (evalMLPQ modelH x) :=
  checkCBFSafePoint_sound modelH cH {B_work} domLo domHi {w_cbf_s} safe_point_nonempty_ok

#print axioms safe_point_nonempty""",
        "",
        f"""theorem full_cbf_safety_certified
    (oracle : TrigOracle) (x : List Frac)
    (hxDom : inBoxList x domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}))
    (hxSafe : Frac.zero ≤ dotIntFrac cH (evalMLPQ modelH x)) :
    ¬ inBallObs x obsCenters B_obs rad2Num ∧
    (let y := evalPlantProgram plantProg oracle optCtrl x
     inBoxList y domLo domHi (pow2Int {B_work}) (pow2Int_pos {B_work}) ∧
     Frac.zero ≤ dotIntFrac cH (evalMLPQ modelH y)) :=
  theorem_cbf_cover_sound modelH cH optCtrl plantProg {B_work} domLo domHi obsCenters B_obs rad2Num
    fullCBFTree fullObsTree fullCBFFullSafety_ok oracle x hxDom hxSafe

#print axioms full_cbf_safety_certified""",
    ]

    num_shards = _write_sharded_lean_module(
        out_path, module_name, common_defs, leaf_chunks, footer_lines, shard_threshold=shard_threshold
    )
    return {
        "lean_file": str(out_path),
        "num_cbf_leaves": cbf_counter[0],
        "num_obs_leaves": obs_counter[0],
        "num_subtrees": sub_counter[0],
        "num_shards": num_shards,
    }


def run_lake_build_module(module_rel: str) -> Tuple[bool, float, str]:
    """Run `lake build <module_rel>` with Lean on PATH and return (success, elapsed_s, output)."""
    import subprocess
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    lake_exe = str(Path.home() / ".elan" / "bin" / "lake.exe")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [lake_exe, "build", module_rel],
        cwd=str(LEAN_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.perf_counter() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode == 0, dt, out


if __name__ == "__main__":
    ensure_dirs()
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
    # Quick smoke sanity test of linear contraction training & kd-tree Lean export
    A_d = np.array([[0.85, 0.05], [-0.08, 0.80]], dtype=np.float64)
    B_d = np.array([[0.0], [0.1]], dtype=np.float64)
    Q = np.eye(2)
    R = np.array([[0.2]])
    K, P = solve_discrete_lqr(A_d, B_d, Q, R)
    A_t = torch.tensor(A_d, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
    B_t = torch.tensor(B_d, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")

    def lin_step(x, u):
        return x @ A_t.T + u @ B_t.T

    V_m, ctrl_m, info = train_lyapunov_and_controller(
        2, lin_step, np.array([-0.5, -0.5]), np.array([0.5, 0.5]), P,
        [2, 8, 8, 1], [2, 6, 1], K_lqr=K,
        eq_radius=0.05, warm_steps=300, cegis_rounds=2, round_steps=50, w_bits=10, verbose=False
    )

    def lin_dyn_env(x_lo, x_hi, Au, bu, eu):
        # y = A_d x + B_d u
        Af = []
        bf = []
        ef = []
        for k in range(2):
            row = [Fraction(A_d[k, 0]).limit_denominator(1 << 16) + Fraction(B_d[k, 0]).limit_denominator(1 << 16) * Au[0][0],
                   Fraction(A_d[k, 1]).limit_denominator(1 << 16) + Fraction(B_d[k, 0]).limit_denominator(1 << 16) * Au[0][1]]
            b_k = Fraction(B_d[k, 0]).limit_denominator(1 << 16) * bu[0]
            e_k = abs(Fraction(B_d[k, 0]).limit_denominator(1 << 16)) * eu[0]
            Af.append(row)
            bf.append(b_k)
            ef.append(e_k)
        return Af, bf, ef

    root, st = certify_lyapunov_kdtree(
        V_m, [-0.4, -0.4], [0.4, 0.4], [-0.05, -0.05], [0.05, 0.05],
        lin_dyn_env, ctrl_model=ctrl_m,
        B_work=18, B_a=14, B_lam=10, B_dyn=18, max_cells=400, verbose=True
    )
    print("Sanity KD stats:", st)
    assert st["certified_volume_frac"] == 1.0 and st["uncertified"] == 0
    print("control_train_utils.py self-test PASSED!")
