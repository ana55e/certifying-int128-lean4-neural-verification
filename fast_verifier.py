"""
fast_verifier.py

High-performance unified verification engine combining:
  - PyTorch (GPU/CPU) batched float CROWN & alpha-CROWN (bfloat16, float16, float32, float64)
  - Native C __int128 certifying backward verifier (fast_int_kernel.dll)
    with automatic BigInt fallback (_exact_int_verify_py_beta; independent reference in verifier_core.py)
  - IEEE-754 Outward-Rounded FP64 C baseline via fesetround (outward_fp64_kernel.dll)
  - Native C++ HiGHS sparse Triangle-LP baseline (scipy.optimize.linprog)
  - ONNX + VNNLIB exact parser for ACAS Xu / VNN-COMP benchmarks
  - Zero-trig exact rational Taylor + bilinear + reciprocal envelopes for coupled neural control

NOTE: Always execute with `py -3.10`.
"""

import ctypes
from fractions import Fraction
import math
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
from scipy import sparse
from scipy.optimize import linprog
import torch

import verifier_core as vc


# ---------------------------------------------------------------------------
# Load compiled C DLLs cleanly on Windows + MSYS2 MinGW64
# ---------------------------------------------------------------------------

_DIR = os.path.dirname(os.path.abspath(__file__))
if hasattr(os, "add_dll_directory"):
    for _cand in (r"C:\msys64\mingw64\bin", _DIR):
        if os.path.isdir(_cand):
            os.add_dll_directory(_cand)

_INT_DLL = ctypes.CDLL(os.path.join(_DIR, "fast_int_kernel.dll"))
_FP64_DLL = ctypes.CDLL(os.path.join(_DIR, "outward_fp64_kernel.dll"))

_c_i32_p = ctypes.POINTER(ctypes.c_int32)
_c_i64_p = ctypes.POINTER(ctypes.c_int64)
_c_u64_p = ctypes.POINTER(ctypes.c_uint64)
_c_dbl_p = ctypes.POINTER(ctypes.c_double)

_INT_DLL.int_verify_linear_bounds_beta_c.argtypes = [
    ctypes.c_int, _c_i32_p, _c_i64_p, _c_i32_p, _c_i64_p, _c_i32_p, _c_i32_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _c_i64_p, _c_i64_p, _c_i64_p,
    ctypes.c_int, _c_i64_p, ctypes.c_int, _c_i64_p, ctypes.c_int, _c_i32_p,
    ctypes.c_int, _c_i64_p, ctypes.c_int, _c_i64_p, ctypes.c_int,
    _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p,
    _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p,
    _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p,
]
_INT_DLL.int_verify_linear_bounds_beta_c.restype = ctypes.c_int

_INT_DLL.int_verify_batch_boxes_v2_c.argtypes = [
    ctypes.c_int, ctypes.c_int, _c_i32_p, _c_i64_p, _c_i32_p, _c_i64_p, _c_i32_p, _c_i32_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _c_i64_p, _c_i64_p, _c_i64_p, ctypes.c_int, _c_i64_p, ctypes.c_int,
    _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p,
    _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p, _c_i64_p, _c_u64_p,
    _c_i32_p,
]
_INT_DLL.int_verify_batch_boxes_v2_c.restype = ctypes.c_int

_INT_DLL.int_forward_eval_c.argtypes = [
    ctypes.c_int, _c_i32_p, _c_i64_p, _c_i32_p, _c_i64_p, _c_i32_p,
    ctypes.c_int, ctypes.c_int, _c_i64_p,
    _c_i64_p, _c_u64_p, _c_i32_p,
]
_INT_DLL.int_forward_eval_c.restype = ctypes.c_int

_FP64_DLL.test_rounding_modes_c.argtypes = []
_FP64_DLL.test_rounding_modes_c.restype = ctypes.c_int

_FP64_DLL.outward_fp64_crown_c.argtypes = [
    ctypes.c_int, _c_i32_p, _c_dbl_p, _c_i32_p, _c_dbl_p, _c_i32_p, _c_i32_p,
    _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ctypes.c_int, _c_dbl_p, ctypes.c_int, _c_i32_p,
    _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
]
_FP64_DLL.outward_fp64_crown_c.restype = ctypes.c_int

_FP64_DLL.outward_fp64_beta_crown_c.argtypes = [
    ctypes.c_int, _c_i32_p, _c_dbl_p, _c_i32_p, _c_dbl_p, _c_i32_p, _c_i32_p,
    _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ctypes.c_int, _c_dbl_p, ctypes.c_int, _c_i32_p, ctypes.c_int, _c_dbl_p,
    _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
]
_FP64_DLL.outward_fp64_beta_crown_c.restype = ctypes.c_int

_FP64_DLL.outward_fp64_batch_boxes_c.argtypes = [
    ctypes.c_int, ctypes.c_int, _c_i32_p, _c_dbl_p, _c_i32_p, _c_dbl_p, _c_i32_p, _c_i32_p,
    _c_dbl_p, _c_dbl_p, _c_dbl_p, ctypes.c_int, _c_dbl_p,
    _c_dbl_p, _c_dbl_p, _c_i32_p,
]
_FP64_DLL.outward_fp64_batch_boxes_c.restype = ctypes.c_int


def unpack_i128(hi: int, lo: int) -> int:
    return (int(hi) << 64) | int(lo)


# ---------------------------------------------------------------------------
# Fast Dyadic ReLU MLP Representation
# ---------------------------------------------------------------------------

class FastReLUMLP:
    """Dyadic ReLU MLP W = W_int / 2^w_bits, b = b_int / 2^w_bits with C & Torch caches."""

    def __init__(self, W_int_list, b_int_list, w_bits: int = 12):
        self.num_layers = len(W_int_list)
        self.num_hidden = self.num_layers - 1
        self.w_bits = w_bits
        self.D_w = 1 << w_bits

        self.W_int = [np.ascontiguousarray(w, dtype=np.int64) for w in W_int_list]
        self.b_int = [np.ascontiguousarray(b, dtype=np.int64) for b in b_int_list]
        self.dims = [int(self.W_int[0].shape[1])] + [int(w.shape[0]) for w in self.W_int]
        self.in_dim = self.dims[0]
        self.out_dim = self.dims[-1]
        self.total_hidden = sum(self.dims[1:-1])

        scale = math.ldexp(1.0, -w_bits)
        self.W_flt = [w.astype(np.float64) * scale for w in self.W_int]
        self.b_flt = [b.astype(np.float64) * scale for b in self.b_int]

        # Contiguous C flat buffers
        self.dims_c = np.ascontiguousarray(self.dims, dtype=np.int32)
        self.W_flat_i64 = np.ascontiguousarray(np.concatenate([w.ravel() for w in self.W_int]), dtype=np.int64)
        self.b_flat_i64 = np.ascontiguousarray(np.concatenate([b.ravel() for b in self.b_int]), dtype=np.int64)
        self.W_flat_f64 = np.ascontiguousarray(np.concatenate([w.ravel() for w in self.W_flt]), dtype=np.float64)
        self.b_flat_f64 = np.ascontiguousarray(np.concatenate([b.ravel() for b in self.b_flt]), dtype=np.float64)

        w_offs, b_offs, h_offs = [], [], []
        wo = bo = ho = 0
        for l_idx in range(self.num_layers):
            w_offs.append(wo)
            b_offs.append(bo)
            wo += self.W_int[l_idx].size
            bo += self.b_int[l_idx].size
            if l_idx < self.num_hidden:
                h_offs.append(ho)
                ho += self.dims[l_idx + 1]
        self.w_offsets_c = np.ascontiguousarray(w_offs, dtype=np.int32)
        self.b_offsets_c = np.ascontiguousarray(b_offs, dtype=np.int32)
        self.h_offsets_c = np.ascontiguousarray(h_offs if h_offs else [0], dtype=np.int32)

        self._torch_cache = {}
        self._vc_cache = None
        self.onnx_exact_meta = None

    @classmethod
    def from_floats(cls, W_list, b_list, w_bits: int = 12):
        D_w = 1 << w_bits
        W_int = [np.rint(np.asarray(W, dtype=np.float64) * D_w).astype(np.int64) for W in W_list]
        b_int = [np.rint(np.asarray(b, dtype=np.float64) * D_w).astype(np.int64) for b in b_list]
        return cls(W_int, b_int, w_bits=w_bits)

    @classmethod
    def from_verifier_core(cls, vc_model: vc.ReLUMLP):
        return cls(vc_model.W_int, vc_model.b_int, w_bits=vc_model.w_bits)

    @classmethod
    def from_torch_sequential(cls, net: torch.nn.Module, w_bits: int = 12):
        W_list, b_list = [], []
        for mod in net.modules():
            if isinstance(mod, torch.nn.Linear):
                W_list.append(mod.weight.detach().cpu().numpy().astype(np.float64))
                if mod.bias is not None:
                    b_list.append(mod.bias.detach().cpu().numpy().astype(np.float64))
                else:
                    b_list.append(np.zeros(mod.out_features, dtype=np.float64))
        return cls.from_floats(W_list, b_list, w_bits=w_bits)

    @classmethod
    def from_onnx(cls, onnx_path: str, w_bits: int = 24):
        """
        Parse ACAS Xu / standard MLP ONNX model, preserving EXACT rational FP32 weights,
        biases, and input-subtraction normalization so quantization residuals |W_onnx - W_q|
        can be soundly bounded in exact integer/rational arithmetic.
        """
        model = onnx.load(onnx_path)
        inits_raw = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in model.graph.initializer}

        avg_sub = None
        linear_layers = []  # [W (out, in), b (out,)]
        pending_W = None

        for node in model.graph.node:
            op = node.op_type
            if op == "Sub":
                rhs = node.input[1]
                if rhs in inits_raw:
                    avg_sub = inits_raw[rhs].reshape(-1).astype(np.float64)
            elif op in ("Flatten", "Reshape", "Relu"):
                continue
            elif op == "Gemm":
                attrs = {a.name: a for a in node.attribute}
                transB = attrs["transB"].i if "transB" in attrs else 0
                alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
                beta = attrs["beta"].f if "beta" in attrs else 1.0
                W = inits_raw[node.input[1]]
                if transB == 0:
                    W = W.T
                W = W * alpha
                b = inits_raw[node.input[2]].reshape(-1) * beta if len(node.input) > 2 else np.zeros(W.shape[0])
                linear_layers.append([W.copy(), b.copy()])
            elif op == "MatMul":
                W = inits_raw[node.input[1]]
                pending_W = W.T.copy()
            elif op == "Add":
                b_name = node.input[1] if node.input[1] in inits_raw else node.input[0]
                b = inits_raw[b_name].reshape(-1).copy()
                if pending_W is None:
                    raise ValueError(f"Unexpected Add node {node.name} without preceding MatMul")
                linear_layers.append([pending_W, b])
                pending_W = None
            else:
                raise ValueError(f"Unsupported ONNX op_type '{op}' in {onnx_path}")

        if pending_W is not None:
            linear_layers.append([pending_W, np.zeros(pending_W.shape[0], dtype=np.float64)])

        W_list = [layer[0] for layer in linear_layers]
        b_list = [layer[1].copy() for layer in linear_layers]

        # Exact rational representation of true ONNX network (incorporating avg_sub cleanly)
        W_exact_raw = [[float(v) for v in row] for row in W_list[0]]
        b_exact0 = []
        if avg_sub is not None:
            avg_f = [Fraction(float(v)) for v in avg_sub]
            for i in range(W_list[0].shape[0]):
                bf_i = Fraction(float(b_list[0][i])) - sum(Fraction(float(W_list[0][i, j])) * avg_f[j] for j in range(W_list[0].shape[1]))
                b_exact0.append(bf_i)
            b_list[0] = b_list[0] - W_list[0] @ avg_sub
        else:
            b_exact0 = [Fraction(float(v)) for v in b_list[0]]

        obj = cls.from_floats(W_list, b_list, w_bits=w_bits)

        # Store sound exact dyadic upper bounds on |W_onnx - W_q| and |b_onnx - b_q| at scale 2^(-err_bits)
        err_bits = 44
        D_e = 1 << err_bits
        D_w = 1 << w_bits
        dW_abs_f64 = []
        db_abs_f64 = []
        W_abs_exact_f64 = []
        dW_ceil_int = []
        db_ceil_int = []
        W_abs_ceil_int = []
        for l_idx in range(obj.num_layers):
            Wl = W_list[l_idx]
            bl = b_list[l_idx]
            Wi = obj.W_int[l_idx]
            bi = obj.b_int[l_idx]
            rows, cols = Wl.shape
            dw_r, wa_r = [], []
            dw_flt = np.zeros_like(Wl, dtype=np.float64)
            wa_flt = np.zeros_like(Wl, dtype=np.float64)
            db_r = []
            db_flt = np.zeros_like(bl, dtype=np.float64)
            for i in range(rows):
                r_dw, r_wa = [], []
                for j in range(cols):
                    wf = Fraction(float(Wl[i, j]))
                    wq = Fraction(int(Wi[i, j]), D_w)
                    diff = abs(wf - wq)
                    aw = abs(wf)
                    # Ceiling to 2^(-err_bits)
                    dw_c = (diff.numerator * D_e + diff.denominator - 1) // diff.denominator
                    wa_c = (aw.numerator * D_e + aw.denominator - 1) // aw.denominator
                    r_dw.append(dw_c)
                    r_wa.append(wa_c)
                    dw_flt[i, j] = math.ldexp(dw_c, -err_bits)
                    wa_flt[i, j] = math.ldexp(wa_c, -err_bits)
                dw_r.append(r_dw)
                wa_r.append(r_wa)

                bf = b_exact0[i] if l_idx == 0 else Fraction(float(bl[i]))
                bq = Fraction(int(bi[i]), D_w)
                bdiff = abs(bf - bq)
                db_c = (bdiff.numerator * D_e + bdiff.denominator - 1) // bdiff.denominator
                db_r.append(db_c)
                db_flt[i] = math.ldexp(db_c, -err_bits)
            dW_ceil_int.append(dw_r)
            W_abs_ceil_int.append(wa_r)
            db_ceil_int.append(db_r)
            dW_abs_f64.append(dw_flt)
            W_abs_exact_f64.append(wa_flt)
            db_abs_f64.append(db_flt)

        obj.onnx_exact_meta = {
            "raw_W_list": W_list,
            "raw_b_list": [layer[1].copy() for layer in linear_layers],
            "avg_sub": avg_sub,
            "err_bits": err_bits,
            "dW_abs_f64": dW_abs_f64,
            "db_abs_f64": db_abs_f64,
            "W_abs_exact_f64": W_abs_exact_f64,
            "dW_ceil_int": dW_ceil_int,
            "db_ceil_int": db_ceil_int,
            "W_abs_ceil_int": W_abs_ceil_int,
        }
        return obj

    def eval_onnx_exact_f32(self, x_np: np.ndarray) -> np.ndarray:
        """Evaluate original FP32 ONNX graph directly (matches onnxruntime FP32 semantics)."""
        meta = self.onnx_exact_meta
        assert meta is not None, "Model was not loaded via FastReLUMLP.from_onnx"
        h = np.asarray(x_np, dtype=np.float32)
        if meta["avg_sub"] is not None:
            h = h - meta["avg_sub"].astype(np.float32)
        for l_idx in range(self.num_layers):
            h = h @ meta["raw_W_list"][l_idx].astype(np.float32).T + meta["raw_b_list"][l_idx].astype(np.float32)
            if l_idx < self.num_hidden:
                h = np.maximum(np.float32(0.0), h)
        return h

    def eval_onnx_exact_f64(self, x_np: np.ndarray) -> np.ndarray:
        """Evaluate original unquantized ONNX weights in float64."""
        meta = self.onnx_exact_meta
        assert meta is not None, "Model was not loaded via FastReLUMLP.from_onnx"
        h = np.asarray(x_np, dtype=np.float64)
        if meta["avg_sub"] is not None:
            h = h - meta["avg_sub"]
        for l_idx in range(self.num_layers):
            h = h @ meta["raw_W_list"][l_idx].T + meta["raw_b_list"][l_idx]
            if l_idx < self.num_hidden:
                h = np.maximum(0.0, h)
        return h

    def eval_onnx_exact_rational(self, x_fracs: Sequence[Fraction]) -> List[Fraction]:
        """Evaluate original ONNX weights & input-mean subtraction in exact Python Fraction arithmetic."""
        meta = self.onnx_exact_meta
        assert meta is not None, "Model was not loaded via FastReLUMLP.from_onnx"
        h = [Fraction(v) for v in x_fracs]
        if meta["avg_sub"] is not None:
            h = [h[j] - Fraction(float(meta["avg_sub"][j])) for j in range(len(h))]
        for l_idx in range(self.num_layers):
            W = meta["raw_W_list"][l_idx]
            b = meta["raw_b_list"][l_idx]
            rows, cols = W.shape
            nxt: List[Fraction] = []
            for i in range(rows):
                s = Fraction(float(b[i]))
                for j in range(cols):
                    s += Fraction(float(W[i, j])) * h[j]
                if l_idx < self.num_hidden and s < 0:
                    s = Fraction(0)
                nxt.append(s)
            h = nxt
        return h

    def to_verifier_core(self) -> vc.ReLUMLP:
        if self._vc_cache is None:
            self._vc_cache = vc.ReLUMLP(
                [w.tolist() for w in self.W_int],
                [b.tolist() for b in self.b_int],
                w_bits=self.w_bits,
            )
        return self._vc_cache

    def to_torch(self, device: str = "cpu", dtype: torch.dtype = torch.float32):
        key = (str(device), dtype)
        if key not in self._torch_cache:
            Ws = [torch.tensor(w, device=device, dtype=dtype) for w in self.W_flt]
            bs = [torch.tensor(b, device=device, dtype=dtype) for b in self.b_flt]
            self._torch_cache[key] = (Ws, bs)
        return self._torch_cache[key]

    def eval_float(self, x_np: np.ndarray) -> np.ndarray:
        """Vectorized float64 forward evaluation for shape (..., in_dim)."""
        h = np.asarray(x_np, dtype=np.float64)
        for l_idx in range(self.num_layers):
            h = h @ self.W_flt[l_idx].T + self.b_flt[l_idx]
            if l_idx < self.num_hidden:
                h = np.maximum(0.0, h)
        return h

    def eval_exact_int(self, x_int, x_bits: int = 0) -> Tuple[List[int], int]:
        """Exact integer forward evaluation using C __int128 with Python BigInt fallback."""
        x_arr = np.ascontiguousarray(x_int, dtype=np.int64)
        out_hi = np.zeros(self.out_dim, dtype=np.int64)
        out_lo = np.zeros(self.out_dim, dtype=np.uint64)
        scale_c = ctypes.c_int(0)
        rc = _INT_DLL.int_forward_eval_c(
            self.num_layers,
            self.dims_c.ctypes.data_as(_c_i32_p),
            self.W_flat_i64.ctypes.data_as(_c_i64_p),
            self.w_offsets_c.ctypes.data_as(_c_i32_p),
            self.b_flat_i64.ctypes.data_as(_c_i64_p),
            self.b_offsets_c.ctypes.data_as(_c_i32_p),
            self.w_bits,
            int(x_bits),
            x_arr.ctypes.data_as(_c_i64_p),
            out_hi.ctypes.data_as(_c_i64_p),
            out_lo.ctypes.data_as(_c_u64_p),
            ctypes.byref(scale_c),
        )
        if rc == 0:
            vals = [unpack_i128(out_hi[i], out_lo[i]) for i in range(self.out_dim)]
            return vals, scale_c.value
        # Overflow fallback to pure Python BigInt
        return self.to_verifier_core().eval_exact_int([int(v) for v in x_int], x_bits=int(x_bits))


def eval_exact_int_with_xbits(model: FastReLUMLP, x_int, x_bits: int) -> Tuple[List[int], int]:
    x_arr = np.ascontiguousarray(x_int, dtype=np.int64)
    out_hi = np.zeros(model.out_dim, dtype=np.int64)
    out_lo = np.zeros(model.out_dim, dtype=np.uint64)
    scale_c = ctypes.c_int(0)
    rc = _INT_DLL.int_forward_eval_c(
        model.num_layers,
        model.dims_c.ctypes.data_as(_c_i32_p),
        model.W_flat_i64.ctypes.data_as(_c_i64_p),
        model.w_offsets_c.ctypes.data_as(_c_i32_p),
        model.b_flat_i64.ctypes.data_as(_c_i64_p),
        model.b_offsets_c.ctypes.data_as(_c_i32_p),
        model.w_bits,
        x_bits,
        x_arr.ctypes.data_as(_c_i64_p),
        out_hi.ctypes.data_as(_c_i64_p),
        out_lo.ctypes.data_as(_c_u64_p),
        ctypes.byref(scale_c),
    )
    if rc == 0:
        return [unpack_i128(out_hi[i], out_lo[i]) for i in range(model.out_dim)], scale_c.value
    return model.to_verifier_core().eval_exact_int([int(v) for v in x_int], x_bits=x_bits)


# ---------------------------------------------------------------------------
# Fast Pure-Integer C __int128 Verifier (+ Single & Batch Modes)
# ---------------------------------------------------------------------------

def _flatten_kappa(model: FastReLUMLP, alphas, B_lam: int) -> Optional[np.ndarray]:
    if alphas is None or model.total_hidden == 0:
        return None
    D_lam = 1 << B_lam
    parts = []
    for l_idx in range(model.num_hidden):
        arr = np.rint(np.clip(np.asarray(alphas[l_idx], dtype=np.float64), 0.0, 1.0) * D_lam).astype(np.int64)
        parts.append(arr)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.int64)


def _flatten_beta(model: FastReLUMLP, betas, B_a: int) -> Optional[np.ndarray]:
    if betas is None or model.total_hidden == 0:
        return None
    D_a = float(1 << B_a)
    parts = []
    for l_idx in range(model.num_hidden):
        arr = np.floor(np.maximum(0.0, np.asarray(betas[l_idx], dtype=np.float64)) * D_a)
        arr = np.clip(arr, 0.0, float((1 << 60) - 1)).astype(np.int64)
        parts.append(arr)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.int64)


def _flatten_split(model: FastReLUMLP, split_state: Optional[dict]) -> Optional[np.ndarray]:
    if not split_state or model.total_hidden == 0:
        return None
    arr = np.full(model.total_hidden, -1, dtype=np.int32)
    h_offs = model.h_offsets_c
    for (l_idx, i), val in split_state.items():
        if 0 <= l_idx < model.num_hidden:
            arr[h_offs[l_idx] + i] = int(val)
    return arr


def _exact_int_verify_py_beta(
    model: FastReLUMLP,
    x_lo_int: List[int],
    x_hi_int: List[int],
    x_bits: int,
    target_c_int: List[int],
    alphas_float=None,
    alphas_upper_float=None,
    split_state=None,
    betas_float=None,
    betas_upper_float=None,
    B_work: int = 30,
    B_a: int = 28,
    B_lam: int = 20,
    compute_upper: bool = False,
) -> dict:
    """
    Arbitrary-precision Python BigInt exact integer verifier supporting beta-CROWN split multipliers
    and infeasible split detection (`infeasible = True`). Leaves `verifier_core.py` untouched!
    """
    D_w = 1 << model.w_bits
    shift_x = B_work - x_bits
    B_shift_w = B_work - model.w_bits
    D_a = 1 << B_a
    D_lam = 1 << B_lam
    x_lo_b = [int(v) << shift_x for v in x_lo_int]
    x_hi_b = [int(v) << shift_x for v in x_hi_int]
    if any(a > b for a, b in zip(x_lo_b, x_hi_b)):
        raise ValueError("Inverted root input box: x_lo > x_hi")

    def shift_val(v: int, sh: int) -> int:
        return (v << sh) if sh >= 0 else (v >> (-sh))

    def bwd_core(L_sub, l_b, u_b, t_c, alphas, betas):
        num_h = L_sub - 1
        last_l = L_sub - 1
        A = [int(c) * D_a for c in t_c]
        W_last = model.W_int[last_l]
        b_last = model.b_int[last_l]
        d_int = shift_val(sum(A[i] * int(b_last[i]) for i in range(len(b_last))), B_shift_w)
        bufB = [0] * model.dims[last_l]
        for j in range(model.dims[last_l]):
            S_j = sum(A[i] * int(W_last[i, j]) for i in range(len(t_c)) if A[i] != 0)
            a_j = S_j // D_w
            r_j = S_j - a_j * D_w
            bufB[j] = a_j
            if r_j != 0:
                prev_lj = max(0, l_b[num_h - 1][j]) if num_h > 0 else x_lo_b[j]
                d_int += (r_j * prev_lj) // D_w
        bufA = list(bufB)

        for l_idx in range(num_h - 1, -1, -1):
            ls, us = l_b[l_idx], u_b[l_idx]
            m = model.dims[l_idx + 1]
            bufB = [0] * m
            for i in range(m):
                ai = bufA[i]
                li, ui = ls[i], us[i]
                st = split_state.get((l_idx, i), -1) if split_state else -1
                bi = 0
                if betas is not None and st in (0, 1):
                    bv = float(betas[l_idx][i])
                    if bv > 0.0:
                        bi = int(math.floor(bv * D_a))
                if st == 1:
                    bufB[i] = ai - bi
                elif st == 0:
                    bufB[i] = bi
                elif ai == 0:
                    bufB[i] = 0
                elif li >= 0:
                    bufB[i] = ai
                elif ui <= 0:
                    bufB[i] = 0
                elif ai > 0:
                    if alphas is not None:
                        kap = int(round(min(1.0, max(0.0, float(alphas[l_idx][i]))) * D_lam))
                    else:
                        kap = D_lam if ui >= -li else 0
                    p = ai * kap
                    a_t = p // D_lam
                    rem = p - a_t * D_lam
                    bufB[i] = a_t
                    if rem != 0:
                        d_int += (rem * li) // D_lam
                else:
                    abs_a = -ai
                    denom = ui - li
                    kap = (ui * D_lam) // denom if denom > 0 else (D_lam // 2)
                    kap = max(0, min(D_lam, kap))
                    q = (abs_a * kap) // D_lam
                    bufB[i] = -q
                    exc = max((-q) * li, (abs_a - q) * ui)
                    d_int -= exc

            W_l = model.W_int[l_idx]
            b_l = model.b_int[l_idx]
            bacc = sum(bufB[i] * int(b_l[i]) for i in range(m) if bufB[i] != 0)
            d_int += shift_val(bacc, B_shift_w)
            d_in = model.dims[l_idx]
            nextA = [0] * d_in
            for j in range(d_in):
                S_j = sum(bufB[i] * int(W_l[i, j]) for i in range(m) if bufB[i] != 0)
                a_j = S_j // D_w
                r_j = S_j - a_j * D_w
                nextA[j] = a_j
                if r_j != 0:
                    prev_lj = max(0, l_b[l_idx - 1][j]) if l_idx > 0 else x_lo_b[j]
                    d_int += (r_j * prev_lj) // D_w
            bufA = nextA

        lb_int = d_int + sum(bufA[j] * (x_lo_b[j] if bufA[j] >= 0 else x_hi_b[j]) for j in range(model.in_dim))
        return lb_int, d_int, bufA

    # 1. Pure integer IBP
    cur_l, cur_u = list(x_lo_b), list(x_hi_b)
    ibp_l, ibp_u = [], []
    for l_idx in range(model.num_hidden):
        W_l, b_l = model.W_int[l_idx], model.b_int[l_idx]
        m, d_in = W_l.shape
        lo_list, hi_list = [], []
        for i in range(m):
            b_sc = shift_val(int(b_l[i]), B_shift_w)
            lo_num = sum(int(W_l[i, j]) * (cur_l[j] if W_l[i, j] >= 0 else cur_u[j]) for j in range(d_in))
            hi_num = sum(int(W_l[i, j]) * (cur_u[j] if W_l[i, j] >= 0 else cur_l[j]) for j in range(d_in))
            lo_i = (lo_num // D_w) + b_sc
            hi_i = -((-hi_num) // D_w) + b_sc
            st = split_state.get((l_idx, i), -1) if split_state else -1
            if st == 1 and lo_i < 0:
                lo_i = 0
            if st == 0 and hi_i > 0:
                hi_i = 0
            if hi_i < lo_i:
                return {"infeasible": True, "lb_int": 1 << 120, "lb_float": 1e30, "certified_gt0": True, "used_fallback": True}
            lo_list.append(lo_i)
            hi_list.append(hi_i)
        ibp_l.append(lo_list)
        ibp_u.append(hi_list)
        cur_l = [max(0, v) for v in lo_list]
        cur_u = [max(0, v) for v in hi_list]

    # 2. Progressive pre-activations
    l_b, u_b = [], []
    if model.num_hidden > 0:
        l_b.append(list(ibp_l[0]))
        u_b.append(list(ibp_u[0]))
    for l_idx in range(1, model.num_hidden):
        m = model.dims[l_idx + 1]
        ls, us = [], []
        for i in range(m):
            uc = [1 if k == i else 0 for k in range(m)]
            lb_big, _, _ = bwd_core(l_idx + 1, l_b, u_b, uc, None, None)
            uc_n = [-1 if k == i else 0 for k in range(m)]
            neg_ub_big, _, _ = bwd_core(l_idx + 1, l_b, u_b, uc_n, None, None)
            lo_f = max(ibp_l[l_idx][i], lb_big // D_a)
            hi_f = min(ibp_u[l_idx][i], -((neg_ub_big) // D_a))
            st = split_state.get((l_idx, i), -1) if split_state else -1
            if st == 1 and lo_f < 0:
                lo_f = 0
            if st == 0 and hi_f > 0:
                hi_f = 0
            if hi_f < lo_f:
                return {"infeasible": True, "lb_int": 1 << 120, "lb_float": 1e30, "certified_gt0": True, "used_fallback": True}
            ls.append(lo_f)
            us.append(hi_f)
        l_b.append(ls)
        u_b.append(us)

    lb_int, d_lo, A_lo = bwd_core(model.num_layers, l_b, u_b, target_c_int, alphas_float, betas_float)
    tot_b = B_a + B_work
    res = {
        "infeasible": False,
        "lb_int": int(lb_int),
        "lb_float": math.ldexp(int(lb_int), -tot_b),
        "A_lo_int": [int(v) for v in A_lo],
        "d_lo_int": int(d_lo),
        "B_work": B_work,
        "B_a": B_a,
        "B_lam": B_lam,
        "total_bits": tot_b,
        "certified_gt0": lb_int > 0,
        "used_fallback": True,
        "l_b_int": l_b,
        "u_b_int": u_b,
        "x_lo_b": x_lo_b,
        "x_hi_b": x_hi_b,
    }
    if compute_upper:
        ub_neg, d_neg, A_neg = bwd_core(
            model.num_layers, l_b, u_b, [-int(c) for c in target_c_int], alphas_upper_float, betas_upper_float
        )
        res["ub_int"] = int(-ub_neg)
        res["ub_float"] = math.ldexp(int(-ub_neg), -tot_b)
        res["A_hi_int"] = [int(-v) for v in A_neg]
        res["d_hi_int"] = int(-d_neg)
    return res


def exact_int_verify_fast(
    model: FastReLUMLP,
    x_lo_int,
    x_hi_int,
    x_bits: int,
    target_c_int,
    alphas_float=None,
    alphas_upper_float=None,
    split_state=None,
    betas_float=None,
    betas_upper_float=None,
    B_work: int = 30,
    B_a: int = 28,
    B_lam: int = 20,
    compute_upper: bool = False,
    return_preact: bool = False,
) -> dict:
    """
    Fast __int128 C verifier matching exact integer CROWN & beta-CROWN bit-for-bit,
    detecting infeasible ReLU split branches (`infeasible = True`, `rc = 1`) and
    automatically falling back to arbitrary-precision Python BigInt on overflow (`rc == -2`).
    """
    assert B_work >= x_bits and B_work >= model.w_bits
    x_lo_py = [int(v) for v in x_lo_int]
    x_hi_py = [int(v) for v in x_hi_int]
    c_py = [int(v) for v in target_c_int]

    i64_lim = (1 << 62) - 1
    if (
        any(abs(v) > i64_lim for v in x_lo_py)
        or any(abs(v) > i64_lim for v in x_hi_py)
        or any(abs(v) > i64_lim for v in c_py)
    ):
        return _exact_int_verify_py_beta(
            model, x_lo_py, x_hi_py, x_bits, c_py,
            alphas_float=alphas_float, alphas_upper_float=alphas_upper_float,
            split_state=split_state, betas_float=betas_float, betas_upper_float=betas_upper_float,
            B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=compute_upper,
        )

    x_lo_arr = np.ascontiguousarray(x_lo_py, dtype=np.int64)
    x_hi_arr = np.ascontiguousarray(x_hi_py, dtype=np.int64)
    c_arr = np.ascontiguousarray(c_py, dtype=np.int64)

    kap_lo = _flatten_kappa(model, alphas_float, B_lam)
    kap_hi = _flatten_kappa(model, alphas_upper_float, B_lam) if compute_upper else None
    sp_arr = _flatten_split(model, split_state)
    beta_lo = _flatten_beta(model, betas_float, B_a) if split_state and betas_float is not None else None
    beta_hi = _flatten_beta(model, betas_upper_float, B_a) if (compute_upper and split_state and betas_upper_float is not None) else None

    out_lb_hi = ctypes.c_int64(0)
    out_lb_lo = ctypes.c_uint64(0)
    out_d_lo_hi = ctypes.c_int64(0)
    out_d_lo_lo = ctypes.c_uint64(0)
    out_A_lo_hi = np.zeros(model.in_dim, dtype=np.int64)
    out_A_lo_lo = np.zeros(model.in_dim, dtype=np.uint64)

    out_ub_hi = ctypes.c_int64(0)
    out_ub_lo = ctypes.c_uint64(0)
    out_d_hi_hi = ctypes.c_int64(0)
    out_d_hi_lo = ctypes.c_uint64(0)
    out_A_hi_hi = np.zeros(model.in_dim, dtype=np.int64)
    out_A_hi_lo = np.zeros(model.in_dim, dtype=np.uint64)

    pre_lo_hi = np.zeros(model.total_hidden, dtype=np.int64) if return_preact and model.total_hidden > 0 else None
    pre_lo_lo = np.zeros(model.total_hidden, dtype=np.uint64) if return_preact and model.total_hidden > 0 else None
    pre_ub_hi = np.zeros(model.total_hidden, dtype=np.int64) if return_preact and model.total_hidden > 0 else None
    pre_ub_lo = np.zeros(model.total_hidden, dtype=np.uint64) if return_preact and model.total_hidden > 0 else None

    rc = _INT_DLL.int_verify_linear_bounds_beta_c(
        model.num_layers,
        model.dims_c.ctypes.data_as(_c_i32_p),
        model.W_flat_i64.ctypes.data_as(_c_i64_p),
        model.w_offsets_c.ctypes.data_as(_c_i32_p),
        model.b_flat_i64.ctypes.data_as(_c_i64_p),
        model.b_offsets_c.ctypes.data_as(_c_i32_p),
        model.h_offsets_c.ctypes.data_as(_c_i32_p),
        model.w_bits, x_bits, B_work, B_a, B_lam,
        x_lo_arr.ctypes.data_as(_c_i64_p),
        x_hi_arr.ctypes.data_as(_c_i64_p),
        c_arr.ctypes.data_as(_c_i64_p),
        1 if kap_lo is not None else 0,
        kap_lo.ctypes.data_as(_c_i64_p) if kap_lo is not None else None,
        1 if kap_hi is not None else 0,
        kap_hi.ctypes.data_as(_c_i64_p) if kap_hi is not None else None,
        1 if sp_arr is not None else 0,
        sp_arr.ctypes.data_as(_c_i32_p) if sp_arr is not None else None,
        1 if beta_lo is not None else 0,
        beta_lo.ctypes.data_as(_c_i64_p) if beta_lo is not None else None,
        1 if beta_hi is not None else 0,
        beta_hi.ctypes.data_as(_c_i64_p) if beta_hi is not None else None,
        1 if compute_upper else 0,
        ctypes.byref(out_lb_hi), ctypes.byref(out_lb_lo),
        ctypes.byref(out_d_lo_hi), ctypes.byref(out_d_lo_lo),
        out_A_lo_hi.ctypes.data_as(_c_i64_p), out_A_lo_lo.ctypes.data_as(_c_u64_p),
        ctypes.byref(out_ub_hi) if compute_upper else None,
        ctypes.byref(out_ub_lo) if compute_upper else None,
        ctypes.byref(out_d_hi_hi) if compute_upper else None,
        ctypes.byref(out_d_hi_lo) if compute_upper else None,
        out_A_hi_hi.ctypes.data_as(_c_i64_p) if compute_upper else None,
        out_A_hi_lo.ctypes.data_as(_c_u64_p) if compute_upper else None,
        pre_lo_hi.ctypes.data_as(_c_i64_p) if pre_lo_hi is not None else None,
        pre_lo_lo.ctypes.data_as(_c_u64_p) if pre_lo_lo is not None else None,
        pre_ub_hi.ctypes.data_as(_c_i64_p) if pre_ub_hi is not None else None,
        pre_ub_lo.ctypes.data_as(_c_u64_p) if pre_ub_lo is not None else None,
    )

    total_bits = B_a + B_work
    if rc == -3:
        raise MemoryError("int_verify_linear_bounds_beta_c OOM")
    if rc == -1:
        raise ValueError("int_verify_linear_bounds_beta_c invalid arguments or inverted root box (x_lo > x_hi)")
    if rc == 1:
        return {
            "infeasible": True,
            "lb_int": 1 << 120,
            "lb_float": 1e30,
            "A_lo_int": [0] * model.in_dim,
            "d_lo_int": 0,
            "B_work": B_work,
            "B_a": B_a,
            "B_lam": B_lam,
            "total_bits": total_bits,
            "certified_gt0": True,
            "used_fallback": False,
        }

    if rc == 0:
        lb_int = unpack_i128(out_lb_hi.value, out_lb_lo.value)
        d_lo_int = unpack_i128(out_d_lo_hi.value, out_d_lo_lo.value)
        A_lo_int = [unpack_i128(out_A_lo_hi[j], out_A_lo_lo[j]) for j in range(model.in_dim)]
        res = {
            "infeasible": False,
            "lb_int": lb_int,
            "lb_float": math.ldexp(lb_int, -total_bits),
            "A_lo_int": A_lo_int,
            "d_lo_int": d_lo_int,
            "B_work": B_work,
            "B_a": B_a,
            "B_lam": B_lam,
            "total_bits": total_bits,
            "certified_gt0": lb_int > 0,
            "used_fallback": False,
        }
        if compute_upper:
            ub_int = unpack_i128(out_ub_hi.value, out_ub_lo.value)
            d_hi_int = unpack_i128(out_d_hi_hi.value, out_d_hi_lo.value)
            A_hi_int = [unpack_i128(out_A_hi_hi[j], out_A_hi_lo[j]) for j in range(model.in_dim)]
            res["ub_int"] = ub_int
            res["ub_float"] = math.ldexp(ub_int, -total_bits)
            res["A_hi_int"] = A_hi_int
            res["d_hi_int"] = d_hi_int
        if return_preact and model.total_hidden > 0:
            l_b, u_b = [], []
            off = 0
            for l_idx in range(model.num_hidden):
                m = model.dims[l_idx + 1]
                l_b.append([unpack_i128(pre_lo_hi[off + i], pre_lo_lo[off + i]) for i in range(m)])
                u_b.append([unpack_i128(pre_ub_hi[off + i], pre_ub_lo[off + i]) for i in range(m)])
                off += m
            res["l_b_int"] = l_b
            res["u_b_int"] = u_b
            res["x_lo_b"] = [int(v) << (B_work - x_bits) for v in x_lo_py]
            res["x_hi_b"] = [int(v) << (B_work - x_bits) for v in x_hi_py]
        return res

    # Safe Python arbitrary-precision BigInt fallback (100% sound on overflow!)
    return _exact_int_verify_py_beta(
        model, x_lo_py, x_hi_py, x_bits, c_py,
        alphas_float=alphas_float, alphas_upper_float=alphas_upper_float,
        split_state=split_state, betas_float=betas_float, betas_upper_float=betas_upper_float,
        B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=compute_upper,
    )


def exact_int_verify_batch_fast(
    model: FastReLUMLP,
    x_lo_batch: np.ndarray,
    x_hi_batch: np.ndarray,
    x_bits: int,
    target_c_int,
    alphas_batch=None,
    B_work: int = 30,
    B_a: int = 28,
    B_lam: int = 20,
    compute_upper: bool = False,
) -> List[dict]:
    """Verify N boxes in a single C __int128 batch call with per-box alpha support & BigInt fallback."""
    N = int(x_lo_batch.shape[0])
    d0 = model.in_dim
    x_lo_c = np.ascontiguousarray(x_lo_batch, dtype=np.int64)
    x_hi_c = np.ascontiguousarray(x_hi_batch, dtype=np.int64)
    c_arr = np.ascontiguousarray(target_c_int, dtype=np.int64)

    kap_batch = None
    if alphas_batch is not None and model.total_hidden > 0:
        D_lam = 1 << B_lam
        kap_rows = [_flatten_kappa(model, alphas_batch[k], B_lam) for k in range(N)]
        kap_batch = np.ascontiguousarray(np.vstack(kap_rows), dtype=np.int64)

    lb_hi = np.zeros(N, dtype=np.int64)
    lb_lo = np.zeros(N, dtype=np.uint64)
    dlo_hi = np.zeros(N, dtype=np.int64)
    dlo_lo = np.zeros(N, dtype=np.uint64)
    Alo_hi = np.zeros((N, d0), dtype=np.int64)
    Alo_lo = np.zeros((N, d0), dtype=np.uint64)

    ub_hi = np.zeros(N, dtype=np.int64) if compute_upper else None
    ub_lo = np.zeros(N, dtype=np.uint64) if compute_upper else None
    dhi_hi = np.zeros(N, dtype=np.int64) if compute_upper else None
    dhi_lo = np.zeros(N, dtype=np.uint64) if compute_upper else None
    Ahi_hi = np.zeros((N, d0), dtype=np.int64) if compute_upper else None
    Ahi_lo = np.zeros((N, d0), dtype=np.uint64) if compute_upper else None
    statuses = np.zeros(N, dtype=np.int32)

    _INT_DLL.int_verify_batch_boxes_v2_c(
        N, model.num_layers,
        model.dims_c.ctypes.data_as(_c_i32_p),
        model.W_flat_i64.ctypes.data_as(_c_i64_p),
        model.w_offsets_c.ctypes.data_as(_c_i32_p),
        model.b_flat_i64.ctypes.data_as(_c_i64_p),
        model.b_offsets_c.ctypes.data_as(_c_i32_p),
        model.h_offsets_c.ctypes.data_as(_c_i32_p),
        model.w_bits, x_bits, B_work, B_a, B_lam,
        x_lo_c.ctypes.data_as(_c_i64_p),
        x_hi_c.ctypes.data_as(_c_i64_p),
        c_arr.ctypes.data_as(_c_i64_p),
        1 if kap_batch is not None else 0,
        kap_batch.ctypes.data_as(_c_i64_p) if kap_batch is not None else None,
        1 if compute_upper else 0,
        lb_hi.ctypes.data_as(_c_i64_p), lb_lo.ctypes.data_as(_c_u64_p),
        dlo_hi.ctypes.data_as(_c_i64_p), dlo_lo.ctypes.data_as(_c_u64_p),
        Alo_hi.ctypes.data_as(_c_i64_p), Alo_lo.ctypes.data_as(_c_u64_p),
        ub_hi.ctypes.data_as(_c_i64_p) if compute_upper else None,
        ub_lo.ctypes.data_as(_c_u64_p) if compute_upper else None,
        dhi_hi.ctypes.data_as(_c_i64_p) if compute_upper else None,
        dhi_lo.ctypes.data_as(_c_u64_p) if compute_upper else None,
        Ahi_hi.ctypes.data_as(_c_i64_p) if compute_upper else None,
        Ahi_lo.ctypes.data_as(_c_u64_p) if compute_upper else None,
        statuses.ctypes.data_as(_c_i32_p),
    )

    total_bits = B_a + B_work
    results = []
    for k in range(N):
        if statuses[k] == 0:
            lb_int = unpack_i128(lb_hi[k], lb_lo[k])
            item = {
                "infeasible": False,
                "lb_int": lb_int,
                "lb_float": math.ldexp(lb_int, -total_bits),
                "A_lo_int": [unpack_i128(Alo_hi[k, j], Alo_lo[k, j]) for j in range(d0)],
                "d_lo_int": unpack_i128(dlo_hi[k], dlo_lo[k]),
                "B_work": B_work, "B_a": B_a, "B_lam": B_lam,
                "total_bits": total_bits,
                "certified_gt0": lb_int > 0,
                "used_fallback": False,
            }
            if compute_upper:
                ub_int = unpack_i128(ub_hi[k], ub_lo[k])
                item["ub_int"] = ub_int
                item["ub_float"] = math.ldexp(ub_int, -total_bits)
                item["A_hi_int"] = [unpack_i128(Ahi_hi[k, j], Ahi_lo[k, j]) for j in range(d0)]
                item["d_hi_int"] = unpack_i128(dhi_hi[k], dhi_lo[k])
            results.append(item)
        else:
            results.append(
                exact_int_verify_fast(
                    model, x_lo_c[k], x_hi_c[k], x_bits, target_c_int,
                    alphas_float=(alphas_batch[k] if alphas_batch is not None else None),
                    B_work=B_work, B_a=B_a, B_lam=B_lam, compute_upper=compute_upper
                )
            )
    return results


# ---------------------------------------------------------------------------
# ERAN/DeepPoly IEEE-754 Single-Mode Outward-Rounded FP64 C Baseline (`FE_UPWARD`)
# ---------------------------------------------------------------------------

def outward_fp64_verify(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    alphas_float=None,
    split_state=None,
    betas_float=None,
) -> dict:
    assert _FP64_DLL.test_rounding_modes_c() == 1
    x_lo_c = np.ascontiguousarray(x_lo, dtype=np.float64)
    x_hi_c = np.ascontiguousarray(x_hi, dtype=np.float64)
    c_c = np.ascontiguousarray(target_c, dtype=np.float64)

    alp_arr = None
    if alphas_float is not None and model.total_hidden > 0:
        alp_arr = np.ascontiguousarray(
            np.concatenate([np.asarray(a, dtype=np.float64) for a in alphas_float]), dtype=np.float64
        )
    sp_arr = _flatten_split(model, split_state)
    beta_arr = None
    if split_state and betas_float is not None and model.total_hidden > 0:
        beta_arr = np.ascontiguousarray(
            np.concatenate([np.maximum(0.0, np.asarray(b, dtype=np.float64)) for b in betas_float]), dtype=np.float64
        )

    out_lb = ctypes.c_double(0.0)
    out_d = ctypes.c_double(0.0)
    out_Al = np.zeros(model.in_dim, dtype=np.float64)
    out_Au = np.zeros(model.in_dim, dtype=np.float64)

    rc = _FP64_DLL.outward_fp64_beta_crown_c(
        model.num_layers,
        model.dims_c.ctypes.data_as(_c_i32_p),
        model.W_flat_f64.ctypes.data_as(_c_dbl_p),
        model.w_offsets_c.ctypes.data_as(_c_i32_p),
        model.b_flat_f64.ctypes.data_as(_c_dbl_p),
        model.b_offsets_c.ctypes.data_as(_c_i32_p),
        model.h_offsets_c.ctypes.data_as(_c_i32_p),
        x_lo_c.ctypes.data_as(_c_dbl_p),
        x_hi_c.ctypes.data_as(_c_dbl_p),
        c_c.ctypes.data_as(_c_dbl_p),
        1 if alp_arr is not None else 0,
        alp_arr.ctypes.data_as(_c_dbl_p) if alp_arr is not None else None,
        1 if sp_arr is not None else 0,
        sp_arr.ctypes.data_as(_c_i32_p) if sp_arr is not None else None,
        1 if beta_arr is not None else 0,
        beta_arr.ctypes.data_as(_c_dbl_p) if beta_arr is not None else None,
        ctypes.byref(out_lb),
        ctypes.byref(out_d),
        out_Al.ctypes.data_as(_c_dbl_p),
        out_Au.ctypes.data_as(_c_dbl_p),
    )
    if rc == -3:
        raise MemoryError("outward_fp64_verify OOM")
    if rc == -1:
        raise ValueError("outward_fp64_verify invalid arguments or inverted root box (x_lo > x_hi)")
    if rc == 1:
        return {"infeasible": True, "lb": 1e30, "d_lo": 0.0, "A_lo": out_Al, "A_hi": out_Au, "certified_gt0": True}
    return {
        "infeasible": False,
        "lb": float(out_lb.value),
        "d_lo": float(out_d.value),
        "A_lo": out_Al,
        "A_hi": out_Au,
        "certified_gt0": float(out_lb.value) > 0.0,
    }


def outward_fp64_verify_batch(
    model: FastReLUMLP,
    x_lo_batch: np.ndarray,
    x_hi_batch: np.ndarray,
    target_c: np.ndarray,
    alphas_batch=None,
) -> List[dict]:
    """Batched Outward-FP64 (`FE_UPWARD`) verification with optional per-box alpha slopes."""
    N = int(x_lo_batch.shape[0])
    d0 = model.in_dim
    xl_c = np.ascontiguousarray(x_lo_batch, dtype=np.float64)
    xh_c = np.ascontiguousarray(x_hi_batch, dtype=np.float64)
    c_c = np.ascontiguousarray(target_c, dtype=np.float64)

    alp_batch = None
    if alphas_batch is not None and model.total_hidden > 0:
        alp_batch = np.ascontiguousarray(
            np.vstack([np.concatenate([np.asarray(a, dtype=np.float64) for a in al]) for al in alphas_batch]),
            dtype=np.float64,
        )
    out_lbs = np.zeros(N, dtype=np.float64)
    out_Al0 = np.zeros((N, d0), dtype=np.float64)
    statuses = np.zeros(N, dtype=np.int32)

    rc_b = _FP64_DLL.outward_fp64_batch_boxes_c(
        N, model.num_layers,
        model.dims_c.ctypes.data_as(_c_i32_p),
        model.W_flat_f64.ctypes.data_as(_c_dbl_p),
        model.w_offsets_c.ctypes.data_as(_c_i32_p),
        model.b_flat_f64.ctypes.data_as(_c_dbl_p),
        model.b_offsets_c.ctypes.data_as(_c_i32_p),
        model.h_offsets_c.ctypes.data_as(_c_i32_p),
        xl_c.ctypes.data_as(_c_dbl_p),
        xh_c.ctypes.data_as(_c_dbl_p),
        c_c.ctypes.data_as(_c_dbl_p),
        1 if alp_batch is not None else 0,
        alp_batch.ctypes.data_as(_c_dbl_p) if alp_batch is not None else None,
        out_lbs.ctypes.data_as(_c_dbl_p),
        out_Al0.ctypes.data_as(_c_dbl_p),
        statuses.ctypes.data_as(_c_i32_p),
    )
    if rc_b == -3:
        raise MemoryError("outward_fp64_batch_boxes_c OOM")
    out = []
    for k in range(N):
        if statuses[k] == -3:
            raise MemoryError("outward_fp64_batch_boxes_c OOM")
        if statuses[k] == -1:
            raise ValueError(f"outward_fp64_verify_batch: invalid arguments or inverted root box {k} (x_lo > x_hi)")
        if statuses[k] not in (0, 1):
            raise RuntimeError(f"outward_fp64_verify_batch: unexpected status {statuses[k]} for box {k}")
        if statuses[k] == 1:
            out.append({"infeasible": True, "lb": 1e30, "A_lo": out_Al0[k].copy(), "certified_gt0": True})
        else:
            out.append({"infeasible": False, "lb": float(out_lbs[k]), "A_lo": out_Al0[k].copy(), "certified_gt0": float(out_lbs[k]) > 0.0})
    return out


# ---------------------------------------------------------------------------
# Batched PyTorch GPU/CPU CROWN & alpha-CROWN (BF16 / FP16 / FP32 / FP64)
# ---------------------------------------------------------------------------

def _crown_backward_torch(
    Ws: List[torch.Tensor],
    bs: List[torch.Tensor],
    x_lo: torch.Tensor,
    x_hi: torch.Tensor,
    l_b: List[torch.Tensor],
    u_b: List[torch.Tensor],
    c_vec: torch.Tensor,
    alphas: Optional[List[torch.Tensor]] = None,
    split_state: Optional[dict] = None,
    betas: Optional[List[torch.Tensor]] = None,
):
    """Batched backward CROWN & beta-CROWN on tensors. x_lo/x_hi shape (B, d0); returns (lb, A0, d0)."""
    L = len(Ws)
    num_hidden = L - 1
    B = x_lo.shape[0]
    dtype = Ws[0].dtype
    device = Ws[0].device

    if c_vec.ndim == 1:
        A = c_vec.view(1, -1).expand(B, -1).clone()
    else:
        A = c_vec.clone()

    d = (A * bs[-1]).sum(dim=1)
    A = A @ Ws[-1]

    for l_idx in range(num_hidden - 1, -1, -1):
        li = l_b[l_idx]
        ui = u_b[l_idx]
        active = li >= 0
        dead = ui <= 0
        if split_state:
            for (sl, si), sv in split_state.items():
                if sl == l_idx:
                    if sv == 1:
                        active[:, si] = True
                        dead[:, si] = False
                    elif sv == 0:
                        dead[:, si] = True
                        active[:, si] = False

        unstable = (~active) & (~dead)
        pos_A = A >= 0

        slope = torch.ones_like(A)
        slope = torch.where(dead, torch.zeros_like(A), slope)

        alp = alphas[l_idx] if alphas is not None else torch.where(ui >= -li, torch.ones_like(ui), torch.zeros_like(ui))
        denom = (ui - li).clamp(min=1e-12)
        lam = (ui / denom).clamp(0.0, 1.0)
        unst_slope = torch.where(pos_A, alp, lam)
        slope = torch.where(unstable, unst_slope, slope)

        neg_unst = unstable & (~pos_A)
        d = d + (A * torch.where(neg_unst, -lam * li, torch.zeros_like(A))).sum(dim=1)

        A_pre = A * slope
        if split_state and betas is not None:
            beta_l = betas[l_idx]
            for (sl, si), sv in split_state.items():
                if sl == l_idx:
                    b_col = beta_l[:, si].clamp(min=0)
                    if sv == 1:
                        A_pre = A_pre.clone()
                        A_pre[:, si] = A_pre[:, si] - b_col
                    elif sv == 0:
                        A_pre = A_pre.clone()
                        A_pre[:, si] = b_col

        d = d + (A_pre * bs[l_idx]).sum(dim=1)
        A = A_pre @ Ws[l_idx]

    lb = d + torch.where(A >= 0, A * x_lo, A * x_hi).sum(dim=1)
    return lb, A, d


def compute_preact_bounds_torch(
    model: FastReLUMLP,
    x_lo: torch.Tensor,
    x_hi: torch.Tensor,
    split_state: Optional[dict] = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    return_infeasible: bool = False,
):
    Ws, bs = model.to_torch(device=device, dtype=dtype)
    num_hidden = model.num_hidden
    B = x_lo.shape[0]
    x_lo = x_lo.to(device=device, dtype=dtype)
    x_hi = x_hi.to(device=device, dtype=dtype)

    infeasible = (x_hi < x_lo).any(dim=1)
    cur_l, cur_u = x_lo, torch.maximum(x_lo, x_hi)
    ibp_l, ibp_u = [], []
    for l_idx in range(num_hidden):
        W, b = Ws[l_idx], bs[l_idx]
        Wp = W.clamp(min=0)
        Wn = W.clamp(max=0)
        lo_i = cur_l @ Wp.T + cur_u @ Wn.T + b
        hi_i = cur_u @ Wp.T + cur_l @ Wn.T + b
        if split_state:
            for (sl, si), sv in split_state.items():
                if sl == l_idx:
                    if sv == 1:
                        lo_i[:, si] = lo_i[:, si].clamp(min=0)
                    elif sv == 0:
                        hi_i[:, si] = hi_i[:, si].clamp(max=0)
            infeasible = infeasible | (hi_i < lo_i).any(dim=1)
        hi_i = torch.maximum(lo_i, hi_i)
        ibp_l.append(lo_i)
        ibp_u.append(hi_i)
        cur_l = lo_i.clamp(min=0)
        cur_u = hi_i.clamp(min=0)

    if num_hidden == 0:
        return ([], [], infeasible) if return_infeasible else ([], [])

    l_b = [ibp_l[0].clone()]
    u_b = [ibp_u[0].clone()]
    for l_idx in range(1, num_hidden):
        m = model.dims[l_idx + 1]
        eye = torch.eye(m, device=device, dtype=dtype)
        Ws_sub = Ws[:l_idx + 1]
        bs_sub = bs[:l_idx + 1]
        x_lo_rep = x_lo.repeat_interleave(m, dim=0)
        x_hi_rep = x_hi.repeat_interleave(m, dim=0)
        lb_rep = [t.repeat_interleave(m, dim=0) for t in l_b]
        ub_rep = [t.repeat_interleave(m, dim=0) for t in u_b]
        c_pos = eye.repeat(B, 1)
        c_neg = -c_pos

        lb_all, _, _ = _crown_backward_torch(Ws_sub, bs_sub, x_lo_rep, x_hi_rep, lb_rep, ub_rep, c_pos, split_state=split_state)
        neg_ub_all, _, _ = _crown_backward_torch(Ws_sub, bs_sub, x_lo_rep, x_hi_rep, lb_rep, ub_rep, c_neg, split_state=split_state)

        lo_i = torch.maximum(ibp_l[l_idx], lb_all.view(B, m))
        hi_i = torch.minimum(ibp_u[l_idx], (-neg_ub_all).view(B, m))
        if split_state:
            for (sl, si), sv in split_state.items():
                if sl == l_idx:
                    if sv == 1:
                        lo_i[:, si] = lo_i[:, si].clamp(min=0)
                    elif sv == 0:
                        hi_i[:, si] = hi_i[:, si].clamp(max=0)
            infeasible = infeasible | (hi_i < lo_i).any(dim=1)
        hi_i = torch.maximum(lo_i, hi_i)
        l_b.append(lo_i)
        u_b.append(hi_i)
    if return_infeasible:
        return l_b, u_b, infeasible
    return l_b, u_b


def crown_torch(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    dtype_str: str = "float32",
    device: str = "cpu",
    split_state: Optional[dict] = None,
    alphas_float: Optional[List[np.ndarray]] = None,
):
    """Single-box or batch CROWN in bf16/fp16/fp32/fp64. x_lo shape (d0,) or (B, d0)."""
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    dtype = dtype_map[dtype_str]
    Ws, bs = model.to_torch(device=device, dtype=dtype)
    x_lo_np = np.asarray(x_lo, dtype=np.float64)
    x_hi_np = np.asarray(x_hi, dtype=np.float64)
    single = x_lo_np.ndim == 1
    if single:
        x_lo_np = x_lo_np[None, :]
        x_hi_np = x_hi_np[None, :]
    x_lo_t = torch.tensor(x_lo_np, device=device, dtype=dtype)
    x_hi_t = torch.tensor(x_hi_np, device=device, dtype=dtype)
    c_t = torch.tensor(np.asarray(target_c, dtype=np.float64), device=device, dtype=dtype)

    alphas_t = None
    if alphas_float is not None and model.num_hidden > 0:
        alphas_t = []
        for a in alphas_float:
            a_np = np.asarray(a, dtype=np.float64)
            if a_np.ndim == 1:
                a_np = a_np[None, :]
            alphas_t.append(torch.tensor(a_np, device=device, dtype=dtype))

    l_b, u_b, inf_mask = compute_preact_bounds_torch(
        model, x_lo_t, x_hi_t, split_state=split_state, device=device, dtype=dtype, return_infeasible=True
    )
    lb, A, d = _crown_backward_torch(
        Ws, bs, x_lo_t, x_hi_t, l_b, u_b, c_t, alphas=alphas_t, split_state=split_state
    )

    lb_np = lb.float().cpu().numpy()
    inf_np = inf_mask.cpu().numpy()
    lb_np = np.where(inf_np, 1e30, lb_np)
    A_np = A.float().cpu().numpy()
    d_np = d.float().cpu().numpy()
    if single:
        return float(lb_np[0]), A_np[0], float(d_np[0]), l_b, u_b
    return lb_np, A_np, d_np, l_b, u_b


def alpha_crown_torch(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    steps: int = 20,
    lr: float = 0.25,
    dtype_str: str = "float32",
    device: str = "cpu",
    split_state: Optional[dict] = None,
    init_alphas=None,
):
    """Untrusted PyTorch GPU/CPU subgradient alpha-CROWN optimizer returning optimized slopes."""
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    dtype = dtype_map[dtype_str]
    Ws, bs = model.to_torch(device=device, dtype=dtype)
    x_lo_t = torch.tensor(np.asarray(x_lo, dtype=np.float64)[None, :], device=device, dtype=dtype)
    x_hi_t = torch.tensor(np.asarray(x_hi, dtype=np.float64)[None, :], device=device, dtype=dtype)
    c_t = torch.tensor(np.asarray(target_c, dtype=np.float64), device=device, dtype=dtype)

    l_b, u_b, inf_mask = compute_preact_bounds_torch(
        model, x_lo_t, x_hi_t, split_state=split_state, device=device, dtype=dtype, return_infeasible=True
    )
    if init_alphas is not None:
        alphas = [torch.tensor(np.asarray(a, dtype=np.float64)[None, :], device=device, dtype=dtype) for a in init_alphas]
    else:
        alphas = [torch.where(u_b[l] >= -l_b[l], torch.ones_like(u_b[l]), torch.zeros_like(u_b[l])) for l in range(model.num_hidden)]

    if bool(inf_mask[0].item()):
        return (
            1e30, np.zeros(model.in_dim, dtype=np.float32), 0.0,
            [a[0].float().cpu().numpy().copy() for a in alphas],
            [t[0].float().cpu().numpy() for t in l_b],
            [t[0].float().cpu().numpy() for t in u_b],
        )

    best_lb_t, best_A_t, best_d_t = _crown_backward_torch(Ws, bs, x_lo_t, x_hi_t, l_b, u_b, c_t, alphas=alphas, split_state=split_state)
    best_lb = float(best_lb_t.item())
    best_A = best_A_t[0].float().cpu().numpy()
    best_d = float(best_d_t.item())
    best_alphas = [a[0].float().cpu().numpy().copy() for a in alphas]

    if steps > 0 and model.num_hidden > 0:
        Ws32, bs32 = model.to_torch(device=device, dtype=torch.float32)
        xl32 = torch.tensor(np.asarray(x_lo, dtype=np.float32)[None, :], device=device)
        xh32 = torch.tensor(np.asarray(x_hi, dtype=np.float32)[None, :], device=device)
        c32 = torch.tensor(np.asarray(target_c, dtype=np.float32), device=device)
        lb32 = [t.float() for t in l_b]
        ub32 = [t.float() for t in u_b]
        params = [torch.nn.Parameter(a.float().clone()) for a in alphas]
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            cur_lb, _, _ = _crown_backward_torch(Ws32, bs32, xl32, xh32, lb32, ub32, c32, alphas=params, split_state=split_state)
            loss = -cur_lb.sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p in params:
                    p.clamp_(0.0, 1.0)
        with torch.no_grad():
            opt_alphas = [p.to(dtype=dtype) for p in params]
            cand_lb_t, cand_A_t, cand_d_t = _crown_backward_torch(
                Ws, bs, x_lo_t, x_hi_t, l_b, u_b, c_t, alphas=opt_alphas, split_state=split_state
            )
            cand_lb = float(cand_lb_t.item())
            if cand_lb > best_lb:
                best_lb = cand_lb
                best_A = cand_A_t[0].float().cpu().numpy()
                best_d = float(cand_d_t.item())
                best_alphas = [p[0].detach().cpu().numpy().copy() for p in params]

    return (
        best_lb, best_A, best_d, best_alphas,
        [t[0].float().cpu().numpy() for t in l_b],
        [t[0].float().cpu().numpy() for t in u_b],
    )


def beta_crown_torch(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    steps: int = 20,
    lr_alpha: float = 0.25,
    lr_beta: float = 0.5,
    dtype_str: str = "float32",
    device: str = "cpu",
    split_state: Optional[dict] = None,
    init_alphas=None,
    init_betas=None,
):
    """
    Jointly optimize alpha in [0, 1] and Lagrangian split multipliers beta >= 0
    for all constraints in `split_state`.
    Returns (best_lb, best_A, best_d, best_alphas, best_betas, l_b, u_b, infeasible).
    """
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    dtype = dtype_map[dtype_str]
    Ws, bs = model.to_torch(device=device, dtype=dtype)
    x_lo_t = torch.tensor(np.asarray(x_lo, dtype=np.float64)[None, :], device=device, dtype=dtype)
    x_hi_t = torch.tensor(np.asarray(x_hi, dtype=np.float64)[None, :], device=device, dtype=dtype)
    c_t = torch.tensor(np.asarray(target_c, dtype=np.float64), device=device, dtype=dtype)

    l_b, u_b, inf_mask = compute_preact_bounds_torch(
        model, x_lo_t, x_hi_t, split_state=split_state, device=device, dtype=dtype, return_infeasible=True
    )
    if init_alphas is not None:
        alphas = [torch.tensor(np.asarray(a, dtype=np.float64)[None, :], device=device, dtype=dtype) for a in init_alphas]
    else:
        alphas = [torch.where(u_b[l] >= -l_b[l], torch.ones_like(u_b[l]), torch.zeros_like(u_b[l])) for l in range(model.num_hidden)]

    if init_betas is not None:
        betas = [torch.tensor(np.asarray(b, dtype=np.float64)[None, :], device=device, dtype=dtype) for b in init_betas]
    else:
        betas = [torch.zeros_like(u_b[l]) for l in range(model.num_hidden)]

    if bool(inf_mask[0].item()):
        return (
            1e30,
            np.zeros(model.in_dim, dtype=np.float32),
            0.0,
            [a[0].float().cpu().numpy().copy() for a in alphas],
            [b[0].float().cpu().numpy().copy() for b in betas],
            [t[0].float().cpu().numpy() for t in l_b],
            [t[0].float().cpu().numpy() for t in u_b],
            True,
        )

    best_lb_t, best_A_t, best_d_t = _crown_backward_torch(
        Ws, bs, x_lo_t, x_hi_t, l_b, u_b, c_t, alphas=alphas, split_state=split_state, betas=betas
    )
    best_lb = float(best_lb_t.item())
    best_A = best_A_t[0].float().cpu().numpy()
    best_d = float(best_d_t.item())
    best_alphas = [a[0].float().cpu().numpy().copy() for a in alphas]
    best_betas = [b[0].float().cpu().numpy().copy() for b in betas]

    if steps > 0 and model.num_hidden > 0:
        Ws32, bs32 = model.to_torch(device=device, dtype=torch.float32)
        xl32 = torch.tensor(np.asarray(x_lo, dtype=np.float32)[None, :], device=device)
        xh32 = torch.tensor(np.asarray(x_hi, dtype=np.float32)[None, :], device=device)
        c32 = torch.tensor(np.asarray(target_c, dtype=np.float32), device=device)
        lb32 = [t.float() for t in l_b]
        ub32 = [t.float() for t in u_b]
        a_params = [torch.nn.Parameter(a.float().clone()) for a in alphas]
        opt_groups = [{"params": a_params, "lr": lr_alpha}]
        b_params = None
        if split_state:
            b_params = [torch.nn.Parameter(b.float().clone()) for b in betas]
            opt_groups.append({"params": b_params, "lr": lr_beta})
        opt = torch.optim.Adam(opt_groups)

        best_lb32 = -1e30
        best_snap_a = None
        best_snap_b = None
        for _ in range(steps):
            opt.zero_grad()
            cur_lb, _, _ = _crown_backward_torch(
                Ws32, bs32, xl32, xh32, lb32, ub32, c32, alphas=a_params, split_state=split_state, betas=b_params
            )
            val = float(cur_lb.item())
            if val > best_lb32:
                best_lb32 = val
                best_snap_a = [p.detach().clone() for p in a_params]
                if b_params is not None:
                    best_snap_b = [p.detach().clone() for p in b_params]
            loss = -cur_lb.sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p in a_params:
                    p.clamp_(0.0, 1.0)
                if b_params is not None:
                    for p in b_params:
                        p.clamp_(min=0.0)

        with torch.no_grad():
            final_lb32, _, _ = _crown_backward_torch(
                Ws32, bs32, xl32, xh32, lb32, ub32, c32, alphas=a_params, split_state=split_state, betas=b_params
            )
            if float(final_lb32.item()) >= best_lb32 or best_snap_a is None:
                use_a = a_params
                use_b = b_params
            else:
                use_a = best_snap_a
                use_b = best_snap_b
            opt_a = [p.to(dtype=dtype) for p in use_a]
            opt_b = [p.to(dtype=dtype) for p in use_b] if use_b is not None else None
            cand_lb_t, cand_A_t, cand_d_t = _crown_backward_torch(
                Ws, bs, x_lo_t, x_hi_t, l_b, u_b, c_t, alphas=opt_a, split_state=split_state, betas=opt_b
            )
            cand_lb = float(cand_lb_t.item())
            if cand_lb > best_lb:
                best_lb = cand_lb
                best_A = cand_A_t[0].float().cpu().numpy()
                best_d = float(cand_d_t.item())
                best_alphas = [p[0].detach().cpu().numpy().copy() for p in use_a]
                if use_b is not None:
                    best_betas = [p[0].detach().cpu().numpy().copy() for p in use_b]

    return (
        best_lb, best_A, best_d, best_alphas, best_betas,
        [t[0].float().cpu().numpy() for t in l_b],
        [t[0].float().cpu().numpy() for t in u_b],
        False,
    )


# ---------------------------------------------------------------------------
# Sparse Triangle-LP Relaxation via SciPy C++ HiGHS (w/ Split Constraints & Dual Extraction)
# ---------------------------------------------------------------------------

def triangle_lp_highs_full(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    split_state: Optional[dict] = None,
    extract_split_betas: bool = False,
) -> dict:
    """
    Solve full Planet/Ehlers Triangle-LP relaxation via C++ HiGHS, honoring ALL split_state
    inequalities (`z_hat >= 0` on active split, `z_hat <= 0` on dead split).
    When `extract_split_betas=True`, returns explicit nonnegative beta multipliers matching
    beta-CROWN semantics (`mu_i` on `-z_i <= 0` for st=1 and `+z_i <= 0` for st=0) — including
    a Farkas/slack feasibility LP if the split polytope is infeasible!
    """
    t0 = time.perf_counter()
    x_lo_t = torch.tensor(np.asarray(x_lo, dtype=np.float64)[None, :], dtype=torch.float64)
    x_hi_t = torch.tensor(np.asarray(x_hi, dtype=np.float64)[None, :], dtype=torch.float64)
    lb_list, ub_list, inf_mask = compute_preact_bounds_torch(
        model, x_lo_t, x_hi_t, split_state=split_state, device="cpu", dtype=torch.float64, return_infeasible=True
    )
    if bool(inf_mask[0].item()):
        return {"status": "infeasible", "lb": 1e30, "time_s": time.perf_counter() - t0, "x_opt": None, "betas": None}

    l_b = [t[0].numpy() for t in lb_list]
    u_b = [t[0].numpy() for t in ub_list]

    num_hidden = model.num_hidden
    bounds = [(float(x_lo[j]), float(x_hi[j])) for j in range(model.in_dim)]
    var_idx: Dict[tuple, int] = {("x", j): j for j in range(model.in_dim)}
    nv = model.in_dim

    active_state = {}
    for l_idx in range(num_hidden):
        for i in range(model.dims[l_idx + 1]):
            li, ui = float(l_b[l_idx][i]), float(u_b[l_idx][i])
            st = split_state.get((l_idx, i)) if split_state else None
            if st == 0 or ui <= 0.0:
                active_state[(l_idx, i)] = "split_dead" if st == 0 else "dead"
            elif st == 1 or li >= 0.0:
                active_state[(l_idx, i)] = "split_active" if st == 1 else "active"
                var_idx[("h", l_idx, i)] = nv
                # Keep split_active unbounded below in variable box when extracting explicit beta duals
                if extract_split_betas and st == 1:
                    bounds.append((None, None))
                else:
                    bounds.append((max(0.0, li), max(0.0, ui)))
                nv += 1
            else:
                active_state[(l_idx, i)] = "unstable"
                var_idx[("h", l_idx, i)] = nv
                bounds.append((0.0, max(0.0, ui)))
                nv += 1

    ub_rows, ub_cols, ub_vals, ub_rhs = [], [], [], []
    eq_rows, eq_cols, eq_vals, eq_rhs = [], [], [], []
    split_ub_row_map: Dict[Tuple[int, int], int] = {}
    n_ub = 0
    n_eq = 0

    for l_idx in range(num_hidden):
        W = model.W_flt[l_idx]
        b = model.b_flt[l_idx]
        for i in range(model.dims[l_idx + 1]):
            ast = active_state[(l_idx, i)]
            if ast == "dead":
                continue
            cols = []
            vals = []
            for j in range(model.dims[l_idx]):
                wij = float(W[i, j])
                if wij == 0.0:
                    continue
                if l_idx == 0:
                    cols.append(var_idx[("x", j)])
                    vals.append(wij)
                elif active_state[(l_idx - 1, j)] not in ("dead", "split_dead"):
                    cols.append(var_idx[("h", l_idx - 1, j)])
                    vals.append(wij)
            bi = float(b[i])

            if ast == "split_dead":
                # Explicit split constraint: z_hat = sum(w*prev) + bi <= 0  <=>  sum(w*prev) <= -bi
                split_ub_row_map[(l_idx, i)] = n_ub
                for c, v in zip(cols, vals):
                    ub_rows.append(n_ub); ub_cols.append(c); ub_vals.append(v)
                ub_rhs.append(-bi)
                n_ub += 1
            elif ast in ("active", "split_active"):
                hi_col = var_idx[("h", l_idx, i)]
                # h_i - sum(w*prev) = bi
                eq_rows.append(n_eq); eq_cols.append(hi_col); eq_vals.append(1.0)
                for c, v in zip(cols, vals):
                    eq_rows.append(n_eq); eq_cols.append(c); eq_vals.append(-v)
                eq_rhs.append(bi)
                n_eq += 1
                if ast == "split_active":
                    # Explicit split inequality -z_hat = -sum(w*prev) - bi <= 0  <=>  -sum(w*prev) <= bi
                    split_ub_row_map[(l_idx, i)] = n_ub
                    for c, v in zip(cols, vals):
                        ub_rows.append(n_ub); ub_cols.append(c); ub_vals.append(-v)
                    ub_rhs.append(bi)
                    n_ub += 1
            else:
                hi_col = var_idx[("h", l_idx, i)]
                li, ui = float(l_b[l_idx][i]), float(u_b[l_idx][i])
                lam = ui / (ui - li)
                ub_rows.append(n_ub); ub_cols.append(hi_col); ub_vals.append(-1.0)
                for c, v in zip(cols, vals):
                    ub_rows.append(n_ub); ub_cols.append(c); ub_vals.append(v)
                ub_rhs.append(-bi)
                n_ub += 1

                ub_rows.append(n_ub); ub_cols.append(hi_col); ub_vals.append(1.0)
                for c, v in zip(cols, vals):
                    ub_rows.append(n_ub); ub_cols.append(c); ub_vals.append(-lam * v)
                ub_rhs.append(lam * (bi - li))
                n_ub += 1

    c_vec = np.asarray(target_c, dtype=np.float64)
    W_last = model.W_flt[-1]
    b_last = model.b_flt[-1]
    c_const = float(c_vec @ b_last)
    w_eff = c_vec @ W_last
    c_obj = np.zeros(nv, dtype=np.float64)
    if num_hidden == 0:
        c_obj[:model.in_dim] = w_eff
    else:
        for j in range(model.dims[-2]):
            if active_state[(num_hidden - 1, j)] not in ("dead", "split_dead"):
                c_obj[var_idx[("h", num_hidden - 1, j)]] = float(w_eff[j])

    A_ub = sparse.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(n_ub, nv)) if n_ub > 0 else None
    b_ub = np.asarray(ub_rhs, dtype=np.float64) if n_ub > 0 else None
    A_eq = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_eq, nv)) if n_eq > 0 else None
    b_eq = np.asarray(eq_rhs, dtype=np.float64) if n_eq > 0 else None

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    dt = time.perf_counter() - t0

    betas_out = None
    if res.status == 2:
        if extract_split_betas and n_ub > 0:
            # Slack LP: min s >= 0 s.t. A_ub h - s <= b_ub, A_eq h = b_eq
            s_col = nv
            ub_rows2 = list(ub_rows) + list(range(n_ub))
            ub_cols2 = list(ub_cols) + [s_col] * n_ub
            ub_vals2 = list(ub_vals) + [-1.0] * n_ub
            A_ub2 = sparse.csc_matrix((ub_vals2, (ub_rows2, ub_cols2)), shape=(n_ub, nv + 1))
            A_eq2 = sparse.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_eq, nv + 1)) if n_eq > 0 else None
            c2 = np.zeros(nv + 1, dtype=np.float64)
            c2[s_col] = 1.0
            res2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub, A_eq=A_eq2, b_eq=b_eq, bounds=bounds + [(0.0, None)], method="highs")
            if res2.success and getattr(res2, "ineqlin", None) is not None:
                margs = res2.ineqlin.marginals
                scale = max(1000.0, (abs(c_const) + float(np.sum(np.abs(w_eff))) + 50.0) / max(1e-6, float(res2.fun)))
                betas_out = [np.zeros(model.dims[l + 1], dtype=np.float64) for l in range(num_hidden)]
                for (l_idx, i), r_idx in split_ub_row_map.items():
                    betas_out[l_idx][i] = max(0.0, -float(margs[r_idx]) * scale)
        return {"status": "infeasible", "lb": 1e30, "time_s": time.perf_counter() - t0, "x_opt": None, "betas": betas_out}

    if not res.success:
        return {"status": "error", "lb": None, "time_s": dt, "x_opt": None, "betas": None}

    if extract_split_betas and getattr(res, "ineqlin", None) is not None:
        margs = res.ineqlin.marginals
        betas_out = [np.zeros(model.dims[l + 1], dtype=np.float64) for l in range(num_hidden)]
        for (l_idx, i), r_idx in split_ub_row_map.items():
            betas_out[l_idx][i] = max(0.0, -float(margs[r_idx]))

    return {
        "status": "feasible",
        "lb": float(c_const + res.fun),
        "time_s": time.perf_counter() - t0,
        "x_opt": res.x[:model.in_dim].copy(),
        "betas": betas_out,
    }


def triangle_lp_highs_bound(
    model: FastReLUMLP,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    target_c: np.ndarray,
    split_state: Optional[dict] = None,
) -> Tuple[Optional[float], float]:
    """Solve full Planet/Ehlers Triangle-LP relaxation via C++ HiGHS."""
    r = triangle_lp_highs_full(model, x_lo, x_hi, target_c, split_state=split_state, extract_split_betas=False)
    if r["status"] == "infeasible":
        return 1e30, r["time_s"]
    if r["status"] == "error":
        return None, r["time_s"]
    return r["lb"], r["time_s"]


# ---------------------------------------------------------------------------
# Exact Rational ONNX Quantization Perturbation Bound & Exact Fraction VNNLIB Parser
# ---------------------------------------------------------------------------

def compute_onnx_perturbation_bound_exact(
    model: FastReLUMLP,
    u_b_int: List[List[int]],
    x_lo_b: List[int],
    x_hi_b: List[int],
    B_work: int,
    B_a: int,
    target_c_int: List[int],
) -> int:
    """
    Compute 100% sound exact-integer upper bound `eps_onnx_int` (in scale 2^-(B_a + B_work))
    on sup_{x in box} |c^T f_onnx_exact(x) - c^T f_quant(x)| using verified quantized
    pre-activation upper bounds `u_b_int` and exact FP32 ONNX weight residuals |W_onnx - W_q|.
    """
    meta = model.onnx_exact_meta
    if meta is None:
        return 0
    err_bits = meta["err_bits"]
    D_e = 1 << err_bits
    assert err_bits >= B_a
    d0 = model.in_dim
    M_h = [max(abs(int(x_lo_b[j])), abs(int(x_hi_b[j]))) for j in range(d0)]  # scale 2^B_work
    e_h = [0] * d0  # scale 2^(err_bits + B_work)

    for l_idx in range(model.num_layers):
        W_abs_c = meta["W_abs_ceil_int"][l_idx]
        dW_c = meta["dW_ceil_int"][l_idx]
        db_c = meta["db_ceil_int"][l_idx]
        rows = len(db_c)
        cols = len(M_h)

        if l_idx < model.num_hidden:
            ub_row = u_b_int[l_idx]
            e_next = [0] * rows
            M_next = [0] * rows
            for i in range(rows):
                w_row = W_abs_c[i]
                dw_row = dW_c[i]
                sum_we = 0
                sum_dwm = 0
                for j in range(cols):
                    if e_h[j] != 0:
                        sum_we += w_row[j] * e_h[j]
                    if M_h[j] != 0 and dw_row[j] != 0:
                        sum_dwm += dw_row[j] * M_h[j]
                e_pre = ((sum_we + D_e - 1) >> err_bits) + sum_dwm + (db_c[i] << B_work)
                if (int(ub_row[i]) << err_bits) + e_pre > 0:
                    e_next[i] = e_pre
                    M_next[i] = max(0, int(ub_row[i]))
            e_h = e_next
            M_h = M_next
        else:
            # Final output linear functional c^T (...)
            tot_e = 0
            for k in range(rows):
                ck = abs(int(target_c_int[k]))
                if ck == 0:
                    continue
                w_row = W_abs_c[k]
                dw_row = dW_c[k]
                sum_we = 0
                sum_dwm = 0
                for j in range(cols):
                    if e_h[j] != 0:
                        sum_we += w_row[j] * e_h[j]
                    if M_h[j] != 0 and dw_row[j] != 0:
                        sum_dwm += dw_row[j] * M_h[j]
                e_k = ((sum_we + D_e - 1) >> err_bits) + sum_dwm + (db_c[k] << B_work)
                tot_e += ck * e_k
            sh = err_bits - B_a
            return (tot_e + (1 << sh) - 1) >> sh if sh > 0 else (tot_e << (-sh))
    return 0


def parse_vnnlib_spec_exact(vnnlib_path: str, in_dim: int = 5, out_dim: int = 5):
    """
    Parse VNN-COMP .vnnlib file using EXACT Python `fractions.Fraction` decimal conversion
    (zero float64 rounding loss prior to dyadic grid scaling):
      [(x_lo_fracs, x_hi_fracs, unsafe_clauses_exact), ...]
    where each inequality is `(c_vec_fracs, rhs_frac)` encoding `c_vec^T Y(x) <= rhs`.
    """
    with open(vnnlib_path, "r", encoding="utf-8") as f:
        text = f.read()
    lines = [re.sub(r";.*$", "", line) for line in text.splitlines()]
    src = " ".join(lines)

    tokens = re.findall(r"\(|\)|[^\s()]+", src)
    pos = 0

    def parse_sexpr():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            lst = []
            while tokens[pos] != ")":
                lst.append(parse_sexpr())
            pos += 1
            return lst
        return tok

    exprs = []
    while pos < len(tokens):
        exprs.append(parse_sexpr())

    def empty_branch():
        return ([None] * in_dim, [None] * in_dim, [])

    def merge_branch(b1, b2):
        lo1, hi1, y1 = b1
        lo2, hi2, y2 = b2
        nlo, nhi = [], []
        for a, b in zip(lo1, lo2):
            nlo.append(b if a is None else (a if b is None else max(a, b)))
        for a, b in zip(hi1, hi2):
            nhi.append(b if a is None else (a if b is None else min(a, b)))
        if any((a is not None and b is not None and a > b) for a, b in zip(nlo, nhi)):
            return None
        return (nlo, nhi, y1 + y2)

    def parse_term(t):
        if isinstance(t, str):
            if t.startswith("Y_"):
                idx = int(t[2:])
                v = [Fraction(0)] * out_dim
                v[idx] = Fraction(1)
                return v, Fraction(0)
            return [Fraction(0)] * out_dim, Fraction(t)
        raise ValueError(f"Unsupported term {t}")

    def parse_atomic(expr):
        op, lhs, rhs = expr
        if isinstance(lhs, str) and lhs.startswith("X_"):
            idx = int(lhs[2:])
            val = Fraction(rhs)
            lo = [None] * in_dim
            hi = [None] * in_dim
            if op == "<=":
                hi[idx] = val
            elif op == ">=":
                lo[idx] = val
            else:
                raise ValueError(f"Unsupported X op {expr}")
            return [(lo, hi, [])]
        lv, lc = parse_term(lhs)
        rv, rc = parse_term(rhs)
        lo = [None] * in_dim
        hi = [None] * in_dim
        if op == "<=":
            ineq = ([lv[k] - rv[k] for k in range(out_dim)], rc - lc)
        elif op == ">=":
            ineq = ([rv[k] - lv[k] for k in range(out_dim)], lc - rc)
        else:
            raise ValueError(f"Unsupported Y op {expr}")
        return [(lo, hi, [ineq])]

    def expr_to_dnf(expr):
        head = expr[0]
        if head in ("<=", ">="):
            return parse_atomic(expr)
        if head == "and":
            cur = [empty_branch()]
            for sub in expr[1:]:
                sub_dnf = expr_to_dnf(sub)
                nxt = []
                for b1 in cur:
                    for b2 in sub_dnf:
                        mb = merge_branch(b1, b2)
                        if mb is not None:
                            nxt.append(mb)
                cur = nxt
            return cur
        if head == "or":
            out = []
            for sub in expr[1:]:
                out.extend(expr_to_dnf(sub))
            return out
        raise ValueError(f"Unsupported boolean expr {expr}")

    dnf = [empty_branch()]
    for ex in exprs:
        if not isinstance(ex, list) or ex[0] != "assert":
            continue
        sub_dnf = expr_to_dnf(ex[1])
        nxt = []
        for b1 in dnf:
            for b2 in sub_dnf:
                mb = merge_branch(b1, b2)
                if mb is not None:
                    nxt.append(mb)
        dnf = nxt

    grouped = {}
    for lo, hi, y_ineqs in dnf:
        key = (tuple(lo), tuple(hi))
        grouped.setdefault(key, []).append(y_ineqs)

    specs = []
    for (lo_t, hi_t), clauses in grouped.items():
        specs.append((list(lo_t), list(hi_t), clauses))
    return specs


def parse_vnnlib_spec(vnnlib_path: str, in_dim: int = 5, out_dim: int = 5):
    """Float64 view wrapper around `parse_vnnlib_spec_exact` for GPU/LP calls."""
    exact_specs = parse_vnnlib_spec_exact(vnnlib_path, in_dim=in_dim, out_dim=out_dim)
    specs = []
    for lo_f, hi_f, clauses_ex in exact_specs:
        lo_np = np.asarray([(-math.inf if v is None else float(v)) for v in lo_f], dtype=np.float64)
        hi_np = np.asarray([(math.inf if v is None else float(v)) for v in hi_f], dtype=np.float64)
        clauses_np = [
            [(np.asarray([float(c) for c in cv], dtype=np.float64), float(rhs)) for cv, rhs in cl]
            for cl in clauses_ex
        ]
        specs.append((lo_np, hi_np, clauses_np))
    return specs


# ---------------------------------------------------------------------------
# Exact Rational Envelopes (Zero Calls to math.sin / math.cos)
# ---------------------------------------------------------------------------

def exact_rational_sin_envelope(a_f: Fraction, b_f: Fraction) -> Tuple[Fraction, Fraction, Fraction]:
    """
    Degree-5 Taylor polynomial around 0, linearized around midpoint m = (a+b)/2:
      sin(x) in slope * x + const + [-err, +err]   for all x in [a_f, b_f].
    Uses ZERO calls to math.sin!
    """
    assert a_f <= b_f
    m = (a_f + b_f) / 2
    h = (b_f - a_f) / 2
    am = abs(m)
    mx = abs(a_f) if abs(a_f) >= abs(b_f) else abs(b_f)

    m2 = m * m
    m3 = m2 * m
    m4 = m2 * m2
    m5 = m4 * m
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2
    h5 = h4 * h

    slope = Fraction(1) - m2 / 2 + m4 / 24
    const = m3 / 3 - m5 / 30

    rem_cube = (3 * am * h2 + h3) / 6
    rem_quint = (10 * am * m2 * h2 + 10 * m2 * h3 + 5 * am * h4 + h5) / 120
    rem_lagrange = (mx ** 7) / 5040
    err = rem_cube + rem_quint + rem_lagrange
    return slope, const, err


def exact_rational_cos_envelope(a_f: Fraction, b_f: Fraction) -> Tuple[Fraction, Fraction, Fraction]:
    """
    Degree-4 Taylor polynomial around 0, linearized around midpoint m = (a+b)/2:
      cos(x) in slope * x + const + [-err, +err]   for all x in [a_f, b_f].
    Uses ZERO calls to math.cos!
    """
    assert a_f <= b_f
    m = (a_f + b_f) / 2
    h = (b_f - a_f) / 2
    am = abs(m)
    mx = abs(a_f) if abs(a_f) >= abs(b_f) else abs(b_f)

    m2 = m * m
    m3 = m2 * m
    m4 = m2 * m2
    h2 = h * h
    h3 = h2 * h
    h4 = h2 * h2

    slope = -m + m3 / 6
    const = Fraction(1) + m2 / 2 - m4 / 8

    rem_sq = h2 / 2
    rem_quart = (6 * m2 * h2 + 4 * am * h3 + h4) / 24
    rem_lagrange = (mx ** 6) / 720
    err = rem_sq + rem_quart + rem_lagrange
    return slope, const, err


def affine_bounds_on_box(
    A: List[Fraction], d: Fraction, err: Fraction,
    x_lo_f: List[Fraction], x_hi_f: List[Fraction],
) -> Tuple[Fraction, Fraction]:
    lo = d - err
    hi = d + err
    for j, aj in enumerate(A):
        if aj >= 0:
            lo += aj * x_lo_f[j]
            hi += aj * x_hi_f[j]
        else:
            lo += aj * x_hi_f[j]
            hi += aj * x_lo_f[j]
    return lo, hi


def exact_rational_bilinear_envelope(
    A_u: List[Fraction], d_u: Fraction, e_u: Fraction,
    A_v: List[Fraction], d_v: Fraction, e_v: Fraction,
    x_lo_f: List[Fraction], x_hi_f: List[Fraction],
) -> Tuple[List[Fraction], Fraction, Fraction]:
    """
    Given affine forms u(x) in A_u^T x + d_u +- e_u and v(x) in A_v^T x + d_v +- e_v on box [x_lo_f, x_hi_f],
    return exact rational linear enclosure (A_prod, d_prod, e_prod) containing u(x)*v(x) for all x in box.
    """
    u_min, u_max = affine_bounds_on_box(A_u, d_u, e_u, x_lo_f, x_hi_f)
    v_min, v_max = affine_bounds_on_box(A_v, d_v, e_v, x_lo_f, x_hi_f)
    u0 = (u_min + u_max) / 2
    h_u = (u_max - u_min) / 2
    v0 = (v_min + v_max) / 2
    h_v = (v_max - v_min) / 2

    A_p = [v0 * A_u[j] + u0 * A_v[j] for j in range(len(A_u))]
    d_p = v0 * d_u + u0 * d_v - u0 * v0
    e_p = abs(v0) * e_u + abs(u0) * e_v + h_u * h_v
    return A_p, d_p, e_p


def exact_rational_inv_envelope(
    A_g: List[Fraction], d_g: Fraction, e_g: Fraction,
    x_lo_f: List[Fraction], x_hi_f: List[Fraction],
) -> Tuple[List[Fraction], Fraction, Fraction]:
    """
    Exact rational linear enclosure for 1 / g(x) given affine g(x) in A_g^T x + d_g +- e_g with g_min > 0.
    Uses 1/g in (1/g0 - (g - g0)/g0^2 + R/2) +- R/2 where R = h_g^2 / (g0^2 * g_min).
    """
    g_min, g_max = affine_bounds_on_box(A_g, d_g, e_g, x_lo_f, x_hi_f)
    assert g_min > 0, f"Denominator non-positive on box: g_min={float(g_min)}"
    g0 = (g_min + g_max) / 2
    h_g = (g_max - g_min) / 2
    g0_sq = g0 * g0
    R = (h_g * h_g) / (g0_sq * g_min)

    A_inv = [-aj / g0_sq for aj in A_g]
    d_inv = Fraction(2) / g0 + R / 2 - d_g / g0_sq
    e_inv = e_g / g0_sq + R / 2
    return A_inv, d_inv, e_inv


def dyadic_enclose_affine(
    A: List[Fraction], d: Fraction, err: Fraction,
    x_lo_f: List[Fraction], x_hi_f: List[Fraction],
    bits: int = 32,
) -> Tuple[List[Fraction], Fraction, Fraction]:
    """
    Soundly quantize rational affine envelope (A^T x + d +- err) onto dyadic grid 2^{-bits}
    so composed Fraction denominators never grow past 2^bits, folding exact truncation
    error upward (ceil) into err. 100% mathematically sound & keeps proofs compact!
    """
    D = 1 << bits
    A_new = []
    extra = Fraction(0)
    for j, aj in enumerate(A):
        num = int((aj * D).numerator * 2 + (aj * D).denominator) // (2 * int((aj * D).denominator))
        aj_q = Fraction(num, D)
        A_new.append(aj_q)
        max_abs_x = max(abs(x_lo_f[j]), abs(x_hi_f[j]))
        extra += abs(aj - aj_q) * max_abs_x
    d_scaled = d * D
    d_num = int(d_scaled.numerator * 2 + d_scaled.denominator) // (2 * int(d_scaled.denominator))
    d_q = Fraction(d_num, D)
    extra += abs(d - d_q)
    # Ceil total error onto 2^-(bits+8) to bound error denominator cleanly too
    D_err = 1 << (bits + 8)
    tot_err = err + extra
    e_num = math.ceil(tot_err * D_err)
    return A_new, d_q, Fraction(e_num, D_err)


def compose_exact_int_affine_with_linear_dynamics(
    cert_V_y: dict,
    A_f: List[List[Fraction]],
    b_f: List[Fraction],
    e_f: List[Fraction],
    cert_V_x: dict,
    x_lo_f: List[Fraction],
    x_hi_f: List[Fraction],
) -> Tuple[Fraction, Fraction, Fraction]:
    """
    Given:
      - Upper bound on V(y): A_hi^T y + d_hi >= V(y) in scale 1 / 2^B_V (from cert_V_y)
      - Linear enclosure of dynamics: y_k in (A_f[k]^T x + b_f[k]) +- e_f[k]
      - Lower bound on V(x): A_lo^T x + d_lo <= V(x) in scale 1 / 2^B_V (from cert_V_x)
    Computes sound exact Fraction upper bound on V(f(x)) - V(x) over [x_lo_f, x_hi_f]:
      returns (max_dV_coupled, linear_diff_worst, trig_dyn_error_term).
    """
    n = len(x_lo_f)
    m = len(b_f)
    scale_A = Fraction(1, 1 << cert_V_y["B_a"])
    scale_d = Fraction(1, 1 << cert_V_y["total_bits"])
    scale_A_x = Fraction(1, 1 << cert_V_x["B_a"])
    scale_d_x = Fraction(1, 1 << cert_V_x["total_bits"])

    A_hi = [Fraction(v) * scale_A for v in cert_V_y["A_hi_int"]]
    d_hi = Fraction(cert_V_y["d_hi_int"]) * scale_d
    A_lo = [Fraction(v) * scale_A_x for v in cert_V_x["A_lo_int"]]
    d_lo = Fraction(cert_V_x["d_lo_int"]) * scale_d_x

    A_diff = []
    for j in range(n):
        c_y = sum(A_hi[k] * A_f[k][j] for k in range(m))
        A_diff.append(c_y - A_lo[j])

    c_diff = d_hi + sum(A_hi[k] * b_f[k] for k in range(m)) - d_lo
    dyn_err = sum(abs(A_hi[k]) * e_f[k] for k in range(m))

    lin_max = c_diff
    for j, aj in enumerate(A_diff):
        lin_max += aj * (x_hi_f[j] if aj >= 0 else x_lo_f[j])

    max_dV = lin_max + dyn_err
    return max_dV, lin_max, dyn_err
