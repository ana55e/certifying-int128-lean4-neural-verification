/*
 * fast_int_kernel.c
 * See build_kernels.ps1 for the build flags and test_fast_verifier.py for regression tests.
 * Zero-Trust Pure-Integer (__int128) Backward CROWN & beta-CROWN Verifier Kernel.
 * Implements Lemma 1 (Endpoint-Convexity Upper-Chord Soundness, zero remainder loss),
 * Theorem 1 (Directed Floor-Division Affine & Lower-Slope Soundness), exact integer
 * beta-CROWN Lagrangian split multipliers, and infeasible branch detection (`rc = 1`)
 * bit-for-bit with overflow checks (`rc = -2` triggers BigInt fallback in Python).
 *
 * Compile (MinGW GCC 12+):
 *   gcc -O3 -shared -static-libgcc -o fast_int_kernel.dll fast_int_kernel.c
 */

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef __int128 i128;
typedef unsigned __int128 u128;

#define RC_OK 0
#define RC_INFEASIBLE 1
#define RC_BAD_ARGS -1
#define RC_OVERFLOW -2
#define RC_OOM -3

static inline i128 i128_min_val(void) {
    return (i128)(((u128)1) << 127);
}

static inline void pack_i128(i128 v, int64_t *hi, uint64_t *lo) {
    u128 uv = (u128)v;
    *lo = (uint64_t)uv;
    *hi = (int64_t)(uv >> 64);
}

static inline i128 neg_i128_checked(i128 v, int *ovf) {
    i128 res;
    if (__builtin_sub_overflow((i128)0, v, &res)) {
        *ovf = 1;
        return 0;
    }
    return res;
}

/* Exact floor division toward -infinity for divisor d > 0 (matches Python //). */
static inline i128 floor_div_pos(i128 a, i128 d) {
    i128 q = a / d;
    i128 r = a % d;
    if (r < 0) {
        q -= 1;
    }
    return q;
}

static inline i128 shift_left_checked(i128 v, int shift, int *ovf) {
    if (shift == 0) return v;
    if (shift < 0) {
        int rshift = -shift;
        if (rshift >= 127) {
            return (v < 0) ? (i128)-1 : (i128)0;
        }
        return floor_div_pos(v, ((i128)1) << rshift);
    }
    if (shift >= 120) {
        if (v != 0) *ovf = 1;
        return 0;
    }
    i128 max_safe = (((i128)1) << (124 - shift));
    if (v > max_safe || v < -max_safe) {
        *ovf = 1;
        return 0;
    }
    return v * (((i128)1) << shift);
}

static inline i128 mul_i128_checked(i128 a, i128 b, int *ovf) {
    i128 res;
    if (__builtin_mul_overflow(a, b, &res)) {
        *ovf = 1;
        return 0;
    }
    return res;
}

static inline i128 add_i128_checked(i128 a, i128 b, int *ovf) {
    i128 res;
    if (__builtin_add_overflow(a, b, &res)) {
        *ovf = 1;
        return 0;
    }
    return res;
}

static inline i128 sub_i128_checked(i128 a, i128 b, int *ovf) {
    i128 res;
    if (__builtin_sub_overflow(a, b, &res)) {
        *ovf = 1;
        return 0;
    }
    return res;
}

/* Core backward pass matching exact integer CROWN & beta-CROWN for L_sub layers. */
static int int_backward_pass_core(
    int L_sub,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    i128 D_w,
    int B_shift_w,
    const i128 *x_lo_b,
    const i128 *x_hi_b,
    i128 *const *l_b,       /* [num_hidden_sub][dim] */
    i128 *const *u_b,       /* [num_hidden_sub][dim] */
    const int64_t *target_c,
    i128 D_a,
    i128 D_lam,
    int has_kappa,
    const int64_t *kappa_flat,
    const int32_t *h_offsets,
    int has_split,
    const int32_t *split_flat,
    int has_beta,
    const int64_t *beta_flat,
    int max_dim,
    i128 *bufA,
    i128 *bufB,
    i128 *out_lb,
    i128 *out_d,
    i128 *out_A0
) {
    int ovf = 0;
    int num_hidden = L_sub - 1;
    int last_l = L_sub - 1;
    int d_out_last = dims[L_sub];
    int d_in_last = dims[last_l];

    for (int i = 0; i < d_out_last; ++i) {
        bufA[i] = mul_i128_checked((i128)target_c[i], D_a, &ovf);
    }
    if (ovf) return RC_OVERFLOW;

    i128 d_int = 0;
    const int64_t *W_last = W_flat + w_offsets[last_l];
    const int64_t *b_last = b_flat + b_offsets[last_l];

    i128 bias_acc = 0;
    for (int i = 0; i < d_out_last; ++i) {
        i128 prod = mul_i128_checked(bufA[i], (i128)b_last[i], &ovf);
        bias_acc = add_i128_checked(bias_acc, prod, &ovf);
    }
    i128 bias_shifted = shift_left_checked(bias_acc, B_shift_w, &ovf);
    d_int = add_i128_checked(d_int, bias_shifted, &ovf);
    if (ovf) return RC_OVERFLOW;

    for (int j = 0; j < d_in_last; ++j) {
        i128 S_j = 0;
        for (int i = 0; i < d_out_last; ++i) {
            i128 ai = bufA[i];
            if (ai != 0) {
                i128 prod = mul_i128_checked(ai, (i128)W_last[i * d_in_last + j], &ovf);
                S_j = add_i128_checked(S_j, prod, &ovf);
            }
        }
        i128 a_j = floor_div_pos(S_j, D_w);
        i128 r_j = sub_i128_checked(S_j, mul_i128_checked(a_j, D_w, &ovf), &ovf);
        bufB[j] = a_j;
        if (r_j != 0) {
            i128 prev_lj;
            if (num_hidden > 0) {
                i128 lv = l_b[num_hidden - 1][j];
                prev_lj = (lv > 0) ? lv : 0;
            } else {
                prev_lj = x_lo_b[j];
            }
            i128 rprod = mul_i128_checked(r_j, prev_lj, &ovf);
            d_int = add_i128_checked(d_int, floor_div_pos(rprod, D_w), &ovf);
        }
        if (ovf) return RC_OVERFLOW;
    }

    memcpy(bufA, bufB, (size_t)d_in_last * sizeof(i128));

    for (int l_idx = num_hidden - 1; l_idx >= 0; --l_idx) {
        const i128 *ls = l_b[l_idx];
        const i128 *us = u_b[l_idx];
        int m = dims[l_idx + 1];
        int h_off = h_offsets[l_idx];

        for (int i = 0; i < m; ++i) {
            i128 ai = bufA[i];
            i128 li = ls[i];
            i128 ui = us[i];
            int st = has_split ? split_flat[h_off + i] : -1;
            i128 beta_i = (has_split && has_beta && (st == 0 || st == 1) && beta_flat[h_off + i] > 0)
                              ? (i128)beta_flat[h_off + i]
                              : (i128)0;

            i128 ap = 0;
            if (st == 1) {
                /* Constraint z_hat >= 0 => ReLU(z_hat) = z_hat, and -beta_i * z_hat <= 0. */
                ap = sub_i128_checked(ai, beta_i, &ovf);
            } else if (st == 0) {
                /* Constraint z_hat <= 0 => ReLU(z_hat) = 0, and +beta_i * z_hat <= 0. */
                ap = beta_i;
            } else if (ai == 0) {
                ap = 0;
            } else if (li >= 0) {
                ap = ai;
            } else if (ui <= 0) {
                ap = 0;
            } else if (ai > 0) {
                i128 kap;
                if (has_kappa) {
                    kap = (i128)kappa_flat[h_off + i];
                    if (kap < 0) kap = 0;
                    else if (kap > D_lam) kap = D_lam;
                } else {
                    i128 neg_li = neg_i128_checked(li, &ovf);
                    kap = (!ovf && ui >= neg_li) ? D_lam : 0;
                }
                i128 p = mul_i128_checked(ai, kap, &ovf);
                i128 a_tilde = floor_div_pos(p, D_lam);
                i128 rem = sub_i128_checked(p, mul_i128_checked(a_tilde, D_lam, &ovf), &ovf);
                ap = a_tilde;
                if (rem != 0) {
                    i128 rli = mul_i128_checked(rem, li, &ovf);
                    d_int = add_i128_checked(d_int, floor_div_pos(rli, D_lam), &ovf);
                }
            } else {
                i128 abs_a = neg_i128_checked(ai, &ovf);
                i128 denom = sub_i128_checked(ui, li, &ovf);
                i128 kap;
                if (!ovf && denom > 0) {
                    kap = floor_div_pos(mul_i128_checked(ui, D_lam, &ovf), denom);
                } else {
                    kap = D_lam / 2;
                }
                if (kap < 0) kap = 0;
                else if (kap > D_lam) kap = D_lam;

                i128 q = floor_div_pos(mul_i128_checked(abs_a, kap, &ovf), D_lam);
                i128 neg_q = neg_i128_checked(q, &ovf);
                ap = neg_q;
                i128 term_lo = mul_i128_checked(neg_q, li, &ovf);
                i128 term_hi = mul_i128_checked(sub_i128_checked(abs_a, q, &ovf), ui, &ovf);
                i128 exc = (term_lo >= term_hi) ? term_lo : term_hi;
                d_int = sub_i128_checked(d_int, exc, &ovf);
            }
            bufB[i] = ap;
            if (ovf) return RC_OVERFLOW;
        }

        /* Affine backward step at layer l_idx */
        const int64_t *W = W_flat + w_offsets[l_idx];
        const int64_t *b = b_flat + b_offsets[l_idx];
        i128 bacc = 0;
        for (int i = 0; i < m; ++i) {
            if (bufB[i] != 0) {
                bacc = add_i128_checked(bacc, mul_i128_checked(bufB[i], (i128)b[i], &ovf), &ovf);
            }
        }
        d_int = add_i128_checked(d_int, shift_left_checked(bacc, B_shift_w, &ovf), &ovf);
        if (ovf) return RC_OVERFLOW;

        int d_in = dims[l_idx];
        for (int j = 0; j < d_in; ++j) {
            i128 S_j = 0;
            for (int i = 0; i < m; ++i) {
                i128 ap = bufB[i];
                if (ap != 0) {
                    S_j = add_i128_checked(S_j, mul_i128_checked(ap, (i128)W[i * d_in + j], &ovf), &ovf);
                }
            }
            i128 a_j = floor_div_pos(S_j, D_w);
            i128 r_j = sub_i128_checked(S_j, mul_i128_checked(a_j, D_w, &ovf), &ovf);
            bufA[j] = a_j;
            if (r_j != 0) {
                i128 prev_lj;
                if (l_idx > 0) {
                    i128 lv = l_b[l_idx - 1][j];
                    prev_lj = (lv > 0) ? lv : 0;
                } else {
                    prev_lj = x_lo_b[j];
                }
                i128 rprod = mul_i128_checked(r_j, prev_lj, &ovf);
                d_int = add_i128_checked(d_int, floor_div_pos(rprod, D_w), &ovf);
            }
            if (ovf) return RC_OVERFLOW;
        }
    }

    int d0 = dims[0];
    i128 lb_int = d_int;
    for (int j = 0; j < d0; ++j) {
        i128 aj = bufA[j];
        out_A0[j] = aj;
        i128 xv = (aj >= 0) ? x_lo_b[j] : x_hi_b[j];
        lb_int = add_i128_checked(lb_int, mul_i128_checked(aj, xv, &ovf), &ovf);
        if (ovf) return RC_OVERFLOW;
    }
    *out_lb = lb_int;
    *out_d = d_int;
    return RC_OK;
}

static int verify_single_box_internal(
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    int w_bits,
    int x_bits,
    int B_work,
    int B_a,
    int B_lam,
    const int64_t *x_lo_int,
    const int64_t *x_hi_int,
    const int64_t *target_c,
    int has_kappa_lo,
    const int64_t *kappa_lo_flat,
    int has_kappa_hi,
    const int64_t *kappa_hi_flat,
    int has_split,
    const int32_t *split_flat,
    int has_beta_lo,
    const int64_t *beta_lo_flat,
    int has_beta_hi,
    const int64_t *beta_hi_flat,
    int compute_upper,
    int64_t *out_lb_hi, uint64_t *out_lb_lo,
    int64_t *out_d_lo_hi, uint64_t *out_d_lo_lo,
    int64_t *out_A_lo_hi, uint64_t *out_A_lo_lo,
    int64_t *out_ub_hi, uint64_t *out_ub_lo,
    int64_t *out_d_hi_hi, uint64_t *out_d_hi_lo,
    int64_t *out_A_hi_hi, uint64_t *out_A_hi_lo,
    int64_t *out_preact_lo_hi, uint64_t *out_preact_lo_lo,
    int64_t *out_preact_ub_hi, uint64_t *out_preact_ub_lo
) {
    if (w_bits < 0 || x_bits < 0 || B_work < 0 || B_a < 0 || B_lam < 0 ||
        B_work < x_bits || B_work < w_bits || num_layers <= 0) return RC_BAD_ARGS;
    int shift_x = B_work - x_bits;
    int B_shift_w = B_work - w_bits;
    if (w_bits >= 62 || B_a >= 62 || B_lam >= 62 || B_work >= 62) return RC_OVERFLOW;

    i128 D_w = ((i128)1) << w_bits;
    i128 D_a = ((i128)1) << B_a;
    i128 D_lam = ((i128)1) << B_lam;
    int num_hidden = num_layers - 1;

    int max_dim = 0;
    int total_hidden = 0;
    for (int l = 0; l <= num_layers; ++l) {
        if (dims[l] > max_dim) max_dim = dims[l];
    }
    for (int l = 0; l < num_hidden; ++l) {
        total_hidden += dims[l + 1];
    }

    int d0 = dims[0];
    int dL = dims[num_layers];

    i128 *x_lo_b = (i128 *)malloc((size_t)d0 * sizeof(i128));
    i128 *x_hi_b = (i128 *)malloc((size_t)d0 * sizeof(i128));
    i128 *cur_l = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *cur_u = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *nl = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *nu = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *bufA = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *bufB = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *tmpA0 = (i128 *)malloc((size_t)d0 * sizeof(i128));
    int64_t *unit_c = (int64_t *)calloc((size_t)max_dim, sizeof(int64_t));
    int64_t *neg_c = (int64_t *)malloc((size_t)dL * sizeof(int64_t));

    i128 *ibp_pool = (total_hidden > 0) ? (i128 *)malloc((size_t)(2 * total_hidden) * sizeof(i128)) : NULL;
    i128 *bnd_pool = (total_hidden > 0) ? (i128 *)malloc((size_t)(2 * total_hidden) * sizeof(i128)) : NULL;
    i128 **l_b = (num_hidden > 0) ? (i128 **)malloc((size_t)num_hidden * sizeof(i128 *)) : NULL;
    i128 **u_b = (num_hidden > 0) ? (i128 **)malloc((size_t)num_hidden * sizeof(i128 *)) : NULL;
    i128 **ibp_l = (num_hidden > 0) ? (i128 **)malloc((size_t)num_hidden * sizeof(i128 *)) : NULL;
    i128 **ibp_u = (num_hidden > 0) ? (i128 **)malloc((size_t)num_hidden * sizeof(i128 *)) : NULL;

    if (!x_lo_b || !x_hi_b || !cur_l || !cur_u || !nl || !nu || !bufA || !bufB || !tmpA0 || !unit_c || !neg_c ||
        (total_hidden > 0 && (!ibp_pool || !bnd_pool)) ||
        (num_hidden > 0 && (!l_b || !u_b || !ibp_l || !ibp_u))) {
        free(x_lo_b); free(x_hi_b); free(cur_l); free(cur_u); free(nl); free(nu);
        free(bufA); free(bufB); free(tmpA0); free(unit_c); free(neg_c);
        free(ibp_pool); free(bnd_pool); free(l_b); free(u_b); free(ibp_l); free(ibp_u);
        return RC_OOM;
    }

    int rc = RC_OK;
    int ovf = 0;
    for (int j = 0; j < d0; ++j) {
        x_lo_b[j] = shift_left_checked((i128)x_lo_int[j], shift_x, &ovf);
        x_hi_b[j] = shift_left_checked((i128)x_hi_int[j], shift_x, &ovf);
        if (ovf) { rc = RC_OVERFLOW; goto cleanup; }
        if (x_hi_b[j] < x_lo_b[j]) { rc = RC_BAD_ARGS; goto cleanup; }
        cur_l[j] = x_lo_b[j];
        cur_u[j] = x_hi_b[j];
    }

    for (int l = 0; l < num_hidden; ++l) {
        ibp_l[l] = ibp_pool + h_offsets[l];
        ibp_u[l] = ibp_pool + total_hidden + h_offsets[l];
        l_b[l] = bnd_pool + h_offsets[l];
        u_b[l] = bnd_pool + total_hidden + h_offsets[l];
    }

    /* 1. Pure-Integer IBP with infeasible split detection */
    for (int l_idx = 0; l_idx < num_hidden; ++l_idx) {
        const int64_t *W = W_flat + w_offsets[l_idx];
        const int64_t *b = b_flat + b_offsets[l_idx];
        int m = dims[l_idx + 1];
        int d_in = dims[l_idx];
        int h_off = h_offsets[l_idx];

        for (int i = 0; i < m; ++i) {
            i128 b_scaled = shift_left_checked((i128)b[i], B_shift_w, &ovf);
            i128 lo_num = 0, hi_num = 0;
            for (int j = 0; j < d_in; ++j) {
                i128 wij = (i128)W[i * d_in + j];
                if (wij >= 0) {
                    lo_num = add_i128_checked(lo_num, mul_i128_checked(wij, cur_l[j], &ovf), &ovf);
                    hi_num = add_i128_checked(hi_num, mul_i128_checked(wij, cur_u[j], &ovf), &ovf);
                } else {
                    lo_num = add_i128_checked(lo_num, mul_i128_checked(wij, cur_u[j], &ovf), &ovf);
                    hi_num = add_i128_checked(hi_num, mul_i128_checked(wij, cur_l[j], &ovf), &ovf);
                }
            }
            i128 neg_hi = neg_i128_checked(hi_num, &ovf);
            if (ovf) { rc = RC_OVERFLOW; goto cleanup; }
            i128 lo_i = add_i128_checked(floor_div_pos(lo_num, D_w), b_scaled, &ovf);
            i128 neg_div_hi = floor_div_pos(neg_hi, D_w);
            i128 ub_raw = neg_i128_checked(neg_div_hi, &ovf);
            i128 hi_i = add_i128_checked(ub_raw, b_scaled, &ovf);
            if (ovf) { rc = RC_OVERFLOW; goto cleanup; }

            int st = has_split ? split_flat[h_off + i] : -1;
            if (st == 1 && lo_i < 0) lo_i = 0;
            if (st == 0 && hi_i > 0) hi_i = 0;
            if (hi_i < lo_i) {
                rc = RC_INFEASIBLE;
                goto cleanup;
            }
            ibp_l[l_idx][i] = lo_i;
            ibp_u[l_idx][i] = hi_i;
            nl[i] = lo_i;
            nu[i] = hi_i;
        }
        for (int i = 0; i < m; ++i) {
            cur_l[i] = (nl[i] > 0) ? nl[i] : 0;
            cur_u[i] = (nu[i] > 0) ? nu[i] : 0;
        }
    }

    /* 2. Progressive pure-integer backward pre-activation bounds */
    if (num_hidden > 0) {
        memcpy(l_b[0], ibp_l[0], (size_t)dims[1] * sizeof(i128));
        memcpy(u_b[0], ibp_u[0], (size_t)dims[1] * sizeof(i128));
    }
    for (int l_idx = 1; l_idx < num_hidden; ++l_idx) {
        int m = dims[l_idx + 1];
        int h_off = h_offsets[l_idx];
        for (int i = 0; i < m; ++i) {
            i128 lb_big = 0, neg_ub_big = 0, dummy_d = 0;
            unit_c[i] = 1;
            rc = int_backward_pass_core(
                l_idx + 1, dims, W_flat, w_offsets, b_flat, b_offsets,
                D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, unit_c,
                D_a, D_lam, 0, NULL, h_offsets, has_split, split_flat, 0, NULL,
                max_dim, bufA, bufB, &lb_big, &dummy_d, tmpA0
            );
            if (rc != RC_OK) goto cleanup;

            unit_c[i] = -1;
            rc = int_backward_pass_core(
                l_idx + 1, dims, W_flat, w_offsets, b_flat, b_offsets,
                D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, unit_c,
                D_a, D_lam, 0, NULL, h_offsets, has_split, split_flat, 0, NULL,
                max_dim, bufA, bufB, &neg_ub_big, &dummy_d, tmpA0
            );
            unit_c[i] = 0;
            if (rc != RC_OK) goto cleanup;

            i128 lb_i = floor_div_pos(lb_big, D_a);
            i128 raw_neg_ub = floor_div_pos(neg_ub_big, D_a);
            i128 ub_i = neg_i128_checked(raw_neg_ub, &ovf);
            if (ovf) { rc = RC_OVERFLOW; goto cleanup; }

            i128 lo_f = (ibp_l[l_idx][i] >= lb_i) ? ibp_l[l_idx][i] : lb_i;
            i128 hi_f = (ibp_u[l_idx][i] <= ub_i) ? ibp_u[l_idx][i] : ub_i;
            int st = has_split ? split_flat[h_off + i] : -1;
            if (st == 1 && lo_f < 0) lo_f = 0;
            if (st == 0 && hi_f > 0) hi_f = 0;
            if (hi_f < lo_f) {
                rc = RC_INFEASIBLE;
                goto cleanup;
            }
            l_b[l_idx][i] = lo_f;
            u_b[l_idx][i] = hi_f;
        }
    }

    if (out_preact_lo_hi && out_preact_lo_lo && out_preact_ub_hi && out_preact_ub_lo) {
        for (int k = 0; k < total_hidden; ++k) {
            pack_i128(bnd_pool[k], &out_preact_lo_hi[k], &out_preact_lo_lo[k]);
            pack_i128(bnd_pool[total_hidden + k], &out_preact_ub_hi[k], &out_preact_ub_lo[k]);
        }
    }

    /* 3. Final output lower bound */
    i128 lb_int = 0, d_lo = 0;
    rc = int_backward_pass_core(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets,
        D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, target_c,
        D_a, D_lam, has_kappa_lo, kappa_lo_flat, h_offsets, has_split, split_flat,
        has_beta_lo, beta_lo_flat, max_dim, bufA, bufB, &lb_int, &d_lo, tmpA0
    );
    if (rc != RC_OK) goto cleanup;

    pack_i128(lb_int, out_lb_hi, out_lb_lo);
    pack_i128(d_lo, out_d_lo_hi, out_d_lo_lo);
    for (int j = 0; j < d0; ++j) {
        pack_i128(tmpA0[j], &out_A_lo_hi[j], &out_A_lo_lo[j]);
    }

    /* 4. Optional output upper bound reusing l_b, u_b */
    if (compute_upper) {
        for (int i = 0; i < dL; ++i) {
            if (target_c[i] == INT64_MIN) { rc = RC_OVERFLOW; goto cleanup; }
            neg_c[i] = -target_c[i];
        }
        i128 lb_neg = 0, d_neg = 0;
        rc = int_backward_pass_core(
            num_layers, dims, W_flat, w_offsets, b_flat, b_offsets,
            D_w, B_shift_w, x_lo_b, x_hi_b, l_b, u_b, neg_c,
            D_a, D_lam, has_kappa_hi, kappa_hi_flat, h_offsets, has_split, split_flat,
            has_beta_hi, beta_hi_flat, max_dim, bufA, bufB, &lb_neg, &d_neg, tmpA0
        );
        if (rc != RC_OK) goto cleanup;
        i128 ub_out = neg_i128_checked(lb_neg, &ovf);
        i128 d_out = neg_i128_checked(d_neg, &ovf);
        if (ovf) { rc = RC_OVERFLOW; goto cleanup; }
        pack_i128(ub_out, out_ub_hi, out_ub_lo);
        pack_i128(d_out, out_d_hi_hi, out_d_hi_lo);
        for (int j = 0; j < d0; ++j) {
            i128 neg_a0 = neg_i128_checked(tmpA0[j], &ovf);
            if (ovf) { rc = RC_OVERFLOW; goto cleanup; }
            pack_i128(neg_a0, &out_A_hi_hi[j], &out_A_hi_lo[j]);
        }
    }

cleanup:
    free(x_lo_b); free(x_hi_b); free(cur_l); free(cur_u); free(nl); free(nu);
    free(bufA); free(bufB); free(tmpA0); free(unit_c); free(neg_c);
    free(ibp_pool); free(bnd_pool); free(l_b); free(u_b); free(ibp_l); free(ibp_u);
    return rc;
}

EXPORT int int_verify_linear_bounds_c(
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    int w_bits,
    int x_bits,
    int B_work,
    int B_a,
    int B_lam,
    const int64_t *x_lo_int,
    const int64_t *x_hi_int,
    const int64_t *target_c,
    int has_kappa_lo,
    const int64_t *kappa_lo_flat,
    int has_kappa_hi,
    const int64_t *kappa_hi_flat,
    int has_split,
    const int32_t *split_flat,
    int compute_upper,
    int64_t *out_lb_hi, uint64_t *out_lb_lo,
    int64_t *out_d_lo_hi, uint64_t *out_d_lo_lo,
    int64_t *out_A_lo_hi, uint64_t *out_A_lo_lo,
    int64_t *out_ub_hi, uint64_t *out_ub_lo,
    int64_t *out_d_hi_hi, uint64_t *out_d_hi_lo,
    int64_t *out_A_hi_hi, uint64_t *out_A_hi_lo,
    int64_t *out_preact_lo_hi, uint64_t *out_preact_lo_lo,
    int64_t *out_preact_ub_hi, uint64_t *out_preact_ub_lo
) {
    return verify_single_box_internal(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        w_bits, x_bits, B_work, B_a, B_lam,
        x_lo_int, x_hi_int, target_c,
        has_kappa_lo, kappa_lo_flat, has_kappa_hi, kappa_hi_flat,
        has_split, split_flat, 0, NULL, 0, NULL, compute_upper,
        out_lb_hi, out_lb_lo, out_d_lo_hi, out_d_lo_lo, out_A_lo_hi, out_A_lo_lo,
        out_ub_hi, out_ub_lo, out_d_hi_hi, out_d_hi_lo, out_A_hi_hi, out_A_hi_lo,
        out_preact_lo_hi, out_preact_lo_lo, out_preact_ub_hi, out_preact_ub_lo
    );
}

EXPORT int int_verify_linear_bounds_beta_c(
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    int w_bits,
    int x_bits,
    int B_work,
    int B_a,
    int B_lam,
    const int64_t *x_lo_int,
    const int64_t *x_hi_int,
    const int64_t *target_c,
    int has_kappa_lo,
    const int64_t *kappa_lo_flat,
    int has_kappa_hi,
    const int64_t *kappa_hi_flat,
    int has_split,
    const int32_t *split_flat,
    int has_beta_lo,
    const int64_t *beta_lo_flat,
    int has_beta_hi,
    const int64_t *beta_hi_flat,
    int compute_upper,
    int64_t *out_lb_hi, uint64_t *out_lb_lo,
    int64_t *out_d_lo_hi, uint64_t *out_d_lo_lo,
    int64_t *out_A_lo_hi, uint64_t *out_A_lo_lo,
    int64_t *out_ub_hi, uint64_t *out_ub_lo,
    int64_t *out_d_hi_hi, uint64_t *out_d_hi_lo,
    int64_t *out_A_hi_hi, uint64_t *out_A_hi_lo,
    int64_t *out_preact_lo_hi, uint64_t *out_preact_lo_lo,
    int64_t *out_preact_ub_hi, uint64_t *out_preact_ub_lo
) {
    return verify_single_box_internal(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        w_bits, x_bits, B_work, B_a, B_lam,
        x_lo_int, x_hi_int, target_c,
        has_kappa_lo, kappa_lo_flat, has_kappa_hi, kappa_hi_flat,
        has_split, split_flat, has_beta_lo, beta_lo_flat, has_beta_hi, beta_hi_flat,
        compute_upper,
        out_lb_hi, out_lb_lo, out_d_lo_hi, out_d_lo_lo, out_A_lo_hi, out_A_lo_lo,
        out_ub_hi, out_ub_lo, out_d_hi_hi, out_d_hi_lo, out_A_hi_hi, out_A_hi_lo,
        out_preact_lo_hi, out_preact_lo_lo, out_preact_ub_hi, out_preact_ub_lo
    );
}

EXPORT int int_verify_batch_boxes_v2_c(
    int num_boxes,
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    int w_bits,
    int x_bits,
    int B_work,
    int B_a,
    int B_lam,
    const int64_t *x_lo_batch,     /* [num_boxes * d0] */
    const int64_t *x_hi_batch,     /* [num_boxes * d0] */
    const int64_t *target_c,
    int has_kappa_lo,
    const int64_t *kappa_lo_batch, /* [num_boxes * total_hidden] */
    int compute_upper,
    int64_t *out_lb_hi, uint64_t *out_lb_lo,
    int64_t *out_d_lo_hi, uint64_t *out_d_lo_lo,
    int64_t *out_A_lo_hi, uint64_t *out_A_lo_lo,
    int64_t *out_ub_hi, uint64_t *out_ub_lo,
    int64_t *out_d_hi_hi, uint64_t *out_d_hi_lo,
    int64_t *out_A_hi_hi, uint64_t *out_A_hi_lo,
    int32_t *out_statuses
) {
    int d0 = dims[0];
    int total_hidden = 0;
    for (int l = 0; l < num_layers - 1; ++l) total_hidden += dims[l + 1];

    int all_ok = 0;
    for (int k = 0; k < num_boxes; ++k) {
        const int64_t *kap_k = (has_kappa_lo && kappa_lo_batch && total_hidden > 0)
                                   ? (kappa_lo_batch + (size_t)k * (size_t)total_hidden)
                                   : NULL;
        int rc = verify_single_box_internal(
            num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
            w_bits, x_bits, B_work, B_a, B_lam,
            x_lo_batch + (size_t)k * d0,
            x_hi_batch + (size_t)k * d0,
            target_c,
            (kap_k != NULL) ? 1 : 0, kap_k,
            0, NULL, 0, NULL, 0, NULL, 0, NULL, compute_upper,
            &out_lb_hi[k], &out_lb_lo[k],
            &out_d_lo_hi[k], &out_d_lo_lo[k],
            out_A_lo_hi + (size_t)k * d0, out_A_lo_lo + (size_t)k * d0,
            compute_upper ? &out_ub_hi[k] : NULL,
            compute_upper ? &out_ub_lo[k] : NULL,
            compute_upper ? &out_d_hi_hi[k] : NULL,
            compute_upper ? &out_d_hi_lo[k] : NULL,
            compute_upper ? out_A_hi_hi + (size_t)k * d0 : NULL,
            compute_upper ? out_A_hi_lo + (size_t)k * d0 : NULL,
            NULL, NULL, NULL, NULL
        );
        out_statuses[k] = rc;
        if (rc != 0) all_ok = rc;
    }
    return all_ok;
}

EXPORT int int_verify_batch_boxes_c(
    int num_boxes,
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    int w_bits,
    int x_bits,
    int B_work,
    int B_a,
    int B_lam,
    const int64_t *x_lo_batch,     /* [num_boxes * d0] */
    const int64_t *x_hi_batch,     /* [num_boxes * d0] */
    const int64_t *target_c,
    int compute_upper,
    int64_t *out_lb_hi, uint64_t *out_lb_lo,
    int64_t *out_d_lo_hi, uint64_t *out_d_lo_lo,
    int64_t *out_A_lo_hi, uint64_t *out_A_lo_lo,
    int64_t *out_ub_hi, uint64_t *out_ub_lo,
    int64_t *out_d_hi_hi, uint64_t *out_d_hi_lo,
    int64_t *out_A_hi_hi, uint64_t *out_A_hi_lo,
    int32_t *out_statuses
) {
    return int_verify_batch_boxes_v2_c(
        num_boxes, num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        w_bits, x_bits, B_work, B_a, B_lam,
        x_lo_batch, x_hi_batch, target_c, 0, NULL, compute_upper,
        out_lb_hi, out_lb_lo, out_d_lo_hi, out_d_lo_lo, out_A_lo_hi, out_A_lo_lo,
        out_ub_hi, out_ub_lo, out_d_hi_hi, out_d_hi_lo, out_A_hi_hi, out_A_hi_lo,
        out_statuses
    );
}

EXPORT int int_forward_eval_c(
    int num_layers,
    const int32_t *dims,
    const int64_t *W_flat,
    const int32_t *w_offsets,
    const int64_t *b_flat,
    const int32_t *b_offsets,
    int w_bits,
    int x_bits,
    const int64_t *x_int,
    int64_t *out_y_hi,
    uint64_t *out_y_lo,
    int *out_scale_bits
) {
    int ovf = 0;
    int max_dim = 0;
    for (int l = 0; l <= num_layers; ++l) {
        if (dims[l] > max_dim) max_dim = dims[l];
    }
    i128 *cur = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    i128 *nxt = (i128 *)malloc((size_t)max_dim * sizeof(i128));
    if (!cur || !nxt) { free(cur); free(nxt); return RC_OOM; }

    for (int j = 0; j < dims[0]; ++j) cur[j] = (i128)x_int[j];
    int scale_bits = x_bits;

    for (int l = 0; l < num_layers; ++l) {
        scale_bits += w_bits;
        int d_in = dims[l];
        int d_out = dims[l + 1];
        const int64_t *W = W_flat + w_offsets[l];
        const int64_t *b = b_flat + b_offsets[l];
        int b_shift = scale_bits - w_bits;

        for (int i = 0; i < d_out; ++i) {
            i128 acc = shift_left_checked((i128)b[i], b_shift, &ovf);
            for (int j = 0; j < d_in; ++j) {
                acc = add_i128_checked(acc, mul_i128_checked((i128)W[i * d_in + j], cur[j], &ovf), &ovf);
            }
            if (ovf) { free(cur); free(nxt); return RC_OVERFLOW; }
            if (l < num_layers - 1 && acc < 0) acc = 0;
            nxt[i] = acc;
        }
        memcpy(cur, nxt, (size_t)d_out * sizeof(i128));
    }

    for (int i = 0; i < dims[num_layers]; ++i) {
        pack_i128(cur[i], &out_y_hi[i], &out_y_lo[i]);
    }
    *out_scale_bits = scale_bits;
    free(cur);
    free(nxt);
    return RC_OK;
}
