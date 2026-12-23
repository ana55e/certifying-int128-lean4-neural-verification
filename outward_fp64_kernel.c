/*
 * outward_fp64_kernel.c
 * See build_kernels.ps1 for the build flags and test_fast_verifier.py for regression tests.
 * ERAN/DeepPoly-style IEEE-754 Single-Mode Outward-Rounded Double (`FE_UPWARD` + exact
 * IEEE negation trick `-rn_up((-a) + (-b)) <= a + b`) CROWN & beta-CROWN Baseline.
 * Eliminates inner-loop fesetround() pipeline flushes while preserving 100% IEEE soundness,
 * supports infeasible split detection (`rc = 1`), and provides batched box verification.
 *
 * Compile in a separate TU with strict IEEE rounding flags:
 *   gcc -O2 -frounding-math -fno-fast-math -shared -static-libgcc -o outward_fp64_kernel.dll outward_fp64_kernel.c
 */

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FENV_ACCESS ON

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define RC_OK 0
#define RC_INFEASIBLE 1
#define RC_BAD_ARGS -1
#define RC_OOM -3

EXPORT int test_rounding_modes_c(void) {
    int orig = fegetround();
    volatile double a = 1.0, b = 3.0;
    volatile double d_min = DBL_MIN, d_half = 0.5;
    fesetround(FE_DOWNWARD);
    volatile double down = a / b;
    fesetround(FE_UPWARD);
    volatile double up = a / b;
    volatile double sub = d_min * d_half;
    fesetround(orig);
    return (down < up && sub > 0.0) ? 1 : 0;
}

/*
 * Requires active rounding mode = FE_UPWARD!
 * Stores upper bounds on -Al_true (`nAl >= -Al_true`) and +Au_true (`Au >= Au_true`)
 * so every addition and multiplication rounds monotonically outward in ONE rounding mode.
 */
static int outward_backward_pass_upward(
    int L_sub,
    const int32_t *dims,
    const double *W_flat,
    const int32_t *w_offsets,
    const double *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    const double *x_lo,
    const double *x_hi,
    double *const *l_b,
    double *const *u_b,
    const double *target_c,
    int has_alpha,
    const double *alpha_flat,
    int has_split,
    const int32_t *split_flat,
    int has_beta,
    const double *beta_flat,
    int max_dim,
    double *nAl, double *Au,
    double *nAl_n, double *Au_n,
    double *out_lb,
    double *out_d_lo,
    double *out_Al0,
    double *out_Au0
) {
    int num_hidden = L_sub - 1;
    int last_l = L_sub - 1;
    int d_out = dims[L_sub];
    int d_in = dims[last_l];

    for (int i = 0; i < d_out; ++i) {
        nAl[i] = -target_c[i];
        Au[i] = target_c[i];
    }

    const double *W_last = W_flat + w_offsets[last_l];
    const double *b_last = b_flat + b_offsets[last_l];

    /* Maintain neg_d_lo >= -d_lo_true */
    double neg_d_lo = 0.0;
    for (int i = 0; i < d_out; ++i) {
        double bi = b_last[i];
        /* -(a_i * bi) <= (bi >= 0 ? (-Al_i)*bi : Au_i*(-bi)) */
        neg_d_lo += (bi >= 0.0) ? (nAl[i] * bi) : (Au[i] * (-bi));
    }

    for (int j = 0; j < d_in; ++j) {
        double s_nlo = 0.0;
        double s_hi = 0.0;
        for (int i = 0; i < d_out; ++i) {
            double wij = W_last[i * d_in + j];
            if (wij >= 0.0) {
                s_nlo += nAl[i] * wij;
                s_hi  += Au[i] * wij;
            } else if (wij < 0.0) {
                double nwij = -wij;
                s_nlo += Au[i] * nwij;
                s_hi  += nAl[i] * nwij;
            }
        }
        nAl_n[j] = s_nlo;
        Au_n[j] = s_hi;
    }

    memcpy(nAl, nAl_n, (size_t)d_in * sizeof(double));
    memcpy(Au, Au_n, (size_t)d_in * sizeof(double));

    for (int l_idx = num_hidden - 1; l_idx >= 0; --l_idx) {
        int m = dims[l_idx + 1];
        int h_off = h_offsets[l_idx];
        const double *ls = l_b[l_idx];
        const double *us = u_b[l_idx];

        for (int i = 0; i < m; ++i) {
            double nalo = nAl[i];
            double alo = -nalo;
            double ahi = Au[i];
            double li = ls[i];
            double ui = us[i];
            int st = has_split ? split_flat[h_off + i] : -1;
            double beta_i = (has_split && has_beta && (st == 0 || st == 1) && beta_flat[h_off + i] > 0.0)
                                ? beta_flat[h_off + i]
                                : 0.0;

            if (st == 1) {
                nAl_n[i] = nalo + beta_i;
                Au_n[i] = ahi + (-beta_i);
            } else if (st == 0) {
                nAl_n[i] = -beta_i;
                Au_n[i] = beta_i;
            } else if (nalo == 0.0 && ahi == 0.0) {
                nAl_n[i] = 0.0;
                Au_n[i] = 0.0;
            } else if (li >= 0.0) {
                nAl_n[i] = nalo;
                Au_n[i] = ahi;
            } else if (ui <= 0.0) {
                nAl_n[i] = 0.0;
                Au_n[i] = 0.0;
            } else if (alo >= 0.0) {
                double alp = has_alpha ? alpha_flat[h_off + i] : ((ui >= -li) ? 1.0 : 0.0);
                if (alp < 0.0) alp = 0.0;
                if (alp > 1.0) alp = 1.0;
                nAl_n[i] = nalo * alp;
                Au_n[i] = ahi * alp;
            } else {
                /* alo < 0 (so nalo = -alo > 0). Any chord slope lam in [0, 1] is sound
                 * once chord error delta >= max(-lam*li, (1 - lam)*ui) is rounded UPWARD.
                 */
                double neg_li = -li;
                double denom = ui + neg_li;
                double lam = (denom > 0.0) ? (ui / denom) : 0.5;
                if (lam < 0.0) lam = 0.0;
                if (lam > 1.0) lam = 1.0;

                double e1 = lam * neg_li;
                double omp = 1.0 + (-lam);
                double e2 = omp * ui;
                double delta = (e1 >= e2) ? e1 : e2;
                if (delta < 0.0) delta = 0.0;

                nAl_n[i] = nalo * lam;
                Au_n[i] = ahi * lam;
                /* -(alo * delta) = nalo * delta >= 0 */
                neg_d_lo += nalo * delta;
            }
        }

        const double *W = W_flat + w_offsets[l_idx];
        const double *b = b_flat + b_offsets[l_idx];
        int d_in_cur = dims[l_idx];

        for (int i = 0; i < m; ++i) {
            double bi = b[i];
            neg_d_lo += (bi >= 0.0) ? (nAl_n[i] * bi) : (Au_n[i] * (-bi));
        }

        for (int j = 0; j < d_in_cur; ++j) {
            double s_nlo = 0.0;
            double s_hi = 0.0;
            for (int i = 0; i < m; ++i) {
                double wij = W[i * d_in_cur + j];
                if (wij >= 0.0) {
                    s_nlo += nAl_n[i] * wij;
                    s_hi  += Au_n[i] * wij;
                } else if (wij < 0.0) {
                    double nwij = -wij;
                    s_nlo += Au_n[i] * nwij;
                    s_hi  += nAl_n[i] * nwij;
                }
            }
            nAl[j] = s_nlo;
            Au[j] = s_hi;
        }
    }

    int d0 = dims[0];
    double neg_lb = neg_d_lo;
    for (int j = 0; j < d0; ++j) {
        double nal = nAl[j];
        double auh = Au[j];
        double nauh = -auh;
        /* Upper bound on -(a_j * x_j) = (-a_j) * x_j over -a in [nauh, nal], x in [x_lo, x_hi] */
        double p1 = nauh * x_lo[j];
        double p2 = nauh * x_hi[j];
        double p3 = nal * x_lo[j];
        double p4 = nal * x_hi[j];
        if (isnan(p1) || isnan(p2) || isnan(p3) || isnan(p4)) {
            *out_lb = -INFINITY;
            *out_d_lo = -INFINITY;
            return RC_OK;
        }
        double mx = p1;
        if (p2 > mx) mx = p2;
        if (p3 > mx) mx = p3;
        if (p4 > mx) mx = p4;
        neg_lb += mx;
        if (isnan(neg_lb)) {
            *out_lb = -INFINITY;
            *out_d_lo = -INFINITY;
            return RC_OK;
        }
        out_Al0[j] = -nal;
        out_Au0[j] = auh;
    }
    if (isnan(neg_d_lo)) {
        *out_lb = -INFINITY;
        *out_d_lo = -INFINITY;
        return RC_OK;
    }
    *out_lb = -neg_lb;
    *out_d_lo = -neg_d_lo;
    return RC_OK;
}

static int outward_single_box_internal(
    int num_layers,
    const int32_t *dims,
    const double *W_flat,
    const int32_t *w_offsets,
    const double *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    const double *x_lo,
    const double *x_hi,
    const double *target_c,
    int has_alpha,
    const double *alpha_flat,
    int has_split,
    const int32_t *split_flat,
    int has_beta,
    const double *beta_flat,
    double *out_lb,
    double *out_d_lo,
    double *out_Al0,
    double *out_Au0
) {
    int orig_round = fegetround();
    fesetround(FE_UPWARD);
    volatile double d_min = DBL_MIN, d_half = 0.5;
    volatile double ftz_probe = d_min * d_half;
    if (!(ftz_probe > 0.0)) {
        *out_lb = -INFINITY;
        *out_d_lo = -INFINITY;
        fesetround(orig_round);
        return RC_OK;
    }

    int num_hidden = num_layers - 1;
    int max_dim = 0, total_hidden = 0;
    for (int l = 0; l <= num_layers; ++l) if (dims[l] > max_dim) max_dim = dims[l];
    for (int l = 0; l < num_hidden; ++l) total_hidden += dims[l + 1];

    int d0 = dims[0];
    double *cur_l = (double *)malloc((size_t)max_dim * sizeof(double));
    double *cur_u = (double *)malloc((size_t)max_dim * sizeof(double));
    double *nAl = (double *)malloc((size_t)max_dim * sizeof(double));
    double *Au = (double *)malloc((size_t)max_dim * sizeof(double));
    double *nAl_n = (double *)malloc((size_t)max_dim * sizeof(double));
    double *Au_n = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tmp0 = (double *)malloc((size_t)d0 * sizeof(double));
    double *tmp1 = (double *)malloc((size_t)d0 * sizeof(double));
    double *unit_c = (double *)calloc((size_t)max_dim, sizeof(double));

    double *ibp_pool = (total_hidden > 0) ? (double *)malloc((size_t)(2 * total_hidden) * sizeof(double)) : NULL;
    double *bnd_pool = (total_hidden > 0) ? (double *)malloc((size_t)(2 * total_hidden) * sizeof(double)) : NULL;
    double **l_b = (num_hidden > 0) ? (double **)malloc((size_t)num_hidden * sizeof(double *)) : NULL;
    double **u_b = (num_hidden > 0) ? (double **)malloc((size_t)num_hidden * sizeof(double *)) : NULL;
    double **ibp_l = (num_hidden > 0) ? (double **)malloc((size_t)num_hidden * sizeof(double *)) : NULL;
    double **ibp_u = (num_hidden > 0) ? (double **)malloc((size_t)num_hidden * sizeof(double *)) : NULL;

    if (!cur_l || !cur_u || !nAl || !Au || !nAl_n || !Au_n || !tmp0 || !tmp1 || !unit_c ||
        (total_hidden > 0 && (!ibp_pool || !bnd_pool)) ||
        (num_hidden > 0 && (!l_b || !u_b || !ibp_l || !ibp_u))) {
        free(cur_l); free(cur_u); free(nAl); free(Au); free(nAl_n); free(Au_n);
        free(tmp0); free(tmp1); free(unit_c);
        free(ibp_pool); free(bnd_pool); free(l_b); free(u_b); free(ibp_l); free(ibp_u);
        fesetround(orig_round);
        return RC_OOM;
    }

    int rc = RC_OK;
    for (int j = 0; j < d0; ++j) {
        cur_l[j] = x_lo[j];
        cur_u[j] = x_hi[j];
        if (!isfinite(cur_l[j]) || !isfinite(cur_u[j])) {
            *out_lb = -INFINITY;
            *out_d_lo = -INFINITY;
            rc = RC_OK;
            goto cleanup;
        }
        if (cur_u[j] < cur_l[j]) { rc = RC_BAD_ARGS; goto cleanup; }
    }
    for (int l = 0; l < num_hidden; ++l) {
        ibp_l[l] = ibp_pool + h_offsets[l];
        ibp_u[l] = ibp_pool + total_hidden + h_offsets[l];
        l_b[l] = bnd_pool + h_offsets[l];
        u_b[l] = bnd_pool + total_hidden + h_offsets[l];
    }

    /* Outward-rounded IBP under single FE_UPWARD mode */
    for (int l_idx = 0; l_idx < num_hidden; ++l_idx) {
        const double *W = W_flat + w_offsets[l_idx];
        const double *b = b_flat + b_offsets[l_idx];
        int m = dims[l_idx + 1];
        int d_in = dims[l_idx];
        int h_off = h_offsets[l_idx];
        for (int i = 0; i < m; ++i) {
            double neg_lo = -b[i];
            double hi_v = b[i];
            for (int j = 0; j < d_in; ++j) {
                double wij = W[i * d_in + j];
                if (wij >= 0.0) {
                    neg_lo += wij * (-cur_l[j]);
                    hi_v   += wij * cur_u[j];
                } else {
                    double nwij = -wij;
                    neg_lo += nwij * cur_u[j];
                    hi_v   += nwij * (-cur_l[j]);
                }
            }
            double lo_v = -neg_lo;
            if (isnan(lo_v) || isnan(hi_v)) {
                *out_lb = -INFINITY;
                *out_d_lo = -INFINITY;
                rc = RC_OK;
                goto cleanup;
            }
            int st = has_split ? split_flat[h_off + i] : -1;
            if (st == 1 && lo_v < 0.0) lo_v = 0.0;
            if (st == 0 && hi_v > 0.0) hi_v = 0.0;
            if (hi_v < lo_v) { rc = RC_INFEASIBLE; goto cleanup; }
            ibp_l[l_idx][i] = lo_v;
            ibp_u[l_idx][i] = hi_v;
        }
        for (int i = 0; i < m; ++i) {
            cur_l[i] = (ibp_l[l_idx][i] > 0.0) ? ibp_l[l_idx][i] : 0.0;
            cur_u[i] = (ibp_u[l_idx][i] > 0.0) ? ibp_u[l_idx][i] : 0.0;
        }
    }

    if (num_hidden > 0) {
        memcpy(l_b[0], ibp_l[0], (size_t)dims[1] * sizeof(double));
        memcpy(u_b[0], ibp_u[0], (size_t)dims[1] * sizeof(double));
    }
    for (int l_idx = 1; l_idx < num_hidden; ++l_idx) {
        int m = dims[l_idx + 1];
        int h_off = h_offsets[l_idx];
        for (int i = 0; i < m; ++i) {
            double lb_i = 0.0, neg_ub_i = 0.0, dd = 0.0;
            unit_c[i] = 1.0;
            outward_backward_pass_upward(
                l_idx + 1, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
                x_lo, x_hi, l_b, u_b, unit_c, 0, NULL, has_split, split_flat, 0, NULL,
                max_dim, nAl, Au, nAl_n, Au_n, &lb_i, &dd, tmp0, tmp1
            );
            unit_c[i] = -1.0;
            outward_backward_pass_upward(
                l_idx + 1, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
                x_lo, x_hi, l_b, u_b, unit_c, 0, NULL, has_split, split_flat, 0, NULL,
                max_dim, nAl, Au, nAl_n, Au_n, &neg_ub_i, &dd, tmp0, tmp1
            );
            unit_c[i] = 0.0;
            double ub_i = -neg_ub_i;
            double lo_f = (ibp_l[l_idx][i] >= lb_i) ? ibp_l[l_idx][i] : lb_i;
            double hi_f = (ibp_u[l_idx][i] <= ub_i) ? ibp_u[l_idx][i] : ub_i;
            if (isnan(lo_f) || isnan(hi_f)) {
                *out_lb = -INFINITY;
                *out_d_lo = -INFINITY;
                rc = RC_OK;
                goto cleanup;
            }
            int st = has_split ? split_flat[h_off + i] : -1;
            if (st == 1 && lo_f < 0.0) lo_f = 0.0;
            if (st == 0 && hi_f > 0.0) hi_f = 0.0;
            if (hi_f < lo_f) { rc = RC_INFEASIBLE; goto cleanup; }
            l_b[l_idx][i] = lo_f;
            u_b[l_idx][i] = hi_f;
        }
    }

    rc = outward_backward_pass_upward(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        x_lo, x_hi, l_b, u_b, target_c, has_alpha, alpha_flat, has_split, split_flat,
        has_beta, beta_flat, max_dim, nAl, Au, nAl_n, Au_n, out_lb, out_d_lo, out_Al0, out_Au0
    );

cleanup:
    fesetround(orig_round);
    free(cur_l); free(cur_u); free(nAl); free(Au); free(nAl_n); free(Au_n);
    free(tmp0); free(tmp1); free(unit_c);
    free(ibp_pool); free(bnd_pool); free(l_b); free(u_b); free(ibp_l); free(ibp_u);
    return rc;
}

EXPORT int outward_fp64_crown_c(
    int num_layers,
    const int32_t *dims,
    const double *W_flat,
    const int32_t *w_offsets,
    const double *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    const double *x_lo,
    const double *x_hi,
    const double *target_c,
    int has_alpha,
    const double *alpha_flat,
    int has_split,
    const int32_t *split_flat,
    double *out_lb,
    double *out_d_lo,
    double *out_Al0,
    double *out_Au0
) {
    return outward_single_box_internal(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        x_lo, x_hi, target_c, has_alpha, alpha_flat, has_split, split_flat, 0, NULL,
        out_lb, out_d_lo, out_Al0, out_Au0
    );
}

EXPORT int outward_fp64_beta_crown_c(
    int num_layers,
    const int32_t *dims,
    const double *W_flat,
    const int32_t *w_offsets,
    const double *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    const double *x_lo,
    const double *x_hi,
    const double *target_c,
    int has_alpha,
    const double *alpha_flat,
    int has_split,
    const int32_t *split_flat,
    int has_beta,
    const double *beta_flat,
    double *out_lb,
    double *out_d_lo,
    double *out_Al0,
    double *out_Au0
) {
    return outward_single_box_internal(
        num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
        x_lo, x_hi, target_c, has_alpha, alpha_flat, has_split, split_flat, has_beta, beta_flat,
        out_lb, out_d_lo, out_Al0, out_Au0
    );
}

EXPORT int outward_fp64_batch_boxes_c(
    int num_boxes,
    int num_layers,
    const int32_t *dims,
    const double *W_flat,
    const int32_t *w_offsets,
    const double *b_flat,
    const int32_t *b_offsets,
    const int32_t *h_offsets,
    const double *x_lo_batch,    /* [num_boxes * d0] */
    const double *x_hi_batch,    /* [num_boxes * d0] */
    const double *target_c,
    int has_alpha,
    const double *alpha_batch,   /* [num_boxes * total_hidden] */
    double *out_lbs,
    double *out_Al0_batch,       /* [num_boxes * d0] */
    int32_t *out_statuses
) {
    int d0 = dims[0];
    int total_hidden = 0;
    for (int l = 0; l < num_layers - 1; ++l) total_hidden += dims[l + 1];
    double *tmpAu = (double *)malloc((size_t)d0 * sizeof(double));
    if (!tmpAu) return RC_OOM;

    int any_oom = 0;
    for (int k = 0; k < num_boxes; ++k) {
        double d_lo = 0.0;
        const double *alp_k = (has_alpha && alpha_batch && total_hidden > 0)
                                  ? (alpha_batch + (size_t)k * (size_t)total_hidden)
                                  : NULL;
        int rc = outward_single_box_internal(
            num_layers, dims, W_flat, w_offsets, b_flat, b_offsets, h_offsets,
            x_lo_batch + (size_t)k * d0,
            x_hi_batch + (size_t)k * d0,
            target_c,
            (alp_k != NULL) ? 1 : 0, alp_k,
            0, NULL, 0, NULL,
            &out_lbs[k], &d_lo, out_Al0_batch + (size_t)k * d0, tmpAu
        );
        out_statuses[k] = rc;
        if (rc == RC_OOM) any_oom = 1;
    }
    free(tmpAu);
    return any_oom ? RC_OOM : RC_OK;
}
