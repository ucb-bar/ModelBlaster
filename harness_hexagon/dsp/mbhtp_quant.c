/* K_QUANTIZE_ROWS_S8 on HVX, byte-identical to kern_ref.c kernel_quantize_rows_s8:
 *
 *   v = x * col_inv (fp32); amax = max |v| (NaN ignored); s = amax > 0 ? amax / 127 : 1; inv = 1 / s;
 *   q = clamp(roundf(v * inv), -127, 127) (NaN -> -127)
 *
 * The products are IEEE sf multiplies (as the reference's fp32 multiplies); amax is a max over the magnitude bits
 * (exact); the two divisions are scalar IEEE per row; roundf (half away from zero) is computed exactly as
 * t = trunc|v inv|, t += (|v inv| - t >= 0.5). Rows with a non-finite |v| go to the scalar reference. */
#include <stdlib.h>
#include <math.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

static inline HVX_Vector vld(const void *p) { return *(const HVX_Vector *)p; }
static inline void vst(void *p, HVX_Vector v) { *(HVX_Vector *)p = v; }
static inline uint32_t al(uint32_t x, uint32_t a) { return (x + a - 1) & ~(a - 1); }

typedef struct {
    const uint8_t *x;                    /* staging rows, stride xs bytes */
    const float *ci;                     /* col_inv, padded to Kv with zeros */
    int8_t *q;                           /* staging rows, stride qs */
    float *rs;
    int K, Kv, xs, qs, rows, in16;
    atomic_int next;
    const float *ce;                     /* col_inv in the lane order of the loaded x (binary16: even | odd per 64) */
    uint8_t *vb;                         /* per worker QV_BYTES: v = x * col_inv of a batch of rows (fp32) */
} q_ctx;
#define QV_BYTES 131072u
static inline float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

static void row_scalar(const q_ctx *c, int r)
{
    const uint8_t *xr = c->x + (size_t)r * c->xs;
    float amax = 0.0f;
    for (int k = 0; k < c->K; k++) {
        float xv = c->in16 ? h2f(((const uint16_t *)xr)[k]) : ((const float *)xr)[k];
        float v = fabsf(xv * c->ci[k]);
        if (v > amax) amax = v;
    }
    const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / s;
    c->rs[r] = s;
    for (int k = 0; k < c->K; k++) {
        float xv = c->in16 ? h2f(((const uint16_t *)xr)[k]) : ((const float *)xr)[k];
        float q = roundf(xv * c->ci[k] * inv);
        if (!(q >= -127.0f)) q = -127.0f;
        if (q > 127.0f) q = 127.0f;
        c->q[(size_t)r * c->qs + k] = (int8_t)q;
    }
}

/* 64 elements starting at k of row xr as two sf vectors in column order */
static inline void load64(const q_ctx *c, const uint8_t *xr, int k, HVX_Vector *v0, HVX_Vector *v1)
{
    if (c->in16) {
        HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(vld(xr + 2 * k));
        HVX_VectorPair o = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
        *v0 = Q6_V_lo_W(o);
        *v1 = Q6_V_hi_W(o);
    } else {
        *v0 = vld(xr + 4 * k);
        *v1 = vld(xr + 4 * k + 128);
    }
}

static inline HVX_Vector round_q(HVX_Vector t)
{
    const HVX_Vector absm = Q6_V_vsplat_R(0x7fffffff), half = Q6_V_vsplat_R(0x3f000000), one = Q6_V_vsplat_R(1),
                     c127 = Q6_V_vsplat_R(127), zero = Q6_V_vzero();
    HVX_Vector a = Q6_V_vand_VV(t, absm);
    HVX_Vector ti = Q6_Vw_equals_Vsf(a);                  /* truncation (probe 4) */
    HVX_Vector f = Q6_Vsf_vsub_VsfVsf(a, Q6_Vsf_equals_Vw(ti));
    ti = Q6_Vw_vadd_VwVw(ti, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(half, f), zero, one));   /* f >= 0.5 (f >= 0) */
    ti = Q6_Vw_vmin_VwVw(ti, c127);
    HVX_Vector neg = Q6_Vw_vsub_VwVw(zero, ti);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zero, t), neg, ti);  /* t < 0 (as int: sign bit set) */
}

static inline HVX_Vector row_absmax(const q_ctx *c, const uint8_t *xr)
{
    HVX_Vector mx = Q6_V_vzero();
    const HVX_Vector absm = Q6_V_vsplat_R(0x7fffffff);
    for (int k = 0; k < c->Kv; k += 64) {
        HVX_Vector a, b;
        load64(c, xr, k, &a, &b);
        HVX_Vector va = Q6_Vsf_vmpy_VsfVsf(a, vld(c->ci + k)), vb = Q6_Vsf_vmpy_VsfVsf(b, vld(c->ci + k + 32));
        if (k + 64 > c->K) {                          /* garbage beyond K: ci is 0 there, but x may be inf/NaN */
            const int n0 = c->K - k;
            HVX_VectorPred q0 = Q6_Q_vsetq_R(n0 >= 32 ? 0 : n0 * 4), q1 = Q6_Q_vsetq_R(n0 >= 64 ? 0 : (n0 > 32 ? (n0 - 32) * 4 : 0));
            if (n0 < 32) va = Q6_V_vmux_QVV(q0, va, Q6_V_vzero());
            if (n0 < 64) vb = Q6_V_vmux_QVV(q1, vb, Q6_V_vzero());
        }
        mx = Q6_Vw_vmax_VwVw(mx, Q6_V_vand_VV(va, absm));
        mx = Q6_Vw_vmax_VwVw(mx, Q6_V_vand_VV(vb, absm));
    }
    return mx;
}

/* roundf for |t| < 127.5 (all finite rows: |t| <= 127 (1 + 2^-24)^3): trunc(t + copysign(0.5, t)) is exact except at
 * |t| = 0.5 - 2^-25 (t + 0.5 ties up to 1.0), which is forced to 0. The reference's clamp to [-127, 127] cannot act. */
static inline HVX_Vector round_q2(HVX_Vector t)
{
    const HVX_Vector sgn = Q6_V_vsplat_R(0x80000000), half = Q6_V_vsplat_R(0x3f000000), absm = Q6_V_vsplat_R(0x7fffffff),
                     exc = Q6_V_vsplat_R(0x3EFFFFFF);
    const HVX_Vector u = Q6_Vsf_vadd_VsfVsf(t, Q6_V_vor_VV(Q6_V_vand_VV(t, sgn), half));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(t, absm), exc), Q6_V_vzero(), Q6_Vw_equals_Vsf(u));
}

/* Exact s = RN(a / 127) and inv = RN(1 / s) for 32 lanes (a = amax >= 0). Lanes outside [2^-100, 2^100] (and a = 0,
 * which gives s = 1) are returned in *bad for the scalar path.
 * s: q = RN(a RN(1/127)) is within 1.5 ulp; R = a - 127 q is exact ((a - 128 q) and then + q are both Sterbenz
 * subtractions) and N = R / ulp(q) is an integer (a / ulp(q) is), so RN(a/127) = q + n ulp with n the nearest integer to
 * N / 127 (no ties: 127 (k + 1/2) ulp would need an even multiple of an odd number); at a power-of-two q the lower
 * neighbours are half-ulp apart.
 * inv: q = Newton reciprocal (3 steps, < 1 ulp); with 12-bit Dekker halves q = qh + ql, s = sh + sl the residual
 * R = 1 - q s = (((1 - qh sh) - qh sl) - ql sh) - ql sl is exact (each partial fits 24 bits), and RN(1/s) = q + n ulp
 * with R compared against the exact thresholds (k + 1/2) ulp(q) s. */
static inline HVX_Vector vstep(HVX_Vector q, HVX_Vector R, HVX_Vector h)
{
    /* n = nearest integer of R / (2h) in {-2..2} (ulp steps), half steps below a power of two; h = ulp(q)/2 * divisor */
    const HVX_Vector one = Q6_V_vsplat_R(1), zero = Q6_V_vzero();
    const HVX_Vector h3 = Q6_Vsf_vmpy_VsfVsf(h, Q6_V_vsplat_R(0x40400000));            /* 3h (exact: h is 2^k s) */
    HVX_Vector n = zero;
    n = Q6_Vw_vadd_VwVw(n, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(R, h), one, zero));
    n = Q6_Vw_vadd_VwVw(n, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(R, h3), one, zero));
    const HVX_Vector nR = Q6_V_vxor_VV(R, Q6_V_vsplat_R(0x80000000));
    const HVX_VectorPred p2 = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(q, Q6_V_vsplat_R(0x7fffff)), zero);   /* q = 2^e */
    /* below: thresholds h, 3h (ulp spacing) or h/2, 3h/2, 5h/2, 7h/2 (half spacing at 2^e) */
    const HVX_Vector hh = Q6_Vsf_vmpy_VsfVsf(h, Q6_V_vsplat_R(0x3f000000));
    const HVX_Vector t1 = Q6_V_vmux_QVV(p2, hh, h), t2 = Q6_V_vmux_QVV(p2, Q6_Vsf_vmpy_VsfVsf(hh, Q6_V_vsplat_R(0x40400000)), h3);
    const HVX_Vector t3 = Q6_Vsf_vmpy_VsfVsf(hh, Q6_V_vsplat_R(0x40a00000)), t4 = Q6_Vsf_vmpy_VsfVsf(hh, Q6_V_vsplat_R(0x40e00000));
    n = Q6_Vw_vsub_VwVw(n, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(nR, t1), one, zero));
    n = Q6_Vw_vsub_VwVw(n, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(nR, t2), one, zero));
    n = Q6_Vw_vsub_VwVw(n, Q6_V_vmux_QVV(Q6_Q_and_QQ(p2, Q6_Q_vcmp_gt_VsfVsf(nR, t3)), one, zero));
    n = Q6_Vw_vsub_VwVw(n, Q6_V_vmux_QVV(Q6_Q_and_QQ(p2, Q6_Q_vcmp_gt_VsfVsf(nR, t4)), one, zero));
    return Q6_Vw_vadd_VwVw(q, n);          /* IEEE bits: +-1 is the neighbour, binade carries included */
}
static inline HVX_Vector vhalfulp(HVX_Vector q)    /* ulp(q) / 2 for normal q > 0 */
{
    return Q6_Vw_vsub_VwVw(Q6_V_vand_VV(q, Q6_V_vsplat_R(0x7f800000)), Q6_V_vsplat_R(24 << 23));
}
void mbh_qscale(HVX_Vector a, HVX_Vector *s_out, HVX_Vector *inv_out, HVX_VectorPred *bad)
{
    const HVX_Vector c127i = Q6_V_vsplat_R(0x3c010204);            /* RN(1/127) */
    const HVX_Vector c128 = Q6_V_vsplat_R(0x43000000), c127 = Q6_V_vsplat_R(0x42fe0000);
    const HVX_Vector hm = Q6_V_vsplat_R(0xfffff000), one = Q6_V_vsplat_R(0x3f800000), two = Q6_V_vsplat_R(0x40000000);
    HVX_Vector q = Q6_Vsf_vmpy_VsfVsf(a, c127i);
    HVX_Vector R = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(a, Q6_Vsf_vmpy_VsfVsf(q, c128)), q);
    const HVX_Vector s = vstep(q, R, Q6_Vsf_vmpy_VsfVsf(vhalfulp(q), c127));
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), s);
    for (int i = 0; i < 3; i++) r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(s, r)));
    const HVX_Vector qh = Q6_V_vand_VV(r, hm), ql = Q6_Vsf_vsub_VsfVsf(r, qh);
    const HVX_Vector sh = Q6_V_vand_VV(s, hm), sl = Q6_Vsf_vsub_VsfVsf(s, sh);
    R = Q6_Vsf_vsub_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(qh, sh));
    R = Q6_Vsf_vsub_VsfVsf(R, Q6_Vsf_vmpy_VsfVsf(qh, sl));
    R = Q6_Vsf_vsub_VsfVsf(R, Q6_Vsf_vmpy_VsfVsf(ql, sh));
    R = Q6_Vsf_vsub_VsfVsf(R, Q6_Vsf_vmpy_VsfVsf(ql, sl));
    const HVX_Vector inv = vstep(r, R, Q6_Vsf_vmpy_VsfVsf(vhalfulp(r), s));
    const HVX_Vector ex = Q6_V_vand_VV(a, Q6_V_vsplat_R(0x7f800000));
    *bad = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((127 - 100) << 23), ex), Q6_Q_vcmp_gt_VwVw(ex, Q6_V_vsplat_R((127 + 100) << 23)));
    *s_out = s;
    *inv_out = inv;
}

/* Batches of 32 rows (8 when Kv > 1024). Pass A, four rows interleaved: v = x * col_inv (IEEE sf, as the reference)
 * in the lane order the binary16 widening gives (even | odd columns of each 64: col_inv is pre-dealt the same way, no
 * shuffles), kept in VTCM, and the running max of |v| bits. The batch maxima are transposed (32 x 32 words) to one
 * vector (one HVX -> scalar transfer per batch); s and 1 / s are scalar IEEE divisions per row. Pass B, four rows
 * interleaved: t = v * inv, roundf exact (round_q), the even | odd words re-interleaved by vshuffe and packed by vpacke. */
static inline __attribute__((always_inline)) void passA(const q_ctx *c, const uint8_t *x0, float *v0, int vbs, HVX_Vector *mx,
                                                         const int NR, const int in16)
{
    const HVX_Vector absm = Q6_V_vsplat_R(0x7fffffff);
    const int Kv = c->Kv, xs = c->xs, K = c->K;
    for (int k = 0; k < Kv; k += 64) {
        const HVX_Vector cE = vld(c->ce + k), cO = vld(c->ce + k + 32);
        HVX_Vector m0 = Q6_V_vsplat_R(-1), m1 = m0;
        if (k + 64 > K) {                  /* garbage beyond K: masked out of the max */
            const int n0 = K - k;
            if (in16) {                    /* lane j of E = column k + 2j, of O = column k + 2j + 1 */
                m0 = Q6_V_vand_QR(Q6_Q_vsetq2_R(((n0 + 1) / 2) * 4), -1);
                m1 = Q6_V_vand_QR(Q6_Q_vsetq_R((n0 / 2) * 4), -1);
            } else {
                m0 = n0 >= 32 ? m0 : Q6_V_vand_QR(Q6_Q_vsetq_R(n0 * 4), -1);
                m1 = Q6_V_vand_QR(Q6_Q_vsetq_R(n0 > 32 ? (n0 - 32) * 4 : 0), -1);
            }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; r++) {
            HVX_Vector e, o;
            if (in16) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(vld(x0 + (size_t)r * xs + 2 * k));
                e = Q6_V_lo_W(w);
                o = Q6_V_hi_W(w);
            } else {
                e = vld(x0 + (size_t)r * xs + 4 * k);
                o = vld(x0 + (size_t)r * xs + 4 * k + 128);
            }
            e = Q6_Vsf_vmpy_VsfVsf(e, cE);
            o = Q6_Vsf_vmpy_VsfVsf(o, cO);
            vst(v0 + (size_t)r * vbs + k, e);
            vst(v0 + (size_t)r * vbs + k + 32, o);
            mx[r] = Q6_Vw_vmax_VwVw(mx[r], Q6_Vw_vmax_VwVw(Q6_V_vand_VV(Q6_V_vand_VV(e, absm), m0), Q6_V_vand_VV(Q6_V_vand_VV(o, absm), m1)));
        }
    }
    if (Kv & 64)                           /* pass B reads 128 columns at a time */
        for (int r = 0; r < NR; r++) { vst(v0 + (size_t)r * vbs + Kv, Q6_V_vzero()); vst(v0 + (size_t)r * vbs + Kv + 32, Q6_V_vzero()); }
}

static inline __attribute__((always_inline)) void passB(const q_ctx *c, const float *v0, int vbs, int8_t *q0, const float *inv,
                                                         const int NR, const int in16)
{
    const int Kv = c->Kv, qs = c->qs;
    HVX_Vector iv[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; r++) iv[r] = Q6_V_vsplat_R(*(const int32_t *)&inv[r]);
    for (int k = 0; k < Kv; k += 128) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; r++) {
            const float *vr = v0 + (size_t)r * vbs + k;
            const HVX_Vector t0 = round_q2(Q6_Vsf_vmpy_VsfVsf(vld(vr), iv[r])), t1 = round_q2(Q6_Vsf_vmpy_VsfVsf(vld(vr + 32), iv[r]));
            const HVX_Vector t2 = round_q2(Q6_Vsf_vmpy_VsfVsf(vld(vr + 64), iv[r])), t3 = round_q2(Q6_Vsf_vmpy_VsfVsf(vld(vr + 96), iv[r]));
            HVX_Vector h0, h1;
            if (in16) { h0 = Q6_Vh_vshuffe_VhVh(t1, t0); h1 = Q6_Vh_vshuffe_VhVh(t3, t2); }
            else { h0 = Q6_Vh_vpacke_VwVw(t1, t0); h1 = Q6_Vh_vpacke_VwVw(t3, t2); }
            vst(q0 + (size_t)r * qs + k, Q6_Vb_vpacke_VhVh(h1, h0));
        }
    }
}

static inline __attribute__((always_inline)) void q_task_t(q_ctx *c, int w, const int in16)
{
    HVX_Vector mv[32], tv[32];
    int32_t amx[32] __attribute__((aligned(128)));
    float inv[32] __attribute__((aligned(128)));
    const int vbs = (c->Kv + 127) & ~127;
    int bat = (int)(QV_BYTES / ((uint32_t)vbs * 4));
    if (bat > 32) bat = 32;
    if (bat < 1) {                         /* K > 32768: reference path (no plan has it) */
        for (;;) { const int r = atomic_fetch_add(&c->next, 1); if (r >= c->rows) return; row_scalar(c, r); }
    }
    float *vb = (float *)(c->vb + (size_t)w * QV_BYTES);
    for (;;) {
        const int r0 = atomic_fetch_add(&c->next, bat);
        if (r0 >= c->rows) break;
        const int nr = c->rows - r0 < bat ? c->rows - r0 : bat;
        for (int i = 0; i < 32; i++) mv[i] = Q6_V_vzero();
        int i = 0;
        for (; i + 4 <= nr; i += 4) passA(c, c->x + (size_t)(r0 + i) * c->xs, vb + (size_t)i * vbs, vbs, mv + i, 4, in16);
        for (; i < nr; i++) passA(c, c->x + (size_t)(r0 + i) * c->xs, vb + (size_t)i * vbs, vbs, mv + i, 1, in16);
        for (int round = 0; round < 5; round++) {
            for (int j = 0; j < 16; j++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(mv[j + 16], mv[j], -4);
                tv[2 * j] = Q6_V_lo_W(p);
                tv[2 * j + 1] = Q6_V_hi_W(p);
            }
            for (int j = 0; j < 32; j++) mv[j] = tv[j];
        }
        HVX_Vector m = mv[0];
        for (int j = 1; j < 32; j++) m = Q6_Vw_vmax_VwVw(m, mv[j]);
        *(HVX_Vector *)amx = m;
        int scal = 0;
        const uint64_t td = mbh_qt();
        {
            HVX_Vector sv, ivv;
            HVX_VectorPred bad;
            mbh_qscale(m, &sv, &ivv, &bad);
            float svs[32] __attribute__((aligned(128)));
            int32_t bads[32] __attribute__((aligned(128)));
            *(HVX_Vector *)svs = sv;
            *(HVX_Vector *)inv = ivv;
            *(HVX_Vector *)bads = Q6_V_vand_QR(bad, -1);
            for (int j = 0; j < nr; j++) {
                const uint32_t ab = (uint32_t)amx[j];
                if (ab >= 0x7f800000u) { inv[j] = 0.0f; scal |= 1; continue; }
                if (bads[j]) {             /* zero, tiny or huge amax: the reference's scalar divisions */
                    float amax;
                    memcpy(&amax, &ab, 4);
                    svs[j] = amax > 0.0f ? amax / 127.0f : 1.0f;
                    inv[j] = 1.0f / svs[j];
                }
                c->rs[r0 + j] = svs[j];
            }
        }
        extern uint64_t g_lstat[24];
        __atomic_fetch_add(&g_lstat[13], mbh_qt() - td, __ATOMIC_RELAXED);
        int8_t *q0 = c->q + (size_t)r0 * c->qs;
        if (!scal) {
            i = 0;
            for (; i + 4 <= nr; i += 4) passB(c, vb + (size_t)i * vbs, vbs, q0 + (size_t)i * c->qs, inv + i, 4, in16);
            for (; i < nr; i++) passB(c, vb + (size_t)i * vbs, vbs, q0 + (size_t)i * c->qs, inv + i, 1, in16);
        } else
            for (i = 0; i < nr; i++) {
                if ((uint32_t)amx[i] >= 0x7f800000u) row_scalar(c, r0 + i);
                else passB(c, vb + (size_t)i * vbs, vbs, q0 + (size_t)i * c->qs, inv + i, 1, in16);
            }
    }
}
static void q_task(void *vc, int w, int nw)
{
    (void)nw;
    q_ctx *c = vc;
    if (c->in16) q_task_t(c, w, 1);
    else q_task_t(c, w, 0);
}

/* col_inv in the lane order of the loaded x: binary16 rows widen to even | odd columns per 64 */
void mbh_ci_order(const float *ci, float *ce, int Kv, int in16)
{
    for (int k = 0; k < Kv; k += 64) {
        const HVX_Vector a = vld(ci + k), b = vld(ci + k + 32);
        if (in16) {
            const HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
            vst(ce + k, Q6_V_lo_W(d));
            vst(ce + k + 32, Q6_V_hi_W(d));
        } else { vst(ce + k, a); vst(ce + k + 32, b); }
    }
}

/* quantize rows already staged in VTCM (fused into the int8 linear: no DDR round trip of the int8 rows) */
void mbh_quant_rows(const uint8_t *x, int xs, const float *ci, int8_t *q, int qs, float *rs, int K, int rows, int in16,
                    const float *ce, uint8_t *vb)
{
    q_ctx c = {x, ci, q, rs, K, (K + 63) & ~63, xs, qs, rows, in16};
    c.ce = ce;
    c.vb = vb;
    atomic_store(&c.next, 0);
    mbh_parallel(q_task, &c, mbh_nworkers());
}

int mbh_quant(const mbh_op *op, uint8_t *base)
{
    const int M = op->M, K = op->K, in16 = (op->flags & MBH_F_IN16) != 0, esz = in16 ? 2 : 4;
    const int Kv = (K + 63) & ~63;                         /* vector loop bound (64 elements per step) */
    const int xs = (int)al((uint32_t)(Kv * esz), 128), qs = (int)al((uint32_t)Kv, 128);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    float *ci = (float *)V; off = al((uint32_t)Kv * 4 + 512, 128);
    const uint32_t rowb = (uint32_t)xs + (uint32_t)qs + 4;
    int RB = (int)((g_vtcm_size - off - 4096 - QV_BYTES * MBH_MAXW - (uint32_t)Kv * 4 - 8192) / rowb);
    if (RB > M) RB = M;
    if (RB < 1) return AEE_ENOMEMORY;
    uint8_t *xb = V + off; off = al(off + (uint32_t)RB * xs, 128);
    int8_t *qb = (int8_t *)(V + off); off = al(off + (uint32_t)RB * qs, 128);
    float *rsb = (float *)(V + off); off = al(off + (uint32_t)RB * 4, 128);
    float *ce = (float *)(V + off); off = al(off + (uint32_t)Kv * 4 + 512, 128);
    uint8_t *vbuf = V + off; off = al(off + QV_BYTES * MBH_MAXW, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    memset(ci, 0, (size_t)Kv * 4 + 512);
    mbh_dma_wait(mbh_dma_1d(ci, base + op->in1, (uint32_t)K * 4));
    mbh_ci_order(ci, ce, Kv, in16);
    const uint8_t *x = base + op->in0;
    int8_t *q = (int8_t *)(base + op->out0);
    float *rs = (float *)(base + op->out1);
    for (int r0 = 0; r0 < M; r0 += RB) {
        const int rows = M - r0 < RB ? M - r0 : RB;
        mbh_dma_wait(mbh_dma_2d(xb, x + (size_t)r0 * K * esz, (uint32_t)(K * esz), (uint32_t)rows, (uint32_t)xs,
                                (uint32_t)(K * esz)));
        q_ctx c = {xb, ci, qb, rsb, K, Kv, xs, qs, rows, in16};
        c.ce = ce;
        c.vb = vbuf;
        atomic_store(&c.next, 0);
        mbh_parallel(q_task, &c, mbh_nworkers());
        mbh_dma_2d(q + (size_t)r0 * K, qb, (uint32_t)K, (uint32_t)rows, (uint32_t)K, (uint32_t)qs);
        mbh_dma_wait(mbh_dma_1d(rs + r0, rsb, (uint32_t)rows * 4));
    }
    return 0;
}

