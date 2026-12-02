/* HVX glue kinds: elementwise (exact IEEE kinds and bounded-error transcendentals), layer / RMS norm, softmax, and
 * data movement as host-built UDMA descriptor lists (strided_copy, catn, im2col NHWC). Tensors stream through VTCM
 * (UDMA in, HVX, UDMA out); HVX never reads DDR directly (4 GB/s, REPORT.md 12.4).
 *
 * Exact (byte-identical to kern_ref's fp32 arithmetic + one binary16 rounding): add, sub, mul, max, min, mul_scalar,
 * relu, cast, a + alpha b. Bounded error (kern_ref uses libm): exp-based kinds (sigmoid, silu, gelu, tanh, softmax),
 * layer / RMS norm (fp32 vector sums where the reference sums in double / in order). */
#include <stdlib.h>
#include <stdatomic.h>
#include <math.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"

#include "mbhtp_vmath.h"

/* ---- row-blocked streaming ---- */
typedef struct {
    const mbh_op *op;
    uint8_t *xa, *xb, *xo;                 /* VTCM staging (row stride Cp elements) */
    int rows, C, Cp, a16, b16, o16, bbc;   /* bbc: b is one broadcast row */
    float c, eps;
    const float *gam, *bet;                /* VTCM, padded */
    atomic_int next;
} row_ctx;

static inline __attribute__((always_inline)) void ew_rows(row_ctx *x, const int OPC, const int two)
{
    const HVX_Vector cv = fsplat(x->c);
    const int a16 = x->a16, b16 = x->b16, o16 = x->o16;
    const int ea = a16 ? 2 : 4, eb = b16 ? 2 : 4, eo = o16 ? 2 : 4;
    for (;;) {
        const int r0 = atomic_fetch_add(&x->next, 8);
        if (r0 >= x->rows) break;
        for (int r = r0; r < r0 + 8 && r < x->rows; r++) {
            const uint8_t *pa = x->xa + (size_t)r * x->Cp * ea;
            const uint8_t *pb = two ? x->xb + (size_t)(x->bbc ? 0 : r) * x->Cp * eb : NULL;
            uint8_t *po = x->xo + (size_t)r * x->Cp * eo;
            int k = 0;
            for (; k + 128 <= x->C + 64 && k + 64 < x->C; k += 128) {    /* four independent chains per iteration */
                HVX_Vector a0, a1, a2, a3, b0 = Q6_V_vzero(), b1 = b0, b2 = b0, b3 = b0;
                ld64(pa + (size_t)k * ea, a16, &a0, &a1);
                ld64(pa + (size_t)(k + 64) * ea, a16, &a2, &a3);
                if (two) { ld64(pb + (size_t)k * eb, b16, &b0, &b1); ld64(pb + (size_t)(k + 64) * eb, b16, &b2, &b3); }
                const HVX_Vector y0 = ew(OPC, a0, b0, cv), y1 = ew(OPC, a1, b1, cv), y2 = ew(OPC, a2, b2, cv), y3 = ew(OPC, a3, b3, cv);
                st64(po + (size_t)k * eo, o16, y0, y1);
                st64(po + (size_t)(k + 64) * eo, o16, y2, y3);
            }
            for (; k < x->C; k += 64) {
                HVX_Vector a0, a1, b0 = Q6_V_vzero(), b1 = b0;
                ld64(pa + (size_t)k * ea, a16, &a0, &a1);
                if (two) ld64(pb + (size_t)k * eb, b16, &b0, &b1);
                st64(po + (size_t)k * eo, o16, ew(OPC, a0, b0, cv), ew(OPC, a1, b1, cv));
            }
        }
    }
}

/* one specialised loop per opcode (a runtime switch inside the loop kept every case's registers live) */
static void ew_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    row_ctx *x = vc;
    switch (x->op->ip[0]) {
    case EW_ADD: ew_rows(x, EW_ADD, 1); break;
    case EW_SUB: ew_rows(x, EW_SUB, 1); break;
    case EW_MUL: ew_rows(x, EW_MUL, 1); break;
    case EW_MAX: ew_rows(x, EW_MAX, 1); break;
    case EW_MIN: ew_rows(x, EW_MIN, 1); break;
    case EW_MULS: ew_rows(x, EW_MULS, 0); break;
    case EW_RELU: ew_rows(x, EW_RELU, 0); break;
    case EW_SIGMOID: ew_rows(x, EW_SIGMOID, 0); break;
    case EW_GELU: ew_rows(x, EW_GELU, 0); break;
    case EW_GELU_TANH: ew_rows(x, EW_GELU_TANH, 0); break;
    case EW_SILU: ew_rows(x, EW_SILU, 0); break;
    case EW_SILU_MUL: ew_rows(x, EW_SILU_MUL, 1); break;
    case EW_TANH: ew_rows(x, EW_TANH, 0); break;
    case EW_CAST: ew_rows(x, EW_CAST, 0); break;
    case EW_ADD_ALPHA: ew_rows(x, EW_ADD_ALPHA, 1); break;
    case EW_SUB_ALPHA: ew_rows(x, EW_SUB_ALPHA, 1); break;
    case EW_SOFTPLUS: ew_rows(x, EW_SOFTPLUS, 0); break;
    case EW_ELU: ew_rows(x, EW_ELU, 0); break;
    case EW_RELU6: ew_rows(x, EW_RELU6, 0); break;
    case EW_SIN: ew_rows(x, EW_SIN, 0); break;              /* vq-lang-gd */
    case EW_RSQRT: ew_rows(x, EW_RSQRT, 0); break;          /* vq-lang-gd */
    }
}

static inline float hsum(HVX_Vector v)
{
    /* pairwise tree; order differs from the reference's sequential double sum (bounded-error kind) */
    for (int sh = 64; sh >= 4; sh >>= 1) v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, sh));
    int32_t i = Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &i, 4);
    return f;
}
static inline float hmax(HVX_Vector v)
{
    for (int sh = 64; sh >= 4; sh >>= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, sh));
    int32_t i = Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &i, 4);
    return f;
}
/* tail mask: lanes [0, n) of a 32-lane sf vector (n >= 32: all) */
static inline HVX_Vector vtail(HVX_Vector v, int n, HVX_Vector fill)
{
    if (n >= 32) return v;
    if (n <= 0) return fill;
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(n * 4), v, fill);
}

/* layer norm of four rows at once: each row's arithmetic is exactly the single-row path's (same vector chains, same
 * hsum tree, same scalar operations), interleaved for latency: byte-identical to norm_task's per-row results */
static inline __attribute__((always_inline)) void norm4_rows(const row_ctx *x, int r0)
{
    const int C = x->C, ea = x->a16 ? 2 : 4, eo = x->o16 ? 2 : 4;
    const HVX_Vector zero = Q6_V_vzero();
    const uint8_t *pa[4];
    uint8_t *po[4];
    for (int j = 0; j < 4; j++) { pa[j] = x->xa + (size_t)(r0 + j) * x->Cp * ea; po[j] = x->xo + (size_t)(r0 + j) * x->Cp * eo; }
    HVX_Vector s0 = zero, s1 = zero, s2 = zero, s3 = zero, t0 = zero, t1 = zero, t2 = zero, t3 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1, b0, b1, c0, c1, d0, d1;
        ld64(pa[0] + (size_t)k * ea, x->a16, &a0, &a1);
        ld64(pa[1] + (size_t)k * ea, x->a16, &b0, &b1);
        ld64(pa[2] + (size_t)k * ea, x->a16, &c0, &c1);
        ld64(pa[3] + (size_t)k * ea, x->a16, &d0, &d1);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, vtail(a0, C - k, zero)); t0 = Q6_Vsf_vadd_VsfVsf(t0, vtail(a1, C - k - 32, zero));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, vtail(b0, C - k, zero)); t1 = Q6_Vsf_vadd_VsfVsf(t1, vtail(b1, C - k - 32, zero));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, vtail(c0, C - k, zero)); t2 = Q6_Vsf_vadd_VsfVsf(t2, vtail(c1, C - k - 32, zero));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, vtail(d0, C - k, zero)); t3 = Q6_Vsf_vadd_VsfVsf(t3, vtail(d1, C - k - 32, zero));
    }
    float mean[4], rstd[4];
    mean[0] = hsum(Q6_Vsf_vadd_VsfVsf(s0, t0)) / (float)C;
    mean[1] = hsum(Q6_Vsf_vadd_VsfVsf(s1, t1)) / (float)C;
    mean[2] = hsum(Q6_Vsf_vadd_VsfVsf(s2, t2)) / (float)C;
    mean[3] = hsum(Q6_Vsf_vadd_VsfVsf(s3, t3)) / (float)C;
    const HVX_Vector m0 = fsplat(mean[0]), m1 = fsplat(mean[1]), m2 = fsplat(mean[2]), m3 = fsplat(mean[3]);
    s0 = s1 = s2 = s3 = t0 = t1 = t2 = t3 = zero;
    for (int k = 0; k < C; k += 64) {
        HVX_Vector a0, a1, b0, b1, c0, c1, d0, d1;
        ld64(pa[0] + (size_t)k * ea, x->a16, &a0, &a1);
        ld64(pa[1] + (size_t)k * ea, x->a16, &b0, &b1);
        ld64(pa[2] + (size_t)k * ea, x->a16, &c0, &c1);
        ld64(pa[3] + (size_t)k * ea, x->a16, &d0, &d1);
        a0 = vtail(Q6_Vsf_vsub_VsfVsf(a0, m0), C - k, zero); a1 = vtail(Q6_Vsf_vsub_VsfVsf(a1, m0), C - k - 32, zero);
        b0 = vtail(Q6_Vsf_vsub_VsfVsf(b0, m1), C - k, zero); b1 = vtail(Q6_Vsf_vsub_VsfVsf(b1, m1), C - k - 32, zero);
        c0 = vtail(Q6_Vsf_vsub_VsfVsf(c0, m2), C - k, zero); c1 = vtail(Q6_Vsf_vsub_VsfVsf(c1, m2), C - k - 32, zero);
        d0 = vtail(Q6_Vsf_vsub_VsfVsf(d0, m3), C - k, zero); d1 = vtail(Q6_Vsf_vsub_VsfVsf(d1, m3), C - k - 32, zero);
        s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(a0, a0)); t0 = Q6_Vsf_vadd_VsfVsf(t0, Q6_Vsf_vmpy_VsfVsf(a1, a1));
        s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(b0, b0)); t1 = Q6_Vsf_vadd_VsfVsf(t1, Q6_Vsf_vmpy_VsfVsf(b1, b1));
        s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(c0, c0)); t2 = Q6_Vsf_vadd_VsfVsf(t2, Q6_Vsf_vmpy_VsfVsf(c1, c1));
        s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(d0, d0)); t3 = Q6_Vsf_vadd_VsfVsf(t3, Q6_Vsf_vmpy_VsfVsf(d1, d1));
    }
    rstd[0] = 1.0f / sqrtf(hsum(Q6_Vsf_vadd_VsfVsf(s0, t0)) / (float)C + x->eps);
    rstd[1] = 1.0f / sqrtf(hsum(Q6_Vsf_vadd_VsfVsf(s1, t1)) / (float)C + x->eps);
    rstd[2] = 1.0f / sqrtf(hsum(Q6_Vsf_vadd_VsfVsf(s2, t2)) / (float)C + x->eps);
    rstd[3] = 1.0f / sqrtf(hsum(Q6_Vsf_vadd_VsfVsf(s3, t3)) / (float)C + x->eps);
    for (int j = 0; j < 4; j++) {
        const HVX_Vector mv = fsplat(mean[j]), rv = fsplat(rstd[j]);
        for (int k = 0; k < C; k += 64) {
            HVX_Vector a0, a1;
            ld64(pa[j] + (size_t)k * ea, x->a16, &a0, &a1);
            a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv), rv);
            a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv), rv);
            if (x->gam) {
                a0 = Q6_Vsf_vmpy_VsfVsf(a0, vld(x->gam + k));
                a1 = Q6_Vsf_vmpy_VsfVsf(a1, vld(x->gam + k + 32));
            }
            if (x->bet) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, vld(x->bet + k));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, vld(x->bet + k + 32));
            }
            st64(po[j] + (size_t)k * eo, x->o16, a0, a1);
        }
    }
}

static void norm_task(void *vc, int w, int nw)        /* layer norm (ip[9] = 0) or RMS norm (ip[9] = 1) */
{
    (void)w; (void)nw;
    row_ctx *x = vc;
    const int rms = x->op->ip[9], C = x->C;
    const int ea = x->a16 ? 2 : 4, eo = x->o16 ? 2 : 4;
    const HVX_Vector zero = Q6_V_vzero();
    for (;;) {
        const int r = atomic_fetch_add(&x->next, 1);
        if (r >= x->rows) break;
        const uint8_t *pa = x->xa + (size_t)r * x->Cp * ea;
        uint8_t *po = x->xo + (size_t)r * x->Cp * eo;
        HVX_Vector s = zero, s2 = zero;
        for (int k = 0; k < C; k += 64) {
            HVX_Vector a0, a1;
            ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
            a0 = vtail(a0, C - k, zero);
            a1 = vtail(a1, C - k - 32, zero);
            if (rms) {
                s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(a0, a0));
                s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(a1, a1));
            } else {
                s = Q6_Vsf_vadd_VsfVsf(s, a0);
                s2 = Q6_Vsf_vadd_VsfVsf(s2, a1);
            }
        }
        float mean = 0.0f, rstd;
        if (rms) {
            const float ss = hsum(Q6_Vsf_vadd_VsfVsf(s, s2));
            rstd = 1.0f / sqrtf(ss / (float)C + x->eps);
        } else {
            mean = hsum(Q6_Vsf_vadd_VsfVsf(s, s2)) / (float)C;
            const HVX_Vector mv = fsplat(mean);
            HVX_Vector v = zero, v2 = zero;
            for (int k = 0; k < C; k += 64) {
                HVX_Vector a0, a1;
                ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
                a0 = vtail(Q6_Vsf_vsub_VsfVsf(a0, mv), C - k, zero);
                a1 = vtail(Q6_Vsf_vsub_VsfVsf(a1, mv), C - k - 32, zero);
                v = Q6_Vsf_vadd_VsfVsf(v, Q6_Vsf_vmpy_VsfVsf(a0, a0));
                v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(a1, a1));
            }
            rstd = 1.0f / sqrtf(hsum(Q6_Vsf_vadd_VsfVsf(v, v2)) / (float)C + x->eps);
        }
        const HVX_Vector mv = fsplat(mean), rv = fsplat(rstd);
        for (int k = 0; k < C; k += 64) {
            HVX_Vector a0, a1;
            ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
            a0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a0, mv), rv);
            a1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(a1, mv), rv);
            if (x->gam) {
                a0 = Q6_Vsf_vmpy_VsfVsf(a0, vld(x->gam + k));
                a1 = Q6_Vsf_vmpy_VsfVsf(a1, vld(x->gam + k + 32));
            }
            if (x->bet) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, vld(x->bet + k));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, vld(x->bet + k + 32));
            }
            st64(po + (size_t)k * eo, x->o16, a0, a1);
        }
    }
}

/* MBH_LNORM with ip[10] = 4 (set by the host for the fp16 HMX variant): groups of four rows (norm4_rows), the
 * remaining rows by norm_task's per-row path (same arithmetic) */
static void norm_task(void *vc, int w, int nw);
static void norm4_task(void *vc, int w, int nw)
{
    row_ctx *x = vc;
    const int ng = x->rows / 4;
    for (;;) {
        const int gi = atomic_fetch_add(&x->next, 1);
        if (gi >= ng) break;
        norm4_rows(x, 4 * gi);
    }
    if (w == 0) {                                          /* tail rows (< 4) on the calling thread */
        row_ctx t = *x;
        t.xa = x->xa + (size_t)ng * 4 * x->Cp * (x->a16 ? 2 : 4);
        t.xo = x->xo + (size_t)ng * 4 * x->Cp * (x->o16 ? 2 : 4);
        t.rows = x->rows - ng * 4;
        atomic_store(&t.next, 0);
        if (t.rows > 0) norm_task(&t, 0, 1);
    }
}

static void softmax_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    row_ctx *x = vc;
    const int C = x->C, ea = x->a16 ? 2 : 4, eo = x->o16 ? 2 : 4;
    const HVX_Vector zero = Q6_V_vzero(), ninf = Q6_V_vsplat_R(0xff800000);
    float *tmp = (float *)(x->xb + (size_t)w * x->Cp * 4);      /* per-worker fp32 row (VTCM) */
    for (;;) {
        const int r = atomic_fetch_add(&x->next, 1);
        if (r >= x->rows) break;
        const uint8_t *pa = x->xa + (size_t)r * x->Cp * ea;
        uint8_t *po = x->xo + (size_t)r * x->Cp * eo;
        HVX_Vector m = ninf;
        for (int k = 0; k < C; k += 64) {
            HVX_Vector a0, a1;
            ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
            m = Q6_Vsf_vmax_VsfVsf(m, vtail(a0, C - k, ninf));
            m = Q6_Vsf_vmax_VsfVsf(m, vtail(a1, C - k - 32, ninf));
        }
        const HVX_Vector mv = fsplat(hmax(m));
        HVX_Vector s = zero, s2 = zero, s3 = zero, s4 = zero;
        int k = 0;
        for (; k + 64 < C; k += 128) {         /* four independent exp chains per iteration (sum order: see note) */
            HVX_Vector a0, a1, a2, a3;
            ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
            ld64(pa + (size_t)(k + 64) * ea, x->a16, &a2, &a3);
            a0 = vexp(Q6_Vsf_vsub_VsfVsf(a0, mv));
            a1 = vexp(Q6_Vsf_vsub_VsfVsf(a1, mv));
            a2 = vexp(Q6_Vsf_vsub_VsfVsf(a2, mv));
            a3 = vexp(Q6_Vsf_vsub_VsfVsf(a3, mv));
            vst(tmp + k, a0);
            vst(tmp + k + 32, a1);
            vst(tmp + k + 64, a2);
            vst(tmp + k + 96, a3);
            s = Q6_Vsf_vadd_VsfVsf(s, vtail(a0, C - k, zero));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, vtail(a1, C - k - 32, zero));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, vtail(a2, C - k - 64, zero));
            s4 = Q6_Vsf_vadd_VsfVsf(s4, vtail(a3, C - k - 96, zero));
        }
        for (; k < C; k += 64) {
            HVX_Vector a0, a1;
            ld64(pa + (size_t)k * ea, x->a16, &a0, &a1);
            a0 = vexp(Q6_Vsf_vsub_VsfVsf(a0, mv));
            a1 = vexp(Q6_Vsf_vsub_VsfVsf(a1, mv));
            vst(tmp + k, a0);
            vst(tmp + k + 32, a1);
            s = Q6_Vsf_vadd_VsfVsf(s, vtail(a0, C - k, zero));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, vtail(a1, C - k - 32, zero));
        }
        const float inv = 1.0f / hsum(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s, s3), Q6_Vsf_vadd_VsfVsf(s2, s4)));
        const HVX_Vector iv = fsplat(inv);
        for (int k = 0; k < C; k += 64)
            st64(po + (size_t)k * eo, x->o16, Q6_Vsf_vmpy_VsfVsf(vld(tmp + k), iv), Q6_Vsf_vmpy_VsfVsf(vld(tmp + k + 32), iv));
    }
}


/* vq-lang-gd: softmax over dense rows of 16 binary16 values (fusion / decoder text attention: up to 84 k rows of 16),
 * four rows per vector: the row max / sum as butterflies within aligned groups of 8 sf lanes (even / odd elements
 * split by the binary16 -> sf conversion), vexp_fast, vrecip; 1D UDMA in / out of 8192-row chunks, double-buffered.
 * (The generic row path pads every row to 64 lanes: ~420 cycles per row.) Bounded error like the generic kind. */
typedef struct { const uint8_t *x; uint8_t *y; int nv; atomic_int next; } sm16_ctx;
static void sm16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    sm16_ctx *c = vc;
    int32_t idx[32];
    for (int i = 0; i < 32; i++) idx[i] = i;
    HVX_Vector iv;
    memcpy(&iv, idx, 128);
    HVX_VectorPred q[3];
    for (int k = 0; k < 3; k++) q[k] = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(iv, Q6_V_vsplat_R(4 >> k)), Q6_V_vzero());
    for (;;) {
        const int v0 = atomic_fetch_add(&c->next, 8);
        if (v0 >= c->nv) break;
        const int v1 = v0 + 8 < c->nv ? v0 + 8 : c->nv;
        for (int v = v0; v < v1; v++) {
            const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(vld(c->x + (size_t)v * 128));
            const HVX_Vector lo = Q6_V_lo_W(w2), hi = Q6_V_hi_W(w2);
            HVX_Vector m = Q6_Vsf_vmax_VsfVsf(lo, hi);
#pragma clang loop unroll(full)
            for (int k = 0; k < 3; k++) {
                const int s = 4 >> k;
                m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vmux_QVV(q[k], Q6_V_vror_VR(m, 4 * s), Q6_V_vror_VR(m, 128 - 4 * s)));
            }
            const HVX_Vector el = vexp_fast(Q6_Vsf_vsub_VsfVsf(lo, m)), eh = vexp_fast(Q6_Vsf_vsub_VsfVsf(hi, m));
            HVX_Vector sm = Q6_Vsf_vadd_VsfVsf(el, eh);
#pragma clang loop unroll(full)
            for (int k = 0; k < 3; k++) {
                const int s = 4 >> k;
                sm = Q6_Vsf_vadd_VsfVsf(sm, Q6_V_vmux_QVV(q[k], Q6_V_vror_VR(sm, 4 * s), Q6_V_vror_VR(sm, 128 - 4 * s)));
            }
            const HVX_Vector r = vrecip(sm);
            vst(c->y + (size_t)v * 128, Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(el, r), Q6_Vsf_vmpy_VsfVsf(eh, r)));
        }
    }
}
static int softmax16_op(const mbh_op *op, uint8_t *base)
{
    const int R = op->ip[1];
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    const int CR = 8192;                                   /* rows per chunk (256 KB) */
    uint8_t *xb[2] = {g_vtcm, g_vtcm + CR * 32}, *yb[2] = {g_vtcm + 2 * CR * 32, g_vtcm + 3 * CR * 32};
    const int nc = (R + CR - 1) / CR;
    int lin[2] = {-1, -1};
    for (int b = 0; b <= nc; b++) {
        if (b < nc) {
            const int r0 = b * CR, rows = R - r0 < CR ? R - r0 : CR;
            lin[b & 1] = mbh_dma_1d(xb[b & 1], X + (size_t)r0 * 32, (uint32_t)rows * 32);
        }
        if (b == 0) continue;
        const int bi = b - 1, r0 = bi * CR, rows = R - r0 < CR ? R - r0 : CR, j = bi & 1;
        mbh_dma_wait(lin[j]);
        sm16_ctx c = {xb[j], yb[j], (rows + 3) / 4};
        atomic_store(&c.next, 0);
        mbh_parallel(sm16_task, &c, mbh_nworkers());
        mbh_dma_1d(Y + (size_t)r0 * 32, yb[j], (uint32_t)rows * 32);
    }
    mbh_dma_drain();
    return 0;
}

/* row ops: ip[1] rows R, ip[2] cols C, ip[3] a row stride, ip[4] b row stride (0 = broadcast row), ip[6] out row
 * stride (elements); in0 a, in1 b, out0; cs = gamma | beta (fp32, padded) for norms */
static int row_op(const mbh_op *op, uint8_t *base, mbh_task_fn fn)
{
    const int R = op->ip[1], C = op->ip[2], sa = op->ip[3], sb = op->ip[4], so = op->ip[6], two = op->ip[7] == 2;
    const int a16 = (op->flags & MBH_F_IN16) != 0, b16 = (op->flags & (1u << 11)) != 0, o16 = (op->flags & MBH_F_OUT16) != 0;
    const int ea = a16 ? 2 : 4, eb = b16 ? 2 : 4, eo = o16 ? 2 : 4;
    const int Cp = (C + 63) & ~63;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    float *gam = NULL, *bet = NULL;
    const int isnorm = op->kind == MBH_LNORM, issm = op->kind == MBH_SOFTMAX;
    if (isnorm && (op->flags & MBH_F_BIAS)) {
        gam = (float *)V; off = al((uint32_t)Cp * 4, 128);
        bet = (float *)(V + off); off = al(off + (uint32_t)Cp * 4, 128);
        mbh_dma_1d(gam, base + op->cs, (uint32_t)C * 4);
        mbh_dma_wait(mbh_dma_1d(bet, base + op->cs + (uint32_t)C * 4, (uint32_t)C * 4));
        if (op->ip[8] & 1) gam = NULL;           /* no gamma */
        if (op->ip[8] & 2) bet = NULL;           /* no beta */
    }
    uint8_t *xbb = NULL;
    const int bbc = two && sb == 0;
    if (bbc) { xbb = V + off; off = al(off + (uint32_t)Cp * eb, 128); mbh_dma_wait(mbh_dma_1d(xbb, base + op->in1, (uint32_t)C * eb)); }
    if (issm) { xbb = V + off; off = al(off + (uint32_t)Cp * 4 * MBH_MAXW, 128); }
    /* two buffer sets: the input UDMA of block i + 1 and the output UDMA of block i overlap the HVX work of block i
     * (descriptors complete in chain order: waiting for in(i + 1) also covers out(i - 1), whose set it reuses) */
    const uint32_t rowb = (uint32_t)Cp * (ea + eo + (two && !bbc ? eb : 0));
    int RB = (int)((g_vtcm_size - off - 8192) / (2 * rowb));
    if (RB > R) RB = R;
    if (RB > 64 && R > RB / 2 && RB > (R + 3) / 4) RB = (R + 3) / 4 > 64 ? (R + 3) / 4 : 64;   /* >= 4 blocks to pipeline */
    if (RB < 1) return AEE_ENOMEMORY;
    uint8_t *xa2[2], *xb2[2], *xo2[2];
    for (int j = 0; j < 2; j++) {
        xa2[j] = V + off; off = al(off + (uint32_t)RB * Cp * ea, 128);
        xb2[j] = xbb;
        if (two && !bbc) { xb2[j] = V + off; off = al(off + (uint32_t)RB * Cp * eb, 128); }
        xo2[j] = V + off; off = al(off + (uint32_t)RB * Cp * eo, 128);
    }
    const uint8_t *A = base + op->in0, *B = two ? base + op->in1 : NULL;
    uint8_t *O = base + op->out0;
    float cpar = op->fp[0];
    const int nb = (R + RB - 1) / RB;
    int slot_in[2] = {-1, -1};
    for (int i = 0; i <= nb; i++) {
        if (i < nb) {                              /* issue the input of block i */
            const int r0 = i * RB, rows = R - r0 < RB ? R - r0 : RB, j = i & 1;
            slot_in[j] = mbh_dma_2d(xa2[j], A + (size_t)r0 * sa * ea, (uint32_t)C * ea, (uint32_t)rows, (uint32_t)Cp * ea, (uint32_t)sa * ea);
            if (two && !bbc)
                slot_in[j] = mbh_dma_2d(xb2[j], B + (size_t)r0 * sb * eb, (uint32_t)C * eb, (uint32_t)rows, (uint32_t)Cp * eb, (uint32_t)sb * eb);
        }
        if (i == 0) continue;
        const int bi = i - 1, r0 = bi * RB, rows = R - r0 < RB ? R - r0 : RB, j = bi & 1;
        mbh_dma_wait(slot_in[j]);
        row_ctx x = {op, xa2[j], xb2[j], xo2[j], rows, C, Cp, a16, b16, o16, bbc, cpar, op->fp[1], gam, bet};
        if (issm) x.xb = xbb;
        atomic_store(&x.next, 0);
        mbh_parallel(fn, &x, mbh_nworkers());
        mbh_dma_2d(O + (size_t)r0 * so * eo, xo2[j], (uint32_t)C * eo, (uint32_t)rows, (uint32_t)so * eo, (uint32_t)Cp * eo);
    }
    mbh_dma_drain();
    return 0;
}

/* host-built UDMA list: cs -> {n, entries[n] of 6 x uint32: src_off, dst_off, row_bytes, nrows, src_stride, dst_stride} */
static int dma_list(const mbh_op *op, uint8_t *base)
{
    const uint32_t *L = (const uint32_t *)(base + op->cs);
    mbh_inval(L, 4);
    const uint32_t n = L[0];
    mbh_inval(L, 4 + n * 24);
    const uint32_t *e = L + 1;
    for (uint32_t i = 0; i < n; i++, e += 6) {
        uint32_t rb = e[2], nr = e[3], ss = e[4], ds = e[5];
        if (ss == rb && ds == rb && nr > 1 && (uint64_t)rb * nr < (1u << 24)) { rb *= nr; nr = 1; }
        if (nr == 1) ss = ds = rb;               /* a stride below the row size hangs the UDMA (board, 2026-11-29) */
        if (rb >= (1u << 24)) {                  /* 24-bit row size: split long single rows */
            for (uint32_t o = 0; o < rb; o += (1u << 22))
                mbh_dma_1d(base + e[1] + o, base + e[0] + o, rb - o < (1u << 22) ? rb - o : (1u << 22));
            continue;
        }
        mbh_dma_2d(base + e[1], base + e[0], rb, nr, ds, ss);
    }
    mbh_dma_drain();
    return 0;
}

static int bmm_op(const mbh_op *op, uint8_t *base);
int mbh_gemm_hmx(const uint16_t *A, int lda, const uint16_t *B, int bsk, int bsn, uint16_t *C, int csm, int M, int K, int N, float scale);
static int sdpa_op(const mbh_op *op, uint8_t *base);
static int im2col_nchw(const mbh_op *op, uint8_t *base);
static int maxpool_nhwc(const mbh_op *op, uint8_t *base);
static int convt_op(const mbh_op *op, uint8_t *base);
static int trans_op(const mbh_op *op, uint8_t *base);
static int rope_op(const mbh_op *op, uint8_t *base);
static int conv_op(const mbh_op *op, uint8_t *base);
int mbh_dwc(const mbh_op *op, uint8_t *base);          /* dsp/mbhtp_dwc.c (vq-ports) */
int mbh_msda(const mbh_op *op, uint8_t *base);         /* dsp/mbhtp_msda.c (vq-lang-gd) */
int mbh_wattn(const mbh_op *op, uint8_t *base);        /* dsp/mbhtp_wattn.c (vq-lang-gd) */
int mbh_glue(const mbh_op *op, uint8_t *base)
{
    switch (op->kind) {
    case MBH_EW: return row_op(op, base, ew_task);
    case MBH_LNORM: return row_op(op, base, op->ip[10] == 4 && !op->ip[9] ? norm4_task : norm_task);
    case MBH_SOFTMAX:
        if (op->ip[2] == 16 && op->ip[3] == 16 && op->ip[6] == 16 && (op->flags & MBH_F_IN16) && (op->flags & MBH_F_OUT16) &&
            !(op->ip[1] & 3) && op->ip[9] == 0)
            return softmax16_op(op, base);              /* vq-lang-gd: dense rows of 16 */
        return row_op(op, base, softmax_task);
    case MBH_COPY2D: return dma_list(op, base);
    case MBH_BMM: return bmm_op(op, base);
    case MBH_SDPA: return sdpa_op(op, base);
    case MBH_IM2COL: return im2col_nchw(op, base);
    case MBH_POOL: return maxpool_nhwc(op, base);
    case MBH_CONVT: return convt_op(op, base);
    case MBH_TRANS: return trans_op(op, base);
    case MBH_ROPE: return rope_op(op, base);
    case MBH_CONV: return conv_op(op, base);
    case MBH_DWC: return mbh_dwc(op, base);
    case MBH_MSDA: return mbh_msda(op, base);
    case MBH_WATTN: return mbh_wattn(op, base);
    }
    if (op->kind >= 32 && op->kind < 48) return mbh_f16x(op, base);     /* dsp/mbhtp_f16x.c */
    if (op->kind >= 56 && op->kind < 64) return mbh_fd(op, base);       /* dsp/mbhtp_fd.c (FastDepth NHWC variant) */
    return AEE_EUNSUPPORTED;
}

/* ======================= fp16 GEMM family (bmm_strided, matmul, sdpa) =======================
 * C[m][n] = sum_k A[m][k] B[k][n] with fp32 accumulation in the reference's order (k ascending, one accumulator per
 * output): Q6_Wsf_vmpyacc_WsfVhfVhf multiplies binary16 operands exactly into fp32 and adds with one IEEE rounding
 * (checked against kern_ref by --check). B is staged in VTCM as [K][Np] binary16 rows (transposed on the DSP by six
 * perfect-shuffle rounds per 64 x 64 block when the plan stores it k-contiguous); A is read as scalars through the
 * DSP cache. */
static inline void vtrans64(HVX_Vector *v, HVX_Vector *tmp)      /* 64 x 64 binary16 block in v[0..63], in place */
{
    for (int round = 0; round < 6; round++) {      /* ping-pong (six rounds end in v): no copy-back pass */
        HVX_Vector *s = (round & 1) ? tmp : v, *d = (round & 1) ? v : tmp;
        for (int i = 0; i < 32; i++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(s[i + 32], s[i], -2);
            d[2 * i] = Q6_V_lo_W(p);
            d[2 * i + 1] = Q6_V_hi_W(p);
        }
    }
}

typedef struct {
    const uint16_t *A;                     /* DDR (cached reads), row stride lda elements, k stride 1 */
    int lda;
    const uint16_t *Bv;                    /* VTCM [K][Np] */
    int M, K, N, Np;
    uint16_t *Cv;                          /* VTCM staging [M][Np] */
    float scale;                           /* applied to the fp32 sum (sdpa: 1/sqrt(D); 1 = none) */
    atomic_int next;
    const float *rbias;                    /* per output row fp32 bias added to the sum before the rounding (or NULL) */
} gemm_ctx;

#define GNB 8                              /* 64-column blocks per pass (16 accumulator vectors) */
/* one row m, NB column blocks: the accumulators stay in registers only when NB is a compile-time constant */
static inline __attribute__((always_inline)) void gemm_row(const gemm_ctx *g, const uint16_t *a, int b0, uint16_t *cr, const int NB)
{
    HVX_VectorPair acc[GNB];
#pragma clang loop unroll(full)
    for (int j = 0; j < NB; j++) acc[j] = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
    const uint16_t *bp = g->Bv + (size_t)b0 * 64;
    const int Np = g->Np;
    for (int k = 0; k < g->K; k++) {
        const uint32_t h = a[k];
        const HVX_Vector av = Q6_V_vsplat_R((int32_t)(h | h << 16));
        const uint16_t *br = bp + (size_t)k * Np;
#pragma clang loop unroll(full)
        for (int j = 0; j < NB; j++) acc[j] = Q6_Wsf_vmpyacc_WsfVhfVhf(acc[j], av, vld(br + 64 * j));
    }
    const HVX_Vector sc = fsplat(g->scale);
    const HVX_Vector bvv = fsplat(g->rbias ? g->rbias[(a - g->A) / g->lda] : 0.0f);
#pragma clang loop unroll(full)
    for (int j = 0; j < NB; j++) {
        HVX_Vector lo = Q6_V_lo_W(acc[j]), hi = Q6_V_hi_W(acc[j]);
        if (g->scale != 1.0f) { lo = Q6_Vsf_vmpy_VsfVsf(lo, sc); hi = Q6_Vsf_vmpy_VsfVsf(hi, sc); }
        if (g->rbias) { lo = Q6_Vsf_vadd_VsfVsf(lo, bvv); hi = Q6_Vsf_vadd_VsfVsf(hi, bvv); }
        vst(cr + 64 * j, Q6_Vhf_vcvt_VsfVsf(lo, hi));      /* lo = even, hi = odd columns: out[2j], out[2j+1] */
    }
}

static void gemm_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    gemm_ctx *g = vc;
    const int nblk = g->Np / 64;
    for (;;) {
        const int m = atomic_fetch_add(&g->next, 1);
        if (m >= g->M) break;
        const uint16_t *a = g->A + (size_t)m * g->lda;
        for (int b0 = 0; b0 < nblk; b0 += GNB) {
            const int nb = nblk - b0 < GNB ? nblk - b0 : GNB;
            uint16_t *cr = g->Cv + (size_t)m * g->Np + (size_t)b0 * 64;
            switch (nb) {
            case 1: gemm_row(g, a, b0, cr, 1); break;
            case 2: gemm_row(g, a, b0, cr, 2); break;
            case 3: gemm_row(g, a, b0, cr, 3); break;
            case 4: gemm_row(g, a, b0, cr, 4); break;
            case 5: gemm_row(g, a, b0, cr, 5); break;
            case 6: gemm_row(g, a, b0, cr, 6); break;
            case 7: gemm_row(g, a, b0, cr, 7); break;
            default: gemm_row(g, a, b0, cr, 8); break;
            }
        }
    }
}

typedef struct { HVX_Vector *buf; uint16_t *src; uint16_t *dst; int R, C, Rp, Cp; atomic_int next; } tr_ctx;
static void trans_task(void *vc, int w, int nw)
{
    (void)nw;
    tr_ctx *t = vc;
    HVX_Vector *v = t->buf + (size_t)w * 128, *tmp = v + 64;
    const int nbr = t->Rp / 64, nbc = t->Cp / 64;
    for (;;) {
        const int b = atomic_fetch_add(&t->next, 1);
        if (b >= nbr * nbc) break;
        const int br = b / nbc, bc = b % nbc;
        for (int i = 0; i < 64; i++) v[i] = vld(t->src + (size_t)(br * 64 + i) * t->Cp + bc * 64);
        vtrans64(v, tmp);
        for (int i = 0; i < 64; i++) vst(t->dst + (size_t)(bc * 64 + i) * t->Rp + br * 64, v[i]);
    }
}

/* one GEMM: A (DDR, element stride 1 in k), B (DDR: bsn == 1 -> rows of N with stride bsk; else bsk == 1 -> rows of
 * K with stride bsn, transposed), C (DDR, csn == 1, row stride csm). VTCM: B staging, transpose scratch, C staging. */
static const float *g_gemm_rbias;          /* row bias for the next gemm1 call (conv2d), DDR, cached */
static int gemm1(const uint16_t *A, int lda, const uint16_t *B, int bsk, int bsn, uint16_t *C, int csm, int M, int K, int N,
                 float scale)
{
    const int Np = (N + 63) & ~63, Kp = (K + 63) & ~63;
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint16_t *Bv = (uint16_t *)V; off = al((uint32_t)Kp * Np * 2, 2048);
    uint16_t *Bt = NULL;
    HVX_Vector *tbuf = NULL;
    if (bsn != 1) {
        Bt = (uint16_t *)(V + off); off = al(off + (uint32_t)Np * Kp * 2, 2048);
        tbuf = (HVX_Vector *)(V + off); off = al(off + 128u * 128 * MBH_MAXW, 2048);
    }
    int MB = (int)((g_vtcm_size - off - 4096) / ((uint32_t)Np * 2));
    if (MB > M) MB = M;
    if (MB < 1 || off > g_vtcm_size) return AEE_ENOMEMORY;
    uint16_t *Cv = (uint16_t *)(V + off);
    if (bsn == 1) {
        mbh_dma_wait(mbh_dma_2d(Bv, B, (uint32_t)N * 2, (uint32_t)K, (uint32_t)Np * 2, (uint32_t)bsk * 2));
    } else {
        mbh_dma_wait(mbh_dma_2d(Bt, B, (uint32_t)K * 2, (uint32_t)N, (uint32_t)Kp * 2, (uint32_t)bsn * 2));
        tr_ctx t = {tbuf, Bt, Bv, Np, Kp, Np, Kp};
        atomic_store(&t.next, 0);
        mbh_parallel(trans_task, &t, mbh_nworkers());
    }
    mbh_inval(A, (uint32_t)((size_t)(M - 1) * lda + K) * 2);
    for (int m0 = 0; m0 < M; m0 += MB) {
        const int rows = M - m0 < MB ? M - m0 : MB;
        gemm_ctx g = {A + (size_t)m0 * lda, lda, Bv, rows, K, N, Np, Cv, scale};
        g.rbias = g_gemm_rbias ? g_gemm_rbias + m0 : NULL;
        atomic_store(&g.next, 0);
        mbh_parallel(gemm_task, &g, mbh_nworkers());
        mbh_dma_wait(mbh_dma_2d(C + (size_t)m0 * csm, Cv, (uint32_t)N * 2, (uint32_t)rows, (uint32_t)csm * 2, (uint32_t)Np * 2));
    }
    return 0;
}

/* MBH_BMM: ip[0..19] = bmm_strided parameters (B0, B1, M, K, N, ao, as0, as1, asm, ask, bo, bs0, bs1, bsk, bsn, co, cs0,
 * cs1, csm, csn); ip[20] = 1: scale fp[0] (sdpa scores) */
static int bmm_op(const mbh_op *op, uint8_t *base)
{
    const int32_t *p = op->ip;
    const uint16_t *A = (const uint16_t *)(base + op->in0), *B = (const uint16_t *)(base + op->in1);
    uint16_t *C = (uint16_t *)(base + op->out0);
    const float sc = p[20] ? op->fp[0] : 1.0f;
    for (int x = 0; x < p[0]; x++)
        for (int y = 0; y < p[1]; y++) {
            if (p[21]) {                         /* opt-in HMX fp16 (dsp/mbhtp_attn.c) */
                int e = mbh_gemm_hmx(A + p[5] + x * p[6] + y * p[7], p[8], B + p[10] + x * p[11] + y * p[12], p[13], p[14],
                                     C + p[15] + x * p[16] + y * p[17], p[18], p[2], p[3], p[4], sc);
                if (e == 0) continue;
                if (e != AEE_EUNSUPPORTED) return e;
            }
            int e = gemm1(A + p[5] + x * p[6] + y * p[7], p[8], B + p[10] + x * p[11] + y * p[12], p[13], p[14],
                          C + p[15] + x * p[16] + y * p[17], p[18], p[2], p[3], p[4], sc);
            if (e) return e;
        }
    return 0;
}

/* MBH_SDPA: q, k, v [BH][S][D] binary16 -> y, fused per query row: scores = q K^T in fp32 (binary16 products exact,
 * fp32 sums in d order), * 1/sqrt(D), max, exp, sum in fp32; P = exp(s - max) rounded to binary16 for the P v product
 * (fp32 accumulation), divided by the fp32 sum at the end. Bounded error (vector exp; P in binary16). */
typedef struct {
    const uint16_t *q;                     /* DDR (cached scalar reads) [S][D] */
    const uint16_t *Kt;                    /* VTCM [Dp][Sp] */
    const uint16_t *Vv;                    /* VTCM [S][Dp] */
    uint16_t *Y;                           /* VTCM staging [S][Dp] */
    float *sc;                             /* VTCM per worker [Sp] */
    int S, D, Sp, Dp;                      /* S queries; Sp = padded key count */
    float scale;
    int T;                                 /* keys / values (vq-ports: = S unless the plan gives Skv) */
    atomic_int next;
} sdpa_ctx;

static inline __attribute__((always_inline)) void sdpa_scores(const sdpa_ctx *c, const uint16_t *qi, float *sc, int b0, const int NB)
{
    const HVX_Vector zero = Q6_V_vzero(), scv = fsplat(c->scale);
    HVX_VectorPair acc[GNB];
#pragma clang loop unroll(full)
    for (int j = 0; j < NB; j++) acc[j] = Q6_W_vcombine_VV(zero, zero);
    for (int d = 0; d < c->D; d++) {
        const uint32_t h = qi[d];
        const HVX_Vector av = Q6_V_vsplat_R((int32_t)(h | h << 16));
        const uint16_t *kr = c->Kt + (size_t)d * c->Sp + (size_t)b0 * 64;
#pragma clang loop unroll(full)
        for (int j = 0; j < NB; j++) acc[j] = Q6_Wsf_vmpyacc_WsfVhfVhf(acc[j], av, vld(kr + 64 * j));
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < NB; j++) {          /* lo = even, hi = odd columns: re-interleave to column order */
        HVX_VectorPair o = Q6_W_vshuff_VVR(Q6_V_hi_W(acc[j]), Q6_V_lo_W(acc[j]), -4);
        vst(sc + (size_t)(b0 + j) * 64, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(o), scv));
        vst(sc + (size_t)(b0 + j) * 64 + 32, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(o), scv));
    }
}

static void sdpa_task(void *vc, int w, int nw)
{
    (void)nw;
    sdpa_ctx *c = vc;
    const int nblk = c->Sp / 64, ndb = c->Dp / 64;
    float *sc = c->sc + (size_t)w * c->Sp;
    uint16_t pbuf[2048 + 64] __attribute__((aligned(128)));
    const HVX_Vector ninf = Q6_V_vsplat_R(0xff800000), zero = Q6_V_vzero();
    for (;;) {
        const int i = atomic_fetch_add(&c->next, 1);
        if (i >= c->S) break;
        const uint16_t *qi = c->q + (size_t)i * c->D;
        for (int b0 = 0; b0 < nblk; b0 += GNB) {
            const int nb = nblk - b0 < GNB ? nblk - b0 : GNB;
            switch (nb) {
            case 1: sdpa_scores(c, qi, sc, b0, 1); break;
            case 2: sdpa_scores(c, qi, sc, b0, 2); break;
            case 3: sdpa_scores(c, qi, sc, b0, 3); break;
            case 4: sdpa_scores(c, qi, sc, b0, 4); break;
            case 5: sdpa_scores(c, qi, sc, b0, 5); break;
            case 6: sdpa_scores(c, qi, sc, b0, 6); break;
            case 7: sdpa_scores(c, qi, sc, b0, 7); break;
            default: sdpa_scores(c, qi, sc, b0, 8); break;
            }
        }
        HVX_Vector m = ninf;
        for (int k = 0; k < c->Sp; k += 32) m = Q6_Vsf_vmax_VsfVsf(m, vtail(vld(sc + k), c->T - k, ninf));
        const HVX_Vector mv = fsplat(hmax(m));
        HVX_Vector s = zero;
        for (int k = 0; k < c->Sp; k += 64) {
            HVX_Vector e0 = vtail(vexp(Q6_Vsf_vsub_VsfVsf(vld(sc + k), mv)), c->T - k, zero);
            HVX_Vector e1 = vtail(vexp(Q6_Vsf_vsub_VsfVsf(vld(sc + k + 32), mv)), c->T - k - 32, zero);
            s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vadd_VsfVsf(e0, e1));
            vst(pbuf + k, Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(e0, e1)));
        }
        const float inv = 1.0f / hsum(s);
        HVX_VectorPair acc[2];
        acc[0] = acc[1] = Q6_W_vcombine_VV(zero, zero);
        if (ndb == 1) {
            HVX_VectorPair a0 = acc[0], a1 = acc[0];          /* two chains (even / odd j), summed at the end */
            int j = 0;
            for (; j + 1 < c->T; j += 2) {
                const uint32_t h0 = pbuf[j], h1 = pbuf[j + 1];
                a0 = Q6_Wsf_vmpyacc_WsfVhfVhf(a0, Q6_V_vsplat_R((int32_t)(h0 | h0 << 16)), vld(c->Vv + (size_t)j * c->Dp));
                a1 = Q6_Wsf_vmpyacc_WsfVhfVhf(a1, Q6_V_vsplat_R((int32_t)(h1 | h1 << 16)), vld(c->Vv + (size_t)(j + 1) * c->Dp));
            }
            if (j < c->T) {
                const uint32_t h0 = pbuf[j];
                a0 = Q6_Wsf_vmpyacc_WsfVhfVhf(a0, Q6_V_vsplat_R((int32_t)(h0 | h0 << 16)), vld(c->Vv + (size_t)j * c->Dp));
            }
            acc[0] = Q6_W_vcombine_VV(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(a0), Q6_V_hi_W(a1)), Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(a0), Q6_V_lo_W(a1)));
        } else
            for (int j = 0; j < c->T; j++) {
                const uint32_t h = pbuf[j];
                const HVX_Vector pv = Q6_V_vsplat_R((int32_t)(h | h << 16));
                const uint16_t *vr = c->Vv + (size_t)j * c->Dp;
                for (int t = 0; t < ndb; t++) acc[t] = Q6_Wsf_vmpyacc_WsfVhfVhf(acc[t], pv, vld(vr + 64 * t));
            }
        const HVX_Vector iv = fsplat(inv);
        for (int t = 0; t < ndb; t++)
            vst(c->Y + (size_t)i * c->Dp + 64 * t,
                Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(acc[t]), iv), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(acc[t]), iv)));
    }
}

int mbh_sdpa_hmx(const mbh_op *op, uint8_t *base);
int mbh_attn16(const mbh_op *op, uint8_t *base);
int mbh_attn16b(const mbh_op *op, uint8_t *base);
int mbh_attn_tiny(const mbh_op *op, uint8_t *base);
static int sdpa_op(const mbh_op *op, uint8_t *base)
{
    const int kvlen = op->ip[21];            /* vq-ports: Skv != S (the host sets it only then) */
    if (kvlen && op->ip[12]) {               /* HMX: mbh_attn16 (Sk = ip[14], explicit strides) over <= 1024-query chunks */
        mbh_op o2 = *op;
        int e = 0;
        for (int q0 = 0; q0 < op->ip[1] && !e; q0 += 1024) {
            o2.ip[1] = op->ip[1] - q0 < 1024 ? op->ip[1] - q0 : 1024;
            o2.in0 = op->in0 + (uint32_t)q0 * op->ip[3] * 2;
            o2.out0 = op->out0 + (uint32_t)q0 * op->ip[9] * 2;
            e = mbh_attn16(&o2, base);
        }
        if (e != AEE_EUNSUPPORTED && e != AEE_ENOMEMORY) return e;
    }
    if (kvlen) goto hvx;                     /* the HVX path below (contiguous q / k / v / y) */
    if (op->ip[12] == 3) {                   /* opt-in fp16 HMX variant, tiny shapes: HVX fp32 (dsp/mbhtp_attn_tiny.c) */
        const int e = mbh_attn_tiny(op, base);
        if (e != AEE_EUNSUPPORTED && e != AEE_ENOMEMORY) return e;
    }
    if (op->ip[12]) {                        /* opt-in fp16 HMX variant: pipelined general attention, heads batched */
        int e = op->ip[16] ? AEE_EUNSUPPORTED : mbh_attn16b(op, base);
        if (e == AEE_EUNSUPPORTED || e == AEE_ENOMEMORY) e = mbh_attn16(op, base);
        if (e != AEE_EUNSUPPORTED) return e;
    }
    if (!op->ip[23]) {                       /* HMX fp16 path (dsp/mbhtp_attn.c) unless the host asked for the HVX one */
        const int e = mbh_sdpa_hmx(op, base);
        if (e != AEE_EUNSUPPORTED) return e;
    }
hvx:;
    const int BH = op->ip[0], S = op->ip[1], D = op->ip[2], T = kvlen ? kvlen : S;
    const int Sp = (T + 63) & ~63, Dp = (D + 63) & ~63, Sy = kvlen ? S : Sp;      /* Sp: keys (padded); Sy: staged rows of Y */
    if (Dp > 128 || Sp > 2048) return AEE_EUNSUPPORTED;
    const uint16_t *q = (const uint16_t *)(base + op->in0), *k = (const uint16_t *)(base + op->in1),
                   *v = (const uint16_t *)(base + op->in2);
    uint16_t *y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    uint16_t *Kt = (uint16_t *)V; off = al((uint32_t)Dp * Sp * 2, 2048);
    uint16_t *Ks = (uint16_t *)(V + off); off = al(off + (uint32_t)Sp * Dp * 2, 2048);
    uint16_t *Vv = (uint16_t *)(V + off); off = al(off + (uint32_t)Sp * Dp * 2, 2048);
    uint16_t *Y = (uint16_t *)(V + off); off = al(off + (uint32_t)Sy * Dp * 2, 2048);
    float *sc = (float *)(V + off); off = al(off + (uint32_t)Sp * 4 * MBH_MAXW, 2048);
    HVX_Vector *tbuf = (HVX_Vector *)(V + off); off = al(off + 128u * 128 * MBH_MAXW, 2048);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const float scale = 1.0f / sqrtf((float)D);
    for (int b = 0; b < BH; b++) {
        const size_t o = (size_t)b * S * D, ok = (size_t)b * T * D;
        mbh_dma_2d(Ks, k + ok, (uint32_t)D * 2, (uint32_t)T, (uint32_t)Dp * 2, (uint32_t)D * 2);
        mbh_dma_2d(Vv, v + ok, (uint32_t)D * 2, (uint32_t)T, (uint32_t)Dp * 2, (uint32_t)D * 2);
        mbh_dma_drain();
        if (D < Dp) for (int s0 = 0; s0 < T; s0++) for (int d = D; d < Dp; d++) Vv[(size_t)s0 * Dp + d] = 0;
        tr_ctx t = {tbuf, Ks, Kt, Sp, Dp, Sp, Dp};
        atomic_store(&t.next, 0);
        mbh_parallel(trans_task, &t, mbh_nworkers());
        mbh_inval(q + o, (uint32_t)S * D * 2);
        sdpa_ctx c = {q + o, Kt, Vv, Y, sc, S, D, Sp, Dp, scale, T};
        atomic_store(&c.next, 0);
        mbh_parallel(sdpa_task, &c, mbh_nworkers());
        mbh_dma_wait(mbh_dma_2d(y + o, Y, (uint32_t)D * 2, (uint32_t)S, (uint32_t)D * 2, (uint32_t)Dp * 2));
    }
    return 0;
}

/* ======================= im2col, NCHW binary16 (P(13) = 0) =======================
 * Output rows (oh, ow), columns (ic, kh, kw). Per output row oh the input rows ih = oh*SH - PH + kh of every channel
 * are staged in VTCM with zero margins; for a block of 64 output pixels each column (ic, kh, kw) is one vector of the
 * 64 pixels' values (unaligned VTCM load; stride 2 via vdeal), and 64 x 64 transposes turn the [column][pixel] block
 * into [pixel][column] rows, which UDMA writes out. Pure data movement: byte-identical. */
typedef struct {
    const uint16_t *slab;                  /* [ohb][IC][KH][IWs] */
    uint16_t *out;                         /* [nblk][64][KKp] staging */
    HVX_Vector *tbuf;
    int IC, KH, KW, SW, DW, PWs, IWs, OW, KK, KKp, ohb, nbo, PW;
    atomic_int next;
} i2c_ctx;

static void i2c_task(void *vc, int w, int nw)
{
    (void)nw;
    i2c_ctx *c = vc;
    HVX_Vector *v = c->tbuf + (size_t)w * 128, *tmp = v + 64;
    const int nb = c->ohb * c->nbo;
    for (;;) {
        const int b = atomic_fetch_add(&c->next, 1);
        if (b >= nb) break;
        const int lo = b / c->nbo, ob = b % c->nbo, ow0 = ob * 64;
        uint16_t *st = c->out + (size_t)b * 64 * c->KKp;
        for (int cb = 0; cb < c->KKp; cb += 64) {
            for (int j = 0; j < 64; j++) {
                const int col = cb + j;
                if (col >= c->KK) { v[j] = Q6_V_vzero(); continue; }
                const int kw = col % c->KW, kh = (col / c->KW) % c->KH, ic = col / (c->KW * c->KH);
                const uint16_t *row = c->slab + (((size_t)lo * c->IC + ic) * c->KH + kh) * c->IWs;
                const int x0 = ow0 * c->SW + kw * c->DW + c->PWs - c->PW;  /* staged index (PWs + iw) of iw = ow*SW - PW + kw*DW */
                if (c->SW == 1) v[j] = *(const HVX_UVector *)(row + x0);
                else {
                    HVX_Vector a = *(const HVX_UVector *)(row + x0), bb = *(const HVX_UVector *)(row + x0 + 64);
                    v[j] = Q6_V_lo_W(Q6_W_vdeal_VVR(bb, a, -2));            /* even elements of 128 */
                }
            }
            vtrans64(v, tmp);
            for (int i = 0; i < 64; i++) vst(st + (size_t)i * c->KKp + cb, v[i]);
        }
    }
}

/* ip: IC, IH, IW, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW (kern_ref im2col order) */
static int im2col_nchw(const mbh_op *op, uint8_t *base)
{
    const int IC = op->ip[0], IH = op->ip[1], IW = op->ip[2], OH = op->ip[3], OW = op->ip[4], KH = op->ip[5], KW = op->ip[6],
              SH = op->ip[7], SW = op->ip[8], PH = op->ip[9], PW = op->ip[10], DH = op->ip[11], DW = op->ip[12];
    if (SW > 2) return AEE_EUNSUPPORTED;
    const int KK = IC * KH * KW, KKp = (KK + 63) & ~63, nbo = (OW + 63) / 64;
    const int PWs = 64;                                         /* left margin (>= PW), aligned */
    const int IWs = (int)al((uint32_t)(PWs + nbo * 64 * SW + KW * DW + 192), 64);
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    uint8_t *V = g_vtcm;
    const uint32_t slab1 = (uint32_t)IC * KH * IWs * 2, blk = 64u * KKp * 2;
    HVX_Vector *tbuf = (HVX_Vector *)V;
    uint32_t off = al(128u * 128 * MBH_MAXW, 2048);
    int ohb = (int)((g_vtcm_size - off - 8192) / (slab1 + (uint32_t)nbo * blk));
    if (ohb > OH) ohb = OH;
    if (ohb > 16) ohb = 16;
    if (ohb < 1) return AEE_ENOMEMORY;
    uint16_t *slab = (uint16_t *)(V + off); off = al(off + (uint32_t)ohb * slab1, 2048);
    uint16_t *stg = (uint16_t *)(V + off);
    /* zero the slab once: margins and out-of-range rows stay zero; interiors are overwritten by DMA */
    for (uint32_t i = 0; i < (uint32_t)ohb * slab1; i += 128) vst((uint8_t *)slab + i, Q6_V_vzero());
    for (int oh0 = 0; oh0 < OH; oh0 += ohb) {
        const int n = OH - oh0 < ohb ? OH - oh0 : ohb;
        for (int lo = 0; lo < n; lo++)
            for (int kh = 0; kh < KH; kh++) {
                const int ih = (oh0 + lo) * SH - PH + kh * DH;
                uint16_t *dst = slab + ((size_t)lo * IC * KH + kh) * IWs + PWs;
                if (ih < 0 || ih >= IH) {                           /* zero row for every channel */
                    for (int ic = 0; ic < IC; ic++) {
                        uint16_t *r = slab + (((size_t)lo * IC + ic) * KH + kh) * IWs;
                        for (int i = 0; i < IWs; i += 64) vst(r + i, Q6_V_vzero());
                    }
                    continue;
                }
                mbh_dma_2d(dst, X + (size_t)ih * IW, (uint32_t)IW * 2, (uint32_t)IC, (uint32_t)KH * IWs * 2, (uint32_t)IH * IW * 2);
            }
        mbh_dma_drain();
        i2c_ctx c = {slab, stg, tbuf, IC, KH, KW, SW, DW, PWs, IWs, OW, KK, KKp, n, nbo, PW};
        atomic_store(&c.next, 0);
        mbh_parallel(i2c_task, &c, mbh_nworkers());
        for (int lo = 0; lo < n; lo++)
            for (int ob = 0; ob < nbo; ob++) {
                const int rows = OW - ob * 64 < 64 ? OW - ob * 64 : 64;
                mbh_dma_2d(Y + ((size_t)(oh0 + lo) * OW + ob * 64) * KK, stg + (size_t)(lo * nbo + ob) * 64 * KKp, (uint32_t)KK * 2,
                           (uint32_t)rows, (uint32_t)KK * 2, (uint32_t)KKp * 2);
            }
        mbh_dma_drain();
        /* a zero row written for this block must not leak into the next one: rows are re-zeroed or overwritten */
    }
    return 0;
}

/* ======================= maxpool2d, [IH*IW][C] binary16 (P(14) = 1), C % 64 == 0 =======================
 * m = -inf; m = v > m ? v : m over the window in the reference's (kh, kw) order: binary16 compares on 64 channels at a
 * time. Byte-identical. Input rows of a block of output rows are staged in VTCM. */
typedef struct {
    const uint16_t *xs;                    /* staged input rows [nih][IW][C], first staged row = ihs */
    uint16_t *ys;                          /* [nrow][OW][C] */
    int ihs, nih, IH, IW, OW, C, KH, KW, SH, SW, PH, PW, DH, DW, oh0, nrow;
    atomic_int next;
} mp_ctx;
static void mp_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    mp_ctx *c = vc;
    const int tot = c->nrow * c->OW;
    const HVX_Vector ninf = Q6_V_vsplat_R(0xfc00fc00);
    for (;;) {
        const int i0 = atomic_fetch_add(&c->next, 8);
        if (i0 >= tot) break;
        for (int i = i0; i < i0 + 8 && i < tot; i++) {
            const int lo = i / c->OW, ow = i % c->OW, oh = c->oh0 + lo;
            for (int cc = 0; cc < c->C; cc += 64) {
                HVX_Vector m = ninf;
                for (int kh = 0; kh < c->KH; kh++) {
                    const int ih = oh * c->SH - c->PH + kh * c->DH;
                    if (ih < 0 || ih >= c->IH) continue;
                    for (int kw = 0; kw < c->KW; kw++) {
                        const int iw = ow * c->SW - c->PW + kw * c->DW;
                        if (iw < 0 || iw >= c->IW) continue;
                        HVX_Vector v = vld(c->xs + ((size_t)(ih - c->ihs) * c->IW + iw) * c->C + cc);
                        m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(v, m), v, m);
                    }
                }
                vst(c->ys + ((size_t)lo * c->OW + ow) * c->C + cc, m);
            }
        }
    }
}
/* ip: N, C, IH, IW, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW (kern_ref order) */
static int maxpool_nhwc(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[0] * op->ip[1], IH = op->ip[2], IW = op->ip[3], OH = op->ip[4], OW = op->ip[5], KH = op->ip[6],
              KW = op->ip[7], SH = op->ip[8], SW = op->ip[9], PH = op->ip[10], PW = op->ip[11], DH = op->ip[12], DW = op->ip[13];
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    const uint32_t rowin = (uint32_t)IW * C * 2, rowout = (uint32_t)OW * C * 2;
    /* rows per block: nrow outputs need (nrow - 1) * SH + (KH - 1) * DH + 1 inputs */
    int nrow = OH;
    while (nrow > 1 && ((uint64_t)((nrow - 1) * SH + (KH - 1) * DH + 1) * rowin + (uint64_t)nrow * rowout) > g_vtcm_size - 8192) nrow--;
    if (((uint64_t)((KH - 1) * DH + 1) * rowin + rowout) > g_vtcm_size - 8192) return AEE_ENOMEMORY;
    uint16_t *xs = (uint16_t *)g_vtcm;
    for (int oh0 = 0; oh0 < OH; oh0 += nrow) {
        const int n = OH - oh0 < nrow ? OH - oh0 : nrow;
        int ihs = oh0 * SH - PH, ihe = (oh0 + n - 1) * SH - PH + (KH - 1) * DH + 1;
        if (ihs < 0) ihs = 0;
        if (ihe > IH) ihe = IH;
        const int nih = ihe - ihs;
        uint16_t *ys = (uint16_t *)((uint8_t *)g_vtcm + al((uint32_t)nih * rowin, 2048));
        mbh_dma_wait(mbh_dma_1d(xs, X + (size_t)ihs * IW * C, (uint32_t)nih * rowin));
        mp_ctx c = {xs, ys, ihs, nih, IH, IW, OW, C, KH, KW, SH, SW, PH, PW, DH, DW, oh0, n};
        atomic_store(&c.next, 0);
        mbh_parallel(mp_task, &c, mbh_nworkers());
        mbh_dma_wait(mbh_dma_1d(Y + (size_t)oh0 * OW * C, ys, (uint32_t)n * rowout));
    }
    return 0;
}

/* ======================= conv_transpose2d with kernel == stride, no padding, groups 1 =======================
 * Non-overlapping: y[oc][ih*KH + kh][iw*KW + kw] = b[oc] + sum_ic x[ic][ih][iw] w[ic][oc][kh][kw]. As one GEMM
 * C[(oc,kh,kw)][(ih,iw)] = Wt x with the weights transposed to [(oc,kh,kw)][ic] binary16 at prepare (cs), C in the
 * scratch (cs + weights), then an HVX interleave of the KW column phases plus the bias. Bounded error (the reference
 * starts each sum at the bias; C is rounded to binary16 before the bias add). */
typedef struct { const uint16_t *C; uint16_t *Y; const float *bias; int OC, IH, IW, KH, KW, Ms; atomic_int next; } ct_ctx;
static void ct_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ct_ctx *c = vc;
    const int OWo = c->IW * c->KW;
    const int nrows = c->OC * c->IH * c->KH;
    for (;;) {
        const int r = atomic_fetch_add(&c->next, 1);
        if (r >= nrows) break;
        const int oc = r / (c->IH * c->KH), rem = r % (c->IH * c->KH), ih = rem / c->KH, kh = rem % c->KH;
        const HVX_Vector bv = fsplat(c->bias ? c->bias[oc] : 0.0f);
        uint16_t *yr = c->Y + ((size_t)oc * c->IH * c->KH + (size_t)ih * c->KH + kh) * OWo;
        for (int i0 = 0; i0 < c->IW; i0 += 64) {
            HVX_Vector v[4];
            for (int kw = 0; kw < c->KW; kw++)
                v[kw] = *(const HVX_UVector *)(c->C + (size_t)((oc * c->KH + kh) * c->KW + kw) * c->Ms + (size_t)ih * c->IW + i0);
            HVX_Vector o[4];
            int no;
            if (c->KW == 1) { o[0] = v[0]; no = 1; }
            else if (c->KW == 2) { HVX_VectorPair p = Q6_W_vshuff_VVR(v[1], v[0], -2); o[0] = Q6_V_lo_W(p); o[1] = Q6_V_hi_W(p); no = 2; }
            else {
                HVX_VectorPair a = Q6_W_vshuff_VVR(v[2], v[0], -2), b = Q6_W_vshuff_VVR(v[3], v[1], -2);
                HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2), hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
                o[0] = Q6_V_lo_W(lo); o[1] = Q6_V_hi_W(lo); o[2] = Q6_V_lo_W(hi); o[3] = Q6_V_hi_W(hi);
                no = 4;
            }
            for (int j = 0; j < no; j++) {
                const int base_o = (i0 * c->KW) + 64 * j;
                if (base_o >= OWo) break;
                HVX_Vector a0, a1;
                ld64((const uint8_t *)&o[j], 1, &a0, &a1);
                HVX_Vector res = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(a0, bv), Q6_Vsf_vadd_VsfVsf(a1, bv)));
                const int n = OWo - base_o < 64 ? OWo - base_o : 64;
                if (n == 64) *(HVX_UVector *)(yr + base_o) = res;
                else {
                    HVX_Vector tb[1] __attribute__((aligned(128)));
                    tb[0] = res;
                    memcpy(yr + base_o, tb, (size_t)n * 2);
                }
            }
        }
    }
}
/* ip: N, IC, IH, IW, OC, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW, G; cs = Wt [OC*KH*KW][IC] binary16 | bias fp32 [OC] |
 * scratch C [OC*KH*KW][IH*IW + 64] binary16 | output staging [OC][OH][OW] binary16 (DDR, cached writes) */
int mbh_convt16(const mbh_op *op, uint8_t *base);
static int convt_op(const mbh_op *op, uint8_t *base)
{
    if (op->ip[20]) return mbh_convt16(op, base);       /* fp16 HMX variant: GEMM on HMX (dsp/mbhtp_f16x.c) */
    const int IC = op->ip[1], IH = op->ip[2], IW = op->ip[3], OC = op->ip[4], KH = op->ip[7], KW = op->ip[8];
    const int N = OC * KH * KW, M = IH * IW;
    const uint16_t *Wt = (const uint16_t *)(base + op->cs);
    const float *bias = (op->flags & MBH_F_BIAS) ? (const float *)(base + op->cs + (uint32_t)N * IC * 2) : NULL;
    uint16_t *C = (uint16_t *)(base + op->cs + al((uint32_t)N * IC * 2 + (uint32_t)OC * 4, 128));
    uint16_t *Ys = C + (size_t)N * (M + 64);
    int e = gemm1(Wt, IC, (const uint16_t *)(base + op->in0), M, 1, C, M + 64, N, IC, M, 1.0f);
    if (e) return e;
    mbh_inval(C, (uint32_t)N * (M + 64) * 2);
    mbh_inval(bias ? (const void *)bias : (const void *)C, bias ? (uint32_t)OC * 4 : 4);
    ct_ctx c = {C, Ys, bias, OC, IH, IW, KH, KW, M + 64};
    atomic_store(&c.next, 0);
    mbh_parallel(ct_task, &c, mbh_nworkers());
    const uint32_t ybytes = (uint32_t)OC * IH * KH * IW * KW * 2;
    mbh_clean(Ys, ybytes);
    mbh_dma_wait(mbh_dma_1d(base + op->out0, Ys, ybytes));
    return 0;
}

/* ======================= batched 2D transpose of 16-bit elements (strided_copy with an element-strided inner dim)
 * out[b][r][c] = in[b * sb + r + c * sc] for r < R, c < C: per batch and chunk of r, the [C][Rc] input block is staged
 * by UDMA, transposed by 64 x 64 shuffle blocks, and written out as [Rc][C] rows. Byte-identical. */
/* ip: B, R, C, sb, sc (elements) */
static int trans_op(const mbh_op *op, uint8_t *base)
{
    const int Bn = op->ip[0], R = op->ip[1], C = op->ip[2], sb = op->ip[3], sc = op->ip[4];
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    const int Cc = C < 1024 ? C : 1024, Ccp = (Cc + 63) & ~63;         /* column chunk */
    uint8_t *V = g_vtcm;
    HVX_Vector *tbuf = (HVX_Vector *)V;
    uint32_t off = al(128u * 128 * MBH_MAXW, 2048);
    int Rc = (int)((g_vtcm_size - off - 8192) / ((uint32_t)Ccp * 4)) & ~63;
    if (Rc > 8192) Rc = 8192;
    if (Rc < 64) return AEE_ENOMEMORY;
    uint16_t *in = (uint16_t *)(V + off); off = al(off + (uint32_t)Ccp * Rc * 2, 2048);
    uint16_t *ou = (uint16_t *)(V + off);
    for (int b = 0; b < Bn; b++)
        for (int c0 = 0; c0 < C; c0 += Cc) {
            const int cn = C - c0 < Cc ? C - c0 : Cc, cp = (cn + 63) & ~63;
            for (int r0 = 0; r0 < R; r0 += Rc) {
                const int rn = R - r0 < Rc ? R - r0 : Rc, rp = (rn + 63) & ~63;
                mbh_dma_wait(mbh_dma_2d(in, X + (size_t)b * sb + r0 + (size_t)c0 * sc, (uint32_t)rn * 2, (uint32_t)cn, (uint32_t)rp * 2,
                                        (uint32_t)sc * 2));
                tr_ctx t = {tbuf, in, ou, cp, rp, cp, rp};     /* src [cp][rp] -> dst [rp][cp] */
                atomic_store(&t.next, 0);
                mbh_parallel(trans_task, &t, mbh_nworkers());
                mbh_dma_wait(mbh_dma_2d(Y + ((size_t)b * R + r0) * C + c0, ou, (uint32_t)cn * 2, (uint32_t)rn, (uint32_t)C * 2,
                                        (uint32_t)cp * 2));
            }
        }
    return 0;
}

/* ======================= rope_half, binary16, half = 32 or 64 (vq-lang: Qwen2 head dim 128) =======================
 * y[j] = x[j] c - x[h+j] s, y[h+j] = x[h+j] c + x[j] s with the reference's fp32 products and one rounding each:
 * byte-identical. ip: R, H, half; in0 x [R][H][2 half], in1 cos [R][half], in2 sin [R][half] */
/* idle-opt (2026-12-02): rows spread over the HVX workers (rows are independent; per element the same instructions:
 * byte-identical). The single-threaded loop was 12-16 us of executor time per SmolVLA step rope (R 50, H 5..15).
 * Merge note: this covers half = 32; the half = 64 path (vq-lang) stays single-threaded in rope_op. */
typedef struct { const uint16_t *x, *cs, *sn; uint16_t *y; int R, H; atomic_int next; } rope_ctx;
static void rope_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    rope_ctx *t = vc;
    const int H = t->H;
    for (;;) {
        const int r = atomic_fetch_add(&t->next, 1);
        if (r >= t->R) break;
        HVX_Vector c0, c1, s0, s1;
        /* rows of 32 halves are 64-byte aligned only: unaligned loads (only lanes 0..31, c0 / s0, are used) */
        HVX_Vector cu = *(const HVX_UVector *)(t->cs + (size_t)r * 32), su = *(const HVX_UVector *)(t->sn + (size_t)r * 32);
        ld64((const uint8_t *)&cu, 1, &c0, &c1);
        ld64((const uint8_t *)&su, 1, &s0, &s1);
        for (int h = 0; h < H; h++) {
            const size_t o = ((size_t)r * H + h) * 64;
            HVX_Vector a0, a1;
            ld64((const uint8_t *)(t->x + o), 1, &a0, &a1);
            HVX_Vector y0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, c0), Q6_Vsf_vmpy_VsfVsf(a1, s0));
            HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a1, c0), Q6_Vsf_vmpy_VsfVsf(a0, s0));
            st64((uint8_t *)(t->y + o), 1, y0, y1);
        }
    }
}
static int rope_op(const mbh_op *op, uint8_t *base)
{
    const int R = op->ip[0], H = op->ip[1], half = op->ip[2];
    const uint32_t nx = (uint32_t)R * H * half * 2 * 2, nc = (uint32_t)R * half * 2;
    if (nx * 2 + nc * 2 + 1024 > g_vtcm_size) return AEE_ENOMEMORY;
    uint8_t *V = g_vtcm;
    uint16_t *x = (uint16_t *)V, *y = (uint16_t *)(V + al(nx, 128)), *cs = (uint16_t *)(V + 2 * al(nx, 128)),
             *sn = (uint16_t *)(V + 2 * al(nx, 128) + al(nc + 128, 128));
    mbh_dma_1d(x, base + op->in0, nx);
    mbh_dma_1d(cs, base + op->in1, nc);
    mbh_dma_wait(mbh_dma_1d(sn, base + op->in2, nc));
    if (half == 64) {
        for (int r = 0; r < R; r++) {
            HVX_Vector c0, c1, s0, s1;
            ld64((const uint8_t *)(cs + (size_t)r * 64), 1, &c0, &c1);       /* rows of 64 halves: 128-byte aligned */
            ld64((const uint8_t *)(sn + (size_t)r * 64), 1, &s0, &s1);
            for (int h = 0; h < H; h++) {
                const size_t o = ((size_t)r * H + h) * 128;
                HVX_Vector a0, a1, b0, b1;                                    /* x[0..63] = a0 a1, x[64..127] = b0 b1 */
                ld64((const uint8_t *)(x + o), 1, &a0, &a1);
                ld64((const uint8_t *)(x + o + 64), 1, &b0, &b1);
                HVX_Vector y0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, c0), Q6_Vsf_vmpy_VsfVsf(b0, s0));
                HVX_Vector y1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a1, c1), Q6_Vsf_vmpy_VsfVsf(b1, s1));
                HVX_Vector z0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(b0, c0), Q6_Vsf_vmpy_VsfVsf(a0, s0));
                HVX_Vector z1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(b1, c1), Q6_Vsf_vmpy_VsfVsf(a1, s1));
                st64((uint8_t *)(y + o), 1, y0, y1);
                st64((uint8_t *)(y + o + 64), 1, z0, z1);
            }
        }
        mbh_dma_wait(mbh_dma_1d(base + op->out0, y, nx));
        return 0;
    }
    rope_ctx t = {x, cs, sn, y, R, H};
    atomic_store(&t.next, 0);
    mbh_parallel(rope_task, &t, mbh_nworkers());
    mbh_dma_wait(mbh_dma_1d(base + op->out0, y, nx));
    return 0;
}

/* ======================= conv2d, binary16, kernel == stride, no padding, groups 1 (patch embedding) ===============
 * im2col by a host-built UDMA list (rows (oh, ow), columns (ic, kh, kw)) into the scratch, then C'[oc][pix] =
 * sum_k W[oc][k] A[pix][k] (fp32 sums in k order, exact binary16 products) + bias[oc], one rounding: the reference's
 * arithmetic, byte-identical. cs: W [OC][K] binary16 | bias fp32 [OC] | im2col scratch [M][K] | UDMA list.
 * ip: OC, K, M, w_off, b_off, a_off, l_off (bytes within cs), has_bias */
static int conv_op(const mbh_op *op, uint8_t *base)
{
    const int OC = op->ip[0], K = op->ip[1], M = op->ip[2];
    uint8_t *cs = base + op->cs;
    mbh_op l;
    memset(&l, 0, sizeof l);
    l.cs = op->cs + (uint32_t)op->ip[6];
    int e = dma_list(&l, base);
    if (e) return e;
    const float *bias = op->ip[7] ? (const float *)(cs + op->ip[4]) : NULL;
    if (bias) mbh_inval(bias, (uint32_t)OC * 4);
    g_gemm_rbias = bias;
    e = gemm1((const uint16_t *)(cs + op->ip[3]), K, (const uint16_t *)(cs + op->ip[5]), 1, K, (uint16_t *)(base + op->out0), M, OC, K, M, 1.0f);
    g_gemm_rbias = NULL;
    return e;
}
