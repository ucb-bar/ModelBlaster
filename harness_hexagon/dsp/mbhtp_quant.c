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
} q_ctx;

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

/* batches of 32 rows: the 32 per-row max vectors are transposed (five perfect-shuffle rounds on 32 x 32 words) and
 * max-reduced to one vector whose lane r is row r's amax (one HVX -> scalar transfer per batch instead of per row) */
static void q_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    q_ctx *c = vc;
    HVX_Vector mv[32], tv[32];
    int32_t amx[32] __attribute__((aligned(128)));
    float inv[32];
    for (;;) {
        const int r0 = atomic_fetch_add(&c->next, 32);
        if (r0 >= c->rows) break;
        const int nr = c->rows - r0 < 32 ? c->rows - r0 : 32;
        for (int i = 0; i < 32; i++) mv[i] = i < nr ? row_absmax(c, c->x + (size_t)(r0 + i) * c->xs) : Q6_V_vzero();
        for (int round = 0; round < 5; round++) {
            for (int i = 0; i < 16; i++) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(mv[i + 16], mv[i], -4);
                tv[2 * i] = Q6_V_lo_W(p);
                tv[2 * i + 1] = Q6_V_hi_W(p);
            }
            for (int i = 0; i < 32; i++) mv[i] = tv[i];
        }
        HVX_Vector m = mv[0];
        for (int i = 1; i < 32; i++) m = Q6_Vw_vmax_VwVw(m, mv[i]);
        *(HVX_Vector *)amx = m;
        int scal = 0;
        for (int i = 0; i < nr; i++) {
            const uint32_t ab = (uint32_t)amx[i];
            if (ab >= 0x7f800000u) { inv[i] = 0.0f; scal |= 1; continue; }
            float amax;
            memcpy(&amax, &ab, 4);
            const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
            inv[i] = 1.0f / sc;
            c->rs[r0 + i] = sc;
        }
        for (int i = 0; i < nr; i++) {
            const int r = r0 + i;
            const uint8_t *xr = c->x + (size_t)r * c->xs;
            if (scal && (uint32_t)amx[i] >= 0x7f800000u) { row_scalar(c, r); continue; }
            const HVX_Vector iv = Q6_V_vsplat_R(*(const int32_t *)&inv[i]);
            int8_t *qr = c->q + (size_t)r * c->qs;
            for (int k = 0; k < c->Kv; k += 128) {
                HVX_Vector t[4];
                for (int h = 0; h < 2; h++) {
                    HVX_Vector a, b;
                    if (k + 64 * h < c->Kv) {
                        load64(c, xr, k + 64 * h, &a, &b);
                        a = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a, vld(c->ci + k + 64 * h)), iv);
                        b = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(b, vld(c->ci + k + 64 * h + 32)), iv);
                    } else {
                        a = b = Q6_V_vzero();
                    }
                    t[2 * h] = round_q(a);
                    t[2 * h + 1] = round_q(b);
                }
                /* pack 4 x 32 int32 -> 128 int8 in column order (probe 8) */
                HVX_Vector h0 = Q6_Vh_vpack_VwVw_sat(t[1], t[0]), h1 = Q6_Vh_vpack_VwVw_sat(t[3], t[2]);
                vst(qr + k, Q6_Vb_vpack_VhVh_sat(h1, h0));
            }
        }
    }
}

/* quantize rows already staged in VTCM (fused into the int8 linear: no DDR round trip of the int8 rows) */
void mbh_quant_rows(const uint8_t *x, int xs, const float *ci, int8_t *q, int qs, float *rs, int K, int rows, int in16)
{
    q_ctx c = {x, ci, q, rs, K, (K + 63) & ~63, xs, qs, rows, in16};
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
    int RB = (int)((g_vtcm_size - off - 4096) / rowb);
    if (RB > M) RB = M;
    if (RB < 1) return AEE_ENOMEMORY;
    uint8_t *xb = V + off; off = al(off + (uint32_t)RB * xs, 128);
    int8_t *qb = (int8_t *)(V + off); off = al(off + (uint32_t)RB * qs, 128);
    float *rsb = (float *)(V + off); off = al(off + (uint32_t)RB * 4, 128);
    memset(ci, 0, (size_t)Kv * 4 + 512);
    mbh_dma_wait(mbh_dma_1d(ci, base + op->in1, (uint32_t)K * 4));
    const uint8_t *x = base + op->in0;
    int8_t *q = (int8_t *)(base + op->out0);
    float *rs = (float *)(base + op->out1);
    for (int r0 = 0; r0 < M; r0 += RB) {
        const int rows = M - r0 < RB ? M - r0 : RB;
        mbh_dma_wait(mbh_dma_2d(xb, x + (size_t)r0 * K * esz, (uint32_t)(K * esz), (uint32_t)rows, (uint32_t)xs,
                                (uint32_t)(K * esz)));
        q_ctx c = {xb, ci, qb, rsb, K, Kv, xs, qs, rows, in16};
        atomic_store(&c.next, 0);
        mbh_parallel(q_task, &c, mbh_nworkers());
        mbh_dma_2d(q + (size_t)r0 * K, qb, (uint32_t)K, (uint32_t)rows, (uint32_t)K, (uint32_t)qs);
        mbh_dma_wait(mbh_dma_1d(rs + r0, rsb, (uint32_t)rows * 4));
    }
    return 0;
}

