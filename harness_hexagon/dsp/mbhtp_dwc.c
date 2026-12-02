/* vq-ports: MBH_DWC (17), grouped conv2d with one input channel per group (depthwise, channel multiplier m = OC / IC),
 * NCHW binary16, KH, KW <= 7, stride 1 / 2, any padding, optional bias, on HVX.
 *
 * Numerics: y = RN16(sum_{kh, kw} x w (+ b)) with fp32 sums in the reference's (kh, kw) order (Q6_Wsf_vmpyacc_WsfVhfVhf:
 * exact binary16 product, one IEEE rounding per add) and the bias added last: byte-identical to kern_ref's
 * K_CONV2D_GROUPED. Taps over the zero border add +-0, which leaves every nonzero sum unchanged and keeps an all-zero
 * sum at +0 (the reference skips them).
 *
 * Data movement: blocks of input channels are staged by UDMA into zero-bordered planes in VTCM ([nc][IH + 2 PH][RW],
 * the border zeroed once per call); work items are output rows (oc, oh) of 64-column vectors (stride 2: the even
 * columns of two unaligned loads by vdeal); outputs go to a dense [ncb m][OH][OW] staging (tail lanes masked) and out by
 * one 1D UDMA; inputs come in by one 1D UDMA per block and are copied into the bordered planes by HVX (narrow UDMA rows
 * cost ~0.14 us each: 2D descriptors over thousands of 40-160 byte rows dominated the first version).
 *
 * ip: 0 IC, 1 IH, 2 IW, 3 OC, 4 OH, 5 OW, 6 KH, 7 KW, 8 SH, 9 SW, 10 PH, 11 PW, 12 bias (0 / 1), 13 bias byte offset in cs,
 *     15 dilation (> 1: stride 1 only, generic loops; Lite-Mono's dilated depthwise convs),
 *     14 = 1: max pool instead (OC = IC, no weights: border -inf, binary16 max over the window; exact up to the sign of
 *     equal zeros)
 * cs: weights binary16 [OC][KH KW] | bias fp32 [OC] */
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

/* store bytes [0, len) of v at p (any alignment, 1 <= len <= 128): two predicated aligned stores (as mbhtp_f16.c) */
static inline __attribute__((always_inline)) void dw_stb(uint8_t *p, HVX_Vector v, int len)
{
    const int off = (int)((uintptr_t)p & 127);
    uint8_t *b = p - off;
    const HVX_Vector r = Q6_V_vror_VR(v, 128 - off);
    const int e = off + len;
    const HVX_VectorPred q1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(e < 128 ? e : 128), Q6_Q_vsetq_R(off));
    Q6_vmem_QRIV(q1, (HVX_Vector *)b, r);
    if (e > 128) Q6_vmem_QRIV(Q6_Q_vsetq_R(e - 128), (HVX_Vector *)(b + 128), r);
}
/* 64 binary16 lanes at row position o0 of a dense row of OW (the tail lanes past OW are not written) */
static inline __attribute__((always_inline)) void dw_st(uint16_t *yr, int o0, int OW, HVX_Vector v)
{
    if (o0 + 64 <= OW) *(HVX_UVector *)(yr + o0) = v;
    else dw_stb((uint8_t *)(yr + o0), v, (OW - o0) * 2);
}

typedef struct {
    const uint16_t *xs;                    /* VTCM [nc][PR][RW] */
    uint16_t *ys;                          /* VTCM [nc m][OH][OW] (dense: one 1D UDMA out) */
    const uint16_t *w;                     /* VTCM [OC][KK] (this block's first output channel at index 0) */
    const float *b;                        /* VTCM [OC] or NULL */
    int m, OH, OWp, KH, KW, S, PR, RW, nrow, pool, OW, DL;      /* DL: dilation (stride 1 only; generic loops) */
    atomic_int next;
} dwc_ctx;

static void pool_row(const dwc_ctx *c, int r)                 /* vq-ports max pool (ip[14]) over the -inf border */
{
    const int oc = r / c->OH, oh = r % c->OH, S = c->S;
    const uint16_t *pl = c->xs + (size_t)oc * c->PR * c->RW;
    uint16_t *yr = c->ys + ((size_t)oc * c->OH + oh) * c->OW;
    for (int o0 = 0; o0 < c->OWp; o0 += 64) {
        HVX_Vector m = Q6_Vh_vsplat_R(0xfc00);
        for (int kh = 0; kh < c->KH; kh++) {
            const uint16_t *row = pl + (size_t)(oh * S + kh) * c->RW + (size_t)o0 * S;
            for (int kw = 0; kw < c->KW; kw++) {
                HVX_Vector x;
                if (S == 1) x = *(const HVX_UVector *)(row + kw);
                else x = Q6_V_lo_W(Q6_W_vdeal_VVR(*(const HVX_UVector *)(row + kw + 64), *(const HVX_UVector *)(row + kw), -2));
                m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhfVhf(x, m), x, m);
            }
        }
        dw_st(yr, o0, c->OW, m);
    }
}

/* one output channel: the weight splats once, then every output row (the per-row version re-read 10 scalars per row) */
static inline __attribute__((always_inline)) void dwc_chan(const dwc_ctx *c, int ocl, const int KH, const int KW, const int S)
{
    const int icl = ocl / c->m;
    const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW;
    const uint16_t *wr = c->w + (size_t)ocl * KH * KW;
    HVX_Vector wv[49];
#pragma clang loop unroll(full)
    for (int t = 0; t < KH * KW; t++) { const uint32_t h = wr[t]; wv[t] = Q6_V_vsplat_R((int32_t)(h | h << 16)); }
    const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
    for (int oh = 0; oh < c->OH; oh++) {
    uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OW;
    for (int o0 = 0; o0 < c->OWp; o0 += 64) {
        HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero);
#pragma clang loop unroll(full)
        for (int kh = 0; kh < KH; kh++) {
            const uint16_t *row = pl + (size_t)(oh * S + kh) * c->RW + (size_t)o0 * S;
#pragma clang loop unroll(full)
            for (int kw = 0; kw < KW; kw++) {
                HVX_Vector x;
                if (S == 1) x = *(const HVX_UVector *)(row + kw);
                else x = Q6_V_lo_W(Q6_W_vdeal_VVR(*(const HVX_UVector *)(row + kw + 64), *(const HVX_UVector *)(row + kw), -2));
                acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, x, wv[kh * KW + kw]);
            }
        }
        HVX_Vector lo = Q6_V_lo_W(acc), hi = Q6_V_hi_W(acc);
        if (c->b) { lo = Q6_Vsf_vadd_VsfVsf(lo, bv); hi = Q6_Vsf_vadd_VsfVsf(hi, bv); }
        dw_st(yr, o0, c->OW, Q6_Vhf_vcvt_VsfVsf(lo, hi));  /* lo = even, hi = odd columns -> column order */
    }
    }
}

static void dwc_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dwc_ctx *c = vc;
    const int nch = c->nrow / c->OH;
    for (;;) {                                                /* one output channel per claim */
        const int ch = atomic_fetch_add(&c->next, 1);
        if (ch >= nch) break;
        if (!c->pool && c->DL == 1) {
            if (c->KH == 3 && c->KW == 3 && c->S == 1) { dwc_chan(c, ch, 3, 3, 1); continue; }
            if (c->KH == 3 && c->KW == 3) { dwc_chan(c, ch, 3, 3, 2); continue; }
            if (c->KH == 5 && c->KW == 5 && c->S == 1) { dwc_chan(c, ch, 5, 5, 1); continue; }
            if (c->KH == 5 && c->KW == 5) { dwc_chan(c, ch, 5, 5, 2); continue; }
            if (c->KH == 7 && c->KW == 7 && c->S == 1) { dwc_chan(c, ch, 7, 7, 1); continue; }
            if (c->KH == 7 && c->KW == 7) { dwc_chan(c, ch, 7, 7, 2); continue; }
        }
        for (int r = ch * c->OH; r < (ch + 1) * c->OH; r++) {
        if (c->pool) { pool_row(c, r); continue; }
        if (c->S == 1) {                                 /* other sizes: generic loops (same arithmetic) */
            const int ocl = r / c->OH, oh = r % c->OH, icl = ocl / c->m, KH = c->KH, KW = c->KW;
            const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW, *wr = c->w + (size_t)ocl * KH * KW;
            const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
            uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OW;
            for (int o0 = 0; o0 < c->OWp; o0 += 64) {
                HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero);
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++) {
                        const uint32_t h = wr[kh * KW + kw];
                        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, *(const HVX_UVector *)(pl + (size_t)(oh + kh * c->DL) * c->RW + o0 + kw * c->DL),
                                                       Q6_V_vsplat_R((int32_t)(h | h << 16)));
                    }
                HVX_Vector lo = Q6_V_lo_W(acc), hi = Q6_V_hi_W(acc);
                if (c->b) { lo = Q6_Vsf_vadd_VsfVsf(lo, bv); hi = Q6_Vsf_vadd_VsfVsf(hi, bv); }
                dw_st(yr, o0, c->OW, Q6_Vhf_vcvt_VsfVsf(lo, hi));
            }
        } else {
            const int ocl = r / c->OH, oh = r % c->OH, icl = ocl / c->m, KH = c->KH, KW = c->KW;
            const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW, *wr = c->w + (size_t)ocl * KH * KW;
            const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
            uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OW;
            for (int o0 = 0; o0 < c->OWp; o0 += 64) {
                HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero);
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++) {
                        const uint32_t h = wr[kh * KW + kw];
                        const uint16_t *p = pl + (size_t)(oh * 2 + kh) * c->RW + (size_t)o0 * 2 + kw;
                        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, Q6_V_lo_W(Q6_W_vdeal_VVR(*(const HVX_UVector *)(p + 64), *(const HVX_UVector *)p, -2)),
                                                       Q6_V_vsplat_R((int32_t)(h | h << 16)));
                    }
                HVX_Vector lo = Q6_V_lo_W(acc), hi = Q6_V_hi_W(acc);
                if (c->b) { lo = Q6_Vsf_vadd_VsfVsf(lo, bv); hi = Q6_Vsf_vadd_VsfVsf(hi, bv); }
                dw_st(yr, o0, c->OW, Q6_Vhf_vcvt_VsfVsf(lo, hi));
            }
        }
        }
    }
}

/* staged dense input rows [n][IH][IW] -> zero / -inf bordered planes [n][PR][RW] at (PH, PW) (VTCM to VTCM) */
typedef struct { const uint16_t *xin; uint16_t *xs; int nr, IH, IW, PR, RW, PH, PW; atomic_int next; } pad_ctx;
static void pad_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    pad_ctx *c = vc;
    for (;;) {
        const int r0 = atomic_fetch_add(&c->next, 16);
        if (r0 >= c->nr) break;
        for (int r = r0; r < r0 + 16 && r < c->nr; r++) {
            const int ch = r / c->IH, ih = r % c->IH;
            const uint16_t *s = c->xin + (size_t)r * c->IW;
            uint16_t *d = c->xs + ((size_t)ch * c->PR + c->PH + ih) * c->RW + c->PW;
            for (int k = 0; k < c->IW; k += 64) dw_st(d, k, c->IW, *(const HVX_UVector *)(s + k));
        }
    }
}

/* ip[14] = 2: upsample_nearest NCHW binary16 by f = 2 / 4 (ip: 0 C, 1 IH, 2 IW, 4 OH, 5 OW): per input row, each element
 * repeated f times by self-shuffles, the row written f times. Pure data movement: byte-identical. */
typedef struct { const uint16_t *xin; uint16_t *ys; int nr, IW, OW, f; atomic_int next; } ups_ctx;
static void ups_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ups_ctx *c = vc;
    for (;;) {
        const int r0 = atomic_fetch_add(&c->next, 8);
        if (r0 >= c->nr) break;
        for (int r = r0; r < r0 + 8 && r < c->nr; r++) {
            const uint16_t *s = c->xin + (size_t)r * c->IW;
            uint16_t *d = c->ys + (size_t)r * c->f * c->OW;
            for (int o0 = 0; o0 < c->OW; o0 += 64) {
                HVX_Vector v = *(const HVX_UVector *)(s + o0 / c->f);
                v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -2));
                if (c->f == 4) v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -2));
                for (int j = 0; j < c->f; j++) dw_st(d + (size_t)j * c->OW, o0, c->OW, v);
            }
        }
    }
}
static int ups_op(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[0], IH = op->ip[1], IW = op->ip[2], OH = op->ip[4], OW = op->ip[5], f = OH / IH;
    const uint32_t inb = (uint32_t)IH * IW * 2, outb = (uint32_t)OH * OW * 2;
    const uint32_t avail = g_vtcm_size - 8192;
    if (inb + outb + 4608 > avail) return AEE_ENOMEMORY;
    int nc = (int)((avail - 4608) / (inb + outb));
    if (nc > C) nc = C;
    uint16_t *xin = (uint16_t *)g_vtcm, *ys = (uint16_t *)(g_vtcm + al((uint32_t)nc * inb + 256, 2048));
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    for (int c0 = 0; c0 < C; c0 += nc) {
        const int n = C - c0 < nc ? C - c0 : nc;
        mbh_dma_wait(mbh_dma_1d(xin, X + (size_t)c0 * IH * IW, (uint32_t)n * inb));
        ups_ctx u = {xin, ys, n * IH, IW, OW, f};
        atomic_store(&u.next, 0);
        mbh_parallel(ups_task, &u, mbh_nworkers());
        mbh_dma_wait(mbh_dma_1d(Y + (size_t)c0 * OH * OW, ys, (uint32_t)n * outb));
    }
    return 0;
}

int mbh_dwc(const mbh_op *op, uint8_t *base)
{
    if (op->ip[14] == 2) return ups_op(op, base);
    const int IC = op->ip[0], IH = op->ip[1], IW = op->ip[2], OC = op->ip[3], OH = op->ip[4], OW = op->ip[5], KH = op->ip[6],
              KW = op->ip[7], S = op->ip[8], PH = op->ip[10], PW = op->ip[11], hasb = op->ip[12], pool = op->ip[14],
              DL = op->ip[15] > 1 ? op->ip[15] : 1;
    const int m = OC / IC, KK = KH * KW, OWp = (OW + 63) & ~63, PR = IH + 2 * PH;
    int RW = IW + 2 * PW;
    if (RW < S * OWp + (KW - 1) * DL + 65) RW = S * OWp + (KW - 1) * DL + 65;
    RW = (RW + 63) & ~63;
    const uint32_t plane = (uint32_t)PR * RW * 2, oplane = (uint32_t)m * OH * OW * 2 + 256, inpl = (uint32_t)IH * IW * 2;
    const uint32_t wb = pool ? 0 : al((uint32_t)OC * KK * 2, 128), bb = al((uint32_t)OC * 4, 128);
    const uint32_t avail = g_vtcm_size - 4096 - wb - bb;
    if (plane + oplane + inpl + 6144 > avail) return AEE_ENOMEMORY;
    int nc = (int)((avail - 6144) / (plane + oplane + inpl));
    if (nc > IC) nc = IC;
    uint8_t *V = g_vtcm;
    uint16_t *xs = (uint16_t *)V;
    uint16_t *ys = (uint16_t *)(V + al((uint32_t)nc * plane, 2048));
    uint16_t *xin = (uint16_t *)(V + al((uint32_t)nc * plane, 2048) + al((uint32_t)nc * oplane, 2048));
    /* weights / bias stay in the op's DDR region, read through the cache: scalar loads from VTCM cost ~100 cycles each
     * (the first version staged them in VTCM and spent ~1 us per output row on the 10 splats) */
    const uint16_t *wv = (const uint16_t *)(base + op->cs);
    const float *bv = (const float *)(base + op->cs + op->ip[13]);
    (void)wb;
    const uint8_t *cs = base + op->cs;
    if (!pool) mbh_inval(wv, (uint32_t)OC * KK * 2);
    if (hasb) mbh_inval(bv, (uint32_t)OC * 4);
    (void)cs;
    /* zero the staged planes once: the borders stay zero, the interiors are overwritten per block */
    const HVX_Vector z = pool ? Q6_Vh_vsplat_R(0xfc00) : Q6_V_vzero();     /* pool: -inf border */
    for (uint32_t o = 0; o < (uint32_t)nc * plane; o += 128) vst((uint8_t *)xs + o, z);
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    int last = -1;
    for (int c0 = 0; c0 < IC; c0 += nc) {
        const int n = IC - c0 < nc ? IC - c0 : nc;
        if (last >= 0) mbh_dma_wait(last);                    /* the previous block's output left the staging */
        mbh_dma_1d(xin, X + (size_t)c0 * IH * IW, (uint32_t)n * inpl);   /* one descriptor (narrow rows are slow on UDMA) */
        mbh_dma_drain();
        pad_ctx pc = {xin, xs, n * IH, IH, IW, PR, RW, PH, PW};
        atomic_store(&pc.next, 0);
        mbh_parallel(pad_task, &pc, mbh_nworkers());
        dwc_ctx c = {xs, ys, wv + (size_t)c0 * m * KK, hasb ? bv + (size_t)c0 * m : NULL, m, OH, OWp, KH, KW, S, PR, RW, n * m * OH, pool, OW, DL};
        atomic_store(&c.next, 0);
        mbh_parallel(dwc_task, &c, mbh_nworkers());
        last = mbh_dma_1d(Y + (size_t)c0 * m * OH * OW, ys, (uint32_t)n * m * OH * OW * 2);
    }
    if (last >= 0) mbh_dma_wait(last);
    return 0;
}
