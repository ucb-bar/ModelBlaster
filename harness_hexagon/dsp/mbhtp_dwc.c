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
 * columns of two unaligned loads by vdeal); outputs go to a [ncb m][OH][OWp] staging and out by one 2D UDMA.
 *
 * ip: 0 IC, 1 IH, 2 IW, 3 OC, 4 OH, 5 OW, 6 KH, 7 KW, 8 SH, 9 SW, 10 PH, 11 PW, 12 bias (0 / 1), 13 bias byte offset in cs
 * cs: weights binary16 [OC][KH KW] | bias fp32 [OC] */
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

typedef struct {
    const uint16_t *xs;                    /* VTCM [nc][PR][RW] */
    uint16_t *ys;                          /* VTCM [nc m][OH][OWp] */
    const uint16_t *w;                     /* VTCM [OC][KK] (this block's first output channel at index 0) */
    const float *b;                        /* VTCM [OC] or NULL */
    int m, OH, OWp, KH, KW, S, PR, RW, nrow;
    atomic_int next;
} dwc_ctx;

static inline __attribute__((always_inline)) void dwc_row(const dwc_ctx *c, int r, const int KH, const int KW, const int S)
{
    const int ocl = r / c->OH, oh = r % c->OH, icl = ocl / c->m;
    const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW;
    const uint16_t *wr = c->w + (size_t)ocl * KH * KW;
    HVX_Vector wv[49];
#pragma clang loop unroll(full)
    for (int t = 0; t < KH * KW; t++) { const uint32_t h = wr[t]; wv[t] = Q6_V_vsplat_R((int32_t)(h | h << 16)); }
    const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
    uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OWp;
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
        vst(yr + o0, Q6_Vhf_vcvt_VsfVsf(lo, hi));          /* lo = even, hi = odd columns -> column order */
    }
}

static void dwc_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    dwc_ctx *c = vc;
    for (;;) {
        const int r = atomic_fetch_add(&c->next, 1);
        if (r >= c->nrow) break;
        if (c->KH == 3 && c->KW == 3 && c->S == 1) dwc_row(c, r, 3, 3, 1);
        else if (c->KH == 3 && c->KW == 3) dwc_row(c, r, 3, 3, 2);
        else if (c->KH == 5 && c->KW == 5 && c->S == 1) dwc_row(c, r, 5, 5, 1);
        else if (c->KH == 5 && c->KW == 5) dwc_row(c, r, 5, 5, 2);
        else if (c->KH == 7 && c->KW == 7 && c->S == 1) dwc_row(c, r, 7, 7, 1);
        else if (c->KH == 7 && c->KW == 7) dwc_row(c, r, 7, 7, 2);
        else if (c->S == 1) {                                 /* other sizes: generic loops (same arithmetic) */
            const int ocl = r / c->OH, oh = r % c->OH, icl = ocl / c->m, KH = c->KH, KW = c->KW;
            const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW, *wr = c->w + (size_t)ocl * KH * KW;
            const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
            uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OWp;
            for (int o0 = 0; o0 < c->OWp; o0 += 64) {
                HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero);
                for (int kh = 0; kh < KH; kh++)
                    for (int kw = 0; kw < KW; kw++) {
                        const uint32_t h = wr[kh * KW + kw];
                        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, *(const HVX_UVector *)(pl + (size_t)(oh + kh) * c->RW + o0 + kw),
                                                       Q6_V_vsplat_R((int32_t)(h | h << 16)));
                    }
                HVX_Vector lo = Q6_V_lo_W(acc), hi = Q6_V_hi_W(acc);
                if (c->b) { lo = Q6_Vsf_vadd_VsfVsf(lo, bv); hi = Q6_Vsf_vadd_VsfVsf(hi, bv); }
                vst(yr + o0, Q6_Vhf_vcvt_VsfVsf(lo, hi));
            }
        } else {
            const int ocl = r / c->OH, oh = r % c->OH, icl = ocl / c->m, KH = c->KH, KW = c->KW;
            const uint16_t *pl = c->xs + (size_t)icl * c->PR * c->RW, *wr = c->w + (size_t)ocl * KH * KW;
            const HVX_Vector bv = fsplat(c->b ? c->b[ocl] : 0.0f), zero = Q6_V_vzero();
            uint16_t *yr = c->ys + ((size_t)ocl * c->OH + oh) * c->OWp;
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
                vst(yr + o0, Q6_Vhf_vcvt_VsfVsf(lo, hi));
            }
        }
    }
}

int mbh_dwc(const mbh_op *op, uint8_t *base)
{
    const int IC = op->ip[0], IH = op->ip[1], IW = op->ip[2], OC = op->ip[3], OH = op->ip[4], OW = op->ip[5], KH = op->ip[6],
              KW = op->ip[7], S = op->ip[8], PH = op->ip[10], PW = op->ip[11], hasb = op->ip[12];
    const int m = OC / IC, KK = KH * KW, OWp = (OW + 63) & ~63, PR = IH + 2 * PH;
    int RW = IW + 2 * PW;
    if (RW < S * OWp + KW + 64) RW = S * OWp + KW + 64;
    RW = (RW + 63) & ~63;
    const uint32_t plane = (uint32_t)PR * RW * 2, oplane = (uint32_t)m * OH * OWp * 2;
    const uint32_t wb = al((uint32_t)OC * KK * 2, 128), bb = al((uint32_t)OC * 4, 128);
    const uint32_t avail = g_vtcm_size - 4096 - wb - bb;
    if (plane + oplane > avail) return AEE_ENOMEMORY;
    int nc = (int)(avail / (plane + oplane));
    if (nc > IC) nc = IC;
    while (nc > 1 && (uint32_t)nc * m * OH > 65535u) nc--;    /* one output DMA: 16-bit row count */
    uint8_t *V = g_vtcm;
    uint16_t *xs = (uint16_t *)V;
    uint16_t *ys = (uint16_t *)(V + al((uint32_t)nc * plane, 2048));
    uint16_t *wv = (uint16_t *)(V + al((uint32_t)nc * plane, 2048) + al((uint32_t)nc * oplane, 2048));
    float *bv = (float *)((uint8_t *)wv + wb);
    const uint8_t *cs = base + op->cs;
    mbh_dma_1d(wv, cs, (uint32_t)OC * KK * 2);
    if (hasb) mbh_dma_1d(bv, cs + op->ip[13], (uint32_t)OC * 4);
    /* zero the staged planes once: the borders stay zero, the interiors are overwritten per block */
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t o = 0; o < (uint32_t)nc * plane; o += 128) vst((uint8_t *)xs + o, z);
    const uint16_t *X = (const uint16_t *)(base + op->in0);
    uint16_t *Y = (uint16_t *)(base + op->out0);
    int last = -1;
    for (int c0 = 0; c0 < IC; c0 += nc) {
        const int n = IC - c0 < nc ? IC - c0 : nc;
        if (last >= 0) mbh_dma_wait(last);                    /* the previous block's output left the staging */
        for (int i = 0; i < n; i++)
            mbh_dma_2d(xs + (size_t)i * PR * RW + (size_t)PH * RW + PW, X + (size_t)(c0 + i) * IH * IW, (uint32_t)IW * 2,
                       (uint32_t)IH, (uint32_t)RW * 2, (uint32_t)IW * 2);
        mbh_dma_drain();
        dwc_ctx c = {xs, ys, wv + (size_t)c0 * m * KK, hasb ? bv + (size_t)c0 * m : NULL, m, OH, OWp, KH, KW, S, PR, RW, n * m * OH};
        atomic_store(&c.next, 0);
        mbh_parallel(dwc_task, &c, mbh_nworkers());
        last = mbh_dma_2d(Y + (size_t)c0 * m * OH * OW, ys, (uint32_t)OW * 2, (uint32_t)(n * m * OH), (uint32_t)OW * 2,
                          (uint32_t)OWp * 2);
    }
    if (last >= 0) mbh_dma_wait(last);
    return 0;
}
