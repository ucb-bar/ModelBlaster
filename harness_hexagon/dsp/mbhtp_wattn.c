/* vq-lang-gd: MBH_WATTN (19), Swin window attention on HVX: per window w (S = 49 tokens) and head h (D = 32)
 *   y[w, i, h] = softmax_j(q_i . k_j + bias[cls[w], h, i, j]) v_j      (q pre-scaled in the plan)
 * in0 qkv [nW S][3 H D] fp16 (q | k | v per token); cs: the biases transposed and padded at prepare, [ncls][H][S][64]
 * binary16 (row j = bias[., ., :, j] over the queries); w: cls [nW] int32; out0 y [nW S][H D] fp16.
 *
 * Blocks of windows come in by one 1D UDMA (contiguous rows), outputs go out by one 1D UDMA. A worker takes a
 * (window, head): Q^T (32 x 64 lanes = queries) by a 64 x 64 shuffle transpose of the staged q rows; scores
 * transposed, S^T[j] = sum_d k[j][d] Q^T[d] (k scalars read through the cache from DDR, fp32 accumulation) + bias row j;
 * softmax over j lane-wise (max, vexp_fast, sum: no horizontal reductions); E^T rounded to binary16; out^T[d] =
 * sum_j E^T[j] v[j][d] (v scalars through the cache) times 1/sum; a second transpose back to rows. Bounded error vs
 * kern_ref's K_WATTN (fp32 throughout): binary16 E, vexp_fast. */
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

#define WA_SCR (64 + 64 + 98 + 49 + 64)        /* vectors per worker: QT, TMP, ST (pairs), ET, OT */

static inline void wa_trans64(HVX_Vector *v, HVX_Vector *tmp)     /* 64 x 64 binary16 block, in place (as vtrans64) */
{
    for (int round = 0; round < 6; round++) {
        HVX_Vector *s = (round & 1) ? tmp : v, *d = (round & 1) ? v : tmp;
        for (int i = 0; i < 32; i++) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(s[i + 32], s[i], -2);
            d[2 * i] = Q6_V_lo_W(p);
            d[2 * i + 1] = Q6_V_hi_W(p);
        }
    }
}

typedef struct {
    const uint8_t *xv;              /* VTCM block of qkv rows */
    const uint16_t *xd;             /* DDR qkv (scalar k / v reads through the cache) */
    uint8_t *yv;                    /* VTCM block of output rows */
    const uint8_t *bt;              /* VTCM biases [ncls][H][S][64] binary16 */
    const int32_t *cls;             /* DDR [nW] */
    HVX_Vector *scr;                /* VTCM per worker scratch */
    int w0, nwb, H, C;
    atomic_int next;
} wa_ctx;

static void wa_task(void *vc, int wk, int nw)
{
    (void)nw;
    wa_ctx *c = vc;
    const int H = c->H, C = c->C, rowb = 3 * C * 2, orow = C * 2;
    HVX_Vector *QT = c->scr + (size_t)wk * WA_SCR, *TMP = QT + 64, *ST = TMP + 64, *ET = ST + 98, *OT = ET + 49;
    const HVX_Vector zero = Q6_V_vzero(), ninf = Q6_V_vsplat_R(0xff800000);
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64), qhi = Q6_Q_not_Q(qlo);
    for (;;) {
        const int t = atomic_fetch_add(&c->next, 1);
        if (t >= c->nwb * H) break;
        const int wl = t / H, h = t - wl * H, wg = c->w0 + wl, cl = c->cls[wg];
        if (h == 0 && wl + 1 < c->nwb)                           /* the next window's k / v rows into L2 (async) */
            Q6_l2fetch_AR((void *)(c->xd + (size_t)(wg + 1) * 49 * 3 * C), (128u << 16) | (128u << 8) | (uint32_t)((49 * rowb + 127) / 128 > 255 ? 255 : (49 * rowb + 127) / 128));
        const uint8_t *xb = c->xv + (size_t)wl * 49 * rowb;
        for (int i = 0; i < 49; i++) QT[i] = *(const HVX_UVector *)(xb + (size_t)i * rowb + h * 64);
        for (int i = 49; i < 64; i++) QT[i] = zero;
        wa_trans64(QT, TMP);                                         /* QT[d], d < 32: lanes = queries */
        const uint16_t *kd = c->xd + (size_t)wg * 49 * 3 * C + C + h * 32, *vd = kd + C;
        const uint8_t *bt = c->bt + ((size_t)cl * H + h) * 49 * 128;
        for (int j = 0; j < 49; j++) {                               /* k / v rows of this head into L1 (async) */
            Q6_dcfetch_A((void *)(kd + (size_t)j * 3 * C)); Q6_dcfetch_A((void *)(kd + (size_t)j * 3 * C + 16));
            Q6_dcfetch_A((void *)(vd + (size_t)j * 3 * C)); Q6_dcfetch_A((void *)(vd + (size_t)j * 3 * C + 16));
        }
        HVX_Vector mlo = ninf, mhi = ninf;
        for (int j = 0; j < 49; j++) {
            const uint16_t *kr = kd + (size_t)j * 3 * C;
            HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero), acc2 = acc;
#pragma clang loop unroll(full)
            for (int d = 0; d < 32; d += 4) {                        /* four k values per 64-bit load */
                const uint64_t kk = *(const uint64_t *)(kr + d);
                const uint32_t h0 = (uint32_t)kk & 0xffff, h1 = (uint32_t)(kk >> 16) & 0xffff, h2 = (uint32_t)(kk >> 32) & 0xffff, h3 = (uint32_t)(kk >> 48);
                acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, Q6_V_vsplat_R((int32_t)(h0 | h0 << 16)), QT[d]);
                acc2 = Q6_Wsf_vmpyacc_WsfVhfVhf(acc2, Q6_V_vsplat_R((int32_t)(h1 | h1 << 16)), QT[d + 1]);
                acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, Q6_V_vsplat_R((int32_t)(h2 | h2 << 16)), QT[d + 2]);
                acc2 = Q6_Wsf_vmpyacc_WsfVhfVhf(acc2, Q6_V_vsplat_R((int32_t)(h3 | h3 << 16)), QT[d + 3]);
            }
            acc = Q6_W_vcombine_VV(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(acc), Q6_V_hi_W(acc2)), Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acc), Q6_V_lo_W(acc2)));
            const HVX_VectorPair b = Q6_Wsf_vcvt_Vhf(vld(bt + (size_t)j * 128));
            const HVX_Vector lo = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(acc), Q6_V_lo_W(b)), hi = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(acc), Q6_V_hi_W(b));
            ST[2 * j] = lo; ST[2 * j + 1] = hi;
            mlo = Q6_Vsf_vmax_VsfVsf(mlo, lo); mhi = Q6_Vsf_vmax_VsfVsf(mhi, hi);
        }
        HVX_Vector slo = zero, shi = zero;
        for (int j = 0; j < 49; j++) {
            const HVX_Vector elo = vexp_fast(Q6_Vsf_vsub_VsfVsf(ST[2 * j], mlo)), ehi = vexp_fast(Q6_Vsf_vsub_VsfVsf(ST[2 * j + 1], mhi));
            slo = Q6_Vsf_vadd_VsfVsf(slo, elo); shi = Q6_Vsf_vadd_VsfVsf(shi, ehi);
            ET[j] = Q6_Vhf_vcvt_VsfVsf(elo, ehi);                    /* lanes = queries in order */
        }
        const HVX_Vector ilo = vrecip(slo), ihi = vrecip(shi);
        for (int db = 0; db < 32; db += 4) {                         /* four d at a time, accumulators in registers */
            HVX_VectorPair c0 = Q6_W_vcombine_VV(zero, zero), c1 = c0, c2 = c0, c3 = c0;
#pragma clang loop unroll_count(2)
            for (int j = 0; j < 49; j++) {
                const HVX_Vector e = ET[j];
                const uint16_t *vr = vd + (size_t)j * 3 * C + db;
                const uint64_t vv = *(const uint64_t *)vr;        /* four v values per 64-bit load */
                const uint32_t h0 = (uint32_t)vv & 0xffff, h1 = (uint32_t)(vv >> 16) & 0xffff, h2 = (uint32_t)(vv >> 32) & 0xffff, h3 = (uint32_t)(vv >> 48);
                c0 = Q6_Wsf_vmpyacc_WsfVhfVhf(c0, e, Q6_V_vsplat_R((int32_t)(h0 | h0 << 16)));
                c1 = Q6_Wsf_vmpyacc_WsfVhfVhf(c1, e, Q6_V_vsplat_R((int32_t)(h1 | h1 << 16)));
                c2 = Q6_Wsf_vmpyacc_WsfVhfVhf(c2, e, Q6_V_vsplat_R((int32_t)(h2 | h2 << 16)));
                c3 = Q6_Wsf_vmpyacc_WsfVhfVhf(c3, e, Q6_V_vsplat_R((int32_t)(h3 | h3 << 16)));
            }
            OT[db] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(c0), ilo), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(c0), ihi));
            OT[db + 1] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(c1), ilo), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(c1), ihi));
            OT[db + 2] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(c2), ilo), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(c2), ihi));
            OT[db + 3] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(c3), ilo), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(c3), ihi));
        }
        for (int d = 32; d < 64; d++) OT[d] = zero;
        wa_trans64(OT, TMP);                                         /* OT[i]: lanes 0 .. 31 = y[i][0 .. 31] */
        uint8_t *yb = c->yv + (size_t)wl * 49 * orow + h * 64;
        for (int i = 0; i < 49; i++) {
            uint8_t *d = yb + (size_t)i * orow;
            if (((uintptr_t)d & 127) == 0) Q6_vmem_QRIV(qlo, (HVX_Vector *)d, OT[i]);
            else Q6_vmem_QRIV(qhi, (HVX_Vector *)(d - 64), Q6_V_vror_VR(OT[i], 64));
        }
    }
}

int mbh_wattn(const mbh_op *op, uint8_t *base)
{
    const int nW = op->ip[0], H = op->ip[1], D = op->ip[2], S = op->ip[3], ncls = op->ip[4];
    if (D != 32 || S != 49) return AEE_EUNSUPPORTED;
    const int C = H * D, rowb = 3 * C * 2, orow = C * 2, nw = mbh_nworkers();
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t btb = (uint32_t)ncls * H * 49 * 128;
    uint8_t *bt = V; off += al(btb, 2048);
    HVX_Vector *scr = (HVX_Vector *)(V + off); off += (uint32_t)MBH_MAXW * WA_SCR * 128;
    const uint32_t left = g_vtcm_size - off - 4096;
    int WB = (int)(left / (2u * 49u * (rowb + orow) + 256));
    if (WB > nW) WB = nW;
    if (WB < 1) return AEE_ENOMEMORY;
    uint8_t *xv[2], *yv[2];
    for (int j = 0; j < 2; j++) {
        xv[j] = V + off; off += al((uint32_t)WB * 49 * rowb + 128, 128);
        yv[j] = V + off; off += al((uint32_t)WB * 49 * orow, 128);
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint8_t *x = base + op->in0;
    uint8_t *y = base + op->out0;
    const int32_t *cls = (const int32_t *)(base + op->w);
    mbh_inval(cls, (uint32_t)nW * 4);
    int slot = mbh_dma_1d(bt, base + op->cs, btb);
    const int nb = (nW + WB - 1) / WB;
    slot = mbh_dma_1d(xv[0], x, (uint32_t)(nW < WB ? nW : WB) * 49 * rowb);
    for (int b = 0; b < nb; b++) {
        const int w0 = b * WB, nwb = nW - w0 < WB ? nW - w0 : WB, jb = b & 1;
        mbh_dma_wait(slot);                                          /* block b in (and block b - 2's output out) */
        if (b + 1 < nb) {
            const int w1 = w0 + WB, n1 = nW - w1 < WB ? nW - w1 : WB;
            slot = mbh_dma_1d(xv[jb ^ 1], x + (size_t)w1 * 49 * rowb, (uint32_t)n1 * 49 * rowb);
        }
        mbh_inval(x + (size_t)w0 * 49 * rowb, (uint32_t)nwb * 49 * rowb);
        wa_ctx c = {xv[jb], (const uint16_t *)x, yv[jb], bt, cls, scr, w0, nwb, H, C};
        atomic_store(&c.next, 0);
        mbh_parallel(wa_task, &c, nw);
        slot = mbh_dma_1d(y + (size_t)w0 * 49 * orow, yv[jb], (uint32_t)nwb * 49 * orow);
    }
    mbh_dma_drain();
    return 0;
}
