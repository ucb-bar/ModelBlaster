/* vq-lang-gd: MBH_MSDA (18), multi-scale deformable attention core of Deformable DETR / Grounding DINO on HVX:
 *   y[q, h, :] = sum_{l, p} a[q, h, l, p] * bilinear(value_l[:, h, :], loc(q, h, l, p))
 * (grid_sample bilinear, zero padding, align_corners 0), D = 32 channels per head, L * P = 16 points per (q, h).
 *
 * in0 value [Nv][H D] fp16, in1 raw sampling offsets [Nq][H][L][P][2] fp16, in2 softmaxed weights [Nq][H][L P] fp16,
 * w (mode 1) reference boxes [Nq][4] fp16 (cx cy w h); out0 [Nq][H D] fp16.
 * mode 0 (encoder): the reference point of query q is the centre of its own cell on its level's grid (valid ratios 1):
 *   px = (xq + 0.5) / W_lq * W_l + ox - 0.5;  mode 1 (decoder): px = cx W_l + ox w W_l / (2 P) - 0.5 (y alike).
 * ip: 0 Nv, 1 Nq, 2 H, 3 D, 4 L, 5 P, 6 mode, 7 + 2l H_l, 8 + 2l W_l.
 *
 * Data movement (UDMA only touches DDR; HVX never reads DDR): passes of NH (4) heads; per pass the value rows come in by
 * 1D UDMA in chunks (double-buffered) and HVX copies the pass's heads into per-head maps in VTCM ([Nv + 2][32]
 * binary16, a zero guard row before and after); per block of QB queries the offset / weight rows (all heads) come in by
 * one 1D UDMA each, the output block too from the second pass on (the other heads' results), and goes out by one 1D UDMA.
 *
 * Compute per (query, head pair) on the workers: phase A (vector, 32 points = 2 heads x 16): pixel coordinates in fp32,
 * floor / fraction, validity, the map row of the (x0, y0) and (x0, y0 + 1) pixels (zero guard row when the row is out
 * of range), the four bilinear weights times the attention weight packed as binary16 pairs (x0 | x0 + 1) per row;
 * written to a small per-worker table. Phase B (per point, two rows): one unaligned 128-byte load = the x0 and x0 + 1
 * pixels of the row (32 channels each), the weight pair splat and dealt to [w(x0) x 32 | w(x0 + 1) x 32], fp32
 * accumulation (Q6_Wsf_vmpyacc_WsfVhfVhf: exact products, one rounding per add); the two halves are summed at the end.
 * Out-of-range corners carry weight 0 (their loads read neighbouring finite values). Bounded error vs kern_ref's K_MSDA
 * (fp32 throughout, weights rounded to binary16 here). */
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

#define MS_NH 4                     /* heads per pass */
#define MS_QB 128                   /* queries per UDMA block */
#define MS_QC 4                     /* queries per worker claim */
#define MS_BR 128                   /* value rows per staging chunk */

typedef struct {
    const uint8_t *maps;            /* VTCM: NH maps of MR rows x 64 bytes */
    const uint8_t *off, *aw;        /* VTCM blocks: [nq][H 64 B], [nq][H 32 B] */
    uint8_t *out;                   /* VTCM block: [nq][H 64 B] */
    const uint16_t *ref;            /* mode 1: DDR [Nq][4] binary16 (read through the cache) */
    int q0, nq, H, h0, nh, mode, L, MR;
    int hl[4], wl[4], st[5];
    HVX_Vector WL, HL, RB0[2], RB1[2];   /* per-lane W_l, H_l; map row base per head pair slot (0: heads hl, hl+1) */
    atomic_int next;
} ms_ctx;

typedef struct { int32_t et[32], eb[32], wt[32], wb[32]; } ms_tab;
static ms_tab *g_mstab;             /* per worker x MS_QC x NH/2 tables (DSP heap, cached) */

static inline HVX_Vector vfloor(HVX_Vector x, HVX_Vector eight, HVX_Vector one)
{
    const HVX_Vector t = Q6_Vsf_vadd_VsfVsf(x, eight);                     /* > 0 after the clamp */
    HVX_Vector b = Q6_Vsf_equals_Vw(Q6_Vw_equals_Vsf(t));                   /* integer (any rounding mode) */
    b = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(b, t), Q6_Vsf_vsub_VsfVsf(b, one), b);
    return Q6_Vsf_vsub_VsfVsf(b, eight);
}

/* phase A for query q (block-local qi), head pair slot s (heads h0 + 2s, + 1) -> table T */
static void ms_phase_a(const ms_ctx *c, int qi, int s, ms_tab *T, float rx, float ry, float cw, float ch)
{
    const HVX_Vector one = fsplat(1.0f), half = fsplat(0.5f), eight = fsplat(8.0f), zero = Q6_V_vzero();
    const HVX_Vector onehf = Q6_Vh_vsplat_R(0x3C00);
    const int hh = c->h0 + 2 * s;
    const HVX_Vector ov = vld(c->off + (size_t)qi * c->H * 64 + (size_t)hh * 64);
    const HVX_VectorPair oxy = Q6_Wsf_vmpy_VhfVhf(ov, onehf);              /* lo = x, hi = y (32 points in order) */
    const HVX_Vector av = Q6_Vh_vshuff_Vh(*(const HVX_UVector *)(c->aw + (size_t)qi * c->H * 32 + (size_t)hh * 32));
    const HVX_Vector a = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(av, onehf));         /* 32 attention weights in order */
    HVX_Vector px, py;
    if (c->mode == 0) {
        px = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(rx), c->WL), Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(oxy), half));
        py = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(ry), c->HL), Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(oxy), half));
    } else {
        const HVX_Vector sx = Q6_Vsf_vmpy_VsfVsf(fsplat(cw), c->WL), sy = Q6_Vsf_vmpy_VsfVsf(fsplat(ch), c->HL);
        px = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(rx), c->WL), Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(oxy), sx), half));
        py = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(fsplat(ry), c->HL), Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(oxy), sy), half));
    }
    const HVX_Vector m4 = fsplat(-4.0f), p4 = fsplat(4.0f);
    px = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(px, m4), Q6_Vsf_vadd_VsfVsf(c->WL, p4));
    py = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(py, m4), Q6_Vsf_vadd_VsfVsf(c->HL, p4));
    const HVX_Vector x0 = vfloor(px, eight, one), y0 = vfloor(py, eight, one);
    const HVX_Vector fx = Q6_Vsf_vsub_VsfVsf(px, x0), fy = Q6_Vsf_vsub_VsfVsf(py, y0);
    const HVX_Vector mhalf = fsplat(-0.5f), m1h = fsplat(-1.5f);
    const HVX_Vector wm = Q6_Vsf_vsub_VsfVsf(c->WL, half), hm = Q6_Vsf_vsub_VsfVsf(c->HL, half), hm1 = Q6_Vsf_vsub_VsfVsf(c->HL, fsplat(1.5f));
    const HVX_VectorPred vx = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(x0, m1h), Q6_Q_vcmp_gt_VsfVsf(wm, x0));      /* x0 in [-1, W-1] */
    const HVX_VectorPred vt = Q6_Q_and_QQ(vx, Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(y0, mhalf), Q6_Q_vcmp_gt_VsfVsf(hm, y0)));
    const HVX_VectorPred vb = Q6_Q_and_QQ(vx, Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(y0, m1h), Q6_Q_vcmp_gt_VsfVsf(hm1, y0)));
    HVX_Vector w0x = Q6_Vsf_vsub_VsfVsf(one, fx), w1x = fx;
    w0x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, mhalf), w0x, zero);                     /* x0 = -1: corner out */
    w1x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_vsub_VsfVsf(c->WL, fsplat(1.5f)), x0), w1x, zero);   /* x0 = W-1 */
    const HVX_Vector ay0 = Q6_Vsf_vmpy_VsfVsf(a, Q6_Vsf_vsub_VsfVsf(one, fy)), ay1 = Q6_Vsf_vmpy_VsfVsf(a, fy);
    HVX_Vector wt0 = Q6_Vsf_vmpy_VsfVsf(ay0, w0x), wt1 = Q6_Vsf_vmpy_VsfVsf(ay0, w1x);
    HVX_Vector wb0 = Q6_Vsf_vmpy_VsfVsf(ay1, w0x), wb1 = Q6_Vsf_vmpy_VsfVsf(ay1, w1x);
    wt0 = Q6_V_vmux_QVV(vt, wt0, zero); wt1 = Q6_V_vmux_QVV(vt, wt1, zero);
    wb0 = Q6_V_vmux_QVV(vb, wb0, zero); wb1 = Q6_V_vmux_QVV(vb, wb1, zero);
    /* map rows: base(head, level) + y0 W + x0 (exact in fp32); out of range -> row 0 (map 0's zero guard) */
    const HVX_Vector rt = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c->RB0[s], Q6_Vsf_vmpy_VsfVsf(y0, c->WL)), x0);
    const HVX_Vector rb = Q6_Vsf_vadd_VsfVsf(rt, c->WL);
    const HVX_Vector et = Q6_Vw_vasl_VwR(Q6_Vw_equals_Vsf(Q6_V_vmux_QVV(vt, rt, zero)), 6);
    const HVX_Vector eb = Q6_Vw_vasl_VwR(Q6_Vw_equals_Vsf(Q6_V_vmux_QVV(vb, rb, zero)), 6);
    vst(T->et, et);
    vst(T->eb, eb);
    vst(T->wt, Q6_Vhf_vcvt_VsfVsf(wt0, wt1));                                    /* word k = w(x0) | w(x0 + 1) << 16 */
    vst(T->wb, Q6_Vhf_vcvt_VsfVsf(wb0, wb1));
}

/* phase B: 16 points of one head (table lanes k0 .. k0 + 15) -> 32 channels as binary16 in lanes 0 .. 31 */
static inline HVX_Vector ms_phase_b(const uint8_t *maps, const ms_tab *T, int k0)
{
    const HVX_Vector zero = Q6_V_vzero();
    HVX_VectorPair acc = Q6_W_vcombine_VV(zero, zero);
#pragma clang loop unroll(full)
    for (int k = 0; k < 16; k++) {
        const HVX_Vector d0 = *(const HVX_UVector *)(maps + T->et[k0 + k]);
        const HVX_Vector d1 = *(const HVX_UVector *)(maps + T->eb[k0 + k]);
        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, d0, Q6_Vh_vdeal_Vh(Q6_V_vsplat_R(T->wt[k0 + k])));
        acc = Q6_Wsf_vmpyacc_WsfVhfVhf(acc, d1, Q6_Vh_vdeal_Vh(Q6_V_vsplat_R(T->wb[k0 + k])));
    }
    /* lo lane k (< 16): channel 2k of x0, lane 16 + k: channel 2k of x0 + 1; hi: the odd channels */
    const HVX_Vector lo = Q6_V_lo_W(acc), hi = Q6_V_hi_W(acc);
    const HVX_Vector ev = Q6_Vsf_vadd_VsfVsf(lo, Q6_V_vror_VR(lo, 64)), od = Q6_Vsf_vadd_VsfVsf(hi, Q6_V_vror_VR(hi, 64));
    return Q6_Vhf_vcvt_VsfVsf(ev, od);
}

static void ms_task(void *vc, int w, int nw)
{
    (void)nw;
    ms_ctx *c = vc;
    const int npair = c->nh / 2;
    ms_tab *tab = g_mstab + (size_t)w * MS_QC * (MS_NH / 2);
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64);
    for (;;) {
        const int qa = atomic_fetch_add(&c->next, MS_QC);
        if (qa >= c->nq) break;
        const int qn = c->nq - qa < MS_QC ? c->nq - qa : MS_QC;
        for (int i = 0; i < qn; i++) {
            const int q = c->q0 + qa + i;
            float rx = 0, ry = 0, cw = 0, ch = 0;
            if (c->mode == 0) {
                int l = 0;
                while (l + 1 < c->L && q >= c->st[l + 1]) l++;
                const int t = q - c->st[l], yq = t / c->wl[l], xq = t - yq * c->wl[l];
                rx = ((float)xq + 0.5f) / (float)c->wl[l];
                ry = ((float)yq + 0.5f) / (float)c->hl[l];
            } else {
                const uint16_t *r = c->ref + (size_t)q * 4;
                rx = mbh_h2f(r[0]); ry = mbh_h2f(r[1]);
                cw = mbh_h2f(r[2]) * (0.5f / 4.0f); ch = mbh_h2f(r[3]) * (0.5f / 4.0f);   /* w / (2 P), P = 4 (L P = 16, L = 4) */
            }
            for (int s = 0; s < npair; s++) ms_phase_a(c, qa + i, s, tab + i * (MS_NH / 2) + s, rx, ry, cw, ch);
        }
        for (int i = 0; i < qn; i++)
            for (int s = 0; s < npair; s++) {
                const ms_tab *T = tab + i * (MS_NH / 2) + s;
                const HVX_Vector r0 = ms_phase_b(c->maps, T, 0), r1 = ms_phase_b(c->maps, T, 16);
                vst(c->out + (size_t)(qa + i) * c->H * 64 + (size_t)(c->h0 + 2 * s) * 64, Q6_V_vmux_QVV(qlo, r0, Q6_V_vror_VR(r1, 64)));
            }
    }
}

typedef struct {
    const uint8_t *src;             /* VTCM bounce [rows][H 64 B] */
    uint8_t *maps;
    int r0, rows, H, h0, nh, MR;
    atomic_int next;
} mc_ctx;

static void mc_task(void *vc, int w, int nw)                 /* bounce rows -> the pass's head maps (64-byte rows) */
{
    (void)w; (void)nw;
    mc_ctx *c = vc;
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64), qhi = Q6_Q_not_Q(qlo);
    for (;;) {
        const int r = atomic_fetch_add(&c->next, 8);
        if (r >= c->rows) break;
        const int re = r + 8 < c->rows ? r + 8 : c->rows;
        for (int i = r; i < re; i++)
            for (int h = 0; h < c->nh; h++) {
                const HVX_Vector v = *(const HVX_UVector *)(c->src + (size_t)i * c->H * 64 + (size_t)(c->h0 + h) * 64);
                uint8_t *d = c->maps + ((size_t)h * c->MR + 1 + c->r0 + i) * 64;
                if (((uintptr_t)d & 127) == 0) Q6_vmem_QRIV(qlo, (HVX_Vector *)d, v);
                else Q6_vmem_QRIV(qhi, (HVX_Vector *)(d - 64), Q6_V_vror_VR(v, 64));
            }
    }
}

int mbh_msda(const mbh_op *op, uint8_t *base)
{
    const int Nv = op->ip[0], Nq = op->ip[1], H = op->ip[2], D = op->ip[3], L = op->ip[4], P = op->ip[5], mode = op->ip[6];
    if (D != 32 || L * P != 16 || L > 4 || (H & 1) || (mode == 1 && P != 4)) return AEE_EUNSUPPORTED;
    const int MR = Nv + 2, nw = mbh_nworkers();
    if (!g_mstab) {
        g_mstab = (ms_tab *)memalign(128, sizeof(ms_tab) * MBH_MAXW * MS_QC * (MS_NH / 2));
        if (!g_mstab) return AEE_ENOMEMORY;
    }
    uint8_t *V = g_vtcm;
    uint32_t off = 0;
    const uint32_t mapb = al((uint32_t)MR * 64, 128);
    uint8_t *maps = V; off += MS_NH * mapb + 256;               /* + slack: the last row's 128-byte loads */
    uint8_t *bnc[2];
    for (int j = 0; j < 2; j++) { bnc[j] = V + off; off += al((uint32_t)MS_BR * H * 64, 128); }
    uint8_t *ob = V + off; off += al((uint32_t)MS_QB * H * 64, 128);
    uint8_t *ab = V + off; off += al((uint32_t)MS_QB * H * 32, 128) + 128;
    uint8_t *yb = V + off; off += al((uint32_t)MS_QB * H * 64, 128);
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint8_t *val = base + op->in0, *offs = base + op->in1, *aws = base + op->in2;
    uint8_t *y = base + op->out0;
    ms_ctx c;
    memset(&c, 0, sizeof c);
    c.maps = maps; c.off = ob; c.aw = ab; c.out = yb; c.H = H; c.mode = mode; c.L = L; 
    c.ref = mode ? (const uint16_t *)(base + op->w) : NULL;
    if (mode) mbh_inval(c.ref, (uint32_t)Nq * 8);
    c.st[0] = 0;
    for (int l = 0; l < L; l++) { c.hl[l] = op->ip[7 + 2 * l]; c.wl[l] = op->ip[8 + 2 * l]; c.st[l + 1] = c.st[l] + c.hl[l] * c.wl[l]; }
    float wlf[32], hlf[32];
    for (int k = 0; k < 32; k++) { const int l = (k & 15) / P; wlf[k] = (float)c.wl[l]; hlf[k] = (float)c.hl[l]; }
    memcpy(&c.WL, wlf, 128);
    memcpy(&c.HL, hlf, 128);
    c.MR = (int)(mapb / 64);                                    /* map stride in rows (MR rounded up to 128 bytes) */
    for (int s = 0; s < MS_NH / 2; s++) {
        float rb[32];
        for (int k = 0; k < 32; k++) { const int l = (k & 15) / P, hl = 2 * s + (k >> 4); rb[k] = (float)((size_t)hl * c.MR + 1 + c.st[l]); }
        memcpy(&c.RB0[s], rb, 128);
    }
    for (int h0 = 0; h0 < H; h0 += MS_NH) {
        const int nh = H - h0 < MS_NH ? H - h0 : MS_NH;
        /* zero guard rows (row 0 and MR - 1 of every map; the slack after the last map) */
        for (int h = 0; h < nh; h++) {
            uint8_t *m = maps + (size_t)h * mapb;
            vst(m, Q6_V_vzero());
            const uint32_t e = (uint32_t)(MR - 1) * 64;
            Q6_vmem_QRIV((e & 127) ? Q6_Q_not_Q(Q6_Q_vsetq_R(64)) : Q6_Q_vsetq_R(64), (HVX_Vector *)(m + (e & ~127u)), Q6_V_vzero());
        }
        for (int i = 0; i < 2; i++) vst(maps + (size_t)nh * mapb + 128 * i, Q6_V_vzero());
        /* value maps: 1D chunks in, HVX copies the pass's heads */
        const int nch = (Nv + MS_BR - 1) / MS_BR;
        int slot = mbh_dma_1d(bnc[0], val, (uint32_t)(Nv < MS_BR ? Nv : MS_BR) * H * 64);
        for (int ci = 0; ci < nch; ci++) {
            const int r0 = ci * MS_BR, rows = Nv - r0 < MS_BR ? Nv - r0 : MS_BR;
            mbh_dma_wait(slot);
            if (ci + 1 < nch) {
                const int r1 = r0 + MS_BR, rows1 = Nv - r1 < MS_BR ? Nv - r1 : MS_BR;
                slot = mbh_dma_1d(bnc[(ci + 1) & 1], val + (size_t)r1 * H * 64, (uint32_t)rows1 * H * 64);
            }
            mc_ctx m = {bnc[ci & 1], maps, r0, rows, H, h0, nh, (int)(mapb / 64)};
            atomic_store(&m.next, 0);
            mbh_parallel(mc_task, &m, nw);
        }
        mbh_dma_drain();
        c.h0 = h0; c.nh = nh;
        for (int q0 = 0; q0 < Nq; q0 += MS_QB) {
            const int nq = Nq - q0 < MS_QB ? Nq - q0 : MS_QB;
            mbh_dma_1d(ob, offs + (size_t)q0 * H * 64, (uint32_t)nq * H * 64);
            mbh_dma_1d(ab, aws + (size_t)q0 * H * 32, (uint32_t)nq * H * 32);
            if (h0) mbh_dma_1d(yb, y + (size_t)q0 * H * 64, (uint32_t)nq * H * 64);
            mbh_dma_drain();
            c.q0 = q0; c.nq = nq;
            atomic_store(&c.next, 0);
            mbh_parallel(ms_task, &c, nw);
            mbh_dma_wait(mbh_dma_1d(y + (size_t)q0 * H * 64, yb, (uint32_t)nq * H * 64));
        }
    }
    return 0;
}
