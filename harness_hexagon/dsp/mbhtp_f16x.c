/* fp16 HMX plan variant, model-level fused kinds (32..47; host passes in src/htp_fuse16.c).
 *
 * MBH_RSZH: bilinear resize along H of an NCHW binary16 tensor. The K3 plans lower F.interpolate(bilinear) to
 * transpose -> matmul (H direction, 2-tap matrix) -> transpose -> matmul (W direction). The first three ops become one
 * streaming kernel: y[c][oh][:] = 0 + w0[oh] x[c][r0][:] + w1[oh] x[c][r1][:] in fp32 (binary16 products are exact in
 * fp32, r0 < r1 is the reference's k order, the zero products of the other taps do not change the sum), one rounding
 * to binary16: the reference matmul's arithmetic, byte-identical.
 *
 * MBH_PWC: 1x1 conv2d with few output channels (DA-V2 head conv3, OC = 1) as an HVX stream: acc = 0, + x[ic] w[oc][ic]
 * for ic ascending, + bias, one rounding (the reference conv2d order: byte-identical), then optionally the fused
 * sigmoid (fp32 vector exp, bounded) and the mul_scalar (exact) of the following ops, each rounded to binary16. */
#include <stdlib.h>
#include <stdatomic.h>
#include "AEEStdErr.h"
#include "mbhtp_dsp.h"
#include "mbhtp_vmath.h"

/* ---------------- MBH_RSZH ----------------
 * ip[0] C, ip[1] H, ip[2] W, ip[3] OH; in0 x [C][H][W]; out0 y [C][OH][W]; cs table [OH] {int32 r0, r1; f32 w0, w1} */
typedef struct { const uint8_t *xi; uint8_t *yo; const int32_t *tab; int nch, H, OH, Wp, nseg; atomic_int next; } rz_ctx;
static void rz_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    rz_ctx *c = vc;
    const int nrows = c->nch * c->OH;
    const HVX_Vector zero = Q6_V_vzero();
    for (;;) {
        const int r0 = atomic_fetch_add(&c->next, 4);
        if (r0 >= nrows) break;
        const int re = r0 + 4 < nrows ? r0 + 4 : nrows;
        int ch = r0 / c->OH, oh = r0 - ch * c->OH;
        for (int r = r0; r < re; r++) {
            const int32_t *t = c->tab + 4 * oh;
            const int a = t[0], b = t[1];
            float fa, fb;
            memcpy(&fa, &t[2], 4);
            memcpy(&fb, &t[3], 4);
            const HVX_Vector va = fsplat(fa), vb = fsplat(fb);
            const uint8_t *x0 = c->xi + ((size_t)ch * c->H + a) * c->Wp * 2, *x1 = c->xi + ((size_t)ch * c->H + b) * c->Wp * 2;
            uint8_t *y = c->yo + ((size_t)ch * c->OH + oh) * c->Wp * 2;
            for (int s = 0; s < c->nseg; s++) {
                const HVX_VectorPair p0 = Q6_Wsf_vcvt_Vhf(vld(x0 + 128 * s)), p1 = Q6_Wsf_vcvt_Vhf(vld(x1 + 128 * s));
                HVX_Vector lo = Q6_Vsf_vadd_VsfVsf(zero, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p0), va));
                HVX_Vector hi = Q6_Vsf_vadd_VsfVsf(zero, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p0), va));
                lo = Q6_Vsf_vadd_VsfVsf(lo, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), vb));
                hi = Q6_Vsf_vadd_VsfVsf(hi, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), vb));
                vst(y + 128 * s, Q6_Vhf_vcvt_VsfVsf(lo, hi));
            }
            if (++oh == c->OH) { oh = 0; ch++; }
        }
    }
}
static int rszh_op(const mbh_op *op, uint8_t *base)
{
    const int C = op->ip[0], H = op->ip[1], W = op->ip[2], OH = op->ip[3];
    const int Wp = (W + 63) & ~63;
    const int32_t *tab = (const int32_t *)(base + op->cs);
    mbh_inval(tab, (uint32_t)OH * 16);
    const uint32_t inb = (uint32_t)H * Wp * 2, outb = (uint32_t)OH * Wp * 2;
    int CB = (int)((g_vtcm_size - 16384) / (2 * (inb + outb)));
    if (CB > C) CB = C;
    if (CB > 4 && C > CB / 2 && CB > (C + 3) / 4) CB = (C + 3) / 4;      /* >= 4 blocks to pipeline */
    if (CB < 1) return AEE_ENOMEMORY;
    uint8_t *V = g_vtcm;
    uint8_t *xi[2], *yo[2];
    uint32_t off = 0;
    for (int j = 0; j < 2; j++) {
        xi[j] = V + off; off = al(off + (uint32_t)CB * inb, 2048);
        yo[j] = V + off; off = al(off + (uint32_t)CB * outb, 2048);
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    const int nb = (C + CB - 1) / CB;
    int sin[2] = {-1, -1};
    for (int i = 0; i <= nb; i++) {
        if (i < nb) {
            const int c0 = i * CB, n = C - c0 < CB ? C - c0 : CB;
            sin[i & 1] = mbh_dma_2d(xi[i & 1], X + (size_t)c0 * H * W * 2, (uint32_t)W * 2, (uint32_t)(n * H), (uint32_t)Wp * 2,
                                    (uint32_t)W * 2);
        }
        if (i == 0) continue;
        const int bi = i - 1, c0 = bi * CB, n = C - c0 < CB ? C - c0 : CB, j = bi & 1;
        mbh_dma_wait(sin[j]);
        rz_ctx c = {xi[j], yo[j], tab, n, H, OH, Wp, Wp / 64};
        atomic_store(&c.next, 0);
        mbh_parallel(rz_task, &c, mbh_nworkers());
        mbh_dma_2d(Y + (size_t)c0 * OH * W * 2, yo[j], (uint32_t)W * 2, (uint32_t)(n * OH), (uint32_t)W * 2, (uint32_t)Wp * 2);
    }
    mbh_dma_drain();
    return 0;
}

/* ---------------- MBH_PWC ----------------
 * ip[0] IC, ip[1] P (pixels), ip[2] OC (<= 4), ip[3] post (0: none, 1: sigmoid, 2: sigmoid then * fp[0]);
 * in0 x [IC][P]; out0 y [OC][P]; cs: w f32 [OC][IC] | b f32 [OC] (+ 0 if no bias) */
typedef struct { const uint8_t *xi; uint8_t *yo; const float *w, *b; int IC, OC, PBp, nseg, post; float sc; atomic_int next; } pw_ctx;
static void pw_task(void *vc, int wk, int nw)
{
    (void)wk; (void)nw;
    pw_ctx *c = vc;
    const HVX_Vector zero = Q6_V_vzero(), scv = fsplat(c->sc);
    for (;;) {
        const int s0 = atomic_fetch_add(&c->next, 2);
        if (s0 >= c->nseg) break;
        const int se = s0 + 2 < c->nseg ? s0 + 2 : c->nseg;
        for (int oc = 0; oc < c->OC; oc++) {
            const float *wr = c->w + (size_t)oc * c->IC;
            for (int s = s0; s < se; s++) {
                HVX_Vector lo = zero, hi = zero;
                const uint8_t *xp = c->xi + (size_t)s * 128;
                for (int ic = 0; ic < c->IC; ic++) {
                    const HVX_VectorPair p = Q6_Wsf_vcvt_Vhf(vld(xp + (size_t)ic * c->PBp * 2));
                    const HVX_Vector wv = fsplat(wr[ic]);
                    lo = Q6_Vsf_vadd_VsfVsf(lo, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p), wv));
                    hi = Q6_Vsf_vadd_VsfVsf(hi, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p), wv));
                }
                const HVX_Vector bv = fsplat(c->b[oc]);
                HVX_Vector h = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vadd_VsfVsf(lo, bv), Q6_Vsf_vadd_VsfVsf(hi, bv));
                if (c->post) {                               /* sigmoid of the rounded conv output, rounded */
                    HVX_VectorPair q = Q6_Wsf_vcvt_Vhf(h);
                    h = Q6_Vhf_vcvt_VsfVsf(vsigmoid(Q6_V_lo_W(q)), vsigmoid(Q6_V_hi_W(q)));
                    if (c->post == 2) {                      /* * scalar, rounded (exact kind) */
                        q = Q6_Wsf_vcvt_Vhf(h);
                        h = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(q), scv), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(q), scv));
                    }
                }
                vst(c->yo + ((size_t)oc * c->PBp + (size_t)s * 64) * 2, h);
            }
        }
    }
}
static float g_pw_w[4 * 1024 + 4];
static int pwc_op(const mbh_op *op, uint8_t *base)
{
    const int IC = op->ip[0], P = op->ip[1], OC = op->ip[2];
    if (OC < 1 || OC > 4 || IC < 1 || IC > 1024) return AEE_EBADPARM;
    const float *wsrc = (const float *)(base + op->cs);
    mbh_inval(wsrc, (uint32_t)(OC * IC + OC) * 4);
    memcpy(g_pw_w, wsrc, (size_t)(OC * IC + OC) * 4);       /* cached DSP memory: scalar loads in the loop stay cheap */
    /* pixel block: IC input rows + OC output rows of PB, double-buffered */
    int PB = (int)((g_vtcm_size - 16384) / (2u * (uint32_t)(IC + OC) * 2)) & ~63;
    if (PB > 16384) PB = 16384;
    const int Pp = (P + 63) & ~63;
    if (PB > Pp) PB = Pp;
    if (PB >= 1024 && Pp > PB / 2 && PB > (Pp / 4 + 63) / 64 * 64) PB = (Pp / 4 + 63) / 64 * 64;
    if (PB < 64) return AEE_ENOMEMORY;
    uint8_t *V = g_vtcm, *xi[2], *yo[2];
    uint32_t off = 0;
    for (int j = 0; j < 2; j++) {
        xi[j] = V + off; off = al(off + (uint32_t)IC * PB * 2, 2048);
        yo[j] = V + off; off = al(off + (uint32_t)OC * PB * 2, 2048);
    }
    if (off > g_vtcm_size) return AEE_ENOMEMORY;
    const uint8_t *X = base + op->in0;
    uint8_t *Y = base + op->out0;
    const int nb = (P + PB - 1) / PB;
    int sin[2] = {-1, -1};
    for (int i = 0; i <= nb; i++) {
        if (i < nb) {
            const int p0 = i * PB, n = P - p0 < PB ? P - p0 : PB;
            sin[i & 1] = mbh_dma_2d(xi[i & 1], X + (size_t)p0 * 2, (uint32_t)n * 2, (uint32_t)IC, (uint32_t)PB * 2, (uint32_t)P * 2);
        }
        if (i == 0) continue;
        const int bi = i - 1, p0 = bi * PB, n = P - p0 < PB ? P - p0 : PB, j = bi & 1;
        mbh_dma_wait(sin[j]);
        pw_ctx c = {xi[j], yo[j], g_pw_w, g_pw_w + OC * IC, IC, OC, PB, (n + 63) / 64, op->ip[3], op->fp[0]};
        atomic_store(&c.next, 0);
        mbh_parallel(pw_task, &c, mbh_nworkers());
        mbh_dma_2d(Y + (size_t)p0 * 2, yo[j], (uint32_t)n * 2, (uint32_t)OC, (uint32_t)P * 2, (uint32_t)PB * 2);
    }
    mbh_dma_drain();
    return 0;
}

/* ---------------- conv_transpose2d (kernel == stride) on HMX: MBH_CONVT with ip[20] = conv16 weight tiles ----------
 * C[(oc,kh,kw)][(ih,iw)] = W x + b[oc] by mbh_conv16 as a 1x1 conv (bias row inside the accumulator) into the op's
 * scratch, then the KW column phases are interleaved in VTCM: y[oc][ih*KH + kh][iw*KW + kw] = C[(oc,kh,kw)][ih*IW + iw].
 * ip: N, IC, IH, IW, OC, OH, OW, KH, KW, ...; ip[21] kt, ip[22] oct. */
typedef struct { const uint16_t *C; uint16_t *Y; int OC, IH, IW, KH, KW, M, OWs, nck; atomic_int next; } ct16_ctx;
static void ct16_task(void *vc, int w, int nw)
{
    (void)w; (void)nw;
    ct16_ctx *c = vc;
    const int nrows = c->OC * c->IH * c->KH;
    for (;;) {
        const int r = atomic_fetch_add(&c->next, 1);
        if (r >= nrows) break;
        const int oc = r / (c->IH * c->KH), rem = r - oc * c->IH * c->KH, ih = rem / c->KH, kh = rem - ih * c->KH;
        uint16_t *yr = c->Y + (size_t)r * c->OWs;                     /* row (oc, ih*KH + kh) */
        for (int ck = 0; ck < c->nck; ck++) {
            const int i0 = ck * 64;
            HVX_Vector v[4];
            for (int kw = 0; kw < c->KW; kw++)
                v[kw] = *(const HVX_UVector *)(c->C + (size_t)((oc * c->KH + kh) * c->KW + kw) * c->M + (size_t)ih * c->IW + i0);
            uint16_t *o = yr + (size_t)i0 * c->KW;
            if (c->KW == 1) vst(o, v[0]);
            else if (c->KW == 2) {
                const HVX_VectorPair p = Q6_W_vshuff_VVR(v[1], v[0], -2);
                vst(o, Q6_V_lo_W(p)); vst(o + 64, Q6_V_hi_W(p));
            } else {
                const HVX_VectorPair a = Q6_W_vshuff_VVR(v[2], v[0], -2), b = Q6_W_vshuff_VVR(v[3], v[1], -2);
                const HVX_VectorPair lo = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -2), hi = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -2);
                vst(o, Q6_V_lo_W(lo)); vst(o + 64, Q6_V_hi_W(lo)); vst(o + 128, Q6_V_lo_W(hi)); vst(o + 192, Q6_V_hi_W(hi));
            }
        }
    }
}
int mbh_conv16(const mbh_op *op, uint8_t *base);
int mbh_convt16(const mbh_op *op, uint8_t *base)
{
    const int IC = op->ip[1], IH = op->ip[2], IW = op->ip[3], OC = op->ip[4], OH = op->ip[5], OW = op->ip[6], KH = op->ip[7], KW = op->ip[8];
    const int N = OC * KH * KW, M = IH * IW;
    if (KW != 1 && KW != 2 && KW != 4) return AEE_EBADPARM;
    const uint32_t coff = op->cs + al((uint32_t)N * IC * 2 + (uint32_t)OC * 4, 128);    /* convt_op's scratch C */
    mbh_op c;
    memset(&c, 0, sizeof c);
    c.kind = MBH_CONV16;
    const int32_t q[16] = {1, IC, IH, IW, N, IH, IW, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    for (int i = 0; i < 16; i++) c.ip[i] = q[i];
    c.K = IC + 1; c.kt = op->ip[21]; c.nt = op->ip[22]; c.M = N; c.N = M;
    c.flags = MBH_F_IN16 | MBH_F_OUT16;
    c.in0 = op->in0; c.out0 = coff; c.w = (uint32_t)op->ip[20];
    const int nck = (IW + 63) / 64, OWs = KW * 64 * nck;
    uint8_t *V = g_vtcm;
    uint16_t *Cv = (uint16_t *)V;
    const uint32_t cb = al((uint32_t)N * M * 2 + 256, 2048);
    uint16_t *Ys = (uint16_t *)(V + cb);
    if (cb + (uint32_t)OC * IH * KH * OWs * 2 > g_vtcm_size) return AEE_ENOMEMORY;
    if (op->ip[23] == 0x7f03 && 2 * cb + (1u << 20) < g_vtcm_size) {
        /* htp-qnn252-tf (htp_tf.c convtv): the GEMM output C stays in VTCM (top cb bytes, hidden from the conv kernel) instead of
         * a DDR round trip with 54-byte rows; same GEMM, same interleave: byte-identical */
        const uint32_t vs = g_vtcm_size;
        Cv = (uint16_t *)(V + vs - cb);
        c.out0 = (uint32_t)((uintptr_t)Cv - (uintptr_t)base);
        g_vtcm_size = vs - cb;
        int e = mbh_conv16(&c, base);
        g_vtcm_size = vs;
        if (e) return e;
        Ys = (uint16_t *)V;
    } else {
    int e = mbh_conv16(&c, base);
    if (e) return e;
    mbh_dma_wait(mbh_dma_1d(Cv, base + coff, (uint32_t)N * M * 2));
    }
    ct16_ctx x = {Cv, Ys, OC, IH, IW, KH, KW, M, OWs, nck};
    atomic_store(&x.next, 0);
    mbh_parallel(ct16_task, &x, mbh_nworkers());
    (void)OH;
    mbh_dma_wait(mbh_dma_2d(base + op->out0, Ys, (uint32_t)OW * 2, (uint32_t)(OC * IH * KH), (uint32_t)OW * 2, (uint32_t)OWs * 2));
    return 0;
}

/* probe 19: UDMA 2D DDR -> VTCM and VTCM -> DDR, rows of g_dprows[i] bytes (dense in DDR, 128-aligned stride in VTCM),
 * min(65535 rows, 4 MB): st[3 i] ticks in, st[3 i + 1] ticks out, st[3 i + 2] bytes */
static const int g_dprows[10] = {64, 128, 216, 256, 512, 756, 1024, 2048, 4096, 16384};
int mbh_f16x_dmaprobe(int64_t *st, int ns)
{
    const uint32_t tot = 4u << 20;
    uint8_t *ddr = memalign(4096, tot + 4096);
    if (!ddr) return AEE_ENOMEMORY;
    for (int i = 0; i < 10 && 3 * i + 2 < ns; i++) {
        const uint32_t row = (uint32_t)g_dprows[i], dstr = (row + 127) & ~127u;
        uint32_t nr = tot / dstr;
        if (nr > 65535) nr = 65535;
        mbh_dma_wait(mbh_dma_2d(g_vtcm, ddr, row, 16, dstr, row));
        uint64_t t0 = mbh_qt();
        mbh_dma_wait(mbh_dma_2d(g_vtcm, ddr, row, nr, dstr, row));
        uint64_t t1 = mbh_qt();
        mbh_dma_wait(mbh_dma_2d(ddr, g_vtcm, row, nr, row, dstr));
        uint64_t t2 = mbh_qt();
        st[3 * i] = (int64_t)(t1 - t0); st[3 * i + 1] = (int64_t)(t2 - t1); st[3 * i + 2] = (int64_t)row * nr;
    }
    free(ddr);
    return 0;
}

int mbh_f16x(const mbh_op *op, uint8_t *base)
{
    switch (op->kind) {
    case MBH_RSZH: return rszh_op(op, base);
    case MBH_PWC: return pwc_op(op, base);
    }
    return AEE_EUNSUPPORTED;
}
